# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License").
# You may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
from typing import Optional, List, Tuple

import torch

from keys_values.config import Config
from keys_values.generate.base import batched_generate_fn
from keys_values.generate.single_token import SingleTokenLongContextInference
from keys_values.kvcache import LastRecentlyInsertedKVCache, H2OKVCache, DenseKVCache
from keys_values.kvcache.factory import KVCacheFactory
from keys_values.long_context import LongContextInferenceModel
from keys_values.model import GPT
from keys_values.utils import VerbosityLevels


def _config(vocab_size: int, n_layer: Optional[int] = None) -> Config:
    return Config(
        block_size=128,
        vocab_size=vocab_size,
        padded_vocab_size=vocab_size,
        n_layer=2 if n_layer is None else n_layer,
        n_head=4,
        n_embd=32,
        rotary_percentage=1.0,
    )


def _gpt(
    seed: int,
    vocab_size: int,
    noise: float = 0.0,
    device: torch.device = torch.device("cpu"),
    n_layer: Optional[int] = None,
    dtype: Optional[torch.dtype] = None,
) -> GPT:
    """
    Random model in `dtype` precision. If `noise > 0`, parameters are perturbed,
    which is used to create draft models agreeing partially with the target.

    """
    torch.random.manual_seed(seed)
    if dtype is None:
        dtype = torch.float32
    gpt_model = GPT(_config(vocab_size, n_layer)).to(dtype=dtype, device=device).eval()
    if noise > 0:
        gen = torch.Generator().manual_seed(seed + 9999)
        with torch.no_grad():
            for param in gpt_model.parameters():
                scale = noise * param.std().clamp_min(1e-3)
                param.add_(scale * torch.randn(param.shape, generator=gen).to(param))
    return gpt_model


def _inference_model(
    gpt_model: GPT,
    max_seq_length: int,
    cache_name: Optional[str] = None,
    cache_length: Optional[int] = None,
    batch_size: int = 1,
    chunk_size: int = 4,
    device: torch.device = torch.device("cpu"),
    dtype: Optional[torch.dtype] = None,
) -> LongContextInferenceModel:
    if cache_name is None:
        cache_name = "dense-default"
    if dtype is None:
        dtype = torch.float32
    gpt_model.set_max_seq_length(max_seq_length)
    gpt_model.assign_kv_caches(
        KVCacheFactory.create(
            gpt_model=gpt_model,
            name=cache_name,
            max_batch_size=batch_size,
            cache_length=max_seq_length if cache_length is None else cache_length,
            dtype=dtype,
            device=device,
            cache_kwargs=(
                dict(init_grace_tokens=2) if cache_name.startswith("lastrec") else None
            ),
        )
    )
    return LongContextInferenceModel(
        gpt_model=gpt_model,
        head_model=None,
        chunk_size=chunk_size,
        verbose=VerbosityLevels.NONE,
    )


def _prompt(
    seed: int,
    length: int,
    vocab_size: int,
    device: torch.device = torch.device("cpu"),
) -> torch.Tensor:
    return torch.randint(
        0,
        vocab_size,
        (length,),
        generator=torch.Generator(device=device).manual_seed(seed),
        device=device,
    )


class _LogitsRecorder(SingleTokenLongContextInference):
    """Wraps an inference object and records logits from every call."""

    def __init__(self, inner: SingleTokenLongContextInference):
        self._inner = inner
        self.logits: List[torch.Tensor] = []

    @property
    def model(self) -> LongContextInferenceModel:
        return self._inner.model

    @property
    def device(self) -> torch.device:
        return self._inner.device

    def process_prompt(self, prompt: torch.Tensor) -> torch.Tensor:
        logits = self._inner.process_prompt(prompt)
        self.logits.append(logits.detach().clone())
        return logits

    def inference_for_token(self, token_idx: torch.Tensor) -> torch.Tensor:
        logits = self._inner.inference_for_token(token_idx)
        self.logits.append(logits.detach().clone())
        return logits


def _save_cache_state(gpt: GPT) -> List[dict]:
    """
    Deep-copy the full KV state of every cache layer.
    Supports `DenseKVCache``, ``LastRecentlyInsertedKVCache`` and ``H2OKVCache``.
    """
    state = []
    for cache in gpt.get_kv_caches():
        kv = cache.get_keys_values()
        entry: dict = {
            "current_length": cache.kv_buffers.current_length,
            "keys": kv.keys().clone(),
            "values": kv.values().clone(),
            "input_pos": cache._input_pos,
        }
        if isinstance(cache, LastRecentlyInsertedKVCache):
            entry["token_pos"] = cache.token_pos.clone()
            entry["next_position"] = cache.next_position
        elif isinstance(cache, H2OKVCache):
            entry["token_pos"] = cache.token_pos.clone()
            entry["scores"] = cache.scores.clone()
            entry["_next_positions"] = (
                cache._next_positions.clone()
                if cache._next_positions is not None
                else None
            )
            entry["_use_initial_rule"] = cache._use_initial_rule
            entry["next_grace_pos"] = cache.next_grace_pos
        elif not isinstance(cache, DenseKVCache):
            raise ValueError(f"Unsupported cache type: {type(cache)}")
        state.append(entry)
    return state


def _restore_cache_state(gpt: GPT, state: List[dict]) -> None:
    """Restore KV state saved by ``_save_cache_state``."""
    for cache, s in zip(gpt.get_kv_caches(), state):
        # Restore current_length first so that get_keys_values() returns a view
        # of the correct size before we copy into it.
        cache.kv_buffers.current_length = s["current_length"]
        kv = cache.get_keys_values()
        kv.keys().copy_(s["keys"])
        kv.values().copy_(s["values"])
        cache._input_pos = s["input_pos"]
        if isinstance(cache, LastRecentlyInsertedKVCache):
            cache.token_pos.copy_(s["token_pos"])
            cache.next_position = s["next_position"]
        elif isinstance(cache, H2OKVCache):
            cache.token_pos.copy_(s["token_pos"])
            cache.scores.copy_(s["scores"])
            if s["_next_positions"] is None:
                cache._next_positions = None
            else:
                cache._next_positions = s["_next_positions"].clone()
            cache._use_initial_rule = s["_use_initial_rule"]
            cache.next_grace_pos = s["next_grace_pos"]
        elif not isinstance(cache, DenseKVCache):
            raise ValueError(f"Unsupported cache type: {type(cache)}")


class _ChunkJointReference(SingleTokenLongContextInference):
    """
    Reference that replicates the chunk-boundary behaviour of
    ``SingleTokenFastInferenceDriver.update()`` for both lastrec and h2o caches.

    Within each chunk it delegates to ``DefaultSingleTokenInference`` (sequential
    single-token calls), so the within-chunk logits match the compiled graph.
    At every chunk boundary it:
      1. Restores the KV state to what it was at the *start* of the completed chunk,
      2. Runs ``gpt_model(all_chunk_tokens)`` as a single joint forward pass —
         exactly what ``update()`` does,
      3. Saves the resulting state as the start of the next chunk.

    For ``H2OKVCache`` layers, ``_next_positions`` is additionally frozen within
    each chunk to the values captured from the most recent joint pass, matching
    the slot decisions the compiled graph uses.
    """

    def __init__(
        self,
        inner: SingleTokenLongContextInference,
        chunk_size: int,
    ):
        self._inner = inner
        self._chunk_size = chunk_size
        self._pending: List[torch.Tensor] = []
        self._pos_in_chunk: int = 0
        self._chunk_completed: bool = False
        self._chunk_start_state: Optional[List[dict]] = None
        self._gpt: GPT = inner.model.gpt_model
        self._frozen_positions: dict = {}  # id(cache) -> Tensor[B, G, <=chunk_size]
        self._chunk_start_current_length: int = 0
        self._cache_length: int = 0

    @property
    def model(self) -> LongContextInferenceModel:
        return self._inner.model

    @property
    def device(self) -> torch.device:
        return self._inner.device

    def _effective_chunk_size(self) -> int:
        """Chunk size for the current chunk (may be smaller in cat mode)."""
        if self._chunk_start_current_length < self._cache_length:
            return min(
                self._chunk_size,
                self._cache_length - self._chunk_start_current_length,
            )
        return self._chunk_size

    def _capture_frozen_h2o_positions(self) -> None:
        """Capture positions from H2O caches after a joint pass."""
        self._frozen_positions = {}
        for cache in self._gpt.get_kv_caches():
            if isinstance(cache, H2OKVCache):
                self._frozen_positions[id(cache)] = cache.next_positions_ext(
                    self._effective_chunk_size()
                ).clone()

    def _freeze_h2o_positions(self, pos_in_chunk: int) -> None:
        """Before sequential token pos_in_chunk, pin _next_positions for H2O caches."""
        for cache in self._gpt.get_kv_caches():
            cid = id(cache)
            if cid in self._frozen_positions:
                fp = self._frozen_positions[cid]
                cache._next_positions = fp[
                    :, :, pos_in_chunk : pos_in_chunk + 1
                ].clone()

    def process_prompt(self, prompt: torch.Tensor) -> torch.Tensor:
        logits = self._inner.process_prompt(prompt)
        for cache in self._gpt.get_kv_caches():
            self._cache_length = cache.kv_buffers.cache_length
            self._chunk_start_current_length = cache.kv_buffers.current_length
            break
        self._chunk_start_state = _save_cache_state(self._gpt)
        self._capture_frozen_h2o_positions()
        return logits

    def inference_for_token(self, token_idx: torch.Tensor) -> torch.Tensor:
        if self._pos_in_chunk == 0 and self._chunk_completed:
            # Restore KV to chunk-start state, then run joint pass (= update())
            _restore_cache_state(self._gpt, self._chunk_start_state)
            token_batch = torch.cat([t.view(-1, 1) for t in self._pending], dim=-1)
            self._gpt(token_batch)
            for cache in self._gpt.get_kv_caches():
                self._chunk_start_current_length = cache.kv_buffers.current_length
                break
            self._chunk_start_state = _save_cache_state(self._gpt)
            self._capture_frozen_h2o_positions()
            self._pending = []
            self._chunk_completed = False

        self._freeze_h2o_positions(self._pos_in_chunk)

        logits = self._inner.inference_for_token(token_idx)
        self._pending.append(token_idx)
        self._pos_in_chunk += 1
        if self._pos_in_chunk == self._effective_chunk_size():
            self._pos_in_chunk = 0
            self._chunk_completed = True
        return logits


def _run_generation(
    inference: SingleTokenLongContextInference,
    prompt: torch.Tensor,
    batch_size: int,
    num_tokens: int,
    sample_kwargs: dict,
) -> Tuple[_LogitsRecorder, torch.Tensor]:
    """
    Run ``batched_generate_fn`` and return ``(recorder, all_tokens)``.

    ``recorder.logits`` contains one tensor per step: the prompt logits (from
    ``process_prompt``) followed by per-token logits (from
    ``inference_for_token``), for a total of ``num_tokens`` entries.
    ``all_tokens`` has shape ``(batch_size, num_tokens)``.
    """
    print(f"_run_generation: {type(inference)}, inference {inference.device}, prompt {prompt.device}")  # DEBUG
    recorder = _LogitsRecorder(inference)
    if batch_size == 1:
        prompts = prompt.unsqueeze(0)
    else:
        prompts = prompt.unsqueeze(0).expand(batch_size, -1).contiguous()
    tokens_list = []
    for token_out in batched_generate_fn(
        inference_or_model=recorder,
        prompts=prompts,
        max_returned_tokens=num_tokens,
        sample_args=sample_kwargs,
        deallocate_cache_buffers=False,
    ):
        tokens_list.append(token_out.clone())
    all_tokens = torch.cat(tokens_list, dim=1)
    return recorder, all_tokens
