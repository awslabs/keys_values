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
import itertools
from typing import List, Optional, Tuple, Dict

import pytest
import torch

from keys_values.attention.flex_attention import FlexAttentionArgs
from keys_values.generate.base import batched_generate_fn
from keys_values.generate.fast_infer import FastSingleTokenInference
from keys_values.generate.single_token import (
    DefaultSingleTokenInference,
    SingleTokenLongContextInference,
)
from keys_values.generate.test_utils import _gpt, _inference_model, _prompt
from keys_values.kvcache.basics import DenseKVCache, LastRecentlyInsertedKVCache
from keys_values.kvcache.h2o import H2OKVCache
from keys_values.kvcache.test_utils import product_with_devices
from keys_values.long_context import LongContextInferenceModel
from keys_values.model import GPT


class _LogitsRecorder(SingleTokenLongContextInference):
    """Wraps an inference object and records logits from every call."""

    def __init__(self, inner: SingleTokenLongContextInference):
        self._inner = inner
        self.logits: List[torch.Tensor] = []

    @property
    def model(self) -> LongContextInferenceModel:
        return self._inner.model

    def process_prompt(self, prompt: torch.Tensor) -> torch.Tensor:
        logits = self._inner.process_prompt(prompt)
        self.logits.append(logits.detach().clone())
        return logits

    def inference_for_token(self, token_idx: torch.Tensor) -> torch.Tensor:
        logits = self._inner.inference_for_token(token_idx)
        self.logits.append(logits.detach().clone())
        return logits


# --- Helpers for _ChunkJointReference: replicate joint-pass semantics ---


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


# --- Generation runner ---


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


# --- Test ---


def args_fast_matches_default_with_frozen_positions() -> Tuple[str, List[tuple]]:
    list_no_devices = list(
        itertools.product(
            [2, 4],  # chunk_size
            [1, 2],  # batch_size
            [10, 12, 6],  # prompt_size
            ["lastrec-default", "h2o-default", "dense-default"],
        )
    )
    result = product_with_devices(
        list_no_devices, "chunk_size, batch_size, prompt_size, cache_name"
    )
    return result


@pytest.mark.parametrize(*args_fast_matches_default_with_frozen_positions())
def test_fast_matches_default_with_frozen_positions(
    device,
    chunk_size,
    batch_size,
    prompt_size,
    cache_name,
):
    """
    ``FastSingleTokenInference`` must produce the same logits and sampled
    tokens as ``_ChunkJointReference`` wrapping ``DefaultSingleTokenInference``.

    ``SingleTokenFastInferenceDriver.update()`` processes each chunk as a single
    joint forward pass.  ``_ChunkJointReference`` replicates this: within each
    chunk it uses sequential single-token inference; at chunk boundaries it
    restores the KV state and runs the same joint pass, so both paths share
    identical KV buffers at the start of each new chunk.

    For h2o caches, ``_next_positions`` are frozen within each chunk (to the
    values captured by the joint pass) so the reference uses the same write
    positions as the compiled graph.
    """
    if cache_name.startswith("dense") and device.type == "cuda":
        print("Skipping dense cache for CUDA: Needs to be fixed")
        return
    vocab_size = 32
    model_seed = 7
    prompt_seed = 42
    num_tokens = 3 * chunk_size
    max_seq_length = prompt_size + num_tokens
    # A dense cache holds the whole sequence and is never full: every chunk
    # runs in the "cat" case (NaN-padded replica up to `cache_length`)
    cache_length = max_seq_length if cache_name.startswith("dense") else 8

    prompt = _prompt(prompt_seed, prompt_size, vocab_size)
    # top_k=1 gives deterministic sampling without depending on the random seed
    sample_kwargs = dict(temperature=1.0, top_k=1)

    # --- FastSingleTokenInference path ---
    gpt_fast = _gpt(model_seed, vocab_size, device=device)
    lc_fast = _inference_model(
        gpt_model=gpt_fast,
        max_seq_length=max_seq_length,
        cache_name=cache_name,
        batch_size=batch_size,
        chunk_size=chunk_size,
        cache_length=cache_length,
        device=device,
    )
    fast_recorder, fast_tokens = _run_generation(
        FastSingleTokenInference(lc_fast, chunk_size=chunk_size),
        prompt,
        batch_size,
        num_tokens,
        sample_kwargs,
    )

    # --- Reference path: _ChunkJointReference replicates update()'s joint pass ---
    # update() processes each chunk as a single joint forward pass, which produces
    # different KV state than sequential single-token calls.  _ChunkJointReference
    # restores to chunk-start state at each boundary and runs the same joint pass.
    # For h2o caches it also freezes _next_positions within each chunk to match
    # the slot decisions captured by _set_next_positions() in the driver.
    gpt_default = _gpt(model_seed, vocab_size, device=device)
    lc_default = _inference_model(
        gpt_model=gpt_default,
        max_seq_length=max_seq_length,
        cache_name=cache_name,
        batch_size=batch_size,
        chunk_size=chunk_size,
        cache_length=cache_length,
        device=device,
    )
    reference = _ChunkJointReference(
        DefaultSingleTokenInference(lc_default), chunk_size
    )
    default_recorder, default_tokens = _run_generation(
        reference,
        prompt,
        batch_size,
        num_tokens,
        sample_kwargs,
    )

    # Both paths must yield the same number of logit tensors
    assert len(fast_recorder.logits) == len(default_recorder.logits), (
        f"chunk_size={chunk_size}, batch_size={batch_size}, prompt_size={prompt_size}: "
        f"logit count {len(fast_recorder.logits)} vs {len(default_recorder.logits)}"
    )

    # Logits must match at every generation step.  Both paths process identical
    # inputs; differences would indicate the frozen-positions emulation is wrong.
    for step, (fl, dl) in enumerate(zip(fast_recorder.logits, default_recorder.logits)):
        torch.testing.assert_close(
            fl,
            dl,
            msg=(
                f"chunk_size={chunk_size}, batch_size={batch_size}, "
                f"prompt_size={prompt_size}, step={step}"
            ),
        )

    # Token samples must be exactly equal (top_k=1 makes sampling deterministic)
    assert fast_tokens.equal(default_tokens), (
        f"chunk_size={chunk_size}, batch_size={batch_size}, prompt_size={prompt_size}: "
        f"tokens differ:\nfast:    {fast_tokens}\ndefault: {default_tokens}"
    )


def args_fast_matches_default_with_frozen_positions_in_cat_mode() -> (
    Tuple[str, List[tuple]]
):
    # chunk_size, prompt_size, num_tokens, kv_lens, num_hits_should_be
    base_list = [
        (
            2,
            5,
            9,
            [4, 8, 12],
            {4: 0, 8: 3, 12: 5},
        ),
        (
            4,
            5,
            12,
            [6, 10, 14],
            {6: 1, 10: 4, 14: 6},
        ),
        (
            3,
            8,
            8,
            [8, 16],
            {8: 0, 16: 7},
        ),
    ]
    list_no_devices = [
        a + (b,)
        for a, b in itertools.product(
            base_list,
            ["lastrec-default", "h2o-default"],
        )
    ]
    names, cases = product_with_devices(
        list_no_devices,
        "chunk_size, prompt_size, num_tokens, kv_lens, num_hits_should_be, cache_name",
    )
    return names, cases


@pytest.mark.parametrize(*args_fast_matches_default_with_frozen_positions_in_cat_mode())
def test_fast_matches_default_with_frozen_positions_in_cat_mode(
    device: torch.device,
    chunk_size: int,
    prompt_size: int,
    num_tokens: int,
    kv_lens: List[int],
    num_hits_should_be: Dict[int, int],
    cache_name: str,
):
    """
    Same as :func:`test_fast_matches_default_with_frozen_positions`, but
    `prompt_size < cache_length = kv_lens[-1]`, so several of the single token
    inference calls are done in "cat" mode. Depending on `kv_lens`, several
    graphs may be used.
    """
    assert not cache_name.startswith("dense"), "Not for dense KV cache"
    vocab_size = 32
    model_seed = 7
    prompt_seed = 42
    batch_size = 2
    cache_length = kv_lens[-1]
    max_seq_length = prompt_size + num_tokens

    prompt = _prompt(prompt_seed, prompt_size, vocab_size)
    # top_k=1 gives deterministic sampling without depending on the random seed
    sample_kwargs = dict(temperature=1.0, top_k=1)

    # --- FastSingleTokenInference path ---
    gpt_fast = _gpt(model_seed, vocab_size, device=device)
    lc_fast = _inference_model(
        gpt_model=gpt_fast,
        max_seq_length=max_seq_length,
        cache_name=cache_name,
        batch_size=batch_size,
        chunk_size=chunk_size,
        cache_length=cache_length,
        device=device,
    )
    inference = FastSingleTokenInference(
        lc_fast,
        chunk_size=chunk_size,
        kv_lens=kv_lens,
    )
    fast_recorder, fast_tokens = _run_generation(
        inference,
        prompt,
        batch_size,
        num_tokens,
        sample_kwargs,
    )

    msg_parts = []
    for k, v1 in num_hits_should_be.items():
        v2 = inference.num_hits.get(k, 0)
        if v1 != v2:
            msg_parts.append(f"kv_len={k}: num_hits={v2} vs num_hits_should_be={v1}")
    assert not msg_parts, "\n".join(msg_parts)

    # --- Reference path: _ChunkJointReference replicates update()'s joint pass ---
    # update() processes each chunk as a single joint forward pass, which produces
    # different KV state than sequential single-token calls.  _ChunkJointReference
    # restores to chunk-start state at each boundary and runs the same joint pass.
    # For h2o caches it also freezes _next_positions within each chunk to match
    # the slot decisions captured by _set_next_positions() in the driver.
    gpt_default = _gpt(model_seed, vocab_size, device=device)
    lc_default = _inference_model(
        gpt_model=gpt_default,
        max_seq_length=max_seq_length,
        cache_name=cache_name,
        batch_size=batch_size,
        chunk_size=chunk_size,
        cache_length=cache_length,
        device=device,
    )
    reference = _ChunkJointReference(
        DefaultSingleTokenInference(lc_default), chunk_size
    )
    default_recorder, default_tokens = _run_generation(
        reference,
        prompt,
        batch_size,
        num_tokens,
        sample_kwargs,
    )

    # Both paths must yield the same number of logit tensors
    assert len(fast_recorder.logits) == len(default_recorder.logits), (
        f"chunk_size={chunk_size}, batch_size={batch_size}, prompt_size={prompt_size}: "
        f"logit count {len(fast_recorder.logits)} vs {len(default_recorder.logits)}"
    )

    # Logits must match at every generation step.  Both paths process identical
    # inputs; differences would indicate the frozen-positions emulation is wrong.
    for step, (fl, dl) in enumerate(zip(fast_recorder.logits, default_recorder.logits)):
        torch.testing.assert_close(
            fl,
            dl,
            msg=(
                f"chunk_size={chunk_size}, batch_size={batch_size}, "
                f"prompt_size={prompt_size}, step={step}"
            ),
        )

    # Token samples must be exactly equal (top_k=1 makes sampling deterministic)
    assert fast_tokens.equal(default_tokens), (
        f"chunk_size={chunk_size}, batch_size={batch_size}, prompt_size={prompt_size}: "
        f"tokens differ:\nfast:    {fast_tokens}\ndefault: {default_tokens}"
    )


class _UpdateSizes(FastSingleTokenInference):
    """Records the number of tokens of every chunk update."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.update_sizes: List[int] = []

    def update_model_with_remaining_tokens(self):
        if self._token_idx_since_last_update:
            self.update_sizes.append(len(self._token_idx_since_last_update))
        super().update_model_with_remaining_tokens()


@pytest.mark.parametrize(
    "chunk_size, prompt_size, grace_period, batch_size",
    [
        (8, 10, 4, 1),  # 6 free slots, 4 extra (grace) positions
        (8, 10, 4, 2),
        (8, 13, 2, 1),  # 3 free slots, 2 extra positions
        (4, 14, 4, 2),  # 2 free slots, 2 extra positions
        (8, 10, 0, 1),  # no grace period: no extra positions
    ],
)
def test_chunk_ends_when_h2o_cache_with_grace_period_fills(
    chunk_size, prompt_size, grace_period, batch_size
):
    """
    The prompt leaves `cache_length - prompt_size < chunk_size` free slots, so
    the first chunk must end when the cache is full: the update that follows
    may pass at most that many tokens to the caches. With a grace period,
    `next_positions_ext` returns more positions than the chunk has tokens.
    They must not be taken for write positions of further tokens.

    Logits and tokens are compared with `_ChunkJointReference`, as in
    :func:`test_fast_matches_default_with_frozen_positions`.
    """
    vocab_size = 32
    cache_length = 16
    free = cache_length - prompt_size
    assert 0 < free < chunk_size
    # One token comes from the prompt; the last one triggers the third update
    num_tokens = free + 2 * chunk_size + 2
    max_seq_length = prompt_size + num_tokens
    prompt = _prompt(42, prompt_size, vocab_size)
    sample_kwargs = dict(temperature=1.0, top_k=1)
    cache_kwargs = dict(grace_period=grace_period)

    def model():
        return _inference_model(
            gpt_model=_gpt(7, vocab_size),
            max_seq_length=max_seq_length,
            cache_name="h2o-default",
            batch_size=batch_size,
            chunk_size=chunk_size,
            cache_length=cache_length,
            cache_kwargs=cache_kwargs,
        )

    fast = _UpdateSizes(model(), chunk_size=chunk_size)
    fast_recorder, fast_tokens = _run_generation(
        fast, prompt, batch_size, num_tokens, sample_kwargs
    )
    # Chunks: until the cache is full, then of size `chunk_size`
    assert fast.update_sizes == [free, chunk_size, chunk_size], fast.update_sizes
    reference = _ChunkJointReference(DefaultSingleTokenInference(model()), chunk_size)
    default_recorder, default_tokens = _run_generation(
        reference, prompt, batch_size, num_tokens, sample_kwargs
    )
    assert len(fast_recorder.logits) == len(default_recorder.logits)
    for step, (fl, dl) in enumerate(zip(fast_recorder.logits, default_recorder.logits)):
        torch.testing.assert_close(fl, dl, msg=f"step={step}")
    assert fast_tokens.equal(default_tokens)


def _storage(x: torch.Tensor) -> int:
    return x.untyped_storage().data_ptr()


def test_replica_is_overwritten_in_place_and_released_when_resized():
    """
    The replica of the KV cache buffers is as large as the caches, so a
    second one must not be allocated while the first is alive:

    - Chunk updates which do not change the buffer length overwrite the
      replica in place.
    - When the buffer length changes, nothing refers to the old replica
      anymore. In particular, the caches of the inference graph for the old
      length do not (they keep the buffers of their most recent call).
    """
    vocab_size, chunk_size, prompt_size, batch_size = 32, 2, 5, 2
    kv_lens = [8, 12]
    lc_model = _inference_model(
        gpt_model=_gpt(7, vocab_size),
        max_seq_length=64,
        cache_name="h2o-default",
        batch_size=batch_size,
        chunk_size=chunk_size,
        cache_length=kv_lens[-1],
        cache_kwargs=dict(grace_period=2),
    )
    inference = FastSingleTokenInference(lc_model, chunk_size, kv_lens=kv_lens)
    driver = inference._driver
    prompt = _prompt(42, prompt_size, vocab_size)
    prompts = prompt.unsqueeze(0).expand(batch_size, -1).contiguous()
    with torch.no_grad():
        logits = inference.process_prompt(prompts)
        storages = dict()  # kv_len -> storages of the keys replica seen
        for _ in range(16):
            tokens = logits[:, -1].argmax(-1, keepdim=True)
            logits = inference.inference_for_token(tokens)
            kv_len = driver._current_kv_len
            assert driver._keys_buffers.shape[3] == kv_len
            storages.setdefault(kv_len, set()).add(_storage(driver._keys_buffers))
            for other_len, caches in driver._kv_caches.items():
                for cache in caches:
                    if other_len == kv_len:
                        assert _storage(cache._orig_keys) == _storage(
                            driver._keys_buffers
                        )
                    else:
                        assert cache._orig_keys is None
                        assert cache._orig_values is None
    # Both buffer lengths were used, each with several chunk updates
    assert sorted(storages.keys()) == kv_lens
    assert driver.num_hits[kv_lens[0]] > chunk_size
    assert driver.num_hits[kv_lens[1]] > 2 * chunk_size
    # One replica per buffer length: overwritten in place by chunk updates
    assert all(len(v) == 1 for v in storages.values()), storages


def _fast_inference_with_flex_args(
    batch_size: int,
    chunk_size: int,
    max_seq_length: int,
    eager_graph: bool,
    vocab_size: int,
) -> FastSingleTokenInference:
    """
    Fast inference object for a model whose caches have FlexAttention
    arguments. If `eager_graph`, the compiled single-token graph uses eager
    SDPA, otherwise FlexAttention.
    """
    gpt_model = _gpt(7, vocab_size)
    lc_model = _inference_model(
        gpt_model=gpt_model,
        max_seq_length=max_seq_length,
        cache_name="dense-default",
        batch_size=batch_size,
        chunk_size=chunk_size,
        cache_length=max_seq_length,
    )
    flexatt_args = FlexAttentionArgs(
        q_lens=[1, chunk_size, max_seq_length],
        kv_lens=[max_seq_length // 2, max_seq_length],
    )
    for kv_cache in gpt_model.get_kv_caches():
        kv_cache.mha.flexatt_args = flexatt_args
    return FastSingleTokenInference(
        lc_model,
        chunk_size=chunk_size,
        eager_sdpa_tmp_array_limit_gb=2.0 if eager_graph else None,
    )


@pytest.mark.parametrize("batch_size, prompt_size", [(1, 10), (2, 6)])
def test_flex_attention_in_graph_matches_eager_sdpa(
    monkeypatch, batch_size, prompt_size
):
    """
    The compiled single-token graph with FlexAttention must give the same
    logits and tokens as the graph with eager SDPA.

    Regression test: With PyTorch 2.13, an attribute written on a module
    after the first `flex_attention` call of a traced function is lost. When
    :class:`SingleTokenInferenceKVCache` returned its results via attributes,
    the FlexAttention graph failed to compile for models with more than one
    layer (`IndexError("Call 'forward' first")`).

    `torch.compile` is run with `backend="eager"` here. Dynamo traces the
    graph as usual (this is the step which failed), but Inductor, which does
    not support `flex_attention` on every CPU platform, is not used.
    """
    orig_compile = torch.compile

    def compile_with_eager_backend(model=None, **kwargs):
        kwargs["backend"] = "eager"
        return orig_compile(model, **kwargs)

    monkeypatch.setattr(torch, "compile", compile_with_eager_backend)
    vocab_size = 32
    chunk_size = 4
    num_tokens = 3 * chunk_size
    max_seq_length = prompt_size + num_tokens
    prompt = _prompt(42, prompt_size, vocab_size)
    sample_kwargs = dict(temperature=1.0, top_k=1)
    recorders, tokens = [], []
    for eager_graph in (False, True):
        recorder, all_tokens = _run_generation(
            _fast_inference_with_flex_args(
                batch_size=batch_size,
                chunk_size=chunk_size,
                max_seq_length=max_seq_length,
                eager_graph=eager_graph,
                vocab_size=vocab_size,
            ),
            prompt,
            batch_size,
            num_tokens,
            sample_kwargs,
        )
        recorders.append(recorder)
        tokens.append(all_tokens)
    flex_logits, eager_logits = recorders[0].logits, recorders[1].logits
    assert len(flex_logits) == len(eager_logits) == num_tokens
    for step, (fl, el) in enumerate(zip(flex_logits, eager_logits)):
        torch.testing.assert_close(fl, el, msg=f"step={step}")
    assert tokens[0].equal(tokens[1])
