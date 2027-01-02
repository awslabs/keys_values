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
from functools import partial
from typing import Optional, Tuple, List, Dict, Any

import torch

from keys_values.distributed.clone_model import (
    create_model_shard_from_flat_vectors,
    get_flat_vectors_from_model,
    set_model_shard_from_flat_vectors,
)
from keys_values.distributed.model_factory import GPTShardCellBlock
from keys_values.generate.fast_infer import (
    SingleTokenInferenceKVCache,
    update_keys_values,
    FastSingleTokenInference,
    SingleTokenFastInferenceDriverBase,
)
from keys_values.generate.single_token import (
    SingleTokenLongContextInference,
    DefaultSingleTokenInference,
)
from keys_values.kvcache.basics import KVCacheWithBuffers
from keys_values.kvcache.quant_buffers import QuantizedKVCacheBuffers
from keys_values.long_context import (
    LongContextInferenceModel,
    get_chunks_for_cells,
)
from keys_values.lora import GPT as GPTLoRA
from keys_values.model import GPT
from keys_values.utils import (
    check_model_is_on_device,
    wrap_tqdm_if_verbose,
)


def single_token_forward_for_shard(
    inputs: torch.Tensor,
    token_idx: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    token_positions: torch.Tensor,
    next_positions: torch.Tensor,
    input_pos: torch.Tensor,
    max_seq_length: torch.Tensor,
    model_shard: GPTShardCellBlock,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Expression to be compiled in :class:`ShardedSingleTokenFastInferenceDriver`.

    For the returned arguments, `new_key, new_value` are keys and values for
    the new tokens, shape `(n_blocks, batch_size, n_query_groups, num, head_size)`,
    while `new_token_positions` is the updated index of the same shape as
    the `token_positions` input.

    Args:
        inputs: Inputs to model shard, `(batch_size, num, n_embd)`
        token_idx: New input tokens, `(batch_size, num)`
        keys: Keys buffers for all layers,
            `(n_blocks, batch_size, n_query_groups, cache_length, head_size)`
        values: Values buffers for all layers,
            `(n_blocks, batch_size, n_query_groups, cache_length, head_size)`
        token_positions: Indexes for all layers,
            `(n_blocks, batch_size, n_query_groups, cache_length)`
        next_positions: Indexes for all layers,
            `(n_blocks, batch_size, n_query_groups, num)`
        input_pos: Current input position as tensor, `(1,)`
        max_seq_length: Max sequence length as tensor, `(1,)`
        model_shard: Model shard to be used, whose KV caches are all
            :class:`SingleTokenInferenceKVCache` objects

    Returns:
         `outputs, new_key, new_value, new_token_positions`

    """
    assert (
        keys.ndim == 5
        and values.ndim == 5
        and token_positions.ndim == 4
        and next_positions.ndim == 4
    )
    n_blocks = keys.shape[0]
    assert model_shard.num_layers == n_blocks
    model_shard.set_max_seq_length(max_seq_length)

    # Ensure that `scale_factor` is a vector of the same dtype as the arguments.
    # Otherwise, this leads to bugs downstream
    scale_factor = torch.zeros((1,), dtype=keys.dtype, device=keys.device)
    scale_factor[:] = model_shard.mha.pos_encoding.sdpa_scale_factor()
    # Initialize KV caches. Each cache appends its results to `outputs` in
    # its `forward`, so entries are in the order of layers
    new_kvtps: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    kv_caches = [c for _, c in model_shard.get_kv_caches()]
    for block_idx, cache in enumerate(kv_caches):
        assert isinstance(cache, SingleTokenInferenceKVCache), f"{type(cache)}"
        cache.initialize(
            keys=keys[block_idx],
            values=values[block_idx],
            token_positions=token_positions[block_idx],
            next_positions=next_positions[block_idx],
            input_pos=input_pos,
            scale_factor=scale_factor,
            outputs=new_kvtps,
        )

    # Run forward pass
    outputs = model_shard.forward(inputs, token_idx)

    # Collect return arguments: One entry per layer
    if len(new_kvtps) != n_blocks:
        raise IndexError(
            f"KV caches returned {len(new_kvtps)} results, must be {n_blocks} "
            "(one 'forward' call per layer)"
        )
    new_key = torch.stack([out[0] for out in new_kvtps], dim=0)
    new_value = torch.stack([out[1] for out in new_kvtps], dim=0)
    new_token_positions = torch.stack([out[2] for out in new_kvtps], dim=0)
    return outputs, new_key, new_value, new_token_positions


class ShardedSingleTokenFastInferenceDriver(SingleTokenFastInferenceDriverBase):
    """
    Sharded version of :class:`SingleTokenFastInferenceDriver`. Inference for
    a single token is split into pieces, one for each model shard.

    Concepts:
    - In terms of chunks, policy decisions and buffer updates, the same applies
      as for :class:`SingleTokenFastInferenceDriver`
    - The complete model in `model` is stored on CPU. It is split into
      `num_shards` shards. If `config.n_layer % num_shards == 0`, all shards
      have the same number of layers. Otherwise, shards on top have one less
      layers than shards at the bottom
    - Both :meth:`forward` and :meth:`update` operate as loops over shards.
    - Group single token calls into chunks of size `chunk_size`. All expensive
      computations are done at chunk boundaries only.
    - Graphs in `_inference_graph` are indexed by `(kv_len, n_blocks)`, where
      `n_blocks` is the number of blocks (or layers) of a shard. If the final
      shard has less layers than the others, there are two different values
      for `n_blocks`, so more graphs need to be maintained (but recall that
      different graphs share most of their GPU memory).

    :meth:`forward` works as follows:
    - Map `token_idx` to input embeddings on GPU -> `embeddings`.
    - Create model shard with weights on `shard_device`.
    - Loop over shards:
      - Copy relevant weights from `model` (on CPU) to model shard
      - Copy KV buffers from CPU, using checkpointing logic.
      - Run forward on shard, using a compiled graph based on
        :func:`single_token_forward_for_shard`. Output replaces `embeddings`.
      - Update KV buffers, write back to CPU
    - Apply head transform to logits on `embeddings`.

    Usage (wrapped in :class:`ShardedFastSingleTokenInference`):
    - Pass GPT model (on CPU) and chunk size at construction. Graph compilations
      are delayed until the first :meth:`initialize` call.
    - For each sequence batch:
      - Call :meth:`process_prompt` to process the prompt. This must be done
        here, because it needs to be sharded as well
      - Call :meth:`initialize` once token generation is to be started. This
        needs to come after :meth:`process_prompt`
      - Call :meth:`forward` up to `chunk_size` times. This method can be
        called as long as `num_tokens_left_in_chunk > 0`.
      - Once `num_tokens_left_in_chunk == 0`, call :meth:`update` and pass
        the tokens generated since the last recent :meth:`update` call. This
        updates the original KV cache buffers and determines `next_positions`
        for the next chunk.

    Restrictions:
    - Currently, all KV caches must have the same length
    - Can only be used with KV caches which implement :meth:`next_positions_ext`.
      Given `num`, this method returns the overwrite positions which are used in
      subsequent :meth:`forward` call with arguments `query, key, value,
      token_idx` of this length.
      This means the cache policy must be such that the decision made in
      :meth:`forward` does not depend on `query, key, value, token_idx` apart
      from their length.

    TODO:
    - Currently, CPU-GPU transfers and GPU computations run sequentially,
      blocking each other. With double buffering, we could run them in
      parallel. This needs more shards, though.
    """

    def __init__(
        self,
        model: GPT,
        chunk_size: int,
        num_shards: int,
        shard_device: torch.device,
        kv_lens: Optional[List[int]] = None,
        eager_sdpa_tmp_array_limit_gb: Optional[float] = None,
    ):
        check_model_is_on_device(model, torch.device("cpu"), "model")
        if num_shards < 2 or num_shards > model.config.n_layer:
            raise ValueError(
                f"num_shards = {num_shards}, must be in [2, {model.config.n_layer}]"
            )
        super().__init__(model, chunk_size, kv_lens, eager_sdpa_tmp_array_limit_gb)
        self.num_shards = num_shards
        self.shard_device = shard_device
        self._shard_sizes = self.shard_sizes(self.config.n_layer, num_shards)
        self.is_lora = isinstance(model, GPTLoRA)
        self._flat_vectors = None
        self._flat_vecs_lm_head = None
        self._flat_vecs_wte = None
        # Differences to :class:`SingleTokenFastInferenceDriver`
        # - `_keys_buffers, _values_buffers, _token_positions` are on CPU
        # - `_inference_graph` is a dictionary, mapping `(kv_len, n_blocks)` to
        #   variants, where `n_blocks` is the number of blocks of a shard
        #   (either 1 or 2 different values).
        # - `_model_shard` is a model shard on the device, whose weights are set
        #   according to the different shards. This single object is used for
        #   all shards in sequence
        self._model_shard = None
        self.num_hits: Dict[Tuple[int, int], int] = dict()

    @staticmethod
    def shard_sizes(n_layer: int, num_shards: int) -> List[int]:
        if num_shards > n_layer:
            raise ValueError(
                f"num_shards = {num_shards}, must be <= n_layer = {n_layer}"
            )
        rem = n_layer % num_shards
        sh_size = n_layer // num_shards
        if rem == 0:
            return [sh_size] * num_shards
        else:
            num_max = n_layer % sh_size
            return [sh_size + 1] * num_max + [sh_size] * (num_shards - num_max)

    def _num_kv_caches(self) -> int:
        return self._shard_sizes[0]

    def _compile_graph_internal(
        self,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
        kv_len: int,
    ):
        # Compile the graph(s)
        # Note: The real compilation takes place when the graph is used for
        # the first time, since only then the shapes of input arguments are
        # determined. This is why we don't have to create buffers here.
        n_blocks_lst = list({self._shard_sizes[0], self._shard_sizes[-1]})
        self.batch_size = batch_size
        self._create_sdpa_and_caches(dtype=dtype, device=device)
        torch._dynamo.reset()
        torch.compiler.reset()
        with torch.no_grad():
            for n_blocks in n_blocks_lst:
                # Note: This assignment of caches to `model` is not sufficient,
                # since the graph is really only compiled upon first usage. See
                # :meth:`forward`.
                model_shard = GPTShardCellBlock(
                    self._model_shard,
                    num_layers=n_blocks,
                )
                model_shard.assign_kv_caches(self._kv_caches[kv_len][:n_blocks])
                self._inference_graph[(kv_len, n_blocks)] = torch.compile(
                    partial(
                        single_token_forward_for_shard,
                        model_shard=model_shard,
                    ),
                    fullgraph=True,
                    dynamic=False,
                )

    def _flat_vectors_from_model(self):
        n_layer = self.config.n_layer
        shard_type = f"h0:{n_layer}"
        self._flat_vectors = list(
            get_flat_vectors_from_model(
                model=self.model,
                shard_type=shard_type,
                lm_head=False,
            )[0]
        )
        self._flat_vecs_lm_head = list(
            get_flat_vectors_from_model(
                model=self.model,
                shard_type="lm_head",
                lm_head=True,
            )[0]
        )
        self._flat_vecs_wte = list(
            get_flat_vectors_from_model(
                model=self.model,
                shard_type="wte",
            )[0]
        )

    def _flat_vectors_and_model_shard(self):
        self._flat_vectors_from_model()
        with torch.device(self.shard_device):
            n_blocks = self._shard_sizes[0]
            self._model_shard = create_model_shard_from_flat_vectors(
                config=self.config,
                is_lora=self.is_lora,
                flat_vectors=self._flat_vectors[:n_blocks],
                mha=self.model.mha,
                whole_model=False,
            )

    def _pre_initialize(self):
        if self._flat_vectors is None or self._model_shard is None:
            raise IndexError(
                "Flat vectors and model shard must be initialized before. "
                "Call 'process_prompt' before calling 'initialize'."
            )

    def _forward_single_shard(
        self,
        first_layer_idx: int,
        n_blocks: int,
        inputs: torch.Tensor,
        token_idx: torch.Tensor,
        next_positions: torch.Tensor,
    ) -> torch.Tensor:
        """
        Core of :meth:`forward` for shard spanning `n_blocks` layers starting
        from `first_layer_idx`:

        - Copy `keys_buffers, values_buffers, token_positions` from CPU
        - Transport weights for the shard from CPU
        - Compute `outputs` from `inputs` using compiled graph
        - Update `keys_buffers, values_buffers`, `token_positions`; write them
          back to CPU

        """
        # Copy buffers from CPU
        start = first_layer_idx
        end = first_layer_idx + n_blocks
        keys_buffers = self._keys_buffers[start:end].to(device=self.shard_device)
        values_buffers = self._values_buffers[start:end].to(device=self.shard_device)
        token_positions = self._token_positions[start:end].to(device=self.shard_device)
        next_positions = next_positions[start:end]
        assert keys_buffers.ndim == 5, keys_buffers.shape
        assert values_buffers.ndim == 5, values_buffers.shape
        assert token_positions.ndim == 4, token_positions.shape
        assert next_positions.ndim == 4, next_positions.shape
        assert (
            self._input_pos.ndim == 1 and self._input_pos.numel() == 1
        ), self._input_pos.shape
        assert token_idx.ndim == 2, token_idx.shape
        # Set weights in model shard from flat vectors on CPU
        set_model_shard_from_flat_vectors(
            model_shard=self._model_shard,
            flat_vectors=self._flat_vectors[start:end],
        )
        # Forward on this shard
        kv_len = self._current_kv_len
        with torch.no_grad():
            outputs, new_key, new_value, token_positions = self._inference_graph[
                (kv_len, n_blocks)
            ](
                inputs=inputs,
                token_idx=token_idx,
                keys=keys_buffers,
                values=values_buffers,
                token_positions=token_positions,
                next_positions=next_positions,
                input_pos=self._input_pos.to(device=self.shard_device),
                max_seq_length=self._max_seq_length.to(device=self.shard_device),
            )
        self.num_hits[(kv_len, n_blocks)] = self.num_hits.get((kv_len, n_blocks), 0) + 1
        # Update buffers in-place.
        # This could probably be done with a single call for all layers.
        for block_idx in range(n_blocks):
            update_keys_values(
                keys=keys_buffers[block_idx],
                values=values_buffers[block_idx],
                next_positions=next_positions[block_idx],
                new_key=new_key[block_idx],
                new_value=new_value[block_idx],
                in_place=True,
            )
        # Write back to CPU
        self._keys_buffers[start:end].copy_(keys_buffers)
        self._values_buffers[start:end].copy_(values_buffers)
        self._token_positions[start:end].copy_(token_positions)
        return outputs

    def _forward_internal(
        self,
        token_idx: torch.Tensor,
        kv_len: int,
        next_positions: torch.Tensor,
    ) -> torch.Tensor:
        next_positions = next_positions.to(device=self.shard_device)
        token_idx = token_idx.to(device=self.shard_device)
        with torch.device(self.shard_device):
            # Compute input embeddings
            model_wte = create_model_shard_from_flat_vectors(
                config=self.config,
                is_lora=self.is_lora,
                flat_vectors=self._flat_vecs_wte,
                mha=self.model.mha,
                whole_model=False,
            )
            embeddings = model_wte.transformer.wte(token_idx)
            del model_wte

            # Assign KV caches to blocks of model shard
            model_shard = GPTShardCellBlock(
                self._model_shard,
                num_layers=self._shard_sizes[0],
            )
            kv_len = self._current_kv_len
            model_shard.assign_kv_caches(self._kv_caches[kv_len])
            # Loop over shards
            first_layer_idx = 0
            for n_blocks in self._shard_sizes:
                embeddings = self._forward_single_shard(
                    first_layer_idx=first_layer_idx,
                    n_blocks=n_blocks,
                    inputs=embeddings,
                    token_idx=token_idx,
                    next_positions=next_positions,
                )
                first_layer_idx += n_blocks
            assert first_layer_idx == self.config.n_layer  # Sanity check

            # Head mapping to logits
            model_lm_head = create_model_shard_from_flat_vectors(
                config=self.config,
                is_lora=self.is_lora,
                flat_vectors=self._flat_vecs_lm_head,
                mha=self.model.mha,
                whole_model=False,
            )
            embeddings = model_lm_head.transformer.ln_f(embeddings)
            logits = model_lm_head.lm_head(embeddings)
            del embeddings
            del model_lm_head
            model_shard.clear_kv_caches()

        return logits

    def _update_single_shard(
        self,
        first_layer_idx: int,
        n_blocks: int,
        inputs: torch.Tensor,
        token_idx: torch.Tensor,
        clone_kwargs: Dict[str, Any],
        chunk_ranges: Optional[List[Tuple[int, int]]] = None,
    ) -> torch.Tensor:
        """
        Core of :meth:`update` for shard spanning `n_blocks` layers starting
        from `first_layer_idx`:

        - Transport weights for the shard from CPU
        - Transport KV cache states and buffers from CPU
        - Compute `outputs` from `inputs` for the shard. This updates the KV
          caches (which is what we are mainly after)
        - Write KV cache states and buffers back to CPU

        If `chunk_ranges` is given (a list of ``(rel_start, rel_end)`` pairs),
        the shard is called once per chunk and results are concatenated.  This
        mirrors the innermost chunk loop in
        ``LongContextInferenceModel._forward_internal_no_check`` and ensures
        that each chunk has at most ``max_prefill_length`` tokens.

        """
        start = first_layer_idx
        end = first_layer_idx + n_blocks
        # We use the same model shard object as in :meth:`forward`, but we
        # assign different KV caches, namely clones of `_orig_kv_caches`
        set_model_shard_from_flat_vectors(
            model_shard=self._model_shard,
            flat_vectors=self._flat_vectors[start:end],
        )
        model_shard = GPTShardCellBlock(
            self._model_shard,
            num_layers=n_blocks,
        )
        kv_caches_on_device = [
            cache.clone(device=self.shard_device, **clone_kwargs)
            for cache in self._orig_kv_caches[start:end]
        ]
        model_shard.assign_kv_caches(kv_caches_on_device)
        if chunk_ranges is None or len(chunk_ranges) <= 1:
            outputs = model_shard.forward(inputs, token_idx)
        else:
            # Process all chunks per layer before moving to the next layer
            # (breadth-first). This matches _forward_internal_no_check and avoids
            # INT8 round-trips that happen when DequantizedKVCacheBuffers switches
            # between layer caches in depth-first order.
            mha = self._model_shard.mha
            embeddings = inputs
            for layer_offset in range(n_blocks):
                block = self._model_shard.transformer.h[layer_offset]
                block.attn.kv_cache = kv_caches_on_device[layer_offset]
                new_embed_parts = []
                for rel_start, rel_end in chunk_ranges:
                    new_embed_parts.append(
                        block(
                            embeddings[:, rel_start:rel_end, :],
                            token_idx=token_idx[:, rel_start:rel_end],
                            mha=mha,
                        )
                    )
                embeddings = torch.cat(new_embed_parts, dim=1)
            outputs = embeddings
        # For quantized caches with a shared dequant buffer, the last layer's data
        # may still be pending in dequant_buffers and not yet written back to its
        # quantizer. Write back now so restore_from reads up-to-date quantized data.
        dequant_buffers = clone_kwargs.get("dequant_buffers")
        if dequant_buffers is not None:
            dequant_buffers.write_back()
        # Restore original caches from caches on device
        for cpu_cache, gpu_cache in zip(
            self._orig_kv_caches[start:end], kv_caches_on_device
        ):
            cpu_cache.restore_from(gpu_cache)
        model_shard.clear_kv_caches()
        return outputs

    def _update_internal(
        self,
        token_idx: torch.Tensor,
        do_logits: bool = False,
        chunk_ranges: Optional[List[Tuple[int, int]]] = None,
    ) -> torch.Tensor:
        with torch.device(self.shard_device):
            # Compute input embeddings
            model_wte = create_model_shard_from_flat_vectors(
                config=self.config,
                is_lora=self.is_lora,
                flat_vectors=self._flat_vecs_wte,
                mha=self.model.mha,
                whole_model=False,
            )
            embeddings = model_wte.transformer.wte(token_idx)
            del model_wte

            # Special case: If all caches use quantized KV buffers, which share
            # the same de-quantizer, we do the same on device. To this end, we
            # clone the shared de-quantizer here and pass it to :meth:`clone` via
            # `clone_kwargs`.
            clone_kwargs = dict()
            fst_cache = self._orig_kv_caches[0]
            if isinstance(fst_cache, KVCacheWithBuffers) and isinstance(
                fst_cache.kv_buffers, QuantizedKVCacheBuffers
            ):
                dequant_buffers = fst_cache.kv_buffers.dequant_buffers
                if all(
                    isinstance(c, KVCacheWithBuffers)
                    and isinstance(c.kv_buffers, QuantizedKVCacheBuffers)
                    and c.kv_buffers.dequant_buffers is dequant_buffers
                    for c in self._orig_kv_caches[1:]
                ):
                    dequant_buffers.write_back()
                    clone_kwargs = dict(
                        dequant_buffers=dequant_buffers.clone(device=self.shard_device),
                    )

            # Loop over shards
            first_layer_idx = 0
            for n_blocks in self._shard_sizes:
                embeddings = self._update_single_shard(
                    first_layer_idx=first_layer_idx,
                    n_blocks=n_blocks,
                    inputs=embeddings,
                    token_idx=token_idx,
                    clone_kwargs=clone_kwargs,
                    chunk_ranges=chunk_ranges,
                )
                first_layer_idx += n_blocks
            assert first_layer_idx == self.config.n_layer  # Sanity check

            if do_logits:
                model_lm_head = create_model_shard_from_flat_vectors(
                    config=self.config,
                    is_lora=self.is_lora,
                    flat_vectors=self._flat_vecs_lm_head,
                    mha=self.model.mha,
                    whole_model=False,
                )
                embeddings = model_lm_head.transformer.ln_f(embeddings)
                outputs = model_lm_head.lm_head(embeddings)
            else:
                outputs = embeddings

        input_pos = self._orig_kv_caches[0].input_pos
        self._current_kv_len = self._kv_len_for_input_pos(input_pos)
        return outputs

    def reset(self):
        super().reset()
        self._model_shard = None
        self._flat_vectors = None
        self._flat_vecs_lm_head = None
        self._flat_vecs_wte = None

    def process_prompt(
        self,
        prompt: torch.Tensor,
        lc_model: LongContextInferenceModel,
    ) -> torch.Tensor:
        """
        Processes a prompt `token_idx` in the same way as
        ``self.model(token_idx, targets=None)``, but in the same sharded manner
        as :meth:`forward`. The prompt is processed in cells, just like
        ``self.model``.

        Args:
            prompt: Token indices, `(batch_size, seq_length)`
            lc_model: LongContextInferenceModel wrapping ``model``

        Returns:
            Logits for the final token position, shape
            `(batch_size, 1, config.padded_vocab_size)`

        """
        self.reset()
        # Extract model weights as flat vectors and create model shard on
        # the device
        self._flat_vectors_and_model_shard()
        # ``batch_size`` is only set in :meth:`initialize` otherwise
        self.batch_size = prompt.shape[0]
        # Need to replicate what is done in `LongContextInferenceModel.forward`,
        # with `mode="both"` and `targets=None`.
        prompt = prompt.to(device=self.shard_device)
        lc_model._init_members_from_tokens(prompt, targets=None)
        self.model.reset()
        for cache in self._orig_kv_caches:
            cache.switch_replay_logging(False)
        logits_final_position = None
        chunks_for_cells = get_chunks_for_cells(
            lc_model.chunks_per_cell,
            lc_model.chunk_sizes,
        )
        full_length = chunks_for_cells[-1].input_range[1]
        # Loop over cells. Within each cell the chunk loop is handled inside
        # _update_single_shard, so _update_internal is called once per cell.
        for chunks_for_cell in wrap_tqdm_if_verbose(
            chunks_for_cells,
            verbose=lc_model.verbose,
        ):
            start, end = chunks_for_cell.input_range
            is_final_cell = end == full_length
            token_idx = prompt[:, start:end]
            outputs = self._update_internal(
                token_idx,
                do_logits=is_final_cell,
                chunk_ranges=chunks_for_cell.chunk_ranges,
            )
            if is_final_cell:
                logits_final_position = outputs[:, -1:, :].detach()
        return logits_final_position


class ShardedFastSingleTokenInference(SingleTokenLongContextInference):
    """
    Wraps :class:`ShardedSingleTokenFastInferenceDriver`. The driver object is
    created here. Both prompt processing and inference for token generation is
    done by iterating over `num_shards` model shards. At any given time, only
    the model weights and KV cache buffers for the blocks in the active shard
    reside in device memory. Different to other cases, prompt processing is
    done by the driver as well, and not directly by the model.

    If `kv_lens` is given, it must be increasing with positive integers
    `<= cache_length`. The final entry must be `cache_length` (if not, this
    is appended). If not given, we use `kv_lens = [cache_length]`. We
    maintain different graphs, one for each value `kv_len`, for which key and
    value buffers have length `kv_len`. Use `kv_lens` if the prompt is often
    less than `cache_length` tokens. It reduces the amount of padding.

    For the default `recreate_graph == False`, it is important to call
    :meth:`reset` whenever there are changes to the model (e.g., its weights)
    or anything else the compiled graph depends on (except its well-defined
    inputs, which include `input_pos` and `max_seq_length`). Otherwise, the risk
    is to silently sample from the wrong model.

    If `eager_sdpa_tmp_array_limit_gb` is given, we use eager SDPA in the
    single token inference expression, independent of what kind of SDPA is
    used otherwise. Provide the size of temporary buffers in GB.
    """

    def __init__(
        self,
        model: LongContextInferenceModel,
        chunk_size: int,
        num_shards: int,
        shard_device: torch.device,
        kv_lens: Optional[List[int]] = None,
        recreate_graph: bool = False,
        eager_sdpa_tmp_array_limit_gb: Optional[float] = None,
    ):
        self._model = model
        self._driver = ShardedSingleTokenFastInferenceDriver(
            model=model.gpt_model,
            chunk_size=chunk_size,
            num_shards=num_shards,
            shard_device=shard_device,
            kv_lens=kv_lens,
            eager_sdpa_tmp_array_limit_gb=eager_sdpa_tmp_array_limit_gb,
        )
        self._recreate_graph = recreate_graph
        self._token_idx_since_last_update = None

    @property
    def model(self) -> LongContextInferenceModel:
        return self._model

    @property
    def device(self) -> torch.device:
        return self._driver.shard_device

    @property
    def num_hits(self) -> Dict[Tuple[int, int], int]:
        return self._driver.num_hits

    def _initialize_driver(self):
        self._driver.initialize(recreate_graph=self._recreate_graph)
        self._token_idx_since_last_update = []

    def reset(self):
        self._driver.reset()

    def process_prompt(self, prompt: torch.Tensor) -> torch.Tensor:
        logits = self._driver.process_prompt(prompt, self._model)
        self._initialize_driver()
        return logits

    def inference_for_token(self, token_idx: torch.Tensor) -> torch.Tensor:
        if self._driver.num_tokens_left_in_chunk == 0:
            self.update_model_with_remaining_tokens()
        self._token_idx_since_last_update.append(token_idx)
        return self._driver.forward(token_idx)

    def update_model_with_remaining_tokens(self):
        """
        Can be called to update `model` with tokens returned by
        :meth:`inference_for_token` since the last recent update due to the
        chunk being completed.

        """
        if self._token_idx_since_last_update:
            token_idx_since_last_update = torch.cat(
                [x.view(-1, 1) for x in self._token_idx_since_last_update],
                dim=-1,
            )
            self._driver.update(token_idx_since_last_update)
            self._token_idx_since_last_update = []


def create_single_token_inference(
    model: LongContextInferenceModel,
    chunk_size: Optional[int] = None,
    num_shards: Optional[int] = None,
    shard_device: Optional[torch.device] = None,
    kv_lens: Optional[List[int]] = None,
    recreate_graph: bool = False,
    eager_sdpa_tmp_array_limit_gb: Optional[float] = None,
) -> SingleTokenLongContextInference:
    """
    Factory function for :class:`SingleTokenLongContextInference` objects.
    Current choices are:

    - Default single token inference: :class:`DefaultSingleTokenInference`
    - Fast single token inference in chunks: :class:`FastSingleTokenInference`
    - Sharded fast single token inference in chunks:
      :class:`ShardedFastSingleTokenInference`. Use this if fast single token
      inference runs out of memory.

    Args:
        model: LongContextInferenceModel to run inference for
        chunk_size: Chunk size to use. Only for fast single token inference
        num_shards: Number of shards to use (must be >= 2). Only for sharded
            fast single token inference
        shard_device: GPU device to run inference on. Only for sharded fast
            single token inference
        kv_lens: See :class:`FastSingleTokenInference`
        recreate_graph: See :class:`FastSingleTokenInference`
        eager_sdpa_tmp_array_limit_gb: See :class:`FastSingleTokenInference`

    Returns:
        :class:`SingleTokenLongContextInference` to run inference with

    """
    if chunk_size is not None and chunk_size > 0:
        if num_shards is None or num_shards == 1:
            return FastSingleTokenInference(
                model=model,
                chunk_size=chunk_size,
                kv_lens=kv_lens,
                recreate_graph=recreate_graph,
                eager_sdpa_tmp_array_limit_gb=eager_sdpa_tmp_array_limit_gb,
            )
        else:
            if shard_device is None:
                raise ValueError("shard_device must be given if num_shards is used")
            return ShardedFastSingleTokenInference(
                model=model,
                chunk_size=chunk_size,
                num_shards=num_shards,
                shard_device=shard_device,
                kv_lens=kv_lens,
                recreate_graph=recreate_graph,
                eager_sdpa_tmp_array_limit_gb=eager_sdpa_tmp_array_limit_gb,
            )
    else:
        return DefaultSingleTokenInference(model)
