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

from keys_values.attention.sdpa_compile import (
    sdpa_for_flex_attention,
    sdpa_for_eager_attention,
)
from keys_values.attention.flex_attention import transform_len
from keys_values.distributed.clone_model import (
    create_model_shard_from_flat_vectors,
    get_flat_vectors_from_model,
    set_model_shard_from_flat_vectors,
)
from keys_values.distributed.model_factory import GPTShardCellBlock
from keys_values.generate.fast_infer import (
    SingleTokenInferenceKVCache,
    update_keys_values,
    check_and_modify_kv_lens,
    FastSingleTokenInference,
)
from keys_values.generate.single_token import (
    SingleTokenLongContextInference,
    DefaultSingleTokenInference,
)
from keys_values.kvcache.base import DefaultKVCache
from keys_values.kvcache.basics import KVCacheWithBuffers
from keys_values.kvcache.next_positions import NextPositionsMixin
from keys_values.kvcache.quant_buffers import QuantizedKVCacheBuffers
from keys_values.long_context import (
    LongContextInferenceModel,
    get_chunks_for_cells,
)
from keys_values.lora import GPT as GPTLoRA
from keys_values.model import GPT
from keys_values.utils import (
    index_to_3d,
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


class ShardedSingleTokenFastInferenceDriver:
    """
    Sharded version of :class:`SingleTokenFastInferenceDriver`. Inference for
    a single token is split into pieces, one for each model shard.

    Concepts:
    - In terms of chunks, policy decisions and buffer updates, the same applies
      as for :class:`SingleTokenFastInferenceDriver`
    - The complete model in `model` is stored on CPU. It is split into
      `num_shards` shards. If `config.n_layer % num_shards == 0`, all shards
      have the same number of layers. Otherwise, the top shard has less layers
      than the others.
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
        if num_shards < 2:
            raise ValueError(f"num_shards = {num_shards}, must be >= 2")
        self.model = model
        self.chunk_size = chunk_size
        self._eager_sdpa_tmp_array_limit_gb = eager_sdpa_tmp_array_limit_gb
        self.num_shards = num_shards
        self.shard_device = shard_device
        self.config = model.config
        self._shard_sizes = self.shard_sizes(self.config.n_layer, num_shards)
        self.is_lora = isinstance(model, GPTLoRA)
        self.cache_length = None
        self.batch_size = None
        self._next_positions = None
        self._pos_in_chunk = None
        # Number of tokens of the current chunk, see `_set_next_positions`
        self._num_in_chunk = None
        # `_keys_buffers, _values_buffers, _token_positions, _flat_vectors`
        # are stored on CPU
        self._keys_buffers = None
        self._values_buffers = None
        self._token_positions = None
        self._flat_vectors = None
        self._flat_vecs_lm_head = None
        self._flat_vecs_wte = None
        self._input_pos = None
        self._max_seq_length = None
        self._current_length = None
        self._current_kv_len = None
        self._check_init_args()
        self._kv_lens = check_and_modify_kv_lens(kv_lens, self.cache_length)
        self._orig_kv_caches = model.get_kv_caches()
        # `_sdpa`, `_kv_caches`, `_inference_graph`, `_model_shard` are created
        # with the first :meth:`initialize` call.
        # `_sdpa`, `_kv_caches` are dictionaries, mapping `kv_len` to variants.
        # `_inference_graph` is a dictionary, mapping `(kv_len, n_blocks)` to
        # variants, where `n_blocks` is the number of blocks of a shard (either
        # 1 or 2 different values).
        # `_model_shard` is a model shard on the device, whose weights are set
        # according to the different shards. This single object is used for all
        # shards in sequence
        self._sdpa = dict()
        self._kv_caches = dict()
        self._inference_graph = dict()
        self._model_shard = None
        self.num_hits: Dict[Tuple[int, int], int] = dict()

    @staticmethod
    def shard_sizes(n_layer: int, num_shards: int) -> List[int]:
        if num_shards > n_layer:
            raise ValueError(
                f"num_shards = {num_shards}, must be <= n_layer = {n_layer}"
            )
        max_size = n_layer // num_shards + int(n_layer % num_shards != 0)
        fin_size = n_layer - max_size * (num_shards - 1)
        return [max_size] * (num_shards - 1) + [fin_size]

    def _check_init_args(self):
        self.cache_length = None
        for block_idx, cache in enumerate(self.model.get_kv_caches()):
            if not isinstance(cache, NextPositionsMixin):
                raise TypeError(
                    f"Block {block_idx}: type(cache) = {type(cache)}, must inherit from NextPositionsMixin"
                )
            if not isinstance(cache, DefaultKVCache):
                raise TypeError(
                    f"Block {block_idx}: type(cache) = {type(cache)}, must inherit from DefaultKVCache"
                )
            if self.cache_length is None:
                self.cache_length = cache.cache_length
            elif cache.cache_length != self.cache_length:
                raise ValueError(
                    f"Block {block_idx}: cache_length = {cache.cache_length}, must all be the same (but also {self.cache_length})"
                )

    def _create_sdpa_and_caches(
        self,
        dtype: torch.dtype,
        device: torch.device,
    ):
        kv_len = self._current_kv_len
        q_shape = (
            self.batch_size,
            self.config.n_head,
            1,
            self.config.head_size,
        )
        kv_shape = (
            self.batch_size,
            self.config.n_query_groups,
            kv_len,
            self.config.head_size,
        )
        mha = self._orig_kv_caches[0].mha
        flexatt_args = mha.flexatt_args
        if flexatt_args is not None and self._eager_sdpa_tmp_array_limit_gb is None:
            # SDPA is FlexAttention
            if flexatt_args.kv_lens is None:
                raise IndexError("flexatt_args.kv_lens must be set")
            self._sdpa[kv_len] = sdpa_for_flex_attention(
                flexatt_args=flexatt_args,
                q_shape=q_shape,
                kv_shape=kv_shape,
                device=device,
                dtype=dtype,
                is_prefill=False,
            )
        else:
            # SDPA is eager implementation
            tmp_array_limit_gb = (
                2
                if self._eager_sdpa_tmp_array_limit_gb is None
                else self._eager_sdpa_tmp_array_limit_gb
            )
            self._sdpa[kv_len] = partial(
                sdpa_for_eager_attention,
                tmp_array_limit_gb=tmp_array_limit_gb,
            )
        # These KV caches are re-used for each shard
        max_n_blocks = self._shard_sizes[0]
        max_batch_size = self._orig_kv_caches[0].max_batch_size
        self._kv_caches[kv_len] = [
            SingleTokenInferenceKVCache(
                config=self.config,
                max_batch_size=max_batch_size,
                layer_idx=layer_idx,
                sdpa=self._sdpa[kv_len],
                dtype=dtype,
            )
            for layer_idx in range(max_n_blocks)
        ]

    def _kv_len_for_input_pos(self, input_pos) -> int:
        max_elem = self._kv_lens[-1]
        if input_pos >= max_elem:
            return max_elem
        else:
            return transform_len(input_pos + 1, self._kv_lens, "input_pos")

    def _compile_graph(self, recreate_graph: bool = False):
        kv_len = self._current_kv_len
        assert kv_len is not None  # Sanity check
        fst_cache = self._orig_kv_caches[0]
        batch_size = fst_cache.batch_size
        device = fst_cache.device
        dtype = fst_cache.dtype
        if (
            device is not None
            and dtype is not None
            and (
                self._inference_graph.get(kv_len) is None
                or recreate_graph
                or self.batch_size is None
                or self.batch_size != batch_size
            )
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

    def _release_replica(self):
        """
        Drops all references to the replica buffers: ours, and those which
        the caches of the inference graphs keep from their most recent call.
        """
        self._keys_buffers = None
        self._values_buffers = None
        for caches in self._kv_caches.values():
            for cache in caches:
                cache.release_buffers()

    def _copy_from_caches(self):
        kv_len = self._current_kv_len
        assert kv_len is not None  # Sanity check
        kv_caches = self._orig_kv_caches
        tp_parts = []
        # `diff > 0`: Needs padding
        input_pos = kv_caches[0].input_pos
        self._current_length = min(input_pos, self.cache_length)
        diff = kv_len - self._current_length
        assert diff >= 0  # Sanity check
        i_kwargs = None
        # The replica is as large as the KV cache buffers of all layers, so
        # there must not be two of them at any time. If the buffers we have
        # are of the right size (the normal case: `kv_len` did not change),
        # they are overwritten in place. Otherwise, they are released before
        # new ones are allocated.
        keys_buffers = self._keys_buffers
        values_buffers = self._values_buffers
        for layer_idx, cache in enumerate(kv_caches):
            _tp = cache.token_positions()
            if i_kwargs is None:
                i_kwargs = dict(dtype=_tp.dtype, device=_tp.device)
            if diff > 0:
                _tp = torch.cat(
                    (
                        _tp,
                        index_to_3d(
                            torch.arange(
                                self._current_length,
                                kv_len,
                                **i_kwargs,
                            ),
                            *_tp.shape[:2],
                        ),
                    ),
                    dim=-1,
                )
            else:
                _tp = _tp.clone()
            tp_parts.append(_tp.unsqueeze(0))
            k_and_v = cache.get_keys_values()
            _k = k_and_v.keys()
            _v = k_and_v.values()
            length = _k.shape[2]
            assert length + diff == kv_len, (_k.shape, diff, kv_len)
            assert _v.shape[2] == length, (_v.shape, length)
            if layer_idx == 0:
                shape = (len(kv_caches),) + _k.shape[:2] + (kv_len,)
                k_shape = shape + _k.shape[3:]
                v_shape = shape + _v.shape[3:]
                reuse = (
                    keys_buffers is not None
                    and keys_buffers.shape == k_shape
                    and values_buffers.shape == v_shape
                    and keys_buffers.dtype == _k.dtype
                    and keys_buffers.device == _k.device
                )
                if not reuse:
                    keys_buffers = None
                    values_buffers = None
                    self._release_replica()
                    keys_buffers = torch.empty(
                        k_shape, dtype=_k.dtype, device=_k.device
                    )
                    values_buffers = torch.empty(
                        v_shape, dtype=_v.dtype, device=_v.device
                    )
            # Copying captures the data of this layer now. This matters,
            # because `DequantizedKVCacheBuffers.k_buff` is shared across
            # layers: the next iteration overwrites it.
            keys_buffers[layer_idx, :, :, :length].copy_(_k)
            values_buffers[layer_idx, :, :, :length].copy_(_v)
            if diff > 0:
                # Padding: NaN for keys, see :class:`SingleTokenInferenceKVCache`
                keys_buffers[layer_idx, :, :, length:].fill_(torch.nan)
                values_buffers[layer_idx, :, :, length:].zero_()
        self._keys_buffers = keys_buffers
        self._values_buffers = values_buffers
        self._token_positions = torch.cat(tp_parts, dim=0)
        if self._input_pos is None:
            self._input_pos = torch.zeros((1,), **i_kwargs)
        self._input_pos[0] = input_pos
        if self._max_seq_length is None:
            self._max_seq_length = torch.zeros((1,), **i_kwargs)
        self._max_seq_length[:] = self.model.max_seq_length.item()

    def _set_next_positions(self):
        """
        Sets `_next_positions` from current caches.

        """
        kv_len = self._current_kv_len
        assert kv_len is not None  # Sanity check
        # Must not extend beyond buffer length: If the buffer is not full,
        # the chunk ends once it is
        num = self.chunk_size
        if self._current_length < kv_len:
            num = min(num, kv_len - self._current_length)
        parts = [
            cache.next_positions_ext(num).clone().unsqueeze(0)
            for cache in self._orig_kv_caches
        ]
        shapes = {tuple(p.shape) for p in parts}
        if len(shapes) > 1:
            raise IndexError(
                f"next_positions: Shapes must be the same for all layers, but: {shapes}"
            )
        self._next_positions = torch.cat(parts, dim=0)
        # `next_positions_ext` can return more than `num` positions (H2O with
        # a grace period appends the grace positions), or fewer. Only the
        # first `num` are write positions for the tokens of the chunk.
        self._num_in_chunk = min(num, self._next_positions.shape[-1])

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

    def initialize(self, recreate_graph: bool = False):
        """
        This method initializes the object, in that current KV cache buffers
        are replicated into tensor nodes, and the single token inference
        graph is built and compiled.

        Args:
            recreate_graph: If `True`, the graph is recompiled even if the
                batch size stays the same. Use this if model weights change.
                Note: The same graph can be used for sequence batches of
                different lengths.

        """
        if self._flat_vectors is None or self._model_shard is None:
            raise IndexError(
                "Flat vectors and model shard must be initialized before. "
                "Call 'process_prompt' before calling 'initialize'."
            )
        fst_cache = self._orig_kv_caches[0]
        batch_size = fst_cache.batch_size
        input_pos = fst_cache.input_pos
        if input_pos <= 0:
            raise IndexError("Must have input_pos > 0")
        for cache in self._orig_kv_caches:
            assert cache.input_pos == input_pos, (
                cache.input_pos,
                input_pos,
            )
            assert cache.batch_size == batch_size, (
                cache.batch_size,
                batch_size,
            )
            assert cache.device is not None
            assert cache.dtype is not None

        # Compile graph if not yet done before, or if batch size has changed.
        # This is also where `self.batch_size` is updated if it changed, or if
        # it is still `None`.
        self._current_kv_len = self._kv_len_for_input_pos(input_pos)
        self._compile_graph(recreate_graph)
        # Copy buffers/indexes from current caches and set `next_positions`
        self._copy_from_caches()
        self._set_next_positions()
        self._pos_in_chunk = 0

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

    def forward(self, token_idx: torch.Tensor) -> torch.Tensor:
        """
        Inference for batch of single tokens, using the compiled graph.
        Works only if `num_tokens_left_in_chunk > 0`. If the chunk has
        been processed, call :meth:`update`.

        Args:
            token_idx: Batch of single tokens, `(batch_size, 1)`

        Returns:
              Logits for single token batch

        """
        if self.num_tokens_left_in_chunk <= 0:
            raise IndexError(f"Call 'update' for another {self.chunk_size} tokens")
        if token_idx.shape != (self.batch_size, 1):
            raise ValueError(
                f"token_idx.shape = {token_idx.shape}, must be {(self.batch_size, 1)}"
            )
        kv_len = self._current_kv_len
        assert kv_len is not None  # Sanity check
        cp = self._pos_in_chunk
        next_positions = self._next_positions[:, :, :, cp : (cp + 1)].to(
            device=self.shard_device
        )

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

        self._input_pos[0] += 1
        self._pos_in_chunk += 1
        if self._current_length < self.cache_length:
            self._current_length += 1
        return logits

    @property
    def num_tokens_left_in_chunk(self) -> int:
        assert self._token_positions is not None
        kv_len = self._current_kv_len
        assert kv_len is not None  # Sanity check
        # The length of the chunk is fixed when it starts. It must not be
        # recomputed from `_current_length` here: once the buffer is full,
        # the cap `kv_len - _current_length` would no longer apply, and the
        # chunk would run on beyond the buffer becoming full. The update
        # after the chunk would then pass more tokens to the KV caches than
        # they have free slots.
        return self._num_in_chunk - self._pos_in_chunk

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
        """
        Does most of the work of :meth:`update`, but also of
        :meth:`process_prompt` for one cell range.

        Args:
            token_idx: New token indices, `(batch_size, num)`
            do_logits: If `True`, we compute logits after the final layer
            chunk_ranges: Optional list of ``(rel_start, rel_end)`` pairs
                within `token_idx`.  Forwarded to :meth:`_update_single_shard`
                to process each chunk separately (required when a cell contains
                more tokens than ``max_prefill_length``).

        Returns:
            Output embeddings of final layer, or logits

        """
        if token_idx.ndim != 2 or token_idx.shape[0] != self.batch_size:
            raise ValueError(
                f"token_idx.shape = {token_idx.shape}: Must be 2D and first axis {self.batch_size}"
            )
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

    def update(self, token_idx: torch.Tensor):
        """
        Runs forward pass `model.forward` with tokens `token_idx`. Afterwards,
        `_next_positions` is updated from the KV caches. These indexes cover
        the next `chunk_size` tokens. The default use case is to call this
        method once `num_tokens_left_in_chunk == 0`, passing the `num_chunks`
        tokens which have been sampled for the chunk. But this method can be
        called also if `num_tokens_left_in_chunk > 0`, and `token_idx` can
        have a length different from `chunk_size - num_tokens_left_in_chunk`.

        Note: Importantly, this update of KV cache states is not the same as
        what is obtained by single token updates done with each :meth:`forward`
        call, for several reasons:
        - The KV cache buffers may use quantization, whereas the replicas
          updated in :meth:`forward` are exact
        - More important: A sequence of `chunk_size` single token updates is
          not the same as a single update with `chunk_size` tokens (i.e., what
          is done here)

        Args:
            token_idx: New token indices, `(batch_size, num)`

        """
        prev_kv_len = self._current_kv_len
        self._update_internal(token_idx, do_logits=False)
        # Copy new buffer/index contents from caches, set `next_positions`.
        # If `kv_len` changes, a graph may have to be compiled.
        if self._current_kv_len != prev_kv_len:
            self._compile_graph()
        self._copy_from_caches()
        self._set_next_positions()
        self._pos_in_chunk = 0

    def reset(self):
        self._current_kv_len = None
        self._sdpa = dict()
        self._kv_caches = dict()
        self._inference_graph = dict()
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
