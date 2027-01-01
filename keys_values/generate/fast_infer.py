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
from typing import Optional, Tuple, List, Dict

import torch

from keys_values.attention.attention_utils import (
    range_from_input_pos,
    InputPosType,
)
from keys_values.attention.sdpa_compile import (
    SDPAExpression,
    sdpa_for_flex_attention,
    sdpa_for_eager_attention,
)
from keys_values.attention.flex_attention import transform_len
from keys_values.attention.sdpa_op import scatter_on_buffers
from keys_values.config import Config
from keys_values.generate.single_token import SingleTokenLongContextInference
from keys_values.kvcache.base import KVCache, DefaultKVCache
from keys_values.kvcache.next_positions import NextPositionsMixin
from keys_values.long_context import LongContextInferenceModel
from keys_values.model import GPT
from keys_values.rope_utils import ContextWidthType
from keys_values.utils import index_to_3d


def update_keys_values(
    keys: torch.Tensor,
    values: torch.Tensor,
    next_positions: torch.Tensor,
    new_key: torch.Tensor,
    new_value: torch.Tensor,
    in_place: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    num = new_key.shape[-2]
    index = next_positions
    if index.shape[-1] > num:
        assert index.shape[-1] == num + 1, (index.shape, num)
        positions = index[..., num:]
        index = index[..., :num]
    else:
        if index.shape[-1] < num:
            raise ValueError(
                f"Number of tokens {num} != {index.shape[-1]} = next_positions.shape[-1]"
            )
        positions = None
    result_keys, result_values = scatter_on_buffers(
        new_key,
        new_value,
        keys,
        values,
        index,
        positions=positions,
        in_place=in_place,
    )
    return result_keys, result_values, index, positions


class SingleTokenInferenceKVCache(KVCache):
    """
    Specific :class:`DefaultKVCache` implementation used to build the single
    token inference graph in :class:`SingleTokenFastInferenceDriver`. What is
    special here:

    - `cache_length` is the length of keys and values buffers. This can be
      equal to the cache length, or less (the latter being the "cat" case).
    - `input_pos > 0`: A prompt must have been processed. Note that we support
      `input_pos < cache_length` (cache not yet full), in which case `keys`
      must be set to NaN for slots `>= input_pos` in order for things
      to work out.
    - As long as `cache_length` is smaller than the real cache length (the
      "cat" case), we must have `input_pos + num <= cache_length` (this is not
      checked here). Namely, once `input_pos == cache_length`, we have to
      switch to a setup with larger buffers, until the full cache length is
      reached (the "scatter" case).
    - :meth:`forward` can be called once only, with the chunk size given by
      `next_positions` (for single token inference, this is 1).
    - :meth:`forward` appends `(new_key, new_value, new_token_positions)` to
      the `outputs` list passed to :meth:`initialize`: the new (extra) keys
      and values, and the updated token positions. KV buffers need to be
      updated outside (in place).

    Why a list, and not attributes of this object: :meth:`forward` runs
    inside the compiled graph of :func:`single_token_forward`. With PyTorch
    2.13, an attribute written on a module after the first `flex_attention`
    call of the traced function is lost (reading it afterwards gives the
    old value), so only the cache of the first layer would return its
    results. A list created in the traced function is not affected.
    """

    def __init__(
        self,
        config: Config,
        max_batch_size: int,
        layer_idx: int,
        sdpa: SDPAExpression,
        dtype: Optional[torch.dtype],
    ):
        super().__init__(
            config=config,
            max_batch_size=max_batch_size,
            cache_length=128,  # Bogus value: Set in :meth:`initialize`
            block_idx=layer_idx,
            dtype=dtype,
        )
        self._sdpa = sdpa
        self._device = None  # Unassigned so far
        self._orig_keys = None
        self._orig_values = None
        self._next_positions = None
        self._orig_token_positions = None
        self._input_pos = None
        self._scale_factor = None
        self._outputs = None

    def initialize(
        self,
        keys: torch.Tensor,
        values: torch.Tensor,
        token_positions: torch.Tensor,
        next_positions: torch.Tensor,
        input_pos: torch.Tensor,
        scale_factor: torch.Tensor,
        outputs: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    ):
        """
        Args:
            keys: Keys buffer,
                `(batch_size, n_query_groups, cache_length, head_size)`
            values: Values buffer, same shape as `keys`
            token_positions: Token positions for the slots of `keys`,
                `values`, `(batch_size, n_query_groups, cache_length)`
            next_positions: Slots the new tokens are written to
            input_pos: Position of the first new token, `(1,)`
            scale_factor: Scale factor for SDPA, `(1,)`
            outputs: :meth:`forward` appends its results
                `(new_key, new_value, new_token_positions)` to this list.
                The caller creates a new list for every forward pass over
                the model (see class docstring).

        """
        assert keys.ndim == 4
        batch_size, _, cache_length, _ = keys.shape
        # The cache length can be changed here
        self._cache_length = cache_length
        shape = (
            batch_size,
            self.config.n_query_groups,
            cache_length,
            self.config.head_size,
        )
        assert keys.shape == shape
        assert values.shape == shape
        assert token_positions.shape == shape[:-1]
        assert next_positions.shape[:-1] == token_positions.shape[:-1]
        if not torch.compiler.is_compiling() and input_pos.item() <= 0:
            raise ValueError(f"input_pos = {input_pos.item()}, must be positive")
        assert input_pos.ndim == 1 and input_pos.numel() == 1
        assert scale_factor.ndim == 1 and scale_factor.numel() == 1
        self._device = keys.device
        self._dtype = keys.dtype
        self._orig_keys = keys
        self._orig_values = values
        self._next_positions = next_positions
        self._orig_token_positions = token_positions
        self._input_pos = input_pos
        self._scale_factor = scale_factor
        self._outputs = outputs

    @property
    def device(self) -> Optional[torch.device]:
        return self._device

    def _check_is_initialized(self):
        if self._orig_keys is None:
            raise IndexError("Call 'initialize' first")

    def release_buffers(self):
        """
        Drops the references to the keys and values buffers passed to the
        most recent :meth:`initialize` call. They keep these buffers alive
        after the forward pass they were passed for.
        """
        self._orig_keys = None
        self._orig_values = None

    @property
    def batch_size(self) -> Optional[int]:
        self._check_is_initialized()
        return self._orig_keys.shape[0]

    @property
    def input_pos(self) -> InputPosType:
        self._check_is_initialized()
        return self._input_pos, False

    def token_positions(self) -> torch.Tensor:
        """
        Returns:
            Token positions passed to :meth:`initialize`. The positions
            updated by :meth:`forward` are appended to `outputs`.

        """
        self._check_is_initialized()
        return self._orig_token_positions

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        token_idx: torch.Tensor,
    ) -> torch.Tensor:
        self._check_is_initialized()
        num = token_idx.shape[-1]
        # Update of KV cache buffers
        updated_keys, updated_values, index, positions = update_keys_values(
            self._orig_keys,
            self._orig_values,
            self._next_positions,
            key,
            value,
            in_place=False,
        )
        # Update `token_positions`
        new_tps = index_to_3d(
            range_from_input_pos(
                self._input_pos,
                0,
                num,
                device=self._orig_token_positions.device,
                dtype=self._orig_token_positions.dtype,
            ),
            *self._orig_token_positions.shape[:2],
        )
        if positions is not None:
            new_tps = torch.cat(
                (
                    self._orig_token_positions.gather(-1, positions),
                    new_tps,
                ),
                dim=-1,
            )
            index = self._next_positions
        new_token_positions = self._orig_token_positions.scatter(
            -1,
            index,
            new_tps,
        )
        # Results go to the caller's list, not to attributes of this object
        # (see class docstring)
        self._outputs.append((key, value, new_token_positions))
        attn_outputs = self._sdpa(
            query,
            updated_keys,
            updated_values,
            new_token_positions,
            self._input_pos,
            self._scale_factor,
        )
        return attn_outputs.reshape(self.batch_size, num, -1)

    def set_seq_length(
        self,
        value: ContextWidthType,
    ) -> None:
        pass

    def max_forward_length(self) -> int:
        return self._cache_length


def single_token_forward(
    token_idx: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    token_positions: torch.Tensor,
    next_positions: torch.Tensor,
    input_pos: torch.Tensor,
    max_seq_length: torch.Tensor,
    model: GPT,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Expression to be compiled in :class:`SingleTokenFastInferenceDriver`.

    For the returned arguments, `new_key, new_value` are keys and values for
    the new tokens, shape `(n_layer, batch_size, n_query_groups, num, head_size)`,
    while `new_token_positions` is the updated index of the same shape as
    the `token_positions` input.

    Args:
        token_idx: New input tokens, `(batch_size, num)`
        keys: Keys buffers for all layers,
            `(n_layer, batch_size, n_query_groups, cache_length, head_size)`
        values: Values buffers for all layers,
            `(n_layer, batch_size, n_query_groups, cache_length, head_size)`
        token_positions: Indexes for all layers,
            `(n_layer, batch_size, n_query_groups, cache_length)`
        next_positions: Indexes for all layers,
            `(n_layer, batch_size, n_query_groups, num)`
        input_pos: Current input position as tensor, `(1,)`
        max_seq_length: Max sequence length as tensor, `(1,)`
        model: Model, whose KV caches are all
            :class:`SingleTokenInferenceKVCache` objects

    Returns:
         `logits, new_key, new_value, new_token_positions`

    """
    n_layer = keys.shape[0]
    config = model.config
    assert config.n_layer == n_layer
    model.set_max_seq_length(max_seq_length)

    # Ensure that `scale_factor` is a vector of the same dtype as the arguments.
    # Otherwise, this leads to bugs downstream
    scale_factor = torch.zeros((1,), dtype=keys.dtype, device=keys.device)
    scale_factor[:] = model.mha.pos_encoding.sdpa_scale_factor()
    # Initialize KV caches. Each cache appends its results to `outputs` in
    # its `forward`, so entries are in the order of layers
    outputs: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    kv_caches = model.get_kv_caches()
    for layer_idx, cache in enumerate(kv_caches):
        assert isinstance(cache, SingleTokenInferenceKVCache), f"{type(cache)}"
        cache.initialize(
            keys=keys[layer_idx],
            values=values[layer_idx],
            token_positions=token_positions[layer_idx],
            next_positions=next_positions[layer_idx],
            input_pos=input_pos,
            scale_factor=scale_factor,
            outputs=outputs,
        )

    # Run forward pass
    logits = model(token_idx)

    # Collect return arguments: One entry per layer
    if len(outputs) != n_layer:
        raise IndexError(
            f"KV caches returned {len(outputs)} results, must be {n_layer} "
            "(one 'forward' call per layer)"
        )
    new_key = torch.stack([out[0] for out in outputs], dim=0)
    new_value = torch.stack([out[1] for out in outputs], dim=0)
    new_token_positions = torch.stack([out[2] for out in outputs], dim=0)
    return logits, new_key, new_value, new_token_positions


def check_and_modify_kv_lens(
    kv_lens: Optional[List[int]],
    cache_length: int,
) -> List[int]:
    if kv_lens is None:
        result = [cache_length]
    else:
        if not all(x < y for x, y in zip(kv_lens[:-1], kv_lens[1:])):
            raise ValueError(f"kv_lens = {kv_lens}, must be increasing")
        if not all(0 < x <= cache_length for x in kv_lens):
            raise ValueError(
                f"kv_lens = {kv_lens}, entries must be in (0, {cache_length}]"
            )
        if kv_lens[-1] < cache_length:
            result = kv_lens + [cache_length]
            print(
                f"kv_lens must contain cache_length = "
                f"{cache_length}. Appending this value."
            )
        else:
            result = kv_lens.copy()
    return result


class SingleTokenFastInferenceDriverBase:
    """
    Abstract base class for fast single-token inference drivers. See
    :class:`SingleTokenFastInferenceDriver` for details.
    """

    def __init__(
        self,
        model: GPT,
        chunk_size: int,
        kv_lens: Optional[List[int]] = None,
        eager_sdpa_tmp_array_limit_gb: Optional[float] = None,
    ):
        self.model = model
        self.chunk_size = chunk_size
        self._eager_sdpa_tmp_array_limit_gb = eager_sdpa_tmp_array_limit_gb
        self.config = model.config
        self.cache_length = None
        self.batch_size = None
        self._next_positions = None
        self._pos_in_chunk = None
        # Number of tokens of the current chunk, see `_set_next_positions`
        self._num_in_chunk = None
        self._keys_buffers = None
        self._values_buffers = None
        self._token_positions = None
        self._input_pos = None
        self._max_seq_length = None
        self._current_length = None
        self._current_kv_len = None
        self._check_init_args()
        self._kv_lens = check_and_modify_kv_lens(kv_lens, self.cache_length)
        self._orig_kv_caches = model.get_kv_caches()
        # `_sdpa`, `_kv_caches`, `_inference_graph` are created with the first
        # :meth:`initialize` call. They are dictionaries, mapping `kv_len` to
        # variants. Sharing `_sdpa`, `_kv_caches` between different
        # `_inference_graph` entries would be possible, but would run the risk
        # of wrong assignments when graphs are really compiled (which happens
        # with the first usage).
        self._sdpa = dict()
        self._kv_caches = dict()
        self._inference_graph = dict()
        self.num_hits: Dict[int, int] = dict()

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
        # Number of KV cache objects provided by :meth:`_num_kv_caches`
        max_batch_size = self._orig_kv_caches[0].max_batch_size
        self._kv_caches[kv_len] = [
            SingleTokenInferenceKVCache(
                config=self.config,
                max_batch_size=max_batch_size,
                layer_idx=layer_idx,
                sdpa=self._sdpa[kv_len],
                dtype=dtype,
            )
            for layer_idx in range(self._num_kv_caches())
        ]

    def _num_kv_caches(self) -> int:
        """
        Returns:
            Number of :class:`SingleTokenInferenceKVCache` objects to create
            and assign to `self._kv_caches[kv_len]` in :meth:`_create_sdpa_and_caches`.

        """
        raise NotImplementedError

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
            self._compile_graph_internal(batch_size, device, dtype, kv_len)

    def _compile_graph_internal(
        self,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
        kv_len: int,
    ):
        raise NotImplementedError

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

    def _pre_initialize(self):
        pass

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
        self._pre_initialize()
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

    def _forward_internal(
        self,
        token_idx: torch.Tensor,
        kv_len: int,
        next_positions: torch.Tensor,
    ) -> torch.Tensor:
        raise NotImplementedError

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
        next_positions = self._next_positions[:, :, :, cp : (cp + 1)]

        logits = self._forward_internal(token_idx, kv_len, next_positions)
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

    def _update_internal(
        self,
        token_idx: torch.Tensor,
        do_logits: bool = False,
        chunk_ranges: Optional[List[Tuple[int, int]]] = None,
    ) -> torch.Tensor:
        """
        Does most of the work of :meth:`update`. Some subclasses use this
        to implement :meth:`process_prompt` as well (see
        :class:`ShardedSingleTokenFastInferenceDriver` for an example).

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
        raise NotImplementedError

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
        if token_idx.ndim != 2 or token_idx.shape[0] != self.batch_size:
            raise ValueError(
                f"token_idx.shape = {token_idx.shape}: Must be 2D and first axis {self.batch_size}"
            )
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


class SingleTokenFastInferenceDriver(SingleTokenFastInferenceDriverBase):
    """
    Driver for fast inference in a single new token. This is needed during
    token generation.

    Concepts:
    - Group single token calls into chunks of size `chunk_size`. All expensive
      computations are done at chunk boundaries only.
    - Use compiled graph (`torch.compile`) for the complete single token forward
      expression
    - Within a chunk, KV buffers are maintained as tensors on GPU and are not
      written back. If KV caches use quantization, this is not used.
    - Both writing back cache buffers and policy decisions (i.e., which slots to
      overwrite next) are done at chunk boundaries only.

    Choices:
    - The inference graph only returns the new keys, values. These are then
      used to update the KV buffers in place. This requires less GPU memory.
    - Once `chunk_size` tokens are sampled, we need to update the KV caches (not
      just the buffer nodes replicated here) and make decisions for the next
      `chunk_size` slots. This is done by running a normal forward pass through
      the model, updating internal states of caches as needed.
      An alternative would be to write back the buffer node replicas and change
      inner states according to the fixed decisions. We'd not have to recompute
      the updates then. But this would be difficult to support generically, and
      a chunk update of KV caches is cheap anyways.
      TODO: If the added time for the extra update is significant, we could
      explore this in the future.

    Usage (wrapped in :class:`FastSingleTokenInference`):
    - Pass GPT model and chunk size at construction. The graph is compiled if
      the KV caches of the model have allocated buffers already. Otherwise,
      graph compilation is delayed until the first :meth:`initialize` call.
    - Call :meth:`initialize` once the prompt for a new sequence batch has
      been processed and token generation is to be started.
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

    Example: All currently implemented KV cache policies support
    :meth:`next_positions_ext`, except
    :class:`SmartInitialLastRecentlyInsertedKVCache` only allows calling this
    method once all protected ranges have been set. Normally, these ranges are
    set with the first prefill call during prompt processing, so that the
    KV cache can be used here. But in odd cases, this may fail.

    The "cat" case (cache buffers not yet full):

    We allow the cache buffers not to be full when :meth:`initialize` is called.
    In this case, a chunk must end at `cache_length`. This case is tricky to
    implement, because the input shapes for the compute graph must not change.

    If `kv_lens` is given, we maintain different graphs, one for each value
    `kv_len`. The final entry must be `cache_length`, If `kv_lens` is not given,
    we use `kv_lens = [cache_length]`. For :meth:`forward` calls, we use cache
    buffers of length `kv_len`, the smallest entry in `kv_lens` so that
    `input_pos < kv_len`. NaN padding is done up to `kv_len` then. The effective
    chunk size is chosen such that the chunk ends at `kv_len`.

    - `_keys_buffers, _values_buffers, _token_positions`: Length is `kv_len`
    - We use masking: `keys_buffers` with NaN, `_values_buffers` with zero
    - We use SDPA kernels where NaN -> -infty before the softmax

    Choice of `kv_lens`: The more entries, the more graphs may be compiled.
    The different graphs share most of the GPU memory they use, so quite a
    number of them can be used. More graphs implies some overhead and spikes
    which could affect inference latency (if that is a problem for you, make
    sure to compile all graphs during some warm-up period). But more entries
    also mean less NaN padding, so faster generation when prompts are significantly
    shorter than the cache length.
    """

    def __init__(
        self,
        model: GPT,
        chunk_size: int,
        kv_lens: Optional[List[int]] = None,
        eager_sdpa_tmp_array_limit_gb: Optional[float] = None,
    ):
        super().__init__(model, chunk_size, kv_lens, eager_sdpa_tmp_array_limit_gb)

    def _num_kv_caches(self) -> int:
        """
        Returns:
            Number of :class:`SingleTokenInferenceKVCache` objects to create
            and assign to `self._kv_caches[kv_len]` in :meth:`_create_sdpa_and_caches`.

        """
        return len(self._orig_kv_caches)

    def _compile_graph_internal(
        self,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
        kv_len: int,
    ):
        # Compile the graph
        # Note: The real compilation takes place when the graph is used for
        # the first time, since only then the shapes of input arguments are
        # determined. This is why we don't have to create buffers here.
        self.batch_size = batch_size
        self._create_sdpa_and_caches(dtype=dtype, device=device)
        # Note: This assignment of caches to `model` is not sufficient,
        # since the graph is really only compiled upon first usage. See
        # :meth:`forward`.
        self.model.assign_kv_caches(self._kv_caches[kv_len])
        torch._dynamo.reset()
        torch.compiler.reset()
        self._inference_graph[kv_len] = torch.compile(
            partial(single_token_forward, model=self.model),
            fullgraph=True,
            dynamic=False,
        )
        self.model.assign_kv_caches(self._orig_kv_caches)  # Restore

    def _forward_internal(
        self,
        token_idx: torch.Tensor,
        kv_len: int,
        next_positions: torch.Tensor,
    ) -> torch.Tensor:
        assert self._keys_buffers.ndim == 5, self._keys_buffers.shape
        assert self._values_buffers.ndim == 5, self._values_buffers.shape
        assert self._token_positions.ndim == 4, self._token_positions.shape
        assert next_positions.ndim == 4, next_positions.shape
        assert (
            self._input_pos.ndim == 1 and self._input_pos.numel() == 1
        ), self._input_pos.shape
        assert token_idx.ndim == 2, token_idx.shape
        # This assignment of caches to `model` here is important. The compilation
        # of `inference_graph` may happen only here (JIT), and we need the right
        # caches to be assigned then.
        self.model.assign_kv_caches(self._kv_caches[kv_len])
        with torch.no_grad():
            logits, new_key, new_value, self._token_positions = self._inference_graph[
                kv_len
            ](
                token_idx=token_idx,
                keys=self._keys_buffers,
                values=self._values_buffers,
                token_positions=self._token_positions,
                next_positions=next_positions,
                input_pos=self._input_pos,
                max_seq_length=self._max_seq_length,
            )
        self.num_hits[kv_len] = self.num_hits.get(kv_len, 0) + 1
        # Update `_keys_buffers, _values_buffers` in-place.
        # This could probably be done with a single call for all layers.
        for block_idx in range(next_positions.shape[0]):
            update_keys_values(
                keys=self._keys_buffers[block_idx],
                values=self._values_buffers[block_idx],
                next_positions=next_positions[block_idx],
                new_key=new_key[block_idx],
                new_value=new_value[block_idx],
                in_place=True,
            )
        self.model.assign_kv_caches(self._orig_kv_caches)  # Restore
        return logits

    def _update_internal(
        self,
        token_idx: torch.Tensor,
        do_logits: bool = False,
        chunk_ranges: Optional[List[Tuple[int, int]]] = None,
    ):
        # Forward pass: Update all KV caches
        # Need to restore assignment to original caches first
        self.model.assign_kv_caches(self._orig_kv_caches)
        logits = self.model(token_idx)
        input_pos = self._orig_kv_caches[0].input_pos
        self._current_kv_len = self._kv_len_for_input_pos(input_pos)


class FastSingleTokenInference(SingleTokenLongContextInference):
    """
    Wraps :class:`SingleTokenFastInferenceDriver`. The driver object is
    created here.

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
        kv_lens: Optional[List[int]] = None,
        recreate_graph: bool = False,
        eager_sdpa_tmp_array_limit_gb: Optional[float] = None,
    ):
        self._model = model
        self._driver = SingleTokenFastInferenceDriver(
            model=model.gpt_model,
            chunk_size=chunk_size,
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
        return self._model.gpt_model.transformer.wte.weight.device

    @property
    def num_hits(self) -> Dict[int, int]:
        return self._driver.num_hits

    def _initialize_driver(self):
        self._driver.initialize(recreate_graph=self._recreate_graph)
        self._token_idx_since_last_update = []

    def reset(self):
        self._driver.reset()

    def process_prompt(self, prompt: torch.Tensor) -> torch.Tensor:
        logits = self._model(prompt, targets=None)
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
