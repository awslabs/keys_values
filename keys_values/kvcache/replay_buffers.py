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
from dataclasses import dataclass
from typing import List, Optional, Tuple, Dict, Union, Any

import torch

from keys_values.attention import KeysAndValues
from keys_values.kvcache.buffers import (
    KVCacheBuffers,
    PositionsType,
    KVCacheBuffersParams,
)
from keys_values.kvcache.quant_buffers import (
    QuantizedKVCacheBuffers,
    TestingKVCacheBuffers,
    QuantizedBuffersType,
    DequantizedKVCacheBuffers,
)
from keys_values.kvcache.quantize.quantization import Quantizer
from keys_values.model import GPT
from keys_values.utils import expand_index, is_index_1d


@dataclass(frozen=True)
class ScatterInformation:
    index: PositionsType
    key: torch.Tensor
    value: torch.Tensor

    def __post_init__(self):
        setups = (("key", 4), ("value", 4))
        is_tuple = isinstance(self.index, tuple)
        if is_tuple:
            start, end = self.index
            if not (0 <= start < end):
                raise ValueError(f"{self.index}: Must be start < end")
        else:
            setups += (("index", 3),)
        for name, ndim in setups:
            if getattr(self, name).ndim != ndim:
                raise ValueError(f"{name} must have {ndim} dimensions")
        if not is_tuple and self.key.shape[:-1] != self.index.shape:
            raise ValueError(
                f"index.shape = {self.index.shape}, key.shape = {self.key.shape}: Not compatible"
            )
        if self.value.shape != self.key.shape:
            raise ValueError(
                f"key.shape = {self.key.shape}, value.shape = {self.value.shape}: Must be the same"
            )

    @property
    def head_size(self) -> int:
        return self.key.shape[-1]

    def _get_index(self) -> torch.Tensor:
        if is_index_1d(self.index):
            index = self.index[0, 0, :]
        else:
            index = expand_index(self.index, self.head_size)
        return index

    def apply(self, keys: torch.Tensor, values: torch.Tensor):
        if (
            keys.ndim != 4
            or keys.shape[:2] != self.key.shape[:2]
            or keys.shape[-1] != self.head_size
        ):
            raise ValueError(
                f"keys.shape = {keys.shape}, key.shape = {self.key.shape}: Not compatible"
            )
        if values.shape != keys.shape:
            raise ValueError(
                f"values.shape = {values.shape}, key.shape = {self.key.shape}: Not compatible"
            )
        if isinstance(self.index, tuple):
            start, end = self.index
            keys[:, :, start:end, :] = self.key
            values[:, :, start:end, :] = self.value
        else:
            index = self._get_index()
            if is_index_1d(self.index):
                keys[:, :, index, :] = self.key
                values[:, :, index, :] = self.value
            else:
                keys.scatter_(2, index, self.key)
                values.scatter_(2, index, self.value)


def _slot_runs(index: PositionsType, num: int) -> List[Tuple[int, int, int]]:
    """
    Args:
        index: Slot positions of an update, `(start, end)` or an index of shape
            `(batch_size, n_query_groups, n)` which is the same for all batch
            entries and heads
        num: Only the first `num` positions are used

    Returns:
        List of `(start, end, offset)`, where slots `range(start, end)`
        receive entries `range(offset, offset + end - start)` of the update

    """
    if isinstance(index, tuple):
        start = index[0]
        return [(start, start + num, 0)] if num > 0 else []
    if not is_index_1d(index):
        raise NotImplementedError(
            "Updates must use the same slots for all batch entries and heads"
        )
    # Index tensors only arise when the slots wrap around the end of the
    # cache, so this transfer to the host is rare
    slots = index[0, 0, :num].tolist()
    result = []
    offset = 0
    for pos in range(1, num + 1):
        if pos == num or slots[pos] != slots[pos - 1] + 1:
            result.append((slots[offset], slots[pos - 1] + 1, offset))
            offset = pos
    return result


class ReplayKVCacheBuffers(KVCacheBuffers):
    """
    Wrapper around :class:`QuantizedKVCacheBuffers`, drives efficient token
    generation.

    A prompt has been processed into a list of quantized cache buffers,
    which use a common :class:`DequantizedKVCacheBuffers`. As tokens are
    generated, we store the `q_len=1` updates here in terms of `scatter`
    operations. Each time the buffer contents are required, we compute them
    by de-quantization from the base buffers, then replaying all the stored
    updates in sequence.

    This works for generating a limited number of tokens. We need to loop
    through all layers for each token, but cannot store all de-quantized
    buffers in GPU memory. Small scatter operations (`q_len=1`) are faster
    than full de-quantization and quantization.

    After a certain number of tokens have been generated, it makes sense
    to update the :class:`QuantizedKVCacheBuffers` buffers.
    """

    def __init__(self, quant_buffers: QuantizedBuffersType):
        """
        Args:
            quant_buffers: Base buffers, on top of which we track additional
                small updates.
        """

        cache_length = quant_buffers.cache_length
        if not quant_buffers.buffers_are_allocated:
            raise ValueError("quant_buffers must have allocated buffers")
        super().__init__(
            quant_buffers.dequant_buffers.get_params(),
            cache_length,
        )
        self.quant_buffers = quant_buffers
        self._updates: List[ScatterInformation] = []
        self._last_recent_replay_len = -1
        self._base_has_been_updated = False
        self.batch_size = quant_buffers.batch_size
        self.current_length = quant_buffers.current_length
        self.cache_length = quant_buffers.cache_length
        self._is_testing = isinstance(quant_buffers, TestingKVCacheBuffers)

    @property
    def base_has_been_updated(self) -> bool:
        return self._base_has_been_updated

    @property
    def dequant_buffers(self) -> DequantizedKVCacheBuffers:
        return self.quant_buffers.dequant_buffers

    @property
    def device(self) -> Optional[torch.device]:
        return self.quant_buffers.device

    @property
    def buffers_are_allocated(self) -> bool:
        if not self.quant_buffers.buffers_are_allocated:
            raise ValueError("quant_buffers must have allocated buffers")
        return True

    @property
    def quantizer_k(self) -> Optional[Quantizer]:
        return None if self._is_testing else self.quant_buffers.quantizer_k

    @property
    def quantizer_v(self) -> Optional[Quantizer]:
        return None if self._is_testing else self.quant_buffers.quantizer_v

    @property
    def block_idx(self) -> int:
        return self.quant_buffers.block_idx

    @property
    def debug_label(self) -> str:
        return self.quant_buffers.debug_label

    def _replay_updates(self):
        if not self.dequant_buffers.buffers_are_allocated:
            raise ValueError("dequant_buffers must have allocated buffers")
        keys = self.dequant_buffers.k_buff[: self.batch_size, ...]
        values = self.dequant_buffers.v_buff[: self.batch_size, ...]
        for scat_info in self._updates:
            scat_info.apply(keys, values)
        self._last_recent_replay_len = len(self._updates)

    def _need_to_replay(self) -> bool:
        return (not self.dequant_buffers._quantized_cache is self) or (
            len(self._updates) != self._last_recent_replay_len
        )

    def get_slots(
        self,
        positions: PositionsType,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        self.quant_buffers._assert_buffers_allocated()
        if self._need_to_replay():
            # TODO: Could use `self.quant_buffers` here?
            self.dequant_buffers.set_quantized_cache(self)
            self._replay_updates()
        return self.dequant_buffers.get_slots(positions)

    def _forward(
        self,
        positions: PositionsType,
        key: torch.Tensor,
        value: torch.Tensor,
    ) -> KeysAndValues:
        self.quant_buffers._assert_buffers_allocated()
        if self._need_to_replay():
            # TODO: Could use `self.quant_buffers` here?
            self.dequant_buffers.set_quantized_cache(self)
            self._replay_updates()
        keys = self.dequant_buffers.k_buff[: self.batch_size, ...]
        values = self.dequant_buffers.v_buff[: self.batch_size, ...]
        scat_info = ScatterInformation(
            index=positions,
            key=key,
            value=value,
        )
        scat_info.apply(keys, values)
        self._updates.append(scat_info)
        return self.dequant_buffers.get_keys_values()

    def _get_slots(self, positions: PositionsType) -> Tuple[torch.Tensor, torch.Tensor]:
        if not self._is_testing:
            raise NotImplementedError
        return self.quant_buffers._get_slots(positions)

    def _set_slots(
        self, positions: PositionsType, key: torch.Tensor, value: torch.Tensor
    ):
        if not self._is_testing:
            raise NotImplementedError
        self.quant_buffers._set_slots(positions, key, value)

    def drop_association(self):
        self.dequant_buffers.set_quantized_cache(None)

    def update_base_buffers(self):
        """
        Updates base buffers `quant_buffers` by scatter updates in
        `_updates`. The latter list is emptied.

        """
        for scat_info in self._updates:
            self.quant_buffers.set_slots(
                scat_info.index,
                scat_info.key,
                scat_info.value,
            )
        self.quant_buffers.write_back()
        self.current_length = self.quant_buffers.current_length
        self._updates = []
        self._base_has_been_updated = True

    @property
    def num_updated_tokens(self) -> int:
        """
        Returns:
            Number of tokens for which updates are stored

        """
        return sum(scat_info.key.shape[2] for scat_info in self._updates)

    def commit_prefix(self, num: int):
        """
        Writes the updates for the first `num` tokens into the base buffers
        `quant_buffers` and drops the updates for all later tokens. Afterwards,
        the base buffers are in the state of having received only these `num`
        tokens. These buffers here should not be used anymore.

        This is needed for speculative decoding: draft tokens are inserted as
        tentative updates, and only the ones accepted by the target model are
        kept, see :meth:`TentativeKVCacheUpdates.keep`.
        :meth:`update_base_buffers` would write all of them.

        Different to :meth:`update_base_buffers`, the new entries are quantized
        directly into the slots they occupy, without de-quantizing the base
        buffers first. Slots of dropped tokens are not touched. This requires
        updates whose index is the same for all batch entries and heads, as
        created by :class:`DenseKVCache` and
        :class:`LastRecentlyInsertedKVCache`.

        Args:
            num: Number of tokens to keep, in `[0, num_updated_tokens]`

        """
        total = self.num_updated_tokens
        if not (0 <= num <= total):
            raise ValueError(f"num = {num}, must be in [0, {total}]")
        if self._is_testing:
            raise NotImplementedError("commit_prefix is not supported for test buffers")
        base = self.quant_buffers
        dequant = self.dequant_buffers
        # The de-quantized buffer must not keep content of these buffers or
        # the base, which is stale after this. Normally, it is associated with
        # some replay buffers, and the next access to the base re-associates
        # it anyway, so this is a safeguard. Dropping the association writes
        # back pending changes first
        if dequant._quantized_cache is self or dequant._quantized_cache is base:
            dequant.set_quantized_cache(None)
        num_left = num
        for scat_info in self._updates:
            if num_left == 0:
                break
            num_scat = min(scat_info.key.shape[2], num_left)
            for start, end, offset in _slot_runs(scat_info.index, num_scat):
                for quantizer, values in (
                    (base.quantizer_k, scat_info.key),
                    (base.quantizer_v, scat_info.value),
                ):
                    quantizer.quantize(
                        start,
                        end,
                        values[:, :, offset : (offset + end - start), :].to(
                            dtype=base.dtype
                        ),
                        block_idx=base.block_idx,
                    )
            num_left -= num_scat
        base.current_length = min(base.cache_length, base.current_length + num)
        self.current_length = base.current_length
        self._updates = []
        self._base_has_been_updated = num > 0

    def _deallocate(self):
        self._updates = []
        self.current_length = self.quant_buffers.current_length

    @staticmethod
    def _raise_error(name: str):
        raise NotImplementedError(f"Cannot call '{name}' for replay buffers")

    def _allocate_buffers(
        self,
        device: Optional[torch.device] = None,
    ):
        self._raise_error("_allocate_buffers")

    def set_slots(
        self,
        positions: PositionsType,
        key: torch.Tensor,
        value: torch.Tensor,
    ):
        self._raise_error("set_slots")

    def write_back(self):
        self._raise_error("write_back")

    def get_keys_values(self) -> Optional[KeysAndValues]:
        self._raise_error("get_keys_values")

    def _prefill(self, key: torch.Tensor, value: torch.Tensor):
        self._raise_error("_prefill")

    def size_estimate(self) -> Tuple[int, Dict[str, int]]:
        self._raise_error("size_estimate")

    @staticmethod
    def size_estimate_apriori(
        params: KVCacheBuffersParams,
        **kwargs,
    ) -> Tuple[int, Dict[str, int]]:
        ReplayKVCacheBuffers._raise_error("size_estimate_apriori")


class KVCacheWithBuffersState:
    """
    Represents the state of a KV cache whose driver is of type
    :class:`KVCacheDriverWithBuffers`.

    Part of the state is not variable. This is used for validation, to avoid
    that :meth:`KVCacheDriverWithBuffers.switch_buffers` introduces mistakes.
    The remaining fields are variable, overwriting state variables when calling
    `switch_buffers`.

    Note: Subclasses depend on the KV cache policy, while the base class fields
    describe the driver. :meth:`KVCachePolicy.get_state` receives a
    :class:`KVCacheDriverWithBuffersState` object as argument, in order to
    populate fields the policy does not have.
    """

    def __init__(
        self,
        n_head: int,
        n_query_groups: int,
        head_size: int,
        max_batch_size: int,
        cache_length: int,
        block_idx: int,
        dtype: Optional[torch.dtype],
        device: Optional[torch.device],
        input_pos: int,
    ):
        self.n_head = n_head
        self.n_query_groups = n_query_groups
        self.head_size = head_size
        self.max_batch_size = max_batch_size
        self.cache_length = cache_length
        self.block_idx = block_idx
        self.dtype = dtype
        self.device = device
        self.input_pos = input_pos

    def _is_compatible(
        self,
        state_or_buffers: Union["KVCacheWithBuffersState", KVCacheBuffers],
        extra_names: Optional[Tuple[str, ...]] = None,
    ) -> Optional[str]:
        """
        Checks whether `self` and `state` are the same in all non-variable
        fields.

        Args:
            state_or_buffers: State or buffers to compare with

        Returns:
            Name of field with different values, or `None` if all values are
            the same.

        """
        names = (
            "n_query_groups",
            "head_size",
            "max_batch_size",
            "cache_length",
            "dtype",
        )
        if not isinstance(state_or_buffers, KVCacheBuffers):
            names += (
                "n_head",
                "block_idx",
                "device",
            )
            if extra_names is not None:
                names += extra_names
        for name in names:
            if getattr(self, name) != getattr(state_or_buffers, name):
                return name
        return None

    def is_compatible(
        self,
        state_or_buffers: Union["KVCacheWithBuffersState", KVCacheBuffers],
    ) -> Optional[str]:
        return self._is_compatible(state_or_buffers)

    def _base_kwargs_for_clone(self) -> Dict[str, Any]:
        return dict(
            n_head=self.n_head,
            n_query_groups=self.n_query_groups,
            head_size=self.head_size,
            max_batch_size=self.max_batch_size,
            cache_length=self.cache_length,
            block_idx=self.block_idx,
            dtype=self.dtype,
            device=self.device,
            input_pos=self.input_pos,
        )

    def clone(self) -> "KVCacheWithBuffersState":
        return KVCacheWithBuffersState(**self._base_kwargs_for_clone())


class ModelForTokenGeneration:
    """
    Wraps a model to be used for token generation at some point. The cache
    updates during token generation are temporary and dealt with by
    :class:`ReplayKVCacheBuffers`.

    Main use cases:

    * Compute sample-based metric and loss function, without having to
      process the prompt several times
    * Generate several token sequences completing the same prompt

    Say you want to generate tokens, in order to compute a sample-based
    metric, and compute a loss function afterwards, but process the inputs
    only once:

    ```
        # Model must be in eval mode for mode parameter to work
        model.eval()
        # Process prompt part of input_ids, excluding the postfix aligned
        # with targets.
        logits = model(input_ids, targets, mode="inputs")
        gen_wrapper = ModelForTokenGeneration(model.gpt_model)
        # Switch into token generation mode, switching in replay buffers which
        # use the original quantized buffers as base, to be restored below.
        gen_wrapper.switch_status(True)

        # Call keys_values.generate.base.batched_generate_fn for token
        # generation, passing prompts=logits (the already-computed logits),
        # input_pos set to the number of tokens processed above,
        # deallocate_cache_buffers=False, and max_returned_tokens set to the
        # number of tokens to generate (excluding the prompt).

        # Switch back to standard mode. Original buffers are put back in, and
        # the cache states are restored.
        gen_wrapper.switch_status(False)
        # Process the remainder of input_ids and targets (aligned part) and
        # compute the loss value.
        loss_value = model(input_ids, targets, mode="targets")
    ```

    You can generate different token sequences extending the inputs, by calling
    `gen_wrapper.switch_status(False)` and `gen_wrapper.switch_status(True)`
    several times.
    """

    def __init__(self, gpt_model: GPT):
        from keys_values.kvcache.new.factory import extract_buffers

        if not gpt_model.are_kv_caches_assigned():
            raise ValueError("gpt_model must have assigned kv_caches")
        for layer_idx, cache in enumerate(gpt_model.get_kv_caches()):
            buffer = extract_buffers(cache)
            if buffer is None:
                raise ValueError(
                    f"Cache for layer {layer_idx} does not maintain kv_buffers"
                )
            if not isinstance(buffer, (QuantizedKVCacheBuffers, TestingKVCacheBuffers)):
                raise ValueError(
                    f"Cache for layer {layer_idx} does not have buffers of type QuantizedKVCacheBuffers"
                )
        self.gpt_model = gpt_model
        self.is_token_generating = False
        self._cache_states = None

    def switch_status(self, token_generating: bool):
        from keys_values.kvcache.new.factory import extract_buffers

        if token_generating == self.is_token_generating:
            return
        buffers = [extract_buffers(cache) for cache in self.gpt_model.get_kv_caches()]
        if token_generating:
            # False -> True: Switch in replay buffers
            self._cache_states = []
            for cache, buffer in zip(
                self.gpt_model.get_kv_caches(),
                buffers,
            ):
                self._cache_states.append(cache.get_state())
                cache.switch_buffers(ReplayKVCacheBuffers(buffer))
        else:
            # True -> False: Switch back to base buffers
            assert (
                self._cache_states is not None
                and len(self._cache_states) == self.gpt_model.config.n_layer
            )
            if any(buffer.base_has_been_updated for buffer in buffers):
                raise IndexError(
                    "At least one of the base KV cache buffers have been "
                    "updated. Cannot switch status back."
                )
            for cache, buffer, state in zip(
                self.gpt_model.get_kv_caches(),
                buffers,
                self._cache_states,
            ):
                cache.switch_buffers(
                    new_buffers=buffer.quant_buffers,
                    cache_state=state,
                )
            self._cache_states = None
        self.is_token_generating = token_generating
