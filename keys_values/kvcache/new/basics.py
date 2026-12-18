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
from dataclasses import dataclass, field
from typing import Union, List, Tuple, Optional, Dict, Literal

import torch

from keys_values.attention import KeysAndValues
from keys_values.attention.attention_utils import InputPosType, is_prefill
from keys_values.config import Config
from keys_values.kvcache.base import KVCache, KVCacheParams
from keys_values.kvcache.next_positions import NextPositionsMixin
from keys_values.rope_utils import ContextWidthType

PositionsNewEntriesType = Union[torch.Tensor, List[Tuple[torch.Tensor, int, int]]]


@dataclass(frozen=True)
class KVCacheReplayLogEntry:
    token_idx: torch.Tensor
    positions: Optional[PositionsNewEntriesType]


@dataclass(frozen=False)
class KVCacheReplayLog:
    entries: List[KVCacheReplayLogEntry] = field(default_factory=list)

    def __getitem__(self, item) -> KVCacheReplayLogEntry:
        return self.entries[item]

    def __len__(self) -> int:
        return sum(self.chunk_lens())

    def chunk_lens(self) -> List[int]:
        return [entry.token_idx.shape[-1] for entry in self.entries]

    @property
    def num_chunks(self) -> int:
        return len(self.entries)

    def append(self, new_entry: KVCacheReplayLogEntry):
        self.entries.append(new_entry)

    def copy(self) -> "KVCacheReplayLog":
        return KVCacheReplayLog(entries=self.entries.copy())

    def chunk_idx(self, input_pos: int) -> Optional[int]:
        _pos = 0
        for idx, entry in enumerate(self.entries):
            if _pos == input_pos:
                return idx
            elif _pos > input_pos:
                return None
            _pos += entry.token_idx.shape[-1]
        if _pos == input_pos:
            return len(self.entries)
        else:
            return None


KVCacheReplayLogStatus = Literal["none", "record", "play"]


class KVCachePolicy(torch.nn.Module):
    """
    Base class for KV cache policies.

    A policy decides on where new `key`, `value` information is written to
    in a cache. These overwrite existing slots, i.e. the current information
    there is evicted.

    It also maintains `token_positions` for the cache. Some policies receive
    summed attention weights from scaled dot product attention (SDPA).

    Recording and replaying log:

    If a policy is configured for replaying (decided at construction),
    `(token_idx, positions)` values encountered in :meth:`forward` and
    :meth:`prefill` are recorded in a log. This is done if
    `replay_log_status == "record"`, which is the status for a policy in this
    case.

    For a recording policy, :meth:`clone_for_replay` can be called to obtain
    a clone of the policy which simply replays what has been recorded before.
    Here, `input_pos` can be passed as token position from where to replay
    from (must be start of a chunk). Such a policy can replay only once.

    For replaying, `token_idx` is compared to what is passed to the methods
    (must be the same), and `positions` is taken from the record, instead of
    being determined in `forward`. If a KV cache logic computes scores in
    order to determine `positions` in :meth:`forward`, this effort is skipped
    when replaying. It is custom to implement recording and replaying variant
    in the same class, but different classes can be used as well. See
    :class:`DefaultKVCachePolicy` for a concrete implementation.
    """

    def __init__(self):
        super().__init__()
        self._device = None  # Unassigned so far

    @property
    def device(self) -> Optional[torch.device]:
        return self._device

    @property
    def cache_length(self) -> int:
        """
        Returns:
            Maximum cache length.

        """
        raise NotImplementedError

    @property
    def batch_size(self) -> Optional[int]:
        raise NotImplementedError

    @property
    def n_query_groups(self) -> Optional[int]:
        raise NotImplementedError

    def token_positions(self) -> torch.Tensor:
        """
        See :meth:`keys_values.kvcache.base.KVCache.token_positions`.

        """
        raise NotImplementedError

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        token_idx: torch.Tensor,
        input_pos: InputPosType,
    ) -> PositionsNewEntriesType:
        """
        Given new information `key`, `value`, `query`, `token_idx`, returns
        slot positions where new `key`, `value` is to be stored. This can be
        an index with values in `range(cache_length)`, or a list with entries
        `(positions, off, num)`, where `positions` is an index, and the sum of
        `num` is equal to `key.shape[-2]`. See header comment of
        :class:`KVCacheDriver` for the semantics of slot positions, and how
        they are used to update the KV cache buffers.

        `input_pos` is the number of tokens processed before this new chunk.

        """
        raise NotImplementedError

    def prefill(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        token_idx: torch.Tensor,
    ):
        """
        Called during prefill. Can be used to initiate replay log and token
        positions. Will also reset score buffers, if any.

        """
        raise NotImplementedError

    def max_forward_length(self) -> int:
        """
        Note: For some policies, this function returns different values
        depending on the state.

        Returns:
            Largest length of arguments for which next recent :meth:`forward`
            may be called. Does not restrict a prefill call.

        """
        raise NotImplementedError

    def requires_attn_weights(self) -> bool:
        """
        Note: Returned value may depend on inner state. For example,
        if `replay_log_status == "play"`, we usually return `False`.

        Returns:
            Do we require attention weights? If `True`, `pass_attn_weights`
            needs to be called passing the attention weights.

        """
        return False

    def pass_attn_weights(
        self,
        attn_weights: torch.Tensor,
        query_length: int,
    ):
        """
        Has to be called as part of each :meth:`forward` call if
        `requires_attn_weights` returns `True`.

        Args:
            attn_weights: Attention weights for the multi-head attention
                computation done just after the last recent :meth:`forward`
                call, summed over the query axis. Shape must be
                `(batch_size, n_query_groups, current_length)`, where
                `current_length <= cache_length` is the current cache length.
                Also, `dtype=float32`.
            query_length: Size of query axis

        """
        pass

    def set_seq_length(self, seq_length: ContextWidthType) -> None:
        pass

    def set_or_check_device(self, new_device: torch.device):
        """
        Called by :meth:`KVCache.forward` with `new_device=query.device`.
        Must be equal to `_device` unless latter is not yet set.

        """
        if self._device is None:
            self._convert_device(new_device)
            self._device = new_device
        elif new_device != self._device:
            raise ValueError(
                f"Arguments on device {new_device}, must be on {self._device}"
            )

    def _convert_device(self, new_device: torch.device):
        """
        There may be parameters which have been allocated on a default device
        before `_device` was set. If so, they need to be moved here.

        """
        for name in self._parameter_names():
            x = getattr(self, name, None)
            if x is not None:
                if not isinstance(x, torch.Tensor):
                    raise AssertionError(
                        f"Internal error in _convert_or_check_device: {name} must be of type torch.Tensor"
                    )
                if x.device != new_device:
                    setattr(self, name, x.to(new_device))

    @classmethod
    def _parameter_names(cls) -> List[str]:
        """
        Returns:
            Names of `torch.Tensor` parameters which need to be checked for
            device or converted.

        """
        return []

    def clone(self, copy_replay_log: bool = True) -> "KVCachePolicy":
        """
        Creates a copy of the current object. Note that the replay log is copied
        as well (shallow copy) if `copy_replay_log == True`.

        ATTENTION: At present, the result is a valid copy of this object
        only if this object has just been created or reset. Our implementation
        copies the replay log and also processes it, but if a subclass
        maintains scores, these are not currently copied.

        It is safe to use resulting objects on new sequences, or to call
        :meth:`clone_for_replay` on, but not in order to continue processing a
        sequence that was started with the current object.

        Args:
            copy_replay_log: If `False`, the replay log is not copied, and the
                resulting object is as created from scratch

        """
        raise NotImplementedError

    # TODO: Does this need args?
    def size_estimate(self) -> Tuple[int, Dict[str, int]]:
        raise NotImplementedError

    @classmethod
    def size_estimate_apriori(
        cls, params: KVCacheParams, **kwargs
    ) -> Tuple[int, Dict[str, int]]:
        raise NotImplementedError

    @property
    def replay_log_status(self) -> KVCacheReplayLogStatus:
        raise NotImplementedError

    def get_replay_log(self) -> Optional[KVCacheReplayLog]:
        raise NotImplementedError

    def clone_for_replay(self, input_pos: int = 0) -> "KVCachePolicy":
        """
        Can be called for a policy if `replay_log_status == "record"`.
        Returns a clone of the policy which replays from the log, so that
        `replay_log_status == "play"`. See header comment.

        Args:
            input_pos: Token position to start replaying from. Must be at
                the start of a chunk

        Returns:
            Policy which behaves like the present one, but replaying from
            the recorded log.

        """
        raise NotImplementedError


class KVCacheDriver(torch.nn.Module):
    """
    Base class for KV cache drivers.

    A driver maintains the KV buffers and performs the scaled dot product
    attention (SDPA) computation. K and V buffers have shape
    `(batch_size, n_query_groups, cache_length, head_size)`. For each
    `(b, h)`, up to `cache_length` slots can be stored. Once more than
    `cache_length` tokens are processed, slots are overwritten. Overwrite
    (or eviction) decisions are made by the KV cache logic.

    Note that KV buffers and SDPA are not separated here, but are dealt with
    together.

    Update of KV buffers based on `positions` in :meth:`forward`:

    We either have `positions == index` (single 3D index), or a list of
    entries `(index, off, num)`. In the latter case, if
    `positions = zip(indexes, offs, nums)`, we must have `offs[0] == 0`,
    `offs[i + 1] = offs[i] + nums[i]`, and `offs[-1] + nums[-1] == key.shape[2]`.
    We then do the following for every entry in order, using
    `key[:, :, off:(off + num), :], `value[:, :, off:(off + num), :]` instead
    of `key, value` in each step. If `positions` is a list, none of its
    entries must be a special case (see below):
    `indexes[i].shape[-1] == nums[i]` for all entries. See
    :class:`SmartInitialLastRecentlyInsertedKVCachePolicy` for an example
    where `positions` is a list.

    Why allow `positions` to be a list? We could just concatenate the entries
    of `indexes`. The list mode is needed because a single index obtained by
    concatenation could be not unique. In this case, `torch.scatter` has
    non-deterministic behaviour, and its gradient may be wrong. As a rule,
    multiple entries in `positions` should be used only if their
    concatenation is non-unique.

    NOTE: A :class:`KVCachePolicy` should return a list for `positions` only
    in special circumstances which are rare (e.g., if chunks are very large).
    This is because some downstream classes, such as
    :class:`TrainingReplayKVCacheDriver`, may ignore the list feature for
    simplicity and use the concatenation of indexes instead.

    If `index.shape[-1] == num` (where `num = key.shape[2]` in the single
    entry case), then `key, value` are written to positions `index` (with
    `scatter_`) of the respective buffers. A special case arises if
    `index.shape[-1] > num`. Let `extra_pos = index[:, :, num:]`, and
    `key_cp, value_cp = kv_buffers.get_slots(extra_pos)` (extract by
    `gather`). Then, `torch.cat((key_cp, key), dim=-2)` and
    `torch.cat((value_cp, value), dim=-2)` are written to positions
    `index`. See :class:`AttnWeightsKVCachePolicy` for an example where
    this special case is needed.

    See also :meth:`check_positions_for_forward`.
    """

    def __init__(self, config: Config):
        super().__init__()
        self._config = config
        self._device = None  # Unassigned so far

    @property
    def config(self) -> Config:
        return self._config

    @property
    def max_batch_size(self) -> int:
        raise NotImplementedError

    @property
    def device(self) -> Optional[torch.device]:
        """
        A KV cache is created without association to a device. Its device
        is set based on the arguments of the first :meth:`forward` call. It
        cannot be changed afterwards (use :meth:`clone` to transport a
        cache to a different device).

        Returns:
            Device the KV cache buffers are kept on, and which arguments
            to :meth:`forward` need to be on. Returns `None` as long as the
            device is not fixed (upon first :meth:`forward` call).

        """
        return self._device

    @property
    def dtype(self) -> Optional[torch.dtype]:
        """
        Returns:
            Data type of the KV cache buffers. This can be set at construction
            or is otherwise set with the first :meth:`forward` call. Cannot
            be changed afterwards.

        """
        raise NotImplementedError

    @property
    def cache_length(self) -> int:
        """
        Returns:
            Maximum cache length.

        """
        raise NotImplementedError

    @property
    def current_length(self) -> int:
        """
        Returns:
            Current cache length `<= cache_length`. This is equal to
            `cache_length` once `input_pos >= cache_length`.

        """
        raise NotImplementedError

    @property
    def batch_size(self) -> Optional[int]:
        raise NotImplementedError

    @property
    def n_query_groups(self) -> Optional[int]:
        return self._config.n_query_groups

    @property
    def head_size(self) -> Optional[int]:
        raise NotImplementedError

    @property
    def block_idx(self) -> int:
        raise NotImplementedError

    @property
    def input_pos(self) -> InputPosType:
        """
        In general, the return type is `int`. But if the cache is to be used
        in a compiled graph where `input_pos` is a `torch.Tensor` input, the
        return type is `Tuple[torch.Tensor, bool]` (see comments for
        `InputPosType`).

        Returns:
            Number of tokens processed so far. :meth:`reset` resets this to 0

        """
        raise NotImplementedError

    def prefill(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        token_idx: torch.Tensor,
    ) -> torch.Tensor:
        """
        Does the job of :meth:`forward` for `input_pos == 0` (i.e., the
        first call after :meth:`reset`). We must have `current_length == 0`.
        The length of inputs must be `<= cache_length`.

        Args:
            query: Initial queries
            key: Initial keys
            value: Initial values
            token_idx: Initial token indices

        Returns:
            Attention outputs

        """
        raise NotImplementedError

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        token_idx: torch.Tensor,
        positions: PositionsNewEntriesType,
        token_positions: torch.Tensor,
        return_attn_weights: bool,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Forward computation if `input_pos > 0`.
        First, the K and V buffers are updated for the new entries `key`,
        `value`, using overwrite positions `positions`, as determined by
        :meth:`KVCachePolicy.forward` called with the same arguments. See
        header comment on how this is to be done.

        Second, run SDPA with `query` and the extended K, V buffers, and
        `token_positions`. Here, `token_positions` has already been updated
        in the last recent :meth:`KVCachePolicy.forward` call. Returns the
        attention outputs.

        If `return_attn_weights == True`, the attention weights summed
        over the query axis are returned as well.

        Args:
            query: Queries for the new entries.
            key: Keys for the new entries.
            value: Values for the new entries.
            token_idx: Token indices for the new entries.
            positions: Positions for the new entries, coming from a call
                of :meth:`KVCachePolicy.forward`.
            token_positions: Token positions for KV buffer after update,
                obtained from :meth:`KVCachePolicy.token_positions`.
            return_attn_weights: If `True`, the attention weights summed over
                the query axis are returned as well.

        Returns:
            `attn_output, attn_weights`, where `attn_weights` is `None` if
            attention weights are not returned. If given, we have
            `attn_weights.shape == (batch_size, n_query_groups, kv_len)`
            and `attn_weights.dtype == float32`, independent of `query.dtype`.
            Here, `kv_len == current_length` is the current cache length.

        """
        raise NotImplementedError

    def reset(self) -> None:
        """
        Resets the cache buffers so that `input_pos == 0` and
        `current_length == 0` afterwards. Needs to be called before the
        cache can be used for a new sequence. Has to be followed by a
        :meth:`prefill` call, before any :meth:`forward` call.

        """
        raise NotImplementedError

    def set_seq_length(self, seq_length: ContextWidthType) -> None:
        raise NotImplementedError

    def get_keys_values(self) -> Optional[KeysAndValues]:
        """
        Note: This method is not implemented in all subclasses (will raise
        `NotImplementedError` in such cases). Use for testing only.

        Returns:
            :class:`KeysAndValues` object, providing access to currently stored
            keys and values tensors. If the cache is empty or has not been
            initialized, `None` is returned.

        """
        raise NotImplementedError

    def set_or_check_device(self, new_device: torch.device):
        """
        Called by :meth:`KVCache.forward` with `new_device=query.device`.
        Must be equal to `_device` unless latter is not yet set.

        """
        if self._device is None:
            self._convert_device(new_device)
            self._device = new_device
        elif new_device != self._device:
            raise ValueError(
                f"Arguments on device {new_device}, must be on {self._device}"
            )

    def _convert_device(self, new_device: torch.device):
        """
        There may be parameters which have been allocated on a default device
        before `_device` was set. If so, they need to be moved here.

        """
        pass

    def clone(self) -> "KVCacheDriver":
        raise NotImplementedError

    def size_estimate(self) -> Tuple[int, Dict[str, int]]:
        raise NotImplementedError

    @classmethod
    def size_estimate_apriori(
        cls, params: KVCacheParams, **kwargs
    ) -> Tuple[int, Dict[str, int]]:
        raise NotImplementedError

    @staticmethod
    def check_positions_for_forward(
        positions: PositionsNewEntriesType,
        num: int,
    ):
        """
        Checks whether `positions` passed to :meth:`forward`, and returned
        by :meth:`KVCachePolicy.forward`, is valid. `num` is the length of
        the chunk, i.e. `num == key.shape[2]` as passed to meth:`forward`.

        """
        if isinstance(positions, list):
            curr_pos = 0
            for i, (index, off, sz) in enumerate(positions):
                if off != curr_pos:
                    raise ValueError(
                        f"Entry {i} in positions: off = {off}, must be {curr_pos}"
                    )
                if index.ndim != 3 or index.shape[-1] != sz:
                    raise ValueError(
                        f"Entry {i} in positions: index.shape = {index.shape}, num = {sz}"
                    )
                curr_pos += sz
            if curr_pos != num:
                raise ValueError(
                    f"positions: Total length {curr_pos}, must be equal to {num}"
                )
        else:
            if positions.ndim != 3 or positions.shape[-1] < num:
                raise ValueError(
                    f"positions.shape = {positions.shape}: Must be 3D with final axis >= {num}"
                )


class GenericKVCache(KVCache, NextPositionsMixin):
    """
    Generic implementation for most of the :class:`KVCache` variants supported.
    The implementation is configured by a :class:`KVCachePolicy` object and a
    :class:`KVCacheDriver` object.

    """

    def __init__(
        self,
        policy: KVCachePolicy,
        driver: KVCacheDriver,
    ):
        self._check_compatible(policy, driver)
        super().__init__(
            driver.config,
            driver.max_batch_size,
            driver.cache_length,
            driver.block_idx,
            driver.dtype,
            driver.head_size,
        )
        self.policy = policy
        self.driver = driver

    @staticmethod
    def _check_compatible(policy: KVCachePolicy, driver: KVCacheDriver):
        for name in ("cache_length", "n_query_groups"):
            val_p = getattr(policy, name)
            val_d = getattr(driver, name)
            if val_p != val_d:
                raise ValueError(f"policy.{name} = {val_p} != {val_d} = driver.{name}")

    def _check_batch_size(self):
        val_p = self.policy.cache_length
        val_d = self.driver.cache_length
        if val_p != val_d:
            raise ValueError(
                f"policy.batch_size = {val_p} != {val_d} = driver.batch_size"
            )

    @property
    def device(self) -> Optional[torch.device]:
        return self.driver.device

    @property
    def input_pos(self) -> InputPosType:
        return self.driver.input_pos

    @property
    def batch_size(self) -> Optional[int]:
        return self.driver.batch_size

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        token_idx: torch.Tensor,
    ) -> torch.Tensor:
        self._forward_check_args(query, key, value, token_idx)
        for_prefill = is_prefill(self.input_pos)

        if for_prefill:
            # Prefill: `input_pos == 0`
            self.policy.prefill(query, key, value, token_idx)
            attn_outputs = self.driver.prefill(query, key, value, token_idx)
            attn_weights = None
            requires_attn_weights = False
        else:
            # Forward: `input_pos > 0`
            positions = self.policy.forward(
                query,
                key,
                value,
                token_idx,
                self.input_pos,
            )
            requires_attn_weights = self.policy.requires_attn_weights()
            attn_outputs, attn_weights = self.driver.forward(
                query,
                key,
                value,
                token_idx,
                positions,
                token_positions=self.policy.token_positions(),
                return_attn_weights=requires_attn_weights,
            )
        # Cache has been extended:
        if requires_attn_weights:
            # Pass summed attention weights to policy
            self.policy.pass_attn_weights(
                attn_weights=attn_weights,
                query_length=query.shape[2],
            )

        return attn_outputs

    def get_keys_values(self) -> Optional[KeysAndValues]:
        return self.driver.get_keys_values()

    def max_forward_length(self) -> int:
        return self.policy.max_forward_length()

    # TODO: Remove: Always equal to cache_length!
    @property
    def max_prefill_length(self) -> int:
        return self.cache_length

    def token_positions(self) -> torch.Tensor:
        return self.policy.token_positions()

    def size_estimate(self) -> Tuple[int, Dict[str, int]]:
        estim_p_total, estim_p_dct = self.policy.size_estimate()
        estim_d_total, estim_d_dct = self.driver.size_estimate()
        return (
            estim_p_total + estim_d_total,
            {**estim_p_dct, **estim_d_dct},
        )

    def reset(self) -> None:
        # Note: `self.policy` does not need to be reset. This is done when
        # `self.policy.prefill` is called
        self.driver.reset()

    def set_seq_length(self, seq_length: ContextWidthType) -> None:
        self.policy.set_seq_length(seq_length)
        self.driver.set_seq_length(seq_length)

    def clone(self, copy_replay_log: bool = True) -> "KVCache":
        """
        ATTENTION: See :meth:`KVCachePolicy.clone` comments for restrictions
        governing this method.

        """
        return GenericKVCache(
            self.policy.clone(copy_replay_log),
            self.driver.clone(),
        )

    def next_positions_ext(self, num: int) -> torch.Tensor:
        if isinstance(self.policy, NextPositionsMixin):
            return self.policy.next_positions_ext(num)
        else:
            raise NotImplementedError("Policy does not implement NextPositionsMixin")

    def _forward_check_args(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        token_idx: torch.Tensor,
    ):
        """
        Apart from checking shapes of arguments, we also deal with `device`,
        calling `set_or_check_device(query.device)` for `driver` and `policy`.
        As long as `policy.device`, `driver.device` were not set, they become
        `query.device` (and respective parameters moved). Otherwise,
        `query.device` must be equal to their device. Arguments are not moved
        if on the wrong device.

        """
        for_prefill = is_prefill(self.input_pos)
        if query.ndim != 4:
            raise ValueError("query, key, value must be 4D tensors")
        batch_size, _, num, _ = query.shape
        if for_prefill:
            if not (1 <= batch_size <= self.max_batch_size):
                raise ValueError(
                    f"query.shape[0] = {batch_size}, must be in [1, {self.max_batch_size}]"
                )
            if not (1 <= num <= self.max_prefill_length):
                raise ValueError(
                    f"query.shape[2] = {num}, must be in [1, {self.max_prefill_length}]"
                )
        else:
            if batch_size != self.batch_size:
                raise ValueError(
                    f"query.shape[0] = {batch_size} != batch_size = {self.batch_size}"
                )
            if not (1 <= num <= self.max_forward_length()):
                raise ValueError(
                    f"query.shape[2] = {num}, must be in [1, {self.max_forward_length()}]"
                )
        q_shape = (batch_size, self.n_head, num, self.head_size)
        if query.shape != q_shape:
            raise ValueError(f"query.shape = {query.shape}, must be {q_shape}")
        k_shape = (batch_size, self.n_query_groups, num, self.head_size)
        if key.shape != k_shape:
            raise ValueError(f"key.shape = {key.shape}, must be {k_shape}")
        if value.shape != k_shape:
            raise ValueError(f"value.shape = {value.shape}, must be {k_shape}")
        t_shape = (batch_size, num)
        if token_idx.shape != t_shape:
            raise ValueError(f"token_idx.shape = {token_idx.shape}, must be {t_shape}")
        # Deal with dtype
        if self._dtype is None:
            self._dtype = query.dtype
        elif self._dtype != query.dtype:
            raise ValueError(f"query.dtype = {query.dtype}, must be {self._dtype}")
        for x in (key, value):
            if x.dtype != query.dtype:
                raise ValueError("query, key, value must have same dtype")
        # Deal with device
        new_device = query.device
        for x in (key, value, token_idx):
            if x.device != new_device:
                raise ValueError("query, key, value, token_idx must be on same device")
        self.driver.set_or_check_device(new_device)
        self.policy.set_or_check_device(new_device)

    # Temporary attributes to run comparison testing
    # TODO: Remove them once comparison testing is done and old code
    # is removed.

    from keys_values.attention.base import MultiHeadSelfAttention
    from keys_values.kvcache.buffers import KVCacheBuffers

    @property
    def current_length(self) -> int:
        return self.driver.current_length

    @property
    def mha(self) -> MultiHeadSelfAttention:
        return self.driver.mha

    @property
    def init_grace_tokens(self) -> int:
        return self.policy.init_grace_tokens

    @property
    def scores(self) -> Optional[torch.Tensor]:
        return self.policy.scores

    @property
    def kv_buffers(self) -> KVCacheBuffers:
        return self.driver.kv_buffers

    def get_replay_log(self) -> Optional[KVCacheReplayLog]:
        return self.policy.get_replay_log()

    def update_requires_attn_weights(self) -> bool:
        return getattr(self.policy, "requires_attn_weights", False)
