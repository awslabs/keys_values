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
from typing import Optional, Tuple, Dict, Any, List, Union

import torch

from keys_values.attention.attention_utils import InputPosType, is_prefill
from keys_values.config import Config
from keys_values.kvcache.base import KVCacheParams
from keys_values.kvcache.buffers import KVCacheBuffers
from keys_values.kvcache.new.basics import (
    KVCachePolicy,
    KVCacheReplayLog,
    KVCacheReplayLogEntry,
    KVCacheReplayLogStatus,
    PositionsNewEntriesType,
)
from keys_values.kvcache.next_positions import NextPositionsMixin
from keys_values.kvcache.replay_buffers import KVCacheWithBuffersState
from keys_values.kvcache.utils import positions_wrap_around
from keys_values.utils import (
    index_to_3d,
    bits_for_torch_dtype,
    bitsize_of,
)


class DefaultKVCachePolicy(KVCachePolicy):
    """
    Abstract implementation of :class:`KVCachePolicy`, contains common
    code. In particular, replay logging is implemented generically.

    Provides a default implementation of a replaying policy. If this does
    not work for subclasses, :meth:`clone_for_replay` must be overwritten.
    """

    def __init__(
        self,
        config: Config,
        cache_length: int,
        use_replay_logging: bool = True,
    ):
        """
        Note: `replay_log` is for internal use, it is called by
        :meth:`clone_for_replay`.

        Args:
            config: Configuration object
            cache_length: Cache length
            use_replay_logging: Whether to use replay logging (so
                `replay_log_status != "none"`)

        """
        super().__init__()
        self._config = config
        self._cache_length = cache_length
        self._batch_size = None
        # Need to track this here as well:
        self._input_pos = 0
        self._replay_log: Optional[KVCacheReplayLog] = None
        self._replay_log_status: KVCacheReplayLogStatus = "none"
        self._replay_log_nextpos = None  # Only used when replaying
        if use_replay_logging:
            self._replay_log = KVCacheReplayLog()
            self._replay_log_status = "record"

    @property
    def cache_length(self) -> int:
        return self._cache_length

    @property
    def batch_size(self) -> Optional[int]:
        return self._batch_size

    @property
    def n_query_groups(self) -> Optional[int]:
        return self._config.n_query_groups

    def _device_internal(self) -> torch.device:
        return torch.get_default_device() if self.device is None else self.device

    def _base_kwargs_for_clone(self) -> Dict[str, Any]:
        """
        Supports :meth:`clone` implementations in subclasses.
        Note that the copy created by :meth:`clone` uses the same `self.mha`
        object (shallow copy).

        Returns:
            Keyword arguments for calling the constructor in :meth:`clone`

        """
        if self.replay_log_status == "play":
            raise IndexError("Cannot clone a replaying policy")
        return dict(
            config=self._config,
            cache_length=self._cache_length,
            use_replay_logging=self._replay_log_status != "none",
        )

    def size_estimate(self) -> Tuple[int, Dict[str, int]]:
        return 0, dict()

    @classmethod
    def size_estimate_apriori(
        cls, params: KVCacheParams, **kwargs
    ) -> Tuple[int, Dict[str, int]]:
        return 0, dict()

    @property
    def replay_log_status(self) -> KVCacheReplayLogStatus:
        return self._replay_log_status

    def get_replay_log(self) -> Optional[KVCacheReplayLog]:
        return self._replay_log

    def _set_replay_log(self, replay_log: KVCacheReplayLog):
        """
        Supports :meth:`clone` implementations in subclasses.
        Note that apart from taking a copy of `replay_log`, we also call
        :meth:`_setup_for_replay` in order to process the log entries.

        ATTENTION: We cannot guarantee that the resulting object state is the
        same as if :meth:`prefill` and :meth:`forward` had been called regularly.
        This is because :meth:`_setup_for_replay` only processes entries for
        replaying, whereas the original policy may maintain scores. Do not use
        this method externally, unless you understand the consequences.

        """
        if self.replay_log_status != "record":
            raise IndexError("Cannot clone a replaying policy")
        # Process all log entries
        input_pos = len(replay_log)
        self._setup_for_replay(replay_log.copy(), input_pos)
        self._replay_log_status = "record"

    def _setup_for_replay(self, replay_log: KVCacheReplayLog, input_pos: int) -> None:
        chunk_idx = replay_log.chunk_idx(input_pos)
        if chunk_idx is None:
            raise ValueError(
                f"input_pos = {input_pos} is not the start of a logged " "chunk"
            )
        self._replay_log = replay_log
        self._replay_log_status = "play"
        self._replay_log_nextpos = 0
        self._input_pos = 0
        # Replay until `input_pos` is reached
        while self._input_pos < input_pos:
            entry = replay_log[self._replay_log_nextpos]
            token_idx = entry.token_idx
            if self._input_pos == 0:
                self._prefill(
                    query=None,
                    key=None,
                    value=None,
                    token_idx=token_idx,
                )
            else:
                self._forward(
                    query=None,
                    key=None,
                    value=None,
                    token_idx=token_idx,
                    positions=entry.positions,
                )
            self._replay_log_nextpos += 1
            self._input_pos += token_idx.shape[-1]

    def clone_for_replay(self, input_pos: int = 0) -> "KVCachePolicy":
        if self.replay_log_status != "record":
            raise IndexError(
                f"replay_log_status = '{self.replay_log_status}', must be 'record'."
            )
        if self._replay_log.num_chunks == 0:
            raise IndexError("Cannot clone_for_replay with empty replay log")
        replay_policy = self.clone(copy_replay_log=False)
        if self.device is not None:
            replay_policy.set_or_check_device(self.device)
        replay_policy._setup_for_replay(self._replay_log, input_pos)
        return replay_policy

    def _get_next_replay_entry(self) -> Optional[KVCacheReplayLogEntry]:
        if self._replay_log_status == "play":
            if self._replay_log_nextpos >= self._replay_log.num_chunks:
                raise IndexError(
                    f"replay_log_nextpos = {self._replay_log_nextpos}, replay_log.num_chunks = {self._replay_log.num_chunks}: Not enough entries to replay!"
                )
            return self._replay_log[self._replay_log_nextpos]
        else:
            return None

    def _validate_token_idx(
        self, token_idx: torch.Tensor
    ) -> Optional[KVCacheReplayLogEntry]:
        next_entry = self._get_next_replay_entry()
        if next_entry is not None:
            other = next_entry.token_idx.to(device=token_idx.device)
            if not token_idx.equal(other):
                raise ValueError(
                    f"token_idx:\n{token_idx} -- {token_idx.shape}\nreplay_log.token_chunks[{self.token_chunk_pos}]:\n{other} -- {other.shape}\nShould be the same!"
                )
            self._replay_log_nextpos += 1
        return next_entry

    def prefill(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        token_idx: torch.Tensor,
    ):
        if self._replay_log_status == "play" and not is_prefill(self._input_pos):
            raise IndexError("Cannot call 'prefill' to reset for a replaying policy")
        self._validate_token_idx(token_idx)
        self._batch_size = token_idx.shape[0]
        self._input_pos = 0
        # Reset replay log so each new sequence gets a fresh log
        if self._replay_log_status == "record":
            self._replay_log = KVCacheReplayLog()
        self._prefill(query, key, value, token_idx)
        self._append_to_replay_log(
            token_idx=token_idx.to(device=query.device),
        )
        self._input_pos = token_idx.shape[-1]

    def _prefill(
        self,
        query: Optional[torch.Tensor],
        key: Optional[torch.Tensor],
        value: Optional[torch.Tensor],
        token_idx: torch.Tensor,
    ):
        """
        If `query, key, value` are given, this does the work of :meth:`prefill`.
        Otherwise, this is called by :meth:`_setup_for_replay` for updating
        the part of the state not given in the replay log.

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
        if not isinstance(input_pos, tuple) and input_pos != self._input_pos:
            raise ValueError(
                f"input_pos = {input_pos}, self._input_pos = {self._input_pos}: Must be the same"
            )
        if self._replay_log_status == "play":
            entry = self._validate_token_idx(token_idx)
            if isinstance(entry.positions, list):
                positions = [
                    (pos.to(device=query.device), off, num)
                    for pos, off, num in entry.positions
                ]
            else:
                positions = entry.positions.to(device=query.device)
        else:
            positions = None
        positions = self._forward(
            query,
            key,
            value,
            token_idx,
            positions=positions,
        )
        self._append_to_replay_log(
            token_idx=token_idx.to(device=query.device),
            positions=positions,
        )
        self._input_pos += token_idx.shape[-1]
        return positions

    def _append_to_replay_log(
        self,
        token_idx: torch.Tensor,
        positions: Optional[PositionsNewEntriesType] = None,
    ):
        if self._replay_log_status == "record":
            self._replay_log.append(
                KVCacheReplayLogEntry(
                    token_idx=token_idx,
                    positions=positions,
                )
            )

    def _forward(
        self,
        query: Optional[torch.Tensor],
        key: Optional[torch.Tensor],
        value: Optional[torch.Tensor],
        token_idx: torch.Tensor,
        positions: Optional[PositionsNewEntriesType],
    ) -> PositionsNewEntriesType:
        """
        If `positions is None`, this does the work of :meth:`forward`.
        Otherwise, `positions` are passed in and returned as is, and the
        state changes *other* than determining `positions` is done. In
        the latter case, `query, key, value` are ignored and `None` can
        be passed for them.

        """
        raise NotImplementedError

    def set_state(self, state: KVCacheWithBuffersState):
        self._input_pos = state.input_pos


class DenseKVCachePolicy(DefaultKVCachePolicy, NextPositionsMixin):
    """
    Policy for dense attention. Key and value tensors for all past tokens are
    maintained. This cache can only process as many tokens as its cache
    length. It requires a lot of memory, so can only be used for moderate
    cache lengths.
    """

    def __init__(
        self,
        config: Config,
        cache_length: int,
        use_replay_logging: bool = True,
    ):
        super().__init__(config, cache_length, use_replay_logging)

    def token_positions(self) -> torch.Tensor:
        if self.batch_size is None:
            raise RuntimeError("batch_size is not set. Call `prefill` first.")
        return index_to_3d(
            torch.arange(self._input_pos, device=self._device_internal()),
            self.batch_size,
            self.n_query_groups,
        )

    def _forward(
        self,
        query: Optional[torch.Tensor],
        key: Optional[torch.Tensor],
        value: Optional[torch.Tensor],
        token_idx: torch.Tensor,
        positions: Optional[PositionsNewEntriesType] = None,
    ) -> PositionsNewEntriesType:
        if positions is None:
            np = self._input_pos
            num = token_idx.shape[-1]
            positions = index_to_3d(
                torch.arange(
                    np,
                    np + num,
                    device=query.device,
                    dtype=torch.int,
                ),
                self._batch_size,
                self.n_query_groups,
            )
        return positions

    def _prefill(
        self,
        query: Optional[torch.Tensor],
        key: Optional[torch.Tensor],
        value: Optional[torch.Tensor],
        token_idx: torch.Tensor,
    ):
        pass

    def max_forward_length(self) -> int:
        return self.cache_length - self._input_pos

    def clone(self, copy_replay_log: bool = True) -> "KVCachePolicy":
        result = DenseKVCachePolicy(**self._base_kwargs_for_clone())
        if copy_replay_log and self._replay_log is not None:
            result._set_replay_log(self._replay_log)
        return result

    def next_positions_ext(self, num: int) -> torch.Tensor:
        device = torch.get_default_device() if self.device is None else self.device
        return index_to_3d(
            torch.arange(num, device=device) + self._input_pos,
            self.batch_size,
            self.n_query_groups,
        )


class LastRecentlyInsertedKVCacheState(KVCacheWithBuffersState):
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
        init_grace_tokens: int,
        next_position: int,
        token_pos: torch.Tensor,
    ):
        super().__init__(
            n_head,
            n_query_groups,
            head_size,
            max_batch_size,
            cache_length,
            block_idx,
            dtype,
            device,
            input_pos,
        )
        self.init_grace_tokens = init_grace_tokens
        self.next_position = next_position
        self.token_pos = token_pos.clone()

    def is_compatible(
        self,
        state_or_buffers: Union["KVCacheWithBuffersState", KVCacheBuffers],
    ) -> Optional[str]:
        return self._is_compatible(state_or_buffers, ("init_grace_tokens",))

    def _base_kwargs_for_clone(self) -> Dict[str, Any]:
        return dict(
            super()._base_kwargs_for_clone(),
            init_grace_tokens=self.init_grace_tokens,
            next_position=self.next_position,
            token_pos=self.token_pos,
        )

    def clone(self) -> "KVCacheWithBuffersState":
        return LastRecentlyInsertedKVCacheState(**self._base_kwargs_for_clone())


DEFAULT_INIT_GRACE_TOKENS = 16


class LastRecentlyInsertedKVCachePolicy(DefaultKVCachePolicy, NextPositionsMixin):
    """
    KV cache policy which stores the last recently inserted `cache_length` key
    and value tensors. When the cache is full, those slots are overwritten
    whose content is in the cache for the longest time.

    Information for the initial `init_grace_tokens` tokens remains in the cache
    indefinitely. The default is positive, see :const:`DEFAULT_INIT_GRACE_TOKENS`,
    catering for the "attention sink" property exhibited by pre-trained LLMs:

    Xiao etal.
    Efficient Streaming Language Models with Attention Sinks
    https://arxiv.org/abs/2309.17453
    """

    def __init__(
        self,
        config: Config,
        cache_length: int,
        use_replay_logging: bool = True,
        init_grace_tokens: Optional[int] = None,
    ):
        super().__init__(config, cache_length, use_replay_logging)
        if init_grace_tokens is None:
            init_grace_tokens = min(
                DEFAULT_INIT_GRACE_TOKENS,
                max(cache_length // 8, 1),
            )
        elif init_grace_tokens < 0:
            raise ValueError(f"init_grace_tokens={init_grace_tokens}, must be >= 0")
        self.init_grace_tokens = init_grace_tokens
        # Note: We could generate `token_pos` on the fly from `input_pos`
        # and `next_position`, but it is simpler just to maintain it.
        device = self._device_internal()
        self.register_buffer(
            "token_pos",
            torch.zeros(cache_length, device=device, dtype=torch.int),
            persistent=False,
        )
        # Position of first slot to overwrite with next :meth:`forward`
        self.next_position = None
        # Tracked here as well:
        self._current_length = 0

    @classmethod
    def _parameter_names(cls) -> List[str]:
        return super()._parameter_names() + ["token_pos"]

    def token_positions(self) -> torch.Tensor:
        if self.batch_size is None:
            raise RuntimeError("batch_size is not set. Call `prefill` first.")
        return index_to_3d(
            self.token_pos[: self._current_length],
            self.batch_size,
            self.n_query_groups,
        )

    @staticmethod
    def update_token_pos_and_next_position(
        num: int,
        token_pos: torch.Tensor,
        next_position: int,
        cache_length: int,
        input_pos: int,
        device: torch.device,
        start: int,
    ) -> int:
        np = next_position
        num1 = min(num, cache_length - np)
        diff = num - num1
        ntp = input_pos
        ind_kwargs = dict(device=device, dtype=torch.int)
        token_pos[np : (np + num1)] = torch.arange(
            ntp,
            ntp + num1,
            **ind_kwargs,
        )
        np += num1
        if diff > 0 or np == cache_length:
            token_pos[start : (start + diff)] = torch.arange(
                ntp + num1,
                ntp + num,
                **ind_kwargs,
            )
            np = start + diff
        return np

    def _forward(
        self,
        query: Optional[torch.Tensor],
        key: Optional[torch.Tensor],
        value: Optional[torch.Tensor],
        token_idx: torch.Tensor,
        positions: Optional[PositionsNewEntriesType] = None,
    ) -> PositionsNewEntriesType:
        num = token_idx.shape[-1]
        start = self.init_grace_tokens
        device = self._device_internal()
        ind_kwargs = dict(device=device, dtype=torch.int)
        if positions is None:
            positions = positions_wrap_around(
                num=num,
                current=self.next_position,
                start=start,
                end=self.cache_length,
                batch_size=self.batch_size,
                n_query_groups=self.n_query_groups,
                device=device,
            )
            if isinstance(positions, tuple):
                positions = index_to_3d(
                    torch.arange(positions[0], positions[1], **ind_kwargs),
                    self.batch_size,
                    self.n_query_groups,
                )
        self.next_position = self.update_token_pos_and_next_position(
            num=num,
            token_pos=self.token_pos,
            next_position=self.next_position,
            cache_length=self.cache_length,
            input_pos=self._input_pos,
            device=device,
            start=start,
        )
        self._current_length = min(self._input_pos + num, self.cache_length)
        return positions

    def _prefill(
        self,
        query: Optional[torch.Tensor],
        key: Optional[torch.Tensor],
        value: Optional[torch.Tensor],
        token_idx: torch.Tensor,
    ):
        init_length = token_idx.shape[-1]
        if init_length < self.cache_length:
            self.next_position = init_length
        else:
            assert init_length == self.cache_length, (
                init_length,
                self.cache_length,
            )  # Sanity check
            self.next_position = self.init_grace_tokens
        self.token_pos[:init_length] = torch.arange(
            init_length,
            dtype=self.token_pos.dtype,
            device=self._device_internal(),
        )
        self._batch_size = token_idx.shape[0]
        self._current_length = init_length

    def max_forward_length(self) -> int:
        return self.cache_length - self.init_grace_tokens

    def _base_kwargs_for_clone(self) -> Dict[str, Any]:
        return dict(
            super()._base_kwargs_for_clone(),
            init_grace_tokens=self.init_grace_tokens,
        )

    def clone(self, copy_replay_log: bool = True) -> "KVCachePolicy":
        result = LastRecentlyInsertedKVCachePolicy(**self._base_kwargs_for_clone())
        if copy_replay_log and self._replay_log is not None:
            result._set_replay_log(self._replay_log)
        return result

    def size_estimate(self) -> Tuple[int, Dict[str, int]]:
        tk_p = bitsize_of(self.token_pos)
        return tk_p, {"token_pos": tk_p}

    @classmethod
    def size_estimate_apriori(
        cls, params: KVCacheParams, **kwargs
    ) -> Tuple[int, Dict[str, int]]:
        tk_p = params.cache_length * bits_for_torch_dtype(torch.int)
        return tk_p, {"token_pos": tk_p}

    def next_positions_ext(self, num: int) -> torch.Tensor:
        start = self.init_grace_tokens
        return positions_wrap_around(
            num=num,
            current=self.next_position,
            start=start,
            end=self.cache_length,
            batch_size=self.batch_size,
            n_query_groups=self.n_query_groups,
            device=self.device,
            return_tensor=True,
        )

    def get_state(
        self, driver_state: KVCacheWithBuffersState
    ) -> KVCacheWithBuffersState:
        return LastRecentlyInsertedKVCacheState(
            **driver_state.__dict__,
            init_grace_tokens=self.init_grace_tokens,
            next_position=self.next_position,
            token_pos=self.token_pos,
        )

    def set_state(self, state: KVCacheWithBuffersState):
        assert isinstance(state, LastRecentlyInsertedKVCacheState)
        super().set_state(state)
        self.next_position = state.next_position
        self.token_pos.copy_(state.token_pos)
        self._current_length = min(state.input_pos, self._cache_length)
