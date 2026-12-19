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
from typing import Optional, Tuple, Dict

import torch

from keys_values.attention import KeysAndValues
from keys_values.attention.attention_utils import InputPosType, is_prefill
from keys_values.kvcache.base import KVCache
from keys_values.kvcache.buffers import KVCacheBuffers
from keys_values.kvcache.new.basics import (
    KVCachePolicy,
    KVCacheDriver,
    KVCacheReplayLog,
)
from keys_values.kvcache.new.driver import KVCacheDriverWithBuffers
from keys_values.kvcache.next_positions import NextPositionsMixin
from keys_values.kvcache.replay_buffers import KVCacheWithBuffersState
from keys_values.rope_utils import ContextWidthType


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

    def get_state(self) -> KVCacheWithBuffersState:
        """
        Supports :class:`ReplayKVCacheBuffers` for token generation with
        efficient buffer rollback.

        Returns:
            State for driver and policy

        """
        if not isinstance(self.driver, KVCacheDriverWithBuffers):
            raise TypeError(
                "get_state requires driver of type KVCacheDriverWithBuffers"
            )
        driver_state = self.driver.get_state()
        return self.policy.get_state(driver_state)

    def switch_buffers(
        self,
        new_buffers: KVCacheBuffers,
        cache_state: Optional[KVCacheWithBuffersState] = None,
    ):
        if not isinstance(self.driver, KVCacheDriverWithBuffers):
            raise TypeError(
                "switch_buffers requires driver of type KVCacheDriverWithBuffers"
            )
        self.driver.switch_buffers(new_buffers, cache_state)
        if cache_state is not None:
            self.policy.set_state(cache_state)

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
