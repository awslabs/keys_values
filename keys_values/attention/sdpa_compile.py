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
from typing import Callable, Tuple, Optional

import torch

from keys_values.attention.base import (
    scaled_dot_product_attention_in_blocks,
    DefaultKeysAndValues,
)
from keys_values.attention.flex_attention import (
    FlexAttentionArgs,
    _reorder_key_value,
    FlexAttnWithBlockMask,
    _sdpa_flexatt_helper_given_pad_args,
    _pad_q_kv_from_args,
)

# Type for basic SDPA expression used in compiled graph for inference. The
# signature is:
#
# def sdpa(
#     query: torch.Tensor,
#     key: torch.Tensor,
#     value: torch.Tensor,
#     input_pos: torch.Tensor,
#     token_positions: torch.Tensor,
# ) -> torch.Tensor
SDPAFunction = Callable[
    [torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    torch.Tensor,
]


def sdpa_for_flex_attention(
    flexatt_args: FlexAttentionArgs,
    q_shape: Tuple[int, int, int, int],
    kv_shape: Tuple[int, int, int, int],
    scale_factor: Optional[float],
    device: torch.device,
    dtype: torch.dtype,
    is_prefill: bool,
) -> SDPAFunction:
    """
    Returns `SDPAFunction` expression to be used for FlexAttention SDPA inside
    compiled inference graphs. This expression is directly based on a compiled
    SDPA graph returned by `flexatt_args.attn_fn`. The graph compilation is
    triggered here by calling the graph with arguments of the right shape.

    Args:
        flexatt_args: Arguments for `flex_atten
        q_shape: Shape of `query` argument
        kv_shape: Shape of `key, value` arguments
        scale_factor: Scale factor for attention
        device: Device of arguments
        dtype: Data type of arguments
        is_prefill: Graph for prefilling?

    Returns:
        SDPA expression

    """
    assert len(q_shape) == 4 and len(kv_shape) == 4
    batch_size, n_head, q_len, head_size = q_shape
    assert kv_shape[0] == batch_size and kv_shape[-1] == head_size
    _, n_query_groups, kv_len, _ = kv_shape
    assert n_head % n_query_groups == 0
    if is_prefill and q_len != kv_len:
        raise ValueError(f"is_prefill == True, q_shape = {q_shape}, kv_shape = {kv_shape}")
    if flexatt_args.forward_return_lse:
        raise ValueError("flexatt_args.forward_return_lse must be False")
    enable_gqa = n_query_groups < n_head
    attn_fn, extend_kv = flexatt_args.attn_fn(
        q_len=q_len,
        kv_len=kv_len,
        batch_size=batch_size,
        n_head=n_head,
        device=device,
        dtype=dtype,
        requires_grad=False,
        sliding_window_size=None,
        attention_logit_softcapping=None,
        is_prefill=is_prefill,
    )

    # Force graph compilation by running forward with
    d_kwargs = dict(device=device, dtype=dtype)
    query = _zero_tensor(q_shape, **d_kwargs)
    if enable_gqa and extend_kv:
        _kv_shape = (batch_size, n_head) + kv_shape[2:]
        _enable_gqa = False
    else:
        _kv_shape = kv_shape
        _enable_gqa = enable_gqa
    key = _zero_tensor(_kv_shape, **d_kwargs)
    value = _zero_tensor(_kv_shape, **d_kwargs)
    result = attn_fn(
        query=query,
        key=key,
        value=value,
        scale=None,
        enable_gqa=_enable_gqa,
    )

    pad_q, pad_kv = _pad_q_kv_from_args(
        flexatt_args=flexatt_args,
        query=query,
        key=key,
        is_prefill=is_prefill,
    )
    return partial(
        _sdpa_flexatt_helper_given_pad_args,
        attn_fn=attn_fn,
        extend_kv=extend_kv,
        scale_factor=scale_factor,
        enable_gqa=_enable_gqa,
        pad_q=pad_q,
        pad_kv=pad_kv,
    )


def _zero_tensor(shape: Tuple[int, ...], **kwargs) -> torch.Tensor:
    return torch.zeros((1,) * len(shape), **kwargs).expand(*shape)


# Adapted from `keys_values.attention.flex_attention.scaled_dot_product_attention_flexatt`
def _sdpa_expr_for_flex_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    input_pos: torch.Tensor,
    token_positions: torch.Tensor,
    attn_fn: FlexAttnWithBlockMask,
    extend_kv: bool,
    scale_factor: Optional[float],
    enable_gqa: bool,
    pad_q: int,
    pad_kv: int,
) -> torch.Tensor:
    _, n_head, q_len, head_size = query.shape
    # Reordering based on `token_positions`
    key, value, extra_info, _ = _reorder_key_value(
        key=key,
        value=value,
        token_positions=token_positions,
        input_pos=input_pos,
        q_len=q_len,
        sort_if_3d=True,
    )
    # KV extension, padding, deal with `scale_factor`
    # Adapted from `_sdpa_flexatt_helper`
    # HIER: Resolve dependence on flexatt_args!!
    query, key, value, extend_kv, enable_gqa, _, _ = _sdpa_flexatt_helper_given_pad_args(
        query=query,
        key=key,
        value=value,
        scale_factor=scale_factor,
        extend_kv=extend_kv,
        enable_gqa=enable_gqa,
        n_head=n_head,
        head_size=head_size,
        pad_q=pad_q,
        pad_kv=pad_kv,
    )

    result = attn_fn(
        query=query,
        key=key,
        value=value,
        scale=None,
        enable_gqa=enable_gqa,
    )
    if pad_q > 0:
        result = result[:, :, (-q_len):, :].clone()
    return result


def sdpa_for_eager_attention(
    scale_factor: float,
) -> SDPAFunction:
    return partial(_sdpa_expr_for_eager_attention, scale_factor=scale_factor)


def _sdpa_expr_for_eager_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    input_pos: torch.Tensor,
    token_positions: torch.Tensor,
    scale_factor: float,
) -> torch.Tensor:
    return scaled_dot_product_attention_in_blocks(
        query=query,
        k_and_v=DefaultKeysAndValues(key, value),
        scale_factor=scale_factor,
        return_attn_weights=False,
        input_pos=input_pos,
        token_positions=token_positions,
        sliding_window_size=None,
        tmp_array_limit_gb=None,
    )[0]
