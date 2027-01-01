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
import math
import types
from typing import Optional, Callable, Tuple, List, Dict, Any

import torch
from torch.nn.attention.flex_attention import (
    flex_attention,
    create_block_mask,
    BlockMask,
    AuxRequest,
)

from keys_values.attention.attention_utils import (
    InputPosType,
    InputPosNoFlagType,
)
from keys_values.attention.sdpa_wrapper import (
    sdpa_check_args,
    reorder_key_value,
    reorder_inverse,
    ReorderAnnotationCallback,
    zeropad_4d_tensor_on_left,
    nanpad_4d_tensor_on_left,
)
from keys_values.rope_utils import ConstantOrVector
from keys_values.utils import repeat_interleave

FlexAttnWithBlockMask = Callable[
    [torch.Tensor, torch.Tensor, torch.Tensor, float, bool],
    torch.Tensor,
]

ScoreModifier = Callable[
    [torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    torch.Tensor,
]


def compile_with_own_cache(fn: Callable) -> Callable:
    """
    Used by :class:`FlexAttnManager` if `separate_compile_caches=True`.

    `torch.compile` keeps compiled graphs in a cache attached to the code
    object being compiled. A `functools.partial` has no code object of its
    own, so `torch.compile` wraps it in a small function from PyTorch
    (`inner` in `torch/_dynamo/external_utils.py`). All `flex_attention`
    partials compiled by :class:`FlexAttnManager` then share the code object
    of this wrapper, and therefore one cache and one `recompile_limit`. Once
    the cache holds a graph for one shape, a call with another shape is
    recompiled with dynamic shapes. Which graphs get static or dynamic
    kernels then depends on the order of calls, and results can differ in
    low-order bits.

    Here, the function compiled gets a code object of its own, and is
    compiled with static shapes, so that the compiled graphs of different
    managed entries do not interact.

    """

    def call(*args, **kwargs):
        return fn(*args, **kwargs)

    own_call = types.FunctionType(
        call.__code__.replace(),  # Fresh code object, so a fresh cache
        call.__globals__,
        call.__name__,
        call.__defaults__,
        call.__closure__,
    )
    return torch.compile(own_call, fullgraph=True, dynamic=False)


def causal_mask_for_prefill(
    batch: torch.Tensor,
    head: torch.Tensor,
    q_idx: torch.Tensor,
    kv_idx: torch.Tensor,
    sliding_window_size: Optional[int],
) -> torch.Tensor:
    result = q_idx >= kv_idx
    if sliding_window_size is not None:
        extra_mask = (q_idx - sliding_window_size) < kv_idx
        result = result & extra_mask
    return result


def logit_softcapping(
    score: torch.Tensor,
    batch: torch.Tensor,
    head: torch.Tensor,
    q_idx: torch.Tensor,
    kv_idx: torch.Tensor,
    thresh: float,
) -> torch.Tensor:
    return torch.tanh(score / thresh) * thresh


def nan_to_minus_infty(
    score: torch.Tensor,
    batch: torch.Tensor,
    head: torch.Tensor,
    q_idx: torch.Tensor,
    kv_idx: torch.Tensor,
) -> torch.Tensor:
    return torch.nan_to_num(score, nan=torch.finfo(score.dtype).min)


def logit_softcapping_and_nan_to_minus_infty(
    score: torch.Tensor,
    batch: torch.Tensor,
    head: torch.Tensor,
    q_idx: torch.Tensor,
    kv_idx: torch.Tensor,
    thresh: float,
) -> torch.Tensor:
    # Note: Order matters here! `torch.tanh` would map -infty to 0.
    # It does map NaN to NaN.
    return torch.nan_to_num(
        torch.tanh(score / thresh) * thresh,
        nan=torch.finfo(score.dtype).min,
    )


def quantize_attention_logit_softcapping(
    x: Optional[float],
) -> Tuple[Optional[int], Optional[float]]:
    if x is None:
        return None, None
    else:
        qx = round(x * 128)
        return qx, qx / 128


class FlexAttnManager:
    """
    Base class for FlexAttention manager. Maintains `BlockMask` objects and
    compiled `flex_attention`.

    The idea for managers is to share compiled block masks and attention
    functions across several layers and iterations, so that compilations
    are required initially only.
    """

    def __init__(
        self,
        separate_compile_caches: bool = False,
        count_hits: bool = False,
    ):
        self._entries = dict()
        self.num_hits = dict() if count_hits else None
        self.separate_compile_caches = separate_compile_caches

    def _use_kv_lens(self) -> bool:
        raise NotImplementedError

    def _get_args(
        self,
        kv_len: int,
        device: torch.device,
        dtype: torch.dtype,
        requires_grad: bool,
        sliding_window_size: Optional[int],
        als_signature: Optional[int],
        **kwargs,
    ) -> tuple:
        raise NotImplementedError

    def _args_to_str(self, *args) -> str:
        raise NotImplementedError

    def _create_block_mask(
        self,
        kv_len: int,
        device: torch.device,
        sliding_window_size: Optional[int],
        **kwargs,
    ) -> BlockMask:
        raise NotImplementedError

    def _extra_flex_attention_kwargs(self, args: tuple) -> Dict[str, Any]:
        return dict()

    def __call__(
        self,
        kv_len: int,
        device: torch.device,
        dtype: torch.dtype,
        requires_grad: bool,
        sliding_window_size: Optional[int],
        attention_logit_softcapping: Optional[float],
        **kwargs,
    ) -> Tuple[FlexAttnWithBlockMask, bool]:
        als_signature, thresh = quantize_attention_logit_softcapping(
            attention_logit_softcapping
        )
        args = self._get_args(
            kv_len,
            device,
            dtype,
            requires_grad,
            sliding_window_size,
            als_signature,
            **kwargs,
        )
        result = self._entries.get(args)
        if result is None:
            if not torch.compiler.is_compiling():
                torch._dynamo.reset()
                torch.compiler.reset()
            block_mask = self._create_block_mask(
                kv_len,
                device,
                sliding_window_size,
                **kwargs,
            )
            if not self._use_kv_lens():
                if attention_logit_softcapping is not None:
                    score_mod = partial(logit_softcapping, thresh=thresh)
                else:
                    score_mod = None
            else:
                if attention_logit_softcapping is not None:
                    score_mod = partial(
                        logit_softcapping_and_nan_to_minus_infty, thresh=thresh
                    )
                else:
                    score_mod = nan_to_minus_infty
            attn_fn = partial(
                flex_attention,
                score_mod=score_mod,
                block_mask=block_mask,
                **self._extra_flex_attention_kwargs(args),
            )
            if self.separate_compile_caches:
                attn_fn = compile_with_own_cache(attn_fn)
            else:
                attn_fn = torch.compile(attn_fn, fullgraph=True)
            extend_kv = True if self._entries else False
            result = (attn_fn, extend_kv)
            self._entries[args] = result
            if self.num_hits is not None:
                self.num_hits[args] = 1
        elif self.num_hits is not None:
            self.num_hits[args] = self.num_hits[args] + 1
        return result

    def report(self) -> str:
        if self.num_hits is None:
            raise IndexError("Not supported. Create with 'count_hits=True'")
        parts = [
            self._args_to_str(*args) + f": {num_hits}"
            for args, num_hits in sorted(
                self.num_hits.items(),
                key=lambda x: x[1],
                reverse=True,
            )
        ]
        return "\n".join(parts)


def transform_len(
    orig_len: int,
    lens: Optional[List[int]],
    name: str,
) -> int:
    if lens is None:
        return orig_len
    else:
        try:
            return next(x for x in lens if x >= orig_len)
        except StopIteration:
            raise ValueError(f"{name}={orig_len}, must be <= {max(lens)}")


def prepare_lens(
    lens: Optional[List[int]],
    name: str,
) -> Optional[List[int]]:
    if lens is not None:
        lens = sorted(lens)
        assert all(
            x > 0 for x in lens
        ), f"{name} = {lens} invalid, must all be positive"
        assert all(
            x < y for x, y in zip(lens[:-1], lens[1:])
        ), f"{name} = {lens} invalid, must not have duplicates"
    return lens


class FlexAttnForPrefillManager(FlexAttnManager):
    """
    FlexAttention manager for prefill case
    (`q_len == kv_len, is_prefill == True`).

    Note that `flex_attention` is often not used for the prefill calls, because
    standard PyTorch SDPA is faster. It is used only with non-standard SDPA.

    If `kv_lens` is provided, then for each `kv_len` argument passed, we
    replace this with the smallest entry in `kv_lens` which is `>= kv_len`.
    If `kv_len > max(kv_lens)`, an exception is raised. This limits the number
    of compiled graphs, even if chunks with many different `kv_len` sizes come
    in. Use this if running inference including token generation with sequences
    whose prompt is frequently below the cache length.

    """

    def __init__(
        self,
        kv_lens: Optional[List[int]] = None,
        separate_compile_caches: bool = False,
        count_hits: bool = False,
    ):
        super().__init__(separate_compile_caches, count_hits)
        self.kv_lens = prepare_lens(kv_lens, "kv_lens")

    def transform_kv_len(self, kv_len: int) -> int:
        return transform_len(kv_len, self.kv_lens, "kv_len")

    def _use_kv_lens(self) -> bool:
        return self.kv_lens is not None

    def _get_args(
        self,
        kv_len: int,
        device: torch.device,
        dtype: torch.dtype,
        requires_grad: bool,
        sliding_window_size: Optional[int],
        als_signature: Optional[int],
        **kwargs,
    ) -> tuple:
        kv_len = self.transform_kv_len(kv_len)
        return kv_len, device, dtype, requires_grad, sliding_window_size, als_signature

    _ARGS_NAMES = dict(
        kv_len=0,
        device=1,
        dtype=2,
        requires_grad=3,
        sliding_window_size=4,
        als_signature=5,
    )

    @staticmethod
    def _from_args(args: tuple, name: str) -> Any:
        return args[FlexAttnForPrefillManager._ARGS_NAMES[name]]

    def _args_to_str(self, *args) -> str:
        parts = [
            f"kv_len:{self._from_args(args, 'kv_len'):5d}",
            f"requires_grad:{int(self._from_args(args, 'requires_grad')):1d}",
            f"device:{self._from_args(args, 'device')}",
            f"dtype:{self._from_args(args, 'dtype')}",
        ]
        val = self._from_args(args, "sliding_window_size")
        if val is not None:
            parts.append(f"sliding_window_size:{val:3d}")
        val = self._from_args(args, "als_signature")
        if val is not None:
            parts.append(f"als_signature:{val}")
        return ",".join(parts)

    def _create_block_mask(
        self,
        kv_len: int,
        device: torch.device,
        sliding_window_size: Optional[int],
        **kwargs,
    ) -> BlockMask:
        kv_len = self.transform_kv_len(kv_len)
        mask_mod = partial(
            causal_mask_for_prefill,
            sliding_window_size=sliding_window_size,
        )
        return create_block_mask(
            mask_mod,
            B=None,
            H=None,
            Q_LEN=kv_len,
            KV_LEN=kv_len,
            device=device,
        )


def causal_mask_for_chunk(
    batch: torch.Tensor,
    head: torch.Tensor,
    q_idx: torch.Tensor,
    kv_idx: torch.Tensor,
    offset: int,
    sliding_window_size: Optional[int],
) -> torch.Tensor:
    left_arg = q_idx + offset
    result = left_arg >= kv_idx
    if sliding_window_size is not None:
        extra_mask = (left_arg - sliding_window_size) < kv_idx
        result = result & extra_mask
    return result


def causal_mask_for_chunk_reversed(
    batch: torch.Tensor,
    head: torch.Tensor,
    q_idx: torch.Tensor,
    kv_idx: torch.Tensor,
    offset: int,
) -> torch.Tensor:
    left_arg = kv_idx + offset
    result = left_arg >= q_idx
    return result


class FlexAttnForChunkManager(FlexAttnManager):
    """
    FlexAttention manager for chunk case.

    If `*_lens` is provided (* == "q" or "kv"), then for each `*_len` argument
    passed, we replace this with the smallest entry in `*_lens` which is
    `>= *_len`. If `*_len > max(*_lens)`, an exception is raised. This limits
    the number of compiled graphs, even if chunks with many different `*_len`
    sizes come in.

    Use `kv_lens` if inference with token generation is done for sequences which
    can be smaller than the cache length. Not using `kv_lens` can lead to many
    graphs being compiled. There is no harm using `kv_lens`, given its final
    (largest) entry is equal to the (largest) cache length, since graphs are
    created only on first use.

    Using `q_lens` is generally recommended.

    `extend_kv` field: Hack used to get around issue with FlexAttention.
    Details: https://github.com/keys-vals/keys_values/issues/34.
    For unclear reasons, `enable_gqa=True` does not work, except for the first
    graph to be stored in `_entries`. This is why `extend_kv=False` for the
    first entry, `extend_kv=True` for all others. Note that the first entry
    is the most used one in general.

    Support of :func:`sdpa_flexatt_with_attn_weights`:

    First, if `forward_return_lse == True`, the compute graphs returned
    for `requires_grad == False` output `attn_outputs, aux`, where `aux.lse`
    are log-sum-exp of attention weights. Second, an extra boolean argument
    `reverse` can be passed (defaults to `False`). If this is `True`, we flip
    `query` and `key` as inputs, so that the score matrix is transposed.
    Internally, this means that :func:`causal_mask_for_chunk_reversed` is used
    instead of :func:`causal_mask_for_chunk`. In this case, `sliding_window_size`
    and `als_signature` cannot be used.
    """

    def __init__(
        self,
        kv_lens: Optional[List[int]] = None,
        q_lens: Optional[List[int]] = None,
        forward_return_lse: bool = False,
        separate_compile_caches: bool = False,
        count_hits: bool = False,
    ):
        super().__init__(separate_compile_caches, count_hits)
        self.kv_lens = prepare_lens(kv_lens, "kv_lens")
        self.q_lens = prepare_lens(q_lens, "q_lens")
        self.forward_return_lse = forward_return_lse

    def _unpack_kwargs(
        self,
        **kwargs,
    ) -> Tuple[int, int, int, bool]:
        unpacked_args = []
        for name in (
            "q_len",
            "batch_size",
            "n_head",
        ):
            if name not in kwargs:
                raise ValueError(f"{name} is required")
            unpacked_args.append(kwargs[name])
        unpacked_args.append(kwargs.get("reverse", False))
        return tuple(unpacked_args)

    def _use_kv_lens(self) -> bool:
        return self.kv_lens is not None

    def transform_kv_len(self, kv_len: int) -> int:
        return transform_len(kv_len, self.kv_lens, "kv_len")

    def transform_q_len(self, q_len: int) -> int:
        return transform_len(q_len, self.q_lens, "q_len")

    # TODO: What about q_len if reverse is True?
    def _get_args(
        self,
        kv_len: int,
        device: torch.device,
        dtype: torch.dtype,
        requires_grad: bool,
        sliding_window_size: Optional[int],
        als_signature: Optional[int],
        **kwargs,
    ) -> tuple:
        q_len, batch_size, n_head, reverse = self._unpack_kwargs(**kwargs)
        if reverse:
            if sliding_window_size is not None:
                raise ValueError("Cannot use reverse=True and sliding_window_size")
            kv_len = self.transform_q_len(kv_len)
            q_len = self.transform_kv_len(q_len)
        else:
            kv_len = self.transform_kv_len(kv_len)
            q_len = self.transform_q_len(q_len)
        return (
            q_len,
            kv_len,
            batch_size,
            n_head,
            device,
            dtype,
            requires_grad,
            sliding_window_size,
            als_signature,
            reverse,
        )

    _ARGS_NAMES = dict(
        q_len=0,
        kv_len=1,
        batch_size=2,
        n_head=3,
        device=4,
        dtype=5,
        requires_grad=6,
        sliding_window_size=7,
        als_signature=8,
        reverse=9,
    )

    @staticmethod
    def _from_args(args: tuple, name: str) -> Any:
        return args[FlexAttnForChunkManager._ARGS_NAMES[name]]

    def _args_to_str(self, *args) -> str:
        parts = [
            f"q_len:{self._from_args(args, 'q_len'):5d}",
            f"kv_len:{self._from_args(args, 'kv_len'):5d}",
            f"batch_size:{self._from_args(args, 'batch_size'):3d}",
            f"n_head:{self._from_args(args, 'n_head'):3d}",
            f"requires_grad:{int(self._from_args(args, 'requires_grad')):1d}",
            f"device:{self._from_args(args, 'device')}",
            f"dtype:{self._from_args(args, 'dtype')}",
        ]
        val = self._from_args(args, "sliding_window_size")
        if val is not None:
            parts.append(f"sliding_window_size:{val:3d}")
        val = self._from_args(args, "als_signature")
        if val is not None:
            parts.append(f"als_signature:{val}")
        parts.append(f"reverse:{int(self._from_args(args, 'reverse')):1d}")
        return ",".join(parts)

    def _create_block_mask(
        self,
        kv_len: int,
        device: torch.device,
        sliding_window_size: Optional[int],
        **kwargs,
    ) -> BlockMask:
        q_len, _, _, reverse = self._unpack_kwargs(**kwargs)
        if not reverse:
            kv_len = self.transform_kv_len(kv_len)
            q_len = self.transform_q_len(q_len)
            if q_len > kv_len:
                raise ValueError(
                    f"q_len={q_len}, kv_len={kv_len}: Must have q_len <= kv_len"
                )
            mask_mod = partial(
                causal_mask_for_chunk,
                offset=kv_len - q_len,
                sliding_window_size=sliding_window_size,
            )
        else:
            kv_len = self.transform_q_len(kv_len)
            q_len = self.transform_kv_len(q_len)
            if q_len < kv_len:
                raise ValueError(
                    f"reverse = True, q_len={q_len}, kv_len={kv_len}: Must have q_len >= kv_len"
                )
            mask_mod = partial(
                causal_mask_for_chunk_reversed,
                offset=q_len - kv_len,
            )
        return create_block_mask(
            mask_mod,
            B=None,
            H=None,
            Q_LEN=q_len,
            KV_LEN=kv_len,
            device=device,
        )

    def _extra_flex_attention_kwargs(self, args: tuple) -> Dict[str, Any]:
        requires_grad = self._from_args(args, "requires_grad")
        if self.forward_return_lse and not requires_grad:
            return {"return_aux": AuxRequest(lse=True)}
        else:
            return dict()


class FlexAttentionArgs:
    """
    Maintains managers (for prefill and chunk computations).

    Using `q_lens` is strongly recommended. You can use :func:`choose_q_lens`.
    Using `kv_lens` is strongly recommended if token generation is done. It also
    does not hurt. You can use :func:`choose_kv_lens`.

    Note: If `q_lens` is used, the expression returned by :meth:`attn_fn` for
    `is_prefill == False` must be used with `query` tensors of length
    `transform_q_len(q_len)`, which may be larger than `q_len`. The padding
    must be done by the caller.

    Args:
        kv_lens: If given, this is a list of `kv_len` buffer lengths for which
            graphs are created. Any `kv_len` passed to :meth:`attn_fn` with
            is mapped to the smallest entry `>= kv_len`.
        q_lens: If given, this is a list of `q_len` chunk lengths for which
            graphs are created. Any `q_len` passed to :meth:`attn_fn` with
            `is_prefill == False` is mapped to the smallest entry `>= q_len`.
        extend_kv: If `True` we always extend `key, value` to `n_head`. This
            needs more memory, only use if the default does not work.
        forward_return_lse: If `True`, the forward graphs also return the
            `lse` tensors. This is done for `is_prefill == False` only.
        separate_compile_caches: If `True`, each graph is compiled with a
            `torch.compile` cache of its own and with static shapes (see
            :func:`compile_with_own_cache`). Results then do not depend on the
            order in which graphs are called. Use this in tests which compare
            the logits of two code paths. Defaults to `False`, where all
            graphs share one cache.
        count_hits: If `True`, we count how many times each compiled graph is
            being used. Do not use this in the context of graph compilation:
            the extra members imply graph breaks.
    """

    def __init__(
        self,
        kv_lens: Optional[List[int]] = None,
        q_lens: Optional[List[int]] = None,
        extend_kv: bool = False,
        forward_return_lse: bool = False,
        separate_compile_caches: bool = False,
        count_hits: bool = False,
    ):
        self.attn_prefill_manager = FlexAttnForPrefillManager(
            kv_lens,
            separate_compile_caches,
            count_hits,
        )
        self.attn_chunk_manager = FlexAttnForChunkManager(
            kv_lens,
            q_lens,
            forward_return_lse,
            separate_compile_caches,
            count_hits,
        )
        self.extend_kv = extend_kv
        self.forward_return_lse = forward_return_lse
        self.separate_compile_caches = separate_compile_caches

    def attn_fn(
        self,
        q_len: int,
        kv_len: int,
        batch_size: int,
        n_head: int,
        device: torch.device,
        dtype: torch.dtype,
        requires_grad: bool,
        sliding_window_size: Optional[int],
        attention_logit_softcapping: Optional[float],
        is_prefill: bool,
        reverse: bool = False,
    ) -> Tuple[FlexAttnWithBlockMask, bool]:
        """
        If `forward_return_lse == True`, `is_prefill == False`, and
        `requires_grad == False`, the returned graph outputs two arguments:
        `attn_outputs` as usual, and `aux` of type `AuxOutput`, with the
        `lse` attribute being set.

        """
        if is_prefill:
            return (
                self.attn_prefill_manager(
                    kv_len=kv_len,
                    device=device,
                    dtype=dtype,
                    requires_grad=requires_grad,
                    sliding_window_size=sliding_window_size,
                    attention_logit_softcapping=attention_logit_softcapping,
                )[0],
                False,
            )
        else:
            if reverse and sliding_window_size is not None:
                raise ValueError("Cannot use reverse=True and sliding_window_size")
            _attn_fn, extend_kv = self.attn_chunk_manager(
                kv_len=kv_len,
                device=device,
                dtype=dtype,
                requires_grad=requires_grad,
                sliding_window_size=sliding_window_size,
                attention_logit_softcapping=attention_logit_softcapping,
                q_len=q_len,
                batch_size=batch_size,
                n_head=n_head,
                reverse=reverse,
            )
            return _attn_fn, extend_kv or self.extend_kv

    @property
    def kv_lens(self) -> Optional[List[int]]:
        return self.attn_chunk_manager.kv_lens

    @property
    def q_lens(self) -> Optional[List[int]]:
        return self.attn_chunk_manager.q_lens

    def transform_kv_len(self, kv_len: int) -> int:
        return self.attn_chunk_manager.transform_kv_len(kv_len)

    def transform_q_len(self, q_len: int) -> int:
        return self.attn_chunk_manager.transform_q_len(q_len)

    def report(self) -> str:
        if self.attn_prefill_manager.num_hits is None:
            raise IndexError("Not supported. Create with 'count_hits=True'")
        parts = []
        if self.attn_prefill_manager.num_hits:
            parts.extend(
                [
                    "FlexAttention: attn_fn graphs and usage for prefill:",
                    self.attn_prefill_manager.report(),
                ]
            )
        if self.attn_chunk_manager.num_hits:
            parts.extend(
                [
                    "FlexAttention: attn_fn graphs and usage for chunks:",
                    self.attn_chunk_manager.report(),
                ]
            )
        return "\n".join(parts)


def _pad_arguments(
    query: torch.Tensor,
    key: torch.Tensor,
    value: Optional[torch.Tensor],
    pad_q: int,
    pad_kv: int,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], int, int]:
    if pad_q > 0:
        # Use zero padding for query.
        # Importantly, zeros are appended **on the left**, not on the right.
        # The real query entries must be right-aligned with key, value,
        # otherwise our causal attention masking does not work out properly.
        # See :func:`keys_values.sdpa_wrapper.scaled_dot_product_attention`.
        query = zeropad_4d_tensor_on_left(query, pad_q)
    if pad_kv > 0:
        # Use NaN padding for `key`, zero padding for `value`.
        # We replace NaN -> -infty later when masking. Padding on left, not
        # right, for same reason as for query above.
        key = nanpad_4d_tensor_on_left(key, pad_kv)
        if value is not None:
            value = zeropad_4d_tensor_on_left(value, pad_kv)
    return query, key, value, pad_q, pad_kv


def _pad_q_kv_from_args(
    flexatt_args: FlexAttentionArgs,
    query: torch.Tensor,
    key: torch.Tensor,
    is_prefill: bool,
) -> Tuple[int, int]:
    kv_len = key.shape[2]
    q_len = query.shape[2]
    pad_kv = flexatt_args.transform_kv_len(kv_len) - kv_len
    if is_prefill:
        pad_q = pad_kv
    else:
        pad_q = flexatt_args.transform_q_len(q_len) - q_len
    return pad_q, pad_kv


def pad_arguments(
    flexatt_args: FlexAttentionArgs,
    query: torch.Tensor,
    key: torch.Tensor,
    value: Optional[torch.Tensor],
    is_prefill: bool,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], int, int]:
    pad_q, pad_kv = _pad_q_kv_from_args(flexatt_args, query, key, is_prefill)
    return _pad_arguments(
        query=query,
        key=key,
        value=value,
        pad_q=pad_q,
        pad_kv=pad_kv,
    )


def _reorder_key_value(
    key: torch.Tensor,
    value: torch.Tensor,
    token_positions: Optional[torch.Tensor],
    q_len: int,
    input_pos: InputPosNoFlagType,
    sort_if_3d: bool,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any], bool]:
    do_reorder = token_positions is not None and q_len > 1
    if do_reorder:
        key, value, extra_info = reorder_key_value(
            key,
            value,
            token_positions.detach(),
            input_pos,
            q_len,
            sort_if_3d=sort_if_3d,
        )
    else:
        extra_info = dict()
    return key, value, extra_info, do_reorder


def _sdpa_flexatt_helper_given_pad_args(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    scale_factor: Optional[ConstantOrVector],
    extend_kv: bool,
    enable_gqa: bool,
    n_head: int,
    head_size: int,
    pad_q: int,
    pad_kv: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, bool, bool, int, int]:
    if enable_gqa and extend_kv:
        key = repeat_interleave(key, n_head)
        value = repeat_interleave(value, n_head)
        enable_gqa = False
        extend_kv = True
    else:
        extend_kv = False
    # Padding due to kv_len, q_len transformations
    query, key, value, pad_q, pad_kv = _pad_arguments(
        query,
        key,
        value,
        pad_q=pad_q,
        pad_kv=pad_kv,
    )
    # Deal with non-standard `scale_factor`
    if scale_factor is not None:
        diff = scale_factor * math.sqrt(head_size)
        query = query * diff

    return query, key, value, extend_kv, enable_gqa, pad_q, pad_kv


def _sdpa_flexatt_helper(
    flexatt_args: FlexAttentionArgs,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    scale_factor: Optional[ConstantOrVector],
    extend_kv: bool,
    enable_gqa: bool,
    n_head: int,
    head_size: int,
    is_prefill: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, bool, bool, int, int]:
    pad_q, pad_kv = _pad_q_kv_from_args(flexatt_args, query, key, is_prefill)
    return _sdpa_flexatt_helper_given_pad_args(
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


def scaled_dot_product_attention_flexatt(
    flexatt_args: FlexAttentionArgs,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    scale_factor: Optional[ConstantOrVector],
    sliding_window_size: Optional[int],
    attention_logit_softcapping: Optional[float],
    input_pos: InputPosType,
    token_positions: Optional[torch.Tensor],
    annotation_callback: Optional[ReorderAnnotationCallback] = None,
    sort_if_3d: bool = True,
) -> torch.Tensor:
    """
    Computes scaled dot product attention (SDPA) using PyTorch
    `flex_attention`. This does not need reordering of `key`, `value`, since
    we can build a specific `block_mask` based on `token_positions` and
    `input_pos`.

    Can be called for prefill (`input_pos == 0`) or chunk processing
    (`input_pos > 0`). In the latter case, the KV cache buffers `key`, `value`
    must have been updated, meaning that `range(input_pos, input_pos + q_len)`
    must be in each `token_positions[b, h]`.

    Note: `flex_attention` is always called with `scale=None`, the default
    scale factor. If `scale_factor` is different, we multiply a factor into
    `query`. This avoids bogus graph re-compilations due to small numerical
    differences in `scale`.

    If `flexatt_args.kv_lens` is used, there will be left-padding of `key`,
    `value` in general. We pad `value` with zeros, but `key` with NaNs. This
    leads to the scores being masked by NaN, which are converted to
    -infty in the `score_mod` mapping. An alternative would be to mask `key`
    with zeros, then map zero scores to -infty, but this affects real zeros
    in the score matrix as well.

    Args:
        flexatt_args: Arguments for `flex_attention`. Most important are the
            managers, see :class:`FlexAttnForPrefillManager` and
            :class:`FlexAttnForChunkManager`.
        query: Queries, shape `(batch_size, n_head, q_len, head_size)`
        key: Keys, shape `(batch_size, n_query_groups, kv_len, head_size)`
        value: Values, shape `(batch_size, n_query_groups, kv_len, head_size)`
        scale_factor: Scale factor for attention
        sliding_window_size: Sliding window size, optional
        attention_logit_softcapping: Attention logit softcapping threshold,
            optional. Note that this value is quantized so the manager can
            cache compiled graphs
        input_pos: Position in input sequence. Can be passed as tensor, see
            comments for `InputPosType`
        token_positions: Only if `input_pos > 0`. Contains token positions
            in KV cache, shape `(batch_size, n_query_groups, kv_len)`. If not
            given for `input_pos > 0`, it is equivalent to `arange(kv_len)`.
        annotation_callback: If this is given and `key, value` are reordered,
            the results are passed to this callback.
        sort_if_3d: See :func:`reorder_key_value`.

    Returns:
        Attention outputs, shape `(batch_size, n_head, q_len, head_size)`

    """
    batch_size, n_head, n_query_groups, q_len, kv_len, head_size = sdpa_check_args(
        query,
        key,
        value,
    )
    input_pos_explicit = not isinstance(input_pos, tuple)
    if input_pos_explicit:
        is_prefill = input_pos == 0
    else:
        input_pos, is_prefill = input_pos
    if is_prefill:
        if q_len != kv_len:
            raise ValueError(
                f"For input_pos=0, must have q_len == kv_len, but have q_len = {q_len}, kv_len = {kv_len}"
            )
        if token_positions is not None:
            raise ValueError("For input_pos=0, must have token_positions=None")
    else:
        if token_positions is not None and token_positions.shape != key.shape[:-1]:
            raise ValueError(
                f"token_positions.shape = {token_positions.shape}, key.shape = {key.shape}: Not compatible"
            )
    enable_gqa = n_query_groups < n_head
    key, value, extra_info, _ = _reorder_key_value(
        key=key,
        value=value,
        token_positions=token_positions,
        input_pos=input_pos,
        q_len=q_len,
        sort_if_3d=sort_if_3d,
    )

    requires_grad = query.requires_grad or key.requires_grad or value.requires_grad
    attn_fn, extend_kv = flexatt_args.attn_fn(
        q_len=q_len,
        kv_len=kv_len,
        batch_size=batch_size,
        n_head=n_head,
        device=query.device,
        dtype=query.dtype,
        requires_grad=requires_grad,
        sliding_window_size=sliding_window_size,
        attention_logit_softcapping=attention_logit_softcapping,
        is_prefill=is_prefill,
    )
    # KV extension, padding, deal with `scale_factor`
    query, key, value, extend_kv, enable_gqa, pad_q, _ = _sdpa_flexatt_helper(
        flexatt_args=flexatt_args,
        query=query,
        key=key,
        value=value,
        scale_factor=scale_factor,
        extend_kv=extend_kv,
        enable_gqa=enable_gqa,
        n_head=n_head,
        head_size=head_size,
        is_prefill=is_prefill,
    )
    if annotation_callback is not None:
        annotation_callback(key, value, extra_info, extend_kv)

    result = attn_fn(
        query=query,
        key=key,
        value=value,
        scale=None,
        enable_gqa=enable_gqa,
    )
    if flexatt_args.forward_return_lse and not requires_grad and not is_prefill:
        assert isinstance(result, tuple), (
            type(result),
            flexatt_args.forward_return_lse,
            requires_grad,
        )
        result = result[0]
    else:
        assert isinstance(result, torch.Tensor), (
            type(result),
            flexatt_args.forward_return_lse,
            requires_grad,
        )
    if pad_q > 0:
        result = result[:, :, (-q_len):, :].clone()
    return result


def choose_q_lens(
    chunk_size: int,
    num_q_lens: int,
    add_one: bool = True,
) -> Optional[List[int]]:
    """
    Chooses `q_lens` argument for :class:`FlexAttentionArgs`. This supports
    `q_len` values up to `chunk_size`. The list is equi-spaced, containing
    `chunk_size`.

    Args:
        chunk_size: Maximum `q_len` size, is contained in `q_lens`
        num_q_lens: `len(q_lens) = num_q_lens + int(add_one)`
        add_one: If `True`, then `q_lens[0] = 1` as additional entry. This
            makes sense if the model is ever used to generate tokens. It does
            not hurt, because a graph for length 1 is created only if
            `q_len == 1` is encountered.

    """
    if num_q_lens < chunk_size:
        q_lens = [
            math.ceil(i * chunk_size / num_q_lens) for i in range(1, num_q_lens + 1)
        ]
        if add_one and q_lens[0] > 1:
            q_lens.insert(0, 1)
    else:
        q_lens = None
    return q_lens


def choose_kv_lens(
    cache_length: int,
    num_kv_lens: int,
    min_val: Optional[int] = None,
) -> Optional[List[int]]:
    """
    Chooses `kv_lens` argument for :class:`FlexAttentionArgs`. Call this
    passing the largest cache length as `cache_length`. The list is equi-spaced,
    containing `cache_length` as final entry.

    Args:
        cache_length: Maximum `kv_len` size, is contained in `kv_lens`
        num_kv_lens: `len(kv_lens) = num_kv_lens`
        min_val: If given, this is the smallest entry

    """
    assert num_kv_lens >= 1
    if num_kv_lens < cache_length:
        if min_val is None or num_kv_lens == 1:
            kv_lens = [
                math.ceil(i * cache_length / num_kv_lens)
                for i in range(1, num_kv_lens + 1)
            ]
        else:
            assert cache_length > min_val
            a = (cache_length - min_val) / (num_kv_lens - 1)
            kv_lens = [round(a * x) + min_val for x in range(num_kv_lens)]
    else:
        kv_lens = None
    return kv_lens


MIN_HEAD_DIM = 16


def sdpa_flexatt_with_attn_weights(
    flexatt_args: FlexAttentionArgs,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    scale_factor: Optional[ConstantOrVector],
    attention_logit_softcapping: Optional[float],
    input_pos: InputPosType,
    token_positions: Optional[torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Baseline implementation for SDPA returning attention weights summed over
    query axis alongside attention outputs. This is done by calling PyTorch
    `flex_attention` twice. Details are provided in a technical report.

    Can be called for `input_pos > 0` and in `no_grad` mode only. Moreover,
    `sliding_window_size` and `attention_logit_softcapping` are not supported.
    And we must have `flexatt_args.forward_return_lse == True`.

    Arguments `query, key, value` are cast to `float32` for the reverse call,
    since otherwise numerical errors arise which do not happen for other
    SDPA variants.

    Args:
        flexatt_args: Arguments for `flex_attention`. Must have
            `forward_return_lse == True`.
        query: Queries, shape `(batch_size, n_head, q_len, head_size)`
        key: Keys, shape `(batch_size, n_query_groups, kv_len, head_size)`
        value: Values, shape `(batch_size, n_query_groups, kv_len, head_size)`
        scale_factor: Scale factor for attention
        attention_logit_softcapping: Attention logit softcapping threshold,
            optional. Note that this value is quantized so the manager can
            cache compiled graphs
        input_pos: Position in input sequence. Must be positive
        token_positions: Contains token positions in KV cache, shape
            `(batch_size, n_query_groups, kv_len)`. If not given, it is
            equivalent to `arange(kv_len)`.

    Returns:
        `(attn_outputs, attn_weights)`, where `attn_outputs` has shape
        `(batch_size, n_head, q_len, head_size)`, `attn_weights` has shape
        `(batch_size, n_head, kv_len)`.

    """
    batch_size, n_head, n_query_groups, q_len, kv_len, head_size = sdpa_check_args(
        query,
        key,
        value,
    )
    dtype = query.dtype
    if query.requires_grad or key.requires_grad or value.requires_grad:
        raise ValueError("Cannot be used with autograd")
    input_pos_explicit = not isinstance(input_pos, tuple)
    if input_pos_explicit:
        is_prefill = input_pos == 0
    else:
        input_pos, is_prefill = input_pos
    if is_prefill:
        raise ValueError("input_pos must be positive")
    if not flexatt_args.forward_return_lse:
        raise ValueError("flexatt_args.forward_return_lse must be True")
    if token_positions is not None and token_positions.shape != key.shape[:-1]:
        raise ValueError(
            f"token_positions.shape = {token_positions.shape}, key.shape = {key.shape}: Not compatible"
        )
    enable_gqa = n_query_groups < n_head
    key, value, extra_info, do_reorder = _reorder_key_value(
        key=key,
        value=value,
        token_positions=token_positions,
        input_pos=input_pos,
        q_len=q_len,
        sort_if_3d=True,
    )

    # (1) First call: SDPA(Q, K, V)
    attn_kwargs = dict(
        batch_size=batch_size,
        n_head=n_head,
        device=query.device,
        requires_grad=False,
        sliding_window_size=None,
        attention_logit_softcapping=attention_logit_softcapping,
        is_prefill=False,
    )
    attn_fn, extend_kv = flexatt_args.attn_fn(
        q_len=q_len,
        kv_len=kv_len,
        dtype=dtype,
        reverse=False,
        **attn_kwargs,
    )
    # KV extension, padding, deal with `scale_factor`
    query_pd, key_pd, value_pd, extend_kv, enable_gqa, pad_q, pad_kv = (
        _sdpa_flexatt_helper(
            flexatt_args=flexatt_args,
            query=query,
            key=key,
            value=value,
            scale_factor=scale_factor,
            extend_kv=extend_kv,
            enable_gqa=enable_gqa,
            n_head=n_head,
            head_size=head_size,
            is_prefill=False,
        )
    )

    attn_output, aux = attn_fn(
        query=query_pd,
        key=key_pd,
        value=value_pd,
        scale=None,
        enable_gqa=enable_gqa,
    )
    if pad_q > 0:
        attn_output = attn_output[:, :, (-q_len):, :].clone()

    # (2) Second call: SDPA_rev(K, Q, V_tilde)
    if not extend_kv:
        # Second call cannot use `enable_gqa=True`
        key = repeat_interleave(key, n_head)
    attn_fn, _ = flexatt_args.attn_fn(
        q_len=kv_len,
        kv_len=q_len,
        dtype=torch.float32,
        reverse=True,
        **attn_kwargs,
    )
    key_pd, query_pd, _, _, _ = pad_arguments(
        flexatt_args,
        key,
        query,
        value=None,
        is_prefill=False,
    )
    # Multiply by a factor `exp(mean_lse)` here, divide by the same below
    mean_lse = aux.lse.mean(dim=-1, keepdim=True)
    vtil_vec = torch.exp(-(aux.lse - mean_lse))
    if pad_q > 0:
        vtil_vec[:, :, :pad_q] = 0.0
    value_tilde = torch.cat(
        (
            vtil_vec.unsqueeze(-1),
            torch.zeros(
                (1, 1, 1, 1),
                dtype=torch.float32,
                device=query.device,
            ).expand(*vtil_vec.shape, MIN_HEAD_DIM - 1),
        ),
        dim=-1,
    )
    # Cast for better accuracy
    query_pd = query_pd.to(dtype=torch.float32)
    key_pd = key_pd.to(dtype=torch.float32)
    output2, aux = attn_fn(
        query=key_pd,
        key=query_pd,
        value=value_tilde,
        scale=None,
        enable_gqa=False,
    )
    attn_weights = output2[:, :, :, 0] * torch.exp(aux.lse - mean_lse)
    if pad_kv > 0:
        attn_weights = attn_weights[:, :, (-kv_len):]
    if n_query_groups < n_head:
        # Undo `repeat_interleave`
        attn_weights = torch.mean(
            attn_weights.view(
                batch_size,
                n_query_groups,
                -1,
                kv_len,
            ),
            dim=2,
        )
    if do_reorder:
        # Undo reordering
        attn_weights = reorder_inverse(attn_weights, **extra_info)

    return attn_output, attn_weights
