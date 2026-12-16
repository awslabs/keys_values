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
from itertools import product
import math
import os
from typing import Tuple, Optional, List, Dict, Callable, Literal

import torch

from keys_values.config import Config

from keys_values.attention.base import (
    KeysAndValues,
    eager_scaled_dot_product_attention,
)
from keys_values.attention.attention_utils import build_mask_cache
from keys_values.kvcache.base import KVCacheParams, KVCache
from keys_values.kvcache.basics import KVCacheWithBuffers
from keys_values.kvcache.factory import KVCacheFactory as KVCacheFactory_old
from keys_values.kvcache.new.basics import GenericKVCache
from keys_values.kvcache.new.factory import KVCacheFactory as KVCacheFactory_new
from keys_values.kvcache.test_shadow import (
    ShadowKVCacheFactory,
    KVCacheReplayLog_oldornew,
    use_new_kvcache_code,
    get_primary_cache,
)
from keys_values.model import GPT

# Tests run quite slowly for "mps". If this changes, switch this to True
RUN_TESTS_FOR_MPS = False

ENV_VAR_SKIP_CUDA_TESTS = "KEYSVALS_SKIP_CUDA_TESTS"

ENV_VAR_KVCACHE_CODE_VARIANT = "KEYSVALS_KVCACHE_CODE_VARIANT"

KVCACHE_SUPPORTED_CODE_VARIANT = ("old", "new", "shadow")

DEFAULT_KVCACHE_CODE_VARIANT = "new"


def _get_code_variant(
    code_variant: Optional[str],
) -> str:
    if code_variant is not None:
        return code_variant
    code_variant = os.environ.get(ENV_VAR_KVCACHE_CODE_VARIANT)
    if code_variant is not None and code_variant not in KVCACHE_SUPPORTED_CODE_VARIANT:
        raise ValueError(
            f"Environment variable {ENV_VAR_KVCACHE_CODE_VARIANT}: Value "
            f"'{code_variant}' not supported, must be in {KVCACHE_SUPPORTED_CODE_VARIANT}"
        )
    return DEFAULT_KVCACHE_CODE_VARIANT if code_variant is None else code_variant


def create_kv_cache(
    name: str,
    params: KVCacheParams,
    block_idx: int = 0,
    code_variant: Optional[Literal["old", "new", "shadow"]] = None,
    return_from_old: bool = True,
    **kwargs,
) -> KVCache:
    code_variant = _get_code_variant(code_variant)
    config = Config(
        n_embd=params.n_head * params.head_size,
        n_head=params.n_head,
        n_query_groups=params.n_query_groups,
        n_layer=1,
    )
    create_kwargs = dict(
        name=name,
        config=config,
        max_batch_size=params.max_batch_size,
        cache_length=params.cache_length,
        block_idx=block_idx,
        dtype=params.dtype,
        cache_kwargs=kwargs,
    )
    if code_variant == "old":
        return KVCacheFactory_old.create_single(**create_kwargs)
    elif code_variant == "new":
        return KVCacheFactory_new.create_single(**create_kwargs)
    else:
        return ShadowKVCacheFactory.create_single(
            **create_kwargs,
            return_from_old=return_from_old,
        )


def tensor_is_simple(x: torch.Tensor) -> bool:
    assert x.ndim > 1
    x = x.view(-1, x.shape[-1])
    other = x[0].unsqueeze(0).expand(*x.shape)
    return x.equal(other)


def random_tensor(
    params: KVCacheParams,
    num: Optional[int] = None,
    is_query: bool = False,
    batch_size: Optional[int] = None,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    if batch_size is None:
        batch_size = params.max_batch_size
    if num is None:
        num = params.cache_length
    dim1 = params.n_head if is_query else params.n_query_groups
    shape = (batch_size, dim1, num, params.head_size)
    return torch.randn(*shape, device=device, dtype=params.dtype)


def random_keys_values(
    params: KVCacheParams,
    num: Optional[int] = None,
    device: Optional[torch.device] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    keys = random_tensor(params, num, device=device)
    values = random_tensor(params, num, device=device)
    return keys, values


def random_args_cache_forward(
    params: KVCacheParams,
    num: int,
    vocab_size: Optional[int] = None,
    device: Optional[torch.device] = None,
) -> Dict[str, torch.Tensor]:
    query = random_tensor(params, num=num, is_query=True, device=device)
    kv = random_keys_values(params, num=num, device=device)
    result = {
        "query": query,
        "key": kv[0],
        "value": kv[1],
    }
    if vocab_size is not None:
        result["token_idx"] = torch.randint(
            low=0,
            high=vocab_size,
            size=(params.max_batch_size, num),
            device=device,
        )
    return result


def range_from_args(
    data: Dict[str, torch.Tensor],
    start: int,
    end: int,
    only_query: bool = False,
) -> Dict[str, torch.Tensor]:
    result = {"query": data["query"][:, :, start:end, :]}
    if not only_query:
        result.update(
            {
                "key": data["key"][:, :, start:end, :],
                "value": data["value"][:, :, start:end, :],
            }
        )
        if "token_idx" in data:
            result["token_idx"] = data["token_idx"][:, start:end]
    else:
        result.update({"key": data["key"], "value": data["value"]})
        if "token_idx" in data:
            result["token_idx"] = data["token_idx"]
    return result


def random_index(
    params: KVCacheParams,
    start: int,
    end: int,
    num: Optional[int] = None,
    batch_size: Optional[int] = None,
    device: Optional[torch.device] = None,
):
    """
    Creates 3D random index of shape `(batch_size, params.n_query_groups, num)`.
    Each `result[b, h, :]` is a random subset of `range(start, end)`, no
    duplicates.

    """
    if batch_size is None:
        batch_size = params.max_batch_size
    if num is None:
        num = params.cache_length
    diff = end - start
    if diff < num:
        raise ValueError(f"end - start = {diff}, must be >= num = {num}")
    index_kwargs = dict(dtype=torch.int64, device=device)
    result = torch.empty(
        (batch_size, params.n_query_groups, num),
        **index_kwargs,
    )
    for b in range(batch_size):
        for h in range(params.n_query_groups):
            result[b, h, :] = (torch.randperm(diff, **index_kwargs) + start)[:num]
    return result


def compute_attn_weights(
    query: torch.Tensor,
    k_and_v: KeysAndValues,
    **sdpa_kwargs,
) -> torch.Tensor:
    q_len, head_size = query.shape[-2:]
    kv_len = k_and_v.keys().shape[-2]
    assert q_len <= kv_len
    # Need causal mask
    kwargs = dict(dtype=query.dtype, device=query.device)
    mask = build_mask_cache(
        max_seq_length=q_len,
        sliding_window_size=None,
        **kwargs,
    )
    if q_len < kv_len:
        _pad_zeros = torch.zeros((1, 1), **kwargs).expand(q_len, kv_len - q_len)
        mask = torch.cat((mask, _pad_zeros), dim=-1)
    _, attn_weights = eager_scaled_dot_product_attention(
        query=query,
        k_and_v=k_and_v,
        scale_factor=1.0 / math.sqrt(head_size),
        use_blocking=False,
        return_attn_weights=True,
        input_pos=0,
        token_positions=None,
        sliding_window_size=None,
        mask=mask,
        **sdpa_kwargs,
    )
    return attn_weights


def attention_mask_forward(
    q_len: int,
    k_len: int,
    dtype: torch.dtype,
    device: Optional[torch.device] = None,
) -> Optional[torch.Tensor]:
    assert q_len <= k_len
    if q_len <= 1:
        return None
    if device is None:
        device = torch.device("cpu")
    mask = torch.cat(
        (
            torch.zeros(q_len, k_len - q_len, dtype=dtype, device=device),
            torch.ones(q_len, q_len, dtype=dtype, device=device).triu(diagonal=1),
        ),
        dim=-1,
    )
    mask.masked_fill_(mask.bool(), torch.finfo(dtype).min)
    return mask.view(1, 1, q_len, k_len)


def test_bitsandbytes() -> bool:
    from bitsandbytes.cextension import COMPILED_WITH_CUDA

    return COMPILED_WITH_CUDA


def copy_gradients(
    model: torch.nn.Module,
    device: Optional[torch.device] = None,
) -> Dict[str, torch.Tensor]:
    return {
        name: param.grad.data.to(device=device, copy=True)
        for name, param in model.named_parameters()
        if param.grad is not None
    }


def available_backends(do_mps: bool = True) -> List[torch.device]:
    result = [torch.device("cpu")]
    if do_mps and RUN_TESTS_FOR_MPS and torch.backends.mps.is_available():
        result.append(torch.device("mps"))
    run_cuda_tests = os.environ.get(ENV_VAR_SKIP_CUDA_TESTS) is None
    if run_cuda_tests and torch.cuda.is_available():
        result.append(torch.device("cuda:0"))
    return result


def cache_name_is_bitsandbytes(name: str) -> bool:
    return name[:-1].endswith("bnb-quantized")


def cache_name_gpu_only(name: str) -> bool:
    return cache_name_is_bitsandbytes(name)


def device_for_cache_name(name: str) -> torch.device:
    if cache_name_gpu_only(name):
        device = torch.device("cuda:0")
    else:
        device = torch.device("cpu")
    return device


def filter_cache_names(names: List[str]) -> List[str]:
    run_cuda_tests = os.environ.get(ENV_VAR_SKIP_CUDA_TESTS) is None
    if run_cuda_tests and torch.cuda.is_available():
        return names
    else:
        return [name for name in names if not cache_name_gpu_only(name)]


def cache_names_and_devices(
    only_cpu: bool = False,
    filter_name: Callable[[str], bool] = None,
) -> List[Tuple[str, torch.device]]:
    if filter_name is None:
        filter_name = lambda name: True
    result = []
    for name, device in product(
        KVCacheFactory_old.supported_names(),
        available_backends(),
    ):
        if filter_name(name):
            is_cpu = device.type != "cuda"
            if (is_cpu and not cache_name_gpu_only(name)) or (
                not is_cpu and not only_cpu
            ):
                result.append((name, device))
    return result


def product_with_devices(
    list_tuples: List[tuple],
    arg_names: str,
) -> Tuple[str, List[tuple]]:
    return "device, " + arg_names, [
        (a,) + b
        for a, b in product(
            available_backends(),
            list_tuples,
        )
    ]


def debug_print_gradients(model: torch.nn.Module):
    rows = []
    for name, param in model.named_parameters():
        if param.requires_grad:
            if param.grad is not None:
                row = f"{name}: {param.grad.data.shape}"
            else:
                row = f"{name}: None"
            rows.append(row)
    print("\n".join(rows))


def get_replay_logs(gpt_model: GPT) -> List[KVCacheReplayLog_oldornew]:
    kv_caches = gpt_model.get_kv_caches()
    if use_new_kvcache_code(kv_caches[0]):
        if any(
            c is None or not isinstance(get_primary_cache(c), GenericKVCache)
            for c in kv_caches
        ):
            raise IndexError(
                "All blocks of GPT model must have KV caches of type GenericKVCache assigned"
            )
        return [get_primary_cache(c).policy.get_replay_log() for c in kv_caches]
    else:
        if any(
            c is None or not isinstance(get_primary_cache(c), KVCacheWithBuffers)
            for c in kv_caches
        ):
            raise IndexError(
                "All blocks of GPT model must have KV caches of type KVCacheWithBuffers assigned"
            )
        if not all(get_primary_cache(c).do_replay_logging for c in kv_caches):
            raise IndexError(
                "All KV caches of GPT model must have replay logging activated"
            )
        return [get_primary_cache(c).get_replay_log() for c in kv_caches]
