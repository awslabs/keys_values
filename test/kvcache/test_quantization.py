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
from itertools import product
from typing import List, Optional

import torch
from torch.linalg import vector_norm
import pytest

from keys_values.config import Config
from litgpt.utils import _RunIf

from keys_values.kvcache.base import KVCacheParams
from keys_values.kvcache.buffers import KVCacheBuffersParams
from keys_values.kvcache.basics import KVCacheWithBuffers
from keys_values.kvcache.factory import KVCacheFactory
from keys_values.kvcache.quant_buffers import QuantizedKVCacheBuffers
from keys_values.kvcache.quantize.pytorch import TorchBasicQuantizer
from keys_values.kvcache.quantize.bitsandbytes import (
    ALLOWED_BLOCK_SIZE,
    ALLOWED_SOURCE_DTYPES,
    BitsAndBytesQuantizer,
    determine_blocksize,
)
from keys_values.kvcache.test_utils import (
    create_kv_cache,
    random_tensor,
    random_keys_values,
    cache_names_and_devices,
    random_args_cache_forward,
    random_index,
    device_for_cache_name,
)
from keys_values.kvcache.test_shadow import use_new_kvcache_code
from keys_values.model import GPT
from keys_values.utils import randint_torch


def args_for_one_cache(
    cname: str,
    dtypes: Optional[List[torch.dtype]] = None,
) -> List[tuple]:
    if dtypes is None:
        dtypes = [torch.float32, torch.float16, torch.bfloat16]
    return [
        (a, b) + c
        for a, b, c in product(
            dtypes,
            [False, True],
            cache_names_and_devices(
                filter_name=lambda name: name.startswith(cname)
                and not name.endswith("default"),
            ),
        )
    ]


@pytest.mark.parametrize(
    "dtype, blocks_over_heads, name, device",
    args_for_one_cache("dense"),
)
def test_quantization_error(dtype, blocks_over_heads, name, device):
    seed = 31415927
    torch.random.manual_seed(seed)
    print(
        f"dtype={dtype}, blocks_over_heads={blocks_over_heads}, name={name}, device={device}"
    )

    if "bnb" in name and not blocks_over_heads:
        # Minimum blocksize for bitsandbytes is 64
        head_sizes = (64, 128, 256)
    else:
        head_sizes = (16, 32, 64)
    max_i = len(head_sizes) - 1
    batch_size = 3
    n_query_groups = 4
    params = [
        KVCacheParams(
            max_batch_size=batch_size * 2 ** (max_i - i),
            n_query_groups=4,
            cache_length=32,
            head_size=head_size,
            n_head=4,
            dtype=dtype,
        )
        for i, head_size in enumerate(head_sizes)
    ]
    cache_length = params[0].cache_length

    kv_caches = [
        create_kv_cache(name, p, blocks_over_heads=blocks_over_heads) for p in params
    ]
    keys = random_tensor(params[-1], num=cache_length)
    assert keys.shape == (batch_size, n_query_groups, cache_length, head_sizes[-1])
    # Errors with larger blocksize
    q_errors = []
    for i, kv_cache in enumerate(kv_caches[:-1]):
        # Split blocks into parts
        n_parts = 2 ** (max_i - i)
        head_size = head_sizes[i]
        assert n_parts * head_size == head_sizes[-1]
        assert n_parts * batch_size == params[i].max_batch_size
        _keys = (
            keys.view(*keys.shape[:-1], n_parts, head_size)
            .permute(
                3,
                0,
                1,
                2,
                4,
            )
            .reshape(n_parts * batch_size, n_query_groups, -1, head_size)
        )
        # Errors with smaller blocksize (should be smaller)
        # Only error for keys, ignore for values
        errors = kv_cache.kv_buffers.quantization_error(_keys, _keys)[0].view(
            n_parts,
            batch_size,
            n_query_groups,
            -1,
        )
        assert errors.shape[-1] == cache_length
        errors = vector_norm(errors, dim=0)
        q_errors.append(errors)
    q_errors.append(kv_caches[-1].kv_buffers.quantization_error(keys, keys)[0])
    assert q_errors[0].shape == q_errors[1].shape
    assert q_errors[0].shape == q_errors[2].shape
    # Weak test: The smaller the blocksize, the smaller the error should be,
    # but this holds only "on average", since `round` is used in quantization,
    # which is strongly nonlinear
    total_sz = q_errors[0].numel()
    # bitsandbytes uses non-linear codes (dynamic 8-bit map, FP4). With
    # `blocks_over_heads=True`, the per-position relation is violated for more
    # than a quarter of positions for many seeds (about 1 in 9 seeds for 8-bit,
    # 7 in 10 for 4-bit), even though the round-trip output matches
    # bitsandbytes applied directly per position (see
    # `test_bitsandbytes_blocks_over_heads_layout`). In this case, we check
    # that the mean error decreases instead.
    check_mean_only = "bnb" in name and blocks_over_heads
    for i in range(2):
        index_lt = torch.lt(q_errors[i + 1], q_errors[i])
        num_lt = int(index_lt.sum().item())
        if num_lt > 0:
            hs_gt = params[i + 1].head_size
            hs_lt = params[i].head_size
            index_lt = index_lt.nonzero()
            print(f"{num_lt} violations of total {total_sz}")
            for row in index_lt:
                print(
                    f"{row.tolist()}: err{hs_gt} = {q_errors[i + 1][*row]:.7f} < {q_errors[i][*row]:.7f} = err{hs_lt}"
                )
        if check_mean_only:
            assert q_errors[i].mean() < q_errors[i + 1].mean()
        else:
            # Only a fraction of the comparisons should violate the relation
            # which holds "on average"
            assert num_lt < total_sz / 4


@pytest.mark.parametrize(
    "dtype, blocks_over_heads, name, device",
    args_for_one_cache("lastrec"),
)
def test_concatenation(dtype, blocks_over_heads, name, device):
    seed = 31415927
    torch.random.manual_seed(seed)
    print(
        f"name={name}, dtype={dtype}, blocks_over_heads={blocks_over_heads}, device={device}"
    )

    vocab_size = 128
    params = KVCacheParams(
        max_batch_size=3,
        n_query_groups=4,
        cache_length=32,
        head_size=64,
        n_head=4,
        dtype=dtype,
    )
    cache_length = params.cache_length
    kv_cache = create_kv_cache(name, params, blocks_over_heads=blocks_over_heads)
    data = random_args_cache_forward(
        params,
        num=cache_length,
        vocab_size=vocab_size,
        device=device,
    )
    if use_new_kvcache_code(kv_cache):
        kv_cache(data["query"], data["key"], data["value"], data["token_idx"])
    else:
        kv_cache._prefill(data["key"], data["value"], data["token_idx"])
    positions = random_index(
        params,
        0,
        cache_length,
        num=7,
        device=device,
    )
    keys_1, values_1 = kv_cache.kv_buffers.get_slots(positions)
    kv_cache.kv_buffers.set_slots(positions, keys_1, values_1)
    keys_2, values_2 = kv_cache.kv_buffers.get_slots(positions)
    acc_kwargs = dict(rtol=0.01, atol=0.05)
    torch.testing.assert_close(keys_1, keys_2, **acc_kwargs)
    torch.testing.assert_close(values_1, values_2, **acc_kwargs)


@pytest.mark.parametrize(
    "dtype, blocks_over_heads, name, device",
    args_for_one_cache("lastrec"),
)
def test_quantizer_states(dtype, blocks_over_heads, name, device):
    seed = 31415927
    torch.random.manual_seed(seed)

    vocab_size = 128
    params = KVCacheParams(
        max_batch_size=3,
        n_query_groups=4,
        cache_length=32,
        head_size=64,
        n_head=4,
        dtype=dtype,
    )
    cache_length = params.cache_length
    kv_cache = create_kv_cache(name, params, blocks_over_heads=blocks_over_heads)
    data = random_args_cache_forward(
        params,
        num=cache_length,
        vocab_size=vocab_size,
        device=device,
    )
    if use_new_kvcache_code(kv_cache):
        kv_cache(data["query"], data["key"], data["value"], data["token_idx"])
    else:
        kv_cache._prefill(data["key"], data["value"], data["token_idx"])
    kv_buffers = kv_cache.kv_buffers
    quantizer_k = kv_buffers.quantizer_k
    quantizer_v = kv_buffers.quantizer_v
    checkpoint = (
        quantizer_k.create_quantizer_state(device=device),
        quantizer_v.create_quantizer_state(device=device),
    )
    for _ in range(50):
        k_and_v = kv_buffers.get_keys_values()
        before_k = k_and_v.keys().clone()
        before_v = k_and_v.values().clone()
        # Copy certain range into checkpoint
        start = randint_torch(0, 3 * cache_length // 4)
        end = randint_torch(start + 1, cache_length)
        checkpoint[0].copy_()
        checkpoint[1].copy_()
        # Overwrite this range with new values
        new_keys, new_values = random_keys_values(params, end - start)
        quantizer_k.quantize(start, end, new_keys)
        quantizer_v.quantize(start, end, new_values)
        # Restore from checkpoint
        checkpoint[0].restore()
        checkpoint[1].restore()
        k_and_v = kv_buffers.get_keys_values()
        after_k = k_and_v.keys().clone()
        after_v = k_and_v.values().clone()
        # Content must be restored
        torch.testing.assert_close(before_k, after_k)
        torch.testing.assert_close(before_v, after_v)


_MAX_TEMP_SIZE_IN_BYTES = 2**16


class _TorchBasicQuantizer(TorchBasicQuantizer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def _chunk_size(self, num_slots: int) -> int:
        return max(
            min(num_slots, int(_MAX_TEMP_SIZE_IN_BYTES / self._bytes_per_entry)),
            1,
        )


@_RunIf(min_cuda_gpus=1)
def test_explore_bitsandbytes():
    from bitsandbytes.functional import quantize_4bit, quantize_blockwise

    seed = 31415927
    torch.random.manual_seed(seed)

    device = torch.device("cuda:0")
    num_dtypes = len(ALLOWED_SOURCE_DTYPES)
    num_repeats = 64 * num_dtypes

    code_4 = None
    code_8 = None
    for rep in range(num_repeats):
        blocksize = ALLOWED_BLOCK_SIZE[randint_torch(0, len(ALLOWED_BLOCK_SIZE) - 1)]
        if rep % 2 == 0:
            quant_func = partial(quantize_4bit, blocksize=blocksize)
            num_bits = 4
        else:
            quant_func = partial(quantize_blockwise, blocksize=blocksize)
            num_bits = 8
        dtype = ALLOWED_SOURCE_DTYPES[rep % num_dtypes]
        n_query_groups = randint_torch(1, 4)
        params = KVCacheParams(
            max_batch_size=randint_torch(1, 4),
            n_query_groups=n_query_groups,
            cache_length=randint_torch(16, 64),
            head_size=blocksize,
            n_head=n_query_groups,
            dtype=dtype,
        )
        num_channels = params.max_batch_size * n_query_groups * params.cache_length

        x = random_tensor(params, num=params.cache_length, device=device)
        shape = (params.max_batch_size, n_query_groups, params.cache_length)
        assert x.shape == shape + (blocksize,)
        assert x.device == device
        q_x, state = quant_func(x)
        lines = [
            f"\nx.shape = {tuple(x.shape)}",
            f"x.dtype = {x.dtype}",
            f"num_bits = {num_bits}",
            f"blocksize = {blocksize}",
            f"num_channels = {num_channels}",
            f"q_x.shape = {tuple(q_x.shape)}",
            f"q_x.dtype = {q_x.dtype}",
            f"absmax.shape = {tuple(state.absmax.shape)}",
            f"absmax.dtype = {state.absmax.dtype}",
            f"state.shape = {state.shape}",
            f"state.dtype = {state.dtype}",
            f"state.offset = {state.offset}",
            f"state.quant_type = {state.quant_type}",
        ]
        print("\n".join(lines))
        assert state.dtype == x.dtype
        assert tuple(state.absmax.shape) == (num_channels,)
        assert state.absmax.dtype == torch.float32
        absmax_cmp = x.to(torch.float32).view(-1, blocksize).abs().max(dim=-1)[0]
        torch.testing.assert_close(state.absmax, absmax_cmp)
        assert state.offset is None
        assert q_x.dtype == torch.uint8
        if num_bits == 4:
            if code_4 is None:
                code_4 = state.code
            else:
                torch.testing.assert_close(state.code, code_4)
            assert tuple(q_x.shape) == (num_channels * blocksize // 2, 1)
            assert state.shape == x.shape
            assert state.quant_type == "fp4"
        else:
            if code_8 is None:
                code_8 = state.code
            else:
                torch.testing.assert_close(state.code, code_8)
            assert q_x.shape == x.shape
            assert state.shape is None
            assert state.quant_type is None
        # Test memory layout for `q_x`
        start = randint_torch(0, params.cache_length // 2)
        end = randint_torch(start + 1, params.cache_length)
        # Note: Without `contiguous`, this fails! Apparently, `quant_func`
        # needs contiguous memory, fails otherwise
        xpart = x[:, :, start:end, :].contiguous()
        q_xpart, state_part = quant_func(xpart)
        absmax_cmp = xpart.to(torch.float32).view(-1, blocksize).abs().max(dim=-1)[0]
        torch.testing.assert_close(state_part.absmax, absmax_cmp)
        num = end - start
        full = state.absmax.view(*shape)
        part = state_part.absmax.view(*shape[:-1], num)
        torch.testing.assert_close(full[:, :, start:end], part)
        if num_bits == 4:
            size_parts = params.max_batch_size * n_query_groups * num
            assert tuple(state_part.absmax.shape) == (size_parts,)
            assert tuple(q_xpart.shape) == (size_parts * blocksize // 2, 1)
            full = q_x.view(*shape, -1)
            part = q_xpart.view(*shape[:-1], num, -1)
            assert full.shape[-1] == blocksize // 2
            assert part.shape[-1] == blocksize // 2
            torch.testing.assert_close(full[:, :, start:end, :], part)
        else:
            torch.testing.assert_close(q_x[:, :, start:end, :], q_xpart)


@pytest.mark.parametrize(
    "n_query_groups, head_size, blocksize, blocks_per_position",
    [
        (8, 128, 1024, 1),
        (16, 80, 256, 5),
        (32, 136, 256, 17),
        # Zero-padded to the next multiple of 64
        (1, 96, 128, 1),
        (2, 80, 64, 3),
        (12, 38, 512, 1),
        (26, 20, 64, 9),
        (1, 16, 64, 1),
    ],
)
def test_bitsandbytes_determine_blocksize(
    n_query_groups,
    head_size,
    blocksize,
    blocks_per_position,
):
    # Does not need a GPU or bitsandbytes. The result must not depend on the
    # batch size
    for batch_size in (1, 3, 8):
        shape = (batch_size, n_query_groups, 16, head_size)
        assert determine_blocksize(shape) == (blocksize, blocks_per_position)


def args_bitsandbytes_with_blocks_over_heads() -> List[tuple]:
    qnames = ["bnb-quantized8", "bnb-quantized4"]
    # (batch_size, n_query_groups, head_size, blocksize, blocks_per_position,
    # is_valid). Blocks are formed over the `n_query_groups * head_size` values
    # of each (batch, slot) position, so neither `blocksize` nor
    # `blocks_per_position` depend on `batch_size`. If no allowed block size
    # divides this number, positions are zero-padded to the next multiple
    # of 64.
    args = [
        (1, 16, 5 * 16, 256, 5, True),
        (3 * 4, 8, 7 * 16, 128, 7, True),
        (1, 1, 1024, 1024, 1, True),
        (16, 32, 17 * 8, 256, 17, True),
        # 456 values, padded to 512
        (4, 3 * 4, 19 * 2, 512, 1, True),
        (3 * 16, 5 * 32, 7 * 16, 512, 5 * 7, True),
        # 520 values, padded to 576 = 9 * 64
        (1, 2 * 13, 4 * 5, 64, 9, True),
        (1, 8, 128, 1024, 1, True),
        (4, 8, 128, 1024, 1, True),
        # 96 values, padded to 128
        (2, 1, 3 * 32, 128, 1, True),
        # head_size must be even
        (2, 4, 33, 64, 3, False),
    ]
    return [
        (qname,) + tup[:3] + ((tup[4], tup[3] // (i + 1)), tup[-1])
        for i, qname in enumerate(qnames)
        for tup in args
    ]


@_RunIf(min_cuda_gpus=1)
@pytest.mark.parametrize(
    "qname, batch_size, n_query_groups, head_size, shape, is_valid",
    args_bitsandbytes_with_blocks_over_heads(),
)
def test_bitsandbytes_with_blocks_over_heads(
    qname,
    batch_size,
    n_query_groups,
    head_size,
    shape,
    is_valid,
):
    name = "lastrec-" + qname
    device = torch.device("cuda:0")
    print(
        f"qname={qname}, batch_size={batch_size}, n_query_groups={n_query_groups}, head_size={head_size}, shape={shape}, is_valid={is_valid}"
    )
    params = KVCacheParams(
        max_batch_size=batch_size,
        n_query_groups=n_query_groups,
        cache_length=32,
        head_size=head_size,
        n_head=n_query_groups * 2,
        dtype=torch.float32,
    )
    if is_valid:
        kv_cache = create_kv_cache(name, params, blocks_over_heads=True)
        quantizer_k = kv_cache.kv_buffers.quantizer_k
        assert isinstance(quantizer_k, BitsAndBytesQuantizer)
        quant_shape = quantizer_k._quant_shape
        required_shape = (batch_size, params.cache_length) + shape
        assert quant_shape == required_shape
    else:
        with pytest.raises(ValueError):
            kv_cache = create_kv_cache(name, params, blocks_over_heads=True)


def _bnb_reference_roundtrip(
    x: torch.Tensor,
    blocksize: int,
    num_bits: int,
    padded_size: int,
) -> torch.Tensor:
    """
    Quantizes and dequantizes `x` of shape
    `(batch_size, n_query_groups, num, head_size)` with bitsandbytes directly:
    the `n_query_groups * head_size` values of each (batch, slot) position are
    zero-padded to `padded_size` and split into blocks of size `blocksize`.

    """
    from bitsandbytes.functional import (
        quantize_4bit,
        dequantize_4bit,
        quantize_blockwise,
        dequantize_blockwise,
    )

    batch_size, n_query_groups, num, head_size = x.shape
    position_size = n_query_groups * head_size
    rows = x.transpose(1, 2).reshape(-1, position_size)
    rows = torch.nn.functional.pad(rows, (0, padded_size - position_size))
    rows = rows.reshape(-1, blocksize).contiguous()
    if num_bits == 4:
        q_x, state = quantize_4bit(rows, blocksize=blocksize, quant_type="fp4")
        dq_x = dequantize_4bit(q_x, quant_state=state)
    else:
        q_x, state = quantize_blockwise(rows, blocksize=blocksize)
        dq_x = dequantize_blockwise(q_x, quant_state=state)
    dq_x = dq_x.view(-1, padded_size)[:, :position_size]
    return dq_x.reshape(batch_size, num, n_query_groups, head_size).transpose(1, 2)


@_RunIf(min_cuda_gpus=1)
@pytest.mark.parametrize(
    "num_bits, dtype, n_query_groups, head_size, blocksize, padded_size",
    [
        a + b
        for a, b in product(
            product([8, 4], [torch.float32, torch.bfloat16]),
            [
                (8, 128, 1024, 1024),
                # 16 * 80 = 1280 values per position, 5 blocks of size 256
                (16, 80, 256, 1280),
                # 96 values per position, padded to one block of size 128
                (1, 96, 128, 128),
                # 160 values per position, padded to 3 blocks of size 64
                (2, 80, 64, 192),
            ],
        )
    ],
)
def test_bitsandbytes_blocks_over_heads_layout(
    num_bits,
    dtype,
    n_query_groups,
    head_size,
    blocksize,
    padded_size,
):
    """
    With `blocks_over_heads=True`, blocks must not contain values from
    different (batch, slot) positions. In particular, the quantization of one
    sequence must not depend on the other sequences in the batch. If needed,
    positions are zero-padded.

    """
    seed = 31415927
    torch.random.manual_seed(seed)
    device = device_for_cache_name("bnb-quantized8")
    max_batch_size, cache_length = 4, 16
    shape = (max_batch_size, n_query_groups, cache_length, head_size)
    quantizer = BitsAndBytesQuantizer(
        shape=shape,
        source_dtype=dtype,
        num_bits=num_bits,
        blocks_over_heads=True,
        allocate_buffers=True,
        device=device,
    )
    x = torch.randn(shape, dtype=dtype, device=device)
    quantizer.quantize(0, cache_length, x)
    dq_x = quantizer.dequantize(0, cache_length)
    # Same as quantizing each (batch, slot) position on its own
    torch.testing.assert_close(
        dq_x,
        _bnb_reference_roundtrip(x, blocksize, num_bits, padded_size),
        rtol=0,
        atol=0,
    )
    # Much larger values in sequence 0 do not change the other sequences
    x_large = x.clone()
    x_large[0] *= 100
    quantizer.quantize(0, cache_length, x_large)
    dq_x_large = quantizer.dequantize(0, cache_length)
    torch.testing.assert_close(dq_x[1:], dq_x_large[1:], rtol=0, atol=0)
    # Effective batch size smaller than the maximum: unused rows are padded
    # with zeros, which must not change the result
    batch_size = 2
    quantizer.allocate_buffers(batch_size, device)
    assert quantizer.batch_size == batch_size
    quantizer.quantize(0, cache_length, x[:batch_size])
    torch.testing.assert_close(
        quantizer.dequantize(0, cache_length),
        dq_x[:batch_size],
        rtol=0,
        atol=0,
    )
    assert quantizer.blocksize == blocksize
    # A priori size estimate must match the allocated buffers, also if there
    # are several blocks per position or padding
    params = KVCacheBuffersParams(
        max_batch_size=max_batch_size,
        n_query_groups=n_query_groups,
        head_size=head_size,
        device=device,
        dtype=dtype,
    )
    size_apriori = BitsAndBytesQuantizer.size_estimate_apriori(
        params,
        cache_length=cache_length,
        blocks_over_heads=True,
        num_bits=num_bits,
    )
    assert size_apriori == quantizer.size_estimate()


def write_back_all(caches: List[KVCacheWithBuffers]):
    for cache in caches:
        cache.kv_buffers.write_back()


def compare_buffers(
    caches1: List[KVCacheWithBuffers],
    caches2: List[KVCacheWithBuffers],
):
    assert len(caches1) == len(caches2)
    for block_idx, (cache1, cache2) in enumerate(zip(caches1, caches2)):
        buffer1 = cache1.kv_buffers
        buffer2 = cache2.kv_buffers
        assert isinstance(buffer1, QuantizedKVCacheBuffers)
        assert isinstance(buffer2, QuantizedKVCacheBuffers)
        if isinstance(buffer1.quantizer_k, TorchBasicQuantizer):
            compare_these = [
                (
                    buffer1.quantizer_k.quant_scales,
                    buffer2.quantizer_k.quant_scales,
                    "k_quant_scales",
                ),
                (
                    buffer1.quantizer_k.quant_zero_points,
                    buffer2.quantizer_k.quant_zero_points,
                    "k_quant_zero_points",
                ),
                (
                    buffer1.quantizer_v.quant_scales,
                    buffer2.quantizer_v.quant_scales,
                    "v_quant_scales",
                ),
                (
                    buffer1.quantizer_v.quant_zero_points,
                    buffer2.quantizer_v.quant_zero_points,
                    "v_quant_zero_points",
                ),
                (
                    buffer1.quantizer_k.quant_buffer,
                    buffer2.quantizer_k.quant_buffer,
                    "k_quant_buffer",
                ),
                (
                    buffer1.quantizer_v.quant_buffer,
                    buffer2.quantizer_v.quant_buffer,
                    "v_quant_buffer",
                ),
            ]
        else:
            compare_these = [
                (
                    buffer1.quantizer_k.quant_absmax,
                    buffer2.quantizer_k.quant_absmax,
                    "k_quant_absmax",
                ),
                (
                    buffer1.quantizer_v.quant_absmax,
                    buffer2.quantizer_v.quant_absmax,
                    "v_quant_absmax",
                ),
                (
                    buffer1.quantizer_k.quant_buffer,
                    buffer2.quantizer_k.quant_buffer,
                    "k_quant_buffer",
                ),
                (
                    buffer1.quantizer_v.quant_buffer,
                    buffer2.quantizer_v.quant_buffer,
                    "v_quant_buffer",
                ),
            ]
        for x1, x2, name in compare_these:
            print(f"Comparing {block_idx}: {name}")
            torch.testing.assert_close(x1, x2)


def check_same_events(
    cache1: KVCacheWithBuffers,
    caches2: List[KVCacheWithBuffers],
):
    events_all = [str(x) for x in cache1.kv_buffers.dequant_buffers.debug_events]
    _events_all = set(events_all)
    events_sep = [
        [str(x) for x in cache.kv_buffers.dequant_buffers.debug_events]
        for cache in caches2
    ]
    _events_sep = set()
    for lst in events_sep:
        _events_sep.update(lst)
    if _events_all != _events_sep:
        lines = ["Event log for common:"] + events_all
        for idx, events in enumerate(events_sep):
            lines.append(f"Event log for cache in layer {idx}")
            lines.extend(events)
        print("\n".join(lines))
        assert 1 == 0


def args_quantized_buffers_write_back() -> List[tuple]:
    args = []
    for cname in ("lastrec", "h2o"):
        args.extend([(a, c, d) for a, b, c, d in args_for_one_cache(cname) if b])
    return args


@pytest.mark.parametrize(
    "dtype, name, device",
    args_quantized_buffers_write_back(),
)
def test_quantized_buffers_write_back(dtype, name, device):
    seed = 31415927
    torch.random.manual_seed(seed)
    batch_size = 4
    cache_length = 64

    config = Config(
        n_layer=8,
        n_head=8,
        n_query_groups=4,
        n_embd=8 * 64,
        block_size=128,
        vocab_size=48,
        rotary_percentage=1,
    )
    params = KVCacheParams(
        max_batch_size=batch_size,
        n_query_groups=config.n_query_groups,
        cache_length=cache_length,
        head_size=config.head_size,
        n_head=config.n_head,
        dtype=dtype,
    )
    with torch.device(device):
        gpt_model = GPT(config)
    gpt_model.apply(gpt_model._init_weights)  # Initialize
    # Create caches
    # Share the same dequantization buffers
    caches_common = KVCacheFactory.create(
        gpt_model=gpt_model,
        name=name,
        max_batch_size=batch_size,
        dtype=dtype,
        cache_length=cache_length,
    )
    caches_common[0].kv_buffers.dequant_buffers.start_debug_event_protocol()
    # Separate dequantization buffers
    caches_separate = [
        KVCacheFactory.create_single(
            name=name,
            config=config,
            max_batch_size=batch_size,
            cache_length=cache_length,
            block_idx=block_idx,
            device=device,
            dtype=dtype,
        )
        for block_idx in range(config.n_layer)
    ]
    # Do the same with different caches
    # Prefill
    print(f"name={name}, dtype={dtype}, device={device}")
    print(f"Prefill: {cache_length}")
    num_prefill = caches_common[0].max_prefill_length
    if num_prefill is None:
        num_prefill = cache_length
    for c_comm, c_sep in zip(caches_common, caches_separate):
        c_sep.kv_buffers.dequant_buffers.start_debug_event_protocol()
        data = random_args_cache_forward(
            params,
            num=num_prefill,
            vocab_size=config.vocab_size,
            device=device,
        )
        c_comm(**data)
        c_sep(**data)
    write_back_all(caches_common)
    write_back_all(caches_separate)
    check_same_events(caches_common[0], caches_separate)
    compare_buffers(caches_common, caches_separate)
    # Several updates
    for n_upd in range(5):
        q_len = min(
            randint_torch(1, cache_length // 2),
            caches_common[0].max_forward_length(),
        )
        print(f"Update {n_upd}: {q_len}")
        for c_comm, c_sep in zip(caches_common, caches_separate):
            # If this is not done, the dequant buffers content is used without
            # reading from quantized, which gives differences
            c_sep.kv_buffers.drop_association()
            data = random_args_cache_forward(
                params,
                num=q_len,
                vocab_size=config.vocab_size,
                device=device,
            )
            c_comm(**data)
            c_sep(**data)
        write_back_all(caches_common)
        write_back_all(caches_separate)
        check_same_events(caches_common[0], caches_separate)
        compare_buffers(caches_common, caches_separate)


# TODO:
# We currently skip 'bnb-quantized*', because the test is meant to only work
# for linear min-max quantization. Need to find a variant for "bnb"
@pytest.mark.parametrize(
    "dtype, blocks_over_heads, name, device",
    args_for_one_cache("dense", dtypes=[torch.float32, torch.float16]),
)
def test_no_error(dtype, blocks_over_heads, name, device):
    seed = 31415927
    torch.random.manual_seed(seed)
    if not ("bnb" in name):
        print(
            f"dtype={dtype}, blocks_over_heads={blocks_over_heads}, name={name}, device={device}"
        )
        head_size = 64
        batch_size = 3
        n_query_groups = 4
        cache_length = 32
        params = KVCacheParams(
            max_batch_size=batch_size,
            n_query_groups=n_query_groups,
            cache_length=cache_length,
            head_size=head_size,
            n_head=4,
            dtype=dtype,
        )
        is_4bit = name[-1] == "4"
        assert is_4bit or name[-1] == "8"
        kinds = ("as_is", "shift", "scale", "shift_scale")
        if dtype == torch.float32:
            tol_shift_scale = dict(rtol=1e-5, atol=0.025)
        else:
            tol_shift_scale = dict(rtol=0.005, atol=0.1)
        tol_kwargss = (dict(),) * 3 + (tol_shift_scale,)

        kv_cache = create_kv_cache(
            name,
            params,
            blocks_over_heads=blocks_over_heads,
        )
        kv_buffers = kv_cache.kv_buffers
        # Sample internal data: Must contain smallest and largest along final
        # dim
        low = 0
        high = 16 if is_4bit else 256
        shape = (batch_size, n_query_groups, cache_length, head_size)
        int_data = {
            name: torch.randint(low=low, high=high, size=shape, device=device)
            for name in ("key", "value")
        }
        kwargs = dict(dtype=int_data["key"].dtype, device=device)
        vals = [low, high - 1]
        srcs = [
            torch.tensor([val], **kwargs)
            .view(1, 1, 1, 1)
            .expand(
                *shape[:-1],
                1,
            )
            for val in vals
        ]
        for arr in int_data.values():
            indexes = [
                torch.randint(0, head_size, size=shape[:-1], device=device)
                for _ in vals
            ]
            equal_ind = indexes[0] == indexes[1]
            if equal_ind.any().item():
                current = indexes[1][equal_ind]
                indexes[1][equal_ind] = torch.remainder(current + 1, head_size)
            assert not (indexes[0] == indexes[1]).any().item()
            for index, src in zip(indexes, srcs):
                arr.scatter_(dim=-1, index=index.unsqueeze(-1), src=src)

        print(int_data["key"][0, 0, 0, :])
        if blocks_over_heads:
            orig_shape = (batch_size, cache_length)
            view_shape = (batch_size, 1, cache_length, 1)
        else:
            orig_shape = (batch_size, n_query_groups, cache_length)
            view_shape = orig_shape + (1,)
        for kind, tol_kwargs in zip(kinds, tol_kwargss):
            print(f"\nkind = {kind}")
            if "shift" in kind:
                shifts = {
                    k: torch.randint(
                        -1024,
                        1024,
                        orig_shape,
                        device=device,
                    ).view(*view_shape)
                    for k in int_data.keys()
                }
            if "scale" in kind:
                scales = {
                    k: torch.randn(
                        *orig_shape,
                        dtype=torch.float32,
                        device=device,
                    )
                    .exp()
                    .view(*view_shape)
                    for k in int_data.keys()
                }
            if kind == "as_is":
                data = {k: v.to(dtype=dtype) for k, v in int_data.items()}
            elif kind == "shift":
                data = {k: (v + shifts[k]).to(dtype=dtype) for k, v in int_data.items()}
            elif kind == "scale":
                data = {k: (v * scales[k]).to(dtype=dtype) for k, v in int_data.items()}
            else:
                data = {
                    k: ((v + shifts[k]) * scales[k]).to(dtype=dtype)
                    for k, v in int_data.items()
                }
            if kind == "shift_scale":
                print(
                    f"shift = {shifts['key'][0, 0, 0, 0]}, scale = {scales['key'][0, 0, 0, 0]}"
                )
                print(data["key"][0, 0, 0, :])
            kv_buffers.prefill(**data)
            kv_buffers.drop_association()  # Triggers write back
            k_and_v = kv_buffers.get_keys_values()
            if kind == "shift_scale":
                print(k_and_v.keys()[0, 0, 0, :])
            torch.testing.assert_close(data["key"], k_and_v.keys(), **tol_kwargs)
            torch.testing.assert_close(data["value"], k_and_v.values(), **tol_kwargs)
