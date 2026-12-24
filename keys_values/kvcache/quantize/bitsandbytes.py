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
import os
from typing import Tuple, Optional, Dict

import torch
from torch.linalg import vector_norm

from keys_values.array_limit import TemporaryArrayLimit
from keys_values.kvcache.buffers import KVCacheBuffersParams
from keys_values.kvcache.quantize.quantization import (
    Quantizer,
    QuantizerState,
)
from keys_values.utils import bits_for_torch_dtype, bitsize_of

ALLOWED_BLOCK_SIZE = (64, 128, 256, 512, 1024, 2048, 4096)

ALLOWED_SOURCE_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


def determine_blocksize(shape: Tuple[int, ...]) -> Tuple[int, int]:
    """
    Block size for `blocks_over_heads == True`. The `n_query_groups * head_size`
    values of one (batch, slot) position are zero-padded to the smallest
    multiple of `min(ALLOWED_BLOCK_SIZE)`, which is then split into blocks of
    the largest size in :const:`ALLOWED_BLOCK_SIZE` dividing it. Blocks never
    span different batch entries or slots, so the quantization of one sequence
    does not depend on other sequences in the batch. Padding values are zero,
    so they do not change the absmax of a block.

    Returns:
        `(blocksize, blocks_per_position)`. The padded size of a position is
        `blocksize * blocks_per_position`.

    """
    _, n_query_groups, _, head_size = shape
    min_blocksize = min(ALLOWED_BLOCK_SIZE)
    padded_size = -(-n_query_groups * head_size // min_blocksize) * min_blocksize
    for blocksize in reversed(ALLOWED_BLOCK_SIZE):
        if padded_size % blocksize == 0:
            return blocksize, padded_size // blocksize


class BitsAndBytesQuantizer(Quantizer):
    def __init__(
        self,
        shape: Tuple[int, int, int, int],
        source_dtype: torch.dtype,
        num_bits: int,
        blocks_over_heads: bool = False,
        allocate_buffers: bool = False,
        device: Optional[torch.device] = None,
        tmp_array_limit_gb: Optional[TemporaryArrayLimit] = None,
    ):
        """
        For this quantizer, the blocksize must lie in :const:`ALLOWED_BLOCK_SIZE`,
        which constrains us a bit more.

        If `blocks_over_heads == False`, we try `blocksize = head_size` first.
        If this does not work, we use `_determine_blocksize` to choose the
        blocksize. If `blocks_over_heads == True`, we do this immediately.
        In this case, the `n_query_groups * head_size` values for each
        (batch, slot) position are split into one or more blocks, but a block
        never contains values from different positions. The blocksize
        therefore does not depend on the batch size. If no size in
        :const:`ALLOWED_BLOCK_SIZE` divides `n_query_groups * head_size`, each
        position is zero-padded first (see :func:`determine_blocksize`).

        For this quantizer, if `self.batch_size < self.shape[0]`, we still
        quantize and dequantize the full buffers, but then only use the slices
        according to `self.batch_size`.

        `tmp_array_limit_gb` provides access to the maximum size of temporary
        buffers which can be used here.

        """
        super().__init__(
            shape,
            source_dtype,
            blocks_over_heads,
            tmp_array_limit_gb,
        )
        if source_dtype not in self.supported_source_dtypes():
            raise ValueError(
                f"source_dtype = {source_dtype} is not supported, must be in {self.supported_source_dtypes()}"
            )
        if num_bits not in (4, 8):
            raise ValueError(f"num_bits = {num_bits}, must be 4 or 8")
        self._four_bits = num_bits == 4
        self.target_dtype = torch.uint8
        batch_size, n_query_groups, cache_length, head_size = shape
        self.max_batch_size = batch_size
        if head_size % 2 == 1:
            raise ValueError(f"head_size {head_size}, must be even")
        self._init_blocksize_quant_shape()
        bits_per_entry = num_bits + 2 * bits_for_torch_dtype(torch.float32)
        self._bytes_per_entry = (
            batch_size * (n_query_groups * head_size + self._padding) / 8
        ) * bits_per_entry
        # Allocate buffers (optional)
        self.quant_buffer = None
        self.quant_absmax = None
        self._batch_size = None
        if allocate_buffers:
            self.allocate_buffers(batch_size, device)
        self._quant_code = None
        self._initialize()

    @property
    def device(self) -> Optional[torch.device]:
        return self.quant_buffer.device if self.quant_buffer is not None else None

    @property
    def batch_size(self) -> Optional[int]:
        return self._batch_size

    def _init_blocksize_quant_shape(self):
        batch_size, n_query_groups, cache_length, head_size = self.shape
        fin_denom = 2 if self._four_bits else 1
        done = False
        blocks_over_heads = self.blocks_over_heads
        while not done:
            if blocks_over_heads:
                # The `n_query_groups * head_size` values of each (batch, slot)
                # position are zero-padded by `self._padding` values if needed,
                # and split into `blocks_per_position` blocks, each of a size
                # in :const:`ALLOWED_BLOCK_SIZE`. A block never crosses into
                # another position, as for :class:`TorchBasicQuantizer` (which
                # uses a single block per position).
                self.blocksize, blocks_per_position = determine_blocksize(self.shape)
                self._padding = (
                    self.blocksize * blocks_per_position - n_query_groups * head_size
                )
                self._quant_shape = (
                    batch_size,
                    cache_length,
                    blocks_per_position,
                    self.blocksize // fin_denom,
                )
                self.blocks_over_heads = True
            else:
                self.blocksize = head_size
                self._padding = 0
                self._quant_shape = (
                    batch_size * n_query_groups,
                    cache_length,
                    self.blocksize // fin_denom,
                )
            if self.blocksize in ALLOWED_BLOCK_SIZE:
                done = True
            elif not blocks_over_heads:
                print(
                    f"blocksize = {self.blocksize} not supported. Trying with blocks_over_heads=True."
                )
                blocks_over_heads = True

    def allocate_buffers(
        self,
        batch_size: int,
        device: Optional[torch.device] = None,
    ):
        if not (0 < batch_size <= self.max_batch_size):
            raise ValueError(
                f"batch_size = {batch_size} must be in (0, {self.max_batch_size}]"
            )
        if device is None:
            if self.buffers_are_allocated:
                device = self.device
            else:
                device = torch.get_default_device()
        # Note: If buffers are allocated with batch size >= `batch_size`, they
        # are not re-allocated
        if (
            not self.buffers_are_allocated
            or batch_size > self.shape[0]
            or device != self.device
        ):
            if device is None:
                raise ValueError("device is not set. Use device argument")
            self.shape = (batch_size,) + self.shape[1:]
            self._init_blocksize_quant_shape()
            shape = self._quant_shape
            self.quant_buffer = torch.zeros(
                shape,
                dtype=self.target_dtype,
                device=device,
            )
            self.quant_absmax = torch.zeros(
                shape[:-1],
                dtype=torch.float32,
                device=device,
            ).fill_(0)
        self._batch_size = batch_size  # Effective batch size

    def _initialize(self):
        quant_func = self._quantize_func()
        x = torch.arange(self.blocksize, dtype=self.source_dtype, device=self.device)
        _, quant_state = quant_func(x)
        self._quant_code = quant_state.code

    def deallocate(self):
        if self.buffers_are_allocated:
            del self.quant_buffer
            self.quant_buffer = None
            del self.quant_absmax
            self.quant_absmax = None
            self._batch_size = None

    @property
    def buffers_are_allocated(self) -> bool:
        return self.quant_buffer is not None

    def _quantize(
        self,
        start: int,
        end: int,
        values: torch.Tensor,
    ):
        if not self.buffers_are_allocated:
            raise IndexError("Quantizer buffers are not allocated")
        if self.batch_size != values.shape[0]:
            raise ValueError(
                f"batch_size = {self.batch_size}, values.shape[0] = {values.shape[0]}. Must be equal. Use `allocate_buffers` to adjust batch_size"
            )
        num_slots = end - start
        chunk_size = self._chunk_size(num_slots)
        quant_func = self._quantize_func()
        # `q_x` and `_values` are temporary. The complexity here is to keep them
        # below :const:`MAX_TEMP_SIZE_IN_BYTES` bytes. The sizes of `scales`
        # and `zero_points` are ignored.
        curr_start = start
        for lstart in range(0, num_slots, chunk_size):
            lend = lstart + min(chunk_size, num_slots - lstart)
            csize = lend - lstart
            if self.batch_size == self.shape[0]:
                _values = values[:, :, lstart:lend, :]
            else:
                add_me = self.shape[0] - self.batch_size
                assert add_me > 0
                add_shape = (add_me, values.shape[1], csize, values.shape[3])
                _values = torch.cat(
                    (
                        values[:, :, lstart:lend, :],
                        torch.zeros(
                            add_shape, dtype=values.dtype, device=values.device
                        ),
                    ),
                    dim=0,
                )
            if self.blocks_over_heads:
                # (batch, n_query_groups, slot, head_size)
                #   -> (batch, slot, n_query_groups, head_size)
                _values = _values.transpose(1, 2)
                if self._padding > 0:
                    _values = torch.nn.functional.pad(
                        _values.reshape(*_values.shape[:2], -1),
                        (0, self._padding),
                    )
            _values = _values.reshape(
                -1,
                self.blocksize,
            ).contiguous()
            q_x, quant_state = quant_func(_values)
            curr_end = curr_start + csize
            # Works for both cases, since the slot dimension is always
            # `quant_buffer.shape[1]`
            dim0 = self.quant_buffer.shape[0]
            inner_shape = self.quant_buffer.shape[2:]
            q_x = q_x.view(dim0, csize, *inner_shape)
            absmax = quant_state.absmax.view(dim0, csize, *inner_shape[:-1])
            # Look at [curr_start, curr_end)
            self.quant_buffer[:, curr_start:curr_end] = q_x
            self.quant_absmax[:, curr_start:curr_end] = absmax
            del q_x
            curr_start = curr_end

    def _dequantize(
        self,
        start: int,
        end: int,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if not self.buffers_are_allocated:
            raise IndexError("Quantizer buffers are not allocated")
        q_x = self.quant_buffer[:, start:end]
        absmax = self.quant_absmax[:, start:end]
        num_slots = end - start
        chunk_size = self._chunk_size(num_slots)
        final_dim = self.quant_buffer.shape[-1]
        dequant_func = self._dequantize_func()
        out_parts = []  # Used only if `out` not given
        for lstart in range(0, num_slots, chunk_size):
            lend = lstart + min(chunk_size, num_slots - lstart)
            csize = lend - lstart
            absmax_part = absmax[:, lstart:lend]
            quant_state = self._get_quantstate(
                absmax=absmax_part,
                shape=(absmax_part.numel(), self.blocksize),
            )
            qq_x = q_x[:, lstart:lend].reshape(-1, final_dim).contiguous()
            _out = dequant_func(qq_x, quant_state=quant_state)
            del qq_x
            if self.blocks_over_heads:
                _out = _out.reshape(self.shape[0], csize, -1)
                if self._padding > 0:
                    _out = _out[:, :, : -self._padding]
                _out = _out.reshape(
                    self.shape[0],
                    csize,
                    self.shape[1],
                    self.shape[3],
                ).transpose(1, 2)
            else:
                _out = _out.reshape(*self.shape[:2], csize, self.shape[3])
            if out is not None:
                out[:, :, lstart:lend, :] = _out[: self.batch_size, ...]
                del _out
            else:
                out_parts.append(_out[: self.batch_size, ...])
        if out is not None:
            return out
        else:
            return torch.cat(out_parts, dim=-2)

    def _chunk_size(self, num_slots: int) -> int:
        max_tmp_sizes_bytes = self.tmp_array_limit_gb_value() * (2**30)
        return max(
            min(num_slots, int(max_tmp_sizes_bytes / self._bytes_per_entry)),
            1,
        )

    def _quantize_func(self) -> callable:
        if self._four_bits:
            from bitsandbytes.functional import quantize_4bit

            quant_func = partial(quantize_4bit, blocksize=self.blocksize)
        else:
            from bitsandbytes.functional import quantize_blockwise

            quant_func = partial(quantize_blockwise, blocksize=self.blocksize)

        return quant_func

    def _dequantize_func(self) -> callable:
        if self._four_bits:
            from bitsandbytes.functional import dequantize_4bit

            dequant_func = partial(dequantize_4bit, blocksize=self.blocksize)
        else:
            from bitsandbytes.functional import dequantize_blockwise

            dequant_func = partial(dequantize_blockwise, blocksize=self.blocksize)

        return dequant_func

    def _get_quantstate(
        self,
        absmax: torch.Tensor,
        shape: Tuple[int, ...],
    ):
        from bitsandbytes.functional import QuantState

        return QuantState(
            absmax.flatten(),
            shape=shape if self._four_bits else None,
            code=self._quant_code,
            blocksize=self.blocksize,
            quant_type="fp4" if self._four_bits else None,
            dtype=self.source_dtype,
        )

    def size_estimate(self) -> Tuple[int, Dict[str, int]]:
        if not self.buffers_are_allocated:
            raise IndexError("Buffers are not allocated. Call 'quantize' first")
        sz_buffer = bitsize_of(self.quant_buffer)
        sz_states = bitsize_of(self.quant_absmax)
        return sz_buffer + sz_states, dict(buffer=sz_buffer, q_states=sz_states)

    @staticmethod
    def size_estimate_apriori(
        params: KVCacheBuffersParams,
        **kwargs,
    ) -> Tuple[int, Dict[str, int]]:
        cache_length = kwargs.get("cache_length")
        if cache_length is None:
            raise IndexError("Argument 'cache_length' is missing")
        else:
            cache_length = int(cache_length)
        blocks_over_heads = kwargs.get("blocks_over_heads")
        if blocks_over_heads is None:
            raise IndexError("Argument 'blocks_over_heads' is missing")
        else:
            blocks_over_heads = bool(blocks_over_heads)
        source_dtype = params.dtype
        if source_dtype is None:
            raise IndexError("Argument 'params.dtype' must be given")
        else:
            assert isinstance(source_dtype, torch.dtype)
        num_bits = kwargs.get("num_bits")
        if num_bits is None:
            raise IndexError("Argument 'num_bits' is missing")
        else:
            num_bits = int(num_bits)
            if num_bits not in (4, 8):
                raise ValueError("Argument 'num_bits' must be either 4 or 8")
        # Same fallback as in `_init_blocksize_quant_shape`
        if params.head_size not in ALLOWED_BLOCK_SIZE:
            blocks_over_heads = True
        if blocks_over_heads:
            blocksize, blocks_per_position = determine_blocksize(
                (
                    params.max_batch_size,
                    params.n_query_groups,
                    cache_length,
                    params.head_size,
                )
            )
            num_blocks = params.max_batch_size * cache_length * blocks_per_position
        else:
            blocksize = params.head_size
            num_blocks = params.max_batch_size * params.n_query_groups * cache_length
        # Includes padding, if any
        num_values = num_blocks * blocksize
        sz_buffer = num_values * num_bits
        sz_states = num_blocks * bits_for_torch_dtype(torch.float32)
        return sz_buffer + sz_states, dict(buffer=sz_buffer, q_states=sz_states)

    def quantization_error(self, x: torch.Tensor) -> torch.Tensor:
        # Quantize
        quant_func = self._quantize_func()
        dequant_func = self._dequantize_func()
        if self.blocks_over_heads:
            _x = x.transpose(1, 2)
            rows = _x.reshape(*_x.shape[:2], -1)
            if self._padding > 0:
                rows = torch.nn.functional.pad(rows, (0, self._padding))
            q_x, state = quant_func(rows.reshape(-1, self.blocksize).contiguous())
            dq_x = dequant_func(q_x, quant_state=state).view(rows.shape)
            if self._padding > 0:
                dq_x = dq_x[:, :, : -self._padding]
            dq_x = dq_x.reshape(_x.shape).transpose(1, 2)
        else:
            q_x, state = quant_func(x.reshape(-1, self.blocksize).contiguous())
            dq_x = dequant_func(q_x, quant_state=state).view_as(x)
        return vector_norm(x - dq_x, dim=-1, dtype=torch.float32)

    def create_quantizer_state(
        self,
        device: Optional[torch.device] = None,
        storage_path: Optional[str] = None,
        cache_length: Optional[int] = None,
        **kwargs,
    ) -> "QuantizerState":
        return BitsAndBytesQuantizerState(
            quantizer=self,
            device=device,
            storage_path=storage_path,
            cache_length=cache_length,
            **kwargs,
        )

    @staticmethod
    def supported_source_dtypes() -> Tuple[torch.dtype, ...]:
        return ALLOWED_SOURCE_DTYPES

    @staticmethod
    def minimum_blocksize() -> int:
        return min(ALLOWED_BLOCK_SIZE)

    @staticmethod
    def supported_blocksizes() -> Tuple[int, ...]:
        return ALLOWED_BLOCK_SIZE

    def clone(
        self,
        device: Optional[torch.device] = None,
        **kwargs,
    ) -> Quantizer:
        if device is None:
            device = self.device
        result = BitsAndBytesQuantizer(
            shape=self.shape,
            source_dtype=self.source_dtype,
            num_bits=4 if self._is_4bit else 8,
            blocks_over_heads=self.blocks_over_heads,
            allocate_buffers=True,
            device=device,
            tmp_array_limit_gb=self.tmp_array_limit_gb,
        )
        if self.buffers_are_allocated:
            result.quant_buffer.copy_(self.quant_buffer)
            result.quant_absmax.copy_(self.quant_absmax)
        return result

    def restore_from(self, other: Quantizer) -> None:
        assert isinstance(other, BitsAndBytesQuantizer)
        if not other.buffers_are_allocated:
            raise ValueError("other must have allocated buffers")
        if not self.buffers_are_allocated:
            self.allocate_buffers(
                batch_size=other.batch_size,
                device=other.device,
            )
        self.quant_buffer.copy_(other.quant_buffer)
        self.quant_absmax.copy_(other.quant_absmax)


class BitsAndBytesQuantizerState(QuantizerState):
    def __init__(
        self,
        quantizer: BitsAndBytesQuantizer,
        device: Optional[torch.device] = None,
        storage_path: Optional[str] = None,
        cache_length: Optional[int] = None,
        pin_memory: bool = False,
    ):
        if not isinstance(quantizer, BitsAndBytesQuantizer):
            raise ValueError(
                f"type(quantizer) = {type(quantizer)}, must be BitsAndBytesQuantizer"
            )
        super().__init__(
            quantizer=quantizer,
            device=device,
            storage_path=storage_path,
            cache_length=cache_length,
        )
        # In both cases, the slot dimension is 1 and the (batch) dimension
        # which can shrink with `batch_size` is 0
        self._shape = list(quantizer._quant_shape)
        self._shape[1] = self.cache_length
        if self.storage_path is None:
            # Create buffers
            self.quant_buffer = torch.zeros(
                self._shape,
                dtype=quantizer.target_dtype,
                device=self.device,
                pin_memory=pin_memory,
            )
            self.quant_absmax = torch.zeros(
                self._shape[:-1],
                dtype=torch.float32,
                device=self.device,
                pin_memory=pin_memory,
            )
        else:
            # File is written on first :meth:`copy_` call
            self.quant_buffer = None
            self.quant_absmax = None

    def copy_(
        self,
        start: int = 0,
        end: Optional[int] = None,
    ):
        start, end = self._check_range(start, end)
        # Due to changing `batch_size`, the dimension may be smaller
        dim0 = self.quantizer.quant_buffer.shape[0]
        if self.storage_path is None:
            if not self.quantizer.buffers_are_allocated:
                raise IndexError("Buffers of self.quantizer are not allocated")
            self.quant_buffer[:dim0, start:end].copy_(
                self.quantizer.quant_buffer[:, start:end],
                non_blocking=True,
            )
            self.quant_absmax[:dim0, start:end].copy_(
                self.quantizer.quant_absmax[:, start:end],
                non_blocking=True,
            )
        else:
            # Storage to file
            full_size = (
                dim0 == self._shape[0] and start == 0 and end in (None, self._shape[1])
            )
            objs = {
                "buffer": self.quantizer.quant_buffer[:, start:end].to(
                    self.device, non_blocking=True
                ),
                "absmax": self.quantizer.quant_absmax[:, start:end].to(
                    self.device, non_blocking=True
                ),
            }
            if full_size:
                # Create or overwrite
                self._write_to_file(objs)
            else:
                # Modify content
                if os.path.exists(self.storage_path):
                    curr_objs = self._read_from_file()
                else:
                    curr_objs = {
                        "buffer": torch.zeros(
                            self._shape,
                            dtype=self.quantizer.target_dtype,
                            device=self.device,
                        ),
                        "absmax": torch.zeros(
                            self._shape[:-1],
                            dtype=torch.float32,
                            device=self.device,
                        ),
                    }
                for name, target in curr_objs.items():
                    target[:dim0, start:end].copy_(objs[name], non_blocking=True)
                self._write_to_file(curr_objs)

    def restore(
        self,
        start: int = 0,
        end: Optional[int] = None,
    ):
        start, end = self._check_range(start, end)
        # Due to changing `batch_size`, the dimension may be smaller
        dim0 = self.quantizer.quant_buffer.shape[0]
        if self.storage_path is None:
            if not self.quantizer.buffers_are_allocated:
                raise IndexError("Buffers of self.quantizer are not allocated")
            curr_objs = {
                "buffer": self.quant_buffer,
                "absmax": self.quant_absmax,
            }
        else:
            curr_objs = self._read_from_file()
        self.quantizer.quant_buffer[:, start:end].copy_(
            curr_objs["buffer"][:dim0, start:end],
            non_blocking=True,
        )
        self.quantizer.quant_absmax[:, start:end].copy_(
            curr_objs["absmax"][:dim0, start:end],
            non_blocking=True,
        )
