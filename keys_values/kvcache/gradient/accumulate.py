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
from collections import Counter
import contextlib
from functools import partial
from itertools import accumulate
from typing import List, Optional, Dict, Any, Tuple, Iterable, Union

import torch

from keys_values.config import Config

from keys_values.gpu_memory import RecordGPUMemory
from keys_values.head_model import HeadModel
from keys_values.kvcache.base import (
    KVCache,
    DefaultKVCache,
    KVCacheParams,
    KVCacheReplayLog as KVCacheReplayLog_old,
)
from keys_values.kvcache.buffers import (
    KVCacheBuffersParams,
    DefaultKVCacheBuffers,
)
from keys_values.kvcache.consts import SUPPORTED_QUANTIZERS
from keys_values.kvcache.new import GenericKVCache, KVCacheDriverWithBuffers
from keys_values.kvcache.quant_buffers import create_quantized_kv_buffers
from keys_values.kvcache.gradient.autograd_hooks import (
    AutogradHooks,
    CellComputationAutogradHooks,
    AnnotationUsageLog,
)
from keys_values.kvcache.gradient.cell import (
    CellComputation,
    cell_computation,
    GetInputSlice,
    WriteOutputsSlice,
)
from keys_values.kvcache.gradient.checkpoints import (
    KVCacheBufferCheckpoints,
    KVCacheBufferQuantizedCheckpoints,
    KVCacheBufferDefaultCheckpoints,
    QuantizerStateForCheckpoint,
)
from keys_values.kvcache.gradient.inference_replay import inference_replay_cache_factory
from keys_values.kvcache.stack_layers import CellBlocks
from keys_values.kvcache.test_shadow import (
    use_new_kvcache_code,
    get_chunks_from_log,
    TestShadowKVCache,
    get_cache_or_driver,
)
from keys_values.long_context import (
    get_chunks_for_cells,
    compute_loss_for_chunk,
    HEAD_OR_INITIAL_TENSORS_MAX_BYTES,
)
from keys_values.model import GPT
from keys_values.utils import VerbosityLevels, wrap_tqdm_conditional


def checkpoint_hook(
    buffers: DefaultKVCacheBuffers,
    chunk_idx: int,
    checkpoints: KVCacheBufferCheckpoints,
):
    checkpoints.set_checkpoint(chunk_idx=chunk_idx, buffers=buffers)


def copy_requires_grad(x: torch.Tensor) -> torch.Tensor:
    return x.clone().detach().requires_grad_(True)


class DoubleBuffer:
    """
    Maintains two `torch.Tensor` objects, where in each cycle, one of them
    is read, the other is written. With :meth:`flip`, the cycle is switched, so
    that write becomes read and vice versa. An object is first written, then read
    after the flip, then overwritten after the next flip.

    If `single_only=True`, we only maintain one object. This is a dummy to be
    used if no double buffering is needed.
    """

    def __init__(self, single_only: bool = False):
        self._buffers: List[Optional[torch.Tensor]] = (
            [None] if single_only else [None, None]
        )
        self._write_pos = 0
        self._single_only = single_only

    def write(self, x: torch.Tensor):
        self._buffers[self._write_pos] = x

    def read(self) -> Optional[torch.Tensor]:
        return self._buffers[0 if self._single_only else 1 - self._write_pos]

    def flip(self):
        if not self._single_only:
            self._write_pos = 1 - self._write_pos


def stream_decorator(s: Optional[torch.cuda.Stream]) -> Any:
    return torch.cuda.stream(s) if s is not None else contextlib.nullcontext()


def flip_all(
    pair_cell_inputs: DoubleBuffer,
    pair_head_gradients_top: DoubleBuffer,
    pair_head_gradients_bottom: DoubleBuffer,
    pair_k_buffers: List[DoubleBuffer],
    pair_v_buffers: List[DoubleBuffer],
):
    pair_cell_inputs.flip()
    pair_head_gradients_top.flip()
    pair_head_gradients_bottom.flip()
    for elem in pair_k_buffers:
        elem.flip()
    for elem in pair_v_buffers:
        elem.flip()


def main_stream_waits_for_events(events: List[torch.Event]):
    """
    The current (main) stream waits for `events` to have happened. This is a
    GPU-side ordering constraint, the host thread is not blocked.
    """
    for event in events:
        torch.cuda.current_stream().wait_event(event)
    events.clear()


def streams_wait_for_event(
    streams: Iterable[Optional[torch.cuda.Stream]],
    event: Optional[torch.Event],
):
    if event is not None:
        for s in streams:
            if s is not None:
                s.wait_event(event)


def select_entries(
    cache_lengths_of_shard: List[int],
    pool: Dict[int, List[Any]],
    name: str,
) -> List[Any]:
    num_used: Dict[int, int] = dict()
    result = []
    for cache_length in cache_lengths_of_shard:
        pos = num_used.get(cache_length, 0)
        entries = pool.get(cache_length)
        num = len(entries) if entries is not None else 0
        if pos >= num:
            raise IndexError(
                f"cache_length = {cache_length}: {name} has {num} entries, but need more.\n"
                "If you created LongContextGradientModel with a certain "
                "`gpt_model` and `layers_per_cell`, this fixes the shards "
                "for which `run` can be called. Did you call it with a "
                "different shard?"
            )
        result.append(entries[pos])
        num_used[cache_length] = pos + 1
    return result


_REMOVE_STATE_NAMES = (
    "scores",
    "v_norm",
    "q_errors",
    "normalize_scores",
    "_scratch_blocksize",
    "combination_constant",
)


def _filter_state_names(names: List[str]) -> List[str]:
    return [name for name in names if name not in _REMOVE_STATE_NAMES]


def create_inference_replay_cache_from_cache(
    kv_cache: KVCache,
    buffers: DefaultKVCacheBuffers,
    block_idx: int,
    secondary_buffers: Optional[DefaultKVCacheBuffers],
    replay_log: Optional[KVCacheReplayLog_old],
    cache_kwargs: Optional[Dict[str, Any]],
) -> KVCache:
    if isinstance(kv_cache, TestShadowKVCache):
        # Shadow cache. Need to do both
        assert secondary_buffers is not None
        if not kv_cache.return_from_old:
            raise NotImplementedError("return_from_old == False not implemented for shadow cache")
        old_cache = create_inference_replay_cache_from_cache(
            kv_cache=kv_cache.old_cache,
            buffers=buffers,
            block_idx=block_idx,
            secondary_buffers=None,
            replay_log=replay_log,
            cache_kwargs=cache_kwargs,
        )
        new_cache = create_inference_replay_cache_from_cache(
            kv_cache=kv_cache.new_cache,
            buffers=secondary_buffers,
            block_idx=block_idx,
            secondary_buffers=None,
            replay_log=None,
            cache_kwargs=None,
        )
        ir_cache = TestShadowKVCache(
            old_cache=old_cache,
            new_cache=new_cache,
            state_names=_filter_state_names(kv_cache._state_names),
            return_from_old=kv_cache.return_from_old,
        )
    elif not use_new_kvcache_code(kv_cache):
        # Old code
        if isinstance(kv_cache, DefaultKVCache):
            extra_kwargs = dict(mha=kv_cache.mha)
        else:
            extra_kwargs = dict()
        ir_cache = inference_replay_cache_factory(
            kv_cache=kv_cache,
            config=kv_cache.config,
            buffers=buffers,
            block_idx=block_idx,
            replay_log=replay_log,
            **extra_kwargs,
            **cache_kwargs,
        )
    else:
        # New code
        if not isinstance(kv_cache.driver, KVCacheDriverWithBuffers):
            raise TypeError(
                f"Layer {block_idx}: Cache must have driver of type KVCacheDriverWithBuffers"
            )
        # Clone the driver, plugging in `buffers` to be used in place of
        # `driver.kv_buffers`
        ir_cache = GenericKVCache(
            policy=kv_cache.policy.clone_for_replay(0),
            driver=kv_cache.driver.clone_with_buffers(buffers),
        )
        ir_cache.driver.reset()
    return ir_cache


class GradientAccumulator:
    """
    Implements gradient accumulation for shards of a model, using activation
    checkpointing.

    The initial forward pass in inference mode must have been run already,
    giving rise to KV cache replay logs for every layer, as well as layer input
    checkpoints. The main method :meth:`run` selects one row in the lattice,
    it is supposed to be called in loop from top to bottom. It does the following:

    * Forward inference pass to compute KV cache buffer checkpoints of type
      :class:`KVCacheBufferCheckpoints`. This is done using inference replay
      caches created by :func:`inference_replay_cache_factory`. The KV cache
      checkpoints are allocated in :meth:`run_head_model` and used for all
      subsequent :meth:`run` calls.
    * Forward-backward computations over columns, from right to left, using
      :class:`CellComputation`. These use head gradients on top, produce head
      gradients on the right, and apart from accumulating the model gradients
      also compute head gradients for the row below. If `autograd_hooks` is
      given and of type :class:`CellComputationAutogradHooks`, the largest
      tensors are dealt with in a special way, saving most of the memory.

    Layers of the model are grouped into shards, each call of :meth:`run` is
    for one shard. `cache_lengths` is a list of tuples, one for each shard.
    The tuple contains the `cache_length` for each layer in the shard. This
    information allows to create a sufficient number of KV cache checkpointers
    and inference replay cache buffers. `cache_params` are KV cache parameters
    used for creating the checkpointers. Here, `cache_params.cache_length` is
    ignored. Both KV cache checkpointers and replay cache buffers are created
    when calling :meth:`run_head_model`, then used for all :meth:`run` calls,
    and deallocated when calling :meth:`run_input_embeddings`.

    If `len(chunks_per_cell) == 1`, this is a special case, where no caching is
    done along the row. This is mostly useful for testing, or if context widths
    are small.

    Cleaning up autograd graph tensors and `autograd_hooks`:

    If `autograd_hooks` is given, it provides autograd saved tensors hooks,
    which are used to track arrays stored in the computation graph, via
    `autograd_hooks.arrays_cleanup`. This information can be used in order
    to clean things up if an out of memory error is caught. Note that if
    `autograd_hooks` is of type :class:`CellComputationAutogradHooks`, it
    plays two different roles (see above).
    """

    def __init__(
        self,
        config: Config,
        cache_lengths: List[Tuple[int, ...]],
        cache_params: KVCacheParams,
        autograd_hooks: Optional[AutogradHooks],
        qname: Optional[str] = None,
        cache_kwargs: Optional[Dict[str, Any]] = None,
        verbose: VerbosityLevels = VerbosityLevels.NONE,
        train_cache_kwargs: Optional[Dict[str, Any]] = None,
        pin_memory: bool = False,
        debug_tensors: Optional[Dict[str, torch.Tensor]] = None,
        delay_allocation: bool = False,
        state_allocator: Optional[QuantizerStateForCheckpoint] = None,
    ):
        if qname is None:
            qname = "torch-quantized8"
        elif qname not in SUPPORTED_QUANTIZERS:
            raise ValueError(
                f"qname = {qname} is not supported, must be in {SUPPORTED_QUANTIZERS}"
            )

        self.config = config
        if sum(len(x) for x in cache_lengths) != config.n_layer:
            raise ValueError(
                f"cache_lengths = {cache_lengths}: Sum of tuple lengths must be equal to config.n_layer = {config.n_layer}"
            )
        self.cache_lengths = cache_lengths
        self._cache_params = cache_params
        self.autograd_hooks = autograd_hooks
        self.verbose = verbose
        self._verbose_more = (
            verbose is VerbosityLevels.MORE or verbose is VerbosityLevels.ALL
        )
        self.qname = qname
        if cache_kwargs is None:
            cache_kwargs = dict()
        self.cache_kwargs = cache_kwargs
        self._kv_cache_checkpoints = None  # Assigned when needed
        self._checkpoints_per_length = None  # Created when needed
        self._buffers_per_length = None  # Created when needed
        self._batch_size = None
        self._clear_internal()
        # Annotation usage logs
        self._annotation_usage_logs: Dict[int, AnnotationUsageLog] = dict()
        self._debug_intermediates = None
        if train_cache_kwargs is None:
            train_cache_kwargs = dict()
        elif "debug_intermediates" in train_cache_kwargs:
            train_cache_kwargs = train_cache_kwargs.copy()
            self._debug_intermediates = train_cache_kwargs.pop("debug_intermediates")
        self._train_cache_kwargs = train_cache_kwargs
        self._pin_memory = pin_memory
        self._debug_tensors = debug_tensors
        self._delay_allocation = delay_allocation
        self._state_allocator = state_allocator

    def annotation_usage_logs(self) -> Dict[int, AnnotationUsageLog]:
        return self._annotation_usage_logs

    def _clear_internal(self):
        self.replay_logs = None
        self.chunks_per_cell = None
        self.seq_length = None
        self.do_checkpointing = None
        self.inputs_ranges = None
        self.top_bottom_ranges = None
        self._batch_size = None
        if self._kv_cache_checkpoints is not None:
            del self._kv_cache_checkpoints
            self._kv_cache_checkpoints = None
        if self._checkpoints_per_length is not None:
            del self._checkpoints_per_length
            self._checkpoints_per_length = None
        if self._buffers_per_length is not None:
            self._deallocate_buffers()
            del self._buffers_per_length
            self._buffers_per_length = None

    def _check_and_copy_replay_logs(
        self,
        replay_logs: List[KVCacheReplayLog_old],
        chunks_per_cell: List[int],
    ) -> List[int]:
        if len(replay_logs) != self.config.n_layer:
            raise ValueError(
                f"len(replay_logs) = {len(replay_logs)} != {self.config.n_layer} = config.n_layer"
            )
        log_layer0 = replay_logs[0]
        num_chunks = len(get_chunks_from_log(log_layer0))
        if sum(chunks_per_cell) != num_chunks:
            raise ValueError(
                f"chunks_per_cell = {chunks_per_cell}: Entries must sum to {num_chunks}"
            )
        self.replay_logs = replay_logs.copy()
        chunk_lens = list(idx.shape[-1] for idx in get_chunks_from_log(log_layer0))
        return chunk_lens

    def _initialize_internal(
        self,
        replay_logs_or_chunk_lens: Union[List[KVCacheReplayLog_old], List[int]],
        chunks_per_cell: List[int],
        head_model_needs_logits: bool = True,
    ):
        if self._batch_size is None:
            raise IndexError("batch_size must be set")
        use_new_code = not isinstance(
            replay_logs_or_chunk_lens[0], KVCacheReplayLog_old
        )
        CellComputation.check_args(
            self.config,
            self._hooks_for_cell_computation(),
            None if use_new_code else replay_logs_or_chunk_lens,
            self._batch_size,
        )
        if len(chunks_per_cell) == 0:
            raise ValueError(f"chunks_per_cell must not be empty")
        if any(x <= 0 for x in chunks_per_cell):
            raise ValueError(
                f"chunks_per_cell = {chunks_per_cell}: All entries must be positive"
            )
        self.chunks_per_cell = chunks_per_cell.copy()
        self.do_checkpointing = len(chunks_per_cell) > 1
        # Sets `self.seq_length`, `self.replay_logs` (copy)
        if not use_new_code:
            chunk_lens = self._check_and_copy_replay_logs(
                replay_logs_or_chunk_lens, chunks_per_cell
            )
        else:
            chunk_lens = replay_logs_or_chunk_lens
        self.seq_length = sum(chunk_lens)
        # Ranges to split up `inputs`
        self.inputs_ranges = [
            elem.input_range
            for elem in get_chunks_for_cells(chunks_per_cell, chunk_lens)
        ]
        self._create_cache_buffers()
        if self.do_checkpointing:
            self._create_checkpointers()
        else:
            # Sanity check
            assert self.inputs_ranges == [(0, self.seq_length)]
        # Ranges to be used in `run_head_model` and `run_input_embeddings`
        self._initialize_top_bottom_ranges(head_model_needs_logits)
        # Reset
        self._annotation_usage_logs: Dict[int, AnnotationUsageLog] = dict()

    def _initialize_top_bottom_ranges(
        self,
        head_model_needs_logits: bool,
    ):
        """
        These ranges are used for chunking in :meth:`run_head_model` and
        :meth:`run_input_embeddings`, instead of `inputs_ranges`. Computations
        materialize tensors of shape
        `(batch_size, chunk_size, config.padded_vocab_size)`, who are to be
        kept below :const:`HEAD_OR_INITIAL_TENSORS_MAX_BYTES` bytes.

        Note: This assumption relies on using a 16-bit dtype for weights. If
        32-bit weights are used, up to 2x this number of bytes could be used.

        """
        bytes_per_weight = 2  # Works for 16-bit weights
        dim = (
            self.config.padded_vocab_size
            if head_model_needs_logits
            else self.config.n_embd
        )
        bytes_per_token = self._batch_size * dim * bytes_per_weight
        chunk_size = min(
            max(HEAD_OR_INITIAL_TENSORS_MAX_BYTES // bytes_per_token, 1),
            self.seq_length,
        )
        points = list(range(0, self.seq_length, chunk_size)) + [self.seq_length]
        self.top_bottom_ranges = list(zip(points[:-1], points[1:]))

    def _get_num_required(self) -> Dict[int, int]:
        num_required: Dict[int, int] = dict()
        for clens in self.cache_lengths:
            c = Counter(clens)
            for clen, count in c.items():
                num_required[clen] = max(num_required.get(clen, 0), count)
        return num_required

    def _create_checkpointers(self):
        """
        Given `cache_lengths` and `chunks_per_cell`, create all KV cache
        buffer checkpoints needed in subsequent calls of :meth:`run`. These
        are stored in `_checkpoints_per_length`. This allows us to reuse
        checkpoint objects in several calls of :meth:`run`, which amortizes
        the time to allocate them.

        """
        chunk_numbers = list(accumulate(self.chunks_per_cell))[:-1]
        buffer_params = KVCacheBuffersParams.from_params(self._cache_params)
        if self._pin_memory:
            pin_memory = [True] * len(chunk_numbers)
        else:
            pin_memory = None
        # How many checkpointers per cache length?
        num_required = self._get_num_required()
        if self.qname == "default":
            self._checkpoints_per_length = {
                cache_length: [
                    KVCacheBufferDefaultCheckpoints(
                        chunk_numbers=chunk_numbers,
                        params=buffer_params,
                        cache_length=cache_length,
                        batch_size=self._batch_size,
                        pin_memory=pin_memory,
                        delay_allocation=self._delay_allocation,
                    )
                    for _ in wrap_tqdm_conditional(
                        range(num), do_wrap=not self._delay_allocation
                    )
                ]
                for cache_length, num in num_required.items()
            }
        else:
            # Checkpoints are quantized. They can all share the same
            # quantized buffers object.
            dequant_kwargs = dict(
                max_num_ranges=self.cache_kwargs.get("max_num_ranges"),
            )
            max_cache_length = max(
                clen for clens in self.cache_lengths for clen in clens
            )
            # Note: `allocate_buffers=False` means that `quant_buffers` space is
            # allocated at first use, when the device is correct. Early allocation
            # risks using the wrong device, and has no advantage.
            quant_buffers = create_quantized_kv_buffers(
                qname=self.qname,
                cache_lengths=[max_cache_length],
                cache_params=self._cache_params,
                cache_kwargs=self.cache_kwargs,
                dequant_kwargs=dequant_kwargs,
                allocate_buffers=False,
            )[0]
            self._checkpoints_per_length = {
                cache_length: [
                    KVCacheBufferQuantizedCheckpoints(
                        chunk_numbers=chunk_numbers,
                        quant_buffers=quant_buffers,
                        cache_length=cache_length,
                        pin_memory=pin_memory,
                        delay_allocation=self._delay_allocation,
                        state_allocator=self._state_allocator,
                    )
                    for _ in wrap_tqdm_conditional(
                        range(num),
                        do_wrap=not self._delay_allocation,
                    )
                ]
                for cache_length, num in num_required.items()
            }

    def _select_checkpointers(
        self,
        cache_lengths_of_shard: List[int],
    ) -> List[KVCacheBufferCheckpoints]:
        """
        Given cache lengths of layers in shard, select KV cache checkpoints
        from `_checkpoints_per_length`.

        """
        return select_entries(
            cache_lengths_of_shard=cache_lengths_of_shard,
            pool=self._checkpoints_per_length,
            name="_checkpoints_per_length",
        )

    def _create_cache_buffers(self):
        num_required = self._get_num_required()
        # Buffers for inference replay caches
        # See also :meth:`KVCacheFactory.create`.
        # Note: The inference replay caches use buffers of type
        # :class:`DefaultKVCacheBuffers`, which do not quantize. Quantization is
        # only done when storing and retrieving the checkpoints.
        buffer_params = KVCacheBuffersParams.from_params(self._cache_params)
        self._buffers_per_length = {
            cache_length: [
                DefaultKVCacheBuffers(
                    params=buffer_params,
                    cache_length=cache_length,
                )
                for _ in range(num)
            ]
            for cache_length, num in num_required.items()
        }

    def _select_cache_buffers(
        self,
        cache_lengths_of_shard: List[int],
    ) -> List[DefaultKVCacheBuffers]:
        result = select_entries(
            cache_lengths_of_shard=cache_lengths_of_shard,
            pool=self._buffers_per_length,
            name="_buffers_per_length",
        )
        for buffer in result:
            buffer.reset()
        return result

    def _get_checkpoints_and_buffers(
        self,
        model_part: CellBlocks,
    ) -> Tuple[List[DefaultKVCacheBuffers], List[KVCacheBufferCheckpoints]]:
        """
        Returns buffers for inference replay caches and checkpointing objects.
        The former are selected from `_buffers_per_length`, using
        :meth:`_select_cache_buffers`. The latter are selected from
        `_checkpoints_per_length`, using :meth:`_select_checkpointers`.

        """
        assert self.do_checkpointing
        cache_lengths = [
            kv_cache.cache_length for _, kv_cache in model_part.get_kv_caches()
        ]
        cache_buffers = self._select_cache_buffers(cache_lengths)
        checkpoints = self._select_checkpointers(cache_lengths)
        return cache_buffers, checkpoints

    def _deallocate_buffers(self):
        for buffer in (
            buffer
            for buffers in self._buffers_per_length.values()
            for buffer in buffers
        ):
            buffer.deallocate()

    def _create_inference_replay_caches(
        self,
        model_part: CellBlocks,
    ) -> List[KVCache]:
        """
        This method works both for old and new KV cache implementations. The
        new implementations use :class:`GenericKVCache`.

        For new implementations, no extra KV cache policy objects are created,
        but the existing ones are switched to "play" mode. They need to be switched
        back to "record" after use here. For both old/new, new KV cache objects
        are created, using the buffers in `self._buffers_per_length`.

        """
        assert self.do_checkpointing
        cache_buffers, checkpoints = self._get_checkpoints_and_buffers(model_part)
        # For easy reference outside of inference replay caches
        self._kv_cache_checkpoints = checkpoints
        buffer_params = KVCacheBuffersParams.from_params(self._cache_params)
        infer_replay_caches = []
        for (block_idx, kv_cache), buffers, checkpoint in zip(
            model_part.get_kv_caches(),
            cache_buffers,
            checkpoints,
        ):
            # Use the same MHA object. Ensures that properties like position
            # encoding are transferred
            if isinstance(kv_cache, TestShadowKVCache):
                secondary_buffer = DefaultKVCacheBuffers(
                    params=buffer_params,
                    cache_length=buffers.cache_length,
                )
            else:
                secondary_buffer = None
            ir_cache = create_inference_replay_cache_from_cache(
                kv_cache=kv_cache,
                buffers=buffers,
                block_idx=block_idx,
                secondary_buffers=secondary_buffer,
                replay_log=None if self.replay_logs is None else self.replay_logs[block_idx],
                cache_kwargs=self.cache_kwargs,
            )
            # Set hook to write checkpoints
            get_cache_or_driver(ir_cache).set_checkpoint_hook(
                checkpoint_hook=partial(checkpoint_hook, checkpoints=checkpoint),
            )
            infer_replay_caches.append(ir_cache)

        return infer_replay_caches

    def _hooks_for_cell_computation(self) -> Optional[CellComputationAutogradHooks]:
        if self.autograd_hooks is not None and isinstance(
            self.autograd_hooks, CellComputationAutogradHooks
        ):
            return self.autograd_hooks
        else:
            return None

    def _load_from_cpu(
        self,
        col_idx: int,
        host_to_device_stream: Optional[torch.cuda.Stream],
        pair_cell_inputs: DoubleBuffer,
        pair_head_gradients_top: DoubleBuffer,
        pair_k_buffers: List[DoubleBuffer],
        pair_v_buffers: List[DoubleBuffer],
        events_for_wait: List[torch.Event],
        get_inputs_slice: GetInputSlice,
        get_head_gradients_slice: GetInputSlice,
        chunk_idxs: List[int],
        cache_lengths: List[int],
    ):
        """
        Loads inputs for the cell at `col_idx - 1` from CPU, writing into the
        double buffers. If `host_to_device_stream` is given, this runs on that
        stream, and an event is appended to `events_for_wait` which fires once
        the loads are complete.
        """
        if col_idx > 0:
            # Prefetching
            start, end = self.inputs_ranges[col_idx - 1]
            with stream_decorator(host_to_device_stream):
                pair_cell_inputs.write(get_inputs_slice(start, end))
                pair_head_gradients_top.write(get_head_gradients_slice(start, end))
                if col_idx > 1:
                    # Note: It is `chunk_idxs[col_idx - 1]`, since
                    # `chunk_idxs[0] == 0` is a dummy entry
                    k_buffs, v_buffs = self._get_checkpoints(
                        chunk_idx=chunk_idxs[col_idx - 1],
                        cache_lengths=cache_lengths,
                    )
                    for trg, src in zip(pair_k_buffers, k_buffs):
                        trg.write(src)
                    for trg, src in zip(pair_v_buffers, v_buffs):
                        trg.write(src)
                if host_to_device_stream is not None:
                    events_for_wait.append(host_to_device_stream.record_event())

    def _write_to_cpu(
        self,
        col_idx: int,
        device_to_host_stream: Optional[torch.cuda.Stream],
        pair_head_gradients_bottom: DoubleBuffer,
        events_for_wait: List[torch.Event],
        write_head_gradients_slice: WriteOutputsSlice,
    ):
        """
        Writes the bottom head gradients for the cell at `col_idx + 1` to CPU,
        reading from the double buffer. If `device_to_host_stream` is given,
        this runs on that stream, and an event is appended to
        `events_for_wait` which fires once the write is complete.
        """
        if col_idx < len(self.inputs_ranges) - 1:
            # Write back bottom head gradient (delayed by one iteration)
            start, _ = self.inputs_ranges[col_idx + 1]
            with stream_decorator(device_to_host_stream):
                write_head_gradients_slice(start, pair_head_gradients_bottom.read())
                if device_to_host_stream is not None:
                    events_for_wait.append(device_to_host_stream.record_event())

    def run(
        self,
        model_part: CellBlocks,
        get_inputs_slice: GetInputSlice,
        get_head_gradients_slice: GetInputSlice,
        write_head_gradients_slice: WriteOutputsSlice,
        device_to_host_stream: Optional[torch.cuda.Stream] = None,
        host_to_device_stream: Optional[torch.cuda.Stream] = None,
        record_gpu_memory_snapshots: Optional[RecordGPUMemory] = None,
    ):
        """
        Runs gradient accumulation for row of cells represented by the
        model part `model_part`. The gradients for blocks in `model_part`
        are accumulated.

        If the blocks in `model_part` have KV caches assigned, these are
        temporarily replaced by specific replau caches, the setup is restored
        in the end.

        Note that `get_head_gradients_slice` and `write_head_gradients_slice`
        can refer to the same checkpoint object. We guarantee that any slice is
        read before it is written to.

        If `device_to_host_stream` and `host_to_device_stream` are provided,
        we try to run CPU -> GPU (`host_to_device_stream`) and GPU -> CPU
        (`device_to_host_stream`) transfers in parallel with GPU computation
        (main stream). This is done using double buffering: loads from CPU
        are prefetched (for the next cell), stores to CPU are delayed (from
        the previous cell). This works only if all CPU buffers written to or
        read from are pinned. Stream ordering is expressed with GPU-side
        events, the host thread is never blocked.

        Args:
            model_part: Represents layers of model for the cell
            get_inputs_slice: Function `f(start, end)` which returns a slice
                `range(start, end)` of the input to layer `first_layer_idx`.
            get_head_gradients_slice: Function `f(start, end)` which returns a
                slice `range(start, end)` of the head gradients for output of
                layer `first_layer_idx + num_layers - 1`.
            write_head_gradients_slice: Function `f(start, value)` which writes
                a slice `range(start, end)` of the head gradients for output
                of layer `first_layer_idx - 1`.
            device_to_host_stream: See above.
            host_to_device_stream: See above.

        """
        assert self._batch_size is not None, "Call 'run_head_model' for a new batch"
        use_multi_streams = device_to_host_stream is not None
        if use_multi_streams != (host_to_device_stream is not None):
            raise ValueError(
                "Either both or none of device_to_host_stream, host_to_device_stream must be given"
            )
        first_layer_idx = model_part.first_layer_idx
        num_layers = model_part.num_layers
        self._check_run_args(first_layer_idx, num_layers)
        if self._hooks_for_cell_computation() is not None:
            self._annotation_usage_logs = dict()  # Reset
        if self._verbose_more:
            if num_layers > 1:
                print(
                    f"\nProcessing row of cells: Layers {first_layer_idx} ... {first_layer_idx + num_layers - 1}"
                )
            else:
                print(f"\nProcessing row of cells: Layer {first_layer_idx}")
        if record_gpu_memory_snapshots is not None:
            record_gpu_memory_snapshots.start_recording()
        cache_lengths = [
            kv_cache.cache_length for _, kv_cache in model_part.get_kv_caches()
        ]

        # Run inference forward and store KV cache checkpoints
        if self.do_checkpointing:
            if self._verbose_more:
                print("Forward pass to store KV cache checkpoints")
            infer_replay_caches = self._create_inference_replay_caches(model_part)
            self._compute_checkpoints(
                model_part,
                infer_replay_caches,
                get_inputs_slice,
            )
            if torch.cuda.is_available() and not use_multi_streams:
                # Synchronize here to make sure the checkpoints are properly
                # written to CPU (host), before they are read below.
                # If multiple streams are used, this ordering is expressed
                # by GPU-side events below instead (the transfer streams
                # wait for an event recorded on the main stream after the
                # checkpoint computation), so the host thread need not be
                # blocked. This matters: profiling shows this synchronize
                # blocks the host for ~1 second per row of cells.
                torch.cuda.synchronize()
            # Clean up inference replay caches
            while infer_replay_caches:
                cache = infer_replay_caches.pop()
                del cache

        try:
            # Loop over cells from right to left
            # Important to switch MHA to memory efficient version for use in training
            # mode
            if self._debug_intermediates is not None:
                debug_intermediates = (
                    self._debug_intermediates,
                    f"backward_blocks{first_layer_idx}:{first_layer_idx + num_layers}",
                )
            else:
                debug_intermediates = None
            cell = CellComputation(
                model_part=model_part,
                autograd_hooks=self._hooks_for_cell_computation(),
                replay_logs=(
                    None
                    if self.replay_logs is None
                    else self.replay_logs[
                        first_layer_idx : (first_layer_idx + num_layers)
                    ]
                ),
                batch_size=self._batch_size,
                debug_tensors=self._debug_tensors,
                **self._train_cache_kwargs,
                debug_intermediates=debug_intermediates,
            )
            head_gradients_k = None
            head_gradients_v = None
            chunk_idxs = [0]
            if self.do_checkpointing:
                chunk_idxs += self._kv_cache_checkpoints[0].chunk_numbers
            num_cells = len(self.inputs_ranges)
            if self._verbose_more:
                print(f"Process row of {len(chunk_idxs)} cells in reverse order")

            # Double buffering with multiple streams. Buffers are used for
            # (1) inputs to gradient computation, loaded from CPU by
            # `_load_from_cpu`, and (2) outputs of gradient computation,
            # written to CPU by `_write_to_cpu`. The cycle of (1) buffers is
            # opposite to the cycle of (2) buffers.
            pair_cell_inputs = DoubleBuffer(single_only=not use_multi_streams)
            pair_head_gradients_top = DoubleBuffer(single_only=not use_multi_streams)
            pair_k_buffers = [
                DoubleBuffer(single_only=not use_multi_streams)
                for _ in range(num_layers)
            ]
            pair_v_buffers = [
                DoubleBuffer(single_only=not use_multi_streams)
                for _ in range(num_layers)
            ]
            pair_head_gradients_bottom = DoubleBuffer(single_only=not use_multi_streams)
            events_for_wait: List[torch.Event] = []
            main_event: Optional[torch.Event] = None
            if use_multi_streams:
                # The transfer streams must wait for (a) main stream work
                # enqueued so far (e.g., `run_head_model`, KV cache checkpoint
                # computation above, previous row of cells), and (b) previous
                # writes on the d2h stream (e.g., layer input checkpoints from
                # the forward pass, head gradients of the previous row), since
                # the loads below read from the same CPU buffers.
                ev_main = torch.cuda.current_stream().record_event()
                ev_d2h = device_to_host_stream.record_event()
                host_to_device_stream.wait_event(ev_main)
                host_to_device_stream.wait_event(ev_d2h)
                device_to_host_stream.wait_event(ev_main)
            # Load inputs for the last cell (processed first)
            self._load_from_cpu(
                num_cells,
                host_to_device_stream,
                pair_cell_inputs,
                pair_head_gradients_top,
                pair_k_buffers,
                pair_v_buffers,
                events_for_wait,
                get_inputs_slice,
                get_head_gradients_slice,
                chunk_idxs,
                cache_lengths,
            )
            main_stream_waits_for_events(events_for_wait)
            flip_all(
                pair_cell_inputs,
                pair_head_gradients_top,
                pair_head_gradients_bottom,
                pair_k_buffers,
                pair_v_buffers,
            )
            # Cycle of `_write_to_cpu` state must be opposite to cycle of
            # `_load_from_cpu` state
            pair_head_gradients_bottom.flip()

            for col_idx, (first_chunk_idx, num_chunks) in reversed(
                list(enumerate(zip(chunk_idxs, self.chunks_per_cell)))
            ):
                if use_multi_streams:
                    # Transfer streams wait for GPU computation of the
                    # previous iteration to finish before overwriting (h2d)
                    # or reading (d2h) buffers involved there
                    streams_wait_for_event(
                        (host_to_device_stream, device_to_host_stream),
                        main_event,
                    )
                    main_event = None
                    # Prefetch inputs for the next cell (`col_idx - 1`), in
                    # parallel with the computation for cell `col_idx` below
                    self._load_from_cpu(
                        col_idx,
                        host_to_device_stream,
                        pair_cell_inputs,
                        pair_head_gradients_top,
                        pair_k_buffers,
                        pair_v_buffers,
                        events_for_wait,
                        get_inputs_slice,
                        get_head_gradients_slice,
                        chunk_idxs,
                        cache_lengths,
                    )

                # Write back bottom head gradients of the previous cell
                # (`col_idx + 1`), in parallel with the computation below
                self._write_to_cpu(
                    col_idx,
                    device_to_host_stream,
                    pair_head_gradients_bottom,
                    events_for_wait,
                    write_head_gradients_slice,
                )

                # Gather inputs and head gradients:
                # - Inputs bottom:   cell_inputs
                # - Inputs left:     k_buffers, v_buffers
                # - Gradients top:   head_gradients_top
                # - Gradients right: head_gradients_k, head_gradients_v
                cell_inputs = copy_requires_grad(pair_cell_inputs.read())
                head_gradients_top = pair_head_gradients_top.read()
                if col_idx == 0:
                    k_buffers = None
                    v_buffers = None
                else:
                    k_buffers = [
                        copy_requires_grad(k_buff.read()) for k_buff in pair_k_buffers
                    ]
                    v_buffers = [
                        copy_requires_grad(v_buff.read()) for v_buff in pair_v_buffers
                    ]

                # Forward-backward, using the autograd hooks (if given)
                scalar_output = None
                try:
                    with (
                        torch.autograd.graph.saved_tensors_hooks(
                            lambda x: self.autograd_hooks.pack_hook(x),
                            lambda x: self.autograd_hooks.unpack_hook(x),
                        )
                        if self.autograd_hooks is not None
                        else contextlib.nullcontext()
                    ):
                        scalar_output = self.forward_computation(
                            cell=cell,
                            cell_inputs=cell_inputs,
                            k_buffers=k_buffers,
                            v_buffers=v_buffers,
                            head_gradients_top=head_gradients_top,
                            head_gradients_k=head_gradients_k,
                            head_gradients_v=head_gradients_v,
                            first_chunk_idx=first_chunk_idx,
                            num_chunks=num_chunks,
                        )

                    scalar_output.backward()
                    if col_idx > 0:
                        head_gradients_k = [x.grad for x in k_buffers]
                        head_gradients_v = [x.grad for x in v_buffers]
                    # Written to CPU in the next iteration (`_write_to_cpu`),
                    # or after the loop for the first cell
                    pair_head_gradients_bottom.write(cell_inputs.grad)
                    if use_multi_streams:
                        # Fires once the computation for this cell is done
                        main_event = torch.cuda.current_stream().record_event()
                    else:
                        # Single stream: Load inputs for the next cell here
                        # (after the computation, as before)
                        self._load_from_cpu(
                            col_idx,
                            host_to_device_stream,
                            pair_cell_inputs,
                            pair_head_gradients_top,
                            pair_k_buffers,
                            pair_v_buffers,
                            events_for_wait,
                            get_inputs_slice,
                            get_head_gradients_slice,
                            chunk_idxs,
                            cache_lengths,
                        )

                    # Main stream waits for the transfers dispatched above,
                    # since the next iteration reads the loaded buffers
                    main_stream_waits_for_events(events_for_wait)
                    flip_all(
                        pair_cell_inputs,
                        pair_head_gradients_top,
                        pair_head_gradients_bottom,
                        pair_k_buffers,
                        pair_v_buffers,
                    )
                finally:
                    del scalar_output
                    del cell_inputs
                    if k_buffers is not None:
                        del k_buffers
                    if v_buffers is not None:
                        del v_buffers

                # Store annotation usage logs
                if self.autograd_hooks is not None:
                    cell_hooks = self._hooks_for_cell_computation()
                    if cell_hooks is not None:
                        self._annotation_usage_logs[first_chunk_idx] = (
                            cell_hooks.annotation_usage_log()
                        )
                    if self._verbose_more:
                        arrays_cleanup = self.autograd_hooks.arrays_cleanup
                        if arrays_cleanup is not None:
                            stats = arrays_cleanup.stats()
                            if stats.num > 0:
                                print(
                                    f"Remaining arrays not cleaned up: {stats.num} ({stats.total_mem} GB) of {stats.max_num}"
                                )
                    if cell_hooks is not None:
                        cell_hooks.clear()  # Clear memory
                        if self.verbose is VerbosityLevels.ALL:
                            if num_layers > 1:
                                part = f"layers {first_layer_idx} to {first_layer_idx + num_layers - 1}"
                            else:
                                part = f"layer {first_layer_idx}"
                            print(
                                f"\nAnnotation usage log [{part}; chunks {first_chunk_idx} to {first_chunk_idx + num_chunks - 1}]"
                            )
                            print(self._annotation_usage_logs[first_chunk_idx].report())

            # Write back bottom head gradients for the first cell (the
            # delayed write scheme has not flushed this one yet)
            streams_wait_for_event((device_to_host_stream,), main_event)
            self._write_to_cpu(
                -1,
                device_to_host_stream,
                pair_head_gradients_bottom,
                events_for_wait,
                write_head_gradients_slice,
            )
            main_stream_waits_for_events(events_for_wait)

        finally:
            if self.do_checkpointing:
                self._kv_cache_checkpoints = None
            if record_gpu_memory_snapshots is not None:
                record_gpu_memory_snapshots.store_current_snapshot()
                record_gpu_memory_snapshots.stop_recording()

    @staticmethod
    def forward_computation(
        cell: CellComputation,
        cell_inputs: torch.Tensor,
        k_buffers: Optional[List[torch.Tensor]],
        v_buffers: Optional[List[torch.Tensor]],
        head_gradients_top: torch.Tensor,
        head_gradients_k: Optional[List[torch.Tensor]],
        head_gradients_v: Optional[List[torch.Tensor]],
        first_chunk_idx: int,
        num_chunks: int,
    ):
        # Why not use `get_inputs_slice` passed to :meth:`run`? This won't work,
        # since we need to create the input to the cell as tensor with
        # `requires_grad=True`.
        input_pos = cell.get_input_pos(first_chunk_idx)

        def get_inputs_slice_local(start, end):
            assert input_pos <= start < end
            return cell_inputs[:, (start - input_pos) : (end - input_pos), :]

        cell_outputs, output_k_buffers, output_v_buffers = cell(
            get_inputs_slice=get_inputs_slice_local,
            k_buffers=k_buffers,
            v_buffers=v_buffers,
            first_chunk_idx=first_chunk_idx,
            num_chunks=num_chunks,
        )
        scalar_output = (cell_outputs * head_gradients_top).sum()

        if head_gradients_k is not None:
            for idx, (o_k, g_k) in enumerate(zip(output_k_buffers, head_gradients_k)):
                scalar_output += (o_k * g_k).sum()
        if head_gradients_v is not None:
            for idx, (o_v, g_v) in enumerate(zip(output_v_buffers, head_gradients_v)):
                scalar_output += (o_v * g_v).sum()
        return scalar_output

    def _check_run_args(
        self,
        first_layer_idx: int,
        num_layers: int,
    ):
        if (
            first_layer_idx < 0
            or num_layers < 1
            or first_layer_idx + num_layers > self.config.n_layer
        ):
            raise ValueError(
                f"first_layer_idx = {first_layer_idx}, num_layers = {num_layers}, config.n_layer = {self.config.n_layer}"
            )

    def _compute_checkpoints(
        self,
        model_part: CellBlocks,
        infer_replay_caches: List[KVCache],
        get_inputs_slice: GetInputSlice,
    ):
        # Setup KV caches in `gpt_model`. These record the required checkpoints
        num_layers = len(infer_replay_caches)
        kv_caches_copy = model_part.get_kv_caches()
        model_part.assign_kv_caches(infer_replay_caches)
        try:
            if self._debug_tensors is not None:
                for layer_idx, checkpoints in zip(
                    range(
                        model_part.first_layer_idx,
                        model_part.first_layer_idx + model_part.num_layers,
                    ),
                    self._kv_cache_checkpoints[:num_layers],
                ):
                    checkpoints.set_debug_layer_idx(layer_idx)

            # Run forward in order to compute checkpoints
            if self.replay_logs is not None:
                log0 = self.replay_logs[0]
            else:
                log0 = kv_caches_copy[0][1].policy.get_replay_log()
            with torch.no_grad():
                cell_computation(
                    token_idxs=get_chunks_from_log(log0),
                    model_part=model_part,
                    get_inputs_slice=get_inputs_slice,
                    input_pos=0,
                )
        finally:
            # Restore
            model_part.assign_kv_caches(kv_caches_copy)

    def _get_checkpoints(
        self,
        chunk_idx: int,
        cache_lengths: List[int],
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        k_buffers = []
        v_buffers = []
        # We use buffers here which are otherwise used by the inference replay
        # caches.
        for checkpoints, cache_length in zip(
            self._kv_cache_checkpoints,
            cache_lengths,
        ):
            buffers = self._buffers_per_length[cache_length][0]
            # Copy from checkpoint (CPU) into buffer (on device)
            checkpoints.get_checkpoint(chunk_idx=chunk_idx, out=buffers)
            # Dequantize
            k_and_v = buffers.get_keys_values()
            k_buffers.append(k_and_v.keys().clone())
            v_buffers.append(k_and_v.values().clone())
        return k_buffers, v_buffers

    def run_input_embeddings(
        self,
        gpt_model: GPT,
        input_ids: torch.Tensor,
        get_head_gradients_slice: GetInputSlice,
    ):
        """
        Runs gradient accumulation for the initial embeddings of the model.

        Args:
            gpt_model: GPT model (or just a shard, see
                :class:`keys_values.optimize.GPTShardOfBlocks`)
            input_ids: Tensor of input token IDs
            get_head_gradients_slice: Function `f(start, end)` which returns a
                slice `range(start, end)` of the head gradients for inputs to
                the first layer.

        """
        if input_ids.ndim != 2 or input_ids.shape[1] != self.seq_length:
            raise ValueError(
                f"input_ids.shape = {input_ids.shape}, must be 2D with latter size {self.seq_length}"
            )
        assert (
            self._batch_size is not None
        ), "Call 'run_head_model' and 'run' for a new batch"
        # We do gradient accumulation in chunks, which saves memory
        wte = gpt_model.transformer.wte
        if wte.weight.requires_grad:
            # Only run this if embedding weights are to be updated
            alpha = self.config.n_embd**0.5
            if self._verbose_more:
                print("\nGradient accumulation for input embeddings")
            for start, end in self.top_bottom_ranges:
                head_grads_part = get_head_gradients_slice(start, end)
                embed_part = wte(input_ids[:, start:end])
                scalar_output = (head_grads_part * embed_part).sum()
                if self.config.scale_embeddings:
                    scalar_output = scalar_output * alpha
                scalar_output.backward()
                del scalar_output
        # End of gradient accumulation on a batch: Clear internals
        self._clear_internal()

    # Note: If new KV cache code (`GenericKVCache`) is used, `replay_logs`
    # need not be passed. The argument is ignored, the logs are taken from
    # the caches.
    def run_head_model(
        self,
        gpt_model: GPT,
        head_model: HeadModel,
        scale_factor: float,
        replay_logs_or_chunk_lens: Union[List[KVCacheReplayLog_old], List[int]],
        chunks_per_cell: List[int],
        get_inputs_slice: GetInputSlice,
        write_head_gradients_slice: WriteOutputsSlice,
        targets: torch.Tensor,
        average_loss_per_batch: bool,
    ) -> torch.Tensor:
        """
        The loss function is represented in `head_model`, input tokens are
        given by `input_ids`, targets by `targets`. These two are aligned on
        the right.

        Note that `get_inputs_slice` and `write_head_gradients_slice` can refer
        to the same underlying buffer or checkpoint object. We guarantee that
        any slice is read before it is written to.

        Note: `gpt_model` passed here only needs to contain the blocks
        `gpt_model.transformer.ln_f` and `gpt_model.lm_head` related to the
        head model. This is the case if it is a shard only.

        Args:
            gpt_model: GPT model (or just a shard, see
                :class:`keys_values.optimize.GPTShardOfBlocks`)
            head_model: Head model and loss function
            scale_factor: Scale factor the loss function is multiplied with
            replay_logs_or_chunk_lens: KV cache replay logs recorded during the
                initial forward pass (for old code); list of chunk lengths
                (for new code). TODO: `chunk_lens` when old code removed!
            chunks_per_cell: List of number of chunks for each cell. Needed in
                calls of :meth:`run`, stored as internal here.
            get_inputs_slice: Function `f(start, end)` which returns a slice
                `range(start, end)` of the final layer output
            write_head_gradients_slice: Function `f(start, value)` which writes
                a slice `range(start, end)` of the head gradients for the final
                transformer layer. This can be used as argument of :meth:`run`
                for the topmost row of cells.
            targets: Tensor of targets, aligned with `input_ids` on the right.
                Must be on the same device as `head_model` and final layer of
                `gpt_model`
            average_loss_per_batch: See :meth:`LongContextInferenceModel.forward`

        Returns:
            Loss function value. We use mean reduction over the sequence.

        """
        assert (
            self.replay_logs is None
        ), "Call 'run_input_embeddings' to end processing a batch"
        assert targets.ndim == 2
        num_output_tokens = targets.shape[1]
        # Initialize members which are needed for processing this batch
        self._batch_size = targets.shape[0]
        self._initialize_internal(
            replay_logs_or_chunk_lens,
            chunks_per_cell,
            head_model_needs_logits=head_model.needs_logits(),
        )
        # Ensure that model supports the sequence length
        if not (1 <= num_output_tokens <= self.seq_length):
            raise ValueError(
                f"targets.shape[1] = {num_output_tokens} must in [1, seq_length = {self.seq_length}]"
            )
        if self._verbose_more:
            print("\nGradient accumulation for head model")
        # Normalization (per batch dimension):
        num_target_entries = head_model.num_target_entries(targets)
        if num_target_entries is None:
            _scale = scale_factor
        else:
            num_target_entries = num_target_entries.to(
                dtype=torch.float32, device=targets.device
            )
            if average_loss_per_batch:
                num_target_entries = num_target_entries.mean()
            _scale = scale_factor / num_target_entries

        # Loop over cells to compute loss value and gradients
        loss_full = 0
        for start, end in self.top_bottom_ranges:
            x = copy_requires_grad(get_inputs_slice(start, end))
            loss_part = compute_loss_for_chunk(
                gpt_model=gpt_model,
                head_model=head_model,
                model_outputs_for_chunk=x,
                targets=targets,
                num_input_tokens=self.seq_length,
                input_pos=start,
                limited_logits_tensor=False,
            )
            # Normalization
            loss_part = (loss_part * _scale).mean()
            if loss_part.grad_fn is not None:
                loss_part.backward()
                head_grad_part = x.grad
            else:
                head_grad_part = torch.zeros_like(x.detach())
            loss_part = loss_part.detach()
            del x
            write_head_gradients_slice(start, head_grad_part)
            loss_full = loss_part + loss_full
        return loss_full
