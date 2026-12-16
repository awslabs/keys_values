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
from cProfile import Profile
from functools import partial
import gc
from io import StringIO
from pathlib import Path
from pstats import SortKey, Stats
import time
from typing import Optional, Dict, Any, Tuple, Union, List, Callable

import torch
import torch.distributed as dist

from keys_values.array_limit import TemporaryArrayLimit
from keys_values.attention import MultiHeadSelfAttention
from keys_values.cpu_memory import (
    available_cpu_memory_in_bytes,
    FileNameManager,
)
from keys_values.gpu_memory import RecordGPUMemory
from keys_values.head_model import HeadModel
from keys_values.kvcache.consts import SUPPORTED_QUANTIZERS
from keys_values.kvcache.factory import (
    deallocate_kv_cache_buffers_of_model,
)
from keys_values.kvcache.gradient.accumulate import (
    GradientAccumulator,
    stream_decorator,
)
from keys_values.kvcache.gradient.autograd_hooks import (
    CellComputationAutogradHooks,
    CleanupArraysAutogradHooks,
    AnnotationUsageLog,
)
from keys_values.kvcache.gradient.checkpoints import (
    LayerInputQuantizedCheckpoints,
    LayerInputDefaultCheckpoints,
    FileBasedQuantizerStateForCheckpoint,
)
from keys_values.kvcache.gradient.cleanup import (
    ArraysForCleanup,
    protect_named_params_buffers_of_model,
)
from keys_values.kvcache.offloading import KVCacheOffloader
from keys_values.kvcache.stack_layers import DefaultCellBlocks
from keys_values.kvcache.test_shadow import TestShadowKVCache, use_new_kvcache_code
from keys_values.long_context import (
    LongContextInferenceModel,
    GPTAndHeadModel,
    oom_exception_action,
)
from keys_values.model import GPT
from keys_values.distributed.clone_model import clone_model_shard_via_flat_vectors
from keys_values.distributed.grad_accumulate import CPUOffloadAccumulateGradients
from keys_values.distributed.model_factory import GPTShardCellBlock
from keys_values.tools.intermediates import DebugIntermediates
from keys_values.utils import (
    check_for_nan_module_weights,
    VerbosityLevels,
    wrap_tqdm_if_verbose,
    message_with_device_memory,
    print_list_int,
)


class LossValue(torch.Tensor):
    """
    Specific subclass of :class:`torch.Tensor`, overwrites
    :meth:`backward` with backward call to :class:`LongContextGradientModel`.
    See :func:`long_context_loss_value`.

    """

    # See https://discuss.pytorch.org/t/subclassing-torch-tensor/23754
    @staticmethod
    def __new__(
        cls,
        data: torch.Tensor,
        model: "LongContextGradientModel",
        *args,
        **kwargs,
    ):
        return super().__new__(cls, data, *args, **kwargs)

    def __init__(
        self,
        data: torch.Tensor,
        model: "LongContextGradientModel",
    ):
        super().__init__()
        self._model = model

    def detach(self, *args, **kwargs):
        return super().detach(*args, **kwargs)

    def clone(self, *args, **kwargs):
        if hasattr(self, "_model"):
            return LossValue(super().clone(*args, **kwargs), self._model)
        else:
            return super().clone(*args, **kwargs)

    def to(self, *args, **kwargs):
        new_obj = super().to(*args, **kwargs)
        if new_obj is self:
            return self
        if hasattr(self, "_model"):
            return LossValue(new_obj, self._model)
        else:
            return new_obj

    def backward(self, *args, **kwargs):
        if args or kwargs:
            raise ValueError(
                "LossValue.backward() takes no arguments, but got:\n"
                f"args = {args}\n"
                f"kwargs = {kwargs}"
            )
        if not self._model.ready_for_backward():
            raise IndexError("Model not ready to run 'backward'")
        self._model.backward()


def check_model_is_on_device(
    model: torch.nn.Module,
    device: torch.device,
    model_name: str,
):
    for name, param in model.named_parameters():
        if param.device != device:
            raise ValueError(
                f"Model {model_name} must be on {device}, but device['{name}'] = {param.device}"
            )


class LongContextGradientModel(LongContextInferenceModel):
    """
    Wraps a `GPT` model, provides both inference and gradient computation
    for long contexts. Gradient computation:

    * This is done by nested activation checkpointing (outer over layers,
      inner over chunks of the sequence). Forward-backward computations are done
      on cell (some layers, some chunks), see :class:`GradientAccumulator`,
      :class:`CellComputation`.
    * The computation per cell is made GPU memory efficient by using specific
      autograd saved tensors hooks, see :class:`CellComputationAutogradHooks`
      and :class:`TrainingAttnWeightsReplayCache`.
    * In :class:`TrainingAttnWeightsReplayCache`, we also use special operators
      for MHA and KV cache updates, which require much less device memory than
      the default SDPA variants. This is only done during gradient computation.

    The GPT model `model` must have KV caches assigned to every layer. The
    caches can be of different type, but must have a fixed `cache_length`.

    All memory required here is allocated anew for every :meth:`forward` call,
    depending on the sequence length, and is deallocated at the end of
    :meth:`backward`. This means that available GPU and CPU memory is shared
    between the forward pass (in particular, the KV caches) and the gradient
    computations here.

    Chunks and cells for gradient computation:

    Think of a lattice of blocks, with layers as rows and chunks as columns.
    Activation checkpointing operates on cells, which are rectangular groups
    of blocks. A cell has `layers_per_cell` layers. Cell widths are
    determined automatically so that the cell length (sum of chunk sizes) is
    `<= cache_length`, but as close as possible.

    The choice of `layers_per_cell` determines GPU memory requirements: they
    scale linearly with this number. Overall runtime is shorter and CPU memory
    requirements for checkpointing is smaller for larger `layers_per_cell`.

    Autograd hooks and annotation usage logs:

    The most advanced (and potentially brittle) part of the workflow is using
    autograd saved tensors hooks in order to save memory during
    forward-backward cell computations. For details, see
    :class:`CellComputationAutogradHooks` and
    :class:`TrainingAttnWeightsReplayCache`. The idea is that the largest
    tensors stored in each block can be reconstructed from much smaller
    tensors. This requires matching an input to the pack hook with an annotation
    created during the forward pass.

    If more GPU memory than expected is used, you can look at annotation
    usage logs returned by :meth:`annotation_usage_logs`. There is one log
    per cell, identified by the key `(first_layer_idx, first_chunk_idx)`.

    Sharing device memory between forward and backward computations:

    In :meth:`backward`, we deallocate buffers of all KV caches, then
    allocate members required for the backward computations. The latter are
    deallocated at the end of :meth:`backward`. This means that device memory
    is shared between forward and backward computations. The KV cache buffers
    are automatically reallocated when required next.

    CPU offloading:

    Only on training mode. If `offload_device` is given, we run a form of CPU
    offloading. Namely, `gpt_model` is on the CPU, while computations are done
    using suitable copies on device `offload_device`.

    * `gpt_model` is on the CPU, it is used to accumulate gradients. Its
      parameters are temporarily copied.
    * If `head_model` has parameters, they are on `offload_device`.
    * For evaluation, use :meth:`copy_model_for_evaluation` to obtain a
      :class:`LongContextInferenceModel` copy on device `offload_device`.

    If `offload_grad_accum` is given, we support distributed data parallel
    (DDP), and `offload_grad_accum` represents the all-reduce communication
    for gradient accumulation across ranks.

    """

    def __init__(
        self,
        gpt_model: GPT,
        head_model: HeadModel,
        layers_per_cell: int,
        chunk_size: int = 16,
        randomize_chunk_sizes: bool = False,
        chunks_per_cell_multiplier: float = 1.0,
        single_tokens_for_targets: bool = False,
        verbose: VerbosityLevels = VerbosityLevels.SOME,
        tmp_array_limit_gb: Optional[TemporaryArrayLimit] = None,
        oom_error_recovery: bool = False,
        cache_offloader: Optional[KVCacheOffloader] = None,
        set_max_seq_length: bool = True,
        debug_single_cell_per_row: bool = False,
        layercp_qname: Optional[str] = None,
        cachecp_qname: Optional[str] = None,
        cache_kwargs: Optional[Dict[str, Any]] = None,
        train_cache_kwargs: Optional[Dict[str, Any]] = None,
        backward_tmp_array_limit_gb: Optional[TemporaryArrayLimit] = None,
        async_cpu_transfer: bool = False,
        layercp_pin_memory: bool = False,
        cachecp_pin_memory: bool = False,
        checkpoint_name_manager: Optional[FileNameManager] = None,
        checkpoint_frac_ram: Optional[float] = None,
        autograd_hooks_kwargs: Optional[Dict[str, Any]] = None,
        debug_dont_use_autograd_hooks: bool = False,
        use_arrays_cleanup: bool = True,
        profile_steps: bool = False,
        offload_device: Optional[torch.device] = None,
        offload_grad_accum: Optional[CPUOffloadAccumulateGradients] = None,
        track_unmatched_annotations: Optional[Callable[[int, int], bool]] = None,
        average_loss_per_batch: bool = True,
        debug_gpt_model: Optional[GPT] = None,
        debug_intermediates: Optional[DebugIntermediates] = None,
        debug_profile_forward: bool = False,
        debug_profile_backward: bool = False,
    ):
        """
        Args:
            gpt_model: GPT model to train on sequence data. All layers must have
                KV caches assigned, and these must not be dense. For now, all
                caches must have the same `cache_length`.
            head_model: Head model and loss function
            layers_per_cell: Number of layers per cell. GPU memory requirements
                scale linearly with this number.
            chunk_size: Data batches are processed in chunks of this size
                (except the first one). See above.
            randomize_chunk_sizes: If `True`, chunk sizes are randomized (with
                mean `chunk_size`). This may have advantages for model
                training. Defaults to `False`.
            chunks_per_cell_multiplier: Each cell contains a number of chunks.
                The length of a cell is the sum of lengths of its cells. We
                assign chunks to cells so that cell lengths are close to
                `int(cache_length * chunks_per_cell_multiplier)`, but not
                larger. The larger this multiplier, the fewer cells per row,
                which speeds up computation, but also memory requirements of
                gradient computation per cell scales linearly in this value.
            single_tokens_for_targets: If `True`, the targets part of a
                sequence is processed token per token (i.e., with chunk size
                1). This is slower, but more realistic, mirroring how inference
                looks like.
            verbose: Verbosity level, defaults to ``VerbosityLevels.SOME``.
                For ``VerbosityLevels.ALL``, we print deep diagnostic
                information
            tmp_array_limit_gb: Size limit for temporary buffers in device
                memory, for forward computations
            oom_error_recovery: See above. If `True`, `tmp_array_limit_gb` must
                be given.
            set_max_seq_length: If `True`, we set `gpt_model.max_seq_length` to
                the length of `input_ids` with each call of :meth:`forward`
                for which `targets is not None`. The value is passed through
                to position encoding. If `False`, this is not done, and
                position encoding is not adjusted to the length of each input
                batch. If :meth:`forward` is called with `targets=None`, then
                `gpt_model.max_seq_length` is not changed in any case.
            debug_single_cell_per_row: Internal option, used for unit testing.
            layercp_qname: Determines how layer input checkpoints are stored.
                See :const:`SUPPORTED_QUANTIZERS`.
            cachecp_qname: Determines how KV cache checkpoints are stored.
                See :const:`SUPPORTED_QUANTIZERS`.
            cache_kwargs: Additional kwargs for creating the cache buffers for
                checkpointing, and inference replay caches
            train_cache_kwargs: Arguments for training replay caches in
                :class:`CellComputation`.
            backward_tmp_array_limit_gb: Same role as `tmp_array_limit_gb`, but
                for backward computations. Overrides "tmp_array_limit_gb"
                entries in `cache_kwargs`, `train_cache_kwargs`.
            async_cpu_transfer: If `True`, CPU -> GPU and GPU -> CPU transfers
                (layer input checkpoints, KV cache checkpoints, head
                gradients) are run on separate CUDA streams, in parallel with
                GPU computation on the main stream. Requires
                `layercp_pin_memory=True` and `cachecp_pin_memory=True`.
                Defaults to `False`.
            layercp_pin_memory: If `True`, the CPU memory pages for layer input
                checkpoints are pinned. This can run faster, but also needs more
                real CPU memory.
            cachecp_pin_memory: If `True`, the CPU memory pages for KV cache
                checkpoints are pinned. This can run faster, but also needs more
                real CPU memory.
            checkpoint_name_manager: If this is given, we use file-based storage
                of checkpoints eventually, once CPU memory is occupied. The names
                of storage files are generated by this object, which also does
                the cleanup.
            checkpoint_frac_ram: Only used if `checkpoint_name_manager` is given.
                See `keys_values.finetune.args.GradientArgs.checkpoint_frac_ram`.
                We determine the threshold value here, so that at least a fraction
                of `checkpoint_frac_ram` is not used for storing checkpoints.
            debug_dont_use_autograd_hooks: Internal option, used for unit
                testing. If this is set, autograd saved tensors hooks are not
                used, and we also do not use memory efficient attention.
            use_arrays_cleanup: We try and track arrays allocated during the
                backward computation and free them in :meth:`_clear_backward`.
                Supports recovery from OOM errors mechanism.
            profile_steps: We measure times of different parts of a gradient
                computation.
            offload_device: See above.
            offload_grad_accum: See above.
            track_unmatched_annotations: If given, we track for each unmatched
                pack argument the annotations it was matched against. We
                print this information for `(layer_idx, chunk_idx)` such that
                `track_unmatched_annotations(layer_idx, chunk_idx)` is `True`,
                where `chunk_idx` is the first chunk in the cell.
            average_loss_per_batch: See :meth:`LongContextInferenceModel.forward`.
                Defaults to `True`.

        """
        if head_model is None:
            raise ValueError(
                "head_model must be given for gradient computations. Use "
                "'LongContextInferenceModel' for inference only"
            )
        super().__init__(
            gpt_model=gpt_model,
            head_model=head_model,
            chunk_size=chunk_size,
            randomize_chunk_sizes=randomize_chunk_sizes,
            chunks_per_cell_multiplier=chunks_per_cell_multiplier,
            verbose=verbose,
            tmp_array_limit_gb=tmp_array_limit_gb,
            oom_error_recovery=oom_error_recovery,
            cache_offloader=cache_offloader,
            set_max_seq_length=set_max_seq_length,
            debug_single_cell_per_row=debug_single_cell_per_row,
            debug_intermediates=debug_intermediates,
        )
        if oom_error_recovery and backward_tmp_array_limit_gb is None:
            raise ValueError(
                "backward_tmp_array_limit_gb must be given if oom_error_recovery=True"
            )
        self.single_tokens_for_targets = single_tokens_for_targets
        if layercp_qname is None:
            layercp_qname = "default"
        elif layercp_qname not in SUPPORTED_QUANTIZERS:
            raise ValueError(
                f"layercp_qname = {layercp_qname} is not supported, must be in {SUPPORTED_QUANTIZERS}"
            )
        if cachecp_qname is None:
            cachecp_qname = layercp_qname
        elif cachecp_qname not in SUPPORTED_QUANTIZERS:
            raise ValueError(
                f"cachecp_qname = {cachecp_qname} is not supported, must be in {SUPPORTED_QUANTIZERS}"
            )
        if not (1 <= layers_per_cell <= gpt_model.config.n_layer):
            raise ValueError(
                f"layers_per_cell = {layers_per_cell}, must be in [1, {gpt_model.config.n_layer}]"
            )
        self.layers_per_cell = layers_per_cell
        self.layercp_qname = layercp_qname
        self.cachecp_qname = cachecp_qname
        if cache_kwargs is None:
            cache_kwargs = dict()
        elif "tmp_array_limit_gb" in cache_kwargs:
            del cache_kwargs["tmp_array_limit_gb"]
            print(
                "Use `backward_tmp_array_limit_gb` instead of `cache_kwargs['tmp_array_limit_gb']`"
            )
        self.cache_kwargs = cache_kwargs
        if train_cache_kwargs is None:
            train_cache_kwargs = dict()
        elif "tmp_array_limit_gb" in train_cache_kwargs:
            del train_cache_kwargs["tmp_array_limit_gb"]
            print(
                "Use `backward_tmp_array_limit_gb` instead of `train_cache_kwargs['tmp_array_limit_gb']`"
            )
        self._train_cache_kwargs = train_cache_kwargs
        if autograd_hooks_kwargs is None:
            autograd_hooks_kwargs = dict()
        self._autograd_hooks_kwargs = autograd_hooks_kwargs
        # Device memory limit for backward computations:
        self._backward_tmp_array_limit_gb = backward_tmp_array_limit_gb
        if async_cpu_transfer and not (layercp_pin_memory and cachecp_pin_memory):
            raise ValueError(
                "async_cpu_transfer=True requires layercp_pin_memory=True and cachecp_pin_memory=True"
            )
        if async_cpu_transfer and torch.cuda.is_available():
            # Stream for GPU -> CPU transfers:
            self.device_to_host_stream = torch.cuda.Stream()
            # Stream for CPU -> GPU transfers:
            self.host_to_device_stream = torch.cuda.Stream()
        else:
            self.device_to_host_stream = None
            self.host_to_device_stream = None
        # Event marking the end of the most recent layer input checkpoint
        # copy on `device_to_host_stream`:
        self._cuda_d2h_copy_event = None
        self.layercp_pin_memory = layercp_pin_memory
        self.cachecp_pin_memory = cachecp_pin_memory
        if checkpoint_name_manager is not None and checkpoint_frac_ram is None:
            raise ValueError(
                "checkpoint_frac_ram must be given if external volume memory manager is active"
            )
        if checkpoint_frac_ram is not None and not (0 <= checkpoint_frac_ram <= 1):
            raise ValueError(
                f"checkpoint_frac_ram={checkpoint_frac_ram} invalid, must be in [0, 1]"
            )
        self.checkpoint_name_manager = checkpoint_name_manager
        self.checkpoint_frac_ram = checkpoint_frac_ram
        self._state_allocator = None
        self._debug_dont_use_autograd_hooks = debug_dont_use_autograd_hooks
        self._use_arrays_cleanup = use_arrays_cleanup
        # Attention logit softcapping is not supported by the special operators
        # used during gradient computations
        if self.config.attention_logit_softcapping is not None:
            raise ValueError(
                "Long context gradient computation requires gpt_model.config.attention_logit_softcapping = None"
            )
        # Annotation usage logs
        self._annotation_usage_logs: Dict[Tuple[int, int], AnnotationUsageLog] = dict()
        # Status is "init" or "forward_done"
        self._status = "init"
        self.layer_checkpoints = None
        self._layer_cp_input_pos = None
        self.autograd_hooks = None
        self.accumulator = None
        self._input_ids = None
        self._targets = None
        self._replay_logs = None  # Only for old code
        self._record_gpu_memory_snapshots = None
        self._record_gpu_memory_kind = None
        self._profile_records = [] if profile_steps else None
        self._timer_start = None
        self.offload_device = offload_device
        if offload_device is not None:
            if offload_grad_accum is None:
                offload_grad_accum = CPUOffloadAccumulateGradients(use_dist=False)
            elif offload_grad_accum.world_size() > 1 and debug_gpt_model is not None:
                raise ValueError(
                    "Can use debug_gpt_model only if offload_grad_accum.world_size() == 1"
                )
            self._offload_grad_accum = offload_grad_accum
        else:
            self._offload_grad_accum = None
        self._init_cpu_offloading()
        # `scale_factor` value passed in last recent :meth:`forward` call.
        # This is needed in :meth:`backward`
        self._current_scale_factor = None
        self._track_unmatched_annotations = track_unmatched_annotations
        self._average_loss_per_batch = average_loss_per_batch
        self._work_device = None
        self._debug_gpt_model = debug_gpt_model
        if self.debug_intermediates is not None:
            # For `debug_intermediates` in backward, we just pass the
            # `entries` dict. This is not selective then
            self._train_cache_kwargs = dict(
                self._train_cache_kwargs,
                debug_intermediates=self.debug_intermediates.entries,
            )
        self._debug_profile_forward = debug_profile_forward
        self._debug_profile_backward = debug_profile_backward
        self._use_new_code = use_new_kvcache_code(gpt_model.get_kv_caches()[0])

    @property
    def status(self) -> str:
        return self._status

    def _init_cpu_offloading(self):
        if self.offload_device is not None:
            check_model_is_on_device(
                self.gpt_model,
                torch.device("cpu"),
                "gpt_model",
            )
            check_model_is_on_device(
                self.head_model,
                self.offload_device,
                "head_model",
            )

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: Optional[torch.Tensor],
        scale_factor: float = 1.0,
        **kwargs,
    ) -> Union[LossValue, torch.Tensor]:
        """
        Different to `GPT.forward`, this is processing a batch of full
        sequences. It also evaluates the head model and computes the loss
        function.

        Args:
            input_ids: Batch of full input token sequences
            targets: Targets, these are right-aligned with `input_ids`. If
                this is `None`, we return logits for the final chunk (only
                if `self.training == False`)
            scale_factor: Loss is multiplied by this factor. Defaults to 1.

        Returns:
            Loss value(s). In training mode, this is of type :class:`LossValue`,
            for which :meth:`backward` is overwritten, and of shape `(1,)`.
            In evaluation mode, we return loss values for batch dimension,
            shape `(batch_size,)`, or if `targets is None`, we return logits
            for the final token position, shape
            `(batch_size, 1, config.padded_vocab_size)`.

        """
        self._check_status("init")
        if self.training and self.offload_device is not None:
            self._work_device = self.offload_device
        else:
            self._work_device = self.gpt_model.transformer.wte.weight.device
        input_ids = input_ids.to(self._work_device)
        if targets is not None:
            targets = targets.to(self._work_device)
        self._init_members_from_tokens(input_ids, targets)
        # Reset KV caches
        self.gpt_model.reset()
        if not isinstance(self.gpt_model.mha, MultiHeadSelfAttention):
            raise ValueError(
                f"type(self.gpt_model.mha) = {type(self.gpt_model.mha)}, must be MultiHeadSelfAttention"
            )
        if self._record_gpu_memory_snapshots is None:
            self._record_gpu_memory_snapshots = kwargs.get(
                "record_gpu_memory_snapshots"
            )
            if self._record_gpu_memory_snapshots is not None:
                self._record_gpu_memory_kind = kwargs.get("record_gpu_memory_kind")
        average_loss_per_batch = kwargs.get(
            "average_loss_per_batch",
            self._average_loss_per_batch,
        )
        if self.training:
            if targets is None:
                raise ValueError(
                    "In training mode (self.training == True), targets must be given"
                )
            if average_loss_per_batch != self._average_loss_per_batch:
                raise ValueError(
                    "Don't use average_loss_per_batch argument in training mode. Value passed at construction is used instead."
                )
            self._timer_start = time.perf_counter()  # Start timer
            loss_value = self._inference_forward_pass(
                input_ids,
                targets,
                scale_factor,
                average_loss_per_batch=average_loss_per_batch,
            )
            self._current_scale_factor = scale_factor
        else:
            loss_value = self._forward_only(
                input_ids,
                targets,
                scale_factor,
                average_loss_per_batch=average_loss_per_batch,
            )
        return loss_value

    def _check_status(self, required_status: str):
        if self._status != required_status:
            raise IndexError(f"status = '{self._status}', must be '{required_status}'")

    def ready_for_backward(self) -> bool:
        return self._status == "forward_done"

    def backward(self):
        """
        Runs gradient computation for a batch, passed as `input_ids` to
        :meth:`forward`, and `targets` to :meth:`complete_forward`. Here,
        `targets` can be shorter than `input_ids`, in which case they are
        right-aligned: `input_ids[:, -k]` goes with `targets[:, -k]`.

        Note that all input and target sequences in the batch must have the
        same length. We recommend to cluster data so that real input and output
        lengths are similar in a batch. Then, pad inputs on the left and
        outputs on the right.

        """
        self._check_status("forward_done")
        if not self.training:
            raise IndexError("Must be in training mode for gradient computations")
        if self._current_scale_factor is None:
            raise IndexError("Must call `forward` in training mode first")
        self._backward_accumulate_gradients()
        self.clear()  # Reset, also status to "init"

    def clear(self):
        """
        Resets members created in `_init_members_from_tokens` to `None`.

        """
        super().clear()
        self._status = "init"
        self.layer_checkpoints = None
        self._input_ids = None
        self._targets = None
        self._replay_logs = None
        self._record_gpu_memory_snapshots = None
        self._record_gpu_memory_kind = None
        self._current_scale_factor = None
        self._clear_backward()

    def _clear_backward(self):
        del self.accumulator
        self.accumulator = None
        if self.autograd_hooks is not None:
            # Sometimes, arrays of the autograd graph do not get deallocated.
            # We do that here.
            if self._use_arrays_cleanup:
                self.autograd_hooks.arrays_cleanup.cleanup()
            self.autograd_hooks.clear()
            del self.autograd_hooks
            self.autograd_hooks = None
        self._annotation_usage_logs = dict()
        gc.collect()
        torch.cuda.empty_cache()

    def profile_records(self) -> Optional[List[Dict[str, float]]]:
        return self._profile_records

    def annotation_usage_logs(self) -> Dict[Tuple[int, int], AnnotationUsageLog]:
        """
        See header comments.

        Returns:
            Annotation usage logs, as dictionary with keys
            `(first_layer_idx, first_chunk_idx)`.

        """
        return self._annotation_usage_logs

    def copy_model_for_evaluation(self) -> LongContextInferenceModel:
        """
        Only if `offload_device` is given.

        Returns:
            :class:`LongContextInferenceModel` copy of this model on device
            `offload_device`.

        """
        if self.offload_device is None:
            raise IndexError("Only to be used if `offload_device` is set")
        gpt_model_copy = clone_model_shard_via_flat_vectors(
            model=self.gpt_model,
            device=self.offload_device,
            shard_type=None,
            lm_head=True,
        )
        return LongContextInferenceModel(
            gpt_model=gpt_model_copy,
            head_model=self.head_model,
            chunk_size=self.chunk_size,
            randomize_chunk_sizes=self.randomize_chunk_sizes,
            chunks_per_cell_multiplier=self.chunks_per_cell_multiplier,
            verbose=self.verbose,
            tmp_array_limit_gb=self._tmp_array_limit_gb,
            oom_error_recovery=self._oom_error_recovery,
            debug_single_cell_per_row=self._debug_single_cell_per_row,
            debug_intermediates=self.debug_intermediates,
        )

    def _init_members_from_tokens(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor,
    ):
        """
        Initialize members required for processing the current batch.

        """
        super()._init_members_from_tokens(input_ids, targets)
        if self.training:
            # Create checkpointing members
            self._create_layer_checkpointers(seq_length=input_ids.shape[-1])
        # These are needed in :meth:`backward`
        self._input_ids = input_ids
        self._targets = targets

    def _get_cell_ranges(self) -> List[Tuple[int, int]]:
        start = 0
        ch_pos = 0
        ranges = []
        for num_chunks in self.chunks_per_cell:
            num = sum(sz for sz in self.chunk_sizes[ch_pos : ch_pos + num_chunks])
            ranges.append((start, start + num))
            start += num
            ch_pos += num_chunks
        return ranges

    def _create_layer_checkpointers(self, seq_length: int):
        """
        If an external volume memory manager is used to store checkpoints to
        disk eventually, we set its `threshold` parameter here. The idea is to
        protect a fraction `checkpoint_frac_ram` of CPU RAM currently available
        from being used for checkpoints. If this is not done, the program may
        crash or freeze. This can also happen if `checkpoint_frac_ram` is too
        small.

        In fact, the processes attached to each device share the same pool of
        CPU RAM. In order to avoid one of the processes using much more RAM
        than the others, we synchronize the processes here, and make sure the
        amount of CPU RAM which can be used by each process is only a fraction
        of the number of devices. More specifically, process `k` can use a
        fraction of `seq_length[k] / sum(seq_length)`, so devices working on
        longer sequences can use more CPU RAM (as they also need more space
        for checkpoints).

        """
        use_filebased_memory = self.checkpoint_name_manager is not None
        if use_filebased_memory and self.layercp_qname != "default":
            # Ensure all processes are synchronized here
            print(
                "Synchronize processes in order to configure manager for memory-mapped files"
            )
            sum_seq_lengths = torch.tensor(
                [seq_length],
                dtype=torch.int64,
                device=self._work_device,
            )
            dist.all_reduce(sum_seq_lengths, op=dist.ReduceOp.SUM)
            all_free = available_cpu_memory_in_bytes()
            factor = (
                (1 - self.checkpoint_frac_ram) * seq_length / sum_seq_lengths.item()
            )
            can_use = int(all_free * factor)
            threshold = max(all_free - can_use, 1)
            # The singleton exists, so this call changes `threshold` (usually, we
            # have `threshold=None` before this call)
            my_frac = threshold / all_free
            print(
                "Manager for memory-mapped files: Set threshold = "
                f"{(threshold / 2 ** 20):.1f} MB "
                f"({int(my_frac * 100)}% of available RAM)"
            )
            self._state_allocator = FileBasedQuantizerStateForCheckpoint(
                storage_path_manager=self.checkpoint_name_manager,
                threshold=threshold,
            )
        else:
            self._state_allocator = None
        # Layer input checkpoints
        layer_numbers = self._create_layer_numbers()
        if self.layercp_pin_memory:
            pin_memory = [True] * len(layer_numbers)
        else:
            pin_memory = None
        dtype = self.gpt_model.get_kv_cache_params(0).dtype
        cell_ranges = self._get_cell_ranges()
        if self.layercp_qname == "default":
            # Checkpoints are not quantized
            self.layer_checkpoints = LayerInputDefaultCheckpoints(
                layer_numbers=layer_numbers,
                cell_ranges=cell_ranges,
                batch_size=self.batch_size,
                n_embd=self.config.n_embd,
                dtype=dtype,
                pin_memory=pin_memory,
                delay_allocation=use_filebased_memory,
            )
        else:
            # Checkpoints are quantized
            self.layer_checkpoints = LayerInputQuantizedCheckpoints(
                model=self.gpt_model,
                layer_numbers=layer_numbers,
                cell_ranges=cell_ranges,
                batch_size=self.batch_size,
                qname=self.layercp_qname,
                cache_kwargs=dict(
                    self.cache_kwargs,
                    tmp_array_limit_gb=self._tmp_array_limit_gb,
                ),
                device=self.offload_device,
                pin_memory=pin_memory,
                delay_allocation=use_filebased_memory,
                state_allocator=self._state_allocator,
            )
        # Need to track `input_pos` across calls of :meth:`_checkpoint_layer_input`
        self._layer_cp_input_pos = {layer_idx: 0 for layer_idx in layer_numbers}

    def _create_layer_numbers(self) -> List[int]:
        """
        These are layer numbers so that cells run over layers
        `range(layer_numbers[i], layer_numbers[i + 1])`, and
        `layer_numbers[-2] == self.config.n_layer`. They are chosen based
        on `self.layers_per_cell`.

        The slot corresponding to `layer_numbers[-1] ==
        self.config.n_layer + 1` is used to store head gradients during the
        backward computation.

        Note: We could save one slot, since head gradients could overwrite the
        top layer outputs. But this would not allow to rerun the backward pass
        after an OOM error.

        """
        n_layer = self.config.n_layer
        layer_numbers = list(range(0, n_layer, self.layers_per_cell))
        # Don't want slim final row of cells
        if self.layers_per_cell > 1 and layer_numbers[-1] == n_layer - 1:
            layer_numbers = layer_numbers[:-1]
        return layer_numbers + [n_layer, n_layer + 1]

    def _deallocate_buffers(self):
        if self.layercp_qname != "default":
            assert isinstance(self.layer_checkpoints, LayerInputQuantizedCheckpoints)
            self.layer_checkpoints.clear()

    def _create_members_for_backward(self):
        if self._use_arrays_cleanup:
            arrays_cleanup = ArraysForCleanup(
                protected_ids=protect_named_params_buffers_of_model(
                    self.gpt_model,
                    map_names=True,
                )
            )
        else:
            arrays_cleanup = None
        if not self._debug_dont_use_autograd_hooks:
            # Autograd hooks for cell computations
            self.autograd_hooks = CellComputationAutogradHooks(
                config=self.config,
                batch_size=self.batch_size,
                arrays_cleanup=arrays_cleanup,
                track_unmatched_annotations=self._track_unmatched_annotations
                is not None,
                **self._autograd_hooks_kwargs,
            )
        elif self._use_arrays_cleanup:
            self.autograd_hooks = CleanupArraysAutogradHooks(arrays_cleanup)
        else:
            self.autograd_hooks = None
        # Determine cache length of layers in each shard
        all_cache_lengths = [
            cache.cache_length for cache in self.gpt_model.get_kv_caches()
        ]
        cache_lengths = [
            tuple(all_cache_lengths[i] for i in range(start, end))
            for start, end in self._get_shard_ranges()
        ]
        cache_params = self.gpt_model.get_kv_cache_params(0)
        # Accumulator object
        # Key and value buffers should not be annotated for the first chunk if
        # there is only a single chunk in the first cell
        use_filebased_memory = self.checkpoint_name_manager is not None
        self.accumulator = GradientAccumulator(
            config=self.config,
            cache_lengths=cache_lengths,
            cache_params=cache_params,
            autograd_hooks=self.autograd_hooks,
            qname=self.cachecp_qname,
            cache_kwargs=dict(
                self.cache_kwargs,
                tmp_array_limit_gb=self._backward_tmp_array_limit_gb,
            ),
            verbose=self.verbose,
            train_cache_kwargs=dict(
                self._train_cache_kwargs,
                tmp_array_limit_gb=self._backward_tmp_array_limit_gb,
            ),
            pin_memory=self.cachecp_pin_memory,
            delay_allocation=use_filebased_memory,
            state_allocator=self._state_allocator,
        )

    def _checkpoint_layer_input(
        self,
        x: torch.Tensor,
        layer_idx: int,
    ):
        """
        If `self.device_to_host_stream` is given, the GPU -> CPU copy in
        `set_checkpoint` runs on this stream, in parallel with GPU
        computation on the main stream. Stream ordering:

        - `device_to_host_stream` first waits for an event on the main
          stream, since `x` is produced by computation there (which may have
          only just been enqueued).
        - :meth:`_checkpoint_layer_input_sync` is called after the layer has
          been processed, and makes the main stream wait for the copy. This
          must happen before the buffer underlying `x` is released.

        We follow:
        https://docs.pytorch.org/tutorials/intermediate/pinmem_nonblock.html

        """
        if self.training:
            input_pos = self._layer_cp_input_pos.get(layer_idx)
            if self.device_to_host_stream is not None:
                # `x` is produced on the main stream. The copy on
                # `device_to_host_stream` must not start before that
                # computation is done.
                x_ready_event = torch.cuda.current_stream().record_event()
                self.device_to_host_stream.wait_event(x_ready_event)
            with stream_decorator(self.device_to_host_stream):
                self.layer_checkpoints.set_checkpoint(
                    layer_idx=layer_idx,
                    buffers=x,
                    input_pos=0 if input_pos is None else input_pos,
                )
                if self.device_to_host_stream is not None:
                    # Event at end of copy operation
                    self._cuda_d2h_copy_event = (
                        self.device_to_host_stream.record_event()
                    )
            # Need to track `input_pos` separately for each `layer_idx` for which
            # a checkpoint is stored. This works because checkpoints during the
            # forward pass are written left to right.
            if input_pos is not None:
                self._layer_cp_input_pos[layer_idx] += x.shape[1]

    def _checkpoint_layer_input_sync(
        self,
        layer_idx: int,
    ):
        if self.training and self.device_to_host_stream is not None:
            # The main stream must not release or overwrite the source of
            # the checkpoint copy before the copy is done
            torch.cuda.current_stream().wait_event(self._cuda_d2h_copy_event)
            self._cuda_d2h_copy_event = None

    def _do_checkpoint_layer_input(self) -> bool:
        return self.training

    def _inference_forward_pass(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor,
        scale_factor: float,
        average_loss_per_batch: bool,
    ) -> LossValue:
        if self.verbose is not VerbosityLevels.NONE:
            lines = [
                f"\nbatch_size      = {self.batch_size}",
                f"seq_length      = {self.gpt_model.max_seq_length}",
            ]
            # Caches can have different lengths
            cache_lengths = [
                (l_ix, kv_cache.cache_length)
                for l_ix, kv_cache in enumerate(self.gpt_model.get_kv_caches())
            ]
            cache_length = cache_lengths[0][1]
            if all(x[1] == cache_length for x in cache_lengths):
                lines.append(f"cache_length    = {cache_length}")
            else:
                cl_str = ", ".join(f"{i}:{j}" for i, j in cache_lengths)
                lines.append("cache_lengths   = " + cl_str)
            lines.extend(
                [
                    f"chunk_sizes     = [{print_list_int(self.chunk_sizes)}]",
                    f"layers_per_cell = {self.layers_per_cell}",
                    f"chunks_per_cell = [{print_list_int(self.chunks_per_cell)}]\n",
                    f"Forward pass over {len(self.chunk_sizes)} chunks, grouped into {len(self.chunks_per_cell)} cells (training mode)",
                ]
            )
            print("\n".join(lines))

        if self._debug_profile_forward:
            profiler = Profile()
            print("START PROFILING")
            profiler.enable()
        else:
            profiler = None

        if self.offload_device is not None:
            # Clone `gpt_model` to `offload_device`
            gpt_model = clone_model_shard_via_flat_vectors(
                model=self.gpt_model,
                device=self.offload_device,
                shard_type=None,
                lm_head=self.head_model.needs_logits(),
            )
            if self.verbose is not VerbosityLevels.NONE:
                print(
                    f"\nCopied complete model to device {self.offload_device}:\n"
                    + message_with_device_memory(self.offload_device)
                )
        else:
            gpt_model = self.gpt_model

        gpt_model_old = self.gpt_model
        try:
            self.gpt_model = gpt_model
            # Ensure that all KV caches record replay logs
            for kv_cache in self.gpt_model.get_kv_caches():
                if not use_new_kvcache_code(kv_cache):
                    kv_cache.switch_replay_logging(True)
                elif kv_cache.policy.replay_log_status != "record":
                    raise IndexError("All KV caches must be recording replay logs")
            # Run inference forward pass. Layer inputs are checkpointed.
            # Mean reduction over batch dimension.
            loss_full = self._forward_internal(
                input_ids,
                targets,
                scale_factor,
                average_loss_per_batch,
            ).mean()
        finally:
            # Restore
            self.gpt_model = gpt_model_old

        # Replay logs from KV caches are required in
        # :meth:`_backward_accumulate_gradients` (in old code only).
        if self._use_new_code:
            if self.offload_device is not None:
                # Replay logs were recorded in gpt_model (the GPU clone). Copy them
                # back to the CPU original (gpt_model_old) before
                # the clone is deleted, so the backward pass can access them via
                # clone_for_replay().
                for orig_cache, gpu_cache in zip(
                    gpt_model_old.get_kv_caches(), gpt_model.get_kv_caches()
                ):
                    if orig_cache is not None and gpu_cache is not None:
                        orig_cache.policy._set_replay_log(
                            gpu_cache.policy.get_replay_log()
                        )
            self._replay_logs = None
        else:
            self._replay_logs = []
            for kv_cache in gpt_model.get_kv_caches():
                self._replay_logs.append(kv_cache.get_replay_log())
                kv_cache.switch_replay_logging(False)
            # For shadow caches with CPU offloading, the forward pass ran on a
            # GPU clone (gpt_model), so the new cache's replay log was recorded
            # there. Copy it back to the CPU original so clone_for_replay() works.
            if self.offload_device is not None:
                for orig_cache, gpu_cache in zip(
                    gpt_model_old.get_kv_caches(), gpt_model.get_kv_caches()
                ):
                    if (
                        orig_cache is not None
                        and gpu_cache is not None
                        and isinstance(orig_cache, TestShadowKVCache)
                    ):
                        # Assign directly, not via _set_replay_log, because
                        # _set_replay_log replays all entries as a side effect
                        # and updates token_pos, which would break the shadow
                        # state comparison (old cache stays stale).
                        # clone_for_replay() replays from scratch on its own
                        # fresh clone, so just the log itself is needed here.
                        orig_cache.new_cache.policy._replay_log = (
                            gpu_cache.new_cache.policy.get_replay_log()
                        )

        deallocate_kv_cache_buffers_of_model(gpt_model)
        if self.offload_device is not None:
            del gpt_model
        gc.collect()
        torch.cuda.empty_cache()

        if self._debug_profile_forward:
            profiler.disable()
            print("STOPPED PROFILING")
            s = StringIO()
            ps = Stats(profiler, stream=s).sort_stats(SortKey.CUMULATIVE)
            ps.print_stats()
            print(s.getvalue())
            print("\nTERMINATING HERE")
            exit(0)

        if self.offload_device is not None and self.verbose is not VerbosityLevels.NONE:
            print(
                f"\nDeallocated weights of model on device {self.offload_device}:\n"
                + message_with_device_memory(self.offload_device)
            )
        self._status = "forward_done"
        return LossValue(loss_full, model=self)

    def _backward_accumulate_gradients(self):
        """
        Wrapper around :meth:`_backward_accumulate_gradients_nocheck`.
        First, KV cache buffers are deallocated and replay logs are gathered.

        If `tmp_array_limit_backward` is set, we catch out of memory errors,
        reduce the limit value and try again. Done only a limited
        number of times, see :class:`TemporaryArrayLimit`.

        """
        if self._profile_records is not None:
            if torch.cuda.is_available():
                torch.cuda.current_stream().synchronize()
            prof_record = {"forward_time": time.perf_counter() - self._timer_start}
            self._timer_start = time.perf_counter()
        else:
            prof_record = None
        if not self._use_new_code and self._replay_logs is None:
            raise IndexError(
                "No KV cache replay logs: Must call `forward` before `backward`"
            )
        if self.device_to_host_stream is not None:
            # The forward pass writes layer input checkpoints to CPU on
            # `device_to_host_stream`. The backward computation below reads
            # these CPU buffers, so the copies must be visible on the host
            # before we proceed. This is one blocking synchronization per
            # batch.
            torch.cuda.synchronize()
        if self.verbose is not VerbosityLevels.NONE:
            print("\nAllocate storage for backward computation")

        # Call :meth:`_backward_accumulate_gradients_nocheck`. May be done
        # several times with reduced memory limits
        if not self._oom_error_recovery:
            self._backward_accumulate_gradients_nocheck(0)
        else:
            is_done = False
            count = 0
            while not is_done:
                try:
                    self._backward_accumulate_gradients_nocheck(count)
                    is_done = True
                except RuntimeError as ex:
                    oom_exception_action(ex, self._backward_tmp_array_limit_gb)
                    self.gpt_model.zero_grad(set_to_none=True)
                    self._clear_backward()
                    self._status = "forward_done"
                    count += 1

        if self._profile_records is not None:
            if torch.cuda.is_available():
                torch.cuda.current_stream().synchronize()
            prof_record["backward_time"] = time.perf_counter() - self._timer_start
            self._profile_records.append(prof_record)
        self._status = "init"  # Reset
        # Summary of annotation usage logs
        if (
            not self._debug_dont_use_autograd_hooks
            and self.verbose is not VerbosityLevels.NONE
        ):
            num_unmatched_args = [
                (
                    idx,
                    len(log.unmatched_pack_args),
                    log.num_matched_annotations,
                    log.num_comparisons,
                    log.num_4d_indexes,
                    log.num_unmatched_scatter_cat,
                )
                for idx, log in self._annotation_usage_logs.items()
            ]
            total_num_unmatched = sum(x[1] for x in num_unmatched_args)
            if total_num_unmatched == 0:
                print("\nSuccess: All pack arguments were matched in all cells.\n")
            else:
                # We suppress outputs for the very first chunk (`fci == 0`),
                # because there is no matching for this one anyway
                def info_per_row(num, idx, n_ma, n_cmp, n_unm, n_4d) -> List[str]:
                    fli, fci = idx
                    result = [
                        f"{num:3d} unmatched in ({fli:2d},{fci:3d}): {n_ma:3d} matches, {n_cmp:3d} comparisons, {n_unm:3d} scatter/cat, {n_4d:3d} 4D indexes"
                    ]
                    if (
                        self._track_unmatched_annotations is not None
                        and self._track_unmatched_annotations(fli, fci)
                    ):
                        log = self._annotation_usage_logs[idx]
                        for a in log.unmatched_pack_args:
                            result.append(f"  {a.id:3d}: {a.unmatched_annotations}")
                    return result

                lines = (
                    [
                        "\nThere were unmatched pack arguments in some cells. Use --verbose all for full information."
                    ]
                    + [
                        row
                        for idx, num, n_ma, n_cmp, n_4d, n_unm in num_unmatched_args
                        if num > 0 and (idx[1] > 0 or n_ma > 0 or n_cmp > 0)
                        for row in info_per_row(num, idx, n_ma, n_cmp, n_unm, n_4d)
                    ]
                    + [""]
                )
                print("\n".join(lines))

    def _get_shard_ranges(self) -> List[Tuple[int, int]]:
        # Note that `layer_checkpoints.layer_numbers[-1] == n_layer + 1` is used
        # for storing head gradients
        layer_numbers = self.layer_checkpoints.layer_numbers[:-1]
        return reversed(list(zip(layer_numbers[:-1], layer_numbers[1:])))

    def _backward_accumulate_gradients_nocheck(self, count: int):
        """
        Main workhorse. Runs nested activation checkpointing in order to
        accumulate gradients in the model.

        Head gradients are written to `layer_checkpoints`, using
        `layer_idx = config.n_layer + 1`. This way, they do not overwrite the
        layer input checkpoints, so this method can be called again after an
        OOM error.

        """

        def get_inputs_slice(
            start: int,
            end: int,
            layer_idx: int,
        ) -> torch.Tensor:
            return self.layer_checkpoints.get_checkpoint(
                layer_idx=layer_idx,
                input_pos=start,
                num=end - start,
                device=self._work_device,
            )

        def get_head_gradients_slice(start: int, end: int) -> torch.Tensor:
            return self.layer_checkpoints.get_checkpoint(
                layer_idx=self.gpt_model.config.n_layer + 1,
                input_pos=start,
                num=end - start,
                device=self._work_device,
            )

        def write_head_gradients_slice(
            input_pos: int,
            value: torch.Tensor,
        ) -> Optional[int]:
            return self.layer_checkpoints.set_checkpoint(
                layer_idx=self.gpt_model.config.n_layer + 1,
                buffers=value,
                input_pos=input_pos,
            )

        # Sanity check:
        assert (
            self.layer_checkpoints.layer_numbers[-1]
            == self.gpt_model.config.n_layer + 1
        )
        if self._record_gpu_memory_kind in (0, 2):
            self._record_gpu_memory_snapshots.store_current_snapshot()
            if self._record_gpu_memory_kind == 2:
                self._record_gpu_memory_snapshots.stop_recording()
                self._record_gpu_memory_snapshots.set_path(
                    self._record_gpu_memory_snapshots.path.parent
                    / f"snapshot_backward{count}.pickle"
                )
                self._record_gpu_memory_snapshots.start_recording()

        if self._debug_profile_backward:
            profiler = Profile()
            print("START PROFILING")
            profiler.enable()
        else:
            profiler = None

        # Allocate members needed for backward computations
        self._create_members_for_backward()
        # Reset annotation usage logs
        self._annotation_usage_logs = dict()

        # Start with gradient w.r.t. head model, which also provides the
        # head gradients for the final layer.
        total_idle_time = 0
        if self.verbose is VerbosityLevels.SOME:
            num_rows = len(self.layer_checkpoints.layer_numbers) - 2
            print(
                f"\nRunning backward pass over {num_rows} rows of cells, {self.config.n_layer} layers, using activation checkpointing"
            )
        if self.offload_device is not None:
            shard_on_device = clone_model_shard_via_flat_vectors(
                model=self.gpt_model,
                device=self.offload_device,
                shard_type="lm_head",
                lm_head=self.head_model.needs_logits(),
            )
        else:
            shard_on_device = self.gpt_model
        if not self._use_new_code:
            replay_logs_or_chunk_lens = self._replay_logs
        else:
            replay_logs_or_chunk_lens = self.chunk_sizes
        self.accumulator.run_head_model(
            gpt_model=shard_on_device,
            head_model=self.head_model,
            scale_factor=self._current_scale_factor,
            replay_logs_or_chunk_lens=replay_logs_or_chunk_lens,
            chunks_per_cell=self.chunks_per_cell,
            get_inputs_slice=partial(get_inputs_slice, layer_idx=self.config.n_layer),
            write_head_gradients_slice=write_head_gradients_slice,
            targets=self._targets,
            average_loss_per_batch=self._average_loss_per_batch,
        )
        if self.offload_device is not None:
            module_pairs = [
                (
                    shard_on_device.transformer.ln_f,
                    self.gpt_model.transformer.ln_f,
                )
            ]
            if self.head_model.needs_logits():
                module_pairs.append((shard_on_device.lm_head, self.gpt_model.lm_head))
            if self.head_model.state_dict():
                module_on_device = self.head_model
            else:
                module_on_device = None
            if self._debug_gpt_model is not None:
                debug_modules = [self._debug_gpt_model.transformer.ln_f]
                if self.head_model.needs_logits():
                    debug_modules.append(self._debug_gpt_model.lm_head)
            else:
                debug_modules = None
            idle_time = self._offload_grad_accum(
                module_pairs=module_pairs,
                module_on_device=module_on_device,
                debug_modules=debug_modules,
            )
            del shard_on_device
            if idle_time is not None:
                total_idle_time += idle_time
            # Check for NaNs
            for _, mod_to in module_pairs:
                check_for_nan_module_weights(
                    module=mod_to,
                    do_grads=True,
                    extra_msg="Updated by run_head_model",
                )

        if self._record_gpu_memory_kind == 1:
            # End of recording for initial snapshot (everything before the
            # backward loop over layers)
            self._record_gpu_memory_snapshots.store_current_snapshot()
            self._record_gpu_memory_snapshots.stop_recording()

        # Loop over rows of cells, from the top down.
        for first_layer_idx, end_layer_idx in wrap_tqdm_if_verbose(
            self._get_shard_ranges(),
            verbose=self.verbose is VerbosityLevels.SOME,
        ):
            if self._use_arrays_cleanup and self.autograd_hooks is not None:
                self.autograd_hooks.arrays_cleanup.reset()
            num_layers = end_layer_idx - first_layer_idx
            if self.offload_device is None:
                shard_on_device = None
                model_part = DefaultCellBlocks(
                    model=self.gpt_model,
                    first_layer_idx=first_layer_idx,
                    num_layers=num_layers,
                )
            else:
                shard_on_device = clone_model_shard_via_flat_vectors(
                    model=self.gpt_model,
                    device=self.offload_device,
                    shard_type=f"h{first_layer_idx}:{end_layer_idx}",
                    lm_head=self.head_model.needs_logits(),
                )
                model_part = GPTShardCellBlock(shard_on_device)
            # Does gradient accumulation for all weights in layers covered
            # by `model_part`. Also,
            # `head_gradients` is overwritten by the "bottom gradients", which
            # are head gradients for the row of cells below.
            record_path = (
                None
                if self._record_gpu_memory_snapshots is None
                else self._record_gpu_memory_snapshots.path
            )
            if record_path is not None and self._record_gpu_memory_kind == 1:
                # Change path for storage
                record_path = str(
                    Path(record_path).parent / f"snapshot_layer{first_layer_idx}.pickle"
                )
                snapshots = RecordGPUMemory(
                    path=record_path,
                    max_entries=self._record_gpu_memory_snapshots.max_entries,
                )
            elif self._record_gpu_memory_kind is None:
                snapshots = self._record_gpu_memory_snapshots
            else:
                snapshots = None
            self.accumulator.run(
                model_part=model_part,
                get_inputs_slice=partial(get_inputs_slice, layer_idx=first_layer_idx),
                get_head_gradients_slice=get_head_gradients_slice,
                write_head_gradients_slice=write_head_gradients_slice,
                device_to_host_stream=self.device_to_host_stream,
                host_to_device_stream=self.host_to_device_stream,
                record_gpu_memory_snapshots=snapshots,
            )
            if self.offload_device is not None:
                module_pairs = [
                    (
                        shard_on_device.transformer.h[i - first_layer_idx],
                        self.gpt_model.transformer.h[i],
                    )
                    for i in range(first_layer_idx, end_layer_idx)
                ]
                if self._debug_gpt_model is not None:
                    debug_modules = [
                        self._debug_gpt_model.transformer.h[i]
                        for i in range(first_layer_idx, end_layer_idx)
                    ]
                else:
                    debug_modules = None
                idle_time = self._offload_grad_accum(
                    module_pairs=module_pairs,
                    debug_modules=debug_modules,
                )
                del model_part
                del shard_on_device
                if idle_time is not None:
                    total_idle_time += idle_time
                # Check for NaNs
                for i, (_, mod_to) in enumerate(module_pairs):
                    check_for_nan_module_weights(
                        module=mod_to,
                        do_grads=True,
                        extra_msg=f"Layer {first_layer_idx + i}",
                    )

            for (
                first_chunk_idx,
                annot_log,
            ) in self.accumulator.annotation_usage_logs().items():
                self._annotation_usage_logs[(first_layer_idx, first_chunk_idx)] = (
                    annot_log
                )
            if self._record_gpu_memory_kind in (0, 2):
                # Store results up to now
                self._record_gpu_memory_snapshots.store_current_snapshot()

        # Accumulate gradients for input embeddings
        if self._record_gpu_memory_kind == 1:
            # Start recording for final snapshot
            record_path = Path(self._record_gpu_memory_snapshots.path)
            self._record_gpu_memory_snapshots.path = str(
                record_path.parent / "snapshot_final.pickle"
            )
            self._record_gpu_memory_snapshots.start_recording()
        if self.offload_device is not None:
            shard_on_device = clone_model_shard_via_flat_vectors(
                model=self.gpt_model,
                device=self.offload_device,
                shard_type="wte",
                lm_head=self.head_model.needs_logits(),
            )
        else:
            shard_on_device = self.gpt_model
        self.accumulator.run_input_embeddings(
            gpt_model=shard_on_device,
            input_ids=self._input_ids,
            get_head_gradients_slice=get_head_gradients_slice,
        )
        if self.offload_device is not None:
            module_pairs = [
                (
                    shard_on_device.transformer.wte,
                    self.gpt_model.transformer.wte,
                )
            ]
            if self._debug_gpt_model is not None:
                debug_modules = [self._debug_gpt_model.transformer.wte]
            else:
                debug_modules = None
            idle_time = self._offload_grad_accum(
                module_pairs=module_pairs,
                debug_modules=debug_modules,
            )
            del shard_on_device
            if idle_time is not None:
                total_idle_time += idle_time
            # Check for NaNs
            for _, mod_to in module_pairs:
                check_for_nan_module_weights(
                    module=mod_to,
                    do_grads=True,
                    extra_msg="Updated by run_input_embeddings",
                )

        # Print idle time
        if (
            self.offload_device is not None
            and self.verbose is not VerbosityLevels.NONE
            and total_idle_time > 0
        ):
            print(
                f"[Rank {self._offload_grad_accum.rank()}]: Combined idle time "
                f"at sync points of all_reduce computation(s): {total_idle_time:.2f} secs"
            )

        if self._debug_profile_backward:
            profiler.disable()
            print("STOPPED PROFILING")
            s = StringIO()
            ps = Stats(profiler, stream=s).sort_stats(SortKey.CUMULATIVE)
            ps.print_stats()
            print(s.getvalue())
            print("\nTERMINATING HERE")
            exit(0)

        self._deallocate_buffers()
        if self._record_gpu_memory_kind in (0, 2):
            self._record_gpu_memory_snapshots.store_current_snapshot()
            if self._record_gpu_memory_kind == 2:
                self._record_gpu_memory_snapshots.stop_recording()


class NaiveGPTAndHeadModel(GPTAndHeadModel):
    def __init__(
        self,
        gpt_model: GPT,
        head_model: HeadModel,
    ):
        super().__init__(gpt_model, head_model)

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor,
        scale_factor: float = 1.0,
        **kwargs,
    ) -> Union[LossValue, torch.Tensor]:
        model_outputs = self.gpt_model(input_ids)
        loss_value = self.head_model(model_outputs, targets, input_pos=0) * scale_factor
        return loss_value
