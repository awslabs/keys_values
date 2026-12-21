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
from dataclasses import dataclass, replace
import math
from typing import Optional, Tuple, Dict, Any, List, Literal

from litgpt.args import EvalArgs as _EvalArgs

from keys_values.kvcache.factory import KVCacheFactory
from keys_values.kvcache.consts import split_name, SUPPORTED_QUANTIZERS
from keys_values.utils import VerbosityLevels


def _check_positive(value: Optional[float], name: str):
    if value is not None and value <= 0.0:
        raise ValueError(f"`{name}` must be positive, got {value}")


def _check_nonnegative(value: Optional[float], name: str):
    if value is not None and value < 0.0:
        raise ValueError(f"`{name}` must be nonnegative, got {value}")


def _check_int(value: Optional[int], name: str):
    if value is not None and value != int(value):
        raise ValueError(f"`{name}` must be an integer, got {value}")


def _set_attr(kwargs: Dict[str, Any], key: Optional[str], value: Optional[Any]):
    if key is not None and value is not None:
        kwargs[key] = value


def _append_line(lines: List[str], name: str, value: Optional[Any]):
    if value is not None:
        lines.append(f"  {name}: {value}")


_CACHE_KWARGS_NAMES = (
    "allocate_buffers",
    "grace_period",
    "init_grace_tokens",
    "normalize_scores",
    "range_is_prefix",
)


@dataclass
class KVCacheArgs:
    """Command line arguments for key-value cache and long context inference

    Why do we have args `allocate_buffers`, `grace_period`, `init_grace_tokens`,
    `normalize_scores`, which should really be fields in `cache_kwargs`?
    This is because `cache_kwargs` is hard to set in the CLI. We use
    :meth:`update_cache_kwargs` to update `cache_kwargs` from these.

    Args:
        name: Name of KV cache, has form `{cache_name}-{buffer_name}`. At
            present, this is the same for all layers of a model
        cache_length: Number of slots of KV cache. At present, this is the
            same for all layers of a model
        chunk_size: Long sequence batches are processed in chunks. The first
            chunk has size `cache.max_prefill_length`. Subsequent chunks are
            of size `chunk_size`
        cache_kwargs: Additional keyword args passed to KV cache constructor
        randomize_chunk_sizes: If `True`, chunk sizes are randomized, with
            mean `chunk_size`
        allocate_buffers: If `True`, KV cache buffers are allocated with
            construction. This may be on the wrong device, or with a wrong
            dtype. The default is delayed allocation with first usage
        grace_period: Only for caches with score-based policies. If positive,
            this number of last recently inserted tokens are not evicted.
        init_grace_tokens: Only for `lastrec` cache policy. KV information for
            the first `init_grace_tokens` is not evicted.
        cpu_offload: If `True`, KV cache buffers are offloaded to CPU during the
            forward pass. At the moment, this is implemented only for quantized
            KV cache buffers.
        normalize_scores: Only for H2O and q-H2O cache policies. If `True`,
            score values are normalized by the number of token positions an
            entry is in the cache already.
        range_is_prefix: Only for `smart-lastrec` cache policy. If `False`, the
            protected range per batch position need not be a prefix. In fact,
            all left-padding tokens are excluded from the protected range.
            TODO: Intuitively, `range_is_prefix=False` should work better,
            because left-padding tokens should not be attended to. Initial
            experiments did not show an advantage though. Needs to be revisited
            (maybe some of the left-pad tokens are useful, as attention sinks?).
    """

    name: str
    cache_length: int
    chunk_size: int = 16
    cache_kwargs: Optional[Dict[str, Any]] = None
    randomize_chunk_sizes: bool = False
    allocate_buffers: bool = False
    grace_period: int = 0
    init_grace_tokens: Optional[int] = None
    cpu_offload: bool = False
    normalize_scores: bool = False
    range_is_prefix: bool = True
    # Legacy (these are global args now)
    verbose: Optional[str] = None
    attention_forward_temp_size_gb: Optional[float] = None
    attention_backward_temp_size_gb: Optional[float] = None

    def __post_init__(self):
        supported_names = KVCacheFactory.supported_names()
        assert (
            self.name in supported_names
        ), f"name = {self.name} not supported, must be in {supported_names}"
        _check_positive(self.cache_length, "cache_length")
        assert self.cache_length >= 1
        if not (0 <= self.grace_period < self.cache_length):
            raise ValueError(
                f"grace_period = {self.grace_period}, must be in [0, {self.cache_length}])"
            )
        if self.init_grace_tokens is not None and not (
            0 <= self.init_grace_tokens < self.cache_length
        ):
            raise ValueError(
                f"init_grace_tokens = {self.init_grace_tokens}, must be in [0, {self.cache_length}])"
            )
        if self.cpu_offload and split_name(self.name)[1] == "default":
            raise NotImplementedError(
                "CPU offloading (--kv_cache.cpu_offload True) is currently not supported for non-quantized KV cache buffers"
            )
        # Deprecated
        if self.verbose is None:
            self.verbose = VerbosityLevels.SOME.value
        else:
            assert (
                self.verbose in VerbosityLevels
            ), f"verbose = {self.verbose} not supported, must be in {VerbosityLevels}"
            print("--kv_cache.verbose is deprecated, use --verbose instead")
        if self.attention_forward_temp_size_gb is not None:
            assert self.attention_forward_temp_size_gb > 0
            print(
                "--kv_cache.attention_forward_temp_size_gb is deprecated, use --attention_forward_temp_size_gb instead"
            )
        if self.attention_backward_temp_size_gb is not None:
            assert self.attention_backward_temp_size_gb > 0
            print(
                "--kv_cache.attention_backward_temp_size_gb is deprecated, use --attention_backward_temp_size_gb instead"
            )

    @property
    def verbosity_level(self) -> VerbosityLevels:
        return VerbosityLevels(self.verbose)

    @property
    def qname(self) -> str:
        return split_name(self.name)[1]

    def maximum_chunk_size(self) -> int:
        if not self.randomize_chunk_sizes:
            return self.chunk_size
        else:
            step = self.chunk_size // 2
            return self.chunk_size + step

    def needs_attn_weights(self) -> bool:
        return KVCacheFactory.needs_attn_weights(self.name)

    def update_cache_kwargs(self) -> "KVCacheArgs":
        """
        Copies values of args used for KV cache creation into `cache_kwargs`,
        unless the respective field is already set.

        Returns:
            New :class:`KVCacheArgs` object with `cache_kwargs` updated.

        """
        new_cache_kwargs = {name: getattr(self, name) for name in _CACHE_KWARGS_NAMES}
        if self.cache_kwargs is not None:
            new_cache_kwargs.update(self.cache_kwargs)
        elif not new_cache_kwargs:
            new_cache_kwargs = None
        return replace(self, cache_kwargs=new_cache_kwargs)


@dataclass
class GradientArgs:
    """Command line arguments for gradient computation (fine-tuning)
    Args:
        layers_per_cell: Cells for gradient computation span this many layers
            (from the bottom). GPU memory scales linearly in this number.
            Decrease if you run OOM.
        chunks_per_cell_multiplier: Each cell contains a number of chunks. The
            length of a cell is the sum of lengths of its cells. We assign
            chunks to cells so that cell lengths are close to
            `int(factor * cache_length * chunks_per_cell_multiplier)`, but not
            larger. Here, `factor = 2 * n_query_groups * head_size / n_embd`.
            If `chunks_per_cell_multiplier == 1`, this means that embeddings for
            this cell are as large as KV cache buffers. GPU memory scales
            linearly in this number.
        layercp_qname: Name of buffer type to be used for layer input
            checkpointing. See :const:`SUPPORTED_QUANTIZERS`. Defaults to
            "default" (no quantization). Quantization saves CPU space and is
            faster (less CPU-GPU transfer), but affects gradient accuracy.
        cachecp_qname: Name of buffer type to be used for KV cache
            checkpointing. See :const:`SUPPORTED_QUANTIZERS`. Defaults to
            `layercp_qname`. Quantization saves CPU space and is faster (less
            CPU-GPU transfer), but affects gradient accuracy.
        single_tokens_for_targets: If `True`, the targets part of a sequence is
            processed token per token (i.e., with chunk size 1). This is slower,
            but more realistic, mirroring how inference looks like.
        max_match_trials_pack_arg: Parameter controlling autograd saved tensors
            hook mechanism, see :class:`CellComputationAutogradHooks`.
            Arguments of :meth:`pack_hook` are matched against annotations. A
            pack argument is removed (and not packed) if it is not matched
            after this number of :meth:`pack_hook` calls. This avoids running
            up costs trying to match pack args over and over, which can be
            significant.
        layercp_pin_memory: If `True`, the CPU memory pages for layer input
            checkpoints are pinned. This can run faster, but also needs more
            real CPU memory.
        cachecp_pin_memory: If `True`, the CPU memory pages for KV cache
            checkpoints are pinned. This can run faster, but also needs more
            real CPU memory.
        async_cpu_transfer: If `True`, CPU -> GPU and GPU -> CPU transfers
            during gradient computation are run on separate CUDA streams, in
            parallel with GPU computation. Requires `layercp_pin_memory=True`
            and `cachecp_pin_memory=True`. Defaults to `False`.
        checkpoint_temp_dir: If given, we use a file-based manager for virtual
            memory for checkpoints. Different to the default swap space of the
            system, this can be on an external file system. File-based
            allocations are used only once the normal CPU RAM is has been used
            for checkpoints to some extent, see `checkpoint_frac_ram`.
        checkpoint_frac_ram: Only used if `checkpoint_temp_dir` is given.
            Whenever a new checkpoint buffer is allocated, it is either taken
            from normal CPU RAM or managed as file. The former is chosen if
            `available_cpu > max(threshold, n_bytes * 1.1)`, where `n_bytes` is
            the size of the new buffer, and
            `threshold = checkpoint_frac_ram * available_cpu_0`. Here,
            `available_cpu_0` is the amount of CPU RAM available just before
            layer input checkpoints are allocated.
            This means that `threshold` bytes of CPU RAM are protected to not
            be used for checkpoints. The smaller `checkpoint_frac_ram`, the more
            of CPU RAM can be used for checkpoints before files are used. Too
            small fractions can lead to crashes or freezing.
        debug_print_annotations: If `True`, debug logging during `backward`
            computations are written which allow to track annotations for
            `autograd` saved tensors hooks.
    """

    layers_per_cell: int = 1
    chunks_per_cell_multiplier: float = 1.0
    layercp_qname: Optional[str] = None
    cachecp_qname: Optional[str] = None
    single_tokens_for_targets: bool = False
    max_match_trials_pack_arg: Optional[int] = None
    layercp_pin_memory: bool = True
    cachecp_pin_memory: bool = True
    async_cpu_transfer: bool = False
    checkpoint_temp_dir: Optional[str] = None
    checkpoint_frac_ram: float = 0.1
    debug_print_annotations: bool = False

    def __post_init__(self):
        _check_positive(self.layers_per_cell, "layers_per_cell")
        assert self.layers_per_cell >= 1
        _check_positive(self.chunks_per_cell_multiplier, "chunks_per_cell_multiplier")
        if self.layercp_qname is None:
            self.layercp_qname = "default"
        elif self.layercp_qname not in SUPPORTED_QUANTIZERS:
            raise ValueError(
                f"layercp_qname = {self.layercp_qname} not supported, must be in {SUPPORTED_QUANTIZERS}"
            )
        if self.cachecp_qname is None:
            self.cachecp_qname = self.layercp_qname
        elif self.cachecp_qname not in SUPPORTED_QUANTIZERS:
            raise ValueError(
                f"cachecp_qname = {self.cachecp_qname} not supported, must be in {SUPPORTED_QUANTIZERS}"
            )
        if self.async_cpu_transfer and not (
            self.layercp_pin_memory and self.cachecp_pin_memory
        ):
            raise ValueError(
                "async_cpu_transfer=True requires layercp_pin_memory=True "
                "and cachecp_pin_memory=True"
            )
        _check_int(self.max_match_trials_pack_arg, "max_match_trials_pack_arg")


HAS_LEARNING_RATE = {
    "Adam": "lr",
    "AdamW": "lr",
    "Adamax": "lr",
    "Adadelta": "lr",
    "RMSprop": "lr",
    "SGD": "lr",
}

SUPPORTED_OPTIMIZERS = list(HAS_LEARNING_RATE.keys())

HAS_WEIGHT_DECAY = {
    "Adam": "weight_decay",
    "AdamW": "weight_decay",
    "Adamax": "weight_decay",
    "Adadelta": "weight_decay",
    "RMSprop": "weight_decay",
    "SGD": "weight_decay",
}

HAS_EPS = {
    "Adam": "eps",
    "AdamW": "eps",
    "Adamax": "eps",
    "Adadelta": "eps",
    "RMSprop": "eps",
}

HAS_MOMENTUM = {
    "RMSprop": "momentum",
    "SGD": "momentum",
}

HAS_DAMPENING = {
    "SGD": "dampening",
}

HAS_BETAS = {
    "Adam": "betas",
    "AdamW": "betas",
    "Adamax": "betas",
}

HAS_RHO = {
    "Adadelta": "rho",
}

HAS_ALPHA = {
    "RMSprop": "alpha",
}


@dataclass
class OptimizerArgs:
    """Command line arguments for optimizer
    Args:
        name: Name of optimizer, one of :const:`SUPPORTED_OPTIMIZERS`
        learning_rate: Base learning rate
        weight_decay: Weight decay constant
        eps: Eps constant
        momentum: Momentum constant (if supported)
        dampening: Dampening constant for momentum (if supported)
        adam_betas: `(beta1, beta2)`, only for Adam optimizers
        adadelta_rho: Rho constant (Adadelta only)
        rmspprop_alpha: Alpha constant (RMSprop only)
    """

    name: Optional[str] = None
    learning_rate: Optional[float] = None
    weight_decay: Optional[float] = None
    eps: Optional[float] = None
    momentum: Optional[float] = None
    dampening: Optional[float] = None
    adam_betas: Optional[Tuple[float, float]] = None
    adadelta_rho: Optional[float] = None
    rmspprop_alpha: Optional[float] = None

    def __post_init__(self):
        if self.name is None:
            self.name = "AdamW"  # Default optimizer
        elif self.name not in SUPPORTED_OPTIMIZERS:
            raise ValueError(
                f"name = {self.name} not supported [{SUPPORTED_OPTIMIZERS}]"
            )
        _check_positive(self.learning_rate, "learning_rate")
        _check_nonnegative(self.weight_decay, "weight_decay")
        _check_positive(self.eps, "eps")
        _check_nonnegative(self.momentum, "momentum")
        _check_nonnegative(self.dampening, "dampening")
        if self.adam_betas is not None:
            if not isinstance(self.adam_betas, tuple) or len(self.adam_betas) != 2:
                raise ValueError(
                    f"adam_betas = {self.adam_betas} must be tuple of size 2"
                )
            if any(not 0 <= x < 1 for x in self.adam_betas):
                raise ValueError(
                    f"adam_betas = {self.adam_betas}, entries must be in [0, 1)"
                )
        if self.adadelta_rho is not None and not (0 <= self.adadelta_rho <= 1):
            raise ValueError(f"adadelta_rho = {self.adadelta_rho}, must be in [0, 1]")
        _check_nonnegative(self.rmspprop_alpha, "rmspprop_alpha")

    def optimizer_kwargs(self):
        kwargs = dict()
        _set_attr(kwargs, HAS_LEARNING_RATE.get(self.name), self.learning_rate)
        _set_attr(kwargs, HAS_WEIGHT_DECAY.get(self.name), self.weight_decay)
        _set_attr(kwargs, HAS_EPS.get(self.name), self.eps)
        _set_attr(kwargs, HAS_MOMENTUM.get(self.name), self.momentum)
        _set_attr(kwargs, HAS_DAMPENING.get(self.name), self.dampening)
        _set_attr(kwargs, HAS_BETAS.get(self.name), self.adam_betas)
        _set_attr(kwargs, HAS_RHO.get(self.name), self.adadelta_rho)
        _set_attr(kwargs, HAS_ALPHA.get(self.name), self.rmspprop_alpha)
        return kwargs

    def __str__(self) -> str:
        lines = [
            "OptimizerArgs:",
            f"  name: {self.name}",
        ]
        _append_line(lines, "learning_rate", self.learning_rate)
        _append_line(lines, "weight_decay", self.weight_decay)
        _append_line(lines, "eps", self.eps)
        _append_line(lines, "momentum", self.momentum)
        _append_line(lines, "dampening", self.dampening)
        _append_line(lines, "adam_betas", self.adam_betas)
        _append_line(lines, "adadelta_rho", self.adadelta_rho)
        _append_line(lines, "rmspprop_alpha", self.rmspprop_alpha)
        return "\n".join(lines)


@dataclass
class LoRAArgs:
    """Command line arguments for LoRA fine-tuning

    The defaults here are more expensive than those in `LitGPT`. We follow
    recommendations given in

    Huang and Balestriero
    ALLoRA: Adaptive Learning Rate Mitigates LoRA Fatal Flaws
    https://arxiv.org/abs/2410.09692

    With `kind`, a number of variants of LoRA can be chosen:

    * "default": Standard LoRA as implemented in `LitGPT`.
    * "rms_norm": Modification suggested by Sebastian Raschka:
        https://github.com/rasbt/dora-from-scratch/blob/main/Using-LinearDoRA.ipynb
        He calls this DoRA, but the modification is simpler, runs faster, but
        may work less well.
    * "dora": DoRA, see :class:`keys_values.dora_utils.DoRALinear`. Note that
        `lora_dropout` is ignored for this variant

    Args:
        r: LoRA rank
        alpha: LoRA alpha
        dropout: LoRA dropout value (not if `kind == "dora"`)
        query: Whether to apply LoRA to the query weights in attention
        key: Whether to apply LoRA to the key weights in attention
        value: Whether to apply LoRA to the value weights in attention
        projection: Whether to apply LoRA to the output projection in the
            attention block.
        mlp: Whether to apply LoRA to the weights of the MLP in the attention
            block.
        head: Whether to apply LoRA to linear output weights in the head.
        kind: See above. Defaults to "default".
    """

    r: int = 16
    alpha: int = 16
    dropout: float = 0
    query: bool = True
    key: bool = True
    value: bool = True
    projection: bool = True
    mlp: bool = True
    head: bool = True
    kind: Literal["default", "rms_norm", "dora"] = "default"


@dataclass
class TrainArgs:
    """
    Modified training-related arguments in :class:`litgpt.args.TrainArgs`.

    `global_batch_size` is a legacy argument, which must be equal to the
    product of `micro_batch_size` and the number of devices, if given.

    Storing intermediate checkpoints: Normal checkpoints are stored whenever
    `state["step_count"] % train.save_interval == 0`. If
    `intermed_save_interval` is given, we also store checkpoints whenever
    `state["step_count"] % train.intermed_save_interval == 0`. The value
    should be smaller than `save_interval` and can be 1. However, we make
    sure that no more than `intermed_save_num` intermediate checkpoints are
    stored (by removing the oldest one after a new one has been written).

    Args:
        intermed_save_interval: See above
        intermed_save_num: See above
        max_grad_norm: If not `None`, we use gradient clipping (so
            `torch.nn.utils.clip_grad_norm_`) with this maximum norm.
            Defaults to 1.0.
        average_loss_per_batch: If `True`, the sum of loss values for a batch
            is normalized by the number of non-masked target tokens in that
            batch. Otherwise (`False`, the default), we average the sum of loss
            values per data case (by the number of non-masked target tokens),
            then use the uniform average over the batch.
            Defaults to `True`.
    """

    save_interval: Optional[int] = 50
    """Number of optimizer steps between saving checkpoints"""
    log_interval: int = 1
    """Number of iterations between logging calls"""
    global_batch_size: Optional[int] = None
    """Legacy argument: Do not use"""
    micro_batch_size: int = 4
    """Number of samples per data-parallel rank"""
    lr_warmup_steps: Optional[int] = None
    """Number of iterations with learning rate warmup active"""
    lr_warmup_fraction: Optional[float] = None
    """The fraction of an epoch to use for learning rate warmup"""
    epochs: Optional[int] = None
    """Number of epochs to train on"""
    # TODO: `pretrain` is the only script using `max_tokens` explicitly. replace it with epoch_size*epochs?
    max_tokens: Optional[int] = None
    """Total number of tokens to train on"""
    max_steps: Optional[int] = None
    """Limits the number of optimizer steps to run"""
    max_time: Optional[float] = None
    """Limits the number of seconds to train for"""
    max_seq_length: Optional[int] = None
    """Limits the length of samples"""
    tie_embeddings: Optional[bool] = None
    """Whether to tie the embedding weights with the language modeling head weights"""
    intermed_save_interval: Optional[int] = None
    intermed_save_num: Optional[int] = None
    max_grad_norm: Optional[float] = 1.0
    average_loss_per_batch: Optional[bool] = True

    def __post_init__(self) -> None:
        if self.lr_warmup_fraction and self.lr_warmup_steps:
            raise ValueError(
                "Can't provide both `--train.lr_warmup_fraction` and `--train.lr_warmup_steps`. Choose one."
            )
        if self.lr_warmup_fraction and not (0 <= self.lr_warmup_fraction <= 1):
            raise ValueError("`--train.lr_warmup_fraction` must be between 0 and 1.")
        if (
            self.global_batch_size is not None
            and self.global_batch_size % self.micro_batch_size != 0
        ):
            raise ValueError(
                f"global_batch_size = {self.global_batch_size}, must be multiple of micro_batch_size = {self.micro_batch_size}"
            )

        if (
            self.lr_warmup_steps
            and self.max_steps
            and (self.lr_warmup_steps >= self.max_steps)
        ):
            print(
                "`--train.lr_warmup_steps` should be less than `--train.max_steps`."
                f" Got {self.lr_warmup_steps} lr_warmup_steps and {self.max_steps} max_steps.",
            )

        if self.intermed_save_interval is not None:
            if self.intermed_save_interval <= 0:
                raise ValueError("intermed_save_interval must be positive")
            if (
                self.save_interval is not None
                and self.intermed_save_interval >= self.save_interval
            ):
                raise ValueError(
                    f"intermed_save_interval = {self.intermed_save_interval}, must be smaller than save_interval = {self.save_interval}"
                )
            if self.intermed_save_num is None or self.intermed_save_num <= 0:
                raise ValueError("intermed_save_num must be given and positive")
        elif self.intermed_save_num is not None:
            raise ValueError(
                "intermed_save_num only needed if intermed_save_interval is given"
            )
        if self.max_grad_norm is not None and self.max_grad_norm <= 0:
            raise ValueError("max_grad_norm must be positive (or `None` to disable)")

    def warmup_iters(
        self, devices: int, num_nodes: int, max_iters: int, train_dataloader
    ) -> int:
        """Number of iterations to warm up the learning rate."""
        if self.lr_warmup_fraction:
            return min(
                max_iters, math.ceil(self.lr_warmup_fraction * len(train_dataloader))
            )
        if self.lr_warmup_steps:
            return min(max_iters, self.lr_warmup_steps)
        return 0


_SAMPLE_METRIC_KWARGS_NAMES = (
    "temperature",
    "top_k",
    "top_p",
)


@dataclass
class EvalArgs(_EvalArgs):
    """
    Extends arguments in :class:`litgpt.args.EvalArgs`.

    Args:
        micro_batch_size: If given, this overrides `train.micro_batch_size`
            for evaluation
        use_sample_metric: If `True`, evaluation is done with a sample based
            metric (determined by the dataset), not with the loss used for
            training
        sample_metric_max_generated_tokens: Maximum number of tokens
            generated for sample based metric evaluation
        sample_metric_temperature: Parameter for token generation
        sample_metric_top_k: Parameter for token generation
        sample_metric_top_p: Parameter for token generation
        sample_metric_kwargs: Keyword arguments for token sampling (params
            can be "temperature", "top_k", "top_p")
        fast_generate_chunk_size: If given, we use fast single token inference
            during token generation, with the chunk size provided. See
            :class:`FastSingleTokenInference` for details.
        fast_generate_num_kv_lens: Only used if `fast_generate_chunk_size` is
            given and positive. Size of `kv_lens`, which are buffer lengths
            `<= cache_length`. Must be `>= 2`. Use this if prompts are often
            shorter than `cache_length`. This is also the maximum number of
            compiled graphs.
        fast_generate_min_kv_len: Only used if `fast_generate_chunk_size` is
            given and positive, and if `fast_generate_num_kv_lens` is given.
            Provides first value of `kv_lens`.
        fast_generate_eager_sdpa_tmp_array_limit_gb: Only used if
            `fast_generate_chunk_size` is given and positive. If given, we use
            eager SDPA in the single token inference graph, independent of the
            choice of SDPA variant being used elsewhere. The value is the maximum
            size of temporary buffers in GB. Since `q_len == 1` in these SDPA
            calls, the eager code may be as efficient as others, while being a
            lot simpler, so `torch.compile` is more streamlined.
    """

    micro_batch_size: Optional[int] = None
    use_sample_metric: bool = False
    sample_metric_max_generated_tokens: int = 128
    sample_metric_temperature: Optional[float] = None
    sample_metric_top_k: Optional[int] = None
    sample_metric_top_p: Optional[float] = None
    sample_metric_kwargs: Optional[Dict[str, Any]] = None
    fast_generate_chunk_size: Optional[int] = None
    fast_generate_num_kv_lens: Optional[int] = None
    fast_generate_min_kv_len: Optional[int] = None
    fast_generate_eager_sdpa_tmp_array_limit_gb: Optional[float] = None
    fast_generate_num_shards: Optional[int] = None

    def __post_init__(self) -> None:
        if self.micro_batch_size is not None:
            assert self.micro_batch_size > 0
        assert self.sample_metric_max_generated_tokens > 0
        assert (
            self.sample_metric_temperature is None or self.sample_metric_temperature > 0
        )
        assert self.sample_metric_top_k is None or self.sample_metric_top_k > 0
        assert self.sample_metric_top_p is None or 0 <= self.sample_metric_top_p <= 1
        if self.sample_metric_kwargs is not None:
            assert isinstance(self.sample_metric_kwargs, dict)
            assert set(self.sample_metric_kwargs.keys()).issubset(
                {"temperature", "top_k", "top_p"}
            )
        if self.fast_generate_chunk_size is not None:
            assert self.fast_generate_chunk_size > 0
        if self.fast_generate_eager_sdpa_tmp_array_limit_gb is not None:
            assert self.fast_generate_eager_sdpa_tmp_array_limit_gb > 0
        if self.fast_generate_num_kv_lens is not None:
            if self.fast_generate_num_kv_lens < 2:
                raise ValueError("eval.fast_generate_num_kv_lens must be >= 2")
        if self.fast_generate_min_kv_len is not None:
            if self.fast_generate_num_kv_lens is None:
                raise ValueError(
                    "If eval.fast_generate_min_kv_len is given, so must be "
                    "eval.fast_generate_num_kv_lens"
                )
            assert self.fast_generate_min_kv_len >= 1
        if self.fast_generate_num_shards is not None:
            if self.fast_generate_chunk_size is None:
                raise ValueError(
                    "eval.fast_generate_chunk_size must be given if "
                    "eval.fast_generate_num_shards is given"
                )
            if self.fast_generate_num_shards == 1:
                self.fast_generate_num_shards = None
            elif self.fast_generate_num_shards < 2:
                raise ValueError("eval.fast_generate_num_shards must be >= 2")

    def update_sample_metric_kwargs(self) -> "EvalArgs":
        """
        Copies values of args used for token generation into `sample_metric_kwargs`,
        unless the respective field is already set.

        Returns:
            New :class:`EvalArgs` object with `cache_kwargs` updated.

        """
        new_kwargs = {
            name: getattr(self, "sample_metric_" + name)
            for name in _SAMPLE_METRIC_KWARGS_NAMES
        }
        if self.sample_metric_kwargs is not None:
            new_kwargs.update(self.sample_metric_kwargs)
        elif not new_kwargs:
            new_kwargs = None
        return replace(self, sample_metric_kwargs=new_kwargs)


@dataclass
class SDPAArgs:
    """Command line arguments for scaled dot product attention

    Use `flex_extend_kv=True` if you encounter errors like this:
    ```
    AssertionError: expected size 32==8, stride 4194304==4194304 at dim=1
    This error most often comes from a incorrect fake (aka meta) kernel for a custom op.
    ```

    Args:
        flex_attention: Should PyTorch `flex_attention` be used? If not,
            we use PyTorch SDPA with zero-padded queries. Defaults to
            `True`.
        flex_extend_kv: If `True`, we apply `repeat_interleave` to
            `key, value` to avoid the GQA case. This may be needed to get
            around bugs in `flex_attention`.
        flex_num_q_lens: If given, this is the number of `q_len` values for
            which different graphs may be compiled. Zero-padding of the `query`
            argument is used then. If not given, each different `q_len` value
            gets its own graph (not recommended). There is no downside, because
            graphs are created only when needed.
            Defaults to 4.
        flex_num_kv_lens: If given, this is the number of `kv_len` values for
            which different graphs may be compiled. Padding of the `key` and
            `value` arguments are used then. If not given, each different
            `kv_len` value gets its own graph (not recommended). There is no
            downside, because graphs are created only when needed.
            Defaults to 4.
        reorder_sort_if_3d: For both SDPA variants, we (currently) reorder
            `key, value` tensors so that standard causal masking applies.
            If `token_positions` is inherently 3D (in that
            `token_positions[b, h, j]` depends on `b, h`), this can be done
            by sorting for each `b, h`, or in a different way (if this
            argument is `False`). In some comparisons, sorting ended up
            being faster overall.
        use_flex_for_attn_weights: If `False`, we do not use the FlexAttention
            baseline to compute SDPA with summed attention weights. This is
            slower. If `True`, the baseline is used unless a faster CUDA kernel
            is available.
        dynamo_cache_size_limit: Value for `torch._dynamo.config.cache_size_limit`.
            Defaults to 32. The built-in default 8 is too small for our purposes.
        fused_rope: If `True`, replace the eager rotary position embedding
            (`apply_rope`) with a single fused Triton kernel. Falls back to
            eager automatically when Triton is unavailable or the input shape
            is incompatible. Correctness is verified against an fp64
            reference; the fused kernel accumulates in fp32 internally and is
            typically *more* accurate than eager in bf16/fp16. Measured at
            Qwen3-4B on A100-40GB: ~2% end-to-end speedup, val_loss matches
            or improves. See `keys_values/fused_rope.py`.
        fused_rmsnorm: If `True`, patch both `keys_values.model.RMSNorm` and
            `litgpt.model.RMSNorm` so their `forward` dispatches to a fused
            Triton kernel. Falls back to the original eager forward when
            Triton is unavailable, the tensor is on CPU, or the input shape
            is unsupported. Correctness verified against an fp64 reference.
            See `keys_values/fused_rmsnorm.py`.
        fused_swiglu: If `True`, patch `LLaMAMLP.forward` (both
            `keys_values.lora` and `litgpt.model` variants) so the
            `F.silu(x_fc_1) * x_fc_2` step runs as a single fused Triton
            kernel instead of two eager kernels. Falls back to eager when
            inputs are not on CUDA or dtypes mismatch. Correctness verified
            against an fp64 reference. See `keys_values/fused_swiglu.py`.
        flashinfer_attention: If `True` and FlashInfer is available, we use
            FlashInfer SDPA if summed attention weights are required. If
            `flex_attention == False`, this kernel is also used if attention
            weights are not needed.
    """

    flex_attention: bool = True
    flex_extend_kv: bool = True
    flex_num_q_lens: Optional[int] = 4
    flex_num_kv_lens: Optional[int] = 4
    reorder_sort_if_3d: bool = True
    use_flex_for_attn_weights: bool = True
    dynamo_cache_size_limit: int = 32
    fused_rope: bool = False
    fused_rmsnorm: bool = False
    fused_swiglu: bool = False
    flashinfer_attention: bool = True

    def __post_init__(self):
        for val, name in (
            (self.flex_num_q_lens, "flex_num_q_lens"),
            (self.flex_num_kv_lens, "flex_num_kv_lens"),
        ):
            if val is not None and val <= 0:
                raise ValueError(f"sdpa.{name} must be positive")


@dataclass
class RoPEArgs:
    """Command line arguments for rotary position encoding (RoPE)

    The arguments provided here (if given) overwrite those in
    `config.rope_adjustments`.

    Args:
        yarn_variant: Variant of YaRN to be used. "none": No YaRN. "dynamic":
            Dynamic YaRN, which depends on the current maximum sequence length.
            "static": Static YaRN, where the maximum sequence length is fixed to
            its original value.
        factor: Overwrites `config.rope_adjustments["factor"]`. Must not be given
            for dynamic YaRN, where this factor is variable and depends on the
            current maximum sequence length.
        original_max_seq_len: Overwrites `config.rope_adjustments["original_max_seq_len"]`
        yarn_beta_slow: Used in dynamic and static YaRN. Note: In dynamic YaRN, this
            is called "alpha". Overwrites `config.rope_adjustments["low_freq_factor"]`.
        yarn_beta_fast: Used in dynamic and static YaRN. Note: In dynamic YaRN, this
            is called "beta". Overwrites `config.rope_adjustments["high_freq_factor"]`.
        static_yarn_truncate: Used in static YaRN. Defaults to `True`.
        static_yarn_mscale: Used in static YaRN.
        static_yarn_mscale_all_dim: Used in static YaRN.
    """

    yarn_variant: Literal["none", "dynamic", "static"] = "none"
    factor: Optional[float] = None
    original_max_seq_len: Optional[int] = None
    yarn_beta_slow: Optional[float] = None
    yarn_beta_fast: Optional[float] = None
    static_yarn_truncate: Optional[bool] = None
    static_yarn_mscale: Optional[float] = None
    static_yarn_mscale_all_dim: Optional[float] = None

    def __post_init__(self):
        from keys_values.pos_encoding import YARN_VARIANTS

        if self.yarn_variant not in YARN_VARIANTS:
            raise ValueError(
                f"rope.yarn_variant = {self.yarn_variant} not supported. Must "
                f"be one of {YARN_VARIANTS}"
            )
        for val, name in (
            (self.factor, "factor"),
            (self.original_max_seq_len, "original_max_seq_len"),
            (self.yarn_beta_slow, "yarn_beta_slow"),
            (self.yarn_beta_fast, "yarn_beta_fast"),
            (self.static_yarn_mscale, "static_yarn_mscale"),
            (self.static_yarn_mscale_all_dim, "static_yarn_mscale_all_dim"),
        ):
            if val is not None and val <= 0:
                raise ValueError(f"rope.{name} must be positive")
        if self.yarn_variant == "none":
            should_be_none = [
                (self.yarn_beta_slow, "yarn_beta_slow"),
                (self.yarn_beta_fast, "yarn_beta_fast"),
                (self.static_yarn_truncate, "static_yarn_truncate"),
                (self.static_yarn_mscale, "static_yarn_mscale"),
                (self.static_yarn_mscale_all_dim, "static_yarn_mscale_all_dim"),
            ]
        elif self.yarn_variant == "dynamic":
            should_be_none = [
                (self.factor, "factor"),
                (self.static_yarn_truncate, "static_yarn_truncate"),
                (self.static_yarn_mscale, "static_yarn_mscale"),
                (self.static_yarn_mscale_all_dim, "static_yarn_mscale_all_dim"),
            ]
        else:
            should_be_none = []
        for val, name in should_be_none:
            if val is not None:
                raise ValueError(
                    f" If rope.yarn_variant == {self.yarn_variant}, then "
                    f"rope.{name} must not be given"
                )

    def kwargs_for_factory(self) -> Dict[str, Any]:
        result: Dict[str, Any] = {"yarn_variant": self.yarn_variant}
        if self.yarn_variant == "none":
            args = [
                (self.factor, "factor"),
                (self.original_max_seq_len, "original_max_seq_len"),
            ]
        elif self.yarn_variant == "dynamic":
            args = [
                (self.original_max_seq_len, "original_max_seq_len"),
                (self.yarn_beta_slow, "alpha"),
                (self.yarn_beta_fast, "beta"),
            ]
        else:
            assert self.yarn_variant == "static"
            args = [
                (self.factor, "factor"),
                (self.original_max_seq_len, "original_max_seq_len"),
                (self.yarn_beta_slow, "beta_slow"),
                (self.yarn_beta_fast, "beta_fast"),
                (self.static_yarn_truncate, "truncate"),
                (self.static_yarn_mscale, "mscale"),
                (self.static_yarn_mscale_all_dim, "mscale_all_dim"),
            ]

        for val, name in args:
            if val is not None:
                result[name] = val
        return result
