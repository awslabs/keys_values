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
from itertools import accumulate
from typing import Optional, Any, Mapping, List, Set, Tuple

import torch

from keys_values.array_limit import TemporaryArrayLimit
from keys_values.attention import MultiHeadSelfAttention
from keys_values.attention.base import do_softcapping
from keys_values.tools.intermediates import DebugIntermediates
from keys_values.head_model import HeadModel
from keys_values.kvcache.new.driver import extract_mha
from keys_values.kvcache.new.factory import deallocate_kv_cache_buffers_of_model
from keys_values.kvcache.offloading import KVCacheOffloader
from keys_values.gpu_memory import RecordGPUMemory
from keys_values.kvcache.stack_layers import DefaultCellBlocks
from keys_values.model import GPT
from keys_values.utils import (
    randint_torch,
    VerbosityLevels,
    wrap_tqdm_if_verbose,
    bytes_for_torch_dtype,
)

HEAD_OR_INITIAL_TENSORS_MAX_BYTES = 2**31

CLOSEBY_THRESHOLD = 4

NUM_RANDOM_CHUNK_SIZE_VALUES = 5


def create_chunk_sizes(
    gpt_model: GPT,
    seq_length: int,
    chunk_size: int,
    randomize_chunk_sizes: bool,
) -> List[int]:
    """
    Creates list of chunk sizes which are compatible with the KV caches
    assigned to `gpt_model`. The following constraints need to be met:

    - The first chunk has the size of the smallest `max_prefill_length` over
      all caches
    - For every cache, its cache length must be the union of initial chunks,
      so that no cache length falls in the middle of a chunk

    If `randomize_chunk_sizes == True`, chunk sizes after the first are
    randomized. Randomization is done as follows:

    - Sample 5 different values from `U([L, R])`, where
      `L = chunk_size - chunk_size // 2`, `R =  chunk_size + chunk_size // 2`
    - Each chunk size is drawn randomly from these 5

    This is done to limit the number of different chunk sizes, which has
    advantages for `flex_attention` SDPA.

    """
    mpl = min(c.max_prefill_length for c in gpt_model.get_kv_caches())
    points_to_cover = sorted(
        list(
            set(
                cache.cache_length
                for cache in gpt_model.get_kv_caches()
                if cache.cache_length <= seq_length
            )
        )
    )
    if not points_to_cover:
        # Does not need anything special, but should still work
        if mpl >= seq_length:
            chunk_sizes = [seq_length]
        else:
            chunk_sizes = [mpl, seq_length - mpl]
    else:
        chunk_sizes = [mpl]  # First chunk (prefill)
        num_done = mpl
        step = chunk_size // 2
        min_val = max(chunk_size - step, 1)
        max_val = min(chunk_size + step, points_to_cover[0])
        if randomize_chunk_sizes:
            random_sizes = torch.randint(
                min_val,
                max_val + 1,
                (NUM_RANDOM_CHUNK_SIZE_VALUES,),
            )
        else:
            random_sizes = None
        while num_done < seq_length:
            if randomize_chunk_sizes:
                ind = randint_torch(0, NUM_RANDOM_CHUNK_SIZE_VALUES - 1)
                c_size = random_sizes[ind].item()
            else:
                c_size = chunk_size
            c_size = min(c_size, seq_length - num_done)
            next_pt = num_done + c_size
            if points_to_cover and next_pt >= points_to_cover[0] - CLOSEBY_THRESHOLD:
                c_size = points_to_cover.pop(0) - num_done
            if c_size > 0:
                chunk_sizes.append(c_size)
            num_done += c_size
    assert sum(chunk_sizes) == seq_length  # Sanity check
    _assert_chunk_sizes(
        chunk_sizes,
        gpt_model,
        chunk_size,
        randomize_chunk_sizes,
    )
    return chunk_sizes


def create_chunk_sizes_with_boundary(
    gpt_model: GPT,
    seq_length: int,
    chunk_size: int,
    randomize_chunk_sizes: bool,
    num_target_tokens: int,
) -> List[int]:
    """
    Same as :func:`create_chunk_sizes`, but there is also a chunk boundary at
    `seq_length - num_target_tokens`.

    This is not used for training. It is needed by
    :class:`LongContextInferenceModel` with `mode="inputs"` and
    `mode="targets"`, where the inputs and the targets are processed in
    separate calls, so that tokens can be generated in between (see
    :class:`keys_values.kvcache.replay_buffers.ModelForTokenGeneration`).

    """
    if not (0 < num_target_tokens < seq_length):
        raise ValueError(
            f"num_target_tokens = {num_target_tokens}, must be in "
            f"[1, {seq_length - 1}]"
        )
    boundary = seq_length - num_target_tokens
    mpl = min(c.max_prefill_length for c in gpt_model.get_kv_caches())
    points_to_cover = sorted(
        set(
            cache.cache_length
            for cache in gpt_model.get_kv_caches()
            if cache.cache_length <= seq_length
        ).union([boundary])
    )
    if mpl >= seq_length:
        chunk_sizes = [boundary, num_target_tokens]
    else:
        # The first chunk ends at the boundary if this comes before `mpl`
        fcs = mpl
        if fcs > points_to_cover[0]:
            fcs = points_to_cover.pop(0)
        chunk_sizes = [fcs]
        num_done = fcs
        step = chunk_size // 2
        min_val = max(chunk_size - step, 1)
        max_val = min(
            chunk_size + step,
            points_to_cover[0] if points_to_cover else seq_length - num_done,
        )
        if randomize_chunk_sizes:
            random_sizes = torch.randint(
                min_val,
                max_val + 1,
                (NUM_RANDOM_CHUNK_SIZE_VALUES,),
            )
        else:
            random_sizes = None
        while num_done < seq_length:
            if randomize_chunk_sizes:
                ind = randint_torch(0, NUM_RANDOM_CHUNK_SIZE_VALUES - 1)
                c_size = random_sizes[ind].item()
            else:
                c_size = chunk_size
            c_size = min(c_size, seq_length - num_done)
            next_pt = num_done + c_size
            if points_to_cover and next_pt >= points_to_cover[0] - CLOSEBY_THRESHOLD:
                c_size = points_to_cover.pop(0) - num_done
            if c_size > 0:
                chunk_sizes.append(c_size)
            num_done += c_size
    assert sum(chunk_sizes) == seq_length  # Sanity check
    _assert_chunk_sizes(
        chunk_sizes,
        gpt_model,
        chunk_size,
        randomize_chunk_sizes,
    )
    return chunk_sizes


def _assert_chunk_sizes(
    chunk_sizes: List[int],
    gpt_model: GPT,
    chunk_size: int,
    randomize_chunk_sizes: bool,
):
    cache_lengths = [cache.cache_length for cache in gpt_model.get_kv_caches()]
    min_cat_length = chunk_sizes[0]
    shape_lengths: Set[int] = set()
    for cache_length in set(cache_lengths):
        shape_lengths.add(cache_length)
        # "cat" has smaller shapes
        if min_cat_length < cache_length:
            cat_length = 0
            for c_size in chunk_sizes[1:]:
                if c_size in shape_lengths:
                    lines = [
                        "Chunk sizes give rise to KV buffer shapes conflicting with chunk shapes",
                        f"chunk_sizes:   {chunk_sizes}",
                        f"cache_lengths: {cache_lengths}",
                        "Some of your caches are too small, or your chunk size is too large. You can:",
                        f"- Increase cache lengths ({min(cache_lengths)} is too short)",
                        f"- Decrease chunk size ({chunk_size}) is too large), using --kv_cache.chunk_size",
                    ]
                    if randomize_chunk_sizes:
                        lines.append(
                            "- Do not use chunk size randomization (drop --kv_cache.randomize_chunk_sizes True)"
                        )
                    raise ValueError("\n".join(lines))
                cat_length += c_size
                if cat_length >= cache_length:
                    break
                if cat_length >= min_cat_length:
                    shape_lengths.add(cat_length)


def write_back_cache_buffers(gpt_model: GPT):
    """
    This function should be called at the end of a loop over all layers,
    to make sure all quantized KV cache buffers are written back properly.

    This is maybe overly cautious, since KV cache contents may not be
    needed anymore at the end of such a loop.

    """
    for cache in gpt_model.get_kv_caches():
        if cache is not None:
            cache.kv_buffers.write_back()


@dataclass(frozen=True)
class ChunksForCell:
    """
    Structure of grouping of chunks into a cell. :func:`get_chunks_for_cells`
    computes this from `chunks_per_cell` and `chunk_sizes`, over all cells.
    """

    input_range: Tuple[int, int]
    first_chunk_idx: int
    chunk_ranges: List[Tuple[int, int]]

    def __post_init__(self):
        assert self.chunk_ranges[0][0] == 0
        assert all(a < b for a, b in self.chunk_ranges)
        assert all(
            a == b
            for (_, a), (b, _) in zip(self.chunk_ranges[:-1], self.chunk_ranges[1:])
        )
        assert self.chunk_ranges[-1][1] == self.input_range[1] - self.input_range[0]

    @property
    def num_chunks(self) -> int:
        return len(self.chunk_ranges)


def ranges_from_sizes(sizes: List[int]) -> Tuple[List[Tuple[int, int]], List[int]]:
    numbers = [0] + list(accumulate(sizes))
    return list(zip(numbers[:-1], numbers[1:])), numbers


def get_chunks_for_cells(
    chunks_per_cell: List[int],
    chunk_sizes: List[int],
) -> List[ChunksForCell]:
    chunk_ranges, chunk_numbers = ranges_from_sizes(chunks_per_cell)
    cell_lens = [sum(chunk_sizes[start:end]) for start, end in chunk_ranges]
    input_ranges = ranges_from_sizes(cell_lens)[0]

    return [
        ChunksForCell(
            input_range=input_range,
            first_chunk_idx=first,
            chunk_ranges=ranges_from_sizes(chunk_sizes[first : (first + num)])[0],
        )
        for input_range, first, num in zip(
            input_ranges,
            chunk_numbers[:-1],
            chunks_per_cell,
        )
    ]


def get_chunk_of_targets(
    targets: torch.Tensor,
    input_pos: int,
    chunk_size: int,
    num_input_tokens: int,
) -> torch.Tensor:
    assert targets.ndim == 2
    start_output = num_input_tokens - targets.shape[1]
    end = input_pos + chunk_size
    if end > start_output:
        start_rel = max(input_pos - start_output, 0)
        end_rel = end - start_output
        targets_chunk = targets[:, start_rel:end_rel]
    else:
        targets_chunk = None
    return targets_chunk


def compute_loss_for_chunk(
    gpt_model: GPT,
    head_model: HeadModel,
    model_outputs_for_chunk: torch.Tensor,
    targets: torch.Tensor,
    num_input_tokens: int,
    input_pos: int,
    limited_logits_tensor: bool = True,
) -> torch.Tensor:
    """
    Computes loss values (one entry per batch dimension) for final layer
    output chunk `model_outputs_for_chunk`. This includes
    `gpt_model.transformer.ln_f` as well as logit softcapping (if this is
    used).

    Args:
        gpt_model: GPT model
        head_model: Head model
        model_outputs_for_chunk: See above
        targets: Target values
        num_input_tokens: Number of input tokens
        input_pos: Input position
        limited_logits_tensor: If `True`, we ensure that the size of
            intermediate logits tensors remain below
            :const:`HEAD_OR_INITIAL_TENSORS_MAX_BYTES`. Typically needed for
            inference only, when chunk sizes can be large

    Returns:
        Loss function values, one entry per batch dimension. Loss values
        are not normalized w.r.t. number of targets.

    """
    assert model_outputs_for_chunk.ndim == 3
    model_outputs_for_chunk = gpt_model.transformer.ln_f(model_outputs_for_chunk)
    config = gpt_model.config
    batch_size, chunk_size, _ = model_outputs_for_chunk.shape
    if head_model.needs_logits() and limited_logits_tensor:
        weights_dtype = gpt_model.transformer.wte.weight.dtype
        bytes_per_token = (
            batch_size * config.padded_vocab_size * bytes_for_torch_dtype(weights_dtype)
        )
        max_chunk_size = max(HEAD_OR_INITIAL_TENSORS_MAX_BYTES // bytes_per_token, 1)
    else:
        # Process chunk in one piece
        max_chunk_size = chunk_size
    loss_all = 0.0
    for off in range(0, chunk_size, max_chunk_size):
        len = min(off + max_chunk_size, chunk_size) - off
        x = model_outputs_for_chunk[:, off : (off + len), :]
        if head_model.needs_logits():
            x = do_softcapping(
                gpt_model.lm_head(x),
                thresh=config.final_logit_softcapping,
            )
        loss_all = (
            _compute_loss_for_chunk_final(
                head_model=head_model,
                model_outputs_for_chunk=x,
                targets=targets,
                num_input_tokens=num_input_tokens,
                input_pos=input_pos + off,
            )
            + loss_all
        )
    return loss_all


def _compute_loss_for_chunk_final(
    head_model: HeadModel,
    model_outputs_for_chunk: torch.Tensor,
    targets: torch.Tensor,
    num_input_tokens: int,
    input_pos: int,
) -> torch.Tensor:
    targets_chunk = get_chunk_of_targets(
        targets=targets,
        input_pos=input_pos,
        chunk_size=model_outputs_for_chunk.shape[1],
        num_input_tokens=num_input_tokens,
    )
    if targets_chunk is not None:
        targets_chunk = targets_chunk.to(device=model_outputs_for_chunk.device)
    return head_model(
        model_outputs=model_outputs_for_chunk,
        targets=targets_chunk,
        input_pos=input_pos,
    )


def oom_exception_action(
    ex: RuntimeError,
    tmp_array_limit_gb: TemporaryArrayLimit,
    print_message: bool = True,
):
    if "out of memory" in str(ex):
        if print_message:
            print("\nCaught out of memory error. Original message:\n" + str(ex))
        old_limit = tmp_array_limit_gb()
        ret_stat = tmp_array_limit_gb.reduce()
        if ret_stat is not None:
            # Cannot reduce any further
            print(ret_stat)
            raise ex
        else:
            if print_message:
                lines = [f"Reducing '{tmp_array_limit_gb.name}' limit:"]
            else:
                lines = [
                    "",
                    f"Caught out of memory error. Reducing '{tmp_array_limit_gb.name}' limit:",
                ]
            lines.extend(
                [
                    f"Old value: {old_limit:.3f}",
                    f"New value: {tmp_array_limit_gb():.3f}",
                ]
            )
            print("\n".join(lines))
    else:
        raise ex


class GPTAndHeadModel(torch.nn.Module):
    def __init__(
        self,
        gpt_model: GPT,
        head_model: Optional[HeadModel],
    ):
        super().__init__()
        self.gpt_model = gpt_model
        self.head_model = head_model

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: Optional[torch.Tensor],
        scale_factor: float = 1.0,
        **kwargs,
    ) -> torch.Tensor:
        raise NotImplementedError()

    def load_state_dict(
        self,
        state_dict: Mapping[str, Any],
        strict: bool = True,
        assign: bool = False,
    ):
        self.gpt_model.load_state_dict(
            state_dict["gpt_model"],
            strict=strict,
            assign=assign,
        )
        self.head_model.load_state_dict(
            state_dict["head_model"],
            strict=strict,
            assign=assign,
        )


class LongContextInferenceModel(GPTAndHeadModel):
    """
    Wraps a `GPT` and `HeadModel` model (latter optional), provides inference
    computation for long contexts. For the moment, this means that a sequence
    batch is processed, so that an evaluation score can be computed (if
    `head_model` is presented), or new tokens can be generated (no
    `head_model`).

    The GPT model `model` must have KV caches assigned to every layer. The
    caches can have different `cache_length`, but must be of the same type.
    If there is no `head_model`, then constructing these KV caches by
    processing a given batch of prompts is the main purpose of this class.

    All memory required here is allocated anew for every :meth:`forward` call,
    depending on the sequence length.

    Chunk and cell sizes:

    A long batch of sequences is split into chunks. We then process each
    chunk with a forward pass, updating KV caches. Chunk sizes are determined
    anew for each call of :meth:`forward`. The batched sequences have length
    `seq_length`, each KV cache has its own `cache_length`, `max_prefill_length`.
    The first chunk's length is the minimum over these `max_prefill_length`.
    Subsequent chunk lengths are chosen such that:

    * They have length at most `chunk_size` if `randomize_chunk_sizes == False`.
        If `randomize_chunk_sizes == True`, chunk sizes are randomized around
        the value `chunk_size`.
    * The `cache_length` values of all KV caches lie at chunk boundaries.
        We make sure that for all caches, if a chunk fills up a cache, it
        ends at `cache_length`. This simplifies cache management.

    Example: Say all caches have the same `cache_length`, but at least one of
    them is :class:`H2OKVCache`. Then,
    `max_prefill_length == cache_length - 1` for technical reasons. This means
    the first chunk has length `cache_length - 1`, the second has length 1,
    and if `randomize_chunk_sizes == False`, all subsequent chunks have length
    `chunk_size`, except possibly the last one.

    Also, chunks are grouped into cells. This is done so that the sum of
    chunk sizes in each cell is approximately equal to `cache_length`.
    This determines the loop structure in :meth:`forward`. The outermost loop
    is over cells. Then, we loop over layers. The innermost loop is over
    chunks within a cell. Why?

    * Why not outer over chunks, inner over layers? Most KV caches use
        quantization. When switching between model layers, the full cache
        content needs to be de-quantized. Doing this for every chunk is too
        costly. During the innermost loop over chunks within a cell, we
        only modify de-quantized buffers, writing them back only when
        switching layers.
    * Why not outer over layers, inner over chunks? This would require to
        maintain tensors of shape `(batch_size, sequence_length, n_embd)`,
        which is not tractable.

    The cell grouping is a compromise. Tensors of shape
    `(batch_size, cache_length, n_embd)` are tractable, and de-quantization
    is not needed too often.

    The same cell grouping is used in gradient computations as well, see
    :class:`LongContextGradientModel`.

    """

    def __init__(
        self,
        gpt_model: GPT,
        head_model: Optional[HeadModel],
        chunk_size: int = 16,
        randomize_chunk_sizes: bool = False,
        chunks_per_cell_multiplier: float = 1.0,
        verbose: VerbosityLevels = VerbosityLevels.SOME,
        tmp_array_limit_gb: Optional[TemporaryArrayLimit] = None,
        oom_error_recovery: bool = False,
        cache_offloader: Optional[KVCacheOffloader] = None,
        set_max_seq_length: bool = True,
        debug_single_cell_per_row: bool = False,
        debug_intermediates: Optional[DebugIntermediates] = None,
        debug_no_deallocate_buffers: bool = False,
    ):
        """
        If `tmp_array_limit_gb` is given, it maintains a limit on temporary
        device memory used in forward computations. Objects such as KV caches
        in `gpt_model` must keep a reference. If `oom_error_recovery == True`,
        we catch out of memory exceptions during forward computations, reduce
        the limit and try again.

        Args:
            gpt_model: GPT model to train on sequence data. All layers must have
                KV caches assigned, and these must not be dense. For now, all
                caches must have the same `cache_length`.
            head_model: Head model and loss function. Optional. If not given,
                :meth:`forward` does not return a loss value.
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
            verbose: Verbosity level, defaults to ``VerbosityLevels.SOME``.
                For ``VerbosityLevels.ALL``, we print deep diagnostic
                information
            tmp_array_limit_gb: See above.
            oom_error_recovery: See above. If `True`, `tmp_array_limit_gb` must
                be given.
            cache_offloader: If CPU offloading of KV cache buffers is used,
                this must be supplied. It maintains the quantization states on
                the CPU.
            set_max_seq_length: If `True`, we set `gpt_model.max_seq_length` to
                the length of `input_ids` with each call of :meth:`forward`
                for which `targets is not None`. The value is passed through
                to position encoding. If `False`, this is not done, and
                position encoding is not adjusted to the length of each input
                batch. If :meth:`forward` is called with `targets=None`, then
                `gpt_model.max_seq_length` is not changed in any case.
            debug_single_cell_per_row: Internal option, used for unit testing.
            debug_intermediates: For debugging/testing. Intermediates of
                forward computation are stored.
            debug_no_deallocate_buffers: For debugging/testing. KV cache
                buffers are not deallocated at the end of :meth:`forward`.

        """
        super().__init__(gpt_model, head_model)
        self._check_args(gpt_model, chunk_size, tmp_array_limit_gb, oom_error_recovery)
        self.config = gpt_model.config
        self.chunk_size = chunk_size
        self.randomize_chunk_sizes = randomize_chunk_sizes
        if chunks_per_cell_multiplier < 0.1:
            raise ValueError(
                f"chunks_per_cell_multiplier = {chunks_per_cell_multiplier}, must be >=0.1"
            )
        self.chunks_per_cell_multiplier = chunks_per_cell_multiplier
        # Becomes an option in subclass for gradient computation:
        self.single_tokens_for_targets = False
        self.verbose = verbose
        self._debug_single_cell_per_row = debug_single_cell_per_row
        cache_params = self.gpt_model.get_kv_cache_params(0)
        self._max_batch_size = cache_params.max_batch_size
        # Set max_prefill_length as minimum over all caches
        self._max_prefill_length = min(
            c.max_prefill_length for c in gpt_model.get_kv_caches()
        )
        self.chunk_sizes = None
        self.chunks_per_cell = None
        self.batch_size = None
        self._tmp_array_limit_gb = tmp_array_limit_gb
        self._oom_error_recovery = oom_error_recovery
        self.cache_offloader = cache_offloader
        self._set_max_seq_length = set_max_seq_length
        self._record_gpu_memory_snapshots = None
        self._record_gpu_memory_kind = None
        self.debug_intermediates = debug_intermediates
        self._debug_no_deallocate_buffers = debug_no_deallocate_buffers

    @staticmethod
    def _check_args(
        gpt_model: GPT,
        chunk_size: int,
        tmp_array_limit_gb: Optional[TemporaryArrayLimit],
        oom_error_recovery: bool,
    ):
        if chunk_size < 1:
            raise ValueError(f"chunk_size = {chunk_size}, must be >= 1")
        if oom_error_recovery and tmp_array_limit_gb is None:
            raise ValueError(
                "tmp_array_limit_gb is required if oom_error_recovery=True"
            )
        if tmp_array_limit_gb is not None:
            mha = gpt_model.mha
            if mha.tmp_array_limit_gb is None:
                mha.set_tmp_array_limit_gb(tmp_array_limit_gb)
            elif not (mha.tmp_array_limit_gb is tmp_array_limit_gb):
                raise ValueError(
                    "tmp_array_limit_gb and gpt_model.mha.tmp_array_limit_gb must be the same object"
                )

        for block_idx, kv_cache in enumerate(gpt_model.get_kv_caches()):
            prefix = f"Block {block_idx} of model: "
            if kv_cache is None:
                raise ValueError(
                    prefix + "No KV cache assigned. Use 'model.assign_kv_caches'"
                )
            mha = extract_mha(kv_cache)
            if tmp_array_limit_gb is not None and mha is not None:
                if mha.tmp_array_limit_gb is None:
                    mha.set_tmp_array_limit_gb(tmp_array_limit_gb)
                elif not (mha.tmp_array_limit_gb is tmp_array_limit_gb):
                    raise ValueError(
                        prefix
                        + "tmp_array_limit_gb and block.attn.kv_cache.mha.tmp_array_limit_gb must be the same object"
                    )

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: Optional[torch.Tensor],
        scale_factor: float = 1.0,
        mode: str = "both",
        **kwargs,
    ) -> torch.Tensor:
        """
        Different to `GPT.forward`, this is processing a batch of full
        sequences. Depending on whether `targets` are provided or not, and
        on `mode`, this method does different things:

        * `mode == "both"`, `targets` given: Reset KV caches, then process
            `input_ids`, compute loss function given by `head_model` (must be
            given). The loss value is returned. The KV caches are reset, their
            buffers are deallocated.
        * `mode == "both"`, `targets` not given: Reset KV caches, then process
            `input_ids`. Return logits for the final token position being
            processed. The KV caches are not reset, as the model is to be used
            for token generations.
        * `mode == "inputs"`, `targets` given: Reset KV caches, then process
            `input_ids[:, :-num_output_tokens]`, where
            `num_output_tokens = targets.shape[1]`. Return logits for the final
            token position being processed. The KV caches are not reset, as the
            model is to be used for token generations. Generated tokens are
            then compared with `targets` in a sample-based metric.
        * `mode == "targets"`, `targets` given: Do not reset KV caches, as they
            have been computed before, by a call with `mode = "inputs"`.
            Process `input_ids[:, -num_output_tokens:]`, compute loss
            function given by `head_model` (must be given). The loss value is
            returned. The KV caches are reset, their buffers are deallocated.

        See :class:`keys_values.kvcache.replay_buffers.ModelForTokenGeneration`
        for how to evaluate sample-based metric(s) and loss function.

        Some luss functions are defined over target tokens. For these:
        If `average_loss_per_batch == False`, each loss value
        `l[b]` is normalized by the number `nz[b]` of (not ignored)
        target tokens: `l[b] = s[b] / nz[b]`, if `s[b]` is the sum of loss
        values over target tokens.
        If `average_loss_per_batch == True`, we normalize loss values by the
        number of (not ignored) target tokens in the whole batch:
        `l[b] = s[b] * B / sum(nz[b])`, where `B` is the batch size.

        Args:
            input_ids: Batch of full input token sequences
            targets: Targets, these are right-aligned with `input_ids`. Only
                if `head_model` is given. If `head_model` is given and
                `targets=None`, we return logits as well
            scale_factor: Loss is multiplied by this factor. Defaults to 1.
            mode: Mode for computation, see above. Defaults to "both".
            average_loss_per_batch: See above. Defaults to `False`.

        Returns:
            Loss values, shape `(batch_size,)`. If `targets` are not given, or
            `mode == "inputs"`, we return the logits for the final token
            position, shape `(batch_size, 1, config.padded_vocab_size)`.

        """
        if self.head_model is None and targets is not None:
            print("targets given, but head_model is not: targets are ignored")
            targets = None
        if not isinstance(self.gpt_model.mha, MultiHeadSelfAttention):
            raise ValueError(
                f"type(self.gpt_model.mha) = {type(self.gpt_model.mha)}, must be MultiHeadSelfAttention"
            )
        device = self.gpt_model.transformer.wte.weight.device
        input_ids = input_ids.to(device)
        if targets is not None:
            targets = targets.to(device)
        if mode not in ("both", "inputs", "targets"):
            raise ValueError(
                f"mode = {mode}, must be one of ['both', 'inputs', 'targets']"
            )
        if mode != "both" and targets is None:
            raise ValueError(f"mode = {mode}: targets must be given")
        # `inputs_targets_boundary` in `kwargs` is only for unit testing
        self._init_members_from_tokens(
            input_ids,
            targets,
            inputs_targets_boundary=(
                kwargs.get("inputs_targets_boundary", False) or mode != "both"
            ),
        )
        if mode != "targets":
            self.gpt_model.reset()
        return self._forward_only(
            input_ids,
            targets,
            scale_factor,
            average_loss_per_batch=kwargs.get("average_loss_per_batch", False),
            mode=mode,
        )

    def set_record_gpu_memory(
        self,
        record_gpu_memory_snapshots: Optional[RecordGPUMemory],
        record_gpu_memory_kind: int,
    ):
        self._record_gpu_memory_snapshots = record_gpu_memory_snapshots
        self._record_gpu_memory_kind = record_gpu_memory_kind

    def clear(self):
        """
        Resets members created in `_init_members_from_tokens` to `None`.

        """
        self.chunk_sizes = None
        self.chunks_per_cell = None
        self.batch_size = None
        self._record_gpu_memory_snapshots = None
        self._record_gpu_memory_kind = None

    def _init_members_from_tokens(
        self,
        input_ids: torch.Tensor,
        targets: Optional[torch.Tensor],
        inputs_targets_boundary: bool = False,
    ):
        """
        Initialize members required for processing the current batch.

        """
        # Checks
        if input_ids.ndim != 2:
            raise ValueError(f"input_ids.shape = {input_ids.shape}, must be 2D")
        batch_size, seq_length = input_ids.shape
        if not (1 <= batch_size <= self._max_batch_size):
            raise ValueError(
                f"input_ids.batch_size = {batch_size}, must be in [1, {self._max_batch_size}]"
            )
        self.batch_size = batch_size
        if seq_length > self.config.block_size:
            print(
                f"\nSequence length {seq_length} > {self.config.block_size} = "
                "config.block_size. Adjusting the latter"
            )
            self.config = replace(self.config, block_size=seq_length)
            self.gpt_model.config = self.config

        if targets is not None:
            if targets.ndim != 2:
                raise ValueError(f"targets.shape = {targets.shape}: Must be 2D")
            num_output_tokens = targets.shape[-1]
            if self.batch_size != targets.shape[0] or not (
                1 <= num_output_tokens <= seq_length
            ):
                raise ValueError(
                    f"targets.shape = {targets.shape}: Not compatible with batch_size = {self.batch_size} or num_input_tokens = {seq_length}"
                )
            if self._set_max_seq_length:
                # Adjust maximum sequence length, which may affect the position
                # encoding
                self.gpt_model.set_max_seq_length(seq_length)
        else:
            num_output_tokens = 0
        # Select chunk sizes and chunks per cell
        self._select_chunks_and_cells(
            num_output_tokens,
            seq_length,
            inputs_targets_boundary=inputs_targets_boundary,
        )

    def _num_target_chunks(self, num_output_tokens: int) -> int:
        if num_output_tokens <= 0:
            return 0
        count = 0
        covered = 0
        for cs in reversed(self.chunk_sizes):
            count += 1
            covered += cs
            if covered == num_output_tokens:
                return count
            if covered > num_output_tokens:
                break
        raise ValueError("No chunk boundary at the start of targets")

    def _select_chunks_and_cells(
        self,
        num_output_tokens: int,
        seq_length: int,
        inputs_targets_boundary: bool = False,
    ):
        # Select chunk sizes
        if self.single_tokens_for_targets:
            seq_length -= num_output_tokens
        kwargs = dict(
            gpt_model=self.gpt_model,
            seq_length=seq_length,
            chunk_size=self.chunk_size,
            randomize_chunk_sizes=self.randomize_chunk_sizes,
        )
        if (
            inputs_targets_boundary
            and not self.single_tokens_for_targets
            and num_output_tokens > 0
        ):
            chunk_sizes = create_chunk_sizes_with_boundary(
                **kwargs, num_target_tokens=num_output_tokens
            )
        else:
            chunk_sizes = create_chunk_sizes(**kwargs)
        assert all(
            x > 0 for x in chunk_sizes
        ), f"chunk_sizes = {chunk_sizes}, must all be positive"
        if self.single_tokens_for_targets:
            chunk_sizes += [1] * num_output_tokens
        self.chunk_sizes = chunk_sizes
        # Select chunks per cell. If `chunks_per_cell_multiplier == 1`, the
        # maximum chunk length is chosen so that the size of embeddings of
        # this length are equal to the maximum cache buffer size,
        num_target_chunks = (
            self._num_target_chunks(num_output_tokens) if inputs_targets_boundary else 0
        )
        if self._debug_single_cell_per_row:
            if inputs_targets_boundary:
                chunks_per_cell = [
                    len(chunk_sizes) - num_target_chunks,
                    num_target_chunks,
                ]
            else:
                chunks_per_cell = [len(chunk_sizes)]
        else:
            factor = (
                2
                * self.config.n_query_groups
                * self.config.head_size
                / self.config.n_embd
            )
            max_cache_length = max(
                cache.cache_length for cache in self.gpt_model.get_kv_caches()
            )
            max_cell_length = int(
                factor * max_cache_length * self.chunks_per_cell_multiplier
            )
            # Round up or down to the closest multiple of `chunk_size`
            max_cell_length = self.chunk_size * round(max_cell_length / self.chunk_size)
            chunks_per_cell = []
            if inputs_targets_boundary:
                n_input_chunks = len(chunk_sizes) - num_target_chunks
                parts = (chunk_sizes[:n_input_chunks], chunk_sizes[n_input_chunks:])
            else:
                parts = (chunk_sizes,)
            for part in parts:
                cell_length = 0
                num_chunks = 0
                for c_size in part:
                    new_length = cell_length + c_size
                    if new_length > max_cell_length and num_chunks > 0:
                        chunks_per_cell.append(num_chunks)
                        cell_length = c_size
                        num_chunks = 1
                    else:
                        cell_length = new_length
                        num_chunks += 1
                chunks_per_cell.append(num_chunks)
            assert sum(chunks_per_cell) == len(chunk_sizes)
        self.chunks_per_cell = chunks_per_cell

    def _checkpoint_layer_input(
        self,
        x: torch.Tensor,
        layer_idx: int,
    ):
        """
        Implemented in subclasses which need layer input checkpointing.

        Args:
            x: Inputs to layer `layer_idx`. If inputs are processed in chunks,
                the corresponding `input_pos` for layer must be tracked.
            layer_idx: See above

        """
        pass

    def _do_checkpoint_layer_input(self) -> bool:
        """
        Returns:
            `True` if :meth:`_checkpoint_layer_input` transfers memory
            from GPU to CPU

        """
        return False

    def _checkpoint_layer_input_sync(
        self,
        layer_idx: int,
    ):
        """
        Callback used together with :meth:`_checkpoint_layer_input`. While the
        latter is called before the input (all chunks of the current cell) is
        processed for layer `layer_idx`, this method is called after this
        processing. Can be used to synchronize streams which have been running
        in parallel.

        Args:
            layer_idx: Index of layer which has just been processed

        """
        pass

    def _forward_internal(
        self,
        input_ids: torch.Tensor,
        targets: Optional[torch.Tensor],
        scale_factor: float,
        average_loss_per_batch: bool,
    ) -> torch.Tensor:
        """
        Wrapper around :meth:`_forward_internal_no_check`. If
        `tmp_array_limit_gb` is set, we catch out of memory errors,
        reduce the limit value and try again. Done only a limited
        number of times, see :class:`TemporaryArrayLimit`.

        """
        if not self._oom_error_recovery:
            return self._forward_internal_no_check(
                input_ids,
                targets,
                scale_factor,
                average_loss_per_batch,
            )
        else:
            result = None
            retry_count = 0
            while result is None:
                try:
                    result = self._forward_internal_no_check(
                        input_ids,
                        targets,
                        scale_factor,
                        average_loss_per_batch,
                    )
                except RuntimeError as ex:
                    oom_exception_action(ex, self._tmp_array_limit_gb)
                    result = None
                    deallocate_kv_cache_buffers_of_model(self.gpt_model)
                    torch.cuda.empty_cache()
                    retry_count += 1
                    if self._record_gpu_memory_kind in (1, 3) and retry_count == 2:
                        self._record_gpu_memory_snapshots.store_current_snapshot()
                        self._record_gpu_memory_snapshots.stop_recording()

            return result

    def _forward_internal_no_check(
        self,
        input_ids: torch.Tensor,
        targets: Optional[torch.Tensor],
        scale_factor: float,
        average_loss_per_batch: bool,
    ) -> torch.Tensor:
        """
        We run a nested loop with 3 levels. Over cells, then over layers, then
        over chunks per cell. This is to speed up KV caches with quantization:
        encoding and decoding only happens in the loop over layers, not in the
        innermost loop over chunks.

        """
        compute_loss = targets is not None
        assert not compute_loss or self.head_model is not None
        loss_full = 0.0
        num_input_tokens = input_ids.shape[-1]
        if compute_loss:
            num_target_entries = self.head_model.num_target_entries(targets)
            if num_target_entries is not None:
                num_target_entries = num_target_entries.to(dtype=torch.float32)
                if average_loss_per_batch:
                    num_target_entries = num_target_entries.mean()
        else:
            num_target_entries = None
        logits_final_position = None  # Only if no loss is computed
        # Need grouping of chunks into cells, for outermost loop
        chunks_for_cells = get_chunks_for_cells(
            self.chunks_per_cell,
            self.chunk_sizes,
        )
        if self.debug_intermediates is not None:
            self.debug_intermediates.clear()  # Reset

        # Need each layer separately
        model_blocks = [
            DefaultCellBlocks(
                model=self.gpt_model,
                first_layer_idx=idx,
                num_layers=1,
            )
            for idx in range(self.config.n_layer)
        ]
        wte = self.gpt_model.transformer.wte
        alpha = self.config.n_embd**0.5
        with torch.no_grad():
            # Outermost loop over cells (group of chunks)
            for chunks_for_cell in wrap_tqdm_if_verbose(
                chunks_for_cells, verbose=self.verbose
            ):
                start, end = chunks_for_cell.input_range
                is_final_cell = end == chunks_for_cells[-1].input_range[1]
                # Input embeddings
                embeddings = wte(input_ids[:, start:end])
                if self.config.scale_embeddings:
                    embeddings = embeddings * alpha
                if self.debug_intermediates is not None:
                    self.debug_intermediates.store_wte(embeddings, start, end)

                # Loop over layers
                for block_idx, block in enumerate(model_blocks):
                    is_final_layer = block_idx == self.config.n_layer - 1
                    # Layer input checkpointing
                    self._checkpoint_layer_input(
                        x=embeddings.detach(),
                        layer_idx=block_idx,
                    )
                    if self.gpt_model.start_of_layer_hook is not None:
                        self.gpt_model.start_of_layer_hook(
                            embeddings.detach(),
                            block_idx,
                        )
                    new_embed_parts = []
                    # Innermost loop over chunks per cell
                    for rel_start, rel_end in chunks_for_cell.chunk_ranges:
                        is_final_chunk = (
                            is_final_cell
                            and rel_end == chunks_for_cell.chunk_ranges[-1][1]
                        )
                        if self.debug_intermediates is not None:

                            def callback(
                                value: torch.Tensor,
                                postfix: Optional[str] = None,
                            ):
                                self.debug_intermediates.store_block(
                                    value,
                                    block_idx,
                                    start,
                                    end,
                                    rel_start,
                                    rel_end,
                                    postfix,
                                )

                        else:
                            callback = None
                        ch_size = rel_end - rel_start
                        x = embeddings[:, rel_start:rel_end, :]
                        abs_start = start + rel_start
                        idx = input_ids[:, abs_start : (abs_start + ch_size)]
                        y = block.forward(
                            x=x,
                            idx=idx,
                            debug_intermediates=callback,
                        )
                        if self.debug_intermediates is not None:
                            callback(value=y)
                        new_embed_parts.append(y)
                        if not compute_loss and is_final_chunk and is_final_layer:
                            # We need the final layer output for the last chunk
                            logits_final_position = y[:, -1:, :].detach()
                    # Callback which may deal with stream synchronization.
                    # Must be called before `del embeddings`, since the
                    # checkpoint copy may still read from `embeddings`.
                    self._checkpoint_layer_input_sync(block_idx)
                    del embeddings
                    embeddings = torch.cat(new_embed_parts, dim=1)
                    assert embeddings.shape[1] == end - start, (
                        embeddings.shape,
                        start,
                        end,
                    )

                # Layer input checkpointing
                self._checkpoint_layer_input(
                    x=embeddings.detach(),
                    layer_idx=self.config.n_layer,
                )
                if self.gpt_model.start_of_layer_hook is not None:
                    self.gpt_model.start_of_layer_hook(
                        embeddings.detach(),
                        self.config.n_layer,
                    )

                if compute_loss:
                    # Head model. The final layer norm `ln_f` is applied
                    # here, just before the head (as in `GPT.forward`),
                    # whereas layer input checkpoints store pre-norm outputs
                    input_pos = start
                    for rel_start, rel_end in chunks_for_cell.chunk_ranges:
                        loss_part = compute_loss_for_chunk(
                            gpt_model=self.gpt_model,
                            head_model=self.head_model,
                            model_outputs_for_chunk=embeddings[:, rel_start:rel_end, :],
                            targets=targets,
                            num_input_tokens=num_input_tokens,
                            input_pos=input_pos,
                            limited_logits_tensor=True,
                        )
                        loss_full = loss_part + loss_full
                        input_pos += rel_end - rel_start
                        if self.debug_intermediates is not None:
                            self.debug_intermediates.store_loss(
                                loss_part,
                                start,
                                end,
                                rel_start,
                                rel_end,
                            )
                else:
                    # `logits_final_position` has final layer outputs for last
                    # position. Map to logits, as in `GPT.forward`
                    if logits_final_position is not None:
                        logits_final_position = do_softcapping(
                            self.gpt_model.lm_head(
                                self.gpt_model.transformer.ln_f(logits_final_position)
                            ),
                            thresh=self.config.final_logit_softcapping,
                        )
                self._checkpoint_layer_input_sync(self.config.n_layer)

        if compute_loss:
            if num_target_entries is not None:
                _scale = scale_factor / num_target_entries.to(device=loss_full.device)
            else:
                _scale = scale_factor
            dtype = loss_full.dtype
            loss_full = (loss_full * _scale).to(dtype=dtype)
        write_back_cache_buffers(self.gpt_model)  # Just to be safe
        if self.cache_offloader is not None:
            self.cache_offloader.flush()
        if not (targets is None or self._debug_no_deallocate_buffers):
            if self.verbose is not VerbosityLevels.NONE:
                print("\nDeallocate KV cache buffers")
            deallocate_kv_cache_buffers_of_model(self.gpt_model)
        return loss_full if compute_loss else logits_final_position

    def _forward_only(
        self,
        input_ids: torch.Tensor,
        targets: Optional[torch.Tensor],
        scale_factor: float,
        average_loss_per_batch: bool,
        mode: str = "both",
    ) -> torch.Tensor:
        # Ensure that all KV caches do not record replay logs
        for cache in self.gpt_model.get_kv_caches():
            if hasattr(cache, "switch_replay_logging"):
                cache.switch_replay_logging(False)
        if self.verbose is not VerbosityLevels.NONE:
            print(
                f"\nForward pass over {len(self.chunk_sizes)} chunks, grouped into {len(self.chunks_per_cell)} cells (inference mode)"
            )
        original_chunks = self.chunk_sizes
        original_cells = self.chunks_per_cell
        if mode != "both":
            n_target_chunks = self._num_target_chunks(targets.shape[-1])
            n_input_chunks = len(original_chunks) - n_target_chunks
            target_cells = 0
            chunks_covered = 0
            for count in reversed(original_cells):
                chunks_covered += count
                target_cells += 1
                if chunks_covered >= n_target_chunks:
                    break
            if chunks_covered != n_target_chunks:
                raise ValueError("Target cells are not aligned with chunk boundary")
            if mode == "inputs":
                self.chunk_sizes = original_chunks[:n_input_chunks]
                self.chunks_per_cell = original_cells[:-target_cells]
                input_ids = input_ids[:, : -targets.shape[-1]]
                targets = None
            else:
                self.chunk_sizes = original_chunks[n_input_chunks:]
                self.chunks_per_cell = original_cells[-target_cells:]
                input_ids = input_ids[:, -targets.shape[-1] :]
        try:
            result = self._forward_internal(
                input_ids,
                targets,
                scale_factor,
                average_loss_per_batch,
            )
            if not (targets is None or self._debug_no_deallocate_buffers):
                self.clear()
            return result
        finally:
            if mode != "both":
                self.chunk_sizes = original_chunks
                self.chunks_per_cell = original_cells
