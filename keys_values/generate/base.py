# Original Copyright Lightning AI. Licensed under the Apache License 2.0, see LICENSE file.
# Modification Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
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

from typing import Any, Dict, Iterator, List, Optional, Tuple, Union

import torch
import torch._dynamo.config
import torch._inductor.config

from litgpt.generate.base import sample

from keys_values.constants import DEFAULT_IGNORE_INDEX
from keys_values.generate.single_token import (
    SingleTokenLongContextInference,
    DefaultSingleTokenInference,
)
from keys_values.long_context import LongContextInferenceModel
from keys_values.kvcache.factory import deallocate_kv_cache_buffers_of_model
from keys_values.model import GPT
from keys_values.tools.simple_timer import SimpleTimer


def _single_token_logits(
    model_or_inference: Union[GPT, SingleTokenLongContextInference],
    x: torch.Tensor,
) -> torch.Tensor:
    if isinstance(model_or_inference, GPT):
        return model_or_inference.model(x)
    else:
        return model_or_inference.inference_for_token(x)


def next_token(
    model_or_inference: Union[GPT, SingleTokenLongContextInference],
    x: torch.Tensor,
    **sample_kwargs: Dict[str, Any],
) -> torch.Tensor:
    logits = _single_token_logits(model_or_inference, x)
    _next = sample(logits, **sample_kwargs).to(dtype=torch.int64)
    return _next


def batched_sample(
    logits_stack: torch.Tensor,
    kwargs: Union[dict, list[dict]],
) -> torch.Tensor:
    # Unbind the logits stack into a list of logits.
    print(f"logits_stack {logits_stack.device}")  # DEBUG
    logits = [logits_stack] if logits_stack.ndim == 1 else logits_stack.unbind(0)
    logits = [l.unsqueeze(0) for l in logits]
    _kwargs = kwargs if isinstance(kwargs, list) else [kwargs] * len(logits)
    assert len(logits) == len(_kwargs), "logits and kwargs must have the same length."
    return torch.stack(
        [
            sample(l, **sample_args).to(dtype=torch.int64)
            for sample_args, l in zip(_kwargs, logits)
        ],
        dim=0,
    )


def batched_next_token(
    model_or_inference: Union[GPT, SingleTokenLongContextInference],
    x: torch.Tensor,
    kwargs: Union[dict, list[dict]],
) -> torch.Tensor:
    """

    Args:
        gpt_model: GPT model
        x: Context tokens to be used as input, shape `(batch_size, num)`. When
            used to sample new tokens, we have `num == 1`
        kwargs: Sampling parameters (can be different for each batch dimension)

    Returns:
        New samples corresponding to inputs `x`

    """
    # Run the model on the batch.
    logits_stack = _single_token_logits(model_or_inference, x)

    # Return the next token for each sample in the batch.
    return batched_sample(logits_stack, kwargs=kwargs)


ModelOrSingleTokenInference = Union[
    LongContextInferenceModel, SingleTokenLongContextInference
]


def _get_inference(
    inference_or_model: ModelOrSingleTokenInference,
) -> SingleTokenLongContextInference:
    if isinstance(inference_or_model, LongContextInferenceModel):
        return DefaultSingleTokenInference(inference_or_model)
    else:
        return inference_or_model


@torch.inference_mode()
def generate_fn(
    inference_or_model: ModelOrSingleTokenInference,
    prompt: torch.Tensor,
    max_returned_tokens: int,
    *,
    temperature: float = 1.0,
    top_k: Optional[int] = None,
    top_p: float = 1.0,
    stop_tokens: Tuple[List[int], ...] = (),
    include_prompt: bool,
    include_eos: bool,
    deallocate_cache_buffers: bool = True,
) -> Iterator[torch.Tensor]:
    """
    Generates tokens for a single prompt.

    Args:
        inference_or_model: Driver for prompt processing and single token
            inference. Wraps model as `inference.model`. If a model is passed,
            it is wrapped with `DefaultSingleTokenInference`.
        prompt: The tokenized prompt to generate from.
        max_returned_tokens: The maximum number of new tokens to return. Does not include the prompt tokens.
        temperature: The temp to pass to sample().
        top_k: The top_k to pass to sample().
        top_p: The top_p to pass to sample().
        stop_tokens: A tuple of stop sequences. If any of the sequences are generated, the generation stops early before max_returned_tokens.
        include_prompt: Whether to output the prompt tokens.
        include_eos: Whether to output the stop tokens if generation stops early.
        deallocate_cache_buffers: Whether to deallocate KV cache buffers at
            the end.

    """
    prompt = prompt.flatten()
    prompt_size = prompt.numel()
    if prompt_size == 0:
        raise ValueError("prompt must not be empty")
    sample_kwargs = dict(
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
    )
    inference = _get_inference(inference_or_model)

    assert (
        max_returned_tokens > prompt_size
    ), f"Not enough space for {prompt_size} prompt tokens in a context length of {max_returned_tokens}."
    gpt_model = inference.model.gpt_model
    gpt_model.set_max_seq_length(max_returned_tokens)

    # Yield the prompt if include_prompt is True
    if include_prompt:
        yield prompt

    # Prompt processing. This is dealt with by the long context inference
    # model. Processing is done in chunks, the first one being as long as
    # KV caches permit, subsequent ones (if any) chosen by the model.
    # We need the logits for the final position in order to generate the
    # first token below.
    logits_final_position = inference.process_prompt(prompt.unsqueeze(0))
    assert logits_final_position.ndim == 3 and logits_final_position.shape[1] == 1, (
        logits_final_position.shape,
    )

    # Generation loop: One token per iteration
    tokens = []
    stop_progress = [0] * len(stop_tokens)
    yielded_idx = 0
    token = None
    for current_idx in range(max_returned_tokens - prompt_size):
        # Generate the token
        if token is None:
            # First token sampled from the final logits output for prompt
            # processing
            token = sample(logits_final_position, **sample_kwargs).to(dtype=torch.int64)
            logits_final_position = None
        else:
            token = next_token(
                model_or_inference=inference,
                x=token.view(1, -1),
                **sample_kwargs,
            )
        tokens.append(token)
        int_token = token.item()

        # Check for stop sequences
        # For each stop sequence, we keep a running total of how many are matched in stop_progress.
        # If the current token matches the next token in the stop sequence, we increment the
        # running total and hold off on yielding the token.
        for i, seq in enumerate(stop_tokens):
            if int_token == seq[stop_progress[i]]:
                stop_progress[i] += 1
                if stop_progress[i] == len(seq):
                    if include_eos:
                        yield from tokens[yielded_idx:]
                    if deallocate_cache_buffers:
                        deallocate_kv_cache_buffers_of_model(gpt_model)
                    return
            else:
                stop_progress[i] = 0

        # Yield tokens that are not part of a stop sequence in progress.
        # If there are no stop sequences, then that's all of them.
        if stop_tokens:
            safe_idx = len(tokens) - max(stop_progress)
        else:
            safe_idx = current_idx + 1  # include the token just generated

        if yielded_idx < safe_idx:
            y_tokens = tokens[yielded_idx:safe_idx]
            yield from y_tokens
            yielded_idx = safe_idx

    # Yield any remaining tokens
    if yielded_idx < len(tokens):
        yield from tokens[yielded_idx:]

    if deallocate_cache_buffers:
        deallocate_kv_cache_buffers_of_model(gpt_model)


def batched_generate_fn(
    inference_or_model: ModelOrSingleTokenInference,
    prompts: torch.Tensor,
    max_returned_tokens: int,
    *,
    ignore_index: int = DEFAULT_IGNORE_INDEX,
    sample_args: Union[list[dict], dict],
    stop_tokens: Tuple[List[int], ...] = (),
    deallocate_cache_buffers: bool = True,
    return_logprobs: bool = False,
    no_inference_mode: bool = False,
    input_pos: Optional[int] = None,
    generate_timer: Optional[SimpleTimer] = None,
) -> Iterator[torch.Tensor]:
    """Generate tokens for a batch of prompts. The prompts are given as token
    IDs, or, if they have been processed already, as the logits for their final
    position (see :func:`_batched_generate_impl`).

    ``no_inference_mode``: when ``True``, run under ``torch.no_grad`` instead of
    ``torch.inference_mode``. Required when the KV-cache buffers written during
    generation are subsequently updated in place by a gradient pass (RL
    rollouts). Tensors created or moved under ``inference_mode`` -- e.g. the
    lazy device conversion of cache buffers in ``KVCache._convert_or_check_device``
    on the first forward -- become "inference tensors" that cannot be modified
    in place outside inference mode, which breaks the following training
    forward/backward. Eval and generation-only callers keep the default (faster)
    inference mode.
    """
    inference = _get_inference(inference_or_model)
    ctx = torch.no_grad() if no_inference_mode else torch.inference_mode()
    with ctx:
        yield from _batched_generate_impl(
            inference,
            prompts,
            max_returned_tokens,
            ignore_index=ignore_index,
            sample_args=sample_args,
            stop_tokens=stop_tokens,
            deallocate_cache_buffers=deallocate_cache_buffers,
            return_logprobs=return_logprobs,
            input_pos=input_pos,
            generate_timer=generate_timer,
        )


def _batched_generate_impl(
    inference: SingleTokenLongContextInference,
    prompts: torch.Tensor,
    max_returned_tokens: int,
    *,
    ignore_index: int = -100,
    sample_args: Union[list[dict], dict],
    stop_tokens: Tuple[List[int], ...] = (),
    deallocate_cache_buffers: bool = True,
    return_logprobs: bool = False,
    input_pos: Optional[int] = None,
    generate_timer: Optional[SimpleTimer] = None,
) -> Iterator[torch.Tensor]:
    """
    Generates tokens for a batch of prompts. The prompts are given in one of
    two ways:

    * Token IDs, shape `(batch_size, prompt_len)`. The prompts are processed
      first, starting with empty KV caches. All prompts need to have the same
      length; use left padding.
    * Logits for the final prompt position, shape
      `(batch_size, 1, padded_vocab_size)`. This is for prompts which have
      been processed into the KV caches already, for example by calling
      `model` with `mode="inputs"`. Prompt processing is skipped, and
      `input_pos` must be the number of tokens processed so far.

    Prompt tokens are not returned.

    Note: Semantics have changed from `LitGPT` code!

    Args:
        inference: The single token inference driver to be used. Wraps
            class:`LongContextInferenceModel` as `inference.model`.
        prompts: Token IDs or logits for the final prompt position, see above
        max_returned_tokens: The maximum number of tokens returned
        ignore_index: Token index returned for batch dimensions where generation
            has stopped already
        sample_args: The dictionary of kwargs to pass to sample() for each
            token for each index in the batch.
        stop_tokens: A tuple of stop sequences. If any of the sequences are
            generated, the generation stops early before max_returned_tokens.
            Note that tokens which are part of stop sequences, are still
            returned. They'll be followed by `ignore_index`.
        deallocate_cache_buffers: Whether to deallocate KV cache buffers at
            the end.
        return_logprobs: If ``True``, each yielded item is a 3-tuple
            ``(tokens, logprobs, active_mask)`` instead of just ``tokens``.
            ``logprobs`` are the per-token log-probs of the sampled tokens
            under the temperature-scaled policy (full softmax, no top-k/top-p),
            shape ``(batch_size, 1)``, zeroed for already-stopped rows.
            ``active_mask`` is a bool tensor, shape ``(batch_size, 1)``, ``True``
            for rows that were still generating at this step (i.e. real
            tokens, including the one that triggers a stop sequence). This lets
            a GRPO rollout capture old-policy log-probs without a separate
            scoring pass.
        input_pos: Number of tokens already processed into the KV caches.
            Must be given if `prompts` are logits, and must not be given
            otherwise.

    Yields:
        Tensors of shape `(batch_size, num)`, where `num >= 1`. Usually,
        `num == 1` (single tokens). The entries for batch dimensions where
        generation has stopped, are set to `ignore_index`. If
        ``return_logprobs`` is ``True``, yields ``(tokens, logprobs,
        active_mask)`` tuples instead.

    """
    is_logits = prompts.ndim == 3
    if prompts.ndim == 1:
        prompts = prompts.unsqueeze(0)
    assert prompts.ndim in (
        2,
        3,
    ), "Prompts must be token IDs (2D) or cached logits (3D)."
    if is_logits and (not torch.is_floating_point(prompts) or prompts.shape[1] != 1):
        raise ValueError(
            "Precomputed logits must be floating-point with shape "
            "(batch_size, 1, padded_vocab_size)"
        )
    if is_logits and (input_pos is None or input_pos <= 0):
        raise ValueError(
            f"input_pos = {input_pos}: If prompts are logits, input_pos must be "
            "the number of tokens already processed into the KV caches"
        )
    if not is_logits and input_pos is not None:
        raise ValueError("input_pos must only be given if prompts are logits")
    if max_returned_tokens <= 0:
        raise ValueError("max_returned_tokens must be > 0")

    batch_size = prompts.shape[0]
    prompt_len = 0 if is_logits else prompts.shape[1]
    if isinstance(sample_args, dict):
        sample_args = [sample_args] * batch_size
    else:
        assert (
            len(sample_args) == batch_size
        ), "sample_args must have the length as the batch size."
    if any(len(x) == 0 for x in stop_tokens):
        raise ValueError(
            "None of the sequences in stop_tokens must be empty:\n" + str(stop_tokens)
        )

    # Prompt processing. This is dealt with by the long context inference
    # model. Processing is done in chunks, the first one being as long as
    # KV caches permit, subsequent ones (if any) chosen by the model.
    # We need the logits for the final chunk in order to generate the
    # first token below. Chunk size does not matter, just must be nonzero.
    gpt_model = inference.model.gpt_model
    if is_logits:
        gpt_model.set_max_seq_length(input_pos + max_returned_tokens)
        logits_final_position = prompts.to(device=inference.device)
    else:
        gpt_model.set_max_seq_length(prompt_len + max_returned_tokens)
        logits_final_position = inference.process_prompt(prompts)
    assert logits_final_position.ndim == 3 and logits_final_position.shape[1] == 1, (
        logits_final_position.shape,
    )

    # If `stop_progresses[b][si] > 0`, the past `k = stop_progresses[b][si]`
    # batch dim `b` tokens are equal to the first `k` entries of
    # `stop_tokens[si]`
    stop_progresses = [[0] * len(stop_tokens) for _ in range(batch_size)]
    has_stopped = [False] * batch_size
    stopped_mask = torch.tensor(
        has_stopped,
        dtype=torch.bool,
        device=inference.device,
    )
    ignore_ind_vec = torch.tensor(
        ignore_index,
        dtype=torch.int64 if is_logits else prompts.dtype,
        device=inference.device,
    )

    # Generation loop: One token per iteration
    if generate_timer is not None:
        generate_timer.start()
    tokens = None
    for current_idx in range(max_returned_tokens):
        if current_idx == 0:
            logits_stack = logits_final_position
            logits_final_position = None
        else:
            logits_stack = inference.inference_for_token(tokens)
        tokens = batched_sample(logits_stack, kwargs=sample_args)
        print(f"tokens {tokens.device}")  # DEBUG
        int_tokens = [token.item() for token in tokens]

        if return_logprobs:
            # RL-specific log-prob capture lives with the rollout code; import
            # lazily to avoid a generate <-> rl import cycle.
            from keys_values.rl.grpo.rollout import sampled_token_logprobs

            step_logps = sampled_token_logprobs(logits_stack, tokens, sample_args)

        # Check for stop sequences
        stop_dims = []
        for batch_idx, int_token in enumerate(int_tokens):
            if has_stopped[batch_idx]:
                continue
            for seq_idx, (seq, seq_pos) in enumerate(
                zip(stop_tokens, stop_progresses[batch_idx])
            ):
                assert seq_pos < len(seq)  # Sanity check
                if int_token == seq[seq_pos]:
                    seq_pos += 1
                    if seq_pos >= len(seq):
                        # Full stop sequence matched
                        stop_dims.append(batch_idx)
                        break
                else:
                    # Reset
                    seq_pos = int(seq_pos > 0 and int_token == seq[0])
                stop_progresses[batch_idx][seq_idx] = seq_pos

        print(f"HUH: stopped_mask {stopped_mask.device}, ignore_ind_vec {ignore_ind_vec.device}, inference {inference.device}, tokens {tokens.device}")  # DEBUG
        token_out = torch.where(stopped_mask, ignore_ind_vec, tokens.flatten()).view(
            -1, 1
        )
        if return_logprobs:
            # `stopped_mask` reflects rows that stopped in a *previous* step,
            # so `~stopped_mask` marks the tokens generated at this step (the
            # stop-triggering token included; its stop flag is set below).
            active = ~stopped_mask
            logp_out = torch.where(
                stopped_mask, torch.zeros_like(step_logps), step_logps
            ).view(-1, 1)
            if generate_timer is not None:
                generate_timer.stop()
            yield token_out, logp_out, active.view(-1, 1)
        else:
            if generate_timer is not None:
                generate_timer.stop()
            yield token_out
        for batch_idx in stop_dims:
            has_stopped[batch_idx] = True
            stopped_mask[batch_idx] = True
        if all(has_stopped):
            break
        if generate_timer is not None:
            generate_timer.start()

    if generate_timer is not None and generate_timer.is_running():
        generate_timer.stop()
    if deallocate_cache_buffers:
        deallocate_kv_cache_buffers_of_model(gpt_model)


@torch.inference_mode()
def generate(
    inference_or_model: ModelOrSingleTokenInference,
    prompt: torch.Tensor,
    max_returned_tokens: int,
    *,
    temperature: float = 1.0,
    top_k: Optional[int] = None,
    top_p: float = 1.0,
    eos_id: Optional[int] = None,
    include_prompt: bool = True,
    deallocate_cache_buffers: bool = True,
) -> torch.Tensor:
    """
    Takes a conditioning sequence (prompt) as input and continues to generate
    as many tokens as requested. The implementation of this function is
    modified from A. Karpathy's nanoGPT.

    `inference_or_model` must be of type :class:`SingleTokenLongContextInference`,
    which deals with chunking `prompt` into parts if it is too long. If a
    `LongContextInferenceModel` object is passed, it is wrapped into
    `DefaultSingleTokenInference`.

    Args:
        inference_or_model: Driver for prompt processing and single token
            inference. Wraps model as `inference.model`. If a model is passed,
            it is wrapped with `DefaultSingleTokenInference`.
        prompt: Tensor of shape (T) with indices of the prompt sequence.
        max_returned_tokens: The maximum number of tokens to return (given plus generated).
        temperature: Scales the predicted logits by 1 / temperature.
        top_k: If specified, only sample among the tokens with the k highest probabilities.
        top_p: If specified, it represents the cumulative probability threshold to consider in the sampling process.
            In top-p sampling, the next token is sampled from the highest probability tokens
            whose cumulative probability exceeds the threshold `top_p`. When specified,
            it must be `0 <= top_p <= 1`. Here, `top_p=0` is equivalent
            to sampling the most probable token, while `top_p=1` samples from the whole distribution.
            It can be used in conjunction with `top_k` and `temperature` with the following order
            of application:

            1. `top_k` sampling
            2. `temperature` scaling
            3. `top_p` sampling

            For more details, see https://arxiv.org/abs/1904.09751
            or https://huyenchip.com/2024/01/16/sampling.html#top_p
        eos_id: If specified, stop generating any more token once the <eos> token is triggered.
        include_prompt: If true (default) prepends the prompt (after applying the prompt style) to the output.
        deallocate_cache_buffers: Whether to deallocate KV cache buffers at
            the end.

    """
    token_list = list(
        generate_fn(
            include_prompt=include_prompt,
            include_eos=True,
            inference_or_model=inference_or_model,
            prompt=prompt,
            max_returned_tokens=max_returned_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            stop_tokens=(([eos_id],) if eos_id is not None else ()),
            deallocate_cache_buffers=deallocate_cache_buffers,
        )
    )

    return torch.cat(token_list) if not len(token_list) == 0 else torch.Tensor()
