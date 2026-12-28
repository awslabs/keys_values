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
import itertools
from typing import List, Tuple, Dict

import pytest
import torch

from keys_values.attention.flex_attention import FlexAttentionArgs
from keys_values.generate.fast_infer import FastSingleTokenInference
from keys_values.generate.single_token import DefaultSingleTokenInference
from keys_values.generate.test_utils import (
    _gpt,
    _inference_model,
    _prompt,
    _ChunkJointReference,
    _run_generation,
)
from keys_values.kvcache.test_utils import product_with_devices


def args_fast_matches_default_with_frozen_positions() -> Tuple[str, List[tuple]]:
    list_no_devices = list(
        itertools.product(
            [2, 4],  # chunk_size
            [1, 2],  # batch_size
            [10, 12, 6],  # prompt_size
            ["lastrec-default", "h2o-default", "dense-default"],
        )
    )
    result = product_with_devices(
        list_no_devices, "chunk_size, batch_size, prompt_size, cache_name"
    )
    return result


@pytest.mark.parametrize(*args_fast_matches_default_with_frozen_positions())
def test_fast_matches_default_with_frozen_positions(
    device,
    chunk_size,
    batch_size,
    prompt_size,
    cache_name,
):
    """
    ``FastSingleTokenInference`` must produce the same logits and sampled
    tokens as ``_ChunkJointReference`` wrapping ``DefaultSingleTokenInference``.

    ``SingleTokenFastInferenceDriver.update()`` processes each chunk as a single
    joint forward pass.  ``_ChunkJointReference`` replicates this: within each
    chunk it uses sequential single-token inference; at chunk boundaries it
    restores the KV state and runs the same joint pass, so both paths share
    identical KV buffers at the start of each new chunk.

    For h2o caches, ``_next_positions`` are frozen within each chunk (to the
    values captured by the joint pass) so the reference uses the same write
    positions as the compiled graph.
    """
    if cache_name.startswith("dense") and device.type == "cuda":
        print("Skipping dense cache for CUDA: Needs to be fixed")
        return
    vocab_size = 32
    model_seed = 7
    prompt_seed = 42
    num_tokens = 3 * chunk_size
    max_seq_length = prompt_size + num_tokens
    # A dense cache holds the whole sequence and is never full: every chunk
    # runs in the "cat" case (NaN-padded replica up to `cache_length`)
    cache_length = max_seq_length if cache_name.startswith("dense") else 8

    prompt = _prompt(prompt_seed, prompt_size, vocab_size)
    # top_k=1 gives deterministic sampling without depending on the random seed
    sample_kwargs = dict(temperature=1.0, top_k=1)

    # --- FastSingleTokenInference path ---
    gpt_fast = _gpt(model_seed, vocab_size, device=device)
    lc_fast = _inference_model(
        gpt_model=gpt_fast,
        max_seq_length=max_seq_length,
        cache_name=cache_name,
        batch_size=batch_size,
        chunk_size=chunk_size,
        cache_length=cache_length,
        device=device,
    )
    fast_recorder, fast_tokens = _run_generation(
        FastSingleTokenInference(lc_fast, chunk_size=chunk_size),
        prompt,
        batch_size,
        num_tokens,
        sample_kwargs,
    )

    # --- Reference path: _ChunkJointReference replicates update()'s joint pass ---
    # update() processes each chunk as a single joint forward pass, which produces
    # different KV state than sequential single-token calls.  _ChunkJointReference
    # restores to chunk-start state at each boundary and runs the same joint pass.
    # For h2o caches it also freezes _next_positions within each chunk to match
    # the slot decisions captured by _set_next_positions() in the driver.
    gpt_default = _gpt(model_seed, vocab_size, device=device)
    lc_default = _inference_model(
        gpt_model=gpt_default,
        max_seq_length=max_seq_length,
        cache_name=cache_name,
        batch_size=batch_size,
        chunk_size=chunk_size,
        cache_length=cache_length,
        device=device,
    )
    reference = _ChunkJointReference(
        DefaultSingleTokenInference(lc_default), chunk_size
    )
    default_recorder, default_tokens = _run_generation(
        reference,
        prompt,
        batch_size,
        num_tokens,
        sample_kwargs,
    )

    # Both paths must yield the same number of logit tensors
    assert len(fast_recorder.logits) == len(default_recorder.logits), (
        f"chunk_size={chunk_size}, batch_size={batch_size}, prompt_size={prompt_size}: "
        f"logit count {len(fast_recorder.logits)} vs {len(default_recorder.logits)}"
    )

    # Logits must match at every generation step.  Both paths process identical
    # inputs; differences would indicate the frozen-positions emulation is wrong.
    for step, (fl, dl) in enumerate(zip(fast_recorder.logits, default_recorder.logits)):
        torch.testing.assert_close(
            fl,
            dl,
            msg=(
                f"chunk_size={chunk_size}, batch_size={batch_size}, "
                f"prompt_size={prompt_size}, step={step}"
            ),
        )

    # Token samples must be exactly equal (top_k=1 makes sampling deterministic)
    assert fast_tokens.equal(default_tokens), (
        f"chunk_size={chunk_size}, batch_size={batch_size}, prompt_size={prompt_size}: "
        f"tokens differ:\nfast:    {fast_tokens}\ndefault: {default_tokens}"
    )


def args_fast_matches_default_with_frozen_positions_in_cat_mode() -> (
    Tuple[str, List[tuple]]
):
    # chunk_size, prompt_size, num_tokens, kv_lens, num_hits_should_be
    base_list = [
        (
            2,
            5,
            9,
            [4, 8, 12],
            {4: 0, 8: 3, 12: 5},
        ),
        (
            4,
            5,
            12,
            [6, 10, 14],
            {6: 1, 10: 4, 14: 6},
        ),
        (
            3,
            8,
            8,
            [8, 16],
            {8: 0, 16: 7},
        ),
    ]
    list_no_devices = [
        a + (b,)
        for a, b in itertools.product(
            base_list,
            ["lastrec-default", "h2o-default"],
        )
    ]
    names, cases = product_with_devices(
        list_no_devices,
        "chunk_size, prompt_size, num_tokens, kv_lens, num_hits_should_be, cache_name",
    )
    return names, cases


@pytest.mark.parametrize(*args_fast_matches_default_with_frozen_positions_in_cat_mode())
def test_fast_matches_default_with_frozen_positions_in_cat_mode(
    device: torch.device,
    chunk_size: int,
    prompt_size: int,
    num_tokens: int,
    kv_lens: List[int],
    num_hits_should_be: Dict[int, int],
    cache_name: str,
):
    """
    Same as :func:`test_fast_matches_default_with_frozen_positions`, but
    `prompt_size < cache_length = kv_lens[-1]`, so several of the single token
    inference calls are done in "cat" mode. Depending on `kv_lens`, several
    graphs may be used.
    """
    assert not cache_name.startswith("dense"), "Not for dense KV cache"
    vocab_size = 32
    model_seed = 7
    prompt_seed = 42
    batch_size = 2
    cache_length = kv_lens[-1]
    max_seq_length = prompt_size + num_tokens

    prompt = _prompt(prompt_seed, prompt_size, vocab_size)
    # top_k=1 gives deterministic sampling without depending on the random seed
    sample_kwargs = dict(temperature=1.0, top_k=1)

    # --- FastSingleTokenInference path ---
    gpt_fast = _gpt(model_seed, vocab_size, device=device)
    lc_fast = _inference_model(
        gpt_model=gpt_fast,
        max_seq_length=max_seq_length,
        cache_name=cache_name,
        batch_size=batch_size,
        chunk_size=chunk_size,
        cache_length=cache_length,
        device=device,
    )
    inference = FastSingleTokenInference(
        lc_fast,
        chunk_size=chunk_size,
        kv_lens=kv_lens,
    )
    fast_recorder, fast_tokens = _run_generation(
        inference,
        prompt,
        batch_size,
        num_tokens,
        sample_kwargs,
    )

    msg_parts = []
    for k, v1 in num_hits_should_be.items():
        v2 = inference.num_hits.get(k, 0)
        if v1 != v2:
            msg_parts.append(f"kv_len={k}: num_hits={v2} vs num_hits_should_be={v1}")
    assert not msg_parts, "\n".join(msg_parts)

    # --- Reference path: _ChunkJointReference replicates update()'s joint pass ---
    # update() processes each chunk as a single joint forward pass, which produces
    # different KV state than sequential single-token calls.  _ChunkJointReference
    # restores to chunk-start state at each boundary and runs the same joint pass.
    # For h2o caches it also freezes _next_positions within each chunk to match
    # the slot decisions captured by _set_next_positions() in the driver.
    gpt_default = _gpt(model_seed, vocab_size, device=device)
    lc_default = _inference_model(
        gpt_model=gpt_default,
        max_seq_length=max_seq_length,
        cache_name=cache_name,
        batch_size=batch_size,
        chunk_size=chunk_size,
        cache_length=cache_length,
        device=device,
    )
    reference = _ChunkJointReference(
        DefaultSingleTokenInference(lc_default), chunk_size
    )
    default_recorder, default_tokens = _run_generation(
        reference,
        prompt,
        batch_size,
        num_tokens,
        sample_kwargs,
    )

    # Both paths must yield the same number of logit tensors
    assert len(fast_recorder.logits) == len(default_recorder.logits), (
        f"chunk_size={chunk_size}, batch_size={batch_size}, prompt_size={prompt_size}: "
        f"logit count {len(fast_recorder.logits)} vs {len(default_recorder.logits)}"
    )

    # Logits must match at every generation step.  Both paths process identical
    # inputs; differences would indicate the frozen-positions emulation is wrong.
    for step, (fl, dl) in enumerate(zip(fast_recorder.logits, default_recorder.logits)):
        torch.testing.assert_close(
            fl,
            dl,
            msg=(
                f"chunk_size={chunk_size}, batch_size={batch_size}, "
                f"prompt_size={prompt_size}, step={step}"
            ),
        )

    # Token samples must be exactly equal (top_k=1 makes sampling deterministic)
    assert fast_tokens.equal(default_tokens), (
        f"chunk_size={chunk_size}, batch_size={batch_size}, prompt_size={prompt_size}: "
        f"tokens differ:\nfast:    {fast_tokens}\ndefault: {default_tokens}"
    )


def _fast_inference_with_flex_args(
    batch_size: int,
    chunk_size: int,
    max_seq_length: int,
    eager_graph: bool,
    vocab_size: int,
) -> FastSingleTokenInference:
    """
    Fast inference object for a model whose caches have FlexAttention
    arguments. If `eager_graph`, the compiled single-token graph uses eager
    SDPA, otherwise FlexAttention.
    """
    gpt_model = _gpt(7, vocab_size)
    lc_model = _inference_model(
        gpt_model=gpt_model,
        max_seq_length=max_seq_length,
        cache_name="dense-default",
        batch_size=batch_size,
        chunk_size=chunk_size,
        cache_length=max_seq_length,
    )
    flexatt_args = FlexAttentionArgs(
        q_lens=[1, chunk_size, max_seq_length],
        kv_lens=[max_seq_length // 2, max_seq_length],
    )
    for kv_cache in gpt_model.get_kv_caches():
        kv_cache.mha.flexatt_args = flexatt_args
    return FastSingleTokenInference(
        lc_model,
        chunk_size=chunk_size,
        eager_sdpa_tmp_array_limit_gb=2.0 if eager_graph else None,
    )


@pytest.mark.parametrize("batch_size, prompt_size", [(1, 10), (2, 6)])
def test_flex_attention_in_graph_matches_eager_sdpa(
    monkeypatch, batch_size, prompt_size
):
    """
    The compiled single-token graph with FlexAttention must give the same
    logits and tokens as the graph with eager SDPA.

    Regression test: With PyTorch 2.13, an attribute written on a module
    after the first `flex_attention` call of a traced function is lost. When
    :class:`SingleTokenInferenceKVCache` returned its results via attributes,
    the FlexAttention graph failed to compile for models with more than one
    layer (`IndexError("Call 'forward' first")`).

    `torch.compile` is run with `backend="eager"` here. Dynamo traces the
    graph as usual (this is the step which failed), but Inductor, which does
    not support `flex_attention` on every CPU platform, is not used.
    """
    orig_compile = torch.compile

    def compile_with_eager_backend(model=None, **kwargs):
        kwargs["backend"] = "eager"
        return orig_compile(model, **kwargs)

    monkeypatch.setattr(torch, "compile", compile_with_eager_backend)
    vocab_size = 32
    chunk_size = 4
    num_tokens = 3 * chunk_size
    max_seq_length = prompt_size + num_tokens
    prompt = _prompt(42, prompt_size, vocab_size)
    sample_kwargs = dict(temperature=1.0, top_k=1)
    recorders, tokens = [], []
    for eager_graph in (False, True):
        recorder, all_tokens = _run_generation(
            _fast_inference_with_flex_args(
                batch_size=batch_size,
                chunk_size=chunk_size,
                max_seq_length=max_seq_length,
                eager_graph=eager_graph,
                vocab_size=vocab_size,
            ),
            prompt,
            batch_size,
            num_tokens,
            sample_kwargs,
        )
        recorders.append(recorder)
        tokens.append(all_tokens)
    flex_logits, eager_logits = recorders[0].logits, recorders[1].logits
    assert len(flex_logits) == len(eager_logits) == num_tokens
    for step, (fl, el) in enumerate(zip(flex_logits, eager_logits)):
        torch.testing.assert_close(fl, el, msg=f"step={step}")
    assert tokens[0].equal(tokens[1])
