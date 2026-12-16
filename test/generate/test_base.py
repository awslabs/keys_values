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
import os
import subprocess
import sys
from unittest import mock

import pytest
import torch

from keys_values.long_context import LongContextInferenceModel
from keys_values.config import Config

import keys_values.generate.base as generate
from keys_values.model import GPT
from keys_values.generate.base import batched_sample
from keys_values.generate.test_utils import _gpt, _inference_model, _prompt

skip_in_ci_on_macos = pytest.mark.skipif(
    sys.platform == "darwin" and os.getenv("GITHUB_ACTIONS") == "true",
    reason="Skipped on macOS in CI environment because CI machine does not have enough memory to run this test.",
)


def test_generate():
    import lightning as L

    L.seed_everything(1234)

    T = 5
    input_idx = torch.arange(0, T)

    config = Config(
        block_size=128,
        vocab_size=16,
        n_layer=1,
        n_head=4,
        n_embd=8,
    )
    gpt_model = GPT(config)
    max_new_tokens = 20
    gpt_model.set_max_seq_length(T + max_new_tokens)
    gpt_model.set_kv_caches(batch_size=1)
    model = LongContextInferenceModel(
        gpt_model=gpt_model,
        head_model=None,
        chunk_size=16,
    )
    multinomial_results = []

    def multinomial(*args, **kwargs):
        if args:
            probs = args[0]
        else:
            probs = kwargs.get("probs")
        out = torch.multinomial(probs, num_samples=1)
        multinomial_results.append(out)
        return out

    with mock.patch("litgpt.generate.base.multinomial_num_samples_1", multinomial):
        out = generate.generate(
            inference_or_model=model,
            prompt=input_idx,
            max_returned_tokens=T + max_new_tokens,
            top_k=1,
        )

    assert out.size(0) == T + max_new_tokens, (out.size(0), T + max_new_tokens)
    multinomial_results = torch.hstack(multinomial_results)
    print(
        f"input_idx {input_idx.shape}, multinomial_results: {multinomial_results.shape}"
    )
    expected = torch.cat((input_idx, multinomial_results.squeeze(0)))
    assert out.shape == expected.shape, (out.shape, expected.shape)
    torch.testing.assert_close(out, expected)


@pytest.mark.slow
def test_cli():
    args = ["litgpt", "generate", "-h"]
    output = subprocess.check_output(args)
    output = str(output.decode())
    assert "Default generation option" in output


@pytest.mark.parametrize("temperature", (0.0, 1.0, 0.5))
def test_sample(temperature):
    # shape: 2x3x5
    logits = torch.tensor(
        [
            [[24, 4, 98, 77, 47], [65, 70, 32, 67, 24], [92, 32, 88, 36, 62]],
            [[85, 79, 57, 68, 50], [89, 46, 72, 45, 32], [68, 96, 68, 24, 36]],
        ],
        dtype=torch.float32,
    )
    # Note: Both `sample` and `batched_sample` create only 1 sample, not 3.
    # It is like passing `logits[:, 1-:, :]`
    token = batched_sample(logits, kwargs=dict(temperature=temperature, top_p=0.8))

    assert token.shape == (2, 1)
    # sample is batch size 1 only for now - this should be [0, 1] once batched generation is supported
    assert token[0, -1].item() == 0


def test_generate_different_results_with_different_top_p():
    config = Config(
        block_size=128,
        vocab_size=16,
        n_layer=1,
        n_head=4,
        n_embd=8,
        rotary_percentage=1,
    )
    gpt_model = GPT(config)
    gpt_model.set_max_seq_length(50)
    gpt_model.set_kv_caches(batch_size=1)
    model = LongContextInferenceModel(
        gpt_model=gpt_model,
        head_model=None,
        chunk_size=16,
    )

    torch.manual_seed(123)
    input_idx = torch.randint(10, size=(1,))

    torch.manual_seed(123)
    output1 = generate.generate(
        inference_or_model=model,
        prompt=input_idx,
        max_returned_tokens=20,
        top_p=1.0,
    )
    torch.manual_seed(123)
    output2 = generate.generate(
        inference_or_model=model,
        prompt=input_idx,
        max_returned_tokens=20,
        top_p=0.1,
    )

    assert not torch.equal(output1, output2)


@pytest.mark.parametrize("stop", [False, True])
def test_generate_fn_deallocates_cache_buffers(stop):
    """
    Buffers must be freed also if generation ends with a stop sequence.

    """
    vocab_size = 32
    gpt_model = _gpt(7, vocab_size)
    prompt = _prompt(1, 6, vocab_size)

    def run(stop_tokens):
        inference_model = _inference_model(gpt_model, 20)
        return list(
            generate.generate_fn(
                inference_model,
                prompt,
                16,
                top_k=1,
                stop_tokens=stop_tokens,
                include_prompt=False,
                include_eos=True,
            )
        )

    tokens = run(())
    if stop:
        assert len(run(([int(tokens[2])],))) < len(tokens)
    for cache in gpt_model.get_kv_caches():
        assert not cache.kv_buffers.buffers_are_allocated
