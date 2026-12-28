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

from litgpt.utils import _RunIf

from keys_values.generate.fast_infer import FastSingleTokenInference
from keys_values.generate.fast_infer_sharded import ShardedFastSingleTokenInference
from keys_values.generate.test_utils import (
    _gpt,
    _inference_model,
    _prompt,
    _run_generation,
)


def args_fast_matches_sharded_fast() -> Tuple[str, List[tuple]]:
    list_no_devices = list(
        itertools.product(
            [2, 4],  # chunk_size
            [1, 2],  # batch_size
            [10, 12, 6],  # prompt_size
            [
                "lastrec-default",
                "h2o-default",
                "smart-lastrec-default",
                "lastrec-torch-quantized8",
                "h2o-torch-quantized8",
                "smart-lastrec-torch-quantized8",
            ],
        )
    )
    return "chunk_size, batch_size, prompt_size, cache_name", list_no_devices


@_RunIf(min_cuda_gpus=1)
@pytest.mark.parametrize(*args_fast_matches_sharded_fast())
def test_fast_matches_sharded_fast(
    chunk_size,
    batch_size,
    prompt_size,
    cache_name,
):
    """
    For model with 4 layers: Compare fast single-token inference with sharded
    variants (2, 4 shards).

    """
    vocab_size = 32
    model_seed = 7
    prompt_seed = 42
    num_tokens = 3 * chunk_size
    max_seq_length = prompt_size + num_tokens
    cache_length = 8
    cpu_device = torch.device("cpu")
    gpu_device = torch.device("cuda:0")

    prompt = _prompt(prompt_seed, prompt_size, vocab_size)
    # top_k=1 gives deterministic sampling without depending on the random seed
    sample_kwargs = dict(temperature=1.0, top_k=1)

    # 3 paths:
    # - FastSingleTokenInference
    # - ShardedFastSingleTokenInference (2 shards)
    # - ShardedFastSingleTokenInference (4 shards)
    names = ["single", "sharded-2", "sharded-4"]
    devices = [gpu_device] + [cpu_device] * 2
    gpts = [_gpt(model_seed, vocab_size, device=d, n_layer=4) for d in devices]
    models = [
        _inference_model(
            gpt_model=gpt,
            max_seq_length=max_seq_length,
            cache_name=cache_name,
            batch_size=batch_size,
            chunk_size=chunk_size,
            cache_length=cache_length,
            device=d,
        )
        for gpt, d in zip(gpts, devices)
    ]
    inferences = [
        FastSingleTokenInference(models[0], chunk_size=chunk_size),
        ShardedFastSingleTokenInference(
            models[1],
            chunk_size=chunk_size,
            num_shards=2,
            gpu_device=gpu_device,
        ),
        ShardedFastSingleTokenInference(
            models[1],
            chunk_size=chunk_size,
            num_shards=4,
            gpu_device=gpu_device,
        ),
    ]
    recorders, tokens = zip(
        *[
            _run_generation(
                inference,
                prompt,
                batch_size,
                num_tokens,
                sample_kwargs,
            )
            for inference in inferences
        ]
    )

    # All paths must yield the same number of logit tensors
    logit_lens = [len(r.logits) for r in recorders]
    assert all(l == logit_lens[0] for l in logit_lens[1:]), logit_lens

    # Logits must match at every generation step
    name0 = names[0]
    for step, logit_tuple in enumerate(zip(*[r.logits for r in recorders])):
        assert len(logit_tuple) == 3
        for dl, name1 in zip(logit_tuple[1:], names[1:]):
            torch.testing.assert_close(
                logit_tuple[0],
                dl,
                msg=(
                    f"{name0} vs {name1}: chunk_size={chunk_size}, batch_size={batch_size}, "
                    f"prompt_size={prompt_size}, step={step}"
                ),
            )

    # Token samples must be exactly equal (top_k=1 makes sampling deterministic)
    for _tokens, name1 in zip(tokens[1:], names[1:]):
        assert tokens[0].equal(_tokens), (
            f"chunk_size={chunk_size}, batch_size={batch_size}, prompt_size={prompt_size}: "
            f"tokens differ:\n{name0}:\n{tokens[0]}\n{name1}:\n{_tokens}"
        )


def args_fast_matches_sharded_fast_in_cat_mode() -> (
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
            [
                "lastrec-default",
                "h2o-default",
                "smart-lastrec-default",
                "lastrec-torch-quantized8",
                "h2o-torch-quantized8",
                "smart-lastrec-torch-quantized8",
            ],
        )
    ]
    return "chunk_size, prompt_size, num_tokens, kv_lens, num_hits_should_be, cache_name", list_no_devices


@_RunIf(min_cuda_gpus=1)
@pytest.mark.parametrize(*args_fast_matches_sharded_fast_in_cat_mode())
def test_fast_matches_sharded_fast_in_cat_mode(
    chunk_size: int,
    prompt_size: int,
    num_tokens: int,
    kv_lens: List[int],
    num_hits_should_be: Dict[int, int],
    cache_name: str,
):
    """
    Same as :func:`test_fast_matches_sharded_fast`, but
    `prompt_size < cache_length = kv_lens[-1]`, so several of the single token
    inference calls are done in "cat" mode. Depending on `kv_lens`, several
    graphs may be used.

    """
    vocab_size = 32
    model_seed = 7
    prompt_seed = 42
    batch_size = 2
    cache_length = kv_lens[-1]
    max_seq_length = prompt_size + num_tokens
    cpu_device = torch.device("cpu")
    gpu_device = torch.device("cuda:0")

    prompt = _prompt(prompt_seed, prompt_size, vocab_size)
    # top_k=1 gives deterministic sampling without depending on the random seed
    sample_kwargs = dict(temperature=1.0, top_k=1)

    # 3 paths:
    # - FastSingleTokenInference
    # - ShardedFastSingleTokenInference (2 shards)
    # - ShardedFastSingleTokenInference (4 shards)
    names = ["single", "sharded-2", "sharded-4"]
    devices = [gpu_device] + [cpu_device] * 2
    gpts = [_gpt(model_seed, vocab_size, device=d, n_layer=4) for d in devices]
    models = [
        _inference_model(
            gpt_model=gpt,
            max_seq_length=max_seq_length,
            cache_name=cache_name,
            batch_size=batch_size,
            chunk_size=chunk_size,
            cache_length=cache_length,
            device=d,
        )
        for gpt, d in zip(gpts, devices)
    ]
    inferences = [
        FastSingleTokenInference(
            models[0],
            chunk_size=chunk_size,
            kv_lens=kv_lens,
        ),
        ShardedFastSingleTokenInference(
            models[1],
            chunk_size=chunk_size,
            num_shards=2,
            gpu_device=gpu_device,
            kv_lens=kv_lens,
        ),
        ShardedFastSingleTokenInference(
            models[1],
            chunk_size=chunk_size,
            num_shards=4,
            gpu_device=gpu_device,
            kv_lens=kv_lens,
        ),
    ]
    recorders, tokens = zip(
        *[
            _run_generation(
                inference,
                prompt,
                batch_size,
                num_tokens,
                sample_kwargs,
            )
            for inference in inferences
        ]
    )

    msg_parts = []
    for k, v1 in num_hits_should_be.items():
        v2 = inferences[0].num_hits.get(k, 0)
        if v1 != v2:
            msg_parts.append(f"kv_len={k}: num_hits={v2} vs num_hits_should_be={v1}")
    assert not msg_parts, "\n".join(msg_parts)

    # All paths must yield the same number of logit tensors
    logit_lens = [len(r.logits) for r in recorders]
    assert all(l == logit_lens[0] for l in logit_lens[1:]), logit_lens

    # Logits must match at every generation step
    name0 = names[0]
    for step, logit_tuple in enumerate(zip(*[r.logits for r in recorders])):
        assert len(logit_tuple) == 3
        for dl, name1 in zip(logit_tuple[1:], names[1:]):
            torch.testing.assert_close(
                logit_tuple[0],
                dl,
                msg=(
                    f"{name0} vs {name1}: chunk_size={chunk_size}, batch_size={batch_size}, "
                    f"prompt_size={prompt_size}, step={step}"
                ),
            )

    # Token samples must be exactly equal (top_k=1 makes sampling deterministic)
    for _tokens, name1 in zip(tokens[1:], names[1:]):
        assert tokens[0].equal(_tokens), (
            f"chunk_size={chunk_size}, batch_size={batch_size}, prompt_size={prompt_size}: "
            f"tokens differ:\n{name0}:\n{tokens[0]}\n{name1}:\n{_tokens}"
        )
