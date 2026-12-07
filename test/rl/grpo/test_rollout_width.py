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
"""
`grpo_step` keeps the rollout width `prompt_len + max_new_tokens` in the
gradient and rescoring passes, so a width-dependent position encoding (the
library default for configs without `rope_adjustments` interpolates every
RoPE frequency once the width exceeds `block_size`) is the same in every
pass.
"""

import pytest
import torch

from keys_values.config import Config
from keys_values.kvcache.factory import KVCacheFactory
from keys_values.model import GPT
from keys_values.rl.grpo.loop import grpo_step
from keys_values.rl.grpo.rope import rl_position_encoding

BLOCK_SIZE = 16
PROMPT_LEN = 8
MAX_NEW_TOKENS = 24  # PROMPT_LEN + MAX_NEW_TOKENS = 32 > BLOCK_SIZE
GROUP_SIZE = 2
CACHE_LENGTH = 64  # no eviction, so decode and forward see the same keys


def _model_with_caches(native: bool = False):
    config = Config(
        block_size=BLOCK_SIZE,
        vocab_size=64,
        padded_vocab_size=64,
        n_layer=2,
        n_head=4,
        n_embd=32,
        n_query_groups=2,
        intermediate_size=64,
        rotary_percentage=1,
    )
    torch.set_default_dtype(torch.float32)
    torch.manual_seed(0)
    gpt_kwargs = {"pos_encoding": rl_position_encoding(config)} if native else {}
    with torch.device("cpu"):
        gpt_model = GPT(config, **gpt_kwargs)
        gpt_model.apply(gpt_model._init_weights)
    gpt_model.assign_kv_caches(
        KVCacheFactory.create(
            gpt_model=gpt_model,
            name="lastrec-default",
            max_batch_size=GROUP_SIZE,
            cache_length=CACHE_LENGTH,
            dtype=torch.float32,
        )
    )
    return gpt_model, config


def _run_step(gpt_model, config, **kwargs):
    torch.manual_seed(3)
    prompt_ids = torch.randint(0, config.vocab_size, (1, PROMPT_LEN))

    def reward_fn(prompts, completions):
        return completions.float().mean(dim=1)

    torch.manual_seed(11)
    return grpo_step(
        gpt_model=gpt_model,
        prompt_ids=prompt_ids,
        reward_fn=reward_fn,
        optimizer=torch.optim.SGD(gpt_model.parameters(), lr=0.0),
        group_size=GROUP_SIZE,
        max_new_tokens=MAX_NEW_TOKENS,
        chunk_size=8,
        temperature=1.0,
        **kwargs,
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"dense_baseline": True},
        {"rescore_old_logps": True},
        {"grad_micro_batch": 1},
    ],
)
def test_grpo_step_only_sets_rollout_width(kwargs):
    """Rollout, rescoring and gradient pass run at the same width
    `prompt_len + max_new_tokens`: the gradient model and the dense baseline
    used to reset it to the input length, which changes a width-dependent
    position encoding above block_size."""
    gpt_model, config = _model_with_caches()
    widths = []
    orig = gpt_model.set_max_seq_length

    def spy(value):
        widths.append(int(value))
        orig(value)

    gpt_model.set_max_seq_length = spy
    _run_step(gpt_model, config, **kwargs)
    assert widths and set(widths) == {PROMPT_LEN + MAX_NEW_TOKENS}
    assert int(gpt_model.max_seq_length.item()) == PROMPT_LEN + MAX_NEW_TOKENS


@pytest.mark.parametrize("native", [False, True])
def test_rescored_logps_match_rollout_beyond_block_size(native):
    """With rescore_old_logps, the forward log-probs equal the sampling
    log-probs even when prompt + completion exceed block_size, under the
    library's default (width-dependent) encoding and the RL encoding
    (`rl_position_encoding`): every pass uses the same RoPE."""
    gpt_model, config = _model_with_caches(native=native)
    metrics = _run_step(gpt_model, config, rescore_old_logps=True)
    assert metrics["completion_len"] + PROMPT_LEN > BLOCK_SIZE
    # Measured: ~1e-7 now; 1.6e-5 for native=False with the old rescoring,
    # which reset the width to the input length
    assert metrics["logp_skew_decode_vs_forward"] < 1e-6
