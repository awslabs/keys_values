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
RoPE in the RL drivers: standard RoPE at every width
(`keys_values.rl.grpo.rope`), and `grpo_step` keeping the rollout width in
the gradient and rescoring passes.
"""

import pytest
import torch

from keys_values.config import Config
from keys_values.kvcache.factory import KVCacheFactory
from keys_values.model import GPT
from keys_values.pos_encoding import (
    AdjustedPositionEncoding,
    LinearPositionEncoding,
)
from keys_values.rl.grpo.loop import grpo_step
from keys_values.rl.grpo.rope import (
    NativeRoPEPositionEncoding,
    rl_position_encoding,
)

BLOCK_SIZE = 16


def _config(block_size=BLOCK_SIZE, **kwargs):
    return Config(
        block_size=block_size,
        vocab_size=64,
        padded_vocab_size=64,
        n_layer=2,
        n_head=4,
        n_embd=32,
        n_query_groups=2,
        intermediate_size=64,
        rotary_percentage=1,
        **kwargs,
    )


def _model(config, native: bool, seed: int = 0):
    torch.set_default_dtype(torch.float32)
    torch.manual_seed(seed)
    kwargs = {"pos_encoding": rl_position_encoding(config)} if native else {}
    with torch.device("cpu"):
        gpt_model = GPT(config, **kwargs)
        gpt_model.apply(gpt_model._init_weights)
    return gpt_model


def _logits_at_widths(gpt_model, widths, seq_len=12):
    torch.manual_seed(1)
    idx = torch.randint(0, gpt_model.config.vocab_size, (1, seq_len))
    out = []
    with torch.no_grad():
        for width in widths:
            gpt_model.set_max_seq_length(width)
            out.append(gpt_model(idx))
    return out


def test_library_default_interpolates_all_positions_beyond_block_size():
    """Documents case (a): the default encoding of a config without
    rope_adjustments divides every frequency by width / block_size once the
    width exceeds block_size, so even a short sequence changes."""
    gpt_model = _model(_config(), native=False)
    assert type(gpt_model.mha.pos_encoding) is LinearPositionEncoding
    short, at_block, wide = _logits_at_widths(gpt_model, [BLOCK_SIZE // 2, 16, 70])
    assert torch.equal(short, at_block)
    # Small in absolute terms for this random-init model (Qwen3-0.6B: 6.8)
    assert (wide - short).abs().max().item() > 1e-5


def test_rl_encoding_is_independent_of_width():
    """Standard RoPE: logits of the same short sequence are identical for
    any width, including widths far beyond block_size."""
    gpt_model = _model(_config(), native=True)
    assert isinstance(gpt_model.mha.pos_encoding, NativeRoPEPositionEncoding)
    outs = _logits_at_widths(gpt_model, [BLOCK_SIZE // 2, BLOCK_SIZE, 70, 4096])
    for out in outs[1:]:
        assert torch.equal(out, outs[0])


def test_rl_encoding_matches_default_up_to_block_size():
    """Runs with width <= block_size are unchanged by the RL encoding."""
    config = _config()
    (default,) = _logits_at_widths(_model(config, native=False), [BLOCK_SIZE])
    (native,) = _logits_at_widths(_model(config, native=True), [BLOCK_SIZE])
    assert torch.equal(default, native)


def test_qwen3_config_gets_standard_rope_at_64k():
    """Qwen3-1.7B (block_size 40960, rope_base 1e6, no rope_adjustments):
    RoPE cos/sin of the first positions are the same for widths 4096 and
    70000 with the RL encoding, and differ under the library default."""
    config = Config.from_name("Qwen3-1.7B")
    assert config.block_size == 40960 and config.rope_adjustments is None
    native = rl_position_encoding(config)
    default = LinearPositionEncoding(config)
    assert isinstance(native, NativeRoPEPositionEncoding)
    x = torch.randn(1, 2, 16, config.rope_n_elem)

    def encode(enc, width):
        enc.set_context_width(width)
        return enc(x, input_pos=0, block_idx=0)

    assert torch.equal(encode(native, 4096), encode(native, 70000))
    assert torch.equal(encode(native, 4096), encode(default, 4096))
    assert not torch.allclose(encode(default, 4096), encode(default, 70000))


def test_rl_encoding_keeps_fixed_rope_adjustments():
    """Configs with rope_adjustments have a fixed (width-independent) factor
    and keep the library's encoding."""
    linear = _config(rope_adjustments={"factor": 2.0})
    assert type(rl_position_encoding(linear)) is LinearPositionEncoding
    adjusted = _config(
        block_size=64,
        rope_adjustments={
            "factor": 2.0,
            "original_max_seq_len": 32,
            "low_freq_factor": 1.0,
            "high_freq_factor": 4.0,
        },
    )
    assert type(rl_position_encoding(adjusted)) is AdjustedPositionEncoding
    with pytest.raises(ValueError, match="rope_adjustments"):
        NativeRoPEPositionEncoding(linear)


# --------------------------------------------------------------------------
# grpo_step keeps the rollout width in every pass
# --------------------------------------------------------------------------

PROMPT_LEN = 8
MAX_NEW_TOKENS = 24  # PROMPT_LEN + MAX_NEW_TOKENS = 32 > BLOCK_SIZE
GROUP_SIZE = 2
CACHE_LENGTH = 64  # no eviction, so decode and forward see the same keys


def _model_with_caches(native: bool):
    config = _config()
    gpt_model = _model(config, native=native)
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
    gpt_model, config = _model_with_caches(native=False)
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
    log-probs even when prompt + completion exceed block_size, under both
    encodings: every pass uses the same RoPE."""
    gpt_model, config = _model_with_caches(native=native)
    metrics = _run_step(gpt_model, config, rescore_old_logps=True)
    assert metrics["completion_len"] + PROMPT_LEN > BLOCK_SIZE
    # Measured: ~1e-7 now; 1.6e-5 for native=False with the old rescoring,
    # which reset the width to the input length
    assert metrics["logp_skew_decode_vs_forward"] < 1e-6
