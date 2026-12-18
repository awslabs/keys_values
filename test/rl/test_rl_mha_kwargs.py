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
MHA and KV cache kwargs of the RL drivers in `examples/rl`
(`keys_values.rl.grpo.rope.rl_mha_and_cache_kwargs`): standard RoPE at every
width (#204), one encoding object for the model and the caches.
"""

import re
from pathlib import Path

import pytest
import torch

from keys_values.config import Config
from keys_values.finetune.args import KVCacheArgs, SDPAArgs
from keys_values.kvcache.new.factory import KVCacheFactory
from keys_values.model import GPT
from keys_values.rl.grpo.rope import (
    NativeRoPEPositionEncoding,
    rl_mha_and_cache_kwargs,
    rl_position_encoding,
)

EXAMPLES_RL = Path(__file__).resolve().parents[2] / "examples" / "rl"

# Drivers that configure attention for model and caches
RL_DRIVERS = [
    "grpo_helmet.py",
    "grpo_helmet_crosseval.py",
    "grpo_longctx.py",
    "grpo_longproc.py",
    "grpo_rlvr.py",
    "longqa_quality.py",
    "sft_helmet.py",
]

CACHE_NAME = "dense-default"
CACHE_LENGTH = 64
SEQ_LEN = 12


def _tiny_qwen3_config() -> Config:
    # Qwen3 RoPE (block_size 40960, rope_base 1e6, no rope_adjustments) on a
    # tiny model
    config = Config.from_name(
        "Qwen3-0.6B",
        n_layer=2,
        n_head=4,
        n_query_groups=2,
        n_embd=64,
        head_size=16,
        intermediate_size=64,
        vocab_size=128,
        padded_vocab_size=128,
    )
    assert config.block_size == 40960 and config.rope_adjustments is None
    return config


def _kwargs(config, **kwargs):
    kv_cache = KVCacheArgs(
        name=CACHE_NAME,
        cache_length=CACHE_LENGTH,
        chunk_size=8,
        cache_kwargs={},
    )
    sdpa = SDPAArgs(
        flex_attention=False,
        flex_extend_kv=False,
        flashinfer_attention=False,
    )
    mha_kwargs = rl_mha_and_cache_kwargs(
        config=config, kv_cache=kv_cache, sdpa=sdpa, **kwargs
    )
    return mha_kwargs, kv_cache.cache_kwargs


def _model_with_caches(config, mha_kwargs, cache_kwargs):
    torch.set_default_dtype(torch.float32)
    torch.manual_seed(0)
    with torch.device("cpu"):
        gpt_model = GPT(config, **mha_kwargs)
        gpt_model.apply(gpt_model._init_weights)
    gpt_model.assign_kv_caches(
        KVCacheFactory.create(
            gpt_model=gpt_model,
            name=CACHE_NAME,
            max_batch_size=1,
            cache_length=CACHE_LENGTH,
            dtype=torch.float32,
            cache_kwargs=cache_kwargs,
        )
    )
    return gpt_model


def test_rl_mha_kwargs_share_native_rope_with_caches():
    config = _tiny_qwen3_config()
    mha_kwargs, cache_kwargs = _kwargs(config)
    pos_encoding = mha_kwargs["pos_encoding"]
    assert isinstance(pos_encoding, NativeRoPEPositionEncoding)
    assert cache_kwargs["pos_encoding"] is pos_encoding
    gpt_model = _model_with_caches(config, mha_kwargs, cache_kwargs)
    assert gpt_model.mha.pos_encoding is pos_encoding
    for kv_cache in gpt_model.get_kv_caches():
        assert kv_cache.mha.pos_encoding is pos_encoding


def test_rl_mha_kwargs_use_given_encoding():
    """Drivers that create the model before the caches pass its encoding."""
    config = _tiny_qwen3_config()
    pos_encoding = rl_position_encoding(config)
    mha_kwargs, cache_kwargs = _kwargs(config, pos_encoding=pos_encoding)
    assert mha_kwargs["pos_encoding"] is pos_encoding
    assert cache_kwargs["pos_encoding"] is pos_encoding


@pytest.mark.parametrize("with_caches", [False, True])
def test_rl_mha_kwargs_logits_independent_of_width(with_caches):
    """Logits of a short sequence are identical at widths 4096 and 70000
    (> block_size 40960, where the library default interpolates)."""
    config = _tiny_qwen3_config()
    mha_kwargs, cache_kwargs = _kwargs(config)
    gpt_model = _model_with_caches(config, mha_kwargs, cache_kwargs)
    if not with_caches:
        gpt_model.clear_kv_caches()
    torch.manual_seed(1)
    idx = torch.randint(0, config.vocab_size, (1, SEQ_LEN))
    outs = []
    with torch.no_grad():
        for width in (4096, 70000):
            gpt_model.set_max_seq_length(width)
            if with_caches:
                gpt_model.reset()
            outs.append(gpt_model(idx))
    assert torch.equal(outs[0], outs[1])


@pytest.mark.parametrize("name", RL_DRIVERS)
def test_rl_drivers_use_rl_mha_kwargs(name):
    """Each driver builds its MHA and cache kwargs with the shared helper,
    and a model created without them gets the RL encoding."""
    source = (EXAMPLES_RL / name).read_text()
    assert "get_mha_and_cache_kwargs(" not in source
    assert source.count("rl_mha_and_cache_kwargs(") == 1
    for call in re.findall(r"\bGPT(?:LoRA)?\(config[^\n]*", source):
        assert "**mha_kwargs" in call or "rl_position_encoding(config)" in call
