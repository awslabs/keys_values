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
Position encoding for the RL drivers.

The library default for a config without ``rope_adjustments`` (e.g. Qwen3 in
litgpt) is :class:`LinearPositionEncoding` with a *dynamic* factor
``max(1, width / block_size)``, where ``width`` is the last value passed to
``gpt_model.set_max_seq_length``. The factor divides every RoPE frequency, so
a width above ``block_size`` (40960 for Qwen3) interpolates ALL positions,
including those of short sequences: on Qwen3-0.6B, the logits of a 64-token
prompt differ by up to 6.8 between widths 4096 and 70000. Rollouts and eval
run at width ``P + max_new_tokens`` (``grpo_step`` keeps it in the gradient
and rescoring passes), so above ``block_size`` every phase ran with the
interpolated frequencies.

Qwen documents YaRN (static factor 4, ``original_max_position_embeddings``
32768) for contexts beyond 32k. keys_values has no HF-equivalent YaRN path for
Qwen3: :class:`YaRNPositionEncoding` uses a dynamic factor and the
Llama-3-style frequency ramp, the ``beta_fast`` / ``beta_slow`` branch of
:func:`get_cos_sin_for_rope` is not reachable from any
:class:`PositionEncoding`, and litgpt's Qwen3 configs carry no
``rope_adjustments``. So the RL drivers use standard RoPE at every width
(:class:`NativeRoPEPositionEncoding`): unchanged up to ``block_size``, and
plain RoPE extrapolation beyond it. Rollout, gradient pass and eval then use
the same encoding regardless of the width each phase sets.
"""

from typing import Optional

import torch

from keys_values.config import Config
from keys_values.pos_encoding import (
    LinearPositionEncoding,
    PositionEncoding,
    position_encoding_factory,
)
from keys_values.rope_utils import ConstantOrVector


class NativeRoPEPositionEncoding(LinearPositionEncoding):
    """
    Standard RoPE with the model's ``rope_base`` at every context width: no
    position interpolation, whatever ``set_context_width`` receives. Positions
    beyond ``config.block_size`` are extrapolated.

    """

    def __init__(self, config: Config, device: Optional[torch.device] = None):
        if config.rope_adjustments is not None:
            raise ValueError(
                "NativeRoPEPositionEncoding is for configs without "
                "rope_adjustments; use position_encoding_factory(config)"
            )
        super().__init__(config, device)

    def _factor(self) -> ConstantOrVector:
        return 1.0


def rl_position_encoding(config: Config) -> PositionEncoding:
    """
    Position encoding for RL training and evaluation. Configs with
    ``rope_adjustments`` keep the library's encoding (its factor is fixed, so
    it does not depend on the width); configs without get
    :class:`NativeRoPEPositionEncoding` instead of the width-dependent linear
    interpolation.

    The model needs it, e.g. ``mha_kwargs["pos_encoding"] = ...`` on the
    kwargs of ``get_mha_and_cache_kwargs`` before ``GPT(config,
    **mha_kwargs)``: RoPE is applied by ``gpt_model.mha`` in every phase
    (decode, the fast single-token graph, chunked gradient cells, dense
    baseline). The caches' own MHA objects use their encoding for the SDPA
    scale only, which is ``1 / sqrt(head_size)`` either way.
    """
    if config.rope_adjustments is not None:
        return position_encoding_factory(config)
    return NativeRoPEPositionEncoding(config)
