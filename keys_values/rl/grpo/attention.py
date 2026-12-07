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
SDPA arguments of the GRPO gradient cells.

The RL drivers configure attention with the library's
:func:`keys_values.finetune.longcontext_full.get_mha_and_cache_kwargs`, so
:meth:`MultiHeadSelfAttention._sdpa_mode` picks the kernel per call (PyTorch
SDPA for prefill, FlashInfer for chunks that need attention weights,
FlexAttention otherwise), and the compiled fast single-token graph
(:mod:`keys_values.generate.fast_infer`) uses FlexAttention with the MHA's
``kv_lens``. This module only adds what the gradient pass needs on top.

The chunked backward (:class:`TrainingAttnWeightsReplayCache`) selects
FlexAttention iff its MHA has ``flexatt_args`` (``select_sdpa_mode``), and
otherwise query-padded PyTorch SDPA, whose K-long output per C-long chunk is
the K^2/C memory term. The cells must not inherit the MHA's ``kv_lens``: the
``ext-*`` annotations record the shape of the key/value tensor the compiled
graph saves, and ``apply_ext_annotation`` undoes reorder and GQA expansion
but not ``kv_len`` padding. :func:`gradient_train_cache_kwargs` therefore
gives them their own arguments (``kv_lens=None``), which
:func:`gradient_mha` applies to a shallow copy of ``kv_cache.mha``.
"""

from typing import Any, Dict

import torch

from keys_values.attention.base import (
    SDPA_IMPL_EAGER_BLOCKS,
    SDPA_IMPL_FLEXATTENTION,
    SDPA_IMPL_QPADDED_PYTORCH,
)
from keys_values.attention.flex_attention import FlexAttentionArgs, choose_q_lens
from keys_values.kvcache.base import DefaultKVCache
from keys_values.kvcache.gradient.train_attn_weights_replay import (
    gradient_mha,
    select_sdpa_mode,
)
from keys_values.model import GPT

# Names of the SDPA modes a gradient cell can select (`select_sdpa_mode`)
SDPA_MODE_NAMES = {
    SDPA_IMPL_FLEXATTENTION: "flexattention",
    SDPA_IMPL_QPADDED_PYTORCH: "qpadded-pytorch",
    SDPA_IMPL_EAGER_BLOCKS: "eager-blocks",
}


def gradient_train_cache_kwargs(
    chunk_size: int,
    device: torch.device,
    num_q_lens: int = 4,
) -> Dict[str, Any]:
    """
    ``train_cache_kwargs`` for :class:`LongContextGradientModel` (via
    :func:`grpo_step`): FlexAttention in the gradient cells on CUDA.

    The arguments are ``q_lens = choose_q_lens(chunk_size, num_q_lens)``, so
    the last, shorter chunk of a sequence is padded to a bucket instead of
    compiling a graph per length, and ``kv_lens=None`` (see the module
    docstring). Without ``kv_lens`` the cells see ``kv_len = K`` once the
    cache is full and ``prefill + i*C`` while it fills, so the compile count
    is bounded by about ``(K/C + 1) * 2`` graphs per batch size.
    ``extend_kv=False``: Flex handles GQA natively, and ``FlexAttnManager``
    falls back to expansion for graphs after the first (issue #34). The
    dynamo cache limits these graphs need are raised by
    ``get_mha_and_cache_kwargs`` (``SDPAArgs.dynamo_cache_size_limit``).

    Args:
        chunk_size: Gradient chunk size, anchors the Flex ``q_lens``.
        device: Flex needs CUDA; on CPU the result is empty (query-padded).
        num_q_lens: Number of anchor ``q_len`` values for Flex compilation.

    Returns:
        ``{"flexatt_args": FlexAttentionArgs(...)}`` on CUDA, ``{}`` otherwise.
    """
    if device.type != "cuda":
        return {}
    return {
        "flexatt_args": FlexAttentionArgs(
            extend_kv=False,
            q_lens=choose_q_lens(chunk_size=chunk_size, num_q_lens=num_q_lens),
            kv_lens=None,
            forward_return_lse=False,
        )
    }


def gradient_sdpa_mode_name(
    gpt_model: GPT,
    train_cache_kwargs: Dict[str, Any],
) -> str:
    """
    Name of the SDPA mode the gradient cells of `gpt_model` select, given
    `train_cache_kwargs` (see :func:`gradient_train_cache_kwargs`). Mirrors
    the choice in :class:`TrainingAttnWeightsReplayCache` for the first
    layer with a :class:`DefaultKVCache`.
    """
    kv_cache = next(
        (kvc for kvc in gpt_model.get_kv_caches() if isinstance(kvc, DefaultKVCache)),
        None,
    )
    if kv_cache is None:
        return "unknown"
    mha = gradient_mha(kv_cache.mha, train_cache_kwargs.get("flexatt_args"))
    mode = select_sdpa_mode(mha, mha._get_sliding_window_size(kv_cache.block_idx))
    return SDPA_MODE_NAMES.get(mode, str(mode))
