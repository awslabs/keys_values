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
import math
from typing import Union

import torch

from litgpt.model import apply_rope as apply_rope_litgpt

# Opt-in fused Triton RoPE. Toggled via `set_fused_rope_enabled(True)` during
# model setup (see `SDPAArgs.fused_rope`). Falls back to eager apply_rope if
# Triton is unavailable or the input doesn't satisfy the kernel's requirements.
_USE_FUSED_ROPE = False

ContextWidthType = Union[int, torch.Tensor]

ConstantOrVector = Union[float, torch.Tensor]


def set_fused_rope_enabled(enabled: bool):
    global _USE_FUSED_ROPE
    _USE_FUSED_ROPE = enabled


# ROPE: YaRN (Yet another RoPE extensioN) scaling function for extended context
def yarn_get_mscale(scale=1, mscale=1):
    if scale <= 1:
        return 1.0
    return 0.1 * mscale * math.log(scale) + 1.0


# Find correction range based on rotation counts
# Inverse dimension formula to find dimension based on number of rotations
def yarn_find_correction_dim(
    num_rotations: float,
    n_elem: int,
    base: int,
    max_position_embeddings: int,
):
    return (
        n_elem * math.log(max_position_embeddings / (num_rotations * 2 * math.pi))
    ) / (2 * math.log(base))


def yarn_find_correction_range(
    low_rot: float,
    high_rot: float,
    n_elem: int,
    base: int,
    max_position_embeddings: int,
    truncate: bool,
):
    """Find dimension range bounds based on rotations"""
    low = yarn_find_correction_dim(low_rot, n_elem, base, max_position_embeddings)
    high = yarn_find_correction_dim(high_rot, n_elem, base, max_position_embeddings)
    if truncate:
        low = math.floor(low)
        high = math.ceil(high)
    return max(low, 0), min(high, n_elem - 1)


def yarn_linear_ramp_factor(
    min: float,
    max: float,
    dim: int,
    device: torch.device,
) -> torch.Tensor:
    if min == max:
        max += 0.001  # Prevent singularity

    linear_func = (torch.arange(dim, dtype=torch.float32, device=device) - min) / (
        max - min
    )
    ramp_func = torch.clamp(linear_func, 0, 1)
    return ramp_func


def get_cos_sin_for_rope(
    indices: torch.Tensor,
    n_elem: int,
    device: torch.device | None = None,
    base: int = 10000,
    condense_ratio: int = 1,
    extra_config: dict | None = None,
    rope_local_base_freq: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Adapted from `litgpt.model.build_rope_cache`. Here, we create `cos, sin`
    for token positions in `indices` on demand. In contrast,
    `litgpt.model.build_rope_cache` is obtained by passing
    `indices = torch.arange(seq_len)` here.

    Args:
        indices: Token position indices. Consecutive range of int values
        n_elem (int): Number of elements (head dimension).
        device (torch.device, optional): Device for tensor allocations.
        base (int, optional): Base for computing inverse frequencies.
        condense_ratio (int, optional): Ratio to condense the position indices.
        extra_config (dict, optional): Configuration parameters for frequency adjustments (used by Llama 3.1 and 3.2)

    Returns:
        Tuple[torch.Tensor, torch.Tensor]: Cosine and sine values for RoPE.
            Shapes are `(indices.numel(), n_elem)`.

    """
    # Compute the inverse frequencies theta
    theta = 1.0 / (base ** (torch.arange(0, n_elem, 2, device=device).float() / n_elem))
    # Initialize attention scaling factor (modified for YaRN)
    attention_scaling = 1.0
    if extra_config is not None:
        factor = extra_config["factor"]
        # Check YaRN first (has beta_fast, beta_slow)
        if "beta_fast" in extra_config or "beta_slow" in extra_config:
            # YaRN-style RoPE scaling
            beta_fast = extra_config.get("beta_fast")
            beta_slow = extra_config.get("beta_slow")
            if beta_fast is None or beta_slow is None:
                raise ValueError(
                    "extra_config must have both 'beta_fast' and 'beta_slow', or none"
                )
            original_max_seq_len = extra_config.get("original_max_seq_len")
            if original_max_seq_len is None:
                raise ValueError(
                    "If extra_config has 'beta_fast', 'beta_slow', then "
                    "'original_max_seq_len' must also be provided."
                )
            # Calculate attention scaling factor based on mscale and mscale_all_dim
            mscale = extra_config.get("mscale")
            mscale_all_dim = extra_config.get("mscale_all_dim")
            if mscale is not None and mscale_all_dim is not None:
                attention_scaling = yarn_get_mscale(factor, mscale) / yarn_get_mscale(
                    factor, mscale_all_dim
                )
            else:
                attention_scaling = yarn_get_mscale(factor)

            # Create two frequency sets: extrapolation (unscaled) and interpolation (scaled)
            # Note on variable naming: "interpolation" comes from the original technique, where we interpolate the position IDs
            # to expand the possible context length. In other words, interpolation = apply scaling factor.
            theta_extrapolation = theta
            theta_interpolation = theta / factor

            low_dim, high_dim = yarn_find_correction_range(
                low_rot=beta_fast,
                high_rot=beta_slow,
                n_elem=n_elem,
                base=base,
                max_position_embeddings=original_max_seq_len,
                truncate=extra_config.get("truncate", True),
            )

            # Create linear ramp factor for blending
            theta_interpolation_factor = yarn_linear_ramp_factor(
                min=low_dim,
                max=high_dim,
                dim=n_elem // 2,
                device=device,
            )

            # Blend extrapolation and interpolation frequencies
            theta = (
                theta_interpolation * theta_interpolation_factor
                + theta_extrapolation * (1 - theta_interpolation_factor)
            )
        elif "original_max_seq_len" in extra_config:
            # Llama3-style RoPE scaling
            orig_context_len = extra_config["original_max_seq_len"]
            low_freq_factor = extra_config.get("low_freq_factor")
            high_freq_factor = extra_config.get("high_freq_factor")
            if low_freq_factor is None or high_freq_factor is None:
                raise ValueError(
                    "If extra_config has 'original_max_seq_len', it must have "
                    "both 'low_freq_factor' and 'high_freq_factor'"
                )

            wavelen = 2 * torch.pi / theta
            ratio = orig_context_len / wavelen
            smooth_factor = (ratio - low_freq_factor) / (
                high_freq_factor - low_freq_factor
            )
            smooth_factor = torch.clamp(smooth_factor, min=0.0, max=1.0)

            # Compute adjusted_theta without masked indexing
            theta = (1 - smooth_factor) * (
                theta / factor
            ) + smooth_factor * theta
        else:
            # Linear scaling fallback
            theta = theta / factor

    seq_idx = indices.to(device=device, dtype=torch.float32) / condense_ratio
    # Calculate the product of position index and $\theta_i$
    idx_theta = torch.outer(seq_idx, theta).repeat(1, 2)
    # If `n_elem` is odd, the final dimension of `idx_theta` has size
    # `n_elem + 1`, so need to cut something off.
    # Due to a current bug in Hugging Face, in the case `n_elem == 1`, we leave
    # `idx_theta`, `cos`, `sin` as is. Things work out in `apply_rope` due to
    # broadcasting. If we shorten `idx_theta`, unit tests comparing to
    # Hugging Face fail.
    # https://github.com/huggingface/transformers/issues/35233
    if idx_theta.shape[-1] > n_elem > 1:
        idx_theta = idx_theta[..., :n_elem]

    # if rope_local_base_freq is given, have a separate rope value for local embedding
    # For now, we use default RoPE for local embedding
    if rope_local_base_freq is not None:
        local_theta = 1.0 / (
            rope_local_base_freq
            ** (torch.arange(0, n_elem, 2, device=device).float() / n_elem)
        )
        local_idx_theta = torch.outer(seq_idx, local_theta)
        local_idx_theta = local_idx_theta.repeat(1, 2)
        if local_idx_theta.shape[-1] > n_elem > 1:
            local_idx_theta = local_idx_theta[..., :n_elem]
        idx_theta = torch.stack((idx_theta, local_idx_theta), dim=-1)

    cos = torch.cos(idx_theta) * attention_scaling
    sin = torch.sin(idx_theta) * attention_scaling
    return cos, sin


def apply_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    if _USE_FUSED_ROPE:
        from keys_values.fused.fused_rope import fused_apply_rope, can_use_fused_rope

        if can_use_fused_rope(x, cos, sin):
            return fused_apply_rope(x, cos, sin)
    return apply_rope_litgpt(x=x, cos=cos, sin=sin)
