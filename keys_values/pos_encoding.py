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
from dataclasses import replace
import math
from typing import Optional, Dict, Any, Literal, Tuple

import torch

from keys_values.attention.attention_utils import (
    InputPosType,
    range_from_input_pos,
)
from keys_values.config import Config
from keys_values.rope_utils import (
    apply_rope,
    get_cos_sin_for_rope,
    ContextWidthType,
    ConstantOrVector,
)

DEFAULT_YARN_ALPHA = 1.0

DEFAULT_YARN_BETA = 32.0


class PositionEncoding:
    """
    Base class for RoPE position encoding techniques which adapt to the current
    context width.

    """

    def __call__(
        self,
        x: torch.Tensor,
        input_pos: InputPosType,
        block_idx: int,
        **kwargs,
    ) -> torch.Tensor:
        """
        Encodes `x` (queries, keys) corresponding to token positions
        `range(input_pos, input_pos + x_len)`, where `x_len = x.shape[2]`.

        Note: If to be used inside a compiled graph where `input_pos` is an
        input tensor, `input_pos` has type `Tuple[torch.Tensor, bool]`, see
        comments for `InputPosType`.

        Args:
            x (torch.Tensor): Input tensor, shape
                `(batch_size, n_head, x_len, n_elem)`, where
                `n_elem <= head_size`
            input_pos (int): Determines token positions
            block_idx (int): Index of layer. Allows for encodings dependent on
                the layer

        Returns:
            Position encoded tensor, same shape as `x`

        """
        raise NotImplementedError

    def sdpa_scale_factor(self) -> ConstantOrVector:
        """
        Returns:
            Scale factor to be used in scaled dot product attention. Inner
            products between queries and keys are multiplied with this factor
            before the softmax.

        """
        raise NotImplementedError

    @property
    def context_width(self) -> torch.Tensor:
        """
        Returns:
            Current context width

        """
        raise NotImplementedError

    def set_context_width(self, width: ContextWidthType):
        """
        Args:
            width: Context width to which position encoding should be
                adapted to.

        """
        raise NotImplementedError

    @property
    def device(self) -> Optional[torch.device]:
        raise NotImplementedError


class LinearPositionEncoding(PositionEncoding):
    """
    Implements linear interpolation with a fixed scale factor and a fixed
    attention scale factor, as used (for example) in Gemma-2 and Gemma-3.

    """

    def __init__(
        self,
        config: Config,
        device: Optional[torch.device] = None,
    ):
        """
        Fixed scale factor in `config.rope_adjustments['factor']`, fixed
        attention scale factor in `config.attention_scores_scalar`. Supports
        `config.rope_local_base_freq`, `config.rope_indices`.

        Args:
            config (Config): Configuration of model
            device (Optional[torch.device]): Device for state

        """
        self.rope_base = config.rope_base
        self.n_elem = config.rope_n_elem
        self.rope_local_base_freq = config.rope_local_base_freq
        self.rope_indices = config.rope_indices
        self._fixed_factor = None
        self.train_context_width = None
        if config.rope_adjustments is not None:
            self._fixed_factor = config.rope_adjustments.get("factor")
            if self._fixed_factor is None:
                raise ValueError("config.rope_adjustments must include 'factor'")
            self.train_context_width = config.rope_adjustments.get(
                "original_max_seq_len"
            )
        if self.train_context_width is None:
            self.train_context_width = config.block_size
        if device is None:
            device = torch.get_default_device()
        self._device = device
        if config.attention_scores_scalar is not None:
            temp = config.attention_scores_scalar
        else:
            temp = config.head_size
        self._sdpa_scale_factor = 1.0 / math.sqrt(temp)
        # Keeping `context_width` as tensor instead of scalar is important to
        # prevent graph breaks in `torch.compile`
        self._context_width = torch.tensor(
            [config.block_size],
            dtype=torch.int32,
            device=device,
        )

    @property
    def context_width(self) -> torch.Tensor:
        return self._context_width

    def set_context_width(self, width: ContextWidthType):
        self._context_width[:] = width

    def sdpa_scale_factor(self) -> ConstantOrVector:
        return self._sdpa_scale_factor

    @property
    def device(self) -> Optional[torch.device]:
        return self._device

    def _factor(self) -> ConstantOrVector:
        if self._fixed_factor is not None:
            return self._fixed_factor
        else:
            return torch.maximum(
                self.context_width / self.train_context_width,
                torch.ones_like(self.context_width),
            )

    def _cos_sin_extra_config(self) -> Dict[str, Any]:
        return {"factor": self._factor()}

    def __call__(
        self,
        x: torch.Tensor,
        input_pos: InputPosType,
        block_idx: int,
        **kwargs,
    ) -> torch.Tensor:
        if x.ndim < 2 or x.shape[-1] != self.n_elem:
            raise ValueError(
                f"x.shape = {x.shape}, must be at least 2D, and last dimension must be {self.n_elem}"
            )
        x_len = x.shape[-2]
        if self._context_width.device != x.device:
            self._context_width = self._context_width.to(device=x.device)
        input_pos_explicit = not isinstance(input_pos, tuple)
        self._device = x.device
        if not input_pos_explicit:
            input_pos = input_pos[0]
            indices = range_from_input_pos(
                input_pos,
                a=0,
                b=x_len,
                device=self._device,
                dtype=input_pos.dtype,
            )
        else:
            indices = torch.arange(
                input_pos,
                input_pos + x_len,
                device=self._device,
                dtype=torch.int32,
            )
        cos, sin = get_cos_sin_for_rope(
            indices,
            n_elem=self.n_elem,
            device=self._device,
            base=self.rope_base,
            extra_config=self._cos_sin_extra_config(),
            rope_local_base_freq=self.rope_local_base_freq,
        )
        if self.rope_local_base_freq is not None:
            ind = self.rope_indices[block_idx]
            cos = cos[:, :, ind]
            sin = sin[:, :, ind]
        cos = cos.unsqueeze(0)
        sin = sin.unsqueeze(0)
        debug_intermediates = kwargs.get("debug_intermediates")
        if debug_intermediates is not None:
            debug_intermediates(
                value=cos,
                postfix="_rope_cos",
            )
            debug_intermediates(
                value=sin,
                postfix="_rope_sin",
            )
        return apply_rope(x=x, cos=cos, sin=sin)


# TODO: Remove this class. It is replaced by :class:`StaticYaRNPositionEncoding`
class AdjustedPositionEncoding(LinearPositionEncoding):
    """
    Implements non-dynamic "adjusted RoPE", given by setting fields
    "factor", "original_max_seq_len", "low_freq_factor", "high_freq_factor" in
    `config.rope_adjustments`. Calling :meth:`set_context_width` does not
    scale the encoding, different to :class:`YaRNPositionEncoding`.

    """

    def __init__(
        self,
        config: Config,
        device: Optional[torch.device] = None,
    ):
        """
        The pre-training context width must be `config.block_size`, the
        RoPE base b used during training must be `config.rope_base`.

        Args:
            config (Config): Configuration of model

        """
        super().__init__(config, device)
        if config.rope_adjustments is None:
            raise ValueError("config.rope_adjustments must be given")
        self.train_context_width = config.rope_adjustments.get("original_max_seq_len")
        if self.train_context_width is None:
            raise ValueError(
                "Must have config.rope_adjustments['original_max_seq_len']"
            )
        assert self._fixed_factor is not None  # Sanity check
        alpha = config.rope_adjustments.get("low_freq_factor")
        beta = config.rope_adjustments.get("high_freq_factor")
        if alpha is None:
            alpha = DEFAULT_YARN_ALPHA
        if beta is None:
            beta = DEFAULT_YARN_BETA
        if not (0 < alpha < beta):
            raise ValueError(
                f"alpha = {alpha}, beta = {beta}: Must be 0 < alpha < beta"
            )
        self.alpha = alpha
        self.beta = beta
        if config.attention_scores_scalar is not None:
            temp = config.attention_scores_scalar
        else:
            temp = config.head_size
        self._sdpa_scale_factor = 1.0 / math.sqrt(temp)
        self.set_context_width(int(self._fixed_factor * self.train_context_width))

    def _cos_sin_extra_config(self) -> Dict[str, Any]:
        return {
            **super()._cos_sin_extra_config(),
            "original_max_seq_len": self.train_context_width,
            "low_freq_factor": self.alpha,
            "high_freq_factor": self.beta,
        }


class DynamicYaRNPositionEncoding(LinearPositionEncoding):
    """
    Implements dynamic YaRN, as detailed in:

        Peng, B. etal.
        YaRN: Efficient Context Window Extension of Large Language Models
        ICLR 2024

    """

    def __init__(
        self,
        config: Config,
        original_max_seq_len: Optional[int] = None,
        alpha: Optional[float] = None,
        beta: Optional[float] = None,
        device: Optional[torch.device] = None,
    ):
        """
        The pre-training context width must be `config.block_size`, the
        RoPE base b used during training must be `config.rope_base`.

        If `config.rope_adjustments` is given, parameters are taken from
        there. In this case, `alpha`, `beta` must not be given.

        Args:
            config (Config): Configuration of model
            alpha (float): YaRN parameter, must have `0 < alpha < beta`
            beta (float): YaRN parameter, must have `0 < alpha < beta`

        """
        super().__init__(config, device)
        self.head_size = config.head_size
        if config.attention_scores_scalar is not None:
            print(
                "You have set config.attention_scores_scalar. This is not "
                "supported, since for YaRN the scale_factor is determined by "
                "the position encoding. The value will be ignored."
            )
        factor = None
        if config.rope_adjustments is not None:
            _alpha = config.rope_adjustments.get("low_freq_factor")
            if _alpha is not None:
                if alpha is not None and alpha != _alpha:
                    raise ValueError(
                        "Cannot have config.rope_adjustments['low_freq_factor'] and alpha"
                    )
                alpha = _alpha
            _beta = config.rope_adjustments.get("high_freq_factor")
            if _beta is not None:
                if beta is not None and beta != _beta:
                    raise ValueError(
                        "Cannot have config.rope_adjustments['high_freq_factor'] and beta"
                    )
                beta = _beta
            if original_max_seq_len is None:
                original_max_seq_len = config.rope_adjustments.get(
                    "original_max_seq_len"
                )
            factor = config.rope_adjustments.get("factor")
            if factor is not None:
                print(
                    "You have set config.rope_adjustments['factor']. For YaRN, "
                    "the scale factor is dynamic. Value here will be used to "
                    "initialize context_width, but will be updated with each "
                    "call of set_context_width."
                )
        if original_max_seq_len is not None:
            self.train_context_width = original_max_seq_len
        if factor is not None:
            self.set_context_width(int(factor * self.train_context_width))
        if alpha is None:
            alpha = DEFAULT_YARN_ALPHA
        if beta is None:
            beta = DEFAULT_YARN_BETA
        if not (0 < alpha < beta):
            raise ValueError(
                f"alpha = {alpha}, beta = {beta}: Must be 0 < alpha < beta"
            )
        self.alpha = alpha
        self.beta = beta
        self._sdpa_scale_factor = None
        self._fixed_factor = None

    def _cos_sin_extra_config(self) -> Dict[str, Any]:
        return {
            **super()._cos_sin_extra_config(),
            "original_max_seq_len": self.train_context_width,
            "low_freq_factor": self.alpha,
            "high_freq_factor": self.beta,
        }

    def sdpa_scale_factor(self) -> ConstantOrVector:
        factor = self._factor()
        if not isinstance(factor, torch.Tensor):
            sqrt_inv_t = 0.1 * math.log(factor) + 1.0
        else:
            sqrt_inv_t = 0.1 * factor.log() + 1.0
        return sqrt_inv_t * sqrt_inv_t / math.sqrt(self.head_size)


def _config_and_extra_config_for_static_yarn(
    config: Config,
    factor: Optional[int],
    original_max_seq_len: Optional[int],
    beta_slow: Optional[float],
    beta_fast: Optional[float],
    truncate: Optional[bool],
    mscale: Optional[float],
    mscale_all_dim: Optional[float],
) -> Tuple[Config, Dict[str, Any]]:
    _orig_factor = factor
    has_rope_adjustments = config.rope_adjustments is not None
    if factor is None and has_rope_adjustments:
        factor = config.rope_adjustments.get("factor")
    if factor is None:
        raise ValueError(
            "For static YaRN, factor must be provided directly or via "
            "config.rope_adjustments['factor']"
        )
    if original_max_seq_len is None and has_rope_adjustments:
        original_max_seq_len = config.rope_adjustments.get("original_max_seq_len")
    if original_max_seq_len is None:
        raise ValueError(
            "For static YaRN, original_max_seq_len must be provided directly or via "
            "config.rope_adjustments['original_max_seq_len']"
        )
    if beta_slow is None and has_rope_adjustments:
        beta_slow = config.rope_adjustments.get("low_freq_factor")
    if beta_slow is None:
        beta_slow = DEFAULT_YARN_ALPHA
    if beta_fast is None and has_rope_adjustments:
        beta_fast = config.rope_adjustments.get("high_freq_factor")
    if beta_fast is None:
        beta_fast = DEFAULT_YARN_BETA
    if truncate is None:
        truncate = True
    extra_config = dict(
        factor=factor,
        original_max_seq_len=original_max_seq_len,
        beta_slow=beta_slow,
        beta_fast=beta_fast,
        truncate=truncate,
        mscale=mscale,
        mscale_all_dim=mscale_all_dim,
    )
    _config = config
    if _orig_factor is not None:
        if not has_rope_adjustments:
            _config = replace(config, rope_adjustments=dict(factor=_orig_factor))
        elif config.rope_adjustments.get("factor") != _orig_factor:
            _config = replace(
                config,
                rope_adjustments={**config.rope_adjustments, "factor": _orig_factor},
            )
    return _config, extra_config


class StaticYaRNPositionEncoding(LinearPositionEncoding):
    """
    Implements static YaRN, as implemented in Hugging Face
    `transformers.src.transformers.modeling_rope_utils._compute_yarn_parameters`.

    Note: We use the Hugging Face namings. What is `alpha`, `beta` in
    :class:`DynamicYaRNPositionEncoding`, is `beta_slow`, `beta_fast` here.
    """

    def __init__(
        self,
        config: Config,
        factor: Optional[int] = None,
        original_max_seq_len: Optional[int] = None,
        beta_slow: Optional[float] = None,
        beta_fast: Optional[float] = None,
        truncate: Optional[bool] = None,
        mscale: Optional[float] = None,
        mscale_all_dim: Optional[float] = None,
        device: Optional[torch.device] = None,
    ):
        """
        The pre-training context width must be `config.block_size`, the
        RoPE base b used during training must be `config.rope_base`.

        If `config.rope_adjustments` is given, parameters are taken from
        there. However, other arguments to the constructor overwrite
        values in `config.rope_adjustments`.

        Args:
            config (Config): Configuration of model
            factor: Overwrites `config.rope_adjustments["factor"]`
            original_max_seq_len: Overwrites `config.rope_adjustments["original_max_seq_len"]`
            beta_slow: Overwrites `config.rope_adjustments["low_freq_factor"]`
            beta_fast: Overwrites `config.rope_adjustments["high_freq_factor"]`
            truncate: Parameter for `extra_config`. Defaults to `True`
            mscale: Parameter for `extra_config`
            mscale_all_dim: Parameter for `extra_config`

        """
        config, extra_config = _config_and_extra_config_for_static_yarn(
            config=config,
            factor=factor,
            original_max_seq_len=original_max_seq_len,
            beta_slow=beta_slow,
            beta_fast=beta_fast,
            truncate=truncate,
            mscale=mscale,
            mscale_all_dim=mscale_all_dim,
        )
        super().__init__(config, device)
        self.extra_config = extra_config
        self.head_size = config.head_size
        if config.attention_scores_scalar is not None:
            print(
                "You have set config.attention_scores_scalar. This is not "
                "supported, since for YaRN the scale_factor is determined by "
                "the position encoding. The value will be ignored."
            )

    def _cos_sin_extra_config(self) -> Dict[str, Any]:
        return self.extra_config


YARN_VARIANTS = ("none", "dynamic", "static")


def position_encoding_factory(
    config: Config,
    yarn_variant: Literal["none", "dynamic", "static"] = "none",
    **kwargs,
) -> PositionEncoding:
    if yarn_variant not in YARN_VARIANTS:
        raise ValueError(
            f"yarn_variant {yarn_variant} is not supported (must be in {YARN_VARIANTS})"
        )
    if yarn_variant == "dynamic":
        return DynamicYaRNPositionEncoding(config, **kwargs)
    elif yarn_variant == "static":
        return StaticYaRNPositionEncoding(config, **kwargs)
    else:
        factor = kwargs.pop("factor", None)
        if factor is None and config.rope_adjustments is not None:
            factor = config.rope_adjustments.get("factor")
        original_max_seq_len = kwargs.pop("original_max_seq_len", None)
        if original_max_seq_len is not None and config.rope_adjustments is not None:
            original_max_seq_len = config.rope_adjustments.get("original_max_seq_len")
        if factor is not None and original_max_seq_len is not None:
            _config, _ = _config_and_extra_config_for_static_yarn(
                config=config,
                factor=factor,
                original_max_seq_len=original_max_seq_len,
                beta_slow=None,
                beta_fast=None,
                truncate=None,
                mscale=None,
                mscale_all_dim=None,
            )
        else:
            _config = config
        return LinearPositionEncoding(_config, **kwargs)
