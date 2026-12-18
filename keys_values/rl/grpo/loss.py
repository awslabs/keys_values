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
GRPO loss as a KeysAndValues HeadModel.

This is the piece that lets the *policy gradient* flow through
KeysAndValues' memory-efficient gradient computation
(:class:`LongContextGradientModel`). Instead of materializing per-token
log-probs for the whole sequence and computing the GRPO loss externally
(which would require retaining activations for the full sequence), we
express the GRPO loss as a :class:`HeadModel`.

The chunked forward/backward infrastructure then computes the policy
gradient with bounded GPU memory, regardless of completion length.

The GRPO per-token loss (with ``beta=0``, the TRL default, i.e. no KL term)
is::

    ratio_t       = exp(policy_logp_t - old_logp_t)
    unclipped_t   = ratio_t * A
    clipped_t     = clip(ratio_t, 1 - eps_low, 1 + eps_high) * A
    loss_t        = -min(unclipped_t, clipped_t)

where ``A`` is the per-sequence (group-relative) advantage.

Rollout/trainer mismatch. ``old_logp`` defaults to the detached log-prob of
the gradient pass itself, so the ratio is 1. With an evicting KV cache that
is not the sampling policy: the rollout evicts after every decoded token,
the gradient pass after every ``chunk_size`` chunk, so the two see different
caches. Given the log-probs recorded during sampling (``rollout_logps`` in
:meth:`GRPOLossHeadModel.set_batch`), the head measures this gap and, with
``rollout_is_cap``, corrects it by truncated importance sampling
(TIS; Yao et al., 2025, "Your Efficient RL Framework Secretly Brings You
Off-Policy RL Training")::

    w_t     = min(exp(policy_logp_t - rollout_logp_t), C)   (detached)
    loss_t  = w_t * (-min(unclipped_t, clipped_t))

The head model
accumulates the summed loss over completion tokens; normalization is handled
by :meth:`num_target_entries` (group-mean token count, the default) or inside
:meth:`forward` (``per_sequence_norm=True``: each sequence divided by its own
token count, so a long rollout does not outweigh a short one).
"""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn.functional as F

from keys_values.config import Config
from keys_values.head_model import HeadModel


class GRPOLossHeadModel(HeadModel):
    """HeadModel computing the (clipped) GRPO policy-gradient loss.

    Before each forward pass over a batch, call :meth:`set_batch` to provide
    the per-token ``old_logps`` and per-sequence ``advantages`` for that batch.
    Then drive the chunked forward/backward via
    :class:`LongContextGradientModel`, exactly as you would with
    :class:`CrossEntropyOnLogits`.

    Parameters
    ----------
    config : Config
        Model config (used for vocab size).
    epsilon_low, epsilon_high : float
        Lower/upper clipping bounds for the importance ratio.
    temperature : float
        Sampling temperature of the rollout; the policy log-prob is computed
        under ``softmax(logits / temperature)`` to match it.
    per_sequence_norm : bool
        Default ``False``: the summed per-token loss of every sequence is
        divided by the *group-mean* valid token count (via
        :meth:`num_target_entries` with ``average_loss_per_batch=True``), so a
        rollout with 3x the tokens contributes 3x the gradient mass -- the
        length bias that drives completion-length drift at long cutoffs.
        ``True``: each sequence's per-token loss is divided by *that*
        sequence's own valid token count inside :meth:`forward` (requires the
        completion ``mask`` from :meth:`set_batch`), and
        :meth:`num_target_entries` returns ones so the downstream
        normalization is a no-op. Every sequence then contributes equal
        gradient mass regardless of its length (TRL ``loss_type="grpo"``).
    rollout_is_cap : float | None
        ``None`` (default): no correction, the loss is unchanged. A value
        ``C >= 1``: multiply every per-token loss by the detached truncated
        importance weight ``min(pi_train / pi_rollout, C)`` of the sampled
        token, where ``pi_rollout`` comes from the ``rollout_logps`` given to
        :meth:`set_batch` (no weight without them). The mismatch statistics
        (:meth:`rollout_stats`) are collected in both cases.
    """

    NAME = "grpo_loss"

    def __init__(
        self,
        config: Config,
        epsilon_low: float = 0.2,
        epsilon_high: float = 0.2,
        temperature: float = 1.0,
        per_sequence_norm: bool = False,
        rollout_is_cap: Optional[float] = None,
    ):
        super().__init__()
        if rollout_is_cap is not None and not rollout_is_cap >= 1.0:
            raise ValueError(f"rollout_is_cap={rollout_is_cap}, must be >= 1")
        self.rollout_is_cap = rollout_is_cap
        self._vocab_size = config.padded_vocab_size
        self.epsilon_low = epsilon_low
        self.epsilon_high = epsilon_high
        if temperature <= 0:
            raise ValueError(f"temperature={temperature}, must be positive")
        # The rollout samples from softmax(logits / temperature) and records
        # log-probs under that distribution (rollout.sampled_token_logprobs).
        # The policy log-prob here must use the same scaling, or the ratio
        # old/new compares two different distributions whenever T != 1.
        self.temperature = temperature
        self.per_sequence_norm = per_sequence_norm
        self._old_logps: Optional[torch.Tensor] = None
        self._advantages: Optional[torch.Tensor] = None
        self._mask: Optional[torch.Tensor] = None
        self._rollout_logps: Optional[torch.Tensor] = None
        # Sums over masked completion tokens: count, |log w|, w - 1 - log w,
        # number of tokens with w > rollout_is_cap. See `rollout_stats`.
        self._rollout_sums: Optional[torch.Tensor] = None
        self._offset = 0

    def set_batch(
        self,
        advantages: torch.Tensor,
        old_logps: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None,
        rollout_logps: Optional[torch.Tensor] = None,
    ):
        """Provide per-sequence advantages and (optionally) old log-probs.

        Parameters
        ----------
        advantages : torch.Tensor
            Shape ``(batch_size,)``. Group-relative advantage per sequence.
        old_logps : torch.Tensor | None
            Shape ``(batch_size, completion_length)``. Detached log-probs of
            the completion under the sampling (old) policy. If ``None``
            (single-epoch GRPO, the default), the old log-prob is taken to be
            ``policy_logp.detach()`` computed in the same forward pass -- so the
            importance ratio is exactly ``1`` and no separate scoring forward
            pass is needed. Provide an explicit tensor only for multi-epoch
            updates, where old and current policy genuinely differ.
        mask : torch.Tensor | None
            Optional completion mask, shape ``(batch_size, completion_length)``.
            ``1`` for real completion tokens, ``0`` for padding after an early
            stop. Masked positions contribute neither to the loss nor to the
            per-sequence token count used for normalization. If ``None``, every
            position counts.
        rollout_logps : torch.Tensor | None
            Shape ``(batch_size, completion_length)``. Log-probs of the
            sampled tokens recorded during the rollout (same temperature, full
            softmax). Used only for the rollout/trainer mismatch: statistics
            and, with ``rollout_is_cap``, the importance weight. Unlike
            ``old_logps`` they do not enter the PPO ratio.
        """
        self._advantages = advantages
        self._old_logps = old_logps
        self._mask = mask
        self._rollout_logps = rollout_logps

    def reset_rollout_stats(self):
        """Clear the statistics accumulated by :meth:`forward`."""
        self._rollout_sums = None

    def rollout_stats(self) -> Dict[str, float]:
        """Rollout/trainer mismatch over the completion tokens seen by
        :meth:`forward` since the last :meth:`reset_rollout_stats`, with
        ``log w = policy_logp - rollout_logp`` per sampled token:

        * ``rollout_logp_abs_gap``: mean ``|log w|``.
        * ``rollout_kl``: mean ``w - 1 - log w``, an unbiased estimate of
          ``KL(pi_rollout || pi_train)`` (tokens are sampled from the rollout).
        * ``rollout_is_capped_frac``: fraction of tokens with
          ``w > rollout_is_cap`` (only if the cap is set).

        Empty if no ``rollout_logps`` were given."""
        if self._rollout_sums is None:
            return {}
        count, abs_gap, kl, capped = self._rollout_sums.tolist()
        count = max(count, 1.0)
        out = {"rollout_logp_abs_gap": abs_gap / count, "rollout_kl": kl / count}
        if self.rollout_is_cap is not None:
            out["rollout_is_capped_frac"] = capped / count
        return out

    def _rollout_weight(
        self,
        policy_logp: torch.Tensor,
        start: int,
        num: int,
        mask: Optional[torch.Tensor],
    ) -> Optional[torch.Tensor]:
        """Accumulates the mismatch statistics of this chunk, returns the
        truncated importance weight (``None`` if there is no correction)."""
        if self._rollout_logps is None:
            return None
        rollout_logp = self._rollout_logps[:, start : start + num].to(
            device=policy_logp.device, dtype=torch.float32
        )
        with torch.no_grad():
            log_w = policy_logp.detach() - rollout_logp
            w = torch.exp(log_w)
            m = torch.ones_like(w) if mask is None else mask.to(torch.float32)
            capped = (
                torch.zeros((), device=w.device)
                if self.rollout_is_cap is None
                else ((w > self.rollout_is_cap).float() * m).sum()
            )
            sums = torch.stack(
                [m.sum(), (log_w.abs() * m).sum(), ((w - 1 - log_w) * m).sum(), capped]
            )
        if self._rollout_sums is None:
            self._rollout_sums = sums
        else:
            self._rollout_sums = self._rollout_sums + sums.to(self._rollout_sums.device)
        if self.rollout_is_cap is None:
            return None
        return w.clamp(max=self.rollout_is_cap)

    def needs_logits(self) -> bool:
        return True

    def forward(
        self,
        model_outputs: torch.Tensor,
        targets: Optional[torch.Tensor],
        input_pos: int,
    ) -> torch.Tensor:
        if input_pos == 0:
            self._offset = 0

        diff = self._check_model_outputs_targets(
            model_outputs,
            targets,
            final_dim=self._vocab_size,
        )
        if diff is None:
            return torch.zeros(
                model_outputs.shape[0],
                device=model_outputs.device,
                dtype=model_outputs.dtype,
            )

        if self._advantages is None:
            raise RuntimeError(
                "Call set_batch(advantages, ...) before the forward pass."
            )

        logits = model_outputs[:, diff:, :]
        num = targets.shape[1]

        # fp32 for the loss-side softmax: bf16 logits lose precision in the
        # log-sum-exp over a 150k vocabulary.
        log_probs = F.log_softmax(logits.float() / self.temperature, dim=-1)
        policy_logp = torch.gather(
            log_probs, dim=-1, index=targets.unsqueeze(-1)
        ).squeeze(-1)

        start = self._offset
        mask = (
            None
            if self._mask is None
            else self._mask[:, start : start + num].to(policy_logp.device)
        )
        rollout_w = self._rollout_weight(policy_logp, start, num, mask)
        if self._old_logps is None:
            # Single-epoch GRPO: old policy == current policy, so the ratio is
            # exactly 1. Using the detached current log-prob keeps this exact
            # and avoids a separate scoring forward pass.
            old_logp = policy_logp.detach()
        else:
            old_logp = self._old_logps[:, start : start + num].to(policy_logp.device)
        self._offset += num
        advantages = self._advantages.to(policy_logp.device).unsqueeze(1)

        ratio = torch.exp(policy_logp - old_logp)
        unclipped = ratio * advantages
        clipped = (
            torch.clamp(ratio, 1.0 - self.epsilon_low, 1.0 + self.epsilon_high)
            * advantages
        )
        per_token_loss = -torch.min(unclipped, clipped)
        if rollout_w is not None:
            per_token_loss = per_token_loss * rollout_w
        if mask is not None:
            per_token_loss = per_token_loss * mask
            if self.per_sequence_norm:
                # Divide by this sequence's own valid token count (full
                # completion, not just this chunk), so that summing over
                # chunks gives the per-sequence *mean* token loss.
                # `num_target_entries` returns ones in this mode.
                per_token_loss = per_token_loss / self._per_sequence_counts().to(
                    per_token_loss.device
                ).unsqueeze(1)
        return per_token_loss.sum(dim=-1)

    def _per_sequence_counts(self) -> torch.Tensor:
        """Valid token count per sequence from the completion mask, >= 1."""
        return self._mask.sum(dim=-1).clamp_min(1.0).to(dtype=torch.float32)

    def num_target_entries(self, targets: torch.Tensor) -> Optional[torch.Tensor]:
        assert 1 <= targets.ndim <= 2
        if self._mask is not None:
            if self.per_sequence_norm:
                # Normalization already applied per sequence in `forward`;
                # make the downstream `scale_factor / num_target_entries`
                # (and its batch mean) a no-op.
                return torch.ones(self._mask.shape[0], dtype=torch.float32)
            # Normalize by the number of *real* (non-padding) completion tokens
            # per sequence, clamped to >= 1 to avoid division by zero.
            return self._per_sequence_counts()
        # Without a mask every row has the same length, so the group-mean
        # count equals the per-sequence count and both modes coincide.
        return torch.full(
            (targets.shape[0],),
            float(targets.shape[-1]),
            dtype=torch.float32,
        )

    def _empty_clone(self, device: Optional[torch.device] = None) -> "HeadModel":
        config = Config()
        config.padded_vocab_size = self._vocab_size
        return GRPOLossHeadModel(
            config,
            epsilon_low=self.epsilon_low,
            epsilon_high=self.epsilon_high,
            temperature=self.temperature,
            per_sequence_norm=self.per_sequence_norm,
            rollout_is_cap=self.rollout_is_cap,
        )
