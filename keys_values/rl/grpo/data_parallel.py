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
Pure helpers for data-parallel GRPO (`examples/rl/grpo_rlvr.py --distributed`).

Design: `docs/rl/DATA_PARALLEL_PLAN.md`. Rank r of N runs the micro-batches
`r, r+N, ...` of each update, every rank keeps `grad_scale = 1/PPU`, and the
per-rank gradients are summed in place; the single-process driver is the
special case N = 1. These functions have no torch.distributed dependency so
the aggregation can be tested without a process group.
"""

from typing import Any, Dict, List

from keys_values.rl.grpo.loop import has_signal


def local_micro_indices(
    rank: int, world_size: int, prompts_per_update: int
) -> List[int]:
    """Global micro-batch indices owned by `rank`: `rank, rank+N, ...`."""
    if prompts_per_update % world_size != 0:
        raise ValueError(
            f"--prompts-per-update ({prompts_per_update}) must be divisible by "
            f"the world size ({world_size})"
        )
    return list(range(rank, prompts_per_update, world_size))


def rollout_seed(seed: int, step: int, micro: int) -> int:
    """Seed for the rollout of global micro-batch `micro` in `step`.

    Depends on the global micro index only, so a given `(seed, step, micro)`
    reproduces regardless of the world size, and ranks differ automatically
    because their micro sets are disjoint.
    """
    return seed * 1_000_003 + step * 8191 + micro


def step_has_signal(per_rank: List[Dict[str, Any]]) -> bool:
    """Whether the update has any signal on ANY rank (:func:`has_signal` over
    the `micro_metrics` of every per-rank record). Computed from the
    all-gathered records, which every rank receives identically, so all
    ranks take the same skip decision for `optimizer.step()`; the gradient
    all-reduce runs on every rank before it either way."""
    return has_signal(m for rec in per_rank for m in rec["micro_metrics"])


def aggregate_step_metrics(per_rank: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Combine the per-rank step records into one `history.json` step entry.

    Each input dict has keys `micros` (global micro indices), `problems`
    (record ids, same length), `micro_metrics` (the `grpo_step` return dicts,
    same length), and the flat lists `step_len`, `step_spread`,
    `step_overlong`, `step_raw`. The `(micro, problem, metrics)` triples are
    sorted by `micro`; the flat lists are concatenated in rank order. With one
    rank in `[0..PPU-1]` order the formulas are exactly the driver's, so the
    values are bitwise identical to the single-process entry.
    """
    triples = []
    step_len: List[int] = []
    step_spread: List[float] = []
    step_overlong: List[float] = []
    step_raw: List[float] = []
    for rec in per_rank:
        triples.extend(zip(rec["micros"], rec["problems"], rec["micro_metrics"]))
        step_len.extend(rec["step_len"])
        step_spread.extend(rec["step_spread"])
        step_overlong.extend(rec["step_overlong"])
        step_raw.extend(rec["step_raw"])
    triples.sort(key=lambda t: t[0])
    problems = [t[1] for t in triples]
    metrics = [t[2] for t in triples]

    out: Dict[str, Any] = {
        "reward": sum(m["mean_reward"] for m in metrics) / len(metrics),
        "mean_len": sum(step_len) / max(len(step_len), 1),
        "spread": sum(step_spread) / max(len(step_spread), 1),
        "overlong_frac": sum(step_overlong) / max(len(step_overlong), 1),
        # Correctness-only reward (no overlong penalty): comparable
        # across runs with and without --overlong-penalty.
        "reward_raw": sum(step_raw) / max(len(step_raw), 1),
    }
    for key in ("grad_peak_device_mib", "parked_peak_mib", "parked_peak_count"):
        if key in metrics[0]:
            out[key] = max(m[key] for m in metrics)
    for key in ("rollout_logp_abs_gap", "rollout_kl", "rollout_is_capped_frac"):
        # Rollout/trainer mismatch: mean over the update's prompts
        if key in metrics[0]:
            out[key] = sum(m[key] for m in metrics) / len(metrics)
    if "grad_sdpa_mode" in metrics[0]:
        # SDPA mode of the gradient cells (flexattention / qpadded-pytorch)
        out["grad_sdpa_mode"] = metrics[0]["grad_sdpa_mode"]
    out["problems"] = problems
    out["prompt_rewards"] = [m["mean_reward"] for m in metrics]
    return out
