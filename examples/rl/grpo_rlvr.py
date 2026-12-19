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
RLVR on competition math through a bounded, evicting KV cache.

Follows the benchmark protocol of Sparrow (Sadhukhan et al., 2026, arXiv
2606.08446) so results line up with the sparse-rollout literature:

  train : DeepScaleR-Preview (40k problems) or Polaris-53K, binary reward =
          final boxed answer matches the reference
  eval  : MATH500, AIME 2024, AIME 2025, AMC 2023 at avg@k (sampled, Qwen3
          recommended temperature 0.6 / top-p 0.95), reported per set

The long axis here is the *generation* (thinking-model CoT), not the prompt:
prompts are a few hundred tokens and the completion is evicted from the cache
once it exceeds ``--cache-length``. Rollout and chunked gradient run on the
same weights and the same cache type, but the rollout evicts after every
token and the gradient pass after every ``--chunk-size`` chunk, so with
eviction the trainer's policy differs from the sampling policy. The gap is
logged per step (``rollout_logp_abs_gap``, ``rollout_kl``) and
``--rollout-is-cap`` corrects it (truncated importance sampling).

Reward uses ``math_verify`` when installed (symbolic equivalence; the
standard RLVR verifier) and falls back to normalised string match otherwise.

Typical probe (base-model accuracy and timing, no training):

    python examples/rl/grpo_rlvr.py --model Qwen/Qwen3-1.7B --eval-only \\
        --eval-sets math500 --n-eval 50 --eval-samples 1 \\
        --max-new-tokens 8192 --cache-length 4096

Training run:

    python examples/rl/grpo_rlvr.py --model Qwen/Qwen3-1.7B \\
        --train-dataset deepscaler --steps 200 --group-size 8 \\
        --max-new-tokens 8192 --cache-length 4096 --optimizer paged_adamw8bit

Data parallel (one process per GPU; rank r runs micro-batches r, r+N, ...;
``--prompts-per-update`` must be divisible by N; rank 0 writes all output):

    torchrun --standalone --nproc_per_node 4 examples/rl/grpo_rlvr.py \\
        --distributed --prompts-per-update 4 ...

See docs/rl/DATA_PARALLEL_PLAN.md.
"""

import argparse
import json
import os
import random
import re
import time
from pathlib import Path

import torch
from datasets import load_dataset
from litgpt.prompts import PromptStyle, has_prompt_style, load_prompt_style
from litgpt.tokenizer import Tokenizer
from litgpt.utils import (
    auto_download_checkpoint,
    check_valid_checkpoint_dir,
)

from keys_values.finetune.args import KVCacheArgs, SDPAArgs
from keys_values.finetune.utils import load_checkpoint
from keys_values.rl.runtime import Distributed, SingleDevice
from keys_values.config import Config
from keys_values.data.constants import LIT_MODEL_FNAME
from keys_values.kvcache.factory import KVCacheFactory
from keys_values.lora import (
    GPT as GPTLoRA,
    Config as ConfigLoRA,
    mark_only_lora_as_trainable,
)
from keys_values.model import GPT
from keys_values.rl.grpo.attention import gradient_train_cache_kwargs
from keys_values.rl.grpo.data_parallel import (
    aggregate_step_metrics,
    local_micro_indices,
    rollout_seed,
    step_has_signal,
)
from keys_values.rl.grpo.loop import create_rollout_inference, grpo_step
from keys_values.rl.grpo.rollout import generate_completions
from keys_values.rl.grpo.rollout_dump import RolloutDumper
from keys_values.rl.grpo.rope import rl_mha_and_cache_kwargs

# Standard RLVR instruction (DeepSeek-R1 / DeepScaleR / Polaris all use a
# variant of this sentence).
INSTRUCTION = (
    "\n\nPlease reason step by step, and put your final answer " "within \\boxed{}."
)

# (HF repo, config, split, problem column, answer column)
TRAIN_SETS = {
    "deepscaler": (
        "agentica-org/DeepScaleR-Preview-Dataset",
        None,
        "train",
        "problem",
        "answer",
    ),
    "polaris": (
        "POLARIS-Project/Polaris-Dataset-53K",
        None,
        "train",
        "problem",
        "answer",
    ),  # has "difficulty" = k/8 solved by the ref model
}
_SCI_NOTATION = re.compile(r"^\s*(-?\d+(?:\.\d+)?)[eE]([+-]?\d+)\s*$")


def _minerva_answer(r: dict) -> str:
    """Minerva gold answers use Python float notation for 58/272 rows
    ("4.5e33"); math-verify reads that as 4.5 * e * 33, so rewrite it as
    LaTeX (``4.5 \\times 10^{33}``), the form a boxed model answer takes."""
    ans = str(r["answer"])
    m = _SCI_NOTATION.match(ans)
    return f"{m.group(1)} \\times 10^{{{int(m.group(2))}}}" if m else ans


def _olympiadbench_answer(r: dict) -> str | None:
    """The single final answer of an OlympiadBench row, without the ``$``
    delimiters and trailing period; None (row dropped) for multi-answer
    problems, which the single-boxed-answer reward cannot score."""
    if r["is_multiple_answer"] or len(r["final_answer"]) != 1:
        return None
    return r["final_answer"][0].strip().rstrip(".").strip("$").strip()


# (HF repo, config, split, problem column, answer column). The answer column
# may be a function of the row returning the gold string, or None to drop it.
EVAL_SETS = {
    "math500": ("HuggingFaceH4/MATH-500", None, "test", "problem", "answer"),
    "aime24": ("HuggingFaceH4/aime_2024", None, "train", "problem", "answer"),
    "aime25": ("yentinglin/aime_2025", "default", "train", "problem", "answer"),
    "amc23": ("math-ai/amc23", None, "test", "question", "answer"),
    "aime26": ("MathArena/aime_2026", "default", "train", "problem", "answer"),
    "hmmt25": ("MathArena/hmmt_feb_2025", "default", "train", "problem", "answer"),
    # English, text-only, open-ended competition maths (674 rows; 581 after
    # dropping multi-answer problems)
    "olympiadbench": (
        "Hothan/OlympiadBench",
        "OE_TO_maths_en_COMP",
        "train",
        "question",
        _olympiadbench_answer,
    ),
    "minerva": ("math-ai/minervamath", "default", "test", "question", _minerva_answer),
}


def load_problems(
    key: str,
    table: dict,
    limit: int = 0,
    seed: int = 42,
    difficulty_max: int = 0,
    difficulty_min: int = 0,
    verbose: bool = True,
) -> list[dict]:
    repo, cfg, split, q_col, a_col = table[key]
    ds = (
        load_dataset(repo, cfg, split=split) if cfg else load_dataset(repo, split=split)
    )
    recs = []
    for i, r in enumerate(ds):
        gold = a_col(r) if callable(a_col) else str(r[a_col])
        if gold is None:
            continue
        recs.append(
            {
                "problem": r[q_col],
                "answer": gold,
                "id": f"{key}:{i}",
                "difficulty": r.get("difficulty"),
            }
        )
    if difficulty_max:
        # Polaris: "k/8" = reference-model solve rate; keep the hard end.
        def hard(r):
            d = r.get("difficulty")
            if d is None or "/" not in str(d):
                return False
            return difficulty_min <= int(str(d).split("/")[0]) <= difficulty_max

        n0 = len(recs)
        recs = [r for r in recs if hard(r)]
        if verbose:
            print(
                f"{key}: difficulty in [{difficulty_min}, {difficulty_max}]/8 "
                f"keeps {len(recs)}/{n0}",
                flush=True,
            )
    if limit and limit < len(recs):
        # Deterministic subset so paired comparisons across runs share
        # problems (same discipline as the HELMET split manifests).
        rng = random.Random(seed)
        rng.shuffle(recs)
        recs = recs[:limit]
    return recs


# ---------------------------------------------------------------- reward ---


def extract_boxed(text: str) -> str | None:
    """Last \\boxed{...} content, brace-balanced."""
    idx = text.rfind("\\boxed{")
    if idx == -1:
        return None
    depth = 0
    start = idx + len("\\boxed{")
    for i in range(start, len(text)):
        c = text[i]
        if c == "{":
            depth += 1
        elif c == "}":
            if depth == 0:
                return text[start:i].strip()
            depth -= 1
    return None


def strip_think(text: str) -> str:
    """Qwen3 thinking models wrap CoT in <think>...</think>; the answer is
    read from the text after the LAST close tag. An unterminated think block
    (budget exhausted mid-thought) yields no answer, which is the intended
    reward of 0."""
    if "<think>" in text and "</think>" not in text:
        return ""
    return text.rsplit("</think>", 1)[-1]


def normalize_answer(ans: str) -> str:
    ans = ans.strip().strip("$")
    ans = re.sub(r"\\left|\\right", "", ans)
    ans = re.sub(r"\\!|\\,|\\;|\\ ", "", ans)
    ans = re.sub(r"^\\text\{(.+)\}$", r"\1", ans)
    ans = re.sub(r"\\dfrac|\\tfrac", r"\\frac", ans)
    ans = re.sub(r"\s+", "", ans)
    ans = ans.rstrip(".")
    return ans


try:  # symbolic verifier (pip install math-verify); optional
    from math_verify import parse as _mv_parse, verify as _mv_verify

    def _symbolic_match(pred: str, gold: str) -> bool:
        try:
            return bool(_mv_verify(_mv_parse(f"${gold}$"), _mv_parse(f"${pred}$")))
        except Exception:
            return False

    HAVE_MATH_VERIFY = True
except Exception:  # pragma: no cover - depends on the environment

    def _symbolic_match(pred: str, gold: str) -> bool:
        return False

    HAVE_MATH_VERIFY = False


def answer_reward(completion: str, gold: str) -> float:
    """1.0 iff the final boxed answer matches the reference."""
    boxed = extract_boxed(strip_think(completion))
    if boxed is None:
        return 0.0
    if normalize_answer(boxed) == normalize_answer(gold):
        return 1.0
    return 1.0 if _symbolic_match(boxed, gold) else 0.0


def is_overlong(
    row: torch.Tensor, pad_id: int, max_new_tokens: int, eos_id: int | None = None
) -> bool:
    """True iff a completion row used the full ``max_new_tokens`` budget
    without stopping: no padding (padding only follows an early stop) and the
    last token is not EOS (a sequence may legitimately emit EOS exactly at
    the cutoff; the stop token is kept in the row)."""
    if int((row != pad_id).sum().item()) != max_new_tokens:
        return False
    return eos_id is None or int(row[-1].item()) != eos_id


def overlong_reward(reward: float, overlong: bool, penalty: float) -> float:
    """Subtract ``penalty`` from the verifier reward of a truncated rollout
    (``penalty > 0`` only). The verifier result is kept, so a truncated
    rollout that somehow verifies scores ``1 - penalty``, an ordinary
    truncated one ``-penalty``: the reward separates "ran out of budget" from
    "finished and wrong", which the binary verifier alone cannot."""
    if overlong and penalty > 0:
        return reward - penalty
    return reward


# ------------------------------------------------------------------ main ---


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--model", default="Qwen/Qwen3-1.7B")
    p.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    p.add_argument(
        "--train-dataset",
        default="polaris",
        choices=sorted(TRAIN_SETS),
        help="Polaris by default: Qwen3-1.7B solves most of DeepScaleR "
        "outright (MATH500 0.94 @16k), so groups have no reward "
        "spread and GRPO gets no gradient.",
    )
    p.add_argument(
        "--train-limit",
        type=int,
        default=0,
        help="Deterministic subset of the training set (0 = all).",
    )
    p.add_argument(
        "--difficulty-max",
        type=int,
        default=0,
        help="Polaris only: keep problems with difficulty <= N/8 " "(0 = no filter).",
    )
    p.add_argument(
        "--difficulty-min",
        type=int,
        default=0,
        help="Polaris only: and >= N/8. Use 1 to drop the 0/8 problems the "
        "reference model never solved: all-zero groups, no gradient.",
    )
    p.add_argument(
        "--eval-sets",
        default="math500,aime24,aime25,amc23",
        help="Comma-separated subset of " + ",".join(sorted(EVAL_SETS)) + ". "
        "aime26 (30), hmmt25 (30), olympiadbench (581) and minerva (272) are "
        "extra sets beyond the Sparrow protocol; see docs/rl/RUNNING_RL.md.",
    )
    p.add_argument(
        "--n-eval",
        type=int,
        default=0,
        help="Problems per eval set (0 = whole set; MATH500 is 500).",
    )
    p.add_argument(
        "--eval-samples",
        type=int,
        default=1,
        help="k for avg@k. Sparrow: 16 on AIME, 4 on AMC.",
    )
    p.add_argument("--eval-temperature", type=float, default=0.6)
    p.add_argument("--eval-top-p", type=float, default=0.95)
    p.add_argument(
        "--kv-cache-name",
        default="h2o-default",
        help="bf16 H2O by default: int8 (h2o-torch-quantized8) costs "
        "~1/3 of decode throughput for 1.5 GB at K=8192 (per-token "
        "decode, 7B/L40S).",
    )
    p.add_argument("--cache-length", type=int, default=4096)
    p.add_argument("--group-size", type=int, default=8)
    p.add_argument("--prompts-per-update", type=int, default=2)
    p.add_argument("--adv-mode", choices=["grpo", "rloo"], default="grpo")
    p.add_argument(
        "--max-new-tokens",
        type=int,
        default=16384,
        help="Generation cutoff. At 8k, 80%% of Qwen3-1.7B AIME samples "
        "end inside <think>. Sparrow: 37k thinking, 12k base.",
    )
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--lr", type=float, default=1e-6)
    p.add_argument(
        "--optimizer", choices=["adamw", "paged_adamw8bit"], default="paged_adamw8bit"
    )
    p.add_argument("--chunk-size", type=int, default=1024)
    p.add_argument("--backward-tmp-gb", type=float, default=2.0)
    p.add_argument("--lora-r", type=int, default=0)
    p.add_argument("--save-intermediate", action="store_true")
    p.add_argument(
        "--dense-baseline",
        action="store_true",
        help="Dense-RL baseline (one full-sequence backward). Pair "
        "with --kv-cache-name dense-default and a cache "
        "length >= prompt + max-new-tokens.",
    )
    p.add_argument("--layers-per-cell", type=int, default=1)
    p.add_argument(
        "--temperature",
        type=float,
        default=1.0,
        help="Rollout sampling temperature (RLVR standard: 1.0).",
    )
    p.add_argument(
        "--overlong-penalty",
        type=float,
        default=0.0,
        help="Subtract this from the reward of a rollout that used the full "
        "--max-new-tokens budget without EOS (truncated mid-reasoning), "
        "so 'ran out of budget' scores below 'finished and wrong'. "
        "0 = off (default). overlong_frac is logged regardless.",
    )
    p.add_argument(
        "--per-sequence-norm",
        action="store_true",
        help="Normalize each rollout's loss by its own token count instead "
        "of the group-mean count, so a 25k-token rollout no longer "
        "carries 3x the gradient mass of an 8k one (length drift).",
    )
    p.add_argument(
        "--grad-micro-batch",
        type=int,
        default=None,
        help="Sequences per chunked backward pass (default: whole group in "
        "one pass). Every memory term of the chunked backward scales with "
        "the batch size, so e.g. 1 or 2 divides the gradient-phase peak by "
        "G or G/2 and lets H2O K=16384/32768 fit a 44 GiB GPU for "
        "Qwen3-1.7B. Exact: gradients and loss equal the single-pass ones.",
    )
    p.add_argument(
        "--fast-generate-chunk-size",
        type=int,
        default=0,
        help="0 (default): per-token generation. N > 0: fast single-token "
        "inference: tokens are generated in chunks of N by one compiled graph "
        "(FlexAttention with kv_lens on CUDA), and the caches and eviction "
        "decisions are updated once per chunk, so outputs can differ slightly "
        "from per-token eviction. The run keeps one inference object for "
        "training rollouts and one for eval; each holds a replica of the KV "
        "caches (see docs/rl/RUNNING_RL.md for memory).",
    )
    p.add_argument(
        "--fast-reset-after-step",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="With --fast-generate-chunk-size > 0: reset() the rollout "
        "inference object after every optimizer step, and the eval object "
        "before an eval that follows one, so the compiled graph is rebuilt "
        "for the new weights (each reset recompiles it). On by default; "
        "--no-fast-reset-after-step keeps the graphs.",
    )
    p.add_argument(
        "--rollout-is-cap",
        type=float,
        default=None,
        help="Truncated importance sampling against the rollout policy: "
        "weight each token's loss by min(pi_train / pi_rollout, CAP). With an "
        "evicting cache the rollout (eviction per token) and the gradient "
        "pass (eviction per chunk) see different caches. Default: off. The "
        "mismatch (rollout_logp_abs_gap, rollout_kl) is logged either way.",
    )
    p.add_argument("--eval-every", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-dir", default="runs/grpo_rlvr")
    p.add_argument("--eval-only", action="store_true")
    p.add_argument(
        "--skip-initial-eval",
        action="store_true",
        help="Skip the step-0 eval (reuse an earlier base eval of the "
        "same model/cache/cutoff; saves 15-30 h at 32k).",
    )
    p.add_argument(
        "--checkpoint",
        default=None,
        help="state_dict (final.pt) to load before evaluating; with "
        "--eval-only this scores a trained policy.",
    )
    p.add_argument(
        "--final-eval-samples",
        type=int,
        default=0,
        help="k for the final avg@k (0 = same as --eval-samples). "
        "Lets training use cheap avg@1 checks and finish with "
        "e.g. avg@16 on AIME.",
    )
    p.add_argument(
        "--disable-flashinfer",
        action="store_true",
        help="Do not use the FlashInfer kernels (SDPAArgs(flashinfer_attention="
        "False)), e.g. for GQA group sizes they reject; H2O chunks then use "
        "the 2x FlexAttention baseline on CUDA.",
    )
    p.add_argument("--access-token", default=None)
    p.add_argument(
        "--distributed",
        action="store_true",
        help="Data-parallel rollouts and gradient: launch with "
        "`torchrun --standalone --nproc_per_node N examples/rl/grpo_rlvr.py "
        "--distributed ...` (one process per GPU). Rank r runs micro-batches "
        "r, r+N, ... of each step, gradients are summed across ranks before "
        "the optimizer step, so the update equals the single-GPU one. "
        "--prompts-per-update must be divisible by N. Rank 0 alone prints, "
        "evaluates and writes history.json / final.pt / step<N>.pt.",
    )
    p.add_argument(
        "--dist-timeout-hours",
        type=float,
        default=6.0,
        help="Timeout of the collectives (gradient all-reduce, metrics "
        "gather) with --distributed, in hours: ranks reach them hours apart "
        "when one group's rollouts run much longer than the others', so use "
        "24 at 64k generation cutoffs. Ignored without --distributed.",
    )
    p.add_argument(
        "--dump-rollouts",
        type=int,
        default=0,
        help="Append the first N decoded training completions of every "
        "step (lowest global micro-batches first, across ranks with "
        "--distributed), with gold answer and reward, to "
        "<out-dir>/rollouts.jsonl (each cut to 2000 chars). 0 = off.",
    )
    args = p.parse_args()
    if not args.dist_timeout_hours > 0:
        p.error(f"--dist-timeout-hours must be > 0, got {args.dist_timeout_hours}")

    if args.distributed and args.eval_only:
        raise ValueError(
            "--eval-only cannot be combined with --distributed "
            "(the eval runs on a single process)"
        )

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    dtype = torch.float32 if args.device == "cpu" else torch.bfloat16
    fabric = (
        Distributed.create(args.device, timeout_hours=args.dist_timeout_hours)
        if args.distributed
        else SingleDevice.create(args.device)
    )
    # Global micro-batch indices owned by this rank (all of them with one
    # process); the divisibility error fires before any download.
    micros = local_micro_indices(
        fabric.rank, fabric.world_size, args.prompts_per_update
    )
    # With several ranks grpo_step only accumulates; the driver all-reduces
    # the gradient (SUM) and steps the optimizer itself.
    accumulate_only = fabric.world_size > 1
    # Reseed before every rollout from (seed, step, global micro) so the ranks'
    # disjoint micro sets sample differently and a given micro-batch is
    # reproducible across world sizes. KV_GRPO_SEED_PER_PROMPT=1 applies the
    # same rule to a single process (N=4-vs-1 smoke test). Off by default in a
    # single process, so its RNG stream is today's.
    reseed_rollouts = (
        accumulate_only or os.environ.get("KV_GRPO_SEED_PER_PROMPT") == "1"
    )
    log = print if fabric.is_main() else (lambda *a, **k: None)
    out_dir = Path(args.out_dir)

    def prepare_data():
        checkpoint_dir = auto_download_checkpoint(
            model_name=args.model, access_token=args.access_token
        )
        eval_sets = {
            k: load_problems(k, EVAL_SETS, args.n_eval, verbose=fabric.is_main())
            for k in args.eval_sets.split(",")
            if k
        }
        for k, v in eval_sets.items():
            log(
                f"eval {k}: {len(v)} problems x {args.eval_samples} samples",
                flush=True,
            )
        train_records = []
        if not args.eval_only:
            train_records = load_problems(
                args.train_dataset,
                TRAIN_SETS,
                args.train_limit,
                difficulty_max=args.difficulty_max,
                difficulty_min=args.difficulty_min,
                verbose=fabric.is_main(),
            )
            random.Random(args.seed).shuffle(train_records)
            log(
                f"train {args.train_dataset}: {len(train_records)} problems",
                flush=True,
            )
        return checkpoint_dir, eval_sets, train_records

    # Rank 0 prepares the output dir, the checkpoint and the datasets, then
    # the other ranks repeat the same calls (cache hits).
    if fabric.is_main():
        out_dir.mkdir(parents=True, exist_ok=True)
        if accumulate_only:
            # A reused --out-dir must not let the other ranks skip an eval wait.
            for marker in out_dir.glob("eval_done_*"):
                marker.unlink()
        log(
            f"math_verify: {'yes' if HAVE_MATH_VERIFY else 'NO (string match only)'}",
            flush=True,
        )
        checkpoint_dir, eval_sets, train_records = prepare_data()
        fabric.barrier()
    else:
        fabric.barrier()
        checkpoint_dir, eval_sets, train_records = prepare_data()

    tokenizer = Tokenizer(checkpoint_dir)
    if args.lora_r > 0:
        config = ConfigLoRA.from_file(
            checkpoint_dir / "model_config.yaml",
            lora_r=args.lora_r,
            lora_alpha=2 * args.lora_r,
            lora_dropout=0.0,
            lora_query=True,
            lora_key=True,
            lora_value=True,
            lora_projection=True,
            lora_mlp=True,
            lora_head=False,
        )
    else:
        config = Config.from_file(checkpoint_dir / "model_config.yaml")
    prompt_style = (
        load_prompt_style(checkpoint_dir)
        if has_prompt_style(checkpoint_dir)
        else PromptStyle.from_config(config)
    )
    pad_id = tokenizer.processor.token_to_id("<|endoftext|>")
    if pad_id is None:
        pad_id = int(tokenizer.eos_id) if tokenizer.eos_id is not None else 0
    eos_id = int(tokenizer.eos_id) if tokenizer.eos_id is not None else None

    check_valid_checkpoint_dir(checkpoint_dir)
    cache_kwargs = {}
    if (
        args.kv_cache_name.startswith(("h2o", "qh2o"))
        and "orig" not in args.kv_cache_name
    ):
        cache_kwargs["grace_period"] = args.cache_length // 16
    # Attention as finetune and eval configure it: _sdpa_mode picks PyTorch
    # SDPA for prefill, FlashInfer for chunks that need attention weights and
    # FlexAttention otherwise; the fast single-token graph runs FlexAttention
    # with these kv_lens. Also updates `cache_kwargs`: the caches build
    # their own MHA.
    # Standard RoPE at every width (rl_position_encoding, #204), one
    # encoding object for the model and the caches.
    mha_kwargs = rl_mha_and_cache_kwargs(
        attention_forward_temp_size_gb=None,
        config=config,
        kv_cache=KVCacheArgs(
            name=args.kv_cache_name,
            cache_length=args.cache_length,
            chunk_size=args.chunk_size,
            cache_kwargs=cache_kwargs,
        ),
        sdpa=SDPAArgs(
            flex_attention=fabric.device.type == "cuda",  # Flex needs CUDA
            flex_extend_kv=False,
            flashinfer_attention=not args.disable_flashinfer,
        ),
        devices=fabric.world_size,
    )
    # Gradient cells only: FlexAttention on CUDA with their own kv_lens=None
    # args (they must not inherit the MHA's kv_lens). Reaches
    # TrainingAttnWeightsReplayCache via grpo_step.
    train_cache_kwargs = gradient_train_cache_kwargs(
        chunk_size=args.chunk_size, device=fabric.device
    )
    with fabric.init_module(empty_init=True):
        gpt_model = (
            GPTLoRA(config, **mha_kwargs)
            if args.lora_r > 0
            else GPT(config, **mha_kwargs)
        )
    load_checkpoint(
        gpt_model, checkpoint_dir / LIT_MODEL_FNAME, strict=(args.lora_r == 0)
    )
    if args.lora_r > 0:
        mark_only_lora_as_trainable(gpt_model)
    if args.checkpoint:
        sd = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        gpt_model.load_state_dict(sd, strict=True)
        log(f"loaded policy from {args.checkpoint}", flush=True)
    gpt_model.to(fabric.device)

    gpt_model.assign_kv_caches(
        KVCacheFactory.create(
            gpt_model=gpt_model,
            name=args.kv_cache_name,
            max_batch_size=max(
                args.group_size, args.eval_samples, args.final_eval_samples
            ),
            cache_length=args.cache_length,
            dtype=dtype,
            cache_kwargs=cache_kwargs,
        )
    )
    # One single-token inference object for training rollouts (batch
    # group_size) and one for eval (batch eval_samples), reused for the whole
    # run: with --fast-generate-chunk-size > 0 each compiles its graph once
    # per batch size (and after a reset), not once per step or prompt.
    rollout_inference = create_rollout_inference(
        gpt_model, args.chunk_size, args.fast_generate_chunk_size
    )
    eval_inference = create_rollout_inference(
        gpt_model, args.chunk_size, args.fast_generate_chunk_size
    )
    # Set after an optimizer step (--fast-reset-after-step): reset the eval
    # object before its next use
    eval_inference_stale = False

    def encode(rec):
        return tokenizer.encode(
            prompt_style.apply(rec["problem"] + INSTRUCTION), device=fabric.device
        )

    @torch.no_grad()
    def eval_model(tag: str, k: int = 0) -> dict[str, float]:
        """avg@k per eval set; also logs mean completion length and the
        fraction of samples that ran out of budget inside <think>."""
        nonlocal eval_inference_stale
        k = k or args.eval_samples
        gpt_model.eval()
        if eval_inference_stale:
            eval_inference.reset()
            eval_inference_stale = False
        out = {}
        for name, recs in eval_sets.items():
            t0 = time.perf_counter()
            scores, lengths, truncated = [], [], 0
            for rec in recs:
                ids = encode(rec).unsqueeze(0)
                gpt_model.set_max_seq_length(int(ids.shape[1]) + args.max_new_tokens)
                comp = generate_completions(
                    inference=eval_inference,
                    prompt_ids=ids.repeat(k, 1),
                    max_new_tokens=args.max_new_tokens,
                    temperature=args.eval_temperature,
                    top_k=None,
                    top_p=args.eval_top_p,
                    eos_token_id=eos_id,
                    pad_token_id=pad_id,
                    no_inference_mode=True,
                )
                for row in comp:
                    row = row[row != pad_id]
                    text = tokenizer.decode(row)
                    lengths.append(int(row.numel()))
                    if "<think>" in text and "</think>" not in text:
                        truncated += 1
                    scores.append(answer_reward(text, rec["answer"]))
            acc = sum(scores) / max(len(scores), 1)
            out[name] = acc
            log(
                f"[eval @ {tag}] {name} avg@{k} = {acc:.3f} "
                f"(n={len(recs)}) | mean len {sum(lengths) / max(len(lengths), 1):.0f} "
                f"| truncated {truncated / max(len(scores), 1):.2f} "
                f"| {time.perf_counter() - t0:.0f}s",
                flush=True,
            )
        return out

    def gated_eval(tag: str, key: int, k: int = 0) -> dict[str, float] | None:
        """Rank 0 evaluates; with several ranks it then touches
        ``out_dir / eval_done_<key>`` and the other ranks poll for that file
        (outside any collective, so the NCCL timeout does not apply) and
        return None. Single process: plain ``eval_model``, no marker."""
        marker = out_dir / f"eval_done_{key}"
        if fabric.is_main():
            res = eval_model(tag, k=k)
            if accumulate_only:
                marker.touch()
            return res
        while not marker.exists():
            time.sleep(60)
        return None

    if args.eval_only:
        res = eval_model(
            "checkpoint" if args.checkpoint else "base", k=args.final_eval_samples
        )
        with open(out_dir / "eval_base.json", "w") as f:
            json.dump(res, f, indent=2)
        return

    trainable = [q for q in gpt_model.parameters() if q.requires_grad]
    if args.optimizer == "adamw":
        optimizer = torch.optim.AdamW(trainable, lr=args.lr)
    else:
        import bitsandbytes as bnb

        optimizer = bnb.optim.PagedAdamW8bit(trainable, lr=args.lr)

    # Rows are collected on every rank and written by rank 0 only.
    dumper = RolloutDumper(out_dir, args.dump_rollouts)
    # Non-main ranks keep an unused history (they never write it).
    history = (
        [] if args.skip_initial_eval else [{"step": 0, "eval": gated_eval("step 0", 0)}]
    )
    for step in range(1, args.steps + 1):
        t0 = time.perf_counter()
        micro_metrics = []
        problems: list[str] = []
        step_len: list[int] = []
        step_spread: list[float] = []
        step_overlong: list[float] = []
        step_raw: list[float] = []
        for k, micro in enumerate(micros):
            rec = train_records[
                ((step - 1) * args.prompts_per_update + micro) % len(train_records)
            ]
            problems.append(rec["id"])
            prompt_ids = encode(rec).unsqueeze(0)

            def reward_fn(p_ids, completion_ids):
                vals = []
                texts = []
                for row in completion_ids:
                    overlong = is_overlong(row, pad_id, args.max_new_tokens, eos_id)
                    step_overlong.append(1.0 if overlong else 0.0)
                    row = row[row != pad_id]
                    step_len.append(int(row.numel()))
                    text = tokenizer.decode(row)
                    texts.append(text)
                    r = answer_reward(text, rec["answer"])
                    step_raw.append(float(r))
                    vals.append(overlong_reward(r, overlong, args.overlong_penalty))
                step_spread.append(1.0 if max(vals) - min(vals) > 1e-9 else 0.0)
                dumper.add(
                    texts, vals, gold=str(rec["answer"]), micro=micro, problem=rec["id"]
                )
                return torch.tensor(vals, dtype=torch.float32)

            if reseed_rollouts:
                torch.manual_seed(rollout_seed(args.seed, step, micro))
            micro_metrics.append(
                grpo_step(
                    gpt_model=gpt_model,
                    prompt_ids=prompt_ids,
                    reward_fn=reward_fn,
                    optimizer=optimizer,
                    group_size=args.group_size,
                    max_new_tokens=args.max_new_tokens,
                    chunk_size=args.chunk_size,
                    layers_per_cell=args.layers_per_cell,
                    temperature=args.temperature,
                    eos_token_id=eos_id,
                    pad_token_id=pad_id,
                    advantage_mode=args.adv_mode,
                    zero_grad=(k == 0),
                    # The driver steps the optimizer below, if the update
                    # has signal.
                    optimizer_step=False,
                    # Unchanged across world sizes: rank r accumulates
                    # (1/PPU) * sum of its micro gradients, the SUM
                    # all-reduce below yields the single-process gradient.
                    grad_scale=1.0 / args.prompts_per_update,
                    backward_tmp_gb=args.backward_tmp_gb,
                    dense_baseline=args.dense_baseline,
                    per_sequence_norm=args.per_sequence_norm,
                    grad_micro_batch=args.grad_micro_batch,
                    rollout_is_cap=args.rollout_is_cap,
                    train_cache_kwargs=train_cache_kwargs,
                    inference=rollout_inference,
                )
            )
        if accumulate_only:
            # Every rank, with or without signal, so the collective matches
            fabric.all_reduce_grads_(trainable)
        # No-op with one process (returns [dict]); otherwise every rank
        # receives every rank's per-micro records.
        gathered = fabric.all_gather_object(
            {
                "micros": micros,
                "problems": problems,
                "micro_metrics": micro_metrics,
                "step_len": step_len,
                "step_spread": step_spread,
                "step_overlong": step_overlong,
                "step_raw": step_raw,
                "rollouts": dumper.take(),
            }
        )
        # No optimizer step without signal: the gradient is zero, but Adam's
        # momentum would still move the weights. Decided from the gathered
        # records, identical on every rank, so all ranks agree.
        stepped = step_has_signal(gathered)
        if stepped:
            optimizer.step()
            if args.fast_reset_after_step:
                # New weights: rebuild the compiled single-token graphs
                rollout_inference.reset()
                eval_inference_stale = True
        # After the gather: rank 0's `sec` includes the wait for the slowest
        # rank, i.e. the true step time.
        dt = time.perf_counter() - t0
        if fabric.is_main():
            # Lowest global micro-batches first, across ranks
            dumper.write(
                step,
                sorted(
                    (row for rec in gathered for row in rec["rollouts"]),
                    key=lambda row: (row["micro"], row["index"]),
                ),
            )
            # Today's formulas (sorted by global micro index); appends the
            # `problems` and `prompt_rewards` keys after the existing ones.
            agg = aggregate_step_metrics(gathered)
            entry = {"step": step, "reward": agg.pop("reward"), "sec": dt, **agg}
            entry["optimizer_step"] = int(stepped)
            msg = (
                f" | len {entry['mean_len']:.0f} spread {entry['spread']:.2f}"
                f" overlong_frac {entry['overlong_frac']:.2f}"
                f" raw {entry['reward_raw']:.3f}"
            )
            if "grad_peak_device_mib" in entry:
                msg += f" | dev peak {entry['grad_peak_device_mib'] / 1024:.1f}G"
            if "rollout_logp_abs_gap" in entry:
                msg += (
                    f" | rollout gap {entry['rollout_logp_abs_gap']:.4f}"
                    f" kl {entry['rollout_kl']:.4f}"
                )
            if "grad_sdpa_mode" in entry:
                # SDPA mode of the gradient cells (flexattention / qpadded-pytorch)
                msg += f" | grad {entry['grad_sdpa_mode']}"
            log(
                f"step {step:4d} | reward {entry['reward']:.3f} | {dt:.1f}s{msg}",
                flush=True,
            )
            history.append(entry)
        # Every rank evaluates this condition identically.
        if step % args.eval_every == 0 and step < args.steps:
            if accumulate_only:
                # Cheap guard against drift: all ranks evaluate / save rank
                # 0's weights.
                fabric.broadcast_params_(trainable, src=0)
            res = gated_eval(f"step {step}", step)
            if fabric.is_main():
                history.append({"step": step, "eval": res})
                if args.save_intermediate:
                    torch.save(gpt_model.state_dict(), out_dir / f"step{step}.pt")
        if fabric.is_main():
            with open(out_dir / "history.json", "w") as f:
                json.dump(history, f, indent=2)

    # The final eval needs no marker: leave the process group first, so the
    # other ranks exit while rank 0 evaluates alone.
    fabric.barrier()
    fabric.close()
    if not fabric.is_main():
        return
    torch.save(gpt_model.state_dict(), out_dir / "final.pt")
    history.append(
        {"step": args.steps, "eval": eval_model("final", k=args.final_eval_samples)}
    )
    with open(out_dir / "history.json", "w") as f:
        json.dump(history, f, indent=2)
    log(f"done; artifacts in {out_dir}")


if __name__ == "__main__":
    main()
