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
GRPO on long-context tasks with verifiable rewards: RULER QA (qa_1 SQuAD,
qa_2 HotpotQA) and LongReason, with held-out evaluation.

Data and rewards live in `keys_values/rl/longctx_tasks.py`:

- ``ruler_qa1`` / ``ruler_qa2``: RULER's qa template and length filling,
  generated on the fly at --max-length (model tokenizer). Train prompts come
  from the SQuAD 2.0 / HotpotQA train splits, eval prompts from validation
  (no shared questions; qa_1 also shares no paragraph, but qa_2's HotpotQA
  splits draw on the same Wikipedia, so paragraphs overlap). Reward: RULER's
  ``string_match_part``
  (any reference contained, case-insensitive); eval also logs em / f1.
- ``longreason``: lz1bytedance/LongReason at --max-length; questions split
  80/20 train/eval by a hash of ``example_idx`` (same side at every length).
  Reward: 1 iff the option letter after "The answer is" is the gold letter.
- ``longrlvr``: Guanzheng/LongRLVR-Data, prompts of at most --max-length
  tokens; training records from the Qwen2.5-7B train file, eval records from
  the 64k test files (no shared questions). Reward as in the paper: answer
  reward (here: unigram F1 against the reference answer) plus F_beta of the
  cited chunks; eval logs both parts.

Run one arm per invocation (see docs/rl/RUNNING_RL.md, section 8):

    # H2O arm: cache budget ~ input/2, so eviction is real
    python examples/rl/grpo_longctx.py --task ruler_qa2 --max-length 32k \
        --no-think --kv-cache-name h2o-default --cache-length 16384 \
        --out-dir runs/ruler_qa2_32k_h2o_s0

    # dense arm at the same settings (0 = fit longest prompt + generation)
    python examples/rl/grpo_longctx.py --task ruler_qa2 --max-length 32k \
        --no-think --kv-cache-name dense-default --cache-length 0 \
        --out-dir runs/ruler_qa2_32k_dense_s0

``<out-dir>/history.json`` is rewritten after every step (step entries and
``{"step": s, "eval": {...}}`` entries); final weights go to
``<out-dir>/final.pt``. ``--eval-only`` writes ``<out-dir>/eval_base.json``.
"""

from __future__ import annotations

import argparse
import atexit
import json
import os
import random
import time
from pathlib import Path

import torch
from litgpt.prompts import PromptStyle, has_prompt_style, load_prompt_style
from litgpt.tokenizer import Tokenizer
from litgpt.utils import (
    auto_download_checkpoint,
    check_valid_checkpoint_dir,
)

from keys_values.config import Config
from keys_values.data.constants import LIT_MODEL_FNAME
from keys_values.finetune.args import KVCacheArgs, SDPAArgs
from keys_values.finetune.utils import load_checkpoint
from keys_values.kvcache.factory import KVCacheFactory
from keys_values.model import GPT
from keys_values.rl.grpo.attention import gradient_train_cache_kwargs
from keys_values.rl.grpo.data_parallel import aggregate_step_metrics, rollout_seed
from keys_values.rl.grpo.loop import create_rollout_inference, grpo_step, has_signal
from keys_values.rl.grpo.multi_gpu import (
    RolloutWorkers,
    parse_rollout_split,
    split_rollout_fn,
)
from keys_values.rl.grpo.rollout import generate_completions
from keys_values.rl.grpo.rollout_dump import RolloutDumper
from keys_values.rl.grpo.rope import rl_mha_and_cache_kwargs
from keys_values.rl.longctx_tasks import (
    DEFAULT_MAX_NEW_TOKENS,
    LENGTHS,
    NO_THINK_SUFFIX,
    TASKS,
    THINK_PREFIX,
    is_overlong,
    load_longreason,
    load_longrlvr,
    load_ruler_qa,
    longreason_reward,
    longrlvr_scores,
    overlong_reward,
    parse_choice,
    qa_em_f1,
    ruler_qa_reward,
    split_longreason,
)
from keys_values.rl.runtime import SingleDevice


def truncate_prompt(ids: torch.Tensor, budget: int) -> torch.Tensor:
    """Dense-truncated baseline (same semantics as
    `examples/rl/grpo_longproc.py`): keep the first ``budget // 4`` and the
    last ``budget - budget // 4`` tokens, cutting the middle of the context
    (task instructions at the head, question at the tail). Applied in
    training and evaluation alike. ``budget <= 0`` = off."""
    if budget <= 0 or ids.shape[-1] <= budget:
        return ids
    head_n = budget // 4
    return torch.cat((ids[:head_n], ids[-(budget - head_n) :]), dim=-1)


def score(task: str, text: str, rec: dict) -> float:
    """Training reward / eval score of one completion."""
    if task == "longreason":
        return longreason_reward(text, rec["answer"])
    if task == "longrlvr":
        return longrlvr_scores(text, rec)["reward"]
    return ruler_qa_reward(text, rec["outputs"])


def save_training_state(
    path: Path,
    gpt_model: GPT,
    optimizer: torch.optim.Optimizer,
    step: int,
    history: list,
    rng: random.Random,
) -> None:
    """Everything needed to continue a run after `step`: weights, optimizer
    state, `history`, and the states of the record-sampling and torch RNGs.
    Written to a temporary file first, so a kill during the write leaves the
    previous checkpoint intact."""
    state = {
        "step": step,
        "model": gpt_model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "history": history,
        "py_rng": rng.getstate(),
        "torch_rng": torch.random.get_rng_state(),
        "cuda_rng": (
            torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        ),
    }
    tmp = path.with_name(path.name + ".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def load_training_state(
    path: Path,
    gpt_model: GPT,
    optimizer: torch.optim.Optimizer,
    rng: random.Random,
) -> tuple:
    """Inverse of :func:`save_training_state`; returns ``(step, history)``."""
    state = torch.load(path, map_location="cpu", weights_only=False)
    gpt_model.load_state_dict(state["model"], strict=True)
    optimizer.load_state_dict(state["optimizer"])
    py_rng = state["py_rng"]
    rng.setstate((py_rng[0], tuple(py_rng[1]), py_rng[2]))
    torch.random.set_rng_state(state["torch_rng"])
    if state["cuda_rng"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda_rng"])
    return state["step"], state["history"]


def build_policy(
    checkpoint_dir: str,
    device: str,
    kv_cache_name: str,
    cache_length: int,
    chunk_size: int,
    max_batch_size: int,
    disable_flashinfer: bool = False,
    fast_generate_chunk_size: int = 0,
    load_weights: bool = True,
    policy_checkpoint: str | None = None,
):
    """The policy on `device` ("cpu" or "cuda") with its KV caches, and the
    single-token inference object for its rollouts. `load_weights=False`
    leaves the weights uninitialized: the rollout workers of --rollout-split
    get theirs from the trainer."""
    checkpoint_dir = Path(checkpoint_dir)
    dtype = torch.float32 if device == "cpu" else torch.bfloat16
    fabric = SingleDevice.create(device)
    config = Config.from_file(checkpoint_dir / "model_config.yaml")
    check_valid_checkpoint_dir(checkpoint_dir)
    # H2O-family caches: protect the recently read tail (question at the end).
    cache_kwargs = {}
    if kv_cache_name.startswith(("h2o", "qh2o")) and "orig" not in kv_cache_name:
        cache_kwargs["grace_period"] = cache_length // 16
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
            name=kv_cache_name,
            cache_length=cache_length,
            chunk_size=chunk_size,
            cache_kwargs=cache_kwargs,
        ),
        sdpa=SDPAArgs(
            flex_attention=fabric.device.type == "cuda",  # Flex needs CUDA
            flex_extend_kv=False,
            flashinfer_attention=not disable_flashinfer,
        ),
        devices=1,
    )
    with fabric.init_module(empty_init=True):
        gpt_model = GPT(config, **mha_kwargs)
    if load_weights:
        load_checkpoint(gpt_model, checkpoint_dir / LIT_MODEL_FNAME)
        if policy_checkpoint:
            sd = torch.load(policy_checkpoint, map_location="cpu", weights_only=False)
            if "model" in sd and "optimizer" in sd:
                # A resume checkpoint (--checkpoint-every): take its weights
                sd = sd["model"]
            gpt_model.load_state_dict(sd, strict=True)
            print(f"loaded policy from {policy_checkpoint}", flush=True)
    gpt_model.to(fabric.device)
    gpt_model.assign_kv_caches(
        KVCacheFactory.create(
            gpt_model=gpt_model,
            name=kv_cache_name,
            max_batch_size=max_batch_size,
            cache_length=cache_length,
            dtype=dtype,
            cache_kwargs=cache_kwargs,
        )
    )
    return gpt_model, create_rollout_inference(
        gpt_model, chunk_size, fast_generate_chunk_size
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--task", required=True, choices=TASKS)
    p.add_argument(
        "--max-length",
        default="32k",
        choices=LENGTHS,
        help="Target context length (RULER: generated to fit, counted with "
        "the model tokenizer incl. RULER's 32-token generation budget; "
        "LongReason: the dataset split of that name).",
    )
    p.add_argument("--model", default="Qwen/Qwen3-1.7B")
    p.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    p.add_argument(
        "--no-think",
        action="store_true",
        help="Qwen3: append an empty <think></think> block to the prompt "
        "(non-thinking mode), in training and evaluation.",
    )
    p.add_argument(
        "--think-prefix",
        action="store_true",
        help="Qwen3 *-Thinking-2507 checkpoints: end the prompt with an "
        "opened <think> block, as their chat template does. Completions "
        "are scored as starting inside it, so one without </think> has no "
        "answer. Training and evaluation.",
    )
    p.add_argument(
        "--eval-temperature",
        type=float,
        default=0.0,
        help="0 (default): greedy evaluation. > 0: sample evaluation "
        "completions at this temperature with --eval-top-p, from the same "
        "random seed in every evaluation (Qwen3 thinking mode: 0.6 / 0.95; "
        "greedy decoding can loop there).",
    )
    p.add_argument("--eval-top-p", type=float, default=0.95)
    p.add_argument(
        "--eval-samples",
        type=int,
        default=1,
        help="Completions sampled per evaluation question, in one batch (the "
        "score is their mean). Decoding time per token hardly depends on "
        "the batch size, so k samples cost about the same time as one. "
        "Needs --eval-temperature > 0 if > 1.",
    )
    p.add_argument(
        "--checkpoint-every",
        type=int,
        default=0,
        help="Save <out-dir>/ckpt.pt (weights, optimizer state, history, RNG "
        "states) after every N steps; 0 = off. Continue with --resume.",
    )
    p.add_argument(
        "--skip-initial-eval",
        action="store_true",
        help="No evaluation before the first step (evaluate the base model "
        "in a separate --eval-only run instead).",
    )
    p.add_argument(
        "--save-weights-every",
        type=int,
        default=0,
        help="Save the weights alone to <out-dir>/step<N>.pt after every N "
        "steps (0 = off), for evaluating the policy in a separate process "
        "with --eval-only --checkpoint.",
    )
    p.add_argument(
        "--resume",
        action="store_true",
        help="Continue from <out-dir>/ckpt.pt if it exists (else start from "
        "scratch, so the same command works for the first start and for "
        "restarts). Also reuses the per-question results of an interrupted "
        "evaluation (<out-dir>/eval_<tag>.jsonl).",
    )
    p.add_argument("--kv-cache-name", default="h2o-default")
    p.add_argument(
        "--cache-length",
        type=int,
        default=0,
        help="KV cache budget; 0 = size to the longest prompt + "
        "max-new-tokens (dense).",
    )
    p.add_argument("--group-size", type=int, default=8)
    p.add_argument(
        "--prompts-per-update",
        type=int,
        default=1,
        help="Gradient accumulation: prompts (each with group-size "
        "rollouts) folded into one optimizer update.",
    )
    p.add_argument(
        "--adv-mode",
        choices=["grpo", "rloo"],
        default="grpo",
        help="Group advantage: GRPO z-normalization or RLOO leave-one-out.",
    )
    p.add_argument(
        "--max-new-tokens",
        type=int,
        default=None,
        help="Generation cutoff. Default per task: "
        + ", ".join(f"{k} {v}" for k, v in DEFAULT_MAX_NEW_TOKENS.items())
        + " (RULER's QA budget; LongReason's prompt asks for step-by-step "
        "analysis).",
    )
    p.add_argument("--steps", type=int, default=150)
    p.add_argument("--lr", type=float, default=1e-6)
    p.add_argument(
        "--optimizer",
        choices=["adamw", "paged_adamw8bit"],
        default="adamw",
        help="paged_adamw8bit keeps optimizer states in CPU-paged "
        "memory (needed for 7B+ full fine-tuning on 48GB).",
    )
    p.add_argument("--chunk-size", type=int, default=1024)
    p.add_argument("--layers-per-cell", type=int, default=1)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--eval-every", type=int, default=50)
    p.add_argument(
        "--n-eval",
        type=int,
        default=24,
        help="Held-out eval records (LongReason has 145 per length).",
    )
    p.add_argument(
        "--n-train",
        type=int,
        default=None,
        help="Training records (default: 512 for RULER, generated from the "
        "train split, and for LongRLVR; the whole 649-question train split "
        "for LongReason).",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Training-record sampling and rollout seed. The generated "
        "RULER prompts and both splits do not depend on it.",
    )
    p.add_argument("--out-dir", default="runs/grpo_longctx")
    p.add_argument(
        "--disable-flashinfer",
        action="store_true",
        help="Do not use the FlashInfer kernels (SDPAArgs(flashinfer_attention="
        "False)), e.g. for GQA group sizes they reject; H2O chunks then use "
        "the 2x FlexAttention baseline on CUDA.",
    )
    p.add_argument("--access-token", default=None)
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
        "--grad-micro-batch",
        type=int,
        default=None,
        help="Sequences per chunked backward pass (default: whole group in "
        "one pass). Every memory term of the chunked backward scales with "
        "the batch size, so 1 or 2 divides the gradient-phase peak by G or "
        "G/2. Exact: gradients and loss equal the single-pass ones.",
    )
    p.add_argument(
        "--rollout-split",
        default=None,
        help="Rollouts of a group per GPU, e.g. '4,4' or '0,4,4' for "
        "--group-size 8: the first number is the training GPU's share (0: it "
        "only runs the gradient pass), every further number starts a rollout "
        "worker process on the next visible GPU (CUDA_VISIBLE_DEVICES order), "
        "which holds a copy of the policy and generates that many rollouts in "
        "parallel. For exact attention at lengths where the KV caches of a "
        "whole group do not fit on one GPU. Weights are passed to the workers "
        "through a file after every optimizer step (--rollout-weights-dir). "
        "Default: all rollouts on the training GPU.",
    )
    p.add_argument(
        "--rollout-micro-batch",
        type=int,
        default=0,
        help="N > 0: every GPU generates its rollouts in batches of at most "
        "N, one after the other (less memory, more time). 0 (default): one "
        "batch.",
    )
    p.add_argument(
        "--rollout-weights-dir",
        default=None,
        help="With --rollout-split: directory of the file that passes the "
        "weights to the rollout workers (as large as the model, rewritten "
        "after every optimizer step). Default: /dev/shm if it exists, else "
        "--out-dir.",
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
    p.add_argument("--backward-tmp-gb", type=float, default=0.0)
    p.add_argument(
        "--dense-baseline",
        action="store_true",
        help="Dense-RL baseline (one full-sequence backward). Pair "
        "with --kv-cache-name dense-default and a cache "
        "length >= prompt + max-new-tokens.",
    )
    p.add_argument(
        "--truncate-prompt",
        type=int,
        default=0,
        help="Dense-truncated baseline: keep the first budget//4 and last "
        "budget - budget//4 prompt tokens (0 = off). Train and eval.",
    )
    p.add_argument(
        "--overlong-penalty",
        type=float,
        default=0.0,
        help="Subtract this from the reward of a rollout that used the full "
        "--max-new-tokens budget without EOS. 0 = off (default). "
        "overlong_frac is logged regardless.",
    )
    p.add_argument(
        "--eval-only",
        action="store_true",
        help="Evaluate the base model (or --checkpoint) and write "
        "eval_base.json; no training data is generated.",
    )
    p.add_argument(
        "--checkpoint",
        default=None,
        help="state_dict (final.pt, step<N>.pt) or resume checkpoint "
        "(ckpt.pt) to load before evaluating; with --eval-only this scores a "
        "trained policy.",
    )
    p.add_argument(
        "--dump-rollouts",
        type=int,
        default=0,
        help="Append the first N decoded training completions of every "
        "step, with gold answer and reward, to <out-dir>/rollouts.jsonl "
        "(each cut to 2000 chars). 0 = off.",
    )
    return p


def main() -> None:
    p = build_parser()
    args = p.parse_args()
    if args.max_new_tokens is None:
        args.max_new_tokens = DEFAULT_MAX_NEW_TOKENS[args.task]
    if args.max_new_tokens < 1:
        p.error(f"--max-new-tokens must be >= 1, got {args.max_new_tokens}")
    if args.prompts_per_update < 1:
        p.error(f"--prompts-per-update must be >= 1, got {args.prompts_per_update}")
    if args.eval_samples < 1:
        p.error(f"--eval-samples must be >= 1, got {args.eval_samples}")
    if args.eval_samples > 1 and not args.eval_temperature > 0:
        p.error("--eval-samples > 1 needs --eval-temperature > 0")
    if args.save_weights_every < 0:
        p.error(f"--save-weights-every must be >= 0, got {args.save_weights_every}")
    if args.checkpoint_every < 0:
        p.error(f"--checkpoint-every must be >= 0, got {args.checkpoint_every}")
    if args.no_think and args.think_prefix:
        p.error("--no-think and --think-prefix are mutually exclusive")
    if args.rollout_micro_batch < 0:
        p.error(f"--rollout-micro-batch must be >= 0, got {args.rollout_micro_batch}")
    rollout_split = [args.group_size]
    if args.rollout_split:
        try:
            rollout_split = parse_rollout_split(args.rollout_split, args.group_size)
        except ValueError as ex:
            p.error(f"--rollout-split: {ex}")
    # Largest batch a GPU generates in one go
    rollout_micro = args.rollout_micro_batch or args.group_size
    split_rollouts = len(rollout_split) > 1 or args.rollout_micro_batch > 0
    prompt_suffix = NO_THINK_SUFFIX if args.no_think else ""
    if args.think_prefix:
        prompt_suffix = THINK_PREFIX

    torch.manual_seed(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fabric = SingleDevice.create(args.device)

    checkpoint_dir = auto_download_checkpoint(
        model_name=args.model, access_token=args.access_token
    )
    tokenizer = Tokenizer(checkpoint_dir)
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

    # Data. Lengths are counted with the model tokenizer on the raw task
    # prompt (RULER's definition); the chat template adds a few tokens.
    def count_tokens(s: str) -> int:
        return int(tokenizer.encode(s).numel())

    t0 = time.perf_counter()
    if args.task == "longreason":
        train_all, eval_all = split_longreason(load_longreason(args.max_length))
        train_records = [] if args.eval_only else train_all[: args.n_train]
        eval_records = eval_all[: args.n_eval]
    elif args.task == "longrlvr":
        if args.n_train is None:
            args.n_train = 512
        eval_records = load_longrlvr("eval", args.max_length, count_tokens, args.n_eval)
        train_records = (
            []
            if args.eval_only
            else load_longrlvr(
                "train",
                args.max_length,
                count_tokens,
                args.n_train,
                exclude_questions=[r["question"] for r in eval_records],
            )
        )
    else:
        if args.n_train is None:
            args.n_train = 512
        eval_records = load_ruler_qa(
            args.task, "eval", args.max_length, count_tokens, args.n_eval
        )
        train_records = (
            []
            if args.eval_only
            else load_ruler_qa(
                args.task, "train", args.max_length, count_tokens, args.n_train
            )
        )
    print(
        f"{args.task}/{args.max_length}: {len(train_records)} train, "
        f"{len(eval_records)} eval records ({time.perf_counter() - t0:.0f}s)",
        flush=True,
    )
    if not eval_records or not (args.eval_only or train_records):
        raise ValueError("no records loaded")

    def encode(rec) -> torch.Tensor:
        ids = tokenizer.encode(prompt_style.apply(rec["input"]) + prompt_suffix)
        return truncate_prompt(ids, args.truncate_prompt)

    train_enc = [encode(r) for r in train_records]
    eval_enc = [encode(r) for r in eval_records]
    lens = [int(e.numel()) for e in train_enc + eval_enc]
    max_len = max(lens)
    cache_length = args.cache_length or (max_len + args.max_new_tokens + 8)
    print(
        f"prompt tokens: min={min(lens)} avg={sum(lens)//len(lens)} max={max_len}; "
        f"max_new_tokens={args.max_new_tokens}; "
        f"cache={args.kv_cache_name}@{cache_length} "
        f"({'EVICTING' if cache_length < max_len else 'no eviction'})",
        flush=True,
    )

    # Model + caches.
    # Gradient cells only: FlexAttention on CUDA with their own kv_lens=None
    # args (they must not inherit the MHA's kv_lens); reaches the training
    # replay cache via grpo_step.
    train_cache_kwargs = gradient_train_cache_kwargs(
        chunk_size=args.chunk_size, device=fabric.device
    )
    policy_kwargs = dict(
        checkpoint_dir=str(checkpoint_dir),
        device=args.device,
        kv_cache_name=args.kv_cache_name,
        cache_length=cache_length,
        chunk_size=args.chunk_size,
        disable_flashinfer=args.disable_flashinfer,
        fast_generate_chunk_size=args.fast_generate_chunk_size,
    )
    # One single-token inference object for training rollouts (batch
    # group_size) and one for eval (batch 1), reused for the whole run: with
    # --fast-generate-chunk-size > 0 each compiles its graph once (and after
    # a reset), not once per step or record.
    gpt_model, rollout_inference = build_policy(
        **policy_kwargs,
        max_batch_size=max(
            min(rollout_split[0], rollout_micro) if split_rollouts else args.group_size,
            args.eval_samples,
        ),
        policy_checkpoint=args.checkpoint,
    )
    eval_inference = create_rollout_inference(
        gpt_model, args.chunk_size, args.fast_generate_chunk_size
    )
    # Set after an optimizer step (--fast-reset-after-step): reset the eval
    # object before its next use
    eval_inference_stale = False

    def decode(row: torch.Tensor) -> str:
        toks = row[row != pad_id]
        text = tokenizer.decode(toks) if toks.numel() else ""
        # --think-prefix: the completion starts inside the thinking block
        return "<think>" + text if args.think_prefix else text

    @torch.no_grad()
    def eval_model(tag: str, file_tag: str | None = None) -> dict:
        """Evaluation over the held-out records: greedy, or with
        --eval-temperature > 0, --eval-samples completions per record,
        sampled from a seed fixed per record. The result of every record is
        appended to ``<out-dir>/eval_<file_tag>.jsonl`` when it is done
        (`file_tag` defaults to `tag`; name it by the training step, so that
        a file always belongs to one set of weights); with --resume,
        records found there are not evaluated again."""
        nonlocal eval_inference_stale
        gpt_model.eval()
        sampled = args.eval_temperature > 0
        k = args.eval_samples
        path = out_dir / f"eval_{(file_tag or tag).replace(' ', '')}.jsonl"
        rows = {}
        if args.resume and path.exists():
            with open(path) as f:
                for line in f:
                    row = json.loads(line)
                    rows[row["id"]] = row
        else:
            path.write_text("")
        if sampled:
            # The training RNG stream continues where it was afterwards
            rng_state = torch.random.get_rng_state()
            cuda_rng_state = (
                torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
            )
        if eval_inference_stale:
            eval_inference.reset()
            eval_inference_stale = False
        t_start = time.perf_counter()
        for idx, (rec, ids) in enumerate(zip(eval_records, eval_enc)):
            if rec["id"] in rows:
                continue
            if sampled:
                # Per record, so a record's samples do not depend on which
                # other records were evaluated before it
                torch.manual_seed(args.seed * 1000003 + idx)
            prompt = ids.unsqueeze(0).repeat(k, 1).to(fabric.device)
            gpt_model.set_max_seq_length(int(prompt.shape[1]) + args.max_new_tokens)
            comp = generate_completions(
                inference=eval_inference,
                prompt_ids=prompt,
                max_new_tokens=args.max_new_tokens,
                temperature=args.eval_temperature if sampled else 1.0,
                top_k=None if sampled else 1,
                top_p=args.eval_top_p if sampled else 1.0,
                eos_token_id=eos_id,
                pad_token_id=pad_id,
                # The cache buffers are shared with the training rollout /
                # backward, which updates them in place: inference_mode would
                # taint them.
                no_inference_mode=True,
            )
            row = {"id": rec["id"], "score": [], "len": [], "overlong": [], "text": []}
            for crow in comp:
                text = decode(crow)
                # Kept so that evaluations can be rescored later (e.g. by a
                # judge model) without generating again
                row["text"].append(text)
                row["score"].append(float(score(args.task, text, rec)))
                row["len"].append(int((crow != pad_id).sum().item()))
                row["overlong"].append(
                    1.0
                    if is_overlong(crow, pad_id, args.max_new_tokens, eos_id)
                    else 0.0
                )
                if args.task == "longreason":
                    parts = {"parsed": float(parse_choice(text) is not None)}
                elif args.task == "longrlvr":
                    parts = longrlvr_scores(text, rec)
                    parts.pop("reward")
                else:
                    em, f1 = qa_em_f1(text, rec["outputs"])
                    parts = {"em": em, "f1": f1}
                for key, val in parts.items():
                    row.setdefault(key, []).append(float(val))
            rows[rec["id"]] = row
            with open(path, "a") as f:
                f.write(json.dumps(row) + "\n")
            if len(rows) % 8 == 0 and len(rows) < len(eval_records):
                done = [v for r in rows.values() for v in r["score"]]
                print(
                    f"[eval @ {tag}] {len(rows)}/{len(eval_records)} records, "
                    f"score so far {sum(done) / len(done):.3f} "
                    f"| {time.perf_counter() - t_start:.0f}s",
                    flush=True,
                )
        if sampled:
            torch.random.set_rng_state(rng_state)
            if cuda_rng_state is not None:
                torch.cuda.set_rng_state_all(cuda_rng_state)

        def mean(key: str) -> float:
            vals = [v for rec in eval_records for v in rows[rec["id"]][key]]
            return sum(vals) / len(vals)

        n = len(eval_records)
        res = {
            "score": mean("score"),
            "n": n,
            "samples": k,
            "mean_len": mean("len"),
            "truncated_frac": mean("overlong"),
        }
        if args.task == "longreason":
            res["parsed_frac"] = mean("parsed")
            extra = f" | parsed {res['parsed_frac']:.2f}"
        elif args.task == "longrlvr":
            res["parsed_frac"] = mean("parsed")
            res["answer_f1"] = mean("answer_f1")
            res["chunk_f"] = mean("chunk_f")
            extra = (
                f" | answer_f1 {res['answer_f1']:.3f} chunk_f {res['chunk_f']:.3f}"
                f" parsed {res['parsed_frac']:.2f}"
            )
        else:
            res["em"] = mean("em")
            res["f1"] = mean("f1")
            extra = f" | em {res['em']:.3f} f1 {res['f1']:.3f}"
        print(
            f"[eval @ {tag}] {args.task}/{args.max_length} score "
            f"{res['score']:.3f} (n={n} x {k}){extra} "
            f"| mean len {res['mean_len']:.0f} "
            f"| truncated {res['truncated_frac']:.2f} "
            f"| {time.perf_counter() - t_start:.0f}s",
            flush=True,
        )
        return res

    if args.eval_only:
        res = eval_model("checkpoint" if args.checkpoint else "base")
        with open(out_dir / "eval_base.json", "w") as f:
            json.dump(res, f, indent=2)
        return

    if args.optimizer == "adamw":
        optimizer = torch.optim.AdamW(gpt_model.parameters(), lr=args.lr)
    else:
        import bitsandbytes as bnb

        optimizer = bnb.optim.PagedAdamW8bit(gpt_model.parameters(), lr=args.lr)

    def write_history() -> None:
        with open(out_dir / "history.json", "w") as f:
            json.dump(history, f, indent=2)

    rng = random.Random(args.seed)
    ckpt_path = out_dir / "ckpt.pt"
    start_step = 0
    if args.resume and ckpt_path.exists():
        start_step, history = load_training_state(ckpt_path, gpt_model, optimizer, rng)
        print(f"resumed from {ckpt_path} at step {start_step}", flush=True)
    elif args.skip_initial_eval:
        history = []
    else:
        history = [{"step": 0, "eval": eval_model("step 0")}]
    write_history()
    dumper = RolloutDumper(out_dir, args.dump_rollouts)
    workers = None
    if len(rollout_split) > 1:
        # --rollout-split: one rollout worker process per further GPU
        num_workers = len(rollout_split) - 1
        worker_gpus = [None] * num_workers
        if args.device == "cuda":
            visible = os.environ.get("CUDA_VISIBLE_DEVICES")
            gpus = (
                [g.strip() for g in visible.split(",") if g.strip()]
                if visible
                else [str(i) for i in range(torch.cuda.device_count())]
            )
            if len(gpus) < len(rollout_split):
                raise ValueError(
                    f"--rollout-split {args.rollout_split} needs "
                    f"{len(rollout_split)} GPUs, {len(gpus)} are visible"
                )
            worker_gpus = gpus[1 : 1 + num_workers]
        weights_dir = args.rollout_weights_dir or (
            "/dev/shm" if Path("/dev/shm").is_dir() else out_dir
        )
        t_workers = time.perf_counter()
        workers = RolloutWorkers(
            build_fn=build_policy,
            build_kwargs=[
                dict(
                    policy_kwargs,
                    max_batch_size=min(share, rollout_micro),
                    load_weights=False,
                )
                for share in rollout_split[1:]
            ],
            visible_gpus=worker_gpus,
            weights_path=Path(weights_dir) / f"kv_rollout_weights_{out_dir.name}.pt",
        )
        atexit.register(workers.close)
        workers.sync_weights(gpt_model)
        print(
            f"rollouts per GPU {rollout_split} (training GPU first); workers on "
            f"{'; '.join(workers.devices)}; weights via {workers.weights_path} "
            f"({time.perf_counter() - t_workers:.0f}s)",
            flush=True,
        )
    if args.rollout_micro_batch:
        print(f"rollouts in batches of at most {args.rollout_micro_batch}", flush=True)
    K = args.prompts_per_update
    micros = list(range(K))
    for step in range(start_step + 1, args.steps + 1):
        t0 = time.perf_counter()
        micro_metrics = []
        problems: list[str] = []
        prompt_lens: list[int] = []
        step_len: list[int] = []
        step_spread: list[float] = []
        step_overlong: list[float] = []
        step_raw: list[float] = []
        for k in micros:
            i = rng.randrange(len(train_records))
            rec = train_records[i]
            problems.append(rec["id"])
            prompt_ids = train_enc[i].unsqueeze(0).to(fabric.device)
            prompt_lens.append(int(prompt_ids.shape[1]))

            def reward_fn(p_ids, completion_ids, rec=rec, k=k):
                vals = []
                texts = []
                for row in completion_ids:
                    over = is_overlong(row, pad_id, args.max_new_tokens, eos_id)
                    step_overlong.append(1.0 if over else 0.0)
                    step_len.append(int((row != pad_id).sum().item()))
                    text = decode(row)
                    texts.append(text)
                    r = score(args.task, text, rec)
                    step_raw.append(float(r))
                    vals.append(overlong_reward(r, over, args.overlong_penalty))
                step_spread.append(1.0 if max(vals) - min(vals) > 1e-9 else 0.0)
                gold = (
                    rec["outputs"] if args.task.startswith("ruler") else rec["answer"]
                )
                dumper.add(texts, vals, gold=gold, micro=k, problem=rec["id"])
                return torch.tensor(vals, dtype=torch.float32)

            rollout_fn = None
            if split_rollouts:
                rollout_fn = split_rollout_fn(
                    gpt_model,
                    rollout_inference,
                    split=rollout_split,
                    workers=workers,
                    seed=rollout_seed(args.seed, step, k),
                    max_new_tokens=args.max_new_tokens,
                    micro_batch=args.rollout_micro_batch or None,
                    pad_token_id=pad_id,
                    temperature=args.temperature,
                    eos_token_id=eos_id,
                )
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
                    optimizer_step=False,
                    grad_scale=1.0 / K,
                    backward_tmp_gb=args.backward_tmp_gb,
                    dense_baseline=args.dense_baseline,
                    grad_micro_batch=args.grad_micro_batch,
                    rollout_is_cap=args.rollout_is_cap,
                    train_cache_kwargs=train_cache_kwargs,
                    inference=rollout_inference,
                    rollout_fn=rollout_fn,
                    # Phase times: what the rollouts cost on how many GPUs
                    profile=split_rollouts,
                )
            )
        # No optimizer step without signal: the gradient is zero, but Adam's
        # momentum would still move the weights.
        stepped = has_signal(micro_metrics)
        if stepped:
            optimizer.step()
            if args.fast_reset_after_step:
                # New weights: rebuild the compiled single-token graphs
                rollout_inference.reset()
                eval_inference_stale = True
            if workers is not None:
                workers.sync_weights(
                    gpt_model, reset_inference=args.fast_reset_after_step
                )
        dumper.flush(step)
        dt = time.perf_counter() - t0
        agg = aggregate_step_metrics(
            [
                {
                    "micros": micros,
                    "problems": problems,
                    "micro_metrics": micro_metrics,
                    "step_len": step_len,
                    "step_spread": step_spread,
                    "step_overlong": step_overlong,
                    "step_raw": step_raw,
                }
            ]
        )
        entry = {
            "step": step,
            "reward": agg.pop("reward"),
            "sec": dt,
            "prompt_len": sum(prompt_lens) // len(prompt_lens),
            **agg,
            "optimizer_step": int(stepped),
        }
        if split_rollouts:
            entry["rollout_gpus"] = len(rollout_split)
            entry["gen_sec"] = sum(m["gen_time_ms"] for m in micro_metrics) / 1000
            entry["grad_sec"] = sum(m["grad_time_ms"] for m in micro_metrics) / 1000
        msg = (
            f" | len {entry['mean_len']:.0f} spread {entry['spread']:.2f}"
            f" overlong_frac {entry['overlong_frac']:.2f}"
            f" raw {entry['reward_raw']:.3f} | ctx {entry['prompt_len']}"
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
        if "gen_sec" in entry:
            msg += (
                f" | rollouts {entry['gen_sec']:.0f}s on {entry['rollout_gpus']} "
                f"GPU(s), gradient {entry['grad_sec']:.0f}s"
            )
        print(
            f"step {step:4d} | reward {entry['reward']:.3f} | {dt:.1f}s{msg}",
            flush=True,
        )
        history.append(entry)
        if step % args.eval_every == 0 and step < args.steps:
            history.append({"step": step, "eval": eval_model(f"step {step}")})
        write_history()
        if args.save_weights_every and step % args.save_weights_every == 0:
            weights = out_dir / f"step{step}.pt"
            torch.save(gpt_model.state_dict(), weights.with_name(weights.name + ".tmp"))
            os.replace(weights.with_name(weights.name + ".tmp"), weights)
        if args.checkpoint_every and step % args.checkpoint_every == 0:
            t_ckpt = time.perf_counter()
            save_training_state(ckpt_path, gpt_model, optimizer, step, history, rng)
            print(
                f"checkpoint at step {step} ({time.perf_counter() - t_ckpt:.0f}s)",
                flush=True,
            )

    torch.save(gpt_model.state_dict(), out_dir / "final.pt")
    history.append(
        {"step": args.steps, "eval": eval_model("final", file_tag=f"step {args.steps}")}
    )
    write_history()
    print(f"done; artifacts in {out_dir}")


if __name__ == "__main__":
    main()
