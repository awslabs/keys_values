# Stretching the GRPO experiments: larger X, larger Y

What we have (Qwen3-1.7B, Polaris difficulty 1-2, 32k cutoff, groups of 8,
`--prompts-per-update 4`, 100 steps, one L40S, AIME24/AIME25 avg@4, n=30):

| arm | `--cache-length` | AIME24 | AIME25 | grad peak |
|---|---:|---:|---:|---:|
| base model (no training) | - | 0.483 | 0.383 | - |
| dense (`--dense-baseline`) | 33792 | 0.525 | 0.325 | 32 GiB |
| H2O K=16384 (`--grad-micro-batch 2`) | 16384 | 0.500 | 0.350 | 22 GiB |
| H2O K=32768 (`--grad-micro-batch 1`) | 32768 | 0.492 | 0.383 | 22.5 GiB |
| H2O K=8192 (step 100, see note) | 8192 | 0.35 | 0.28 | - |

Note on K=8192: the step-100 numbers above are the last before collapse; the
run drifted to the length cutoff and ended at 0.04 on both sets.

Step times: A100 (Matthias, seed 1) dense 2.1-5.6 h, H2O K=16384 1.0-2.7 h
(steps 1-9: 35 vs 18 GPU-hours); L40S dense 1.5-4 h, H2O 1.5-2.5 h. One AIME
set (n=30, avg@4) at 32k takes several hours. Decode (7B, L40S, batch 8,
FlashInfer; `docs/DECODE_BENCH.md` on the `decode-bench` branch): dense 219/166/OOM/OOM tok/s at
4k/8k/16k/32k, H2O K=8192 203/136/137/137. Reference point: Sparrow
(arXiv 2606.08446), dense 1.7B after one Polaris epoch at 37k, 0.57/0.43,
on 4-32 H200s. Noise: with 30 problems x 4 samples the standard error of an
avg@4 near 0.5 is about 0.05, so every difference in the table above is
within one-seed noise. Each axis below says what changes in the command,
what it tests, memory (40 vs 80 GB), time, and the risk.

## Memory model used below

KV bytes per token (bf16, K and V) = `2 * L * n_kv * hd * 2 B`:
1.7B (L=28, n_kv=8, hd=128) 112 KiB; 4B and 8B (L=36, n_kv=8, hd=128)
144 KiB. Rollout-phase peak is weights plus the cache for batch 8 at
`--cache-length`: dense 32k (33792 slots) is 31 GB for 1.7B and 40 GB for
4B/8B; H2O K=16384 is 15 GB and 19 GB. Weights bf16: 3.4 / 8.0 / 16.4 GB.
Gradient-phase peak = weights + grads + 8-bit Adam state (two 8-bit moments
are one bf16 weight copy, so together 3 x weights) + activation terms. The activation terms scale with `L * d` (dense) or with
K and `L * d` (H2O, `--grad-micro-batch 1` halves the K=16384 figure).
Scaling the measured 1.7B peaks by `L * d` (1.61x for 4B, 2.57x for 8B):

| model | arm | rollout peak | grad peak | 40 GB | 80 GB |
|---|---|---:|---:|---|---|
| 1.7B | dense 32k | 34 GB | 34 GB (measured) | tight | ok |
| 1.7B | H2O K=16384 | 18 GB | 24 GB (measured) | ok | ok |
| 4B | dense 32k | 48 GB | ~60 GB (est.) | OOM | ok |
| 4B | H2O K=16384, mb=1 | 27 GB | ~35 GB (est.) | tight | ok |
| 8B | dense 32k | 56 GB | ~110 GB (est.) | OOM | OOM |
| 8B | H2O K=16384, mb=1 | 36 GB | ~65 GB (est.) | OOM | ok |

Estimates carry +-30%; the first step's `dev peak` settles them. 8B dense at
32k needs `--lora-r` (no full grads or Adam state) or an 80 GB card plus
offload, which is itself a result for the paper.

## Axes

### 1. Model size: Qwen3-4B, Qwen3-8B at 32k

- Command: `--model Qwen/Qwen3-4B` (or `Qwen3-8B`), everything else from the
  recipe; `--grad-micro-batch 1` on the H2O arm.
- Tests: whether the dense-fits / H2O-fits boundary moves where the memory
  model says (dense 4B OOMs on 40 GB at rollout, H2O 4B fits; 8B only H2O on
  80 GB), and whether the H2O gain persists when traces get longer (bigger
  models think longer on AIME).
- Memory: table above. Dense 4B and anything 8B need 80 GB.
- Time: decode is bandwidth-bound (weights + KV read per token), backward is
  proportional to parameters x tokens. Expect 4B at 1.5-2.5x the 1.7B step
  (2-6 h per step H2O, A100), 8B at 2.5-4x (3-10 h). 100 steps of 4B is 1-3
  weeks on one GPU; data parallelism over 4 GPUs (`DATA_PARALLEL_PLAN.md`)
  brings it to a week.
- Risk: step-1 OOM on the estimated-tight rows; 8B is out of reach without
  80 GB cards. Eval time grows the same way.

### 2. Cutoff: 48k and 64k for 1.7B

- Command: `--max-new-tokens 49152 --cache-length 24576` or
  `--max-new-tokens 65536 --cache-length 32768`, `--grad-micro-batch 1`; the
  dense arm needs `--cache-length 50176` and `66560`.
- Tests: whether the 32k cutoff limits the 1.7B result. Only 3-6% of training
  rollouts are truncated at 32k (`overlong_frac` 0.00-0.09 in the logs), so
  64k buys little for 1.7B; it buys more for 4B/8B whose traces are longer,
  and it is where dense stops fitting: dense 64k KV for batch 8 is 61 GB for
  1.7B (80 GB only, tight) and 78 GB for 4B (does not fit anywhere with the
  weights). H2O K=32768 keeps the 22.5 GiB gradient peak at any cutoff.
- Memory: H2O 48k/64k on 40 GB; dense 64k 80 GB only.
- Time: per step roughly the same as 32k for 1.7B plus the truncated tail
  running longer; the eval at 64k takes longer in proportion to its tail.
- Risk: at 64k the H2O arm trains on sequences twice its cache; K=8192 at
  32k (ratio 1/4) collapsed, so K=32768 at 64k (ratio 1/2) is the furthest
  we know to be safe. Pair it with K=49152 if it drifts.

### 3. Cache ratio K / cutoff: find the knee

- Known: 1/4 (K=8192) collapses (length drifts to the cutoff), 1/2 works, 1
  works. Command: `--cache-length 12288 --grad-micro-batch 2` (3/8) and
  `--cache-length 20480 --grad-micro-batch 1` (5/8), seed 1, 100 steps, then
  seeds 2 and 3 for the winner.
- Tests: the paper's "how small can the cache be" curve; two more points turn
  three into a knee plot.
- Memory: between 22 and 22.5 GiB (K-linear); 40 GB.
- Time: as the K=16384 arm, 1-2.7 h per step; 100 steps 5-11 days per run.
- Risk: 3/8 may collapse late (K=8192 looked fine at step 100 and was 0.04 at
  200). Run to 200 steps, `--eval-every 50`, and watch `len` for drift.

### 4. Training length: 200 -> 500-1000 steps

- Command: `--steps 500` (or 1000), `--eval-every 100`,
  `--save-intermediate`.
- Tests: whether our curves are still rising toward Sparrow's one-epoch 0.57.
  200 steps x 4 prompts is 800 prompts, 6% of the 12415-problem
  difficulty-1-2 subset; 1000 steps x 8 prompts (axis 5) is two thirds.
- Memory: unchanged.
- Time: at 1-2.7 h per step, 500 steps is 3-8 weeks on one GPU; with 4-GPU
  data parallelism 1-3 weeks. Not feasible without it.
- Risk: there is no checkpoint/resume (`RUNNING_RL.md` section 6). A
  multi-week run that dies is lost. Implement first: save model state, the
  `PagedAdamW8bit` `state_dict()`, step index, `torch`/`random` RNG state
  and `history` every `--eval-every` steps; on resume load them and continue
  the step loop at `step+1` (problem order follows from the step index).
  About one day; required before anything beyond 200 steps.

### 5. Batch: `--prompts-per-update` 4 -> 8 / 16

- Command: `--prompts-per-update 8` with `torchrun --nproc_per_node 8` and
  `--distributed` (`RUNNING_RL.md` section 4). `--prompts-per-update 16` runs
  on the same 8 GPUs with two micro-batches per rank (`PPU // N = 2`) at
  about twice the step time; two nodes are needed only to keep one
  micro-batch per rank. The group split (phase 3) is not needed for this.
- Tests: whether more prompts per update (less gradient noise) is what
  separates us from Sparrow, independent of cache type. Also the paper's
  wall-clock comparison at the scale others train at.
- Memory: per GPU unchanged.
- Time: with N = PPU GPUs, a step is the longest micro-batch, same as PPU=4 on
  4 GPUs. 200 steps in 1-2 weeks.
- Risk: new recipe; `--lr 5e-6` was chosen at PPU=4 and may want retuning;
  results are not comparable with the PPU=4 table, so run both arms at the
  new PPU.

### 6. Data: difficulty bands, DeepScaleR, code

- Command: `--difficulty-min 3 --difficulty-max 4` (easier Polaris band;
  expect higher reward, lower `spread`); `--difficulty-min 0
  --difficulty-max 2` adds the never-solved 0/8 band to the recipe's 1-2
  (all-zero groups, no gradient; `spread` shows it). Training on the 0/8
  band alone needs a code change: `load_problems` skips the filter when
  `difficulty_max` is 0 (`if difficulty_max:`, and the help says 0 = no
  filter). `--train-dataset deepscaler` (1.7B already solves most of it,
  `spread` near 0 at 16k, see the argparse help).
- Tests: whether the H2O-vs-dense gap depends on how hard, hence how long,
  the problems are. Difficulty 1-2 was chosen because it gives spread ~0.5-1.
- Code (LiveCodeBench via TACO, as Sparrow): needs a code reward. Today
  `answer_reward` in `grpo_rlvr.py` is math-only (boxed answer plus
  `math_verify`). A code reward needs: a TACO entry in `TRAIN_SETS` with the
  prompt and test columns, extraction of the code block from the completion,
  a sandboxed executor that runs the hidden tests with a timeout and memory
  cap and returns pass/fail (binary reward), and a LiveCodeBench entry in
  `EVAL_SETS`. Executor isolation and per-rollout test time (8 rollouts x
  several tests x seconds each per group) are the work: about a week.
- Memory: unchanged (prompts stay a few hundred tokens). Time: code traces
  are longer; expect more `overlong_frac`.
- Risk: easier bands give little spread (wasted steps); code is a new reward
  surface with its own failure modes (test harness bugs look like policy
  collapse).

### 7. Baselines: a standard-stack GRPO run

- What: TRL `GRPOTrainer` (or veRL) with vLLM rollouts and dense training,
  Qwen3-1.7B, Polaris 1-2, 8 generations, 32k completions, 4 prompts per
  update, one A100, same eval. Report wall-clock per step, peak memory, and
  AIME24/25 next to our dense and H2O arms. `docs/grpo_integration.md`
  describes the repo's TRL trainer (`GRPOLongContextTrainer`); the baseline
  is plain TRL without it.
- Tests: the "faster on moderate hardware" claim. Our dense arm is a
  one-GPU reimplementation; readers will ask how the usual stack does on
  the same card.
- Memory, open question: TRL's vLLM colocate mode holds the vLLM engine
  (weights plus its KV blocks for 8 x 33k tokens, 31 GB in bf16 for 1.7B)
  next to the training model, gradients and optimizer state on the same
  GPU. On 40 GB this very likely OOMs; on 80 GB it may fit with a small
  `gpu_memory_utilization`. Server mode needs a second GPU for vLLM, which
  is then a 2-GPU baseline. Either outcome is a table row.
- Time: vLLM decodes faster than our FlashInfer path at batch 8; the
  dense backward is the same work. Expect 0.5-1x of our dense step.
- Risk: configuration effort (TRL versions, vLLM/torch pins next to our
  CUDA 12.8 install) can eat days; keep it in a separate venv.

### 8. Seeds: 3 per arm for the main table

- Command: `--seed 1`, `2`, `3` for dense, H2O K=16384, H2O K=32768 at 32k.
  Seeds also shuffle the training problems, so arms with the same seed see
  the same problem order (paired comparison).
- Tests: whether any of the 0.03-0.06 differences in the table is real.
- Memory: as the arms. Time: 200 steps, 8-22 days H2O and 17-47 days dense on
  one A100; dense needs 4-GPU data parallelism to finish in two weeks.
- Risk: none beyond GPU-time.

## Suggested allocation: 24 A100 (40 GB) for two weeks

p4d A100s are 40 GB, so dense 4B, anything 8B, and dense 64k are out on these
machines (axis 1, 2); do the 4B dense step-1 OOM probe anyway (15 minutes).

| GPUs | runs | notes |
|---:|---|---|
| 8 | 1.7B 32k dense, seeds 2 and 3, 4 GPUs each via data parallelism | 200 steps; seed 1 is running single-GPU |
| 3 | 1.7B 32k H2O K=16384 seeds 2, 3 (seed 1 running) and K=32768 seed 1 | single GPU each, 200 steps |
| 2 | 1.7B 32k H2O K=32768 seeds 2, 3 | single GPU |
| 2 | 1.7B 32k knee: K=12288, K=20480, seed 1 | 100 steps, `--eval-every 50` |
| 1 | 1.7B 64k H2O K=32768, seed 1 | 100 steps |
| 4 | 4B 32k H2O K=16384 mb=1, seed 1, data parallel | 100 steps; step-1 `dev peak` decides |
| 1 | TRL + vLLM dense baseline, 1.7B 32k | OOM is a result |
| 3 | spare: reruns, sharded eval, 4B dense OOM probe | |

Order: start the single-GPU rows today; start the data-parallel rows once
items 1-3 of `DATA_PARALLEL_PLAN.md` section (f) pass; implement
checkpoint/resume before any row is extended past 200 steps.
