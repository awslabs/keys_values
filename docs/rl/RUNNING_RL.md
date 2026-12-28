# Running the GRPO (RLVR) experiments on your own GPUs

Install the `rl-longproc` branch and run the GRPO arms we compare (dense cache
vs. bounded H2O cache) on a p4d/p4de (8 x A100, 40 or 80 GB, sm_80, Ubuntu).
One run uses one GPU. This is what `scripts/rl/provision_worker.sh` and the job
snippets from `scripts/rl/queue_rlvr_jobs.sh` do, minus our S3 job queue. The
driver is `examples/rl/grpo_rlvr.py`; `-h` is the reference for every flag here.

## 1. Install

```bash
git clone https://github.com/mmjerge/keys_values.git ~/keys_values
cd ~/keys_values && git checkout rl-longproc
```

The branch needs nothing beyond upstream `main` except `math-verify`
(`pyproject.toml`, `build_ext.py` and `keys_values/csrc/` are identical to
upstream). Pick the path that matches the CUDA toolkit on the machine.

**(a) CUDA 12.8 (p4d default).** Reuse a venv that already runs upstream
`main`, or create one following README.md "Installation with CUDA 12.8"
(`torch==2.10.0 torchmetrics==1.8.2 torchvision==0.25.0`, then
`litgpt[all,test,extra]`). Then, in that venv and on this branch:

```bash
source ~/venv/bin/activate
pip install -e .                      # re-point the editable install at this checkout
pip install math-verify==0.8.0        # symbolic answer verifier
```

`bitsandbytes` (paged AdamW 8-bit) and `datasets` come from `litgpt[extra]`;
any `0.45.2 <= bitsandbytes < 0.50` works with `PagedAdamW8bit`.

**(b) CUDA 13 image (our L40S workers).** `scripts/rl/requirements-worker.txt`
is the frozen stack our workers ran (torch 2.13.0, CUDA 13 wheels, Ubuntu
24.04 Deep Learning Base AMI), not a requirement:

```bash
python3 -m venv ~/venv && source ~/venv/bin/activate   # Python 3.12
pip install --upgrade pip
pip install -r scripts/rl/requirements-worker.txt
pip install -e .
pip install math-verify==0.8.0
```

Either way, check:

```bash
python -c "import datasets, bitsandbytes, math_verify; print('rl deps OK')"
```

`math-verify` is optional in the code but not in practice: without it the
reward falls back to string matching and the driver prints
`math_verify: NO (string match only)` at start-up. Check for `math_verify: yes`.

### FlashInfer kernels (required for the H2O arm to be fast)

The H2O cache needs per-slot attention weights for every chunk and decoded
token. Without the vendored FlashInfer extension these calls use the 2x
FlexAttention baseline (two Flex passes, one of them for the weights),
which is slower. `build_ext.py` already targets sm_80 and sm_90, so on A100 no
patching is needed (our L40S workers had to add sm_89):

```bash
cd ~/keys_values && source ~/venv/bin/activate
# headers only; the kernels are vendored in keys_values/csrc. The constraint
# stops pip from replacing the installed torch.
echo "torch==$(python -c 'import torch;print(torch.__version__.split("+")[0])')" > constraints.txt
pip install flashinfer-python==0.6.7 -c constraints.txt && rm constraints.txt
unset LD_LIBRARY_PATH
export PATH=/usr/local/cuda/bin:$PATH   # nvcc from the system CUDA toolkit
rm -rf build keys_values/_flashinfer_ops*.so   # clean a failed attempt before retrying
python build_ext.py > ~/flashinfer_build.log 2>&1
python -c "import torch, keys_values._flashinfer_ops; print('flashinfer OK')"
pytest test/test_flashinfer_wrapper.py -q
```

Why the pin: `flashinfer-python >= 0.6.10` headers use `cuda::fast_mod_div`
(CCCL 3.1, CUDA 13.1+) and fail to compile under CUDA 12.x nvcc with
`qualified name is not allowed` in `fastdiv.cuh`; 0.6.7 builds on 12.8 and 13.x.

The `.so` is gitignored and survives `git pull`; rebuild if anything under
`keys_values/csrc/` changes. Build once per machine, before launching runs
(concurrent builds corrupt the `.so`). If the import fails the driver still
runs, with a warning and the FlexAttention baseline for attention weights; do
not use such a run for timing.

### Environment for every run

```bash
unset LD_LIBRARY_PATH
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
```

`LD_LIBRARY_PATH`: the AMI puts the system CUDA libs ahead of torch's bundled
ones, and cuDNN SDPA then aborts with `cublasLtGetVersion` (exit 134). Torch
finds its own libraries without it. `expandable_segments` reduces allocator
fragmentation in the long chunked backward; the 32k runs were tuned with it on.

### Model and data

Qwen3 checkpoints and the datasets (Polaris-53K, AIME 2024/2025) are public
on the Hugging Face Hub; no token is needed. For a gated repo pass
`--access-token <HF token>` or set `HF_TOKEN` in the environment (never in a
script you share). Pre-download the model once per machine so eight parallel
runs do not race on the same files:

```bash
HF_HUB_DISABLE_XET=1 litgpt download Qwen/Qwen3-1.7B
```

## 2. One run = one GPU

The driver is single-device by default (`--distributed` spreads one run over
several GPUs, see section 4). Pin a single-device run with
`CUDA_VISIBLE_DEVICES=<N>`; eight independent processes on a p4d is the
intended way to use the machine, e.g.

```bash
for g in 0 1 2 3 4 5 6 7; do
  OUT=~/runs/<name>_gpu$g; mkdir -p $OUT
  CUDA_VISIBLE_DEVICES=$g nohup python examples/rl/grpo_rlvr.py ... --seed $g --out-dir $OUT > $OUT/job.log 2>&1 &
done
```

Use `tmux` or `nohup` as above; a 32k run takes days (see section 3). Never
start two runs on one GPU: both OOM at model load.

Output goes to `--out-dir`:

- `job.log`: the redirected stdout/stderr: start-up lines (`math_verify`,
  the attention configuration (`Using kv_lens = [...] for FlexAttention`,
  `KV cache needs attention weights: Using FlashInfer kernel`),
  `polaris: difficulty in [1, 2]/8 keeps 12415/53291`),
  one `step` line per optimizer update, and `[eval @ ...]` lines.
- `history.json`: the same step and eval records as JSON, rewritten after
  every step, so a killed run keeps its history up to the last step.
- `final.pt`: bf16 state dict of the trained policy (about 3.4 GB for 1.7B).
  `--save-intermediate` also writes `step<N>.pt` at each eval; `--eval-only`
  writes `eval_base.json` instead.

A step line looks like

```
step   70 | reward 0.812 | 3494.3s | len 11263 spread 0.75 overlong_frac 0.00 raw 0.812 | dev peak 25.0G | grad flexattention
```

- `reward`: mean reward of this update's rollouts (`--prompts-per-update`
  prompts x `--group-size` completions). With the default
  `--overlong-penalty 0` it equals `raw`.
- `<seconds>s`: wall time of the step (all rollouts + gradient pass).
- `len`: mean completion length in tokens.
- `spread`: fraction of groups whose rewards are not all equal. Only those
  groups give GRPO a gradient; `spread 0.00` means a wasted step.
- `overlong_frac`: fraction of rollouts that used the full `--max-new-tokens`
  budget without emitting EOS (truncated mid-reasoning).
- `raw`: correctness-only mean reward, comparable across runs with and
  without `--overlong-penalty`.
- `dev peak`: peak device memory of the gradient phase in GiB
  (`grad_peak_device_mib` in `history.json`). Use it to judge headroom.
- `grad`: SDPA mode of the gradient cells: `flexattention` on CUDA,
  `qpadded-pytorch` on CPU. Absent on the dense arm (`--dense-baseline` does
  not use the chunked cells).

An eval line, one per eval set:

```
[eval @ step 100] aime24 avg@4 = 0.367 (n=30) | mean len 13412 | truncated 0.50 | 17409s
```

`avg@k` is mean accuracy over `k` samples per problem at temperature 0.6 /
top-p 0.95; `truncated` is the fraction of samples that ran out of budget
inside `<think>`. Eval is slow: one AIME set (n=30) at a 32k cutoff takes
several hours, which is why the recipe below evaluates every 100 steps and
skips the step-0 eval.

Eval sets (`--eval-sets`, comma-separated; default
`math500,aime24,aime25,amc23`, the Sparrow protocol). All are public Hub
datasets. `--n-eval N` takes the same seeded random subset of N problems
for every set.

| Name | Hub dataset (config, split) | Problems |
|---|---|---|
| `math500` | `HuggingFaceH4/MATH-500` (test) | 500 |
| `aime24` | `HuggingFaceH4/aime_2024` (train) | 30 |
| `aime25` | `yentinglin/aime_2025` (default, train) | 30 |
| `amc23` | `math-ai/amc23` (test) | 40 |
| `aime26` | `MathArena/aime_2026` (default, train) | 30 |
| `hmmt25` | `MathArena/hmmt_feb_2025` (default, train), HMMT February 2025 | 30 |
| `olympiadbench` | `Hothan/OlympiadBench` (`OE_TO_maths_en_COMP`, train) | 581 of 674 |
| `minerva` | `math-ai/minervamath` (default, test), Minerva Math / OCWCourses | 272 |

`olympiadbench` keeps only the problems with a single final answer
(`is_multiple_answer` false); the 93 multi-answer problems are dropped
because the reward scores one boxed answer. `minerva` gold answers in Python
float notation (`4.5e33`, 58 rows) are rewritten as `4.5 \times 10^{33}`,
because math-verify parses `4.5e33` as 4.5·e·33. Every gold answer of the
new sets parses with math-verify and its boxed form scores 1.0. For a few
the parse does not cover the whole string (`minerva` 9 of 272, e.g.
`np.arcsin(10/13)` or a trailing unit as in `\frac{37}{4} m`;
`olympiadbench` 5 of 581, e.g. `t(0,4]`); those rows are kept, but an
equivalent answer written differently from the gold may be scored 0.

## 3. The current recipe ("aa3z32k") and its arms

Qwen3-1.7B, Polaris problems with difficulty 1/8 to 2/8 (the hard end the
reference model rarely solves, excluding the never-solved 0/8), 32k generation
cutoff, groups of 8, 4 prompts per update, lr 5e-6, paged 8-bit AdamW, chunk
1024, 200 steps, eval AIME24 + AIME25 (n=30, avg@4) at step 100 and at the end.

```bash
COMMON="--device cuda --model Qwen/Qwen3-1.7B \
  --train-dataset polaris --difficulty-min 1 --difficulty-max 2 \
  --max-new-tokens 32768 --chunk-size 1024 \
  --steps 200 --group-size 8 --prompts-per-update 4 --adv-mode grpo \
  --lr 5e-6 --optimizer paged_adamw8bit \
  --eval-sets aime24,aime25 --n-eval 30 --eval-samples 4 --final-eval-samples 4 \
  --eval-every 100 --skip-initial-eval"
```

Dense baseline (cache sized to prompt + generation; 1024 covers the prompt):

```bash
python examples/rl/grpo_rlvr.py $COMMON \
  --kv-cache-name dense-default --cache-length 33792 --dense-baseline \
  --seed 1 --out-dir ~/runs/aa3z32k_dense_s1
```

H2O with K = 16384 slots (half the cutoff):

```bash
python examples/rl/grpo_rlvr.py $COMMON \
  --kv-cache-name h2o-default --cache-length 16384 --grad-micro-batch 2 \
  --seed 1 --out-dir ~/runs/aa3z32k_h2o16384_s1
```

H2O with K = 32768 (bounded cache as large as the cutoff; eviction only
happens once prompt + generation exceed K):

```bash
python examples/rl/grpo_rlvr.py $COMMON \
  --kv-cache-name h2o-default --cache-length 32768 --grad-micro-batch 1 \
  --seed 1 --out-dir ~/runs/aa3z32k_h2o32768_s1
```

Repeat with `--seed 2` (and more) for paired comparisons; seeds also shuffle
the training problems, so arms with the same seed see the same problem order.

Observed cost on our L40S (44 GiB usable): dense 32k peaks at ~32 GiB and a
step takes 1.5 to 4 h (growing with completion length); H2O K=16384 with
`--grad-micro-batch 2` peaks at ~22 GiB and takes 1.5 to 2.5 h per step; H2O
K=32768 with `--grad-micro-batch 1` peaks at ~22.5 GiB. 200 steps plus two
eval passes is one to two weeks per run; A100s should be somewhat faster.

### Memory levers

- `--grad-micro-batch M`: sequences per chunked backward pass (H2O arm only;
  the dense arm already does one sequence at a time). Every memory term of the
  gradient phase scales with the batch, so M=2 or M=1 divides the peak by
  about G/M. Exact (same gradients and loss as one pass), only slower. This is
  what made K=16384 and K=32768 fit a 44 GiB GPU for 1.7B.
- `--chunk-size C`: query chunk of prefill and of the gradient cells. On
  CUDA the cells run FlexAttention with C-long queries, and C only trades
  compile shapes against per-chunk overhead. Without FlexAttention (CPU) the
  cells zero-pad the query to K and keep a K x K problem per chunk (a K^2/C
  memory term), so a smaller C there makes things *worse*. Keep 1024.
- `--backward-tmp-gb` does not help: it bounds the temporary array of the
  eager attention implementation, which the gradient cells do not use.
- `--layers-per-cell` is already at its minimum (1).

### Speed lever: `--fast-generate-chunk-size`

`--fast-generate-chunk-size N` (default 0 = off) generates rollout and eval
tokens with the library's fast single-token inference
(`keys_values/generate/fast_infer.py`). Within a chunk of N tokens, one
compiled graph computes each token on a replica of the KV caches. At the
chunk boundary the N tokens run through the model as one chunk, which
updates the real caches and the H2O scores and picks the slots for the next
N tokens. Eviction therefore happens once per chunk, and outputs can differ
slightly from per-token generation. On CUDA the graph runs FlexAttention
with the `kv_lens` buckets of the attention configuration below (eager SDPA
for an H2O cache without FlashInfer, whose Flex arguments the graph cannot
use).

- One object per run: the driver creates one inference object for training
  rollouts (batch `--group-size`) and one for eval (batch `--eval-samples`
  in `grpo_rlvr.py`, 1 in the other drivers). Each compiles its graph on
  first use and again when its batch size changes or it is reset. Every
  compile calls `torch._dynamo.reset()`, which also drops the compiled
  FlexAttention graphs of the gradient cells; they recompile in the next
  gradient pass.
- `--fast-reset-after-step` (on by default) resets the rollout object after
  every optimizer step and the eval object before the next eval, so the
  graph is rebuilt for the new weights once per step.
  `--no-fast-reset-after-step` keeps the graphs. Use it only once a GPU
  check has shown that a reused graph follows the updated weights (on CPU a
  reused graph without the reset matched a fresh object).
- Memory: the replica holds all layers' K and V padded to `--cache-length`,
  as much as the KV cache itself (C), and more for quantized caches, since
  the replica is dequantized. Steady state is 2C. While a chunk boundary
  rebuilds the replica, the peak is about 3.5C (2.5C at the first boundary).
  Neither object frees its replica (the library has no way to release it
  yet; it is only reallocated when the same object initializes again), so
  both replicas stay allocated through later rollouts, chunk boundaries and
  gradient passes:
  - the rollout object's replica, C, from the first rollout on;
  - the eval object's replica, C x (eval batch / `--group-size`), from the
    first eval on (step 0 runs one unless `--skip-initial-eval`). The eval
    batch is `--eval-samples` (or `--final-eval-samples` for the final eval)
    in `grpo_rlvr.py` and 1 in the other drivers. With groups of 8 that is
    0.5C at `--eval-samples 4` and 2C at `--eval-samples 16`.

  Add both to `dev peak`. At batch 8 with Qwen3-1.7B in bf16, C is 15 GB
  for H2O 16384, 30 GB for H2O 32768, 31 GB for dense 33792 and 61 GB for
  dense 66560. Only H2O 16384 fits on 80 GB, and only with a small eval
  batch: at `--eval-samples 4` (the recipe above) the eval replica adds
  7.5 GB to the 3.5C = 52 GB boundary peak; at `--eval-samples 16` it adds
  30 GB and the run no longer fits. Keep the default 0 for the other arms,
  and for H2O 16384 with avg@16 evals during training.
- To A/B it, run 2 steps with and without the flag at the same `--seed` and
  compare step time, `dev peak`, rewards and lengths.

### Attention configuration

The drivers configure attention the way `finetune` and the evaluation
scripts do, with `get_mha_and_cache_kwargs`
(`keys_values/finetune/longcontext_full.py`) and
`SDPAArgs(flex_attention=<on CUDA>, flex_extend_kv=False,
flashinfer_attention=not --disable-flashinfer)`. The MHA objects of the
model and of the caches then pick the kernel per call
(`MultiHeadSelfAttention._sdpa_mode`):

- the first chunk of a prompt (prefill): PyTorch SDPA;
- later chunks and single tokens that need attention weights (H2O):
  FlashInfer if built, else the 2x FlexAttention baseline;
- other chunks and single tokens (dense): FlexAttention, with K/V padded to
  one of 4 `kv_lens` buckets of `--cache-length`, so at most 4 graphs per
  query length are compiled;
- the fast single-token graph (`--fast-generate-chunk-size N`):
  FlexAttention with the same `kv_lens`;
- the gradient cells: FlexAttention with their own arguments
  (`keys_values/rl/grpo/attention.py`: `kv_lens=None`, query lengths
  bucketed from `--chunk-size`), shown as `grad flexattention`.

On CPU there is no FlexAttention: chunks use PyTorch or eager SDPA and the
cells query-padded SDPA (`grad qpadded-pytorch`). `--disable-flashinfer`
sets `flashinfer_attention=False`, e.g. for GQA group sizes FlashInfer
rejects (issue #159). The first steps spend several minutes compiling
FlexAttention graphs. `flex_extend_kv=False` is what the `finetune` CLI and
the evaluation scripts pass: FlexAttention handles GQA itself, and expanding
K/V would copy the whole replica per layer and token in the fast graph.

`--attn` and `--evict-every` no longer exist: the library's configuration
replaces the first, and the per-chunk eviction of the fast path replaces
the second.

### Larger cutoffs and models (80 GB)

- Cutoff 49152 (48k) with K=24576, or 65536 (64k) with K=32768: change
  `--max-new-tokens` and `--cache-length`; keep `--grad-micro-batch 1`. For
  the dense arm at 64k use `--cache-length 66560`. The dense KV cache alone at
  64k x batch 8 is about 60 GB for 1.7B, so dense 64k is 80 GB only and tight.
- Qwen/Qwen3-4B and Qwen/Qwen3-8B: change `--model` only. Start with
  `--grad-micro-batch 1` and watch `dev peak` on the first steps. `final.pt`
  grows to ~8 GB (4B) / ~16 GB (8B). Step and eval time grow with cutoff and
  model size; plan for multi-week runs at 64k.

## 4. Multi-GPU (data parallel)

`--distributed` runs one GRPO run over N GPUs of one machine: rank r of N
runs micro-batches r, r+N, ... of every step (the same problems, in the same
order, as the single-GPU loop), the gradients are summed across ranks before
the optimizer step, and every rank applies the identical update. Launch with
`torchrun`, one process per GPU; the H2O K=16384 arm of the recipe on four
GPUs is

```bash
torchrun --standalone --nproc_per_node 4 examples/rl/grpo_rlvr.py $COMMON \
  --kv-cache-name h2o-default --cache-length 16384 --grad-micro-batch 2 \
  --seed 1 --out-dir ~/runs/aa3z32k_h2o16384_s1 --distributed
```

`--standalone` and `--nproc_per_node` are torchrun options; `--distributed`
(plus `--dist-timeout-hours`, below) are the only new driver flags. Design and
rationale: `docs/rl/DATA_PARALLEL_PLAN.md`.

- `--prompts-per-update` must be divisible by `--nproc_per_node`. Otherwise
  the driver stops before any download with
  `--prompts-per-update (P) must be divisible by the world size (N)`. With
  N = PPU (4 in the recipe) each rank runs one micro-batch per step and the
  step takes about as long as its longest rollout instead of the sum of four.
- Memory per GPU is what one single-GPU run uses (full model copy, own KV
  caches, own optimizer state): ~22 GiB for H2O K=16384 with
  `--grad-micro-batch 2`, ~32 GiB dense, for 1.7B at 32k.
- Rank 0 alone prints the start-up and `step` lines (redirect stdout to
  `job.log` as in section 2) and writes `history.json`, `final.pt` and, with
  `--save-intermediate`, `step<N>.pt`. The step line and `history.json` keys
  are those of section 2; `sec` on rank 0 includes the wait for the slowest
  rank, so it is the true step time. Two keys are appended to every step
  entry in all modes: `problems` (record ids in micro-batch order) and
  `prompt_rewards` (per-prompt mean reward in the same order).
- Eval runs on rank 0 only. The other ranks poll `out_dir/eval_done_<step>`
  every 60 s (`eval_done_0` for the step-0 eval) and start the next step when
  it appears; rank 0 deletes stale markers at start-up. Eval hours therefore
  do not shrink with N (sharded eval is phase 2 of the plan, pending). The
  final eval runs after the process group is closed, so it needs no marker.
- Rollout seeds: with `world_size > 1` the sampler is reseeded before every
  rollout with `seed * 1_000_003 + step * 8191 + micro`, where `micro` is
  the global micro-batch index, so ranks sample different completions and a
  given `(seed, step, micro)` reproduces regardless of N. A single-process
  run keeps today's RNG stream (one `torch.manual_seed(--seed)` at start-up)
  unless `KV_GRPO_SEED_PER_PROMPT=1` is set, which applies the same reseed
  rule and makes its rollouts comparable with an N-GPU run.
- The collectives (gradient all-reduce, metrics gather) have a timeout of
  `--dist-timeout-hours` (default 6 h) instead of NCCL's 10 min: ranks reach
  them hours apart when one group runs to 30k tokens while another stops at
  8k. Use `--dist-timeout-hours 24` for `--max-new-tokens` >= 48k: on H100,
  dense Qwen3-1.7B at a 64k cutoff with 4 ranks, rank 0 was still generating
  step 11 after the other ranks had waited 6 h at the all-reduce, and NCCL
  aborted the run. The eval wait is a file poll, not a collective, so a
  15-30 h eval never sits inside a timeout.
- `--eval-only` cannot be combined with `--distributed`.

### GPU smoke test

Both checks use the recipe's `$COMMON` from section 3; the flags given after
it override its `--steps 200` (argparse keeps the last value).

(i) N=1 under torchrun is bitwise the plain single-GPU run:

```bash
torchrun --standalone --nproc_per_node 1 examples/rl/grpo_rlvr.py $COMMON \
  --kv-cache-name h2o-default --cache-length 16384 --grad-micro-batch 2 \
  --steps 2 --eval-every 100 --skip-initial-eval --seed 1 \
  --out-dir ~/runs/dp_n1_dist --distributed
CUDA_VISIBLE_DEVICES=0 python examples/rl/grpo_rlvr.py $COMMON \
  --kv-cache-name h2o-default --cache-length 16384 --grad-micro-batch 2 \
  --steps 2 --eval-every 100 --skip-initial-eval --seed 1 \
  --out-dir ~/runs/dp_n1_plain
python - <<'EOF'
import json, torch, os
d, p = os.path.expanduser("~/runs/dp_n1_dist"), os.path.expanduser("~/runs/dp_n1_plain")
hd, hp = json.load(open(f"{d}/history.json")), json.load(open(f"{p}/history.json"))
for a, b in zip([e for e in hd if "reward" in e], [e for e in hp if "reward" in e]):
    assert all(a[k] == b[k] for k in ("reward", "mean_len", "grad_peak_device_mib", "problems")), (a, b)
sd, sp = torch.load(f"{d}/final.pt", map_location="cpu"), torch.load(f"{p}/final.pt", map_location="cpu")
assert sd.keys() == sp.keys() and all(torch.equal(sd[k], sp[k]) for k in sd), "final.pt differs"
print("N=1 bitwise OK")
EOF
```

(ii) N=4 against N=1 with the same per-prompt rollout seeds on both:

```bash
KV_GRPO_SEED_PER_PROMPT=1 CUDA_VISIBLE_DEVICES=0 python examples/rl/grpo_rlvr.py $COMMON \
  --kv-cache-name h2o-default --cache-length 16384 --grad-micro-batch 2 \
  --prompts-per-update 4 --steps 2 --eval-every 100 --skip-initial-eval --seed 1 \
  --out-dir ~/runs/dp_smoke_n1
KV_GRPO_SEED_PER_PROMPT=1 torchrun --standalone --nproc_per_node 4 examples/rl/grpo_rlvr.py $COMMON \
  --kv-cache-name h2o-default --cache-length 16384 --grad-micro-batch 2 \
  --prompts-per-update 4 --steps 2 --eval-every 100 --skip-initial-eval --seed 1 \
  --out-dir ~/runs/dp_smoke_n4 --distributed
python - <<'EOF'
import json, os
h = {n: [e for e in json.load(open(os.path.expanduser(f"~/runs/dp_smoke_{n}/history.json"))) if "reward" in e] for n in ("n1", "n4")}
s1, s4 = h["n1"][0], h["n4"][0]
assert s1["problems"] == s4["problems"] and s1["prompt_rewards"] == s4["prompt_rewards"] and s1["mean_len"] == s4["mean_len"], (s1, s4)
t1, t4 = h["n1"][1], h["n4"][1]
assert t1["problems"] == t4["problems"], (t1["problems"], t4["problems"])
print("step 2 rewards", t1["prompt_rewards"], t4["prompt_rewards"])
print("speedup", [a["sec"] / b["sec"] for a, b in zip(h["n1"], h["n4"])])
EOF
```

Step 1 must agree exactly on `problems`, `prompt_rewards` and `mean_len`
(same weights, same seeds per prompt). After step 1 the weights differ by
the rounding of the bf16 all-reduce, so step 2 must agree on `problems` and
its rewards agree within sampling noise, not bitwise. The `sec` ratio is the
measured speedup (expect 3-4x when the four groups have similar lengths).

## 5. Runs we want

| priority | run | GPU memory |
|---|---|---|
| 1 | 1.7B, 32k cutoff, dense, seeds 1 and 2 | 40 GB tight (~32 GiB peak); 80 GB preferred |
| 1 | 1.7B, 32k cutoff, H2O K=16384 `--grad-micro-batch 2`, seeds 1 and 2 | 40 GB ok (~22 GiB) |
| 2 | 1.7B, 32k cutoff, H2O K=32768 `--grad-micro-batch 1`, seeds 1 and 2 | 40 GB ok (~22.5 GiB) |
| 2 | Qwen3-4B, 32k cutoff, dense vs. H2O K=16384 `--grad-micro-batch 1`, seed 1 | 80 GB |
| 3 | 1.7B, 64k cutoff: dense (`--cache-length 66560`) vs. H2O K=32768 | 80 GB |

Do not rerun 1.7B H2O K=8192 at the 32k cutoff: it is known to fail. The
seed-0 runs of the first two rows are ours; start your seeds at 1.

## 6. Sending results back

Only `history.json` and `job.log` are needed (skip `final.pt` unless asked):

```bash
tar czf aa3z32k_dense_s1.tgz -C ~/runs aa3z32k_dense_s1 --exclude='*.pt'
```

Share the tarball, or `aws s3 cp` it to a bucket we will give you. A partial
run is still useful: `history.json` is rewritten after every step.

## 7. Known issues

- **Upstream issue #159** (FlashInfer decode without attention weights
  crashes for GQA group sizes outside {1,2,3,4,6,8}): hit the *dense* arm
  for Qwen2.5-7B-Instruct (group 7) and Qwen2.5-14B/32B (group 5) under the
  old `--attn auto`. With the current attention configuration the dense
  calls on CUDA run FlexAttention, not FlashInfer. Qwen3 1.7B/4B/8B have
  group 2 or 4 and are unaffected either way. H2O is never affected.
- **Upstream issue #176**: `test/kvcache/test_h2o.py::test_token_pos_and_pos_log`
  fails deterministically in the CUDA fp16 case on `main`. Not caused by the
  RL code; our runs are bf16.
- `test/attention/test_flex_attention.py::test_comparison_with_attn_weights`
  has two half-precision cases that miss the 3e-4 tolerance on GPU. Harmless;
  the rest of the file passes.
- **Ubuntu `unattended-upgrades` + `needrestart` kills long jobs.** The daily
  upgrade runs `needrestart`, which restarts services whose libraries changed;
  we lost multi-day runs this way while training ran under a systemd unit.
  If you run under systemd, exclude the unit:
  `echo '$nrconf{override_rc}{qr(^<unit-name>)} = 0;' | sudo tee /etc/needrestart/conf.d/<unit-name>.conf`.
  A plain `tmux`/`nohup` process is not restarted by needrestart; still
  consider disabling unattended upgrades on a box dedicated to week-long runs.
- **No checkpoint/resume.** A killed run is lost; only `history.json` up to
  the last step survives. `--save-intermediate` saves policy weights at each
  eval, and `--checkpoint <file> --eval-only` can score them, but training
  cannot be resumed from them.

## 8. Long-context tasks: RULER QA and LongReason

`examples/rl/grpo_longctx.py --task ruler_qa1|ruler_qa2|longreason` trains
GRPO on two synthetic long-context benchmarks with verifiable rewards and a
held-out eval. Data and rewards are in `keys_values/rl/longctx_tasks.py`.
Flags, step line (`reward | sec | len spread overlong_frac raw | ctx | dev
peak | grad`) and `history.json` follow `grpo_rlvr.py`; the model, cache and
eval code follow `grpo_helmet.py`. `--eval-only` scores the base model (or
`--checkpoint`) and writes `eval_base.json`.

### Data sources and train/eval split

- **RULER qa_1 / qa_2** (NVIDIA/RULER at commit `c3f5e3b`, the one
  `keys_values/data/load_ruler_dev_eval.py` pins). The prompt is RULER's qa
  template plus `" Answer:"` (`scripts/data/synthetic/constants.py`), with
  `Document {i}:` paragraphs joined by blank lines. Generation ports
  `read_squad`, `read_hotpotqa`, `generate_input_output` and the binary
  search of `generate_samples` in `scripts/data/synthetic/qa.py`.
  - qa_1: HF `rajpurkar/squad_v2`, config `squad_v2` (SQuAD 2.0, as RULER;
    unanswerable questions dropped). The gold paragraph comes first, then the
    other paragraphs of the same article, then random paragraphs.
  - qa_2: HF `hotpotqa/hotpot_qa`, config `distractor`. Each question keeps
    its 2 gold and 8 original distractor paragraphs, padded with random
    paragraphs.
  - Train prompts use the HF `train` split for both the questions and the
    distractor pool; eval prompts use `validation` for both, in source order,
    so the first N eval questions are RULER's first N samples. Train and eval
    share no question. qa_1 also shares no paragraph (SQuAD's splits use
    disjoint articles). qa_2 paragraphs overlap, because both HotpotQA splits
    draw on the same Wikipedia: 41,016 of the 66,635 validation paragraphs
    (62%) are also in the train pool, 6,599 of the 7,405 validation questions
    (89%) have at least one gold paragraph there and 4,206 (57%) have both.
    So qa_2 eval measures held-out questions, not unseen documents. The
    training set is unbounded (`--n-train`, default 512). Validation pools:
    5,928 answerable SQuAD questions, 7,405 HotpotQA questions.
  - Two deviations from RULER: every example gets its own RNG for
    distractor sampling and shuffling (RULER's fixed-seed shuffle puts the
    gold paragraph at the same position in every sample, a shortcut a policy
    could learn), and after RULER's "drop 10 documents until it fits" the
    generator adds single documents back while the sample fits, so every
    sample ends within about one paragraph of the target.
  - Generation depends only on (task, split, length, question), not on
    `--seed`, so dense and H2O arms see byte-identical prompts.
- **LongReason** (arXiv 2501.15089): HF `lz1bytedance/LongReason`, revision
  `2b080b6`, one split per length (`8k` ... `128k`, 794 questions each, the
  same `example_idx` set in every split). The `prompt` field is used verbatim
  (it asks for step-by-step analysis and a last line "The answer is X").
  There is no training split: a question is held out iff
  `sha256(example_idx) % 100 < 20`, which gives **145 eval / 649 train at
  every length**, and all lengths of a question land on the same side.
  `--n-train` defaults to the whole train split (649) for LongReason.

### Lengths

`--max-length 8k|16k|32k|64k|128k` (default 32k). RULER prompts are generated
so that `tokens(prompt) + 32 <= 8192 * n` with the model tokenizer (RULER's
definition, 32 = its QA generation budget); the chat template adds about 20
tokens. LongReason split names are the paper's lengths; with the Qwen3
tokenizer the prompts are shorter:

| split | min | mean | max (Qwen3 tokens) |
|---|---|---|---|
| 16k | 11,063 | 11,929 | 12,498 |
| 32k | 24,026 | 25,627 | 26,105 |
| 64k | 51,476 | 53,041 | 53,781 |
| 128k | 106,241 | 107,871 | 108,972 |

Qwen3-1.7B's configured context is 40,960 tokens, so 64k and 128k inputs go
beyond it (as in the HELMET nq 64k runs).

### Rewards

Thinking (`<think>...</think>`) is stripped before scoring; an unterminated
think block scores 0.

- RULER: RULER's qa metric `string_match_part`: 1 iff any reference answer
  is contained in the output, case-insensitive (after RULER's
  `postprocess_pred`). Eval also logs `em` (substring exact match) and `f1`
  (unigram F1), max over references. A substring reward can be gamed by
  listing candidates; the 32-token budget bounds this, watch eval em/f1.
- LongReason: 1 iff the option letter equals the gold letter. The letter is
  read after the last "the answer is" (case-insensitive; the paper reads the
  first character after that phrase), with markup like `(C)`, `**C**`,
  `$\boxed{C}$` allowed; fallbacks: last `\boxed{C}`, last `Answer: C`, an
  output that is only a letter. Eval logs `parsed_frac`.

`--max-new-tokens` defaults to 32 for RULER (RULER's budget, also the HELMET
grid's) and 1024 for LongReason (the prompt asks for step-by-step analysis
even with `--no-think`; the gold analyses are about 250 tokens). Watch
`overlong_frac`; with thinking on, LongReason needs several thousand tokens.

### Commands

Run from the repo root. From a git worktree with the venv's editable install
pointing elsewhere, prefix `PYTHONPATH=$PWD`. Grid conventions: H2O K about
input/2; the dense arm uses `--cache-length 0`, which sizes the cache to the
longest prompt + `--max-new-tokens` + 8 (dense needs cache >= input +
max-new-tokens). On 80 GB, dense OOMed at HELMET nq 64k, so run dense/H2O
pairs at 32k and H2O only at 64k, plus a 2-step dense OOM check.

```bash
COMMON="--device cuda --model Qwen/Qwen3-1.7B --no-think \
  --group-size 8 --prompts-per-update 2 --adv-mode grpo \
  --lr 5e-6 --optimizer paged_adamw8bit --chunk-size 1024 \
  --fast-generate-chunk-size 0 --eval-every 100"
RULER="$COMMON --n-eval 100"
LR="$COMMON --task longreason --n-eval 145"
```

RULER qa_2 (HotpotQA) at 32k, dense vs H2O K=16384 (replace `ruler_qa2` by
`ruler_qa1` for SQuAD):

```bash
python examples/rl/grpo_longctx.py $RULER --task ruler_qa2 --max-length 32k \
  --steps 1500 --kv-cache-name dense-default --cache-length 0 \
  --seed 0 --out-dir ~/runs/rulerqa2_32k_dense_s0
python examples/rl/grpo_longctx.py $RULER --task ruler_qa2 --max-length 32k \
  --steps 1500 --kv-cache-name h2o-default --cache-length 16384 \
  --seed 0 --out-dir ~/runs/rulerqa2_32k_h2o16384_s0
```

RULER at 64k, H2O K=32768, and the dense OOM check:

```bash
python examples/rl/grpo_longctx.py $RULER --task ruler_qa2 --max-length 64k \
  --steps 500 --kv-cache-name h2o-default --cache-length 32768 \
  --grad-micro-batch 2 --seed 0 --out-dir ~/runs/rulerqa2_64k_h2o32768_s0
python examples/rl/grpo_longctx.py $RULER --task ruler_qa2 --max-length 64k \
  --steps 2 --kv-cache-name dense-default --cache-length 0 \
  --grad-micro-batch 1 --seed 0 --out-dir ~/runs/rulerqa2_64k_densecheck
```

LongReason at 32k (prompts about 25.6k tokens, so K=12288 is about input/2),
dense vs H2O:

```bash
python examples/rl/grpo_longctx.py $LR --max-length 32k --steps 500 \
  --kv-cache-name dense-default --cache-length 0 \
  --seed 0 --out-dir ~/runs/longreason_32k_dense_s0
python examples/rl/grpo_longctx.py $LR --max-length 32k --steps 500 \
  --kv-cache-name h2o-default --cache-length 12288 \
  --seed 0 --out-dir ~/runs/longreason_32k_h2o12288_s0
```

LongReason at 64k (prompts about 53k tokens), H2O K=26624, and the dense OOM
check (dense cache about 54.8k):

```bash
python examples/rl/grpo_longctx.py $LR --max-length 64k --steps 500 \
  --kv-cache-name h2o-default --cache-length 26624 --grad-micro-batch 2 \
  --seed 0 --out-dir ~/runs/longreason_64k_h2o26624_s0
python examples/rl/grpo_longctx.py $LR --max-length 64k --steps 2 \
  --kv-cache-name dense-default --cache-length 0 --grad-micro-batch 1 \
  --seed 0 --out-dir ~/runs/longreason_64k_densecheck
```

Base-model reference numbers: add `--eval-only` (no training data is
generated) to any of the commands above. Generating RULER prompts tokenizes
each candidate prompt a few times: about 0.5 s per prompt at 32k and 1 s at
64k on a laptop CPU, so the default 512 training prompts add about 4 min
(32k) or 9 min (64k) before the step-0 eval.

### Dense rollouts on several GPUs

With exact attention every rollout of a group holds a KV cache as long as
prompt plus completion, so at long prompts the group does not fit on one GPU
even when the gradient pass (one sequence at a time) does. Two options, which
can be combined:

- `--rollout-split 2,3,3`: rollouts per GPU for `--group-size 8`. The first
  number is the training GPU's share (0: it only runs the gradient pass).
  Every further number starts a rollout worker process on the next visible
  GPU (`CUDA_VISIBLE_DEVICES` order). A worker holds a copy of the policy and
  generates its share in parallel with the training GPU. The trainer passes
  it the weights through a file after every optimizer step (in `/dev/shm`,
  or `--rollout-weights-dir`), which takes some seconds per step.
- `--rollout-micro-batch N`: every GPU generates its share in batches of at
  most N, one after the other. Works on one GPU, at the price of rollout
  time.

```bash
CUDA_VISIBLE_DEVICES=0,1,2 python examples/rl/grpo_longctx.py $LR \
  --max-length 32k --kv-cache-name dense-default --cache-length 0 \
  --dense-baseline --rollout-split 2,3,3 \
  --seed 0 --out-dir ~/runs/longreason_32k_dense_3gpu_s0
```

The run then logs per step `rollouts <s>s on <n> GPU(s), gradient <s>s`
(`gen_sec`, `grad_sec`, `rollout_gpus` in `history.json`). Its cost is its
wall-clock time times the number of GPUs: the workers idle during the
gradient pass. The prompts of a run do not depend on the split, so a split
run still sees the same prompts as a run with the same `--seed` and
`--n-eval`; its completions differ (the workers have their own random
seeds). Evaluation is not split.
