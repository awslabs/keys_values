# Data-parallel GRPO: plan

## Status

Implemented (branch `rl-longproc`, phase 1 of (f)):

- `keys_values/rl/runtime.py::Distributed` next to `SingleDevice` (same
  interface; `SingleDevice` has no-op `barrier`, `all_reduce_grads_`,
  `broadcast_params_`, `all_gather_object`, `close`, so the driver has one
  code path). NCCL on cuda, gloo on cpu, collective timeout set by the
  driver's `--dist-timeout-hours` (default 6 h; 24 for cutoffs >= 48k).
- `examples/rl/grpo_rlvr.py --distributed`: torchrun launch, static
  micro-batch split, SUM all-reduce with `grad_scale = 1/PPU` unchanged,
  rank-0 output, done-file eval wait. Run guide:
  `docs/rl/RUNNING_RL.md` section 4.
- `test/rl/grpo/test_distributed.py`: CPU gloo tests at world sizes 1, 2
  and 4 against the single-process gradient and metrics ((d).1).

Deviations from the text below, as implemented:

- Rollout seed: reseed before *every* rollout with
  `rollout_seed(seed, step, micro) = seed * 1_000_003 + step * 8191 + micro`
  over the global micro index, not once per step with `+ rank`. Active when
  `world_size > 1` or `KV_GRPO_SEED_PER_PROMPT=1`; never otherwise, so the
  single-process stream is unchanged ((a) below is updated).
- Helpers live in `keys_values/rl/grpo/data_parallel.py`
  (`local_micro_indices`, `rollout_seed`, `aggregate_step_metrics`); the
  step-entry construction moved there so both paths share it.
- `history.json` step entries gain `problems` (record ids in global micro
  order) and `prompt_rewards` (per-micro mean reward) in all modes; the GPU
  smoke in (d).3 compares them.
- The step-0 eval is gated by `eval_done_0`; stale `eval_done_*` markers are
  removed at start-up; the final eval runs after `barrier()` + `close()` on
  every rank, with no marker.
- `--eval-only` together with `--distributed` raises.

Pending: the GPU smoke on a p4d ((d).2 and (d).3; commands in
`docs/rl/RUNNING_RL.md` section 4).

Follow-ups, not started: phase 2 (sharded eval, (a) and (f).4) and phase 3
(group split across ranks, (e) and (f).5).

Goal: run one GRPO run (`examples/rl/grpo_rlvr.py`) over N GPUs of one p4d
so that a step takes about as long as its longest rollout instead of the sum
of four. The recipe, the gradient, and the single-GPU path do not change.

Today: `keys_values/rl/runtime.py::SingleDevice` is the only runtime; nothing
under `keys_values/rl`, `examples/rl`, `scripts/rl` imports
`torch.distributed`. The driver loop in `grpo_rlvr.py` runs
`prompts_per_update` (PPU, 4 in the recipe) micro-batches per step, each one
`grpo_step` call with `zero_grad=(micro == 0)`,
`optimizer_step=(micro == PPU-1)`, `grad_scale=1/PPU`: rollout of one group
(8 completions), chunked backward (`LongContextGradientModel`, or
`_dense_baseline_backward` on the dense arm), gradient accumulation. The
rollouts dominate, each bounded by its longest completion (~20k decode steps).
What the library does elsewhere, and what we mirror:

- `keys_values/evaluation/longcontext_eval_ext.py` (Matthias's data-parallel
  eval): one process per GPU via `Fabric.launch(main, nprocs=devices)`
  (`keys_values/distributed/fabric.py`: NCCL group, `rank()`, `world_size()`,
  `barrier()`, `all_reduce_sum`); every rank sees the same dataloader, a file
  lock gives each batch to the first rank that asks; rank 0 does
  `prepare_data`, others wait at a barrier.
- `keys_values/finetune/longcontext_full.py`: same launcher, full model copy
  per rank, gradients all-reduced by hand
  (`keys_values/distributed/grad_accumulate.py`), optimizer step on every rank.

The plan is the finetune pattern (static split, all-reduce, replicated
optimizer) with rank-0 output as in the eval script, launched with `torchrun`
rather than `Fabric.launch` (#167 removed Lightning from the RL drivers;
`fabric.py` imports `lightning.fabric`). Both end in
`dist.init_process_group("nccl")`.

## (a) Design

```bash
torchrun --standalone --nproc_per_node 4 examples/rl/grpo_rlvr.py $COMMON \
  --kv-cache-name h2o-default --cache-length 16384 --grad-micro-batch 2 \
  --seed 1 --out-dir ~/runs/aa3z32k_h2o16384_s1 --distributed
```

`--distributed` is the one new flag. `$COMMON` is the recipe from
`docs/rl/RUNNING_RL.md` section 3, unchanged (`--prompts-per-update 4`).

- One process per GPU, full model copy, own KV caches, own optimizer. Memory
  per GPU is what one single-GPU run uses today (`dev peak` 22 GiB H2O
  K=16384, 32 GiB dense for 1.7B at 32k).
- Rank r of N runs micro-batches `r, r+N, r+2N, ...` of every step: for
  `k in range(PPU // N)`, `micro = r + k*N`, record
  `train_records[((step-1)*PPU + micro) % len(train_records)]`, the index the
  single-GPU loop uses. Problem order is deterministic and the union over
  ranks is exactly the 1-GPU step's prompts. Require `PPU % N == 0` (raise in
  the driver).
- Each rank runs rollout, reward, advantages, log-prob reuse, chunked (or
  dense) backward through `grpo_step` exactly as today, with
  `zero_grad=(k == 0)` and `optimizer_step=False` on every call.
- After its last micro-batch every rank all-reduces the gradients (SUM) and
  calls `optimizer.step()`. Optimizer state is replicated: all ranks see the
  identical reduced gradient, so parameters stay identical and nothing is
  broadcast.
- Sampling seed. Today the driver calls `torch.manual_seed(args.seed)` once
  and every rollout draws from the global RNG (`litgpt.generate.base.sample`,
  `torch.multinomial`). Implemented rule: when `world_size > 1`, or when
  `KV_GRPO_SEED_PER_PROMPT=1` is set, reseed immediately before every rollout
  with `torch.manual_seed(rollout_seed(seed, step, micro))`,
  `rollout_seed = seed * 1_000_003 + step * 8191 + micro`, where `micro` is
  the global micro index. Ranks differ automatically (disjoint micro sets)
  and a given `(seed, step, micro)` reproduces regardless of N, so N=2 and
  N=4 runs are comparable. Never reseed otherwise: without the knob a
  single-process run (with or without `--distributed`) keeps today's stream,
  which makes the N=1 check in (d) bitwise. Problem order
  (`random.Random(args.seed).shuffle(...)`) is independent of this and
  identical on every rank.
- Rank 0 only: the step line, `history.json`, `final.pt`, `step<N>.pt`,
  `eval_model`. Other ranks wait for the eval outside NCCL: rank 0 writes
  `out_dir / f"eval_done_{step}"` when `eval_model` returns, the others poll
  for that file (`time.sleep(60)`) and only then start the next step. No
  `dist.barrier()` here: a 32k AIME eval takes 15-30 h (`--skip-initial-eval`
  help in the driver), far past any sane NCCL timeout, and a barrier is a
  NCCL collective that would time out and kill the job at the first eval.
  The step-0 eval (without `--skip-initial-eval`) is gated the same way with
  `eval_done_0`, so step 1 cannot start on the other ranks while rank 0
  still evaluates; rank 0 deletes stale `eval_done_*` files at start-up so
  a reused `--out-dir` cannot let the pollers skip a wait. The final eval
  needs no marker: after the last step every rank calls `barrier()` then
  `close()` (destroys the process group), the non-main ranks return, and
  rank 0 writes `final.pt`, evaluates and writes `history.json` alone.
  Phase 2: shard eval problems round-robin (`recs[rank::world_size]` inside
  `eval_model`), every rank writes `eval_done_{step}_{rank}`, polls for all
  N files, then `all_gather_object` the per-problem `scores`, `lengths`,
  `truncated`; rank 0 prints `avg@k` as today. The poll keeps the collective
  wait at seconds even when one rank's shard runs hours longer.

## (b) Code touch points

`keys_values/rl/runtime.py`: add

```python
@dataclass(frozen=True)
class Distributed:          # same fields and init_module as SingleDevice, plus
    rank: int
    world_size: int

    @staticmethod
    def create(timeout_hours: float = 6.0) -> "Distributed":
        local_rank = int(os.environ["LOCAL_RANK"])  # set by torchrun
        torch.cuda.set_device(local_rank)
        dist.init_process_group("nccl", device_id=torch.device("cuda", local_rank),
                                timeout=timedelta(hours=timeout_hours))
        atexit.register(dist.destroy_process_group)  # as fabric.py does
        ...

    def all_reduce_grads_(self, params): ...  # dist.all_reduce(p.grad, SUM) per param
    def is_main(self) -> bool: return self.rank == 0
```

The `timeout` covers the only NCCL waits in the loop: the gradient all-reduce
and the metrics gather, which ranks reach minutes to a few hours apart (one
group runs to 30k tokens while another stops at 8k; dense steps span 2.1-5.6 h
in the A100 log). The NCCL default (10 min) would kill the job; 6 h covers
the step skew at 32k. At a 64k cutoff it does not (dense, H100: one rank was
still generating after the others had waited 6 h), so the driver exposes it
as `--dist-timeout-hours` (default 6, use 24 for cutoffs >= 48k). The eval wait is a file poll, see (a), so the 15-30 h eval
never sits inside a collective. `SingleDevice` gets `rank = 0`,
`world_size = 1`, `is_main() = True`, no-op `all_reduce_grads_`, so the
driver has one code path.

`examples/rl/grpo_rlvr.py`:

- `--distributed` (store_true). `fabric = Distributed.create() if
  args.distributed else SingleDevice.create(args.device)`.
- `auto_download_checkpoint`, `load_dataset`: rank 0 first, `barrier()`,
  then the others (as `prepare_data` in the eval script).
- Micro loop: `for k, micro in enumerate(range(fabric.rank,
  args.prompts_per_update, fabric.world_size))`; keep the record index
  formula; pass `zero_grad=(k == 0)`, `optimizer_step=False` when
  `fabric.world_size > 1`, else today's values.
- After the loop, when `world_size > 1`:
  `fabric.all_reduce_grads_(trainable); optimizer.step()`. This is the
  insertion point: after the last local backward, before the step.
  `grpo_step` is not touched; it already supports this through
  `optimizer_step=False` (see `test_grpo_step_trains_lora_adapters`).
- Gradient formula. Today the step gradient is
  `g = (1/PPU) * sum_{m=0}^{PPU-1} g_m` (each `grpo_step` call adds
  `grad_scale * g_m`, `grad_scale = 1/PPU`). Rank r accumulates
  `g_r = (1/PPU) * sum_{m in M_r} g_m` with `grad_scale = 1/PPU` unchanged;
  `all_reduce(SUM)` gives `sum_r g_r = g`. Do not switch to AVG or rescale
  `grad_scale` to `N/PPU`: one change, not two. Gradients are bf16 (model
  dtype); the reduction rounds in bf16 like today's accumulation. If that
  shows in the test, cast to fp32 per parameter before the reduce.
- `paged_adamw8bit` (`bnb.optim.PagedAdamW8bit`): state is per process (and
  pageable to that process's host memory), updated from the identical
  reduced gradient on every rank, so replicas stay identical. Cheap guard:
  every `--eval-every` steps rank 0 broadcasts its parameters (3.4 GB, well
  under a second over NVLink), which also masks a non-deterministic kernel.
- Metrics. `step_len`, `step_spread`, `step_overlong`, `step_raw` are per-
  rollout lists filled by `reward_fn`; `all_gather_object` them and
  `micro_metrics` to rank 0 and concatenate. Rank 0 builds `entry` with
  today's code: `reward` = mean of the gathered `mean_reward` (equal group
  sizes, so equal to the 1-GPU mean); `mean_len`, `overlong_frac`,
  `reward_raw` = means over the concatenated lists (weighted by rollout
  count); `spread` = fraction over all groups; `grad_peak_device_mib`,
  `parked_peak_*` = `max` over all entries; `grad_sdpa_mode` from rank 0.
  `sec` on rank 0 includes the wait at the all-reduce: the true step time.
- H2O caches, FlexAttention compiles, `LongContextGradientModel` cells are
  per process; nothing is shared.
- `print`, `out_dir.mkdir`, all file writes: only when `fabric.is_main()`
  (except the `eval_done_*` markers of phase 2).

## (c) What must not change

- `grpo_step` numerics: no edit to `keys_values/rl/grpo/loop.py`.
- `--grad-micro-batch`, the attention configuration, `--dense-baseline`: untouched,
  they act inside each rank's `grpo_step` call.
- The path without `--distributed`: `SingleDevice`, same loop, same RNG
  stream, same `optimizer_step=(micro == PPU-1)`. A run without the flag must
  reproduce today's run bitwise.

## (d) Verification

1. `test/rl/grpo/test_distributed.py` (CPU, `gloo`, tiny model). Reuse
   `_make_model_with_caches` from `test/rl/grpo/test_loop.py` and the fixed
   reward of `test_grad_micro_batch_matches_full_batch_chunked_gradient`.
   Reference: one process, `torch.manual_seed(7)` for the model, 4 calls to
   `grpo_step` with `zero_grad=(m == 0)`, `optimizer_step=False`,
   `grad_scale=1/4`, `torch.manual_seed(11 + m)` before each rollout; keep
   every `p.grad`. Distributed: `torch.multiprocessing.spawn` with
   `world_size=4`, `dist.init_process_group("gloo")`, rank r runs the call
   `m = r` with the same seeds, `all_reduce(SUM)` the grads, rank 0 compares
   with `torch.testing.assert_close` (fp32 on CPU, `atol=1e-6`). Repeat with
   `world_size=2` (`m = r, r+2`). Skip when `dist.is_available()` is false.
2. N=1: `torchrun --nproc_per_node 1 ... --distributed --steps 2
   --skip-initial-eval --eval-every 100` and the same command without the
   flag: `history.json` entries equal (reward, `mean_len`,
   `grad_peak_device_mib`), `final.pt` tensors `torch.equal`.
3. N=4 vs 1 on a p4d, 2 steps, same seeds. The per-rank reseed makes the
   rollouts differ by design, so for this smoke the env var
   `KV_GRPO_SEED_PER_PROMPT=1` (same style as `KV_DEBUG_ANNOTATIONS`) reseeds
   before every rollout with `(seed, step, micro)` on both runs. Identity
   holds for step 1 only: its `problems`, `prompt_rewards` and `mean_len` in
   `history.json` must be identical (same weights, same seed per prompt).
   After step 1 the weights differ by the rounding of the bf16 all-reduce
   against the single process's sequential accumulation, so step 2 must
   agree on `problems` and its rewards agree within sampling noise, not
   bitwise; `final.pt` agrees to that rounding. `sec` is the measured
   speedup.

## (e) Expected speedup and limits

Today a step is `sum_m t_m` over the PPU micro-batches; `t_m` is the group's
rollout (bounded by its longest completion: at ~60 ms per decode step for 8
sequences, a 20k-token completion is ~20 min of decode) plus the backward.
Matthias's logs (A100, seed 1): H2O K=16384 1.0-2.7 h per step, dense
2.1-5.6 h. With N = PPU = 4 a step becomes `max_m t_m` plus the all-reduce:
1.7B bf16 gradients are 3.4 GB, a ring all-reduce over NVLink moves about
`2 (N-1)/N * 3.4 GB`, well under a second. Expect 3-4x when the four
micro-batches are of similar length, less when one group dominates (the
two-step smoke in (d) measures it). Eval stays on rank 0 in phase 1, so
the eval hours do not shrink until phase 2.

Beyond N = PPU there are two options. (1) Raise `--prompts-per-update` to N
(8 or 16): same wall-clock per step, more prompts per update. This changes
the recipe (lower gradient variance, possibly a different best `--lr`);
results are not comparable with the PPU=4 runs. (2) Split the group:
`group_size / N` rollouts per rank for the same prompt. Advantages need the
whole group's rewards: `all_gather` the 8 rewards, run
`compute_group_advantages` identically on every rank, slice; the micro-batch
scaling in `_chunked_micro_batched_backward` also needs `denom_full` from the
full group's token counts (`all_gather` them). This touches `grpo_step`, so
it is phase 3 and needs its own test against the 1-GPU gradient.

## (f) Effort and order

1. `Distributed` runtime, driver changes, eval done-file wait, rank-0
   logging and metrics gathering: 1-2 days.
2. `test_distributed.py` on CPU `gloo` (world sizes 2 and 4): 0.5 day.
3. GPU smoke on a p4d: N=1 bitwise check, then N=4 vs 1 with
   `KV_GRPO_SEED_PER_PROMPT=1`, 2 steps each, about half a day of wall-clock.
4. Phase 2, sharded eval with `all_gather_object`: 1 day. Cuts the 15-30 h
   AIME eval at 32k by about N and puts the idle ranks to work.
5. Phase 3, split group across ranks: only if a run needs more than PPU GPUs
   and the recipe must stay at PPU=4.
