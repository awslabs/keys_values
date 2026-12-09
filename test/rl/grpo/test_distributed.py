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
Data-parallel GRPO: helper unit tests and CPU (gloo) equivalence tests.

The equivalence tests run PPU = 4 micro-batches (one prompt each) through
`grpo_step` with `optimizer_step=False` and `grad_scale = 1/PPU`, once in a
single process and once split over N ranks (`rank` owns micro-batches
`rank, rank+N, ...`), and check that the SUM all-reduced gradient on every
rank equals the single-process gradient. Rollouts are made identical by
`torch.manual_seed(11 + m)` before micro-batch m in both arms (the pattern of
`test_loop.py`), and the test confirms they matched by comparing the per-micro
`grpo_step` metrics, so a divergence cannot hide behind a gradient tolerance.
"""

import math
import os
import sys
import time
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from keys_values.rl.grpo.data_parallel import (
    aggregate_step_metrics,
    local_micro_indices,
    rollout_seed,
    step_has_signal,
)
from keys_values.rl.grpo.loop import grpo_step
from keys_values.rl.runtime import Distributed, SingleDevice
from test.rl.grpo.test_loop import _make_model_with_caches
from test.rl.grpo.test_rlvr_overlong import _load_driver

PPU = 4
GROUP_SIZE = 2
PROMPT_LEN = 8
MAX_NEW_TOKENS = 6
CACHE_LENGTH = 32
CHUNK_SIZE = 16
EOS_ID = 5
PAD_ID = 0

requires_gloo = pytest.mark.skipif(
    not dist.is_available() or not dist.is_gloo_available(),
    reason="torch.distributed with the gloo backend is required",
)


# --------------------------------------------------------------------------
# Shared machinery
# --------------------------------------------------------------------------


def _make_model_and_prompts():
    """Tiny model and PPU prompts, both drawn under a fixed seed so every arm
    starts from identical weights and prompts."""
    torch.manual_seed(7)
    gpt_model, config = _make_model_with_caches(GROUP_SIZE, CACHE_LENGTH)
    prompts = torch.randint(0, config.vocab_size, (PPU, PROMPT_LEN))
    return gpt_model, prompts


def _run_micros(model, prompts, micros, optimizer, optimizer_step_fn):
    """Run the given global micro-batches through `grpo_step` exactly as the
    driver does. Returns the per-rank record consumed by
    `aggregate_step_metrics`."""
    step_len: list[int] = []
    step_spread: list[float] = []
    step_overlong: list[float] = []
    step_raw: list[float] = []
    micro_metrics = []

    def reward_fn(p_ids, completion_ids):
        vals = completion_ids.float().mean(dim=1)
        for row, r in zip(completion_ids, vals.tolist()):
            step_overlong.append(0.0)
            step_len.append(int((row != PAD_ID).sum().item()))
            step_raw.append(float(r))
        step_spread.append(1.0 if vals.max() - vals.min() > 1e-9 else 0.0)
        return vals

    for k, m in enumerate(micros):
        torch.manual_seed(11 + m)  # identical sampling of micro m in every arm
        micro_metrics.append(
            grpo_step(
                gpt_model=model,
                prompt_ids=prompts[m : m + 1],
                reward_fn=reward_fn,
                optimizer=optimizer,
                group_size=GROUP_SIZE,
                max_new_tokens=MAX_NEW_TOKENS,
                chunk_size=CHUNK_SIZE,
                temperature=1.0,
                eos_token_id=EOS_ID,
                pad_token_id=PAD_ID,
                zero_grad=(k == 0),
                optimizer_step=optimizer_step_fn(k, m),
                grad_scale=1.0 / PPU,
            )
        )
    return {
        "micros": list(micros),
        "problems": [f"p{m}" for m in micros],
        "micro_metrics": micro_metrics,
        "step_len": step_len,
        "step_spread": step_spread,
        "step_overlong": step_overlong,
        "step_raw": step_raw,
    }


def _grads(model):
    return {
        name: p.grad.detach().clone()
        for name, p in model.named_parameters()
        if p.grad is not None
    }


def _single_process_reference():
    """Today's accumulation over all PPU micro-batches in one process, with
    `optimizer_step=False` (the distributed path's call pattern)."""
    model, prompts = _make_model_and_prompts()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
    rec = _run_micros(model, prompts, range(PPU), optimizer, lambda k, m: False)
    return _grads(model), rec, aggregate_step_metrics([rec])


_ROLLOUT_KEYS = ("mean_reward", "completion_len", "mean_completion_tokens")
_AGG_FLOAT_KEYS = ("reward", "mean_len", "spread", "overlong_frac", "reward_raw")


def _assert_aggregate_equal(agg, ref):
    for key in _AGG_FLOAT_KEYS:
        assert math.isclose(agg[key], ref[key], abs_tol=1e-9), key
    assert agg["problems"] == ref["problems"]
    assert len(agg["prompt_rewards"]) == len(ref["prompt_rewards"])
    for a, b in zip(agg["prompt_rewards"], ref["prompt_rewards"]):
        assert math.isclose(a, b, abs_tol=1e-9)


def _set_dist_env(rank, world_size):
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["LOCAL_RANK"] = str(rank)


# --------------------------------------------------------------------------
# (a)-(d): pure helpers
# --------------------------------------------------------------------------


def test_local_micro_indices():
    assert local_micro_indices(0, 1, 4) == [0, 1, 2, 3]
    assert local_micro_indices(0, 2, 4) == [0, 2]
    assert local_micro_indices(1, 2, 4) == [1, 3]
    assert local_micro_indices(3, 4, 4) == [3]
    assert local_micro_indices(1, 4, 8) == [1, 5]
    with pytest.raises(ValueError, match="divisible") as excinfo:
        local_micro_indices(0, 3, 4)
    assert "4" in str(excinfo.value) and "3" in str(excinfo.value)


def test_rollout_seed_distinct_and_reproducible():
    seeds = [rollout_seed(1, step, micro) for step in (1, 2) for micro in range(4)]
    assert len(set(seeds)) == len(seeds)
    assert rollout_seed(1, 2, 3) == rollout_seed(1, 2, 3)
    assert rollout_seed(1, 2, 3) == 1 * 1_000_003 + 2 * 8191 + 3
    # Independent of the world size: the same global micro gives the same seed
    assert rollout_seed(5, 7, 2) != rollout_seed(6, 7, 2)


def _metrics(mean_reward, peak, sdpa="flexattention"):
    return {
        "mean_reward": mean_reward,
        "grad_peak_device_mib": peak,
        "parked_peak_mib": peak / 2,
        "parked_peak_count": float(peak // 100),
        "grad_sdpa_mode": sdpa,
    }


def test_aggregate_single_rank_matches_driver_formula():
    rec = {
        "micros": [0, 1, 2, 3],
        "problems": ["p0", "p1", "p2", "p3"],
        "micro_metrics": [
            _metrics(0.5, 1000.0),
            _metrics(0.25, 3000.0),
            _metrics(1.0, 2000.0),
            _metrics(0.0, 500.0),
        ],
        "step_len": [10, 20, 30, 40, 50, 60, 70, 80],
        "step_spread": [1.0, 1.0, 0.0, 0.0],
        "step_overlong": [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        "step_raw": [1.0, 0.0, 0.0, 0.5, 1.0, 1.0, 0.0, 0.0],
    }
    agg = aggregate_step_metrics([rec])
    assert list(agg) == [
        "reward",
        "mean_len",
        "spread",
        "overlong_frac",
        "reward_raw",
        "grad_peak_device_mib",
        "parked_peak_mib",
        "parked_peak_count",
        "grad_sdpa_mode",
        "problems",
        "prompt_rewards",
    ]
    assert agg["reward"] == (0.5 + 0.25 + 1.0 + 0.0) / 4
    assert agg["mean_len"] == 360 / 8
    assert agg["spread"] == 0.5
    assert agg["overlong_frac"] == 1 / 8
    assert agg["reward_raw"] == 3.5 / 8
    assert agg["grad_peak_device_mib"] == 3000.0
    assert agg["parked_peak_mib"] == 1500.0
    assert agg["parked_peak_count"] == 30.0
    assert agg["grad_sdpa_mode"] == "flexattention"
    assert agg["problems"] == ["p0", "p1", "p2", "p3"]
    assert agg["prompt_rewards"] == [0.5, 0.25, 1.0, 0.0]


def test_aggregate_two_ranks_sorted_by_micro():
    rank0 = {
        "micros": [0, 2],
        "problems": ["p0", "p2"],
        "micro_metrics": [_metrics(0.5, 100.0, "flexattention"), _metrics(1.0, 300.0)],
        "step_len": [1, 2, 3, 4],
        "step_spread": [1.0, 0.0],
        "step_overlong": [0.0, 0.0, 0.0, 0.0],
        "step_raw": [1.0, 0.0, 1.0, 1.0],
    }
    rank1 = {
        "micros": [1, 3],
        "problems": ["p1", "p3"],
        "micro_metrics": [_metrics(0.25, 900.0, "other"), _metrics(0.0, 200.0)],
        "step_len": [5, 6, 7, 8],
        "step_spread": [1.0, 0.0],
        "step_overlong": [1.0, 0.0, 0.0, 0.0],
        "step_raw": [0.0, 0.5, 0.0, 0.0],
    }
    agg = aggregate_step_metrics([rank0, rank1])
    assert agg["problems"] == ["p0", "p1", "p2", "p3"]
    assert agg["prompt_rewards"] == [0.5, 0.25, 1.0, 0.0]
    assert agg["reward"] == 1.75 / 4
    assert agg["mean_len"] == 36 / 8
    assert agg["spread"] == 0.5
    assert agg["overlong_frac"] == 1 / 8
    assert agg["reward_raw"] == 3.5 / 8
    assert agg["grad_peak_device_mib"] == 900.0
    assert agg["parked_peak_mib"] == 450.0
    assert agg["parked_peak_count"] == 9.0
    assert agg["grad_sdpa_mode"] == "flexattention"  # from global micro 0
    # Rank order of the inputs does not matter
    assert aggregate_step_metrics([rank1, rank0])["problems"] == agg["problems"]
    assert aggregate_step_metrics([rank1, rank0])["grad_sdpa_mode"] == "flexattention"


# --------------------------------------------------------------------------
# (e)-(f): runtimes, in-process
# --------------------------------------------------------------------------


def test_single_device_runtime_is_rank0():
    fabric = SingleDevice.create("cpu")
    assert fabric.rank == 0
    assert fabric.world_size == 1
    assert fabric.is_main()
    assert fabric.device == torch.device("cpu")
    p = torch.nn.Parameter(torch.randn(3))
    p.grad = torch.randn(3)
    before = p.grad.clone()
    fabric.all_reduce_grads_([p])
    assert torch.equal(p.grad, before)
    fabric.broadcast_params_([p])
    assert fabric.all_gather_object({"x": 1}) == [{"x": 1}]
    fabric.barrier()
    fabric.close()


def test_distributed_create_requires_torchrun_env(monkeypatch):
    for key in ("RANK", "WORLD_SIZE", "LOCAL_RANK"):
        monkeypatch.delenv(key, raising=False)
    with pytest.raises(RuntimeError, match="torchrun"):
        Distributed.create("cpu")


class _InitCalled(Exception):
    pass


def _driver_init_timeout(monkeypatch, extra_args):
    """Run the driver's `main()` with `--device cpu --distributed` plus
    `extra_args` up to `init_process_group`, and return the `timeout` it
    received (the mock raises to stop the driver there)."""
    seen = {}

    def fake_init_process_group(backend, **kwargs):
        seen["backend"] = backend
        seen["timeout"] = kwargs["timeout"]
        raise _InitCalled

    for key, value in (("RANK", "0"), ("WORLD_SIZE", "1"), ("LOCAL_RANK", "0")):
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(dist, "init_process_group", fake_init_process_group)
    monkeypatch.setattr(
        sys, "argv", ["grpo_rlvr.py", "--device", "cpu", "--distributed", *extra_args]
    )
    with pytest.raises(_InitCalled):
        _load_driver().main()
    assert seen["backend"] == "gloo"
    return seen["timeout"]


def test_driver_dist_timeout_hours_reaches_init_process_group(monkeypatch):
    timeout = _driver_init_timeout(monkeypatch, ["--dist-timeout-hours", "24"])
    assert timeout == timedelta(hours=24)


def test_driver_dist_timeout_hours_default_is_6h(monkeypatch):
    assert _driver_init_timeout(monkeypatch, []) == timedelta(hours=6)


@pytest.mark.parametrize("value", ["0", "-1"])
def test_driver_dist_timeout_hours_must_be_positive(monkeypatch, value):
    monkeypatch.setattr(
        sys, "argv", ["grpo_rlvr.py", "--device", "cpu", "--dist-timeout-hours", value]
    )
    with pytest.raises(SystemExit):
        _load_driver().main()


@requires_gloo
def test_distributed_world_size_1_matches_single_device(monkeypatch, tmp_path):
    """`--distributed` with one process must be today's run, bitwise."""
    # Arm A: today's single-device path (optimizer.step() inside the last call)
    model_a, prompts_a = _make_model_and_prompts()
    opt_a = torch.optim.SGD(model_a.parameters(), lr=0.0)
    rec_a = _run_micros(
        model_a, prompts_a, range(PPU), opt_a, lambda k, m: m == PPU - 1
    )
    grads_a = _grads(model_a)
    agg_a = aggregate_step_metrics([rec_a])

    # Arm B: the distributed path with world_size 1
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setenv("LOCAL_RANK", "0")
    fabric = Distributed.create("cpu", init_method=f"file://{tmp_path / 'init'}")
    try:
        assert fabric.rank == 0 and fabric.world_size == 1 and fabric.is_main()
        assert fabric.device == torch.device("cpu") and fabric.precision == "32-true"
        model_b, prompts_b = _make_model_and_prompts()
        assert torch.equal(prompts_a, prompts_b)
        opt_b = torch.optim.SGD(model_b.parameters(), lr=0.0)
        micros = local_micro_indices(fabric.rank, fabric.world_size, PPU)
        assert micros == [0, 1, 2, 3]
        rec_b = _run_micros(model_b, prompts_b, micros, opt_b, lambda k, m: False)
        params = list(model_b.parameters())
        fabric.all_reduce_grads_(params)
        opt_b.step()
        grads_b = _grads(model_b)
        assert grads_a and set(grads_a) == set(grads_b)
        for name in grads_a:
            assert torch.equal(grads_a[name], grads_b[name]), name
        gathered = fabric.all_gather_object(rec_b)
        assert len(gathered) == 1
        agg_b = aggregate_step_metrics(gathered)
        assert agg_a == agg_b
        fabric.barrier()
    finally:
        fabric.close()
    assert not dist.is_initialized()


# --------------------------------------------------------------------------
# (g)-(h): spawn-based gloo tests
# --------------------------------------------------------------------------


def _worker(rank, world_size, init_file):
    """Every rank computes the single-process reference in-process, then runs
    its own micro-batches under gloo and checks the all-reduced gradient and
    the aggregated metrics against that reference."""
    _set_dist_env(rank, world_size)
    ref_grads, ref_rec, ref_agg = _single_process_reference()

    fabric = Distributed.create("cpu", init_method=f"file://{init_file}")
    try:
        assert fabric.rank == rank and fabric.world_size == world_size
        assert fabric.is_main() == (rank == 0)
        model, prompts = _make_model_and_prompts()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
        micros = local_micro_indices(rank, world_size, PPU)
        assert micros == list(range(rank, PPU, world_size))
        rec = _run_micros(model, prompts, micros, optimizer, lambda k, m: False)
        # The rollouts of the owned micro-batches matched the reference
        for m, metrics in zip(micros, rec["micro_metrics"]):
            for key in _ROLLOUT_KEYS:
                assert metrics[key] == ref_rec["micro_metrics"][m][key], (m, key)
        params = list(model.parameters())
        fabric.all_reduce_grads_(params)
        grads = _grads(model)
        assert grads and set(grads) == set(ref_grads)
        for name in ref_grads:
            torch.testing.assert_close(
                grads[name], ref_grads[name], rtol=1e-5, atol=1e-6, msg=name
            )
        gathered = fabric.all_gather_object(rec)
        assert len(gathered) == world_size
        assert [g["micros"] for g in gathered] == [
            local_micro_indices(r, world_size, PPU) for r in range(world_size)
        ]
        _assert_aggregate_equal(aggregate_step_metrics(gathered), ref_agg)
        fabric.barrier()
    finally:
        fabric.close()


def _broadcast_worker(rank, world_size, init_file):
    _set_dist_env(rank, world_size)
    fabric = Distributed.create("cpu", init_method=f"file://{init_file}")
    try:
        torch.manual_seed(7)
        model, _ = _make_model_and_prompts()
        params = list(model.parameters())
        expected = [p.detach().clone() for p in params]
        if rank == 1:
            with torch.no_grad():
                params[0].add_(1.0)
            assert not torch.equal(params[0], expected[0])
        fabric.broadcast_params_(params, src=0)
        for p, e in zip(params, expected):
            assert torch.equal(p.detach(), e)
        fabric.barrier()
    finally:
        fabric.close()


def _spawn(fn, world_size, tmp_path):
    ctx = mp.start_processes(
        fn,
        args=(world_size, str(tmp_path / "init")),
        nprocs=world_size,
        start_method="spawn",
        join=False,
    )
    # `join` returns False as soon as *one* child exits cleanly (it wakes on
    # the first sentinel); loop until all have been joined. A child assertion
    # surfaces as ProcessRaisedException.
    deadline = time.monotonic() + 600
    while not ctx.join(timeout=600):
        assert time.monotonic() < deadline, "workers did not finish within 600 s"


@requires_gloo
@pytest.mark.parametrize("world_size", [2, 4])
def test_gloo_all_reduced_gradient_matches_single_process(world_size, tmp_path):
    _spawn(_worker, world_size, tmp_path)


@requires_gloo
def test_gloo_broadcast_params_copies_rank0(tmp_path):
    _spawn(_broadcast_worker, 2, tmp_path)


# --------------------------------------------------------------------------
# (i): no optimizer step without signal, decided identically on all ranks
# --------------------------------------------------------------------------


def _rank_record(stds):
    return {"micro_metrics": [{"advantage_std": s} for s in stds]}


def test_step_has_signal_over_all_ranks():
    assert not step_has_signal([_rank_record([0.0, 0.0])])
    assert not step_has_signal([_rank_record([0.0]), _rank_record([5e-7])])
    # Signal on one rank only: every rank must step
    assert step_has_signal([_rank_record([0.0]), _rank_record([0.0, 0.8])])
    assert step_has_signal([_rank_record([0.8]), _rank_record([0.0])])


# Local advantage std per rank: (signal on rank 0 only) and (no signal)
_SIGNAL_CASES = {"rank0_only": [0.7, 0.0], "none": [0.0, 0.0]}


def _skip_worker(rank, world_size, init_file):
    """The driver's sequence after the micro loop: all-reduce (every rank),
    all-gather the records, `step_has_signal` on the gathered list, step.
    Rank 1 has no local signal in either case; it must still take rank 0's
    decision, so the replicated weights stay identical."""
    _set_dist_env(rank, world_size)
    fabric = Distributed.create("cpu", init_method=f"file://{init_file}")
    try:
        for case, stds in _SIGNAL_CASES.items():
            p = torch.nn.Parameter(torch.zeros(3))
            optimizer = torch.optim.SGD([p], lr=1.0)
            p.grad = torch.full((3,), float(rank + 1))
            fabric.all_reduce_grads_([p])
            gathered = fabric.all_gather_object(_rank_record([stds[rank]]))
            stepped = step_has_signal(gathered)
            if stepped:
                optimizer.step()
            views = fabric.all_gather_object((stepped, p.detach().tolist()))
            assert all(v == views[0] for v in views), (case, views)
            assert stepped == (case == "rank0_only"), case
            expected = -3.0 if stepped else 0.0  # grad sums to 1 + 2
            assert p.detach().tolist() == [expected] * 3, case
        fabric.barrier()
    finally:
        fabric.close()


@requires_gloo
def test_gloo_skip_decision_identical_on_all_ranks(tmp_path):
    _spawn(_skip_worker, 2, tmp_path)
