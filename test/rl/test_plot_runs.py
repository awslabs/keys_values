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
`scripts/rl/plot_runs.py` on tiny fake runs of the three drivers
(grpo_rlvr, grpo_helmet, grpo_longproc): two arms, two seeds each, one run
missing, one OOM arm.
"""

import importlib.util
import json
from pathlib import Path

import pytest

pytest.importorskip("matplotlib")


def _load():
    path = Path(__file__).resolve().parents[2] / "scripts" / "rl" / "plot_runs.py"
    spec = importlib.util.spec_from_file_location("plot_runs_script", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write(d: Path, history=None, log_lines=()):
    d.mkdir(parents=True)
    if history is not None:
        (d / "history.json").write_text(json.dumps(history))
    (d / "job.log").write_text("\n".join(log_lines) + "\n")


def _rlvr(d, final_scores, peak_mib, steps=4):
    hist = [
        {
            "step": s,
            "reward": 0.1 * s,
            "reward_raw": 0.1 * s,
            "sec": 100.0,
            "mean_len": 1000.0 + s,
            "spread": 0.5,
            "overlong_frac": 0.25,
            "grad_peak_device_mib": peak_mib,
        }
        for s in range(1, steps + 1)
    ]
    hist.append({"step": steps, "eval": final_scores})
    log = [
        f"[eval @ final] {k} avg@4 = {v:.3f} (n=30) | mean len 900 | "
        f"truncated 0.10 | 50s"
        for k, v in final_scores.items()
    ]
    _write(d, hist, log)


def _helmet(d, eval_final, steps=4):
    hist = [{"step": 0, "eval_acc": 0.3}]
    for s in range(1, steps + 1):
        e = {
            "step": s,
            "mean_reward": 0.2,
            "step_time_s": 50.0,
            "grad_peak_device_mib": 10240.0,
        }
        if s == steps:
            e["eval_acc"] = eval_final
        hist.append(e)
    _write(d, hist, ["HELMET nq/64k: 10 train, 100 eval records"])


def _longproc_log_only(d, steps=4):
    # Older grpo_longproc: no history.json yet, only step / eval lines.
    lines = [
        "cmd: python examples/rl/grpo_longproc.py --steps 4 --eval-every 2",
        "[eval @ step 0] f1 = 0.100 (n=16)",
    ]
    for s in range(1, steps + 1):
        lines.append(
            f"step {s:4d} | reward 0.300 | 20.0s | primary 0.250 fmt 1.00 "
            f"spread 0.50 len 400 | dev peak 12.0G"
        )
        if s % 2 == 0:
            lines.append(f"[eval @ step {s}] f1 = 0.{s}00 (n=16)")
    _write(d, None, lines)


def _spec():
    def arm(aid, kind, runs, steps, K=None, **kw):
        a = {"id": aid, "kind": kind, "label": aid, "steps": steps, "runs": runs}
        if K:
            a["K"] = K
        a.update(kw)
        return a

    return {
        "name": "fake",
        "experiments": [
            {
                "id": "math",
                "driver": "grpo_rlvr",
                "device_mem_gib": 45.0,
                "eval_sets": [{"id": "aime24"}, {"id": "aime25"}],
                "base_reference": {"aime24": 0.4},
                "arms": [
                    arm(
                        "dense",
                        "dense",
                        [
                            {"name": "m_dense_s0", "seed": 0},
                            {"name": "m_dense_s1", "seed": 1},
                        ],
                        4,
                    ),
                    arm(
                        "h2o",
                        "h2o",
                        [
                            {"name": "m_h2o_s0", "seed": 0},
                            {"name": "m_h2o_s1", "seed": 1},
                        ],
                        4,
                        K=8192,
                    ),
                ],
            },
            {
                "id": "qa",
                "driver": "grpo_helmet",
                "device_mem_gib": 79.2,
                "eval_sets": [{"id": "eval_acc"}],
                "base_from_step0": "h2o",
                "arms": [
                    arm("dense", "dense", [], 4, status="oom", oom_label="OOM (80 GB)"),
                    arm(
                        "h2o",
                        "h2o",
                        [
                            {"name": "q_h2o_s0", "seed": 0},
                            {"name": "q_h2o_s1", "seed": 1},
                        ],
                        4,
                        K=32768,
                    ),
                ],
            },
            {
                "id": "lp",
                "driver": "grpo_longproc",
                "device_mem_gib": 79.2,
                "eval_sets": [{"id": "f1"}],
                "arms": [
                    arm("dense", "dense", [{"name": "l_dense_s0", "seed": 0}], 4),
                    arm("h2o", "h2o", [{"name": "l_h2o_s0", "seed": 0}], 4, K=32768),
                ],
            },
            {
                "id": "empty",
                "driver": "grpo_rlvr",
                "eval_sets": [{"id": "aime24"}],
                "arms": [arm("dense", "dense", [{"name": "nope", "seed": 0}], 4)],
            },
        ],
    }


def test_plot_runs_end_to_end(tmp_path, capsys):
    mod = _load()
    data = tmp_path / "data"
    _rlvr(data / "box" / "m_dense_s0", {"aime24": 0.4, "aime25": 0.2}, 30720.0)
    _rlvr(data / "box" / "m_dense_s1", {"aime24": 0.6, "aime25": 0.2}, 31744.0)
    _rlvr(data / "m_h2o_s0", {"aime24": 0.5, "aime25": 0.3}, 20480.0)
    # m_h2o_s1 is missing on purpose.
    _helmet(data / "q_h2o_s0", 0.5)
    _helmet(data / "q_h2o_s1", 0.7)
    _longproc_log_only(data / "l_dense_s0")
    _longproc_log_only(data / "l_h2o_s0", steps=3)  # unfinished
    (data / "SNAPSHOT").write_text("2026-01-01T00:00Z\n")
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps(_spec()))
    out = tmp_path / "out"

    assert mod.main(["--data", str(data), "--out", str(out), "--spec", str(spec)]) == 0
    printed = capsys.readouterr().out
    assert "m_h2o_s1 has no data yet" in printed
    assert "experiment empty: no data yet; skipped" in printed

    for exp in ("math", "lp"):
        for tag in (
            "a_reward_vs_step",
            "b_reward_vs_hours",
            "c_length_vs_step",
            "d_step_time_memory",
            "e_eval_vs_step",
        ):
            for ext in ("pdf", "png"):
                assert (out / f"{exp}_{tag}.{ext}").is_file(), (exp, tag, ext)
    for tag in ("a_reward_vs_step", "b_reward_vs_hours", "d_step_time_memory"):
        assert (out / f"qa_{tag}.png").is_file()
    assert not (out / "qa_c_length_vs_step.png").exists()  # HELMET: no lengths
    assert not list(out.glob("empty_*"))
    assert (out / "summary_fake_g_memory_vs_score.pdf").is_file()
    for exp in ("math", "qa", "lp"):
        assert (out / f"{exp}_f_final_eval.md").is_file()
        assert (out / f"{exp}_f_final_eval.tex").is_file()

    rows = {
        r.split("|")[1].strip(): [c.strip() for c in r.split("|")[1:-1]]
        for r in (out / "math_f_final_eval.md").read_text().splitlines()[2:]
        if r.startswith("|")
    }
    hdr = (out / "math_f_final_eval.md").read_text().splitlines()[0]
    assert "aime24 (n=30, avg@4)" in hdr
    # dense: two seeds, aime24 0.4 / 0.6 -> mean 0.5, sample std 0.141
    assert rows["dense"][2:6] == ["0,1", "final (step 4)", "4", "0.500 ± 0.141"]
    assert rows["dense"][6] == "0.200 ± 0.000"
    assert rows["dense"][7] == "0.10"  # eval truncation from job.log
    assert rows["dense"][8] == "31.0"  # peak GiB = max(30720, 31744) / 1024
    assert rows["h2o"][2:6] == ["0", "final (step 4)", "4", "0.500"]
    assert rows["h2o"][8] == "20.0"
    assert "\\pm" in (out / "math_f_final_eval.tex").read_text()

    qa = (out / "qa_f_final_eval.md").read_text()
    assert "OOM (80 GB)" in qa
    assert "0.600 ± 0.141" in qa  # helmet eval_acc 0.5 / 0.7 at step 4
    assert "(n=100)" in qa

    lp = {
        r.split("|")[1].strip(): [c.strip() for c in r.split("|")[1:-1]]
        for r in (out / "lp_f_final_eval.md").read_text().splitlines()[2:]
    }
    assert lp["dense"][3:6] == ["final (step 4)", "4", "0.400"]
    assert lp["dense"][7] == "12.0"
    assert lp["h2o"][3:6] == ["step 3 (partial)", "2", "0.200"]

    caps = (out / "CAPTIONS.md").read_text()
    assert "2026-01-01T00:00Z" in caps
    assert "PARTIAL DATA" in caps  # l_h2o_s0 has not reached its final eval
    assert "`math_a_reward_vs_step.pdf`" in caps


def test_smooth_is_trailing_mean():
    import numpy as np

    mod = _load()
    y = np.array([0.0, 2.0, 4.0, 6.0])
    assert mod.smooth(y, 2).tolist() == [0.0, 1.0, 3.0, 5.0]
    assert mod.smooth(y, 1).tolist() == y.tolist()
