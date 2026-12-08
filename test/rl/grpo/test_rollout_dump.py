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
"""`--dump-rollouts N` of the RL drivers (`RolloutDumper`)."""

import json

import pytest

from keys_values.rl.grpo.rollout_dump import (
    MAX_COMPLETION_CHARS,
    ROLLOUTS_FNAME,
    RolloutDumper,
)


def _read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_first_n_per_step_with_gold_and_reward(tmp_path):
    dumper = RolloutDumper(tmp_path, 3)
    dumper.add(["a", "b"], [1.0, 0.0], gold=["x"], micro=0)
    dumper.add(["c", "d"], [0.5, 0.25], gold=["y"], micro=1)
    dumper.flush(step=1)
    dumper.add(["e"], [1.2], gold=["z"], micro=0)
    dumper.flush(step=2)
    rows = _read(tmp_path / ROLLOUTS_FNAME)
    assert [(r["step"], r["completion"]) for r in rows] == [
        (1, "a"),
        (1, "b"),
        (1, "c"),
        (2, "e"),
    ]
    assert rows[2]["gold"] == ["y"] and rows[2]["reward"] == 0.5
    assert rows[2]["micro"] == 1 and rows[2]["index"] == 0
    assert rows[3]["reward"] == 1.2


def test_completion_and_gold_are_truncated(tmp_path):
    dumper = RolloutDumper(tmp_path, 1)
    long_text = "t" * (MAX_COMPLETION_CHARS + 500)
    dumper.add([long_text], [0.0], gold="g" * (MAX_COMPLETION_CHARS + 1))
    dumper.flush(step=1)
    (row,) = _read(tmp_path / ROLLOUTS_FNAME)
    assert row["completion"] == "t" * MAX_COMPLETION_CHARS
    assert row["completion_chars"] == MAX_COMPLETION_CHARS + 500
    assert len(row["gold"]) == MAX_COMPLETION_CHARS


def test_disabled_writes_nothing(tmp_path):
    dumper = RolloutDumper(tmp_path, 0)
    dumper.add(["a"], [1.0], gold="x")
    dumper.flush(step=1)
    assert not (tmp_path / ROLLOUTS_FNAME).exists()
    with pytest.raises(ValueError):
        RolloutDumper(tmp_path, -1)


def test_take_and_write_merge_ranks(tmp_path):
    """Distributed path: rows are taken on every rank, gathered, sorted and
    written by rank 0; `write` keeps the first N."""
    rank0, rank1 = RolloutDumper(tmp_path, 2), RolloutDumper(tmp_path, 2)
    rank0.add(["a0", "a1"], [1.0, 0.0], gold="x", micro=0)
    rank1.add(["b0", "b1"], [0.0, 0.0], gold="y", micro=1)
    rows = sorted(rank1.take() + rank0.take(), key=lambda r: (r["micro"], r["index"]))
    rank0.write(5, rows)
    assert [r["completion"] for r in _read(tmp_path / ROLLOUTS_FNAME)] == ["a0", "a1"]
    assert rank0.take() == [] and rank1.take() == []
