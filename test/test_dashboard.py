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
import pytest

from keys_values.dashboard import dashboard


def test_disabled(monkeypatch):
    monkeypatch.delenv("KV_TENSORBOARD_DIR", raising=False)
    with dashboard("train", 0) as logger:
        assert logger is None


def test_distinct_worker_events(tmp_path, monkeypatch):
    pytest.importorskip("tensorboard")
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    monkeypatch.setenv("KV_TENSORBOARD_DIR", str(tmp_path))
    for rank in range(2):
        with dashboard("train", rank) as logger:
            logger.log_metrics({"val_loss": 3.0})
            logger.log_metrics({"loss": rank + 1, "iter_time": 4.0}, step=5)
            logger.log_metrics({"val_loss": 2.0, "val_time": 0.5}, step=10)
        with dashboard("eval-0", rank) as logger:
            logger.log_metrics({"eval_loss": 0.5, "memory_cuda0": 1.5}, step=3)

    for rank in range(2):
        train = EventAccumulator(str(tmp_path / "train" / f"rank-{rank}")).Reload()
        assert [(x.step, x.value) for x in train.Scalars("loss")] == [(5, rank + 1)]
        assert [x.step for x in train.Scalars("val_loss")] == [0, 10]
        assert train.Scalars("val_time")[0].value == 0.5
        assert train.Scalars("iter_time")[0].value == 4.0
        evaluation = EventAccumulator(
            str(tmp_path / "eval-0" / f"rank-{rank}")
        ).Reload()
        assert evaluation.Scalars("eval_loss")[0].step == 3
        assert evaluation.Scalars("memory_cuda0")[0].value == 1.5
