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
"""Optional per-worker scalar events for long-context runs."""

import os
from contextlib import contextmanager
from pathlib import Path


class Dashboard:
    """Accept the same scalar dictionaries as the training loggers."""

    def __init__(self, writer):
        self.writer = writer

    def log_metrics(self, metrics, step=None):
        for key, value in metrics.items():
            self.writer.add_scalar(key, value, 0 if step is None else step)


@contextmanager
def dashboard(stage: str, rank: int):
    root = os.environ.get("KV_TENSORBOARD_DIR")
    if not root:
        yield None
        return

    from torch.utils.tensorboard import SummaryWriter

    directory = Path(root) / stage / f"rank-{rank}"
    with SummaryWriter(log_dir=str(directory), flush_secs=10) as writer:
        yield Dashboard(writer)
