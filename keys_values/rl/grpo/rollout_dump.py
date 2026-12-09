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
``--dump-rollouts N`` of the RL drivers: the first ``N`` decoded training
completions of every step, with their gold answer and reward, appended to
``<out-dir>/rollouts.jsonl`` (one JSON object per completion). Completions
are cut to ``MAX_COMPLETION_CHARS`` characters, so the file grows by at most
about ``N * 2 kB`` per step.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Sequence

MAX_COMPLETION_CHARS = 2000

ROLLOUTS_FNAME = "rollouts.jsonl"


class RolloutDumper:
    """
    Collects the completions of one step (:meth:`add`, called from the
    drivers' reward functions) and writes the first ``n`` of them
    (:meth:`flush`, once per step). ``n = 0`` disables it; nothing is
    written then.
    """

    def __init__(
        self,
        out_dir: Path,
        n: int,
        max_chars: int = MAX_COMPLETION_CHARS,
    ):
        if n < 0:
            raise ValueError(f"--dump-rollouts must be >= 0, got {n}")
        self.path = Path(out_dir) / ROLLOUTS_FNAME
        self.n = n
        self.max_chars = max_chars
        self._rows = []

    @property
    def enabled(self) -> bool:
        return self.n > 0

    def add(
        self,
        texts: Sequence[str],
        rewards: Sequence[float],
        gold: Any,
        **extra: Any,
    ) -> None:
        """Record the completions of one group. `extra` (e.g. `micro`,
        `record`) is stored with every completion."""
        if not self.enabled or len(self._rows) >= self.n:
            return
        if len(texts) != len(rewards):
            raise ValueError(f"len(texts) = {len(texts)} != {len(rewards)}")
        if isinstance(gold, str):
            gold = gold[: self.max_chars]  # long reference outputs (LongProc)
        for i, (text, reward) in enumerate(zip(texts, rewards)):
            if len(self._rows) >= self.n:
                break
            self._rows.append(
                dict(
                    extra,
                    index=i,
                    gold=gold,
                    reward=float(reward),
                    completion_chars=len(text),
                    completion=text[: self.max_chars],
                )
            )

    def take(self) -> List[Dict[str, Any]]:
        """Return the collected rows and reset (for gathering across ranks)."""
        rows, self._rows = self._rows, []
        return rows

    def write(self, step: int, rows: Sequence[Dict[str, Any]]) -> None:
        """Append the first `n` of `rows` as the dump of `step`."""
        if not self.enabled:
            return
        rows = list(rows)[: self.n]
        if not rows:
            return
        with self.path.open("a") as f:
            for row in rows:
                f.write(json.dumps({"step": step, **row}) + "\n")

    def flush(self, step: int) -> None:
        """Single process: write the collected rows of `step` and reset."""
        self.write(step, self.take())
