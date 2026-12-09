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
Extra eval sets of the RLVR driver (`examples/rl/grpo_rlvr.py --eval-sets
aime26,hmmt25,olympiadbench,minerva`): field mapping and reward on the gold
answer. The network test (real Hub rows) runs only with KV_NET_TESTS=1.
"""

import ast
import importlib.util
import os
from pathlib import Path

import pytest


def _load_driver():
    path = Path(__file__).resolve().parents[3] / "examples" / "rl" / "grpo_rlvr.py"
    spec = importlib.util.spec_from_file_location("grpo_rlvr_driver", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_driver = _load_driver()
EVAL_SETS = _driver.EVAL_SETS
load_problems = _driver.load_problems
answer_reward = _driver.answer_reward

NEW_SETS = ("aime26", "hmmt25", "olympiadbench", "minerva")


def _ob_row(question, final_answer, multiple=False):
    return {
        "question": question,
        "final_answer": final_answer,
        "is_multiple_answer": multiple,
        "difficulty": "Competition",
    }


# Three fake rows per set, in the Hub schema, and the gold string each kept
# row must map to (None = row dropped).
FAKE_ROWS = {
    "aime26": (
        [
            {"problem_idx": 1, "answer": 277, "problem": "Find m + n."},
            {"problem_idx": 2, "answer": 62, "problem": "Count palindromes."},
            {"problem_idx": 3, "answer": 79, "problem": "Find p + q."},
        ],
        ["277", "62", "79"],
    ),
    "hmmt25": (
        [
            {"problem_idx": 1, "problem": "Sum divisors.", "answer": "103"},
            {"problem_idx": 2, "problem": "Four digits.", "answer": "3375"},
            {"problem_idx": 3, "problem": "Min xyz.", "answer": "\\frac{1}{576}"},
        ],
        ["103", "3375", "\\frac{1}{576}"],
    ),
    "olympiadbench": (
        [
            _ob_row("How many moves?", ["2"]),
            _ob_row("Find all triples.", ["$(1,8,19), (2,7,13)$"], multiple=True),
            _ob_row("Find the interval.", ["$(-\\infty, 0) \\cup\\{1\\}$."]),
        ],
        ["2", None, "(-\\infty, 0) \\cup\\{1\\}"],
    ),
    "minerva": (
        [
            {"question": "Image diameter in cm?", "answer": "1.6"},
            {"question": "Luminosity in erg/s?", "answer": "4.5e33"},
            {"question": "Rate?", "answer": "1e-5"},
        ],
        ["1.6", "4.5 \\times 10^{33}", "1 \\times 10^{-5}"],
    ),
}


@pytest.fixture
def fake_hub(monkeypatch):
    calls = []

    def fake_load_dataset(repo, *args, split=None):
        calls.append((repo, args, split))
        key = next(k for k, v in EVAL_SETS.items() if v[0] == repo)
        return list(FAKE_ROWS[key][0])

    monkeypatch.setattr(_driver, "load_dataset", fake_load_dataset)
    return calls


@pytest.mark.parametrize("key", NEW_SETS)
def test_field_mapping_and_reward(fake_hub, key):
    rows, golds = FAKE_ROWS[key]
    recs = load_problems(key, EVAL_SETS, verbose=False)
    repo, cfg, split, q_col, _ = EVAL_SETS[key]
    assert fake_hub == [(repo, (cfg,) if cfg else (), split)]
    kept = [(i, g) for i, g in enumerate(golds) if g is not None]
    assert len(recs) == len(kept)
    for rec, (i, gold) in zip(recs, kept):
        assert rec["problem"] == rows[i][q_col]
        assert rec["answer"] == gold
        assert rec["id"] == f"{key}:{i}"
        assert answer_reward(f"Done. \\boxed{{{gold}}}", gold) == 1.0
        assert answer_reward("Done. \\boxed{123456789}", gold) == 0.0


@pytest.mark.skipif(not _driver.HAVE_MATH_VERIFY, reason="needs math-verify")
def test_minerva_scientific_notation_matches_latex_forms(fake_hub):
    gold = load_problems("minerva", EVAL_SETS, verbose=False)[1]["answer"]
    assert answer_reward("\\boxed{4.5 \\cdot 10^{33}}", gold) == 1.0
    assert answer_reward("\\boxed{4.50\\times10^{33}}", gold) == 1.0
    assert answer_reward("\\boxed{4.5 \\times 10^{32}}", gold) == 0.0


@pytest.mark.parametrize("key", NEW_SETS)
def test_n_eval_subset_is_deterministic(fake_hub, key):
    a = load_problems(key, EVAL_SETS, limit=1, verbose=False)
    b = load_problems(key, EVAL_SETS, limit=1, verbose=False)
    assert len(a) == 1 and a == b


def test_main_loads_datasets_only_in_prepare_data():
    # `main()` loads eval and train sets once per rank, inside `prepare_data()`
    # (#189). A merge resolution once kept a second, pre-#189 copy in `main()`.
    tree = ast.parse(Path(_driver.__file__).read_text())
    main = next(
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main"
    )
    prepare = next(
        n
        for n in ast.walk(main)
        if isinstance(n, ast.FunctionDef) and n.name == "prepare_data"
    )

    def calls(node):
        return [
            n
            for n in ast.walk(node)
            if isinstance(n, ast.Call)
            and isinstance(n.func, ast.Name)
            and n.func.id == "load_problems"
        ]

    assert len(calls(prepare)) == 2  # eval sets, train set
    assert len(calls(main)) == len(calls(prepare))


@pytest.mark.skipif(
    not os.environ.get("KV_NET_TESTS"), reason="network test; set KV_NET_TESTS=1"
)
@pytest.mark.parametrize("key", NEW_SETS)
def test_real_rows(key):
    recs = load_problems(key, EVAL_SETS, limit=3, verbose=False)
    assert len(recs) == 3
    for rec in recs:
        print(f"{rec['id']}: gold={rec['answer']!r} problem={rec['problem'][:60]!r}")
        assert rec["problem"].strip() and rec["answer"].strip()
        assert answer_reward(f"\\boxed{{{rec['answer']}}}", rec["answer"]) == 1.0
        assert answer_reward("\\boxed{123456789}", rec["answer"]) == 0.0
