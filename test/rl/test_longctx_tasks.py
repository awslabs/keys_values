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
RULER QA and LongReason tasks of `examples/rl/grpo_longctx.py`
(`keys_values/rl/longctx_tasks.py`): rewards, the LongReason split, RULER
generation with a fake tokenizer, and driver argument handling. No network,
except the tests marked `net` (run with KV_NET_TESTS=1).
"""

import hashlib
import importlib.util
import os
import random
import sys
from pathlib import Path

import pytest
import torch

from keys_values.evaluation.metrics import string_match_all, string_match_part
from keys_values.rl.longctx_tasks import (
    LONGREASON_EVAL_PERCENT,
    LONGRLVR_SKIP_CHARS_PER_TOKEN,
    RULER_QA_TOKENS_TO_GENERATE,
    f_beta,
    generate_ruler_qa,
    is_overlong,
    longreason_reward,
    longreason_split,
    longrlvr_scores,
    parse_choice,
    parse_longrlvr,
    qa_em_f1,
    read_hotpotqa_rows,
    read_squad_rows,
    ruler_qa_reward,
    select_longrlvr,
    split_longreason,
)


def count_words(s: str) -> int:
    return len(s.split())


# --------------------------------------------------------------- rewards ---


def test_ruler_qa_reward():
    assert ruler_qa_reward("Paris", ["Paris"]) == 1.0
    assert ruler_qa_reward("It is in France.", ["Paris", "France"]) == 1.0
    assert ruler_qa_reward("the city of PARIS", ["paris"]) == 1.0
    assert ruler_qa_reward("London", ["Paris", "France"]) == 0.0
    assert ruler_qa_reward("<think>Denver</think>Paris", ["Denver"]) == 0.0
    assert ruler_qa_reward("<think>Denver</think>Paris", ["Paris"]) == 1.0
    assert ruler_qa_reward("<think>maybe Paris", ["Paris"]) == 0.0
    assert ruler_qa_reward("\x00Paris\n", ["Paris"]) == 1.0


def test_string_match_part_vs_all():
    refs = ["Paris", "Lyon"]
    assert string_match_part("Paris", refs) == 1.0
    assert string_match_all("Paris", refs) == 0.5
    with pytest.raises(ValueError):
        string_match_part("x", [])


def test_qa_em_f1():
    em, f1 = qa_em_f1("Paris", ["Paris", "the city of Paris"])
    assert em == 1.0 and f1 == 1.0
    em, f1 = qa_em_f1("London", ["Paris"])
    assert em == 0.0 and f1 == 0.0


@pytest.mark.parametrize(
    "text, expected",
    [
        ("The answer is C", "C"),
        ("Step 1 ... Step 2 ...\nThe answer is (C).", "C"),
        ("Answer: (C)", "C"),
        ("\\boxed{C}", "C"),
        ("The answer is $\\boxed{D}$", "D"),
        ("the answer is c", "C"),
        ("the answer is (b) because", "B"),
        ("The answer is B. Explanation follows: option A is wrong.", "B"),
        ("The answer is A ... wait, the answer is D", "D"),
        ("The answer is: **E**", "E"),
        ("C", "C"),
        ("(c)", "C"),
        ("the answer is a bit unclear", None),
        ("The answer is Daniel", None),
        ("no idea", None),
        ("<think>The answer is A</think>The answer is B", "B"),
        ("<think>The answer is A", None),
    ],
)
def test_parse_choice(text, expected):
    assert parse_choice(text) == expected


def test_longreason_reward():
    assert longreason_reward("so the answer is b.", "B") == 1.0
    assert longreason_reward("The answer is C", "B") == 0.0
    assert longreason_reward("I cannot tell", "B") == 0.0


def test_is_overlong():
    pad, eos = 0, 9
    assert is_overlong(torch.tensor([5, 6, 7]), pad, 3, eos)
    assert not is_overlong(torch.tensor([5, 6, 9]), pad, 3, eos)
    assert not is_overlong(torch.tensor([5, 9, 0]), pad, 3, eos)


# ------------------------------------------------------ LongReason split ---


def test_longreason_split_known_ids():
    # Rows 0 and 1 of the real dataset (verified against the HF parquet).
    assert longreason_split("df9bc782ccabb8e34162564b9303d051") == "eval"
    assert longreason_split("57f49f1cde44fdc4249abb24b0c58ed3") == "train"


def test_longreason_split_deterministic_and_leakage_free():
    ids = [hashlib.md5(str(i).encode()).hexdigest() for i in range(1000)]
    shuffled = list(ids)
    random.Random(0).shuffle(shuffled)
    per_length = {
        "8k": [{"id": i, "max_length": "8k"} for i in ids],
        "16k": [{"id": i, "max_length": "16k"} for i in shuffled],
    }
    splits = {L: split_longreason(recs) for L, recs in per_length.items()}
    assert splits["8k"] == split_longreason(per_length["8k"])
    train = {L: {r["id"] for r in s[0]} for L, s in splits.items()}
    held = {L: {r["id"] for r in s[1]} for L, s in splits.items()}
    assert train["8k"] == train["16k"] and held["8k"] == held["16k"]
    assert not train["8k"] & held["8k"]
    assert train["8k"] | held["8k"] == set(ids)
    frac = len(held["8k"]) / len(ids)
    assert abs(frac - LONGREASON_EVAL_PERCENT / 100) <= 0.05
    # source order is kept
    assert [r["id"] for r in splits["16k"][1]] == [
        i for i in shuffled if i in held["16k"]
    ]


# ---------------------------------------------------- RULER QA generation ---


def _para(tag: str, n_words: int) -> str:
    return " ".join([tag] + [f"w{tag}x{j}" for j in range(n_words - 1)])


def _squad_rows(n_words=lambda t, p: 50):
    rows = []
    for t in range(3):
        for p in range(40):
            ctx = _para(f"T{t}P{p}", n_words(t, p))
            answerable = t < 2
            rows.append(
                {
                    "id": f"q{t}_{p}",
                    "title": f"title{t}",
                    "context": ctx,
                    "question": f"What is marker T{t}P{p}?",
                    "answers": (
                        {"text": [f"T{t}P{p}", f"marker T{t}P{p}"]}
                        if answerable
                        else {"text": []}
                    ),
                }
            )
    return rows


def _hotpot_rows(n_rows=30):
    rows = []
    for r in range(n_rows):
        titles = [f"H{r}D{d}" for d in range(10)]
        rows.append(
            {
                "id": f"h{r}",
                "question": f"Hotpot question {r}?",
                "answer": f"ans{r}",
                "supporting_facts": {"title": [titles[3], titles[7], titles[3]]},
                "context": {
                    "title": titles,
                    "sentences": [
                        [_para(t, 20), " " + _para(t + "s", 25)] for t in titles
                    ],
                },
            }
        )
    return rows


def _gen(source, split="eval", max_tokens=4096, n=5, task="ruler_qa1"):
    return generate_ruler_qa(
        source,
        task=task,
        split=split,
        max_tokens=max_tokens,
        count_tokens=count_words,
        n=n,
    )


def test_ruler_squad_length_and_gold():
    source = read_squad_rows(_squad_rows())
    assert len(source.docs) == 120  # all paragraphs, incl. unanswerable title
    assert len(source.qas) == 80
    recs = _gen(source)
    for rec, qa in zip(recs, source.qas):
        assert rec["length"] == count_words(rec["input"]) + RULER_QA_TOKENS_TO_GENERATE
        assert 4096 - 2 * (50 + 3) < rec["length"] <= 4096
        gold = source.docs[qa["context"][0]]
        assert len(rec["gold_positions"]) == 1
        (pos,) = rec["gold_positions"]
        assert f"Document {pos}:\n{gold}" in rec["input"]
        assert rec["input"].count(gold) == 1
        # RULER priority: every same-article paragraph is used first
        assert rec["num_docs"] - 1 >= len(qa["more_context"])
        for i in qa["more_context"]:
            assert source.docs[i] in rec["input"]
        assert rec["outputs"] == qa["outputs"]
        assert rec["input"].startswith(
            "Answer the question based on the given documents."
        )
        assert rec["input"].endswith(f"Question: {qa['query']} Answer:")


def test_ruler_hotpot_gold():
    source = read_hotpotqa_rows(_hotpot_rows())
    assert len(source.docs) == 300
    recs = _gen(source, task="ruler_qa2", max_tokens=3000)
    for rec, row in zip(recs, _hotpot_rows()):
        assert len(rec["gold_positions"]) == 2
        assert rec["outputs"] == [row["answer"]]
        assert rec["length"] <= 3000
        for t in (row["context"]["title"][3], row["context"]["title"][7]):
            assert f"{t}\n{_para(t, 20)} {_para(t + 's', 25)}" in rec["input"]
        for pos in rec["gold_positions"]:
            assert f"Document {pos}:\nH" in rec["input"]


def test_ruler_deterministic_and_prefix():
    source = read_squad_rows(_squad_rows())
    a = _gen(source, split="train", n=5)
    assert a == _gen(source, split="train", n=5)
    assert _gen(source, split="train", n=3) == a[:3]


def test_ruler_variable_doc_lengths():
    rnd = random.Random(1)
    lengths = {(t, p): rnd.randint(30, 70) for t in range(3) for p in range(40)}
    source = read_squad_rows(_squad_rows(lambda t, p: lengths[(t, p)]))
    recs = _gen(source, n=20, max_tokens=3000)
    for rec in recs:
        # within about one (longest) document of the target
        assert 3000 - 2 * (70 + 3) < rec["length"] <= 3000


def test_ruler_gold_position_varies():
    # RULER's fixed-seed shuffle would put the gold paragraph at the same
    # position in every sample; the per-example RNG must not.
    source = read_squad_rows(_squad_rows())
    recs = _gen(source, n=20, max_tokens=2000)
    assert len({tuple(r["gold_positions"]) for r in recs}) > 1


def test_ruler_too_small_raises():
    source = read_squad_rows(_squad_rows())
    with pytest.raises(ValueError):
        _gen(source, max_tokens=300)  # 10 docs of 50 words do not fit
    hotpot = read_hotpotqa_rows(_hotpot_rows())
    with pytest.raises(ValueError):
        # the 10 own paragraphs (~480 words) do not fit
        _gen(hotpot, task="ruler_qa2", max_tokens=400)


def test_ruler_small_pool_repeats_docs():
    # RULER's branch for num_docs >= len(DOCS): the pool is repeated.
    source = read_squad_rows(_squad_rows())
    (rec,) = _gen(source, n=1, max_tokens=10_000)
    assert rec["num_docs"] > len(source.docs)
    assert 10_000 - 2 * (50 + 3) < rec["length"] <= 10_000
    assert len(rec["gold_positions"]) >= 1


def test_ruler_split_order():
    source = read_squad_rows(_squad_rows())
    ev = _gen(source, split="eval", n=10, max_tokens=2000)
    tr = _gen(source, split="train", n=10, max_tokens=2000)
    assert [r["id"] for r in ev] == [q["id"] for q in source.qas[:10]]
    assert [r["id"] for r in tr] != [q["id"] for q in source.qas[:10]]
    assert all(r["split"] == "train" for r in tr)


# -------------------------------------------------------------- LongRLVR ---


@pytest.mark.parametrize(
    "text, chunks, answer",
    [
        (
            "<think>see <CHUNK_9></think><useful_chunks><CHUNK_2> <CHUNK_5>"
            "</useful_chunks>\n<answer> In the pocket. </answer>",
            {2, 5},
            "In the pocket.",
        ),
        # Thinking block not closed (budget exhausted): nothing is read
        ("<think>the answer is <answer>x</answer>", None, None),
        # Last occurrence of each tag wins; chunk ids without brackets count
        (
            "<useful_chunks>CHUNK_1</useful_chunks><answer>a</answer>"
            "<useful_chunks>chunk_3, CHUNK_4</useful_chunks><answer>b</answer>",
            {3, 4},
            "b",
        ),
        # Tags present but empty: no chunks cited, no answer
        ("<useful_chunks></useful_chunks><answer>  </answer>", set(), None),
        # Tag not closed
        ("<useful_chunks><CHUNK_1><answer>a", None, None),
        ("plain text", None, None),
    ],
)
def test_parse_longrlvr(text, chunks, answer):
    assert parse_longrlvr(text) == (chunks, answer)


def test_f_beta():
    assert f_beta({1, 2}, {1, 2}) == 1.0
    assert f_beta(set(), {1}) == 0.0
    assert f_beta({3}, {1, 2}) == 0.0
    # precision 1/2, recall 1/1, beta 2: 5 * 0.5 / (4 * 0.5 + 1)
    assert f_beta({1, 9}, {1}) == pytest.approx(5 * 0.5 / 3)
    # precision 1, recall 1/2: recall weighs more, so this scores lower
    assert f_beta({1}, {1, 2}) == pytest.approx(5 * 0.5 / (4 + 0.5))
    assert f_beta({1}, {1, 2}) < f_beta({1, 9}, {1})
    assert f_beta({1}, {1, 2}, beta=1.0) == pytest.approx(2 / 3)


def test_longrlvr_scores():
    rec = {"answer": "In the bell frame pocket", "ref_chunks": [41, 42]}
    full = (
        "</think><useful_chunks><CHUNK_41> <CHUNK_42></useful_chunks>"
        "<answer>In the bell frame pocket</answer>"
    )
    s = longrlvr_scores("<think>" + full, rec)
    assert s == {"reward": 2.0, "answer_f1": 1.0, "chunk_f": 1.0, "parsed": 1.0}
    # Right chunks, wrong answer: only the unconditional grounding term
    s = longrlvr_scores(
        "<useful_chunks><CHUNK_41><CHUNK_42></useful_chunks><answer>zzz</answer>",
        rec,
    )
    assert s["answer_f1"] == 0.0 and s["chunk_f"] == 1.0
    assert s["reward"] == pytest.approx(0.1)
    # Right answer, no chunks cited: the answer reward alone
    s = longrlvr_scores("<answer>in the bell frame pocket.</answer>", rec)
    assert s["answer_f1"] == 1.0 and s["chunk_f"] == 0.0 and s["parsed"] == 0.0
    assert s["reward"] == pytest.approx(1.0)
    # Partial answer and partial chunks: r_ans + eta F + (1 - eta) r_ans F
    s = longrlvr_scores(
        "<useful_chunks><CHUNK_41></useful_chunks><answer>the bell</answer>", rec
    )
    f = f_beta({41}, {41, 42})
    assert 0 < s["answer_f1"] < 1 and s["chunk_f"] == pytest.approx(f)
    assert s["reward"] == pytest.approx(
        s["answer_f1"] + 0.1 * f + 0.9 * s["answer_f1"] * f
    )
    # Unterminated thinking: nothing
    assert longrlvr_scores("<think>" + full.replace("</think>", ""), rec)["reward"] == 0


def _longrlvr_row(question: str, num_words: int) -> dict:
    return {
        "prompt": [{"role": "user", "content": " ".join(["w"] * num_words)}],
        "reward_model": {"ground_truth": "answer to " + question, "style": "rule"},
        "extra_info": {"question": question, "ref_chunks": [1, 2]},
    }


def test_select_longrlvr():
    rows = [
        ("r0", _longrlvr_row("q0", 5)),
        ("r1", _longrlvr_row("q1", 12)),  # too long (12 > 10 tokens)
        ("r2", _longrlvr_row("q0", 5)),  # question seen before
        ("r3", _longrlvr_row("q2", 5)),  # excluded (an eval question)
        ("r4", _longrlvr_row("q3", 10)),
        ("r5", _longrlvr_row("q4", 5)),  # not needed: n reached
    ]
    counted = []

    def count(s):
        counted.append(s)
        return count_words(s)

    recs = select_longrlvr(
        iter(rows), count, max_tokens=10, n=2, exclude_questions=["q2"]
    )
    assert [r["id"] for r in recs] == ["r0", "r4"]
    assert recs[0] == {
        "id": "r0",
        "input": "w w w w w",
        "answer": "answer to q0",
        "ref_chunks": [1, 2],
        "question": "q0",
    }
    # Only the two selected prompts and the too long one were tokenized
    assert len(counted) == 3
    # A prompt with more than LONGRLVR_SKIP_CHARS_PER_TOKEN characters per
    # token of budget is skipped without tokenizing
    counted.clear()
    long_row = _longrlvr_row("q9", 1)
    long_row["prompt"][0]["content"] = "x" * (LONGRLVR_SKIP_CHARS_PER_TOKEN * 10 + 1)
    assert select_longrlvr([("r", long_row)], count, max_tokens=10, n=1) == []
    assert counted == []


# ---------------------------------------------------------------- driver ---


def _load_driver():
    # `examples/` is not a package, so load the driver by file path.
    path = Path(__file__).resolve().parents[2] / "examples" / "rl" / "grpo_longctx.py"
    spec = importlib.util.spec_from_file_location("grpo_longctx_driver", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    "argv, code",
    [
        (["--help"], 0),
        (["--task", "longreason", "--max-length", "256k"], 2),
        (["--max-length", "32k"], 2),
        (["--task", "ruler_qa1", "--max-new-tokens", "0", "--device", "cpu"], 2),
        (["--task", "longrlvr", "--no-think", "--think-prefix"], 2),
        (["--task", "longrlvr", "--eval-samples", "4"], 2),
        (["--task", "longrlvr", "--eval-samples", "0", "--eval-temperature", "0.6"], 2),
        (["--task", "longrlvr", "--checkpoint-every", "-1"], 2),
        (["--task", "longrlvr", "--save-weights-every", "-1"], 2),
    ],
)
def test_driver_args(monkeypatch, argv, code):
    driver = _load_driver()
    monkeypatch.setattr(sys, "argv", ["grpo_longctx.py"] + argv)
    with pytest.raises(SystemExit) as exc:
        driver.main()
    assert exc.value.code == code


def test_driver_truncate_prompt():
    driver = _load_driver()
    ids = torch.arange(100)
    out = driver.truncate_prompt(ids, 40)
    assert out.tolist() == list(range(10)) + list(range(70, 100))
    assert driver.truncate_prompt(ids, 0) is ids


# --------------------------------------------------- network (opt-in) ---

net = pytest.mark.skipif(
    os.environ.get("KV_NET_TESTS") != "1",
    reason="downloads datasets; set KV_NET_TESTS=1",
)


def _qwen_count():
    from tokenizers import Tokenizer

    tok = Tokenizer.from_pretrained("Qwen/Qwen3-1.7B")
    return lambda s: len(tok.encode(s).ids)


def _show(rec, head=300, tail=300):
    text = rec["input"]
    print(f"--- input ({len(text)} chars), head:\n{text[:head]}")
    print(f"--- tail:\n{text[-tail:]}")


def _net_ruler(task):
    from keys_values.rl.longctx_tasks import load_ruler_qa, load_ruler_qa_source

    count = _qwen_count()
    recs = {}
    for split in ("eval", "train"):
        recs[split] = load_ruler_qa(task, split, "16k", count, 3)
        for r in recs[split]:
            print(
                f"{task} {split} id={r['id']} length={r['length']} "
                f"num_docs={r['num_docs']} gold_positions={r['gold_positions']} "
                f"outputs={r['outputs']}"
            )
            assert 16384 - 2000 < r["length"] <= 16384
            assert r["length"] == count(r["input"]) + RULER_QA_TOKENS_TO_GENERATE
    _show(recs["eval"][0])
    assert not {r["id"] for r in recs["eval"]} & {r["id"] for r in recs["train"]}
    # gold paragraph text is in the input
    src = load_ruler_qa_source(task, "eval")
    by_id = {q["id"]: q for q in src.qas}
    for r in recs["eval"]:
        for i in by_id[r["id"]]["gold"]:
            assert src.docs[i] in r["input"]


@net
def test_net_ruler_qa1():
    _net_ruler("ruler_qa1")


@net
def test_net_ruler_qa2():
    _net_ruler("ruler_qa2")


@net
def test_net_longreason():
    from keys_values.rl.longctx_tasks import load_longreason

    count = _qwen_count()
    recs = load_longreason("16k")
    assert len(recs) == 794
    assert len({r["id"] for r in recs}) == 794
    train, held = split_longreason(recs)
    print(f"longreason 16k: {len(train)} train / {len(held)} eval")
    assert (len(train), len(held)) == (649, 145)
    assert {r["answer"] for r in recs} <= set("ABCDE")
    for r in held[:3]:
        print(
            f"longreason eval id={r['id']} tokens={count(r['input'])} gold={r['answer']}"
        )
    _show(held[0], head=200, tail=400)
