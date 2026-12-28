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
Long-context RL tasks with verifiable rewards: RULER QA, LongReason and
LongRLVR.

Used by `examples/rl/grpo_longctx.py`.

**RULER QA** (Hsieh et al. 2024, https://github.com/NVIDIA/RULER, commit
c3f5e3b4f87f97e048793bb510a3a6b19a46bf3a, the one pinned by
`keys_values.data.load_ruler_dev_eval.RULER_COMMIT`). `qa_1` is SQuAD-based, `qa_2` HotpotQA-based: the
gold paragraph(s) of a question are hidden among distractor paragraphs, up to
a target token length. The generation ports `read_squad`, `read_hotpotqa`,
`generate_input_output` and `generate_samples` of
`scripts/data/synthetic/qa.py`; the template, answer prefix and generation
budget are `TASKS['qa']` of `scripts/data/synthetic/constants.py`; the
reward is `string_match_part` of `scripts/eval/synthetic/constants.py` after
`postprocess_pred` of `scripts/eval/evaluate.py`. RULER reads only the dev
sets; here, training examples come from the HF `train` splits (questions AND
distractor pool) and eval examples from `validation`, so the two never share
a question. For qa_1 they also share no paragraph (SQuAD's splits use
disjoint articles). For qa_2 paragraphs do overlap: HotpotQA's splits draw on
the same Wikipedia, and 62% of validation paragraphs are in the train pool
(89% of validation questions have at least one gold paragraph there, 57%
both). Sources: `rajpurkar/squad_v2` (config
`squad_v2`, SQuAD 2.0 as in RULER, unanswerable questions dropped) and
`hotpotqa/hotpot_qa` (config `distractor`).

Deliberate deviations: RULER shuffles every sample's documents with a
fresh `random.Random(42)`, so at a fixed document count the gold paragraph
sits at the same position in every sample (a shortcut an RL policy can
learn). Here each example has its own RNG, seeded from (seed, task, split,
length, question id), for both the distractor sampling and the shuffle. And
after RULER's per-sample "drop 10 documents until it fits", documents are
added back (10, then 1 at a time) while the sample fits, so each sample ends
within about one paragraph of the target length.

**LongReason** (arXiv 2501.15089, HF `lz1bytedance/LongReason` at revision
:const:`LONGREASON_REVISION`): multiple-choice reasoning questions whose
context is expanded to 8k..128k tokens. One split per length, 794 rows each,
same `example_idx` set in every split. There is no training split: questions
are assigned to train/eval by `sha256(example_idx) % 100 <
LONGREASON_EVAL_PERCENT`, so every length of a question lands on the same
side (145 eval / 649 train). The `prompt` field is used verbatim; the
`analysis` field (gold CoT, contains the answer) is never read. The reward
follows the paper's extraction: the option letter after "the answer is".

**LongRLVR** (arXiv 2603.02146, HF :const:`LONGRLVR_REPO` at
:const:`LONGRLVR_REVISION`): questions on documents of up to 64k tokens,
split into ``<CHUNK_i>`` blocks, with the reference answer and the chunks
that support it. Prompts are used verbatim (one user message in VeRL
format). The reward is the paper's: answer reward plus F_beta of the cited
chunks (Eq. 7 and 8). The answer reward here is the unigram F1 against the
reference answer, a rule-based stand-in for a judge model.
"""

from __future__ import annotations

import hashlib
import os
import random
import re
from pathlib import Path
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, Iterator, List, Optional, Set, Tuple

import torch

from keys_values.data.load_ruler_dev_eval import MAX_LENGTH_TO_NUM_TOKENS
from keys_values.evaluation.metrics import (
    rouge_n_f1,
    string_match_part,
    sub_exact_match,
)

TASKS = ("ruler_qa1", "ruler_qa2", "longreason", "longrlvr")
LENGTHS = ("8k", "16k", "24k", "32k", "64k", "128k")
# "24k" (LongRLVR only: RULER and LongReason have no such length)
LONGRLVR_EXTRA_LENGTHS = {"24k": 24576}

# Qwen3 chat template with an empty thinking block (non-thinking mode).
NO_THINK_SUFFIX = "<think>\n\n</think>\n\n"
# Qwen3 "*-Thinking-2507" checkpoints: their chat template ends the generation
# prompt with an opened thinking block, so the completion starts inside it
# (and contains `</think>` without `<think>`).
THINK_PREFIX = "<think>\n"

# RULER `scripts/data/synthetic/constants.py`, TASKS['qa'] (verbatim).
RULER_QA_TEMPLATE = (
    "Answer the question based on the given documents. Only give me the "
    "answer and do not output any other words.\n\nThe following are given "
    "documents.\n\n{context}\n\nAnswer the question based on the given "
    "documents. Only give me the answer and do not output any other words."
    "\n\nQuestion: {query}"
)
RULER_QA_ANSWER_PREFIX = " Answer:"
RULER_QA_TOKENS_TO_GENERATE = 32
# RULER `scripts/data/synthetic/qa.py`.
RULER_DOCUMENT_PROMPT = "Document {i}:\n{document}"
RULER_QA_INCREMENTAL = 10
RULER_QA_SEED = 42

RULER_QA_SOURCES = {
    "ruler_qa1": ("rajpurkar/squad_v2", "squad_v2"),
    "ruler_qa2": ("hotpotqa/hotpot_qa", "distractor"),
}
RULER_QA_HF_SPLIT = {"train": "train", "eval": "validation"}

LONGREASON_REPO = "lz1bytedance/LongReason"
LONGREASON_REVISION = "2b080b67248d3faa575a143c2d300e6fa1bb21c9"
LONGREASON_EVAL_PERCENT = 20

DEFAULT_MAX_NEW_TOKENS = {
    "ruler_qa1": 32,
    "ruler_qa2": 32,
    "longreason": 1024,
    "longrlvr": 4096,
}


# --------------------------------------------------------------- rewards ---


def strip_think(text: str) -> str:
    """Qwen3 thinking models wrap CoT in <think>...</think>; the answer is
    read from the text after the LAST close tag. An unterminated think block
    (budget exhausted mid-thought) yields no answer, which is the intended
    reward of 0. Same semantics as `examples/rl/grpo_rlvr.py::strip_think`."""
    if "<think>" in text and "</think>" not in text:
        return ""
    return text.rsplit("</think>", 1)[-1]


def ruler_postprocess(pred: str) -> str:
    """RULER `scripts/eval/evaluate.py::postprocess_pred`: strip, replace
    control characters by newlines, strip again."""
    pred = pred.strip()
    return re.sub(r"[\x00-\x1f]", "\n", pred).strip()


def ruler_qa_reward(text: str, refs: List[str]) -> float:
    """RULER's QA metric for one completion: 1.0 iff any reference is
    contained in the (think-stripped, post-processed) answer, ignoring case."""
    return string_match_part(ruler_postprocess(strip_think(text)), list(refs))


def qa_em_f1(text: str, refs: List[str]) -> Tuple[float, float]:
    """HELMET's metrics for logging: max substring exact match and max
    unigram F1 over the references."""
    pred = ruler_postprocess(strip_think(text))
    em = float(any(sub_exact_match(pred, r) for r in refs))
    f1 = max((rouge_n_f1(pred, r, n=1) for r in refs), default=0.0)
    return em, f1


_LETTER_PREFIX = re.compile(
    r"^(?:[\s:*(\[{$]|\\boxed\{|\\text\{|\\textbf\{|\\mathrm\{|option\s+)*",
    re.IGNORECASE,
)


def _letter_at(tail: str) -> Optional[str]:
    """Option letter at the start of `tail`, after markup such as ``:``,
    ``**``, ``(``, ``$\\boxed{``. Uppercase A-E must not be followed by a
    letter; lowercase a-e must be followed by the end of the text or one of
    ``.)]},;:!*`` (so "a bit" is not read as option A)."""
    tail = tail[_LETTER_PREFIX.match(tail).end() :]
    if not tail:
        return None
    c, rest = tail[0], tail[1:]
    if c in "ABCDE":
        return c if not (rest and rest[0].isalpha()) else None
    if c in "abcde":
        if not rest.strip() or rest[0] in ".)]},;:!*":
            return c.upper()
    return None


_ANSWER_IS = re.compile(r"the answer is", re.IGNORECASE)
_BOXED = re.compile(r"\\boxed\{\s*(?:\\text\{\s*)?\(?([A-Ea-e])\)?\s*\}?\s*\}")
_ANSWER_COLON = re.compile(r"answer\s*:", re.IGNORECASE)
_BARE = re.compile(r"^[(\[]?([A-Ea-e])[)\]]?\.?$")


def parse_choice(text: str) -> Optional[str]:
    """Option letter (A-E) chosen by a LongReason completion, or None.

    The paper (arXiv 2501.15089) reads "the first character following the
    phrase 'the answer is'"; the prompt asks for it on the last line, so the
    LAST occurrence that yields a letter wins (models restate or correct
    themselves). Fallbacks, in order: the last ``\\boxed{X}``, the last
    ``answer: X``, and a completion that is only a letter (``C``, ``(c)``).
    Thinking (``<think>...</think>``) is stripped first.
    """
    text = strip_think(text)
    for m in reversed(list(_ANSWER_IS.finditer(text))):
        letter = _letter_at(text[m.end() :])
        if letter is not None:
            return letter
    boxed = _BOXED.findall(text)
    if boxed:
        return boxed[-1].upper()
    for m in reversed(list(_ANSWER_COLON.finditer(text))):
        letter = _letter_at(text[m.end() :])
        if letter is not None:
            return letter
    m = _BARE.match(text.strip())
    return m.group(1).upper() if m else None


def longreason_reward(text: str, gold: str) -> float:
    """1.0 iff the parsed option letter equals the gold letter."""
    return 1.0 if parse_choice(text) == gold.strip().upper() else 0.0


def is_overlong(
    row: torch.Tensor, pad_id: int, max_new_tokens: int, eos_id: int | None = None
) -> bool:
    """True iff a completion row used the full ``max_new_tokens`` budget
    without stopping: no padding (padding only follows an early stop) and the
    last token is not EOS (a sequence may legitimately emit EOS exactly at
    the cutoff; the stop token is kept in the row). Copy of
    `examples/rl/grpo_rlvr.py::is_overlong`."""
    if int((row != pad_id).sum().item()) != max_new_tokens:
        return False
    return eos_id is None or int(row[-1].item()) != eos_id


def overlong_reward(reward: float, overlong: bool, penalty: float) -> float:
    """Subtract ``penalty`` from the verifier reward of a truncated rollout
    (``penalty > 0`` only). Copy of
    `examples/rl/grpo_rlvr.py::overlong_reward`."""
    if overlong and penalty > 0:
        return reward - penalty
    return reward


# ------------------------------------------------------ LongReason split ---


def longreason_split(example_idx: str) -> str:
    """Deterministic train/eval assignment of a LongReason question."""
    h = int(hashlib.sha256(example_idx.encode()).hexdigest(), 16)
    return "eval" if h % 100 < LONGREASON_EVAL_PERCENT else "train"


def split_longreason(records: Iterable[dict]) -> Tuple[List[dict], List[dict]]:
    """(train, eval) lists of LongReason records, source order kept."""
    train, held_out = [], []
    for rec in records:
        (held_out if longreason_split(rec["id"]) == "eval" else train).append(rec)
    return train, held_out


def load_longreason(max_length: str) -> List[dict]:
    """All 794 LongReason rows of one length split, in source order.

    Uses the parquet builder: ``load_dataset(LONGREASON_REPO,
    data_files=...)`` raises ``ExpectedMoreSplitsError`` because the dataset
    card lists all splits.
    """
    if max_length not in LENGTHS:
        raise ValueError(f"max_length must be one of {LENGTHS}, got {max_length}")
    from datasets import load_dataset

    path = (
        f"hf://datasets/{LONGREASON_REPO}@{LONGREASON_REVISION}"
        f"/data/{max_length}-*.parquet"
    )
    ds = load_dataset("parquet", data_files={max_length: path}, split=max_length)
    ds = ds.select_columns(["example_idx", "prompt", "answer"])
    return [
        {
            "id": row["example_idx"],
            "input": row["prompt"],
            "answer": row["answer"],
            "split": longreason_split(row["example_idx"]),
            "max_length": max_length,
        }
        for row in ds
    ]


# ---------------------------------------------------- RULER QA generation ---


@dataclass
class QASource:
    """Questions and document pool of one source split (RULER's QAS, DOCS)."""

    qas: List[dict]
    docs: List[str]


def read_squad_rows(rows: Iterable[dict]) -> QASource:
    """Port of RULER `qa.py::read_squad` for HF `rajpurkar/squad_v2` rows.

    The pool is every paragraph (also those with only unanswerable
    questions), sorted; articles are grouped by `title`. Each answerable
    question (non-empty `answers.text`, RULER's `not is_impossible`) keeps
    its paragraph as `context` and the other paragraphs of its article as
    `more_context`, in source order.
    """
    rows = list(rows)
    # title -> its paragraphs in first-appearance order (dict as ordered set)
    articles: Dict[str, Dict[str, None]] = {}
    for row in rows:
        articles.setdefault(row["title"], {})[row["context"]] = None
    docs = sorted({row["context"] for row in rows})
    doc_idx = {c: i for i, c in enumerate(docs)}
    article_idx = {t: [doc_idx[c] for c in ps] for t, ps in articles.items()}
    qas = []
    for row in rows:
        answers = list(row["answers"]["text"])
        if not answers:
            continue
        own = doc_idx[row["context"]]
        qas.append(
            {
                "id": row["id"],
                "query": row["question"],
                "outputs": answers,
                "context": [own],
                "more_context": [i for i in article_idx[row["title"]] if i != own],
                "gold": [own],
            }
        )
    return QASource(qas=qas, docs=docs)


def _hotpot_docs(row: dict) -> List[Tuple[str, str]]:
    ctx = row["context"]
    return [
        (t, f"{t}\n{''.join(sents)}")
        for t, sents in zip(ctx["title"], ctx["sentences"])
    ]


def read_hotpotqa_rows(rows: Iterable[dict]) -> QASource:
    """Port of RULER `qa.py::read_hotpotqa` for HF `hotpotqa/hotpot_qa`
    (`distractor`) rows: each document is ``f"{title}\\n{''.join(sentences)}"``,
    the pool is all documents sorted, and every question keeps its 10 context
    paragraphs (2 gold + 8 distractors) as `context`. `gold` are the
    paragraphs whose title is in `supporting_facts.title`."""
    rows = list(rows)
    docs = sorted({d for row in rows for _, d in _hotpot_docs(row)})
    doc_idx = {c: i for i, c in enumerate(docs)}
    qas = []
    for row in rows:
        pairs = _hotpot_docs(row)
        sf_titles = set(row["supporting_facts"]["title"])
        qas.append(
            {
                "id": row["id"],
                "query": row["question"],
                "outputs": [row["answer"]],
                "context": [doc_idx[d] for _, d in pairs],
                "gold": sorted({doc_idx[d] for t, d in pairs if t in sf_titles}),
            }
        )
    return QASource(qas=qas, docs=docs)


def build_ruler_qa_input(
    qa: dict, docs: List[str], num_docs: int, rng: random.Random
) -> Tuple[str, List[int]]:
    """Port of RULER `qa.py::generate_input_output` (with a per-example
    `rng` for sampling and shuffle instead of RULER's global / fixed-seed
    RNGs). Returns the prompt text (template + answer prefix) and the 1-based
    document numbers of the gold paragraphs."""
    curr = list(qa["context"])
    more = list(qa.get("more_context", []))
    if num_docs < len(docs):
        if num_docs - len(curr) > len(more):
            k = num_docs - len(curr) - len(more)
            excluded = set(curr) | set(more)
            if len(docs) - len(excluded) < k:
                raise ValueError(
                    f"pool of {len(docs)} documents too small for {num_docs}"
                )
            # Rejection sampling instead of RULER's O(len(docs)) list of
            # candidates (deterministic for a given rng).
            chosen: set = set()
            extra: List[int] = []
            while len(extra) < k:
                i = rng.randrange(len(docs))
                if i in excluded or i in chosen:
                    continue
                chosen.add(i)
                extra.append(i)
            idx = curr + more + extra
        else:
            idx = curr + rng.sample(more, num_docs - len(curr))
    else:
        repeats = (num_docs + len(docs) - 1) // len(docs)
        idx = (list(range(len(docs))) * repeats)[:num_docs]
    rng.shuffle(idx)
    context = "\n\n".join(
        RULER_DOCUMENT_PROMPT.format(i=j + 1, document=docs[i])
        for j, i in enumerate(idx)
    )
    text = (
        RULER_QA_TEMPLATE.format(context=context, query=qa["query"])
        + RULER_QA_ANSWER_PREFIX
    )
    gold = set(qa.get("gold", qa["context"]))
    return text, [j + 1 for j, i in enumerate(idx) if i in gold]


def _example_seed(seed: int, task: str, split: str, max_tokens: int, qa_id) -> str:
    return f"{seed}:{task}:{split}:{max_tokens}:{qa_id}"


def fit_num_docs(
    qa: dict,
    docs: List[str],
    max_tokens: int,
    count_tokens: Callable[[str], int],
    rng_seed: str,
) -> int:
    """Port of the binary search in RULER `qa.py::generate_samples`: the
    largest document count whose prompt plus the generation budget fits
    `max_tokens`, for one question. Raises ``ValueError`` if no count in the
    search range fits (RULER loops forever there)."""
    incremental = RULER_QA_INCREMENTAL

    def n_tokens(num_docs: int) -> int:
        text, _ = build_ruler_qa_input(qa, docs, num_docs, random.Random(rng_seed))
        return count_tokens(text) + RULER_QA_TOKENS_TO_GENERATE

    tokens_per_doc = (
        count_tokens(
            build_ruler_qa_input(qa, docs, incremental, random.Random(rng_seed))[0]
        )
        / incremental
    )
    lower = incremental
    upper = max(int(max_tokens / tokens_per_doc * 3), incremental * 2)
    best = None
    while lower <= upper:
        mid = (lower + upper) // 2
        if n_tokens(mid) <= max_tokens:
            best = mid
            lower = mid + 1
        else:
            upper = mid - 1
    if best is None:
        raise ValueError(
            f"even {incremental} documents exceed max_tokens={max_tokens} "
            f"(question {qa['id']})"
        )
    return best


def generate_ruler_qa(
    source: QASource,
    *,
    task: str,
    split: str,
    max_tokens: int,
    count_tokens: Callable[[str], int],
    n: int,
    seed: int = RULER_QA_SEED,
) -> List[dict]:
    """Port of RULER `qa.py::generate_samples`.

    Questions: ``train`` in the order of ``random.Random(seed).shuffle``,
    ``eval`` in source order (so the first N eval questions are RULER's first
    N samples). The document count is fitted on the first question; every
    question starts there and drops :const:`RULER_QA_INCREMENTAL` documents
    until ``count_tokens(text) + 32 <= max_tokens`` (RULER), then adds documents
    (10, then 1 at a time) while it still fits (not in RULER, whose later samples can end
    well short of the target when paragraph lengths vary). Example i depends
    only on (seed, task, split, max_tokens, question i), not on `n`.
    """
    if split not in RULER_QA_HF_SPLIT:
        raise ValueError(f"split must be 'train' or 'eval', got {split}")
    qas = list(source.qas)
    if split == "train":
        random.Random(seed).shuffle(qas)
    qas = qas[:n]
    if not qas:
        return []
    num_docs = fit_num_docs(
        qas[0],
        source.docs,
        max_tokens,
        count_tokens,
        _example_seed(seed, task, split, max_tokens, qas[0]["id"]),
    )
    out = []
    for qa in qas:
        ex_seed = _example_seed(seed, task, split, max_tokens, qa["id"])

        def attempt(num: int):
            text, gold_pos = build_ruler_qa_input(
                qa, source.docs, num, random.Random(ex_seed)
            )
            return text, gold_pos, count_tokens(text) + RULER_QA_TOKENS_TO_GENERATE

        used = num_docs
        text, gold_pos, length = attempt(used)
        # RULER: drop RULER_QA_INCREMENTAL documents until the sample fits.
        while length > max_tokens:
            used -= RULER_QA_INCREMENTAL
            if used < max(len(qa["context"]), 1):
                raise ValueError(
                    f"question {qa['id']} does not fit max_tokens={max_tokens}"
                )
            text, gold_pos, length = attempt(used)
        # Not in RULER: then add documents back (10 at a time, then one at a
        # time) while the sample still fits, so every sample (not only the
        # first) ends within about one document of max_tokens.
        for step in (RULER_QA_INCREMENTAL, 1):
            while True:
                nxt = attempt(used + step)
                if nxt[2] > max_tokens:
                    break
                used += step
                text, gold_pos, length = nxt
        out.append(
            {
                "id": qa["id"],
                "input": text,
                "outputs": list(qa["outputs"]),
                "length": length,
                "num_docs": used,
                "gold_positions": gold_pos,
                "task": task,
                "split": split,
                "max_length_tokens": max_tokens,
            }
        )
    return out


def load_ruler_qa_source(task: str, split: str) -> QASource:
    """Questions and document pool of the HF split backing `split`
    (``train`` -> `train`, ``eval`` -> `validation`)."""
    if task not in RULER_QA_SOURCES:
        raise ValueError(f"task must be one of {list(RULER_QA_SOURCES)}, got {task}")
    from datasets import load_dataset

    repo, config = RULER_QA_SOURCES[task]
    ds = load_dataset(repo, config, split=RULER_QA_HF_SPLIT[split])
    if task == "ruler_qa1":
        ds = ds.select_columns(["id", "title", "context", "question", "answers"])
        return read_squad_rows(ds)
    ds = ds.select_columns(["id", "question", "answer", "supporting_facts", "context"])
    return read_hotpotqa_rows(ds)


def load_ruler_qa(
    task: str,
    split: str,
    max_length: str,
    count_tokens: Callable[[str], int],
    n: int,
    seed: int = RULER_QA_SEED,
) -> List[dict]:
    """`n` RULER QA records of `task` (`ruler_qa1` / `ruler_qa2`) for
    `split` (`train` / `eval`) at `max_length` (e.g. ``"32k"``), lengths
    counted with `count_tokens` (the model tokenizer)."""
    if max_length not in LENGTHS:
        raise ValueError(f"max_length must be one of {LENGTHS}, got {max_length}")
    return generate_ruler_qa(
        load_ruler_qa_source(task, split),
        task=task,
        split=split,
        max_tokens=MAX_LENGTH_TO_NUM_TOKENS[max_length],
        count_tokens=count_tokens,
        n=n,
        seed=seed,
    )


# -------------------------------------------------------------- LongRLVR ---

LONGRLVR_REPO = "Guanzheng/LongRLVR-Data"
LONGRLVR_REVISION = "282447325bc6034eeb39107598fe025ecc2474cd"
# The repo has one folder per model trained in the paper (each train file
# excludes the questions that model already answers). Train: the Qwen2.5-7B
# file. Eval: the two test files with prompts of up to 64k tokens (601
# questions, one shared; the third test file has 64k-128k token prompts).
LONGRLVR_FILES = {
    "train": ("qwen2.5-7b/train_data_64k.parquet",),
    "eval": (
        "qwen2.5-14b/test_data_64k_final.parquet",
        "llama/test_all_data_64k_final.parquet",
    ),
}
# Paper, Eq. 7: blending factor and F-score parameter
LONGRLVR_ETA = 0.1
LONGRLVR_BETA = 2.0
# A prompt with more characters per token budget than this is skipped
# without tokenizing it (prompts average 3.5 to 3.8 characters per token)
LONGRLVR_SKIP_CHARS_PER_TOKEN = 6

_USEFUL_CHUNKS = re.compile(r"<useful_chunks>(.*?)</useful_chunks>", re.S | re.I)
_ANSWER_TAG = re.compile(r"<answer>(.*?)</answer>", re.S | re.I)
_CHUNK_ID = re.compile(r"CHUNK_(\d+)", re.I)


def parse_longrlvr(text: str) -> Tuple[Optional[Set[int]], Optional[str]]:
    """Cited chunks and answer of a LongRLVR completion.

    The prompt asks for reasoning in ``<think>...</think>``, then the chunks
    used in ``<useful_chunks>...</useful_chunks>`` (e.g. ``<CHUNK_2>
    <CHUNK_5>``), then the answer in ``<answer>...</answer>``. Both are read
    after the last ``</think>`` (:func:`strip_think`), from the last
    occurrence of their tag. Each is None if its tag is missing or not
    closed; the answer is also None if it is empty.
    """
    body = strip_think(text)
    chunks = None
    blocks = _USEFUL_CHUNKS.findall(body)
    if blocks:
        chunks = {int(c) for c in _CHUNK_ID.findall(blocks[-1])}
    answer = None
    answers = _ANSWER_TAG.findall(body)
    if answers and answers[-1].strip():
        answer = answers[-1].strip()
    return chunks, answer


def f_beta(pred: Set[int], gold: Set[int], beta: float = LONGRLVR_BETA) -> float:
    """F_beta score of the predicted against the gold set (0 if either is
    empty); ``beta > 1`` weighs recall more than precision."""
    hits = len(pred & gold)
    if hits == 0:
        return 0.0
    precision = hits / len(pred)
    recall = hits / len(gold)
    b2 = beta * beta
    return (1 + b2) * precision * recall / (b2 * precision + recall)


def longrlvr_scores(
    text: str,
    rec: dict,
    eta: float = LONGRLVR_ETA,
    beta: float = LONGRLVR_BETA,
) -> Dict[str, float]:
    """Scores of one completion for a LongRLVR record.

    ``reward`` is the LongRLVR objective (arXiv 2603.02146, Eq. 7 and 8)::

        r = r_ans + eta * F + (1 - eta) * r_ans * F

    with ``F`` the F_beta score of the cited chunks against
    ``rec["ref_chunks"]`` (``chunk_f``) and ``r_ans`` the answer reward.
    Here ``r_ans`` is rule-based: the unigram F1 of the answer against the
    reference answer (``answer_f1``), in [0, 1]. ``parsed`` is 1.0 iff both
    tags were found.
    """
    chunks, answer = parse_longrlvr(text)
    chunk_f = 0.0 if chunks is None else f_beta(chunks, set(rec["ref_chunks"]), beta)
    answer_f1 = 0.0 if answer is None else rouge_n_f1(answer, rec["answer"], n=1)
    return {
        "reward": answer_f1 + eta * chunk_f + (1 - eta) * answer_f1 * chunk_f,
        "answer_f1": answer_f1,
        "chunk_f": chunk_f,
        "parsed": 1.0 if chunks is not None and answer is not None else 0.0,
    }


def longrlvr_reward(text: str, rec: dict) -> float:
    """Training reward of one completion, see :func:`longrlvr_scores`."""
    return longrlvr_scores(text, rec)["reward"]


def longrlvr_record(row: dict, rec_id: str) -> dict:
    """Record of one dataset row (VeRL format: ``prompt`` messages,
    ``reward_model.ground_truth``, ``extra_info``). The user prompt is kept
    verbatim: instructions, document in ``<CHUNK_i>`` blocks, question."""
    return {
        "id": rec_id,
        "input": row["prompt"][-1]["content"],
        "answer": row["reward_model"]["ground_truth"],
        "ref_chunks": [int(c) for c in row["extra_info"]["ref_chunks"]],
        "question": row["extra_info"]["question"],
    }


def _longrlvr_rows(split: str) -> Iterator[Tuple[str, dict]]:
    """Rows of the files of `split` in file and row order, streamed. If the
    environment variable ``KV_LONGRLVR_DIR`` is set, files are read from
    there (same relative paths as in the repo at :const:`LONGRLVR_REVISION`,
    e.g. a copy of the dataset in S3), otherwise from the Hugging Face Hub."""
    from datasets import load_dataset

    local_dir = os.environ.get("KV_LONGRLVR_DIR")
    for file_idx, name in enumerate(LONGRLVR_FILES[split]):
        if local_dir:
            path = str(Path(local_dir) / name)
        else:
            path = f"hf://datasets/{LONGRLVR_REPO}@{LONGRLVR_REVISION}/{name}"
        ds = load_dataset(
            "parquet", data_files={split: path}, split=split, streaming=True
        )
        for row_idx, row in enumerate(ds):
            yield f"longrlvr:{split}:{file_idx}:{row_idx}", row


def select_longrlvr(
    rows: Iterable[Tuple[str, dict]],
    count_tokens: Callable[[str], int],
    max_tokens: int,
    n: int,
    exclude_questions: Iterable[str] = (),
) -> List[dict]:
    """The first `n` records of `rows` (pairs of record id and dataset row)
    whose prompt has at most `max_tokens` tokens, skipping questions seen
    before or listed in `exclude_questions`."""
    seen = set(exclude_questions)
    records = []
    for rec_id, row in rows:
        if len(records) >= n:
            break
        rec = longrlvr_record(row, rec_id)
        if rec["question"] in seen:
            continue
        seen.add(rec["question"])
        if len(rec["input"]) > LONGRLVR_SKIP_CHARS_PER_TOKEN * max_tokens:
            continue
        if count_tokens(rec["input"]) > max_tokens:
            continue
        records.append(rec)
    return records


def load_longrlvr(
    split: str,
    max_length: str,
    count_tokens: Callable[[str], int],
    n: int,
    exclude_questions: Iterable[str] = (),
) -> List[dict]:
    """`n` LongRLVR records of `split` (`train` / `eval`) with prompts of at
    most `max_length` (e.g. ``"32k"``) tokens, counted with `count_tokens`
    (the model tokenizer). Pass the eval questions as `exclude_questions`
    when loading training records."""
    if split not in LONGRLVR_FILES:
        raise ValueError(f"split must be 'train' or 'eval', got {split}")
    if max_length not in LENGTHS:
        raise ValueError(f"max_length must be one of {LENGTHS}, got {max_length}")
    return select_longrlvr(
        _longrlvr_rows(split),
        count_tokens=count_tokens,
        max_tokens=MAX_LENGTH_TO_NUM_TOKENS.get(
            max_length, LONGRLVR_EXTRA_LENGTHS.get(max_length)
        ),
        n=n,
        exclude_questions=exclude_questions,
    )
