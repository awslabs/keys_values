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
from typing import Any, Dict, Optional, List, Union, Tuple

import torch

from litgpt.tokenizer import Tokenizer

from keys_values.evaluation.metrics import (
    sub_exact_match,
    rouge_n_f1,
    initial_word_or_row,
    string_match_all,
)
from keys_values.evaluation.evaluation import (
    _eval_rerank,
    _eval_icl,
    _eval_infinite_mc,
    _eval_synthetic,
    extract_value_token,
)
from keys_values.generate.base import batched_generate_fn
from keys_values.generate.single_token import SingleTokenLongContextInference
from keys_values.tools.simple_timer import SimpleTimer

METRICS_FOR_HELMET_TASKS = {
    "banking77": "exact_match",
    "clinc150": "exact_match",
    "hotpot_qa": "match_first_word_or_phrase",
    "infinite_bench_mc": "infinite_mc",
    "infinite_bench_qa": "rouge_n_f1",
    "json_kv": "synthetic_value_token",
    "ms_macro": "ndcg_at_10",
    "nlu": "exact_match",
    "nq": "match_first_word_or_phrase",
    "pop_qa": "match_first_word_or_phrase",
    "ruler_mk_uuid": "synthetic_value_token",
    "trec_coarse": "exact_match",
    "trec_fine": "exact_match",
    "trivia_qa": "match_first_word_or_phrase",
}

# Use "sub_exact_match" instead of "match_first_word_or_phrase" for Helmet
# QA datasets. This can be misleading, since "sub_exact_match" tolerates
# nonsense extra outputs and is not actionable (no deterministic way to
# extract relevant part from output)
METRICS_FOR_HELMET_TASKS_OLD = {
    "banking77": "exact_match",
    "clinc150": "exact_match",
    "hotpot_qa": "sub_exact_match",
    "infinite_bench_mc": "infinite_mc",
    "infinite_bench_qa": "rouge_n_f1",
    "json_kv": "synthetic_value_token",
    "ms_macro": "ndcg_at_10",
    "nlu": "exact_match",
    "nq": "sub_exact_match",
    "pop_qa": "sub_exact_match",
    "ruler_mk_uuid": "synthetic_value_token",
    "trec_coarse": "exact_match",
    "trec_fine": "exact_match",
    "trivia_qa": "sub_exact_match",
}

# Same metric as used by RULER
METRICS_FOR_RULER_TASKS = {
    "cwe": "string_match_all",
    "fwe": "string_match_all",
    "niah_single_1": "string_match_all",
    "vt": "string_match_all",
}

TargetType = Union[List[str], str]

_SUPPORTS_LIST_TARGETS = (
    "sub_exact_match",
    "match_first_word_or_phrase",
    "string_match_all",
)


def validate_targets(targets: TargetType, metric: str):
    is_list_str = isinstance(targets, list) and all(isinstance(x, str) for x in targets)
    is_str = isinstance(targets, str) or (is_list_str and len(targets) == 1)
    supp_lists = metric in _SUPPORTS_LIST_TARGETS
    if supp_lists and not (is_list_str or is_str):
        raise ValueError(
            f"Metric {metric} needs list of string targets, got: {targets}"
        )
    if not supp_lists and not is_str:
        raise ValueError(f"Metric {metric} needs string targets, got: {targets}")


def compute_metric(
    output: str,
    targets: TargetType,
    metric: str,
) -> float:
    if metric == "sub_exact_match":
        if isinstance(targets, list):
            return float(any(sub_exact_match(output, target) for target in targets))
        else:
            return float(sub_exact_match(output, targets))
    elif metric == "match_first_word_or_phrase":
        return initial_word_or_row(
            response=output,
            targets=targets if isinstance(targets, list) else [targets],
        )
    elif metric == "string_match_all":
        return string_match_all(
            response=output,
            targets=targets if isinstance(targets, list) else [targets],
        )
    else:
        if isinstance(targets, list):
            raise ValueError(f"targets = {targets}, must be str, not list")
        if metric == "rouge_n_f1":
            return rouge_n_f1(output, targets)
        elif metric == "ndcg_at_10":
            return _eval_rerank([output], [targets])
        elif metric == "exact_match":
            return _eval_icl([output], [targets])
        elif metric == "infinite_mc":
            return _eval_infinite_mc([output], [targets])
        elif metric == "synthetic_value_token":
            return _eval_synthetic(
                [output],
                [targets],
                extract_func=extract_value_token,
            )
        else:
            raise ValueError(f"Metric {metric} not supported")


class SampleBasedMetricsEvaluator:
    """
    Evaluates metrics which depend on generating a maximum number of
    tokens.

    Up to `max_generated_tokens` tokens are generated for each batch
    position. In each batch position, generation is stopped once
    `tokenizer.eos_id` is drawn.
    """

    def __init__(
        self,
        metrics: List[str],
        max_generated_tokens: int,
        tokenizer: Tokenizer,
        sample_kwargs: Optional[Dict[str, Any]] = None,
    ):
        if not all(metric in self.supported_metrics() for metric in metrics):
            raise ValueError(f"Metrics {metrics} not all supported")
        self.metrics = metrics
        self.max_generated_tokens = max_generated_tokens
        if sample_kwargs is None:
            sample_kwargs = dict()
        else:
            sample_kwargs = sample_kwargs.copy()
        self.tokenizer = tokenizer
        self._eos_id = tokenizer.eos_id
        self.sample_kwargs = sample_kwargs

    @staticmethod
    def supported_metrics(old_setup: bool = False) -> List[str]:
        """
        Args:
            old_setup: If `True`, we use :const:`METRICS_FOR_HELMET_TASKS_OLD`
                instead of :const:`METRICS_FOR_HELMET_TASKS` (this is legacy).

        Returns:
            List of names of supported metrics

        """
        return list(
            METRICS_FOR_HELMET_TASKS.values()
            if not old_setup
            else METRICS_FOR_HELMET_TASKS_OLD.values()
        ) + list(METRICS_FOR_RULER_TASKS.values())

    @staticmethod
    def metric_for_helmet_task(
        dataset_key: str,
        old_setup: bool = False,
    ) -> Optional[str]:
        """
        Args:
            dataset_key: Name of Helmet dataset
            old_setup: If `True`, we use :const:`METRICS_FOR_HELMET_TASKS_OLD`
                instead of :const:`METRICS_FOR_HELMET_TASKS` (this is legacy).

        Returns:
            Evaluation metric to use for this task; or `None` if metric is
            not supported here for this task, or `dataset_key` is invalid.

        """
        return (
            METRICS_FOR_HELMET_TASKS.get(dataset_key)
            if not old_setup
            else METRICS_FOR_HELMET_TASKS_OLD.get(dataset_key)
        )

    @staticmethod
    def metric_for_ruler_task(dataset_key: str) -> Optional[str]:
        """
        Args:
            dataset_key: Name of RULER dataset

        Returns:
            Evaluation metric to use for this task; or `None` if metric is
            not supported here for this task, or `dataset_key` is invalid.

        """
        return METRICS_FOR_RULER_TASKS.get(dataset_key)

    def __call__(
        self,
        inference: SingleTokenLongContextInference,
        prompts: torch.Tensor,
        targets: List[TargetType],
        return_samples: bool = False,
        generate_timer: Optional[SimpleTimer] = None,
    ) -> Tuple[Dict[str, torch.Tensor], Optional[List[str]]]:
        """
        Computes metric values for data case `(input_ids, targets)`. The
        metrics to be computed are in `metrics`.

        Args:
            inference: Driver for single token inference, wraps long context
                model as `inference.model`
            prompts: Prompts, `(batch_size, prompt_len)`. Aligned on the
                right (if there is padding, it is on the left)
            targets: List of targets of length `batch_size`. Each entry is a
                string or list of strings. Some metrics allow for lists of
                strings, others require a single string
            return_samples: If `True`, we also return a list of generated
                sequences (of length `batch_size`)

        Returns:
            Dictionary with entries `{name: values}`, where `name in self.metrics`
            and `values.shape = (batch_size,)`, the metric values for each
            entry in the batch.
            If `return_samples == True`, we also return a list of generated
            sequences.

        """
        assert prompts.ndim == 2
        batch_size = prompts.shape[0]
        if len(targets) != batch_size:
            raise ValueError(
                f"len(targets) = {len(targets)} != {batch_size} = batch_size"
            )
        for target in targets:
            for metric in self.metrics:
                validate_targets(target, metric)

        # Generate tokens
        generated_tokens = torch.cat(
            list(
                batched_generate_fn(
                    inference_or_model=inference,
                    prompts=prompts,
                    max_returned_tokens=self.max_generated_tokens,
                    ignore_index=self._eos_id,
                    sample_args=self.sample_kwargs,
                    stop_tokens=([self._eos_id],),
                    generate_timer=generate_timer,
                )
            ),
            dim=-1,
        )
        outputs = [
            self.tokenizer.decode(seq[seq != self._eos_id]) for seq in generated_tokens
        ]
        assert len(outputs) == batch_size, (outputs, batch_size)
        return {
            metric: torch.tensor(
                [
                    compute_metric(output, target, metric)
                    for output, target in zip(outputs, targets)
                ],
                dtype=torch.float32,
                device=prompts.device,
            )
            for metric in self.metrics
        }, (outputs if return_samples else None)
