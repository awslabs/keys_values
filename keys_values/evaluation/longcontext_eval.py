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
from dataclasses import asdict
from pathlib import Path
from typing import Literal, Optional, Union

from keys_values.finetune.args import KVCacheArgs, SDPAArgs
from keys_values.evaluation.longcontext_eval_ext import setup_internal


def setup(
    out_dir: Path,
    model_type: Literal["full", "lora"] = "lora",
    devices: Union[int, str] = 1,
    seed: int = 1337,
    access_token: Optional[str] = None,
    batch_size: Optional[int] = None,
    checkpoint_dir: Optional[Path] = None,
    tasks: Optional[str] = None,
    kv_cache: Optional[KVCacheArgs] = None,
    sdpa: Optional[SDPAArgs] = None,
    verbose: Optional[str] = None,
    attention_forward_temp_size_gb: Optional[float] = None,
    lora_dropout: Optional[float] = None,
    use_sample_metric: bool = True,
    eval_dir: str = "eval",
    sample_metric_max_generated_tokens: int = 20,
    sample_metric_temperature: Optional[float] = None,
    sample_metric_top_k: Optional[int] = None,
    sample_metric_top_p: Optional[float] = None,
    num_store_generated_samples: Optional[int] = None,
    skip_eval: bool = False,
    use_old_metrics: Optional[bool] = None,
    fast_generate_chunk_size: Optional[int] = None,
    time_generate_only: bool = False,
) -> None:
    """Evaluate a range of model checkpoints on a test set

    The aim is to compute an evaluation metric on a test dataset on a number
    of checkpoints, typically those stored along a training run. Each such
    checkpoint is called a "task" here. We compute evaluation metric parts on
    batches, which is indexed by a test dataset batch and task. Each such
    batch gives rise to a result file. At the end, result files can be
    collected and the score values per task can be computed by reduction.

    This script can be run any number of times, and each run can use several
    devices. A run with multiple devices should behave the same as separate
    runs on each device. The different runs organize via file locks, so
    batches which are locked or already done, are simply skipped over. At
    present, all these runs must have access to the same file system, but this
    could be improved, e.g. by reading from S3 or using ECS.

    How things work:

    * Checkpoints are loaded starting from `out_dir`. We look for
        subdirectories "step-[0-9]{6}" and "final". If "final" is present,
        this becomes the first task. A task is represented by its path.
        If `tasks` is given, it is a comma-separated list of tasks (as string),
        for example "final,step-000010,step-000020". In this case, only the tasks
        provided there worked on.
    * The test dataset is provided in the configuration (each checkpoint must
        have the same configuration). Batches of size `batch_size` are formed,
        by sorting sequences by tokenized length and starting from the
        shortest ones. We then iterate over dataset batches (inner) and tasks
        (outer).
    * We write result files for every batch, to
        `<task-path>/<eval_dir>/eval_metrics_<suffix>.csv`, see
        :class:`EvaluationWithTasksHelper`.
    * If `checkpoint_dir` is given, we run evaluation for a single task, loaded
        from there. Results are written as stated above, where `<task-path>
        = out_dir`.

    Arguments:
        out_dir: Directory from where to load checkpoints. Checkpoints are
            looked for in subdirectories "step-[0-9]{6}" and "final".
        model_type: Either "full" or "lora".
        devices: How many devices/GPUs to use.
        seed: The random seed to use for reproducibility.
        access_token: Optional API token to access models with restrictions.
        batch_size: Size for test set batches. Only if you like to overwrite
            the configuration stored with the checkpoints
        checkpoint_dir: See above. If given, `tasks` is ignored
        tasks: Comma-separated list of tasks (as string) for which to run
            evaluation, for example "final,step-000010,step-000020". If given,
            only these tasks (checkpoints) are evaluated for. Otherwise, we
            run over all tasks found under `out_dir`, starting with "final".
        kv_cache: Configuration for the KV caches. Only if you like to overwrite
            the configuration stored with the checkpoints
        sdpa: Configuration for SDPA kernel. Only if you like to overwrite the
            configuration stored with the checkpoints
        verbose: Verbosity level for logging outputs. Only if you like to
            overwrite the configuration stored with the checkpoints
        attention_forward_temp_size_gb: Size of GPU memory buffers (in GB) used
            in naive SDPA. Only if you like to overwrite the configuration
            stored with the checkpoints
        lora_dropout: If given and `model_type == "lora"`, this overwrites the
            `config.lora_dropout` values. Pass 0 to switch dropout off
        use_sample_metric: If `True` and the dataset has an associated
            sample-based metric, this is used. Otherwise, we use the same loss
            as used for training
        eval_dir: Subdirectory to write evaluation and generated samples files
            to. Defaults to "eval". Set this if you like to run evals under
            different conditions for the same checkpoints.
        sample_metric_max_generated_tokens: Maximum number of tokens sampled
            for sample-based metric evaluation
        sample_metric_temperature: Parameter for token generation. Overrides
            what comes with the checkpoint.
        sample_metric_top_k: Parameter for token generation. Overrides
            what comes with the checkpoint.
        sample_metric_top_p: Parameter for token generation. Overrides
            what comes with the checkpoint.
        num_store_generated_samples: If given and positive, we write files
            containing the generated sequences along with SFT targets and raw
            targets. These files are written alongside metric files, using the
            same naming convention. They are written for the initial test set
            batches, until `num_store_generated_samples` cases are covered
            (rounded up to a multiple of `batch_size`). Must have
            `use_sample_metric == True`.
        skip_eval: If `True`, we skip evaluations and only write files related
            to `num_store_generated_samples`.
        use_old_metrics: If given, this overrides `data.use_old_metrics`. If
            `True` for Helmet datasets, we use the old setup with
            "sub_exact_match" for the QA datasets (deprecated).
        fast_generate_chunk_size: Parameter for token generation. Overrides
            what comes with the checkpoint.
        time_generate_only: If `True`, we also log the time used for token
            generation inference alone (not including prompt processing)

    """
    entry = {
        "out_dir": out_dir,
        "model_type": model_type,
        "eval_tasks": tasks,
    }
    if kv_cache is not None:
        entry["kv_cache"] = asdict(kv_cache)
    if sdpa is not None:
        entry["sdpa"] = asdict(sdpa)
    if checkpoint_dir is not None:
        entry["checkpoint_dir"] = checkpoint_dir
    sample_metric_kwargs = dict()
    if sample_metric_temperature is not None:
        sample_metric_kwargs["temperature"] = sample_metric_temperature
    if sample_metric_top_k is not None:
        sample_metric_kwargs["top_k"] = sample_metric_top_k
    if sample_metric_top_p is not None:
        sample_metric_kwargs["top_p"] = sample_metric_top_p

    setup_internal(
        [entry],
        devices,
        seed,
        access_token,
        batch_size,
        verbose,
        attention_forward_temp_size_gb,
        lora_dropout,
        use_sample_metric,
        eval_dir,
        sample_metric_max_generated_tokens,
        sample_metric_kwargs,
        num_store_generated_samples,
        skip_eval,
        use_old_metrics,
        fast_generate_chunk_size,
        time_generate_only,
    )
