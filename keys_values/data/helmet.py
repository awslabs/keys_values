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
import json
from pathlib import Path
from typing import List, Optional, Dict, Any, Tuple, Literal

from tokenizers import Tokenizer as HFTokenizer
import torch
from tqdm import tqdm

from keys_values.constants import DEFAULT_IGNORE_INDEX
from keys_values.data.base import EncodableDataModuleMixin, DataModuleEncoding
from keys_values.data.constants import (
    METADATA_SEQ_LENGTHS_KEY,
    METADATA_KEYS,
    RawDatasetType,
    INSTRUCTION_NAME,
    OUTPUT_NAME,
    NUM_TOKENS_NAME,
    METADATA_TRAIN_VAL_SPLIT_KEY,
    Collator,
)
from keys_values.data.load_helmet_dev_eval import (
    load_helmet_dev_eval,
    DATASET_PARENT_DIR,
    SUPPORTED_DATASET_KEYS,
)
from keys_values.data.module import (
    SequenceLengthFilteredDataModule,
    SequenceLengthFilteredDataTrainState,
)
from keys_values.data.sft_dataset import SFTDataset, get_sft_collate_fn
from keys_values.kvcache.new.smart_lastrec import (
    SmartInitialInformation,
    end_initial_regex_from_string,
)
from keys_values.utils import get_dict, set_dict

METADATA_FNAME = "helmet_metadata.json"


class HelmetDataTrainState(SequenceLengthFilteredDataTrainState):
    """
    Also contains the `target_choice` indexes for training, validation and
    test split.
    """

    def __init__(self):
        super().__init__()
        self._train_target_choice = None
        self._val_target_choice = None
        self._test_target_choice = None

    @property
    def train_target_choice(self) -> Optional[List[int]]:
        return self._train_target_choice

    @train_target_choice.setter
    def train_target_choice(self, value: Optional[List[int]]) -> None:
        # `>` is OK, as dataset may be padded after splitting
        if len(value) < len(self.train_data_index):
            raise ValueError(
                f"len(train_target_choice) = {len(value)} < {len(self.train_data_index)} = len(self.train_data_index)"
            )
        if not all(x >= 0 for x in value):
            raise ValueError("All entries of train_target_choice must be >= 0")
        self._train_target_choice = value.copy()

    @property
    def val_target_choice(self) -> Optional[List[int]]:
        return self._val_target_choice

    @val_target_choice.setter
    def val_target_choice(self, value: Optional[List[int]]) -> None:
        # `>` is OK, as dataset may be padded after splitting
        if len(value) < len(self.val_data_index):
            raise ValueError(
                f"len(val_target_choice) = {len(value)} < {len(self.val_data_index)} = len(self.val_data_index)"
            )
        if not all(x >= 0 for x in value):
            raise ValueError("All entries of val_target_choice must be >= 0")
        self._val_target_choice = value.copy()

    @property
    def test_target_choice(self) -> Optional[List[int]]:
        return self._test_target_choice

    @test_target_choice.setter
    def test_target_choice(self, value: Optional[List[int]]) -> None:
        if not all(x >= 0 for x in value):
            raise ValueError("All entries of test_target_choice must be >= 0")
        self._test_target_choice = value.copy()

    def state_dict(self) -> Dict[str, torch.Tensor]:
        kwargs = dict(dtype=torch.int64)
        result = super().state_dict()
        result.update(
            {
                f"{name}_target_choice": torch.tensor(value, **kwargs)
                for name, value in zip(
                    ("train", "val", "test"),
                    (
                        self.train_target_choice,
                        self.val_target_choice,
                        self.test_target_choice,
                    ),
                )
                if value is not None
            }
        )
        return result

    def load_state_dict(self, state_dict: Dict[str, torch.Tensor]):
        super().load_state_dict(state_dict)
        train_choice = state_dict.get("train_target_choice")
        val_choice = state_dict.get("val_target_choice")
        test_choice = state_dict.get("test_target_choice")
        self.train_target_choice = (
            None if train_choice is None else train_choice.tolist()
        )
        self.val_target_choice = None if val_choice is None else val_choice.tolist()
        self.test_target_choice = None if test_choice is None else test_choice.tolist()


class Helmet(SequenceLengthFilteredDataModule, EncodableDataModuleMixin):
    """Data module for HELMET benchmark datasets.

    Loads development and evaluation splits via :func:`load_helmet_dev_eval`.
    The development split is further divided into train and validation sets
    using `val_split_fraction`. The evaluation split becomes the test set.

    Each HELMET instance already has its prompt fully formatted, so no prompt
    construction or truncation is performed here.

    If `metadata_dir` is given, a metadata file is loaded and/or stored. This
    is strongly recommended to save time. A dictionary is stored as JSON, with
    this structure:
    - `data[METADATA_SEQ_LENGTHS_KEY][dataset_key][max_length][model_name][split]`:
      List of sequence lengths (in tokens) for each record. Here, `model_name`
      because the tokenizer depends on the model, and `split` is "dev" or
      "eval".

    """

    EncodedName = "Helmet"
    # Overwritten by subclasses which load a different benchmark, see
    # :class:`keys_values.data.ruler.Ruler`
    BenchmarkName = "HELMET"
    MetadataFName = METADATA_FNAME
    SupportedDatasetKeys = SUPPORTED_DATASET_KEYS

    def __init__(
        self,
        dataset_key: str,
        max_length: Literal["8k", "16k", "32k", "64k", "128k"] = "8k",
        dataset_parent_dir: str = DATASET_PARENT_DIR,
        mask_prompt: bool = True,
        val_split_fraction: float = 0.1,
        ignore_index: int = DEFAULT_IGNORE_INDEX,
        max_seq_length: Optional[int] = None,
        seed: int = 42,
        metadata_dir: Optional[str] = None,
        store_split_in_metadata: bool = True,
        trainloader_longest_first: bool = False,
        trainloader_shortest_first: bool = False,
        recompute_lengths: bool = False,
        use_old_metrics: bool = False,
    ):
        """
        Args:
            dataset_key: Name of the HELMET dataset to load (e.g. ``"nq"``,
                ``"json_kv"``). Supported keys are
                :const:`keys_values.data.load_helmet_dev_eval.SUPPORTED_DATASET_KEYS`.
            max_length: Context-length bucket to load. One of ``"8k"``,
                ``"16k"``, ``"32k"``, ``"64k"``, ``"128k"``.
            dataset_parent_dir: Directory where HELMET data is cached on disk.
                Defaults to ``~/.cache/huggingface/helmet/data``.
            mask_prompt: Whether to mask the prompt tokens in the labels
                (with ``ignore_index``) so that loss is computed only on the
                generated answer.
            val_split_fraction: Fraction of the development split to use for
                validation. The rest is used for training.
            ignore_index: Value used to mask prompt positions in the labels.
            max_seq_length: Sequences longer than this (in tokens) are filtered
                out. Defaults to no filtering.
            seed: Random seed for the train/val split.
            metadata_dir: If given, sequence lengths for every case are stored
                in a JSON metadata file in this directory so that subsequent
                calls to :meth:`_transform` can skip re-tokenisation.
            store_split_in_metadata: If `True`, we sample and store the
                train/val split in the metadata and also load it from there,
                instead of sampling it anew each time. Defaults to `True`.
            trainloader_longest_first: If ``True``, the first training batch
                contains the longest sequences (useful for early OOM detection).
            trainloader_shortest_first: If ``True``, the first training batch
                contains the shortest sequences.
            recompute_lengths: If `True`, sequence lengths are recomputed even
                if they are in the metadata file. The previous information is
                overwritten.
            use_old_metrics: If `True`, we use the old mapping from `dataset_key`
                to metric, which used "sub_exact_match" for the QA datasets. This
                is deprecated.

        """
        super().__init__(
            mask_prompt=mask_prompt,
            val_split_fraction=val_split_fraction,
            ignore_index=ignore_index,
            max_seq_length=max_seq_length,
            seed=seed,
            trainloader_longest_first=trainloader_longest_first,
            trainloader_shortest_first=trainloader_shortest_first,
        )
        if dataset_key not in self.SupportedDatasetKeys:
            raise ValueError(
                f"dataset_key = {dataset_key} is not supported. Choose from:\n"
                + str(self.SupportedDatasetKeys)
            )
        self.dataset_key = dataset_key
        self.max_length = max_length
        self.dataset_parent_dir = dataset_parent_dir
        self.metadata_dir = metadata_dir
        self.store_split_in_metadata = store_split_in_metadata
        self._recompute_lengths = recompute_lengths
        self._split_from_metadata: Optional[Dict[str, List[int]]] = None
        self.use_old_metrics = use_old_metrics

    def _metadata_keys(
        self,
        root_key: str,
        split: str,
    ) -> List[str]:
        return [
            root_key,
            self.dataset_key,
            self.max_length,
            self.model_name,
            split,
        ]

    def _load_dev_eval(self) -> Tuple[Any, Any]:
        return load_helmet_dev_eval(
            self.dataset_key,
            tokenizer=self.tokenizer.processor,
            max_length=self.max_length,
            dataset_parent_dir=self.dataset_parent_dir,
        )

    def _get_dataset(self) -> Tuple[RawDatasetType, Optional[RawDatasetType]]:
        dev_data, eval_data = self._load_dev_eval()
        print(
            f"\nTransforming {self.BenchmarkName} '{self.dataset_key}' ({self.max_length}) ..."
        )
        metadata = self._load_metadata()
        train_data, dev_seq_lengths, dev_needs_store = self._transform(
            dev_data, split="dev", seq_lengths=self._get_seq_lengths(metadata, "dev")
        )
        test_data, eval_seq_lengths, eval_needs_store = self._transform(
            eval_data, split="eval", seq_lengths=self._get_seq_lengths(metadata, "eval")
        )
        split_needs_store = self._load_or_sample_split(
            metadata,
            devset_length=len(train_data),
        )
        if dev_needs_store or eval_needs_store or split_needs_store:
            if metadata is None:
                metadata = dict()
            for need_store, metakeys, value in (
                (
                    dev_needs_store,
                    self._metadata_keys(METADATA_SEQ_LENGTHS_KEY, "dev"),
                    dev_seq_lengths,
                ),
                (
                    eval_needs_store,
                    self._metadata_keys(METADATA_SEQ_LENGTHS_KEY, "eval"),
                    eval_seq_lengths,
                ),
                (
                    split_needs_store,
                    self._metadata_keys(
                        METADATA_TRAIN_VAL_SPLIT_KEY, str(self.val_split_fraction)
                    ),
                    self._split_from_metadata,
                ),
            ):
                if need_store:
                    assert value is not None
                    set_dict(metadata, metakeys, value)
            self._store_metadata(metadata)
        return train_data, test_data

    def _load_or_sample_split(
        self,
        metadata: Optional[Dict[str, Any]],
        devset_length: int,
    ) -> bool:
        needs_store = False
        if not self.store_split_in_metadata:
            # Splits are not stored to / loaded from metadata
            self._split_from_metadata = None
            return False
        frac_key = str(self.val_split_fraction)
        self._split_from_metadata = get_dict(
            metadata,
            self._metadata_keys(METADATA_TRAIN_VAL_SPLIT_KEY, frac_key),
        )
        if self._split_from_metadata is None:
            # Sample train/val split -> store to metadata
            dev_perm = torch.randperm(
                devset_length,
                generator=self._generator,
            )
            val_size = max(int(devset_length * self.val_split_fraction), 1)
            self._split_from_metadata = {
                "train": dev_perm[val_size:].tolist(),
                "val": dev_perm[:val_size].tolist(),
            }
            print("Train / validation split sampled at random")
            needs_store = True
        else:
            print("Train / validation split loaded from metadata")
        return needs_store

    def _get_train_val_split_from_metadata(
        self,
    ) -> Optional[Dict[str, List[int]]]:
        return self._split_from_metadata

    def _transform(
        self,
        dataset: Any,
        split: str,
        seq_lengths: Optional[List[int]],
    ) -> Tuple[RawDatasetType, List[int], bool]:
        """Convert HELMET instances to the internal record format.

        Each HELMET instance ``{"input": ..., "output": ..., "query_id": ...}``
        is converted to ``{"instruction": ..., "output": ...,
        "num_tokens_instruction": <int>}``.

        If ``seq_lengths`` is ``None``, sequence lengths are computed by
        tokenising every instance and the results are returned so the caller
        can persist them. When ``seq_lengths`` is provided the tokenisation
        step is skipped entirely.

        Returns:
            A tuple ``(results, seq_lengths, needs_store)`` where
            ``needs_store`` is ``True`` when ``seq_lengths`` had to be
            recomputed and should be written to disk by the caller.

        """
        needs_store = seq_lengths is None and self.metadata_dir is not None
        if seq_lengths is not None and len(seq_lengths) != len(dataset):
            print(
                f"Cached seq_lengths length mismatch for split '{split}' "
                f"({len(seq_lengths)} vs {len(dataset)}); recomputing."
            )
            seq_lengths = None
            needs_store = self.metadata_dir is not None
        if needs_store:
            print(
                f"\nTokenizing {self.BenchmarkName} '{self.dataset_key}' ({self.max_length}) split "
                f"'{split}'. Sequence lengths will be stored in {self.metadata_dir} "
                "so next time this split runs fast."
            )
        data_iter = (
            tqdm(dataset, desc=f"Tokenizing {split}")
            if seq_lengths is None
            else dataset
        )
        results: RawDatasetType = []
        new_seq_lengths: List[int] = []
        for idx, instance in enumerate(data_iter):
            instruction = instance["input"]
            if seq_lengths is None:
                seq_length = self.tokenizer.encode(instruction).numel()
                new_seq_lengths.append(seq_length)
            else:
                seq_length = seq_lengths[idx]
            if self.max_seq_length is not None and seq_length > self.max_seq_length:
                continue
            results.append(self._create_record(instance, seq_length))
        final_seq_lengths = new_seq_lengths if seq_lengths is None else seq_lengths
        print(f"Kept {len(results)} of {len(dataset)} {split} records")
        return results, final_seq_lengths, needs_store

    def _create_record(
        self,
        instance: Dict[str, Any],
        seq_length: int,
    ) -> Dict[str, Any]:
        return {
            INSTRUCTION_NAME: instance["input"],
            OUTPUT_NAME: instance["output"],
            NUM_TOKENS_NAME: seq_length,
        }

    def _get_seq_lengths(
        self, metadata: Optional[Dict[str, Any]], split: str
    ) -> Optional[List[int]]:
        if not self._recompute_lengths:
            return get_dict(
                metadata, self._metadata_keys(METADATA_SEQ_LENGTHS_KEY, split)
            )
        else:
            return None

    def _load_metadata(self) -> Optional[Dict[str, Any]]:
        if self.metadata_dir is None:
            return None
        meta_path = Path(self.metadata_dir) / self.MetadataFName
        if not meta_path.exists():
            return None
        with meta_path.open("r") as fp:
            data = json.load(fp)
        if not METADATA_KEYS.issubset(data.keys()):
            print(
                f"Metadata loaded from {meta_path} does not contain all keys "
                f"{METADATA_KEYS}:\n{data}"
            )
            return None
        print(f"Loaded metadata from {meta_path}")
        return data

    def _store_metadata(self, data: Dict[str, Any]) -> None:
        if self.metadata_dir is not None:
            meta_path = Path(self.metadata_dir) / self.MetadataFName
            meta_path.parent.mkdir(parents=True, exist_ok=True)
            with meta_path.open("w") as fp:
                json.dump(data, fp)
            print(f"Metadata stored to {meta_path}")

    def _create_datasets(
        self,
        train_kwargs: Dict[str, Any],
        val_kwargs: Dict[str, Any],
        test_kwargs: Optional[Dict[str, Any]],
    ) -> None:
        assert self.training_state is not None  # Sanity check
        if not isinstance(self.training_state, HelmetDataTrainState):
            # Must have been created in :meth:`SequenceLengthFilteredDataModule.setup`
            if not isinstance(
                self.training_state, SequenceLengthFilteredDataTrainState
            ):
                raise TypeError(
                    f"type(self.training_state) = {type(self.training_state)}: Invalid"
                )
            # Convert it
            new_training_state = HelmetDataTrainState()
            new_training_state.initialize(
                self.training_state.train_data_index,
                self.training_state.val_data_index,
            )
            self.training_state = new_training_state
        else:
            for name, value in zip(
                ("train", "val", "test"),
                (
                    self.training_state.train_target_choice,
                    self.training_state.val_target_choice,
                    self.training_state.test_target_choice,
                ),
            ):
                if value is not None:
                    print(
                        f"Loaded {name}_target_choice ({len(value)}) from training state"
                    )
        target_choice = self.training_state.train_target_choice
        self.train_dataset = SFTDataset(
            **train_kwargs,
            mask_prompt=self.mask_prompt,
            ignore_index=self.ignore_index,
            target_choice=target_choice,
            seed=self.seed,
        )
        if target_choice is None:
            print(
                f"Sampled train_target_choice ({len(self.train_dataset.target_choice)})"
            )
            self.training_state.train_target_choice = self.train_dataset.target_choice
        target_choice = self.training_state.val_target_choice
        self.val_dataset = SFTDataset(
            **val_kwargs,
            mask_prompt=self.mask_prompt,
            ignore_index=self.ignore_index,
            target_choice=target_choice,
            seed=self.seed,
        )
        if target_choice is None:
            print(f"Sampled val_target_choice ({len(self.val_dataset.target_choice)})")
            self.training_state.val_target_choice = self.val_dataset.target_choice
        if test_kwargs is not None:
            target_choice = self.training_state.test_target_choice
            self.test_dataset = SFTDataset(
                **test_kwargs,
                mask_prompt=self.mask_prompt,
                ignore_index=self.ignore_index,
                target_choice=target_choice,
                seed=self.seed,
            )
            if target_choice is None:
                print(
                    f"Sampled test_target_choice ({len(self.test_dataset.target_choice)})"
                )
                self.training_state.test_target_choice = self.test_dataset.target_choice

    def _get_collate_fn(self) -> Collator:
        return get_sft_collate_fn(ignore_index=self.ignore_index)

    def smart_lastrec_info(self, tokenizer: HFTokenizer) -> SmartInitialInformation:
        """
        Returns:
            Information used to detect the end of the initial part supposed to
            remain in the cache for
            :class:`SmartInitialLastRecentlyInsertedKVCache`.

        """
        include_end_string = True
        max_initial_fraction = 0.1
        end_initial_regex = None
        substring = None
        if self.dataset_key in ("nq", "trivia_qa", "hotpot_qa", "pop_qa"):
            # See :func:`keys_values.data.load_helmet_dev_eval.load_rag`
            substring = "Answer: [answer]"
        elif self.dataset_key in ("alce_asqa", "alce_qampari"):
            # See :func:`keys_values.data.load_helmet_dev_eval.load_cited_generation`
            # These are instructions for the first demo shot (2 in total)
            substring = "Cite at least one document and at most three documents in each sentence. If multiple documents support the sentence, only cite a minimum sufficient subset of the documents."
        elif self.dataset_key == "ms_macro":
            # See :func:`keys_values.data.load_helmet_dev_eval.load_rerank`
            substring = "Ranking: ID3 > ID1 > ID2"
        elif self.dataset_key in (
            "trec_coarse",
            "trec_fine",
            "nlu",
            "banking77",
            "clinc150",
        ):
            # See :func:`keys_values.data.load_helmet_dev_eval.load_icl`
            substring = 'Only output "label: {label}" and nothing else. '
        elif self.dataset_key in ("narrative_qa", "infinite_bench_qa"):
            # See :func:`keys_values.data.load_helmet_dev_eval.load_long_doc_qa`
            substring = "Answer the question as concisely as you can, using a single phrase if possible."
        elif self.dataset_key == "infinite_bench_mc":
            # See :func:`keys_values.data.load_helmet_dev_eval.load_long_doc_qa`
            substring = "output the answer using one single letter (A, B, C, or D). Don't say anything else."
        elif self.dataset_key == "infinite_bench_sum":
            # See :func:`keys_values.data.load_helmet_dev_eval.load_summarization`
            substring = "Do not provide any analysis or commentary."
        elif self.dataset_key == "multi_lex_sum":
            # See :func:`keys_values.data.load_helmet_dev_eval.load_summarization`
            substring = "the parties involved, and the outcomes of the case."
        elif self.dataset_key == "json_kv":
            # See :func:`keys_values.data.load_helmet_dev_eval.load_synthetic`
            # This will mostly not work, because the context precedes the
            # instructions (and may be long)
            substring = "Extract the value corresponding to the specified key in the JSON object below."
        elif self.dataset_key in ("ruler_mk_needle", "ruler_mk_uuid", "ruler_mv"):
            # See :func:`keys_values.data.load_helmet_dev_eval.load_synthetic`
            end_initial_regex = (
                end_initial_regex_from_string(
                    "I will quiz you about the", tokenizer=tokenizer
                )
                + r" [^ ]+ "
                + end_initial_regex_from_string("afterwards.", tokenizer=tokenizer)
            )
        else:
            raise AssertionError(f"Unrecognized dataset key: {self.dataset_key}")
        if end_initial_regex is None:
            end_initial_regex = end_initial_regex_from_string(
                substring, tokenizer=tokenizer
            )

        return SmartInitialInformation(
            end_initial_regex=end_initial_regex,
            max_initial_fraction=max_initial_fraction,
            include_end_string=include_end_string,
        )

    def load_training_state(self, state_dict: Dict[str, torch.Tensor]):
        if self.training_state is None:
            self.training_state = HelmetDataTrainState()
        self.training_state.load_state_dict(state_dict)

    def encode(self) -> DataModuleEncoding:
        if self.tokenizer is not None:
            raise RuntimeError("Cannot call encode after connect")
        kwargs = dict(
            dataset_key=self.dataset_key,
            max_length=self.max_length,
            dataset_parent_dir=self.dataset_parent_dir,
            mask_prompt=self.mask_prompt,
            val_split_fraction=self.val_split_fraction,
            ignore_index=self.ignore_index,
            max_seq_length=self.max_seq_length,
            seed=self.seed,
            metadata_dir=self.metadata_dir,
            store_split_in_metadata=self.store_split_in_metadata,
            trainloader_longest_first=self._trainloader_longest_first,
            trainloader_shortest_first=self._trainloader_shortest_first,
            recompute_lengths=self._recompute_lengths,
            use_old_metrics=self.use_old_metrics,
        )
        return DataModuleEncoding(name=self.EncodedName, kwargs=kwargs)
