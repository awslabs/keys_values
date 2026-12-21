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
from typing import Union, Optional, Iterable, Tuple, List

import torch

from keys_values.adapter import GPT as GPTAdapter
from keys_values.attention.base import MultiHeadSelfAttention
from keys_values.config import Config
from keys_values.distributed.model_factory import (
    BlockComponentName,
    GPTFullWrapper,
    GPTLoRAWrapper,
    GPTShardOfBlocks,
    ModelFromFlatVectorsFactory,
    names_and_modules_for_shard,
)
from keys_values.distributed.module_wrapper import (
    AccessWeightsGradients,
    FlatVectors,
)
from keys_values.lora import GPT as GPTLoRA
from keys_values.model import GPT as GPTFull


def create_model_shard_from_flat_vectors(
    config: Config,
    is_lora: bool,
    flat_vectors: Iterable[Tuple[str, FlatVectors]],
    mha: MultiHeadSelfAttention,
    whole_model: bool,
) -> Union[GPTFullWrapper, GPTLoRAWrapper, GPTShardOfBlocks]:
    """
    Helper for :func:`clone_model_shard_via_flat_vectors`.

    """
    # Loop to create components on the target device
    components = dict()
    choices = (
        ModelFromFlatVectorsFactory.CHOICES_LORA
        if is_lora
        else ModelFromFlatVectorsFactory.CHOICES_FULL
    )
    for comp_name, flat_vecs in flat_vectors:
        # Components are created on `device`, their weights are taken from
        # `flat_vecs`. This involves transfer if `flat_vecs.device` is
        # different. We do not create flat vectors on `device` in this
        # case.
        creator = choices.get(comp_name)
        if creator is not None:
            components[comp_name] = creator(
                config=config,
                weights_vecs=flat_vecs,
            )
        else:
            block_idx = BlockComponentName.is_h(comp_name)
            if block_idx is None:
                raise ValueError(f"Entry '{comp_name}' in model is not valid")
            if is_lora:
                _creator = ModelFromFlatVectorsFactory.create_lora_block
            else:
                _creator = ModelFromFlatVectorsFactory.create_full_block
            components[comp_name] = _creator(
                config=config,
                block_idx=block_idx,
                weights_vecs=flat_vecs,
            )

    if whole_model:
        if not is_lora:
            _target_class = GPTFullWrapper
        else:
            _target_class = GPTLoRAWrapper
    else:
        _target_class = GPTShardOfBlocks
    return _target_class(
        config=config,
        components=components,
        mha=mha,
    )


def get_flat_vectors_from_model(
    model: GPTFull,
    shard_type: Optional[str],
    lm_head: bool = True,
    device: Optional[torch.device] = None,
) -> Tuple[Iterable[Tuple[str, FlatVectors]], Tuple[Optional[int], Optional[int]]]:
    """
    Helper for :func:`clone_model_shard_via_flat_vectors`.

    """
    if isinstance(model, GPTAdapter):
        raise NotImplementedError("model must not be GPTAdapter: Not implemented")
    names_and_modules, ret2 = names_and_modules_for_shard(
        gpt_model=model,
        shard_type=shard_type,
        use_lm_head=lm_head,
    )
    if ret2 is None:
        if shard_type is None:
            ret2 = (0, len(model.transformer.h))
        else:
            ret2 = (None, None)

    # Using an iterator here ensures that `flat_vecs` are created and used
    # one after the other, so only one of them is in device memory at any
    # given time.
    def flat_vectors():
        kv_caches = model.get_kv_caches()
        try:
            # Remove KV caches before copy is created
            model.clear_kv_caches()
            for comp_name, src_module in names_and_modules:
                flat_vecs = AccessWeightsGradients(src_module).get_weights()
                if device is not None:
                    flat_vecs = {k: v.to(device) for k, v in flat_vecs.items()}
                yield comp_name, flat_vecs
        finally:
            model.assign_kv_caches(kv_caches)

    return flat_vectors(), ret2


def clone_model_shard_via_flat_vectors(
    model: GPTFull,
    shard_type: Optional[str],
    lm_head: bool = True,
) -> Union[GPTFullWrapper, GPTLoRAWrapper, GPTShardOfBlocks]:
    """
    Creates copy of shard `shard_type` from `model`. Use a `device` context
    to set the target device for the model.

    This function loops over submodules, copying flat vectors for each. This
    requires less memory on device for the flat vectors.

    """
    # Iterator over weights as flat vectors for blocks of `model`
    flat_vectors, ret2 = get_flat_vectors_from_model(model, shard_type, lm_head)
    # Create clone on default device for these flat vectors
    model_copy = create_model_shard_from_flat_vectors(
        config=model.config,
        is_lora=isinstance(model, GPTLoRA),
        flat_vectors=flat_vectors,
        mha=model.mha,
        whole_model=shard_type is None,
    )
    start, end = ret2
    _transfer_requires_grad(model, model_copy)
    # Deal with KV caches
    if start is not None:
        # Only if shard contains any layers:
        model_copy.set_max_seq_length(model.max_seq_length)
        # Sanity check
        assert len(model_copy.transformer.h) == end - start
        kv_caches = model.get_kv_caches()
        model_copy.assign_kv_caches(
            [None if c is None else c.clone() for c in kv_caches[start:end]]
        )

    return model_copy


def set_model_shard_from_flat_vectors(
    model_shard: GPTShardOfBlocks,
    flat_vectors: List[Tuple[str, FlatVectors]],
):
    """
    Assigns weights of `model_shard` from flat vectors in `flat_vectors`.
    Different to :func:`clone_model_shard_via_flat_vectors`, the model shard
    already exists.

    Args:
        model_shard: Model shard to assign weights to.
        flat_vectors: Weight values for model shard components. Can be on
            a different device. Entries are paired with blocks of `model_shard`
            in order, component names are not used.

    """
    num_entries = len(flat_vectors)
    if len(model_shard) < num_entries:
        raise ValueError(
            f"len(model_shard) = {len(model_shard)}, must be >= "
            f"len(flat_vectors) = {num_entries}"
        )
    for (_, flat_vecs), block in zip(
        flat_vectors,
        model_shard._get_layer_blocks()[:num_entries],
    ):
        AccessWeightsGradients(block).set_weights(flat_vecs)


def _transfer_requires_grad(model_from: torch.nn.Module, model_to: torch.nn.Module):
    for name, param_to in model_to.named_parameters():
        param_from = model_from.get_parameter(name)
        param_to.requires_grad_(param_from.requires_grad)
