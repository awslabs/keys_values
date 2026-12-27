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
from itertools import product

import pytest
import torch

from keys_values.kvcache.base import KVCacheParams
from keys_values.kvcache.test_utils import (
    available_backends,
    create_kv_cache,
    random_args_cache_forward,
    range_from_args,
    CACHE_CASES,
    get_snapshot_of_cache,
    assert_snapshots_are_the_same,
)


@pytest.mark.parametrize(
    "device, case",
    list(product(available_backends(), CACHE_CASES)),
)
def test_clone_restore(device, case):
    torch.manual_seed(314159)
    name, grace_period = case
    # TODO: Support slr as well!
    if name.startswith("smart-lastrec"):
        return
    is_dense = name.startswith("dense")
    cache_length = 64 if is_dense else 36
    chunk_size = 12
    num_chunks = 3
    orig_device = torch.device("cpu")
    clone_device = device
    params = KVCacheParams(
        max_batch_size=2,
        n_query_groups=2,
        cache_length=cache_length,
        head_size=8,
        n_head=4,
        dtype=torch.float32,
    )

    data = random_args_cache_forward(
        params,
        num=cache_length + num_chunks * chunk_size,
        vocab_size=64,
        device=orig_device,
    )
    # Create cache content
    create_kwargs = {"grace_period": grace_period} if grace_period else {}
    orig_cache = create_kv_cache(name, params, **create_kwargs)
    fst_size = cache_length - num_chunks * chunk_size if is_dense else cache_length
    sizes = [fst_size] + [chunk_size] * num_chunks
    input_pos = 0
    for csz in sizes:
        orig_cache(**range_from_args(data, input_pos, input_pos + csz))
        input_pos += csz
    # Clone and restore
    cache_on_device = orig_cache.clone(clone_device)
    restored_cache = create_kv_cache(name, params, **create_kwargs)
    restored_cache(**range_from_args(data, 0, fst_size))
    restored_cache.restore_from(cache_on_device)
    original = get_snapshot_of_cache(orig_cache)
    restored = get_snapshot_of_cache(restored_cache)
    # Compare contents
    assert cache_on_device.device == clone_device
    assert restored_cache.device == orig_device
    # TODO: Must work without skipping keys, values
    # ==> Try to call write_back of de-quantizer before clone
    # If this works: Refactor sharded fast inference accordingly
    assert_snapshots_are_the_same(
        original,
        restored,
        # skip_names=["keys", "values"],
    )
