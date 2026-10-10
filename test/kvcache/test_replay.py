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
from functools import partial
from typing import Dict, Any

import torch
import pytest

from keys_values.config import Config

from keys_values.kvcache.attn_weights import AttnWeightsKVCache
from keys_values.kvcache.base import KVCacheParams
from keys_values.kvcache.consts import split_name
from keys_values.kvcache.gradient.inference_replay import (
    inference_replay_cache_factory,
    InferenceAttnWeightsReplayCache,
)
from keys_values.kvcache.gradient.train_attn_weights_replay import (
    TrainingAttnWeightsReplayCache,
)
from keys_values.kvcache.gradient.train_replay_new import TrainingReplayKVCacheDriver
from keys_values.kvcache.new import GenericKVCache
from keys_values.kvcache.test_shadow import use_new_kvcache_code, get_primary_cache
from keys_values.kvcache.test_utils import (
    create_kv_cache,
    cache_names_and_devices,
    get_replay_logs,
)
from keys_values.kvcache.test_utils_advanced import cache_kwargs_for_smart_lastrec
from keys_values.model import GPT


class ForTestInferenceAttnWeightsReplayCache(InferenceAttnWeightsReplayCache):
    """
    For testing, we force the same :meth:`update_requires_attn_weights` response
    than :class:`AttnWeightsReplayCache`, so that the same MHA code is run.

    If we use :class:`InferenceAttnWeightsReplayCache` and `dtype = bfloat16` in
    the :func:`test_inference_replay`, tests for `h2o-default`, `h2o-vlen-default`
    fail with small abs diffs, and some very small entries rounded to 0 (large
    rel diff). This is because different MHA code is run, since for replaying
    the attention weights are not needed.

    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def update_requires_attn_weights(self) -> bool:
        return True


def _cache_kwargs(name: str) -> Dict[str, Any]:
    if name.startswith("lastrec") or name.startswith("smart-lastrec"):
        return dict()
    else:
        return dict(replay_log_blocksize=16)


def args_inference_replay():
    names_devices = cache_names_and_devices(
        filter_name=lambda name: not (
            name.startswith("dense") or name.startswith("h2o-orig")
        )
    )
    result = [(name, device, _cache_kwargs(name)) for name, device in names_devices]
    result += [
        (name, device, dict(_cache_kwargs(name), grace_period=10))
        for name, device in names_devices
        if split_name(name)[0] in ("h2o", "h2o-vlen", "qh2o")
    ]
    return result


@pytest.mark.parametrize(
    "cache_name, device, cache_kwargs",
    args_inference_replay(),
)
def test_inference_replay(cache_name, device, cache_kwargs):
    seed = 31415927
    torch.random.manual_seed(seed)
    dtype = torch.bfloat16
    torch.set_default_dtype(dtype)  # Set default dtype

    batch_size = 5
    n_head = 8
    n_query_groups = 4
    cache_length = 512
    head_size = 64
    vocab_size = 48
    tokens_per_chunk = [cache_length, 8, 4, 8, 2, 8, 2, 8, 8]
    seq_length = sum(tokens_per_chunk)

    layer_outputs = dict()

    def start_of_layer_hook(x: torch.Tensor, l_ix: int, tag: str):
        if l_ix == 1:
            current = layer_outputs.get(tag)
            if current is None:
                layer_outputs[tag] = x
            else:
                layer_outputs[tag] = torch.cat([current, x], dim=1)

    config = Config(
        n_layer=1,
        n_head=n_head,
        n_query_groups=n_query_groups,
        n_embd=n_head * head_size,
        block_size=seq_length,
        vocab_size=vocab_size,
        rotary_percentage=1,
    )
    params = KVCacheParams.from_config(
        config=config,
        max_batch_size=batch_size,
        cache_length=cache_length,
        dtype=dtype,
    )
    with torch.device(device):
        model = GPT(config)
    if cache_name.startswith("smart-lastrec"):
        cache_kwargs = {**cache_kwargs, **cache_kwargs_for_smart_lastrec()}
    kv_cache = create_kv_cache(
        name=cache_name,
        params=params,
        block_idx=0,
        **cache_kwargs,
    )
    use_new_kvc_code = use_new_kvcache_code(kv_cache)
    if not use_new_kvc_code:
        kv_cache.switch_replay_logging(True)
    token_idxs = torch.randint(
        low=0,
        high=vocab_size,
        size=(batch_size, seq_length),
        device=device,
    )
    print(f"{cache_name} ({cache_kwargs})")

    # Two inference runs: First with `kv_cache`, second with inference replay
    # cache based on the replay log of the first. Layer outputs, as recorded
    # by the hook, must be the same.
    for tag in ("original", "replayed"):
        model.set_start_of_layer_hook(partial(start_of_layer_hook, tag=tag))
        if tag == "original":
            model.assign_kv_caches([kv_cache])
            print("* Original inference pass")
        else:
            # Create inference replay cache. We use the buffer of `kv_cache`
            # here.
            if use_new_kvc_code:
                replay_policy = kv_cache.policy.clone_for_replay(0)
                # Force same MHA code path as original pass. During replay,
                # requires_attn_weights() returns False (positions are replayed,
                # not recomputed). This causes a different SDPA kernel, leading
                # to small bfloat16 differences. Mirroring ForTestInferenceAttnWeightsReplayCache
                # for the old code, we force True when the original policy needs
                # attn weights. pass_attn_weights is a no-op during "play" mode.
                if kv_cache.policy.requires_attn_weights():
                    replay_policy.requires_attn_weights = lambda: True
                ir_cache = GenericKVCache(
                    policy=replay_policy,
                    driver=kv_cache.driver.clone(),
                )
            else:
                replay_log = get_replay_logs(model)[0]
                kv_cache.kv_buffers.current_length = None  # Not really needed
                kwargs = dict(
                    config=config,
                    buffers=kv_cache.kv_buffers,
                    block_idx=0,
                    replay_log=replay_log,
                )
                if isinstance(get_primary_cache(kv_cache), AttnWeightsKVCache):
                    ir_cache = ForTestInferenceAttnWeightsReplayCache(**kwargs)
                else:
                    ir_cache = inference_replay_cache_factory(
                        kv_cache=kv_cache,
                        **kwargs,
                    )
            model.transformer.h[0].attn.kv_cache = ir_cache
            print("* Replay inference pass")

        with torch.no_grad():
            input_pos = 0
            y_parts = []
            for num in tokens_per_chunk:
                y_parts.append(model(token_idxs[:, input_pos : (input_pos + num)]))
                input_pos += num
            y = torch.cat(y_parts, dim=1)

    # Recorded outputs of first (and only) layer must be the same
    outputs_orig = layer_outputs.get("original")
    outputs_replayed = layer_outputs.get("replayed")
    assert outputs_orig is not None
    assert outputs_replayed is not None
    assert outputs_orig.shape == outputs_replayed.shape
    input_pos = 0
    for num in tokens_per_chunk:
        end = input_pos + num
        print(f"Comparing {input_pos}:{end}")
        torch.testing.assert_close(
            outputs_orig[:, input_pos:end, :],
            outputs_replayed[:, input_pos:end, :],
        )
        input_pos += num


def args_training_replay():
    tol_kwargs = dict(atol=0.004, rtol=0.1)
    names_devices = cache_names_and_devices(
        filter_name=lambda name: (
            split_name(name)[1] == "default"
            and split_name(name)[0] not in ("dense", "h2o-orig")
        ),
    )
    result1 = [
        (name, device, _cache_kwargs(name), tol_kwargs)
        for name, device in names_devices
    ]
    result2 = [
        (name, device, dict(_cache_kwargs(name), grace_period=10), tol_kwargs)
        for name, device in names_devices
        if split_name(name)[0] in ("h2o", "h2o-vlen")
    ]
    return result1 + result2


@pytest.mark.parametrize(
    "cache_name, device, cache_kwargs, tol_kwargs",
    args_training_replay(),
)
def test_training_replay(cache_name, device, cache_kwargs, tol_kwargs):
    seed = 31415927
    torch.random.manual_seed(seed)

    dtype = torch.bfloat16
    torch.set_default_dtype(dtype)  # Set default dtype
    batch_size = 5
    n_head = 8
    n_query_groups = 4
    cache_length = 512
    head_size = 64
    vocab_size = 48
    tokens_per_chunk = [cache_length, 8, 4, 8, 2, 8, 2, 8, 8]
    seq_length = sum(tokens_per_chunk)
    # Eager SDPA never used
    cache_kwargs = {
        **cache_kwargs,
        "use_eager_kernel": lambda kv_len, q_len: False,
    }
    layer_outputs = dict()

    def start_of_layer_hook(x: torch.Tensor, l_ix: int, tag: str):
        if l_ix == 1:
            current = layer_outputs.get(tag)
            if current is None:
                layer_outputs[tag] = x
            else:
                layer_outputs[tag] = torch.cat([current, x], dim=1)

    config = Config(
        n_layer=1,
        n_head=n_head,
        n_query_groups=n_query_groups,
        n_embd=n_head * head_size,
        block_size=seq_length,
        vocab_size=vocab_size,
        rotary_percentage=1,
    )
    params = KVCacheParams.from_config(
        config=config,
        max_batch_size=batch_size,
        cache_length=cache_length,
        dtype=dtype,
    )
    with torch.device(device):
        model = GPT(config)
    if cache_name.startswith("smart-lastrec"):
        cache_kwargs = {**cache_kwargs, **cache_kwargs_for_smart_lastrec()}
    kv_cache = create_kv_cache(
        name=cache_name,
        params=params,
        block_idx=0,
        **cache_kwargs,
    )
    use_new_kvc_code = use_new_kvcache_code(kv_cache)
    if not use_new_kvc_code:
        kv_cache.switch_replay_logging(True)
    token_idxs = torch.randint(
        low=0,
        high=vocab_size,
        size=(batch_size, seq_length),
        device=device,
    )
    print(f"{cache_name} ({cache_kwargs})")

    # Two inference runs: First with `kv_cache`, second with training replay
    # cache based on the replay log of the first. Layer outputs, as recorded
    # by the hook, must be the same.
    for tag in ("original", "replayed"):
        model.set_start_of_layer_hook(partial(start_of_layer_hook, tag=tag))
        if tag == "original":
            model.assign_kv_caches([kv_cache])
            print("* Original inference pass")
        else:
            # Create training replay cache. We use the buffer of `kv_cache`
            # here.
            if use_new_kvc_code:
                tr_cache = GenericKVCache(
                    policy=kv_cache.policy.clone_for_replay(0),
                    driver=TrainingReplayKVCacheDriver(
                        config=config,
                        batch_size=batch_size,
                        cache_length=cache_length,
                        start_input_pos=0,
                        layer_idx=0,
                        first_chunk_idx=0,
                        num_chunks=len(tokens_per_chunk),
                        node_annotations=None,
                        mha=kv_cache.driver.mha,
                    ),
                )
            else:
                replay_log = get_replay_logs(model)[0]
                tr_cache = TrainingAttnWeightsReplayCache(
                    config=config,
                    batch_size=batch_size,
                    cache_length=cache_length,
                    replay_log=replay_log,
                    start_input_pos=0,
                    layer_idx=0,
                    num_chunks=len(tokens_per_chunk),
                    node_annotations=None,
                )
            model.transformer.h[0].attn.kv_cache = tr_cache
            print("* Replay inference pass")

        with torch.no_grad():
            input_pos = 0
            y_parts = []
            for num in tokens_per_chunk:
                y_parts.append(model(token_idxs[:, input_pos : (input_pos + num)]))
                input_pos += num
            y = torch.cat(y_parts, dim=1)

    # Recorded outputs of first (and only) layer must be the same
    outputs_orig = layer_outputs.get("original")
    outputs_replayed = layer_outputs.get("replayed")
    assert outputs_orig is not None
    assert outputs_replayed is not None
    assert outputs_orig.shape == outputs_replayed.shape
    input_pos = 0
    for num in tokens_per_chunk:
        end = input_pos + num
        print(f"Comparing {input_pos}:{end}")
        torch.testing.assert_close(
            outputs_orig[:, input_pos:end, :],
            outputs_replayed[:, input_pos:end, :],
            **tol_kwargs,
        )
        input_pos = end
