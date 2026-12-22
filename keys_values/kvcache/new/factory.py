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
from dataclasses import replace
from typing import List, Any, Dict, Optional, Tuple, Union

import torch

from keys_values.attention import MultiHeadSelfAttention
from keys_values.config import Config
from keys_values.constants import DEFAULT_PAD_ID
from keys_values.kvcache.base import KVCache, KVCacheParams
from keys_values.kvcache.buffers import (
    KVCacheBuffersParams,
    DefaultKVCacheBuffers,
    KVCacheBuffers,
)
from keys_values.kvcache.consts import split_name, SUPPORTED_QUANTIZERS
from keys_values.kvcache.new import (
    GenericKVCache,
    KVCacheDriverWithBuffers,
    DenseKVCachePolicy,
    LastRecentlyInsertedKVCachePolicy,
    SmartInitialLastRecentlyInsertedKVCachePolicy,
    H2OKVCachePolicy,
    VLengthH2OKVCachePolicy,
    QuantizedH2OKVCachePolicy,
    QuantizedVLengthH2OKVCachePolicy,
    H2OOriginalKVCachePolicy,
)
from keys_values.kvcache.new.driver import DefaultKVCacheDriver
from keys_values.kvcache.new.qh2o import (
    DEFAULT_COMBINATION_CONSTANT,
    DEFAULT_SCRATCH_BLOCKSIZE,
)
from keys_values.kvcache.offloading import KVCacheOffloader
from keys_values.kvcache.quant_buffers import (
    get_quant_kwargs,
    create_quantized_kv_buffers,
    QuantizedKVCacheBuffers,
    DequantizedKVCacheBuffers,
    create_testing_kv_buffers,
)
from keys_values.model import GPT

SUPPORTED_POLICIES = {
    "dense": DenseKVCachePolicy,
    "lastrec": LastRecentlyInsertedKVCachePolicy,
    "smart-lastrec": SmartInitialLastRecentlyInsertedKVCachePolicy,
    "h2o": H2OKVCachePolicy,
    "h2o-vlen": VLengthH2OKVCachePolicy,
    "qh2o": QuantizedH2OKVCachePolicy,
    "qh2o-vlen": QuantizedVLengthH2OKVCachePolicy,
    "h2o-orig": H2OOriginalKVCachePolicy,
}

SUPPORTED_CACHE_NAMES = [
    f"{name}-{quant}"
    for quant in SUPPORTED_QUANTIZERS.keys()
    for name in SUPPORTED_POLICIES.keys()
    if quant != "default" or "qh2o" not in name
]


def _extract_policy_kwargs(
    cname: str,
    cache_kwargs: Dict[str, Any],
) -> Dict[str, Any]:
    names_and_defaults: List[Tuple[str, Any, bool]] = [
        ("use_replay_logging", True, False)
    ]
    if cname == "lastrec":
        names_and_defaults.append(("init_grace_tokens", None, False))
    elif cname == "smart-lastrec":
        names_and_defaults.extend(
            [
                ("tokenizer", None, True),
                ("end_initial_regex", None, True),
                ("max_initial_fraction", None, True),
                ("max_batch_size", None, True),
                ("include_end_string", True, False),
                ("pad_id", DEFAULT_PAD_ID, False),
                ("range_is_prefix", True, False),
            ]
        )
    elif cname != "dense":
        if cname != "h2o-orig":
            names_and_defaults.extend(
                [
                    ("grace_period", 0, False),
                    ("detach_attn_weights", False, False),
                    ("keep_initial_fraction", None, False),
                    ("max_chunk_size", None, False),
                    ("normalize_scores", False, False),
                ]
            )
            if cname.startswith("qh2o"):
                names_and_defaults.extend(
                    [
                        ("normalize_scores", False, False),
                        ("combination_constant", DEFAULT_COMBINATION_CONSTANT, False),
                        ("scratch_blocksize", DEFAULT_SCRATCH_BLOCKSIZE, False),
                    ]
                )
            else:
                names_and_defaults.append(("max_batch_size", None, True))
        else:
            names_and_defaults.append(("max_batch_size", None, True))

    result = dict()
    for name, defval, mandatory in names_and_defaults:
        if name in cache_kwargs:
            result[name] = cache_kwargs[name]
        elif mandatory:
            raise ValueError(
                f"Policy parameter '{name}' is mandatory, but not in cache_kwargs"
            )
        else:
            result[name] = defval
    return result


def _extract_driver_kwargs(cache_kwargs: Dict[str, Any]) -> Dict[str, Any]:
    names_and_defaults: List[Tuple[str, Any, bool]] = [
        ("mha", None, False),
        ("pos_encoding", None, False),
        ("sdpa_kernels", None, False),
        ("use_eager_sdpa_always", False, False),
        ("tmp_array_limit_gb", None, False),
        ("use_eager_kernel", None, False),
        ("use_eager_sdpa_always", False, False),
        ("filter_sdpa_kernels", True, False),
        ("flexatt_args", None, False),
        ("sort_if_3d", True, False),
        ("use_flashinfer", True, False),
        ("use_flexattn_for_prefill", False, False),
    ]
    result = dict()
    for name, defval, mandatory in names_and_defaults:
        if name in cache_kwargs:
            result[name] = cache_kwargs[name]
        elif mandatory:
            raise ValueError(
                f"Driver parameter '{name}' is mandatory, but not in cache_kwargs"
            )
        else:
            result[name] = defval
    return result


class KVCacheFactory:
    """
    Factory for KV caches for a GPT model. Creates a list of :class:`KVCache`
    objects, one for each layer of the model.

    Supported caches have names in :const:`SUPPORTED_CACHES`. The postfix
    determines the type of buffers:

    - "default": Normal storage, no quantization
    - "torch-quantized4": Default PyTorch 4-bit quantization
    - "torch-quantized8": Default PyTorch 8-bit quantization
    - "bnb-quantized4": Bitsandbytes 4-bit quantization (does not work for
      every hardware)
    - "bnb-quantized8": Bitsandbytes 8-bit quantization (does not work for
      every hardware)

    The prefix determines the type of cache:

    - "dense": :class:`DenseKVCache`, store all KV tensors up to max size
    - "lastrec": :class:`LastRecentlyInsertedKVCache`, store the last recently
      inserted `cache_length` KV tensors
    - "h2o": :class:`H2OKVCache`, use (improved) H2O criterion for eviction
      decisions
    - "h2o-vlen": Variant of H2O, which takes length of V vectors into account
    - "qh2o": :class:`QuantizedH2OKVCache`, use (improved) q-H2O (or Q-Hitter)
      criterion for eviction decisions. Only with quantized buffers
    - "qh2o-vlen": Variant of q-H2O, which takes length of V vectors into
      account. Only with quantized buffers
    - "h2o-orig": :class:`H2OOriginalKVCache`. Corresponds to the original H2O
      publication. Not recommended, only for comparisons
    """

    @staticmethod
    def create_single(
        name: str,
        config: Config,
        max_batch_size: int,
        cache_length: int,
        block_idx: int,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
        cache_kwargs: Optional[Dict[str, Any]] = None,
    ) -> KVCache:
        """
        Args:
            name: Determines cache and buffers type, must be in
                :const:`SUPPORTED_CACHES`
            config: Model configuration
            max_batch_size: Maximum batch size for caches
            cache_length: Number of slots in caches
            block_idx: Index of block (or layer) in model
            device: Device for cache objects. If not given, this is determined
                with first usage
            dtype: Data type for cache buffers (de-quantized). Must be given
                for quantized buffers
            cache_kwargs: Additional keyword arguments for cache creation

        Returns:
            KV cache object

        """
        params = KVCacheParams(
            max_batch_size=max_batch_size,
            n_query_groups=config.n_query_groups,
            cache_length=cache_length,
            head_size=config.head_size,
            n_head=config.n_head,
            dtype=dtype,
        )
        if cache_kwargs is None:
            cache_kwargs = dict()
        max_num_ranges = cache_kwargs.get("max_num_ranges")
        if max_num_ranges is not None:
            cache_kwargs.pop("max_num_ranges")
        cname, qname = split_name(name)
        if qname == "default":
            buffers_kwargs = KVCacheDriverWithBuffers.extract_default_buffers_kwargs(
                cache_kwargs
            )
            buffers = KVCacheDriverWithBuffers.create_default_buffers(
                config=config,
                max_batch_size=max_batch_size,
                cache_length=cache_length,
                device=device,
                dtype=dtype,
                **buffers_kwargs,
            )
        else:
            buffers, cache_kwargs = create_single_quantized_buffer(
                params,
                cache_length,
                max_num_ranges,
                block_idx,
                qname,
                device,
                dtype,
                cache_kwargs,
            )
        cache_kwargs["max_batch_size"] = max_batch_size
        if not cname.startswith("qh2o"):
            policy = SUPPORTED_POLICIES[cname](
                config=config,
                cache_length=cache_length,
                **_extract_policy_kwargs(cname, cache_kwargs),
            )
        else:
            if qname == "default":
                raise ValueError(
                    f"name = {name} invalid. Policy {cname} needs quantized buffer"
                )
            policy = SUPPORTED_POLICIES[cname](
                config=config,
                kv_buffers=buffers,
                **_extract_policy_kwargs(cname, cache_kwargs),
            )

        driver = KVCacheDriverWithBuffers(
            config=config,
            buffers=buffers,
            block_idx=block_idx,
            **_extract_driver_kwargs(cache_kwargs),
        )
        return GenericKVCache(policy=policy, driver=driver)

    @staticmethod
    def create(
        gpt_model: GPT,
        name: str,
        max_batch_size: int,
        cache_length: Union[int, List[int]],
        start: int = 0,
        end: Optional[int] = None,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
        cache_kwargs: Optional[Dict[str, Any]] = None,
        for_testing: bool = False,
    ) -> List[KVCache]:
        """
        By default, caches are created for all layers of the model. A subrange
        `range(start, end)` can be chosen, for example if not all layers should
        use the same `name`.

        Args:
            gpt_model: GPT model for which KV caches are to be created
            name: Determines cache and buffers type, must be in
                :const:`SUPPORTED_CACHES`
            max_batch_size: Maximum batch size for caches
            cache_length: Number of slots in caches. Can be different for
                different caches
            start: Caches are created for layers in `range(start, end)`
            end: Caches are created for layers in `range(start, end)`
            device: Device for cache objects. If not given, this is determined
                with first usage
            dtype: Data type for cache buffers (de-quantized). If not given,
                this is determined with first usage
            cache_kwargs: Additional keyword arguments for cache creation
            for_testing: If `True` and quantized buffers are used, we create
                :class:`TestingKVCacheBuffers` instead. This is only used
                for unit testing

        Returns:
            KV cache objects

        """
        config = gpt_model.config
        if end is None:
            end = config.n_layer
        if not (0 <= start < end <= config.n_layer):
            raise ValueError(
                f"start={start}, end={end}, must be 0 <= start < end <= {config.n_layer}"
            )
        num_layers = end - start
        if cache_kwargs is None:
            cache_kwargs = dict()
        if not isinstance(cache_length, list):
            cache_length = [cache_length] * num_layers
        elif len(cache_length) == 1:
            cache_length = [cache_length[0]] * num_layers
        elif len(cache_length) != num_layers:
            raise ValueError(
                f"len(cache_length) = {len(cache_length)}, must be 1 or {num_layers}"
            )
        if not all(x > 0 for x in cache_length):
            raise ValueError(
                f"cache_length = {cache_length}, must contain only positive integers"
            )

        max_num_ranges = cache_kwargs.get("max_num_ranges")
        if max_num_ranges is not None:
            cache_kwargs.pop("max_num_ranges")
        cname, qname = split_name(name)
        if qname == "default":
            buffers_kwargs = KVCacheDriverWithBuffers.extract_default_buffers_kwargs(
                cache_kwargs
            )
            buffers_list = [
                KVCacheDriverWithBuffers.create_default_buffers(
                    config=config,
                    max_batch_size=max_batch_size,
                    cache_length=c_len,
                    device=device,
                    dtype=dtype,
                    **buffers_kwargs,
                )
                for c_len in cache_length
            ]
        else:
            buffers_list, cache_kwargs = create_multiple_quantized_buffers(
                config,
                qname,
                max_batch_size,
                cache_length,
                max_num_ranges,
                start,
                device,
                dtype,
                cache_kwargs,
                for_testing=for_testing,
            )
        cache_kwargs["max_batch_size"] = max_batch_size
        kv_caches = []
        policy_kwargs = _extract_policy_kwargs(cname, cache_kwargs)
        for i, (buffers, c_len) in enumerate(zip(buffers_list, cache_length)):
            policy = SUPPORTED_POLICIES[cname](
                config=config,
                cache_length=c_len,
                **policy_kwargs,
            )
            driver = KVCacheDriverWithBuffers(
                config=config,
                buffers=buffers,
                block_idx=i + start,
                **_extract_driver_kwargs(cache_kwargs),
            )
            kv_caches.append(GenericKVCache(policy=policy, driver=driver))

        return kv_caches

    @staticmethod
    def create_cpu_offloading(
        gpt_model: GPT,
        name: str,
        max_batch_size: int,
        cache_length: int,
        dtype: torch.dtype,
        device: Optional[torch.device] = None,
        cache_kwargs: Optional[Dict[str, Any]] = None,
        verbose: bool = False,
    ) -> Tuple[List[KVCache], KVCacheOffloader]:
        """
        Same as :meth:`create`, but with CPU offloading of KV cache buffers.
        This is currently available only if:

        - All caches have the same length
        - Ranges over caches of all layers
        - KV cache buffers are quantized

        Args:
            gpt_model: GPT model for which KV caches are to be created
            name: Determines cache and buffers type, must be in
                :const:`SUPPORTED_CACHES`. Buffers must be quantized.
            max_batch_size: Maximum batch size for caches
            cache_length: Number of slots in caches. Must be the same for
                all caches
            dtype: Data type for cache buffers (de-quantized)
            device: Device for cache objects. If not given, this is determined
                with first usage
            cache_kwargs: Additional keyword arguments for cache creation

        Returns:
            KV cache objects, offloading manager

        """
        config = gpt_model.config
        cname, qname = split_name(name)
        if qname == "default":
            raise ValueError(
                f"name = {name}: Offloading does not support default buffers, must be quantized"
            )
        if cname not in SUPPORTED_POLICIES:
            raise ValueError(f"name = {name}: Policy is not supported")

        max_num_ranges = cache_kwargs.get("max_num_ranges")
        if max_num_ranges is not None:
            cache_kwargs.pop("max_num_ranges")
        allocate_buffers = cache_kwargs.get("allocate_buffers")
        if allocate_buffers is not None:
            cache_kwargs.pop("allocate_buffers")
        else:
            allocate_buffers = False
        dequant_kwargs = dict(max_num_ranges=max_num_ranges)
        offloader = KVCacheOffloader(
            config=config,
            cache_length=cache_length,
            max_batch_size=max_batch_size,
            qname=qname,
            dtype=dtype,
            device=device,
            cache_kwargs=cache_kwargs,
            dequant_kwargs=dequant_kwargs,
            allocate_buffers=allocate_buffers,
            verbose=verbose,
        )
        cache_kwargs["max_batch_size"] = max_batch_size
        policy_kwargs = _extract_policy_kwargs(cname, cache_kwargs)
        kv_caches = [
            GenericKVCache(
                policy=SUPPORTED_POLICIES[cname](
                    config=config,
                    cache_length=cache_length,
                    **policy_kwargs,
                ),
                driver=KVCacheDriverWithBuffers(
                    config=config,
                    buffers=buffers,
                    block_idx=i,
                    **_extract_driver_kwargs(cache_kwargs),
                ),
            )
            for i, buffers in enumerate(offloader.cache_buffers)
        ]
        return kv_caches, offloader

    @staticmethod
    def supported_names() -> List[str]:
        return SUPPORTED_CACHE_NAMES

    @staticmethod
    def size_estimate(
        model_or_caches: Union[GPT, List[KVCache]],
    ) -> Tuple[int, Dict[str, int]]:
        """
        Args:
            model_or_caches: GPT model or list of KV caches (one per layer).
                For a model, we use its KV caches

        Returns:
            num_bits_total, bits_by_part (unit is bit)

        """
        caches = KVCacheFactory._get_caches(model_or_caches)
        num_bits_total = 0
        bits_by_part = dict()
        for layer_no, cache in enumerate(caches):
            total_sz, dct_sz = cache.size_estimate()
            num_bits_total += total_sz
            for k, v in dct_sz.items():
                bits_by_part[f"layer{layer_no}_{k}"] = v
        buffers_first = caches[0].kv_buffers
        if isinstance(buffers_first, QuantizedKVCacheBuffers):
            total_sz, dct_sz = buffers_first.dequant_buffers.size_estimate()
            num_bits_total += total_sz
            for k, v in dct_sz.items():
                bits_by_part[f"dequant_" + k] = v
        return num_bits_total, bits_by_part

    @staticmethod
    def size_estimate_apriori(
        name: str,
        config: Config,
        max_batch_size: int,
        cache_length: int,
        dtype: torch.dtype,
        cache_kwargs: Optional[Dict[str, Any]] = None,
    ) -> Tuple[int, Dict[str, int]]:
        if dtype is None:
            raise ValueError("dtype must be specified")
        params = KVCacheParams(
            max_batch_size=max_batch_size,
            n_query_groups=config.n_query_groups,
            cache_length=cache_length,
            head_size=config.head_size,
            n_head=config.n_head,
            dtype=dtype,
        )
        n_layers = config.n_layer
        if cache_kwargs is None:
            cache_kwargs = dict()

        cname, qname = split_name(name)
        policy_type = SUPPORTED_POLICIES.get(cname)
        if policy_type is not None:
            kwargs = dict()
            quantized_buffer = False
            if qname == "default":
                kwargs["buffer_type"] = DefaultKVCacheBuffers
            else:
                kwargs["buffer_type"] = QuantizedKVCacheBuffers
                quantized_buffer = True
                quant_kwargs, quantizer_type, cache_kwargs = get_quant_kwargs(
                    params,
                    qname,
                    cache_kwargs,
                )
                kwargs["quantizer_type"] = quantizer_type
                # Extra arguments going to the cache buffer
                kwargs.update(quant_kwargs)
            total_sz, dct_sz = policy_type.size_estimate_apriori(params, **kwargs)
            _total_sz, _dct_sz = KVCacheDriverWithBuffers.size_estimate_apriori(
                params, **kwargs
            )
            total_sz += _total_sz
            dct_sz.update(_dct_sz)
            num_bits_total = total_sz * n_layers
            # Note: Only one entry for all layers, they are all the same
            bits_by_part = {"layer_" + k: v * n_layers for k, v in dct_sz.items()}
            if quantized_buffer:
                total_sz, dct_sz = DequantizedKVCacheBuffers.size_estimate_apriori(
                    params=KVCacheBuffersParams.from_params(params),
                    cache_length=cache_length,
                )
                num_bits_total += total_sz
                bits_by_part.update({"dequant_" + k: v for k, v in dct_sz.items()})
            return num_bits_total, bits_by_part
        else:
            raise ValueError(f"name = {name} not supported")

    @staticmethod
    def needs_attn_weights(name: str) -> bool:
        return name.startswith("h2o") or name.startswith("qh2o")

    @staticmethod
    def _get_caches(model_or_caches: Union[GPT, List[KVCache]]) -> List[KVCache]:
        if isinstance(model_or_caches, GPT):
            caches = model_or_caches.get_kv_caches()
            if any(cache is None for cache in caches):
                raise IndexError(
                    "Some layers of model do not have a cache. Run 'assign_kv_cache' or 'set_kv_cache' first."
                )
        else:
            caches = model_or_caches
        return caches


def create_single_quantized_buffer(
    params: KVCacheParams,
    cache_length: int,
    max_num_ranges: int,
    block_idx: int,
    qname: str,
    device: Optional[torch.device],
    dtype: Optional[torch.dtype],
    cache_kwargs: Dict[str, Any],
) -> Tuple[QuantizedKVCacheBuffers, Dict[str, Any]]:
    cache_params = KVCacheBuffersParams.from_params(params)
    if dtype is None:
        raise ValueError(f"dtype must be given for quantized cache buffers ({qname})")
    if device is not None:
        cache_params = replace(cache_params, device=device)
    allocate_buffers = cache_kwargs.get("allocate_buffers")
    if allocate_buffers is not None:
        cache_kwargs.pop("allocate_buffers")
    else:
        allocate_buffers = False
    dequant_buffers = DequantizedKVCacheBuffers(
        params=cache_params,
        cache_length=cache_length,
        max_num_ranges=max_num_ranges,
    )
    quant_kwargs, quantizer_type, cache_kwargs = get_quant_kwargs(
        params,
        qname,
        cache_kwargs,
    )
    quant_kwargs["allocate_buffers"] = allocate_buffers
    quant_kwargs["device"] = device
    buffers = QuantizedKVCacheBuffers(
        quantizer_k=quantizer_type(**quant_kwargs),
        quantizer_v=quantizer_type(**quant_kwargs),
        dequant_buffers=dequant_buffers,
        debug_label=f"block{block_idx}",
    )
    return buffers, cache_kwargs


def create_multiple_quantized_buffers(
    config: Config,
    qname: str,
    max_batch_size: int,
    cache_length: Union[int, List[int]],
    max_num_ranges: int,
    start: int,
    device: Optional[torch.device],
    dtype: Optional[torch.dtype],
    cache_kwargs: Dict[str, Any],
    for_testing: bool,
) -> Tuple[List[QuantizedKVCacheBuffers], Dict[str, Any]]:
    if dtype is None:
        raise ValueError(f"dtype must be given for quantized cache buffers ({qname})")
    cache_params = KVCacheParams(
        max_batch_size=max_batch_size,
        n_query_groups=config.n_query_groups,
        cache_length=42,  # will be replaced
        head_size=config.head_size,
        n_head=config.n_head,
        dtype=dtype,
    )
    allocate_buffers = cache_kwargs.get("allocate_buffers")
    if allocate_buffers is not None:
        cache_kwargs.pop("allocate_buffers")
    else:
        allocate_buffers = False
    dequant_kwargs = dict(max_num_ranges=max_num_ranges)
    if not for_testing:
        quant_buffers = create_quantized_kv_buffers(
            qname=qname,
            cache_lengths=cache_length,
            cache_params=cache_params,
            cache_kwargs=cache_kwargs,
            dequant_kwargs=dequant_kwargs,
            allocate_buffers=allocate_buffers,
            device=device,
            first_block_idx=start,
        )
    else:
        quant_buffers = create_testing_kv_buffers(
            cache_lengths=cache_length,
            cache_params=cache_params,
            dequant_kwargs=dequant_kwargs,
            allocate_buffers=allocate_buffers,
            device=device,
            first_block_idx=start,
        )
    return quant_buffers, cache_kwargs


def extract_buffers(cache: KVCache) -> Optional[KVCacheBuffers]:
    from keys_values.kvcache.basics import KVCacheWithBuffers

    result = None
    if isinstance(cache, GenericKVCache):
        driver = cache.driver
        if isinstance(driver, KVCacheDriverWithBuffers):
            result = driver.kv_buffers
    elif isinstance(cache, KVCacheWithBuffers):
        result = cache.kv_buffers
    return result


def extract_mha(kv_cache: KVCache) -> Optional[MultiHeadSelfAttention]:
    from keys_values.kvcache.new.generic_cache import GenericKVCache
    from keys_values.kvcache.base import DefaultKVCache

    result = None
    if isinstance(kv_cache, GenericKVCache):
        driver = kv_cache.driver
        if isinstance(driver, DefaultKVCacheDriver):
            result = driver.mha
    elif isinstance(kv_cache, DefaultKVCache):
        result = kv_cache.mha
    return result


def has_allocated_kv_cache_buffers(cache: KVCache) -> bool:
    buffers = extract_buffers(cache)
    return False if buffers is None else buffers.buffers_are_allocated


def deallocate_kv_cache_buffers(caches: List[KVCache]):
    """
    Deallocates buffers of KV caches in `caches`. Use this to free up GPU memory
    once the caches are not needed for the moment (buffers are reallocated on
    first usage), but also in preparation of cloning the caches on a different
    device (this works only if buffers are deallocated).

    """
    for cache in caches:
        if cache is None:
            continue
        buffers = extract_buffers(cache)
        if buffers is not None:
            buffers.deallocate()
            # Deallocate associated :class:`DequantizedKVCacheBuffers` buffers
            # as well. They may be shared by several entries in `caches`, but
            # calling :meth:`deallocate` multiple times is fine.
            if isinstance(buffers, QuantizedKVCacheBuffers):
                buffers.dequant_buffers.deallocate()


def deallocate_kv_cache_buffers_of_model(gpt_model: GPT):
    """
    Deallocates buffers of KV caches associated with `model`. Use this to free
    up GPU memory once the caches are not needed for the moment (buffers are
    reallocated on first usage), but also in preparation of cloning the caches
    on a different device (this works only if buffers are deallocated).

    """
    deallocate_kv_cache_buffers(gpt_model.get_kv_caches())


def get_grace_period(cache: KVCache) -> int:
    """
    Information needed in :class:`CellComputationAutogradHooks`.

    TODO: Flaw in design, need to refactor
    :class:`CellComputationAutogradHooks`, which must not depend on specifics
    of certain KV caches.

    """
    from keys_values.kvcache.attn_weights import AttnWeightsKVCache

    if isinstance(cache, GenericKVCache):
        return getattr(cache.policy, "grace_period", 0)
    elif isinstance(cache, AttnWeightsKVCache):
        return cache.grace_period
    else:
        return 0


LASTREC_REMKEYS = ("init_grace_tokens",)

SMART_LASTREC_REMKEYS = (
    "end_initial_regex",
    "include_end_string",
    "max_initial_fraction",
    "tokenizer",
    "range_is_prefix",
)

ATTN_WEIGHTS_REMKEYS = (
    "detach_attn_weights",
    "grace_period",
    "keep_initial_fraction",
    "max_chunk_size",
    "replay_log_blocksize",
)

H2O_REMKEYS = ("normalize_scores",)

QH2O_REMKEYS = (
    "combination_constant",
    "scratch_blocksize",
)

REMOVE_KEYS = {
    "dense": LASTREC_REMKEYS
    + SMART_LASTREC_REMKEYS
    + ATTN_WEIGHTS_REMKEYS
    + H2O_REMKEYS
    + QH2O_REMKEYS,
    "lastrec": SMART_LASTREC_REMKEYS
    + ATTN_WEIGHTS_REMKEYS
    + H2O_REMKEYS
    + QH2O_REMKEYS,
    "smart-lastrec": LASTREC_REMKEYS
    + ATTN_WEIGHTS_REMKEYS
    + H2O_REMKEYS
    + QH2O_REMKEYS,
    "h2o": LASTREC_REMKEYS + SMART_LASTREC_REMKEYS + QH2O_REMKEYS,
    "h2o-vlen": LASTREC_REMKEYS + SMART_LASTREC_REMKEYS + QH2O_REMKEYS,
    "qh2o": LASTREC_REMKEYS + SMART_LASTREC_REMKEYS,
    "qh2o-vlen": LASTREC_REMKEYS + SMART_LASTREC_REMKEYS,
    "h2o-orig": LASTREC_REMKEYS
    + SMART_LASTREC_REMKEYS
    + ATTN_WEIGHTS_REMKEYS
    + H2O_REMKEYS
    + QH2O_REMKEYS,
}


def cleanup_cache_kwargs(
    cname: str,
    cache_kwargs: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    if cache_kwargs is None:
        return dict()
    rem_keys = REMOVE_KEYS[cname]
    return {k: v for k, v in cache_kwargs.items() if k not in rem_keys}
