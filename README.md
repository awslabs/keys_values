# KeysAndValues: Efficient Language Model Inference, Fine-tuning, and Key-value Caching

This library provides implementations of advanced key-value caching for
efficient long context inference and fine-tuning with large language models.
It sits on top of [LitGPT](https://github.com/Lightning-AI/litgpt/tree/main).

The library is primarily intended for research and evaluation. Using it as part
of a production system will require substantial extra efforts.


## What's New (Release 0.2.0)?

* Technical report on novelties released: [arxiv](https://arxiv.org/abs/2608.19920)
* New scaled dot product attention kernels returning attention weights (major
  speed-up of H2O cache strategies)
  - Add FlashInfer CUDA kernels and Triton score-sum for efficient attention weight computation
  - Baseline SDPA returning attention weights, calling FlexAttention 2x ([#78](https://github.com/awslabs/keys_values/pull/78))
  - More tests for FlashInfer SDPA ([#113](https://github.com/awslabs/keys_values/pull/113))
* CPU offloading of (quantized) KV cache buffers ([#47](https://github.com/awslabs/keys_values/pull/47))
* Substantial speed-ups by improvement in CPU--GPU memory transfer
  ([#63](https://github.com/awslabs/keys_values/pull/63),
  [#120](https://github.com/awslabs/keys_values/pull/120),
  [#67](https://github.com/awslabs/keys_values/pull/67),
  [#118](https://github.com/awslabs/keys_values/pull/118))
* Improved evaluation scripts
  - Modernize `longcontext_eval` script (no more Fabric; [#39](https://github.com/awslabs/keys_values/pull/39))
  - Code for supporting sample-based metrics for evaluation ([#81](https://github.com/awslabs/keys_values/pull/81))
  - New evaluation script which iterates over several setups ([#106](https://github.com/awslabs/keys_values/pull/106))
  - Evaluation scripts can also write generated samples to files ([#114](https://github.com/awslabs/keys_values/pull/114))
  - Refactor evaluation script so it can run with baseline checkpoints ([#123](https://github.com/awslabs/keys_values/pull/123))
* Store training state and resume training from stored state. Fix bug in `SFTDataset.__getitem__` ([#103](https://github.com/awslabs/keys_values/pull/103))
* Speed-ups by kernel fusion ([#105](https://github.com/awslabs/keys_values/pull/105))


## Table of Contents

* [Getting Started](#getting-started)
* [Example: Long Context Fine-tuning on Helmet](#example-long-context-fine-tuning-on-helmet)
* [Long Context Inference](#long-context-inference)
  - [Speculative Decoding](#speculative-decoding)
  - [Fast Single-Token Inference](#fast-single-token-inference)
* [Long Context Fine-tuning](#long-context-fine-tuning)
* [Evaluation of Fine-tuned Models](#evaluation-of-fine-tuned-models)
* [Implementing New KV Cache Policies](#implementing-new-kv-cache-policies)
* [Profiling GPU Memory and Runtime](#profiling-gpu-memory-and-runtime)
* [Publications](#publications)


## Getting Started

We depend on `LitGPT` and inherits its dependencies. Depending on what you plan
to do, you can:

* Install `LitGPT` via `pip`: In case you do not plan to modify `LitGPT` code.
* Install `LitGPT` from source: In case your project includes modifying `LitGPT`
  as well. If you are not sure, choose this path.

### Install `LitGPT` via `pip`

It is best to create a virtual environment:

```bash
git clone https://github.com/awslabs/keys_values.git
python3 -m venv keyval_venv
. keyval_venv/bin/activate
pip install --upgrade pip
pip install 'litgpt[all,test,extra]'
cd keys_values
pip install -e .
```

Run the tests in order to check whether the installation worked:

```bash
pytest test/
```

### Install `LitGPT` from source

First, install `LitGPT` from source:

```bash
git clone git@github.com:Lightning-AI/litgpt.git
cd litgpt
git checkout main
```

If you plan to modify their code beyond simple changes, it may be better to create
a fork. Next, you need to create a virtual environment:

```bash
python3 -m venv keyval_venv
. keyval_venv/bin/activate
pip install --upgrade pip
cd ${LITGPT_PATH}
pip install -e .[all,test,extra]
cd ${KEYS_VALUES_PATH}
pip install -e .
```

Here, replace `${LITGPT_PATH}` with the source path of `LitGPT` and
`${KEYS_VALUES_PATH}` with the source path of `keys_values`.

Run the tests in order to check whether the installation worked:

```bash
cd ${KEYS_VALUES_PATH}
pytest test/
```

### FlashInfer CUDA Extension

The library uses vendored FlashInfer CUDA kernels combined with a Triton
score-sum kernel for attention weight computation in order to support KV cache
policies such as H2O. This must be built after installing the package.

**Prerequisites:**
* NVIDIA GPU with compute capability >= 8.0 (A100, H100, etc.)
* CUDA toolkit
* PyTorch with CUDA support (Triton is bundled with PyTorch)

**Build steps** (run after `pip install -e .`):

```bash
cd ${KEYS_VALUES_PATH}
pip install flashinfer-python
python build_ext.py
```

To verify the build worked:

```bash
pytest test/test_flashinfer_wrapper.py
```

### Installation with CUDA 12.8

The following installation works if you are bound to use CUDA 12.8. Note that
this includes the FlashInfer extension.

```bash
git clone https://github.com/awslabs/keys_values.git
python3 -m venv keyval_venv
. keyval_venv/bin/activate
pip install --upgrade pip
pip install torch==2.10.0 torchmetrics==1.8.2 torchvision==0.25.0
echo "torch==2.10.0" >constraints.txt
pip install flashinfer-python==0.6.7 -c constraints.txt
rm constraints.txt
pip install 'litgpt[all,test,extra]'
cd keys_values
pip install -e .
python build_ext.py
```


## Example: Long Context Fine-tuning on Helmet

This example runs on a single `Nvidia A 100` GPU with 40 GB of RAM.

```bash
cd ${KEYS_VALUES_PATH}
python3 keys_values/__main__.py finetune_long_lora \
    Qwen/Qwen3-4B-Instruct-2507 \
    --out_dir /home/ubuntu/out/finetune/longcontext_lora \
    --data Helmet \
        --data.dataset_key trec_coarse \
        --data.max_length 128k \
        --data.metadata_dir /home/ubuntu/out/finetune/longcontext_lora/data \
    --precision bf16-true \
    --verbose some \
    --kv_cache.name h2o-torch-quantized8 \
        --kv_cache.cache_length 16384 \
        --kv_cache.chunk_size 1024 \
    --train.save_interval 10 \
        --train.micro_batch_size 4 \
    --eval.interval 10 \
    --optimizer.name AdamW \
        --optimizer.learning_rate 0.0005
```

What is happening here?

* `finetune_long_lora`: Default fine-tuning script for `LoRA`
* `--out_dir`: Path for results. For example, checkpoints are written to
  directories `step-000010`, `step-000020`, ... below this path (due to
  `--train.save_interval 10`, checkpoints are written every 10 iterations).
* `--data Helmet`: Using the `Helmet` benchmark with its data loaders.
  `--data.dataset_key trec_coarse` selects one Helmet dataset.
  `--data.max_length 128k` ensures that sequences are close to 128k tokens.
  `--data.metadata_dir` stores metadata information about the dataset, which
  saves time the next time this dataset is chosen.
* `--kv_cache.name h2o-default` selects the KV cache policy (`h2o`) and its
  buffer strategy (`default` -- no quantization).
  `--kv_cache.cache_length` sets the cache length (number of slots). Inference
  with batches at most this length are done exactly with a single forward
  pass.
  `--kv_cache.chunk_size` sets the chunk size. Sequences are processed in
  chunks of size `cache_length, chunk_size, chunk_size, ...`, the first is
  called the *prefill* chunk.
* `--train.micro_batch_size` sets the batch size for forward and backward
  computations. The global batch size depends on how many devices are being
  used.
* `--train.save_interval`: The training scripts store checkpoints each K
  training updates. These can be used for test set evaluations, or also for
  restarting a stopped run.
* `--eval.interval`: The scripts run evaluation on a validation set each K
  training updates (the development set is split into training and
  validation). Can be used to monitor training progress and to select the
  best performing checkpoints afterwards.

If you use an AWS `p4d.24xlarge` instance, you can use 8 A 100 GPUs in parallel.
Modifying the CLI command above like runs training with a global batch size
of 32:

```bash
cd ${KEYS_VALUES_PATH}
python3 keys_values/__main__.py finetune_long_lora \
    Qwen/Qwen3-4B-Instruct-2507 \
    --out_dir /home/ubuntu/out/finetune/longcontext_lora \
    --devices 8 \
    --data Helmet \
        --data.dataset_key trec_coarse \
        --data.max_length 128k \
        --data.metadata_dir /home/ubuntu/out/finetune/longcontext_lora/data \
    --precision bf16-true \
    --verbose some \
    --kv_cache.name h2o-torch-quantized8 \
        --kv_cache.cache_length 16384 \
        --kv_cache.chunk_size 1024 \
    --train.save_interval 10 \
        --train.micro_batch_size 4 \
    --eval.interval 10 \
    --optimizer.name AdamW \
        --optimizer.learning_rate 0.0005
```

### What's Next?

* Try increasing `kv_cache.cache_length` and `kv_cache.chunk_size`. They have
  the [largest impact on speed and accuracy](#cache-length-and-chunk-size).
* Play around with different [cache policies](#kv-cache-policy-and-configuration),
  or try to use buffer quantization (both by `kv_cache.name`). For example,
  `--kv_cache.name h2o-torch-quantized8` halves the amount of GPU memory
  required for KV cache buffers and may even run faster (our code offloads
  KV cache buffers to CPU, which runs faster for less memory).
* Play round with different datasets. `--data LongBenchV2` gives access to the
  `LongBench V2` dataset (for which you also want to add
  `--head_model seq_classification_on_logits`, as this is a multi-way
  classification problem). `--data Ruler` gives access to synthetic tasks
  generated with RULER, with context lengths up to 256k tokens (see
  [ruler.md](./keys_values/data/ruler.md)).
* Try using `finetune_offload_lora` instead of `finetune_long_lora`, and
  `--kv_cache.cpu_offload True`. This uses CPU offloading to free up memory
  during forward and backward pass, allowing you to explore options like
  `grad.layers_per_cell` and `grad.chunks_per_cell_multiplier`. Beware that at
  present, CPU offloading does not run as fast as it could, we are working on
  it (https://github.com/awslabs/keys_values/issues/62). Or try
  `finetune_offload_full` to fine-tune all model parameters.
* Your KV cache policy is not supported? Why not implement and
  [contribute it back](#implementing-new-kv-cache-policies) to the community?
* You know how to implement GPU kernels in `CUDA` or `Triton` and would like to
  help speeding up inference and fine-tuning with advanced cache policies?
  Your help would be very welcome! Please [read this](#scaled-dot-product-attention).


## Long Context Inference

The library supports inference in the same rudimentary way than `LitGPT`, but
for contexts of essentially arbitrary length. The code in `generate/base` can
be used in the same way as the original `LitGPT` code. We integrate with
PyTorch `flex_attention` and with [FlashInfer](https://github.com/flashinfer-ai/flashinfer)
for fast scaled dot product attention (SDPA).

Having said that, we are aware that this is not competitive with leading
inference libraries, such as [vLLM](https://github.com/vllm-project/vllm) or
[SGLang](https://github.com/sgl-project/sglang). Our library currently lacks support
for multi-device strategies (context parallelism in particular) as well as
many crucial optimizations.

We are providing a better support of advanced KV cache strategies like
[Heavy Hitter Oracle](https://arxiv.org/abs/2306.14048) than vLLM. One reason
why sparse attention techniques like H2O are used less often than they deserve,
is that they run slowly due to poor support from low-level SDPA kernels. We provide
a modification of the [FlashInfer](https://github.com/flashinfer-ai/flashinfer)
kernels with which H2O becomes competitive. Stay tuned for more efforts in this
direction.

We are actively working towards supporting multi-device fine-tuning in a better
way than what we currently have. As for inference, neither vLLM nor SGLang
support advanced selective KV cache policies in more than an adhoc fashion. If
you want long contexts, you need to provide many GPUs (and cannot use them to
increase batch size). A good strategy would be to try and integrate our KV cache
abstractions and basic implementations there. However, their reliance on paged
memory management makes it hard to properly support sparse attention.

If you are motivated to work on such an integration, please do get in touch
(see [CONTRIBUTING.md](./CONTRIBUTING.md)). We would love to support users
being able to run inference with long contexts without having to spend a lot
of money on many GPUs, and we think that advanced selective KV cache policies
are an important direction towards this goal.

Scripts for evaluating fine-tuned models on long context test data are provided
in [finetune/longcontext_eval.py](keys_values/evaluation/longcontext_eval.py) and
[finetune/longcontext_eval_ext.py](keys_values/evaluation/longcontext_eval_ext.py),
more details are given [below](#evaluation-of-fine-tuned-models).

### Speculative Decoding

[generate/speculative_decoding.py](keys_values/generate/speculative_decoding.py)
implements speculative decoding: a small draft model proposes up to
`speculative_k` tokens, which the target model verifies in a single forward
call. Tokens are accepted or rejected so that the output is distributed
according to the target model, with the same sampling arguments as
`generate/base` (for `temperature=0`, the output is the greedy output of the
target model in exact arithmetic). In finite precision, outputs can differ
from token-by-token generation; see the note below. Both models need their
own KV caches, and the same vocabulary:

```python
from keys_values.generate.speculative_decoding import (
    SpeculativeDecodingStats,
    speculative_generate,
)

stats = SpeculativeDecodingStats()
tokens = speculative_generate(
    target_model=target_model,  # LongContextInferenceModel
    draft_model=draft_model,  # LongContextInferenceModel
    prompt=prompt,
    max_returned_tokens=max_returned_tokens,
    speculative_k=4,
    temperature=0.0,
    stats=stats,
)
print(stats.acceptance_rate, stats.tokens_per_step)
```

Up to LitGPT 0.5.12, `generate/base` samples for `temperature=0` (unless
`top_p=0`), so outputs differ there. Speculative decoding is greedy for
`temperature=0`, as `generate/base` is from LitGPT 0.5.13 on.

Draft tokens are inserted into the KV caches as tentative updates, and only
the accepted ones are kept, see
[kvcache/tentative.py](keys_values/kvcache/tentative.py). This uses buffer
switching: quantized buffers are replaced by replay buffers while updates are
tentative, default buffers by buffers which keep the content of overwritten
slots. This is currently supported by `dense` and `lastrec` caches (with
default or quantized buffers), but not by H2O-type caches. For caches which
evict tokens (such as `lastrec`), the target model verifies several tokens in
one forward call, so each of them attends to the cache content left after all
of them have been inserted. This is the same approximation as processing a
prompt in chunks. For `dense` caches, outputs follow the target model exactly,
up to floating point differences between verifying several tokens at once and
decoding one by one. For `lastrec`, outputs can differ from token-by-token
decoding once tokens are evicted.

With `temperature=0`, the output is the greedy output of the target model
when computed exactly. In floating point it can differ from ordinary greedy
decoding at individual tokens: the target model checks the draft tokens of a
step in one call, and that is not numerically identical to processing them
one at a time (the same holds for processing a prompt in chunks). With
quantized KV buffers the difference is larger, because tokens inserted in
the same call see each other unquantized. In one test (Qwen3-8B with
Qwen3-0.6B, bf16, 8-bit KV cache), one of two prompts diverged from ordinary
greedy decoding after 38 tokens, while both matched with default buffers.

Model loading for the command line is in
`scripts/benchmark_speculative_decoding.py`. It supports `32-true`,
`bf16-true` and `16-true` precision. Mixed precision (including the aliases
`bf16` and `16`) is rejected, since no autocast is applied.

The phases of each step (draft, verify, accept, keep) are annotated for
`torch.profiler`.
[scripts/benchmark_speculative_decoding.py](keys_values/scripts/benchmark_speculative_decoding.py)
compares generation with and without speculative decoding on a set of prompts
(for example, from a Hugging Face dataset), and with `--profile` breaks down
where time is spent.

### Fast Single-Token Inference

Say we run inference with an advanced cache policy such as H2O. Prompt processing
may run fast, but token generation is typically quite slow. For each token, we
need a forward pass through the entire model. Worse, the score values of the policy
need to be updated in all layers, using an SDPA kernel returning attention weights.

Single-token inference for token generation can be sped up by setting
`--eval.fast_generate_chunk_size 128` (say). In this case:

* Tokens are internally generated in chunks of length 128. Within each chunk,
  inference for a single new token uses a compiled graph for the complete
  forward pass over all layers.
* Single token inference within a chunk does not use the KV cache policy to make
  eviction decisions. In fact, they are taken for the whole chunk at the start.
  This is much the same as a given prompt is processed in chunks. Not using the
  cache policy for each step renders the compiled graph as simple as possible,
  using the simplest SDPA kernel even for advanced policies like H2O. Moreover,
  the graph is completely on GPU, no transfers from CPU are needed.
* Only when starting a new chunk, we update the KV caches properly and use their
  policies to make decisions for the next chunk.

The fast generation chunk size is set by `--eval.fast_generate_chunk_size X`. In
principle, larger values can lead to more speed-up, but outcomes can differ more
from the default way of single token inference. Note:

* Results can be worse with the new feature. This is because KV cache decisions
  are made up front for each chunk. With policies such as H2O, it can pay off to
  make decisions more frequently, based on scores which are updated after each
  token.
* This feature needs additional GPU memory. If you see CUDA out of memory errors
  after switching this on, try to activate CPU offloading of the KV cache buffers
  by `--kv_cache.cpu_offload True`.
* If prompts are frequently shorter than the cache length, consider using
  `--eval.fast_generate_num_kv_lens` (must be `>= 2`) and
  `--eval.fast_generate_min_kv_len`.
  In this case, up to `fast_generate_num_kv_lens` compiled graphs are maintained
  for different buffer lengths smaller than or equal to the cache length.
  `fast_generate_min_kv_len` is the smallest buffer length for which a graph
  is compiled. Since multiple compiled graphs tend to share most of their GPU
  memory, you can use this feature with limited memory as well, but there is some
  overhead for each graph. Also, you will see initial latency spikes whenever a
  graph is compiled. The feature can reduce runtime by faster MHA computations,
  since less padding needs to be used.
* By default, single token inference uses FlexAttention SDPA if it is available.
  But if `--eval.fast_generate_eager_sdpa_tmp_array_limit_gb 2` is set, we use
  eager SDPA for the single token inference instead. Here, "2" is the size of
  temporary memory buffers for eager SDPA (in GB). Eager SDPA leads to a somewhat
  simpler expression to be compiled.


## Long Context Fine-tuning

A major distinguishing factor of this library is its support of long context
fine-tuning. Importantly, we fine-tune a model with a particular KV cache
policy in place. Existing solutions for long context fine-tuning either
restrict the model to a different architecture or store the key-value information
exactly, distributed across several GPU devices (this is called *context
parallelism* or *RingAttention*).

Context parallelism is a good choice if you have the required GPUs (you cannot
use them to achieve larger batch size then), and if you also require exact KV
caching across multiple GPU at inference time. However, if you like to use
advanced selective KV caching during inference (such as H2O), maybe on a single
device only, it may not be a good idea to use context parallelism for fine-tuning,
because this is not aware of the cache restrictions put in place during
inference. In contrast, the techniques provided here compute gradients with your
KV cache policy in place. The model can adapt to the precisely the restrictions
introduced by the policy.

The following fine-tuning modes are currently provided:

* [finetune_long_lora](./keys_values/finetune/longcontext_lora.py): Fine-tune
  parameters of LoRA adapters. Supports distributed data parallelism.
* [finetune_long_full](./keys_values/finetune/longcontext_full.py): Fine-tune
  all model parameters. Supports distributed data parallelism. This is not a
  good choice with `Adam` optimization, because the optimizer state is too large
  to fit into GPU memory (this is independent of context lengths). Unfortunately,
  our gradient computation clashes with assumptions made in `PyTorch
  distributed`, so you cannot easily use fully sharded data parallel.
* [finetune_offload_lora](./keys_values/finetune/longcon_offload_lora.py):
  Fine-tune parameters of LoRA adapters, using CPU offloading. Supports
  distributed data parallelism. We keep model weights and optimizer state on
  the CPU, running forward and backward on copies on the GPU. The backward
  pass uses model shards, which frees up GPU  memory which can be used to speed
  up computations. This is the best choice for exploring our method for larger
  models on GPUs with 40 GB of RAM or less.
* [finetune_offload_full](./keys_values/finetune/longcon_offload_full.py):
  Fine-tune all model parameters, using CPU offloading. Supports distributed
  data parallelism. Use this to explore full weights fine-tuning with `Adam`
  optimizers.

They mostly share the same command line arguments, which are detailed in the
sequel.

### Basic Arguments

The scripts are called as follows:

```bash
python3 keys_values/__main__.py {mode} {model} [{command line args}]
```

Here, `mode` is the fine-tuning mode (`finetune_long_lora`, `finetune_long_full`,
`finetune_offload_lora`, `finetune_offload_full`), and `model` is the Hugging Face model name (for example,
`Qwen/Qwen2.5-0.5B` selects the 0.5B parameter version of Qwen 2.5). You can also
put a checkpoint path here. The Hugging Face model must be supported by `LitGPT`,
the default configuration is taken from there.

Basic arguments are:

* `precision`: Precision to be used for weights. The same is used for KV cache
  buffers.
* `devices`: Number of GPU devices to be used. Defaults to 1. If `devices > 1`,
  distributed data parallel optimization is run.
* `verbose`: Verbosity level, can be "none", "some", "more", "all".
* `train.*`: Parameters controlling training. This is taken from `LitGPT` without
  modification. Most important ones:
  - `train.micro_batch_size`: Batch size for individual computations on single
    device.
  - `train.global_batch_size`: Not for `finetune_offload_*`. Batch size used
    for optimizer updates. Must be multiple of `train.micro_batch_size * devices`.
    Defaults to `train.micro_batch_size * devices`. For `finetune_offload_*`,
    this value is set automatically.
  - `train.save_interval`: Number of optimizer steps between saving checkpoints.
  - `train.intermed_save_interval`, `train.intermed_save_num`: If these are given,
    additional intermediate checkpoints are stored every `train.intermed_save_interval`
    steps. There are at most `train.intermed_save_num` intermediate checkpoints
    stored, the oldest ones are removed again. Example:
    `train.save_interval = 10, train.intermed_save_interval = 2,
    `train.intermed_save_num = 5` means that checkpoints are stored every
    two steps, but only those stored every ten steps are kept. If training
    fails starting from step 19 (say), you can recover from step 18 or 16
    and do not have to go back to step 10.
* `eval.*`: Parameters controlling evaluations on validation set. Taken from
  `LitGPT` with little modification. Most important ones:
  - `eval.interval`: Number of optimizer steps between evaluations.
  - `eval.initial_validation`: Run validation before training starts? If this
    is `False`, we run validation on two cases just to check whether things
    break.
  - `eval.final_validation`: Run validation after end of training?
  - `eval.micro_batch_size`: Local batch size to be bused for validation. Overrides
    `train.micro_batch_size`. This can often be larger, because evaluation needs
    less GPU memory than training.
* `training_state_num`: Positive integer or `None`. If given, training states
  are stored alongside this number of last recently stored checkpoints. A
  stopped training run can be resumed from a checkpoint if the training state
  is available as well. See `resume`.
* `resume`: If given, contains directory name for checkpoint from which
  training is to be resumed, such as "step-000100" or "final". You can only
  resume training from a checkpoint for which a training state has been stored
  as well, see `training_state_num`. Resuming a training run is not the same as
  starting training from a checkpoint, in that the following are all restored
  from the training state on top of the model weights:
  - Optimizer state
  - Learning rate scheduler state
  - Iteration number
  - Training/validation dataset split
  - Training iterator state

### Full Fine-tuning or LoRA

A basic decision is whether to fine-tune all model weights (using
`finetune_long_full`, `finetune_offload_full`) or only LoRA adapter weights
(using `finetune_long_full`, `finetune_offload_full`). The latter needs much
less memory for gradients and can work better for small datasets. When using
LoRA, the following arguments are important:

* `lora.kind`: Selects the LoRA type from `("default", "rms_norm", "dora")`.
  Here, `default` is standard LoRA as implemented in `LitGPT`. `rms_norm` is
  a modification
  [suggested by Sebastian Raschka](https://github.com/rasbt/dora-from-scratch/blob/main/Using-LinearDoRA.ipynb).
  `dora` is [DoRA](https://arxiv.org/abs/2402.09353).
* `lora.*`: Only for `finetune_long_lora`, `finetune_offload_lora` modes.
  Controls LoRA parameterization of base model. This is taken from `LitGPT`
  without modification. Most important ones:
  - `lora.r`: Rank of LoRA parameterization. One axis of LoRA parameters have
    this size.
  - `lora.alpha`: This parameter is needed for scaling updates as `alpha / r`.
    "This scaling helps to reduce the need to retune hyperparameters when we
    vary r", see [Section 4.1](https://arxiv.org/pdf/2106.09685.pdf).
  - `lora.dropout`: Dropout applied to input in the LoRA branch (before
    multiplying with matrix `A`)
  - `lora.query`: Apply LoRA to linear map to `query`?
  - `lora.key`: Apply LoRA to linear map to `key`?
  - `lora.value`: Apply LoRA to linear map to `value`?
  - `lora.projection`: Apply LoRA to linear projection at end of multi-head
    self attention?
  - `lora.mlp`: Apply LoRA to linear maps of feed-forward network?
  - `lora.head`: Apply LoRA to linear map to logits in the head?

### Dataset and Loss Function

These arguments select the dataset for training and evaluation, as well as the
loss function and head model to be used. We inherit dataset management from
`LitGPT`, in that a subclass of `litgpt.data.DataModule` needs to be provided.
An example is given by [data.LongBenchV2](./keys_values/data/longbench_v2.py#L127).
All `DataModule` subclasses imported in the script file can be chosen by `--data`.
Moreover, `--data.*` is used to set constructor parameters for the dataset.

Relevant arguments for `LongBenchV2`:

* `data.test_set_tag`: Determines how the complete dataset is split into train,
  validation, and test sets. Defaults to "stratified". Current choices:
  - "stratified": Stratified random split with fixed bucket sizes.
    `val_split_fraction`, `max_seq_length` are ignored.
  - "rest": Test set contains all cases with sequence length >
    `max_seq_length`, sorted by token sequence length (non-decreasing).
* `data.max_seq_length`: If given, we filter sequences to have token length
  less or equal this limit. The remaining data is split into training and
  validation sets. Ignored if `test_set_tag == "stratified"`.
* `data.metadata_dir`: If given, we store meta data into this directory. In
  particular, we tokenize all sequences and determine their token lengths, so
  that filtering runs much faster in the next call, independent of the value
  of `data.max_seq_length`. Also, the train/validation split is stored here.
* `data.val_split_fraction`: The fraction of the dev dataset to use for the
  validation dataset. The rest is used for training. Ignored if
  `test_set_tag == "stratified"`.
* `data.trainloader_longest_first`: If `True`, the training dataloader returns
  the longest sequences in the first batch. This is useful in order to detect
  out of memory errors early.
* `data.trainloader_shortest_first`: If `True`, the training dataloader returns
  the shortest sequences in the first batch. This can be useful for debugging.
* `data.num_workers`, `data.pin_memory`: Arguments passed to
  `torch.utils.data.DataLoader`.

> When implementing a new `DataModule` for your dataset, we strongly recommend
> you adopting [SimilarSequenceLengthIterable](./keys_values/data/iterators.py#L172)
> as `sampler` for the `DataLoader` objects returned by `train_dataloader` and
> `val_dataloader` (as well as `test_dataloader` if this is provided). This
> requires the sequence lengths (in tokens) for all data cases, which you need
> to compute when the dataset is first loaded. Since this takes time, we recommend
> you store these lengths as meta-data. See `LongBenchV2` for a complete example.

Training loss function and head model are represented by
[HeadModel](./keys_values/head_model.py#L24). In general, the LLM outputs a logits
tensor over the vocabulary, which the head model maps to a loss function value,
given a targets tensor as well. Head models support chunk-wise evaluation in
order to limit the amount of memory needed. The main method is

```python
def forward(
    self,
    model_outputs: torch.Tensor,
    targets: Optional[torch.Tensor],
    input_pos: int,
) -> torch.Tensor:
```

* `model_outputs`: `(batch_size, chunk_size, config.padded_vocab_size)` or
  `(batch_size, chunk_size, config.n_embd)`. Outputs of the LLM for input
  batch of shape `(batch_size, chunk_size)`.
* `targets`: `(batch_size, target_size)` or `None`, where
  `target_size <= chunk_size`. If shorter, they align with `model_outputs`
  on the right. If `None`, the model outputs are processed only (part of
  input prompt).
* `input_pos`: Position in total sequence. Starts with `input_pos=0`. Must
  be increased by `chunk_size` afterwards. This is not done by the `HeadModel`.

This is called sequentially over chunks, from left to right, and `input_pos=0`
starts a new batch. While most loss functions are just additive, some have a
state which allows for other aggregation modes over chunks. For some loss
functions, `targets` is passed with the final chunk only. If a loss function
is normalized over the number of targets, the
[HeadModel.num_target_entries](./keys_values/head_model.py#L73) method is used
in order to determine the normalization constants for each part.

For head models which operate on top of logits outputs, the
[HeadModel.needs_logits](./keys_values/head_model.py#L35) method returns `True`.
If this returns `False`, the head model operates on top of final layer outputs,
so the LLM skips the final linear map to logits.

The following head models are currently supported:

* `--head_model next_token_prediction`:
  [CrossEntropyOnLogits](./keys_values/head_model.py#L132). Cross-entropy loss
  on target tokens. Needs logits. `targets` can be shorter than `model_outputs`,
  in which case they are aligned on the right. The current implementation only
  supports this specific type of masking.<br>
  For next-token prediction, ensure that the inputs to the LLM and the targets
  are based on the same sequences, but shifted by one token position.
* `--head_model seq_classification_on_logits`:
  [SequenceClassificationOnLogits](./keys_values/head_model.py#L222). Works for
  multi-way classification. Needs logits. The label of each class must be
  represented by a single token. The logits output by the LLM are restricted to
  the class label tokens, then cross-entropy loss is applied. For example,
  `LongBenchV2` is 4-way classification with class labels `A`, `B`, `C`, `D`.
  The logits for these 4 tokens are selected and fed into the cross-entropy
  loss.<br>
  `targets.shape[1] == 1` for the last chunk (single token), `targets=None` for
  the other chunks. This is simpler for the model to learn than using
  `--head_model next_token_prediction` with classification targets, because
  the model cannot output anything different from class labels.
* `--head_model seq_classification`:
  [SequenceClassification](./keys_values/head_model.py#L310). Works for
  multi-way classification. Does not need logits. Here, the head model
  contains a linear map from last layer outputs to logits over class labels,
  whose weights are fine-tuned alongside LLM weights (in return, the final
  linear map in the LLM is not trained). For example, `LongBenchV2` is 4-way
  classification with class labels `A`, `B`, `C`, `D`,  the linear map in the
  head model is given by `torch.nn.Linear(config.n_embd, 4, bias=True)`.

### KV Cache Policy and Configuration

For more details on our KV cache abstractions, please study the docstrings in
the codebase. We are preparing a comprehensive technical report on all novelties
implemented here.

A KV cache can be thought of being represented by these variables:
```python
{
    "keys": torch.Tensor(batch_size, n_query_groups, cache_length, head_size),
    "values": torch.Tensor(batch_size, n_query_groups, cache_length, head_size),
    "token_pos": torch.Tensor(batch_size, n_query_groups, cache_length),
}
```

It has up to `cache_length` slots, where key-value information can be stored.
Each slot provides an array of shape `(batch_size, n_query_groups, head_size)`,
in that every batch dimension and query group has its own key and value vectors.
We cannot say that a token (position) is in the cache or not: it may be in the
cache for some `(b, h)`, but not for others. Also, `token_pos[b, h, j]` is the
token position (in the complete sequence batch) for which `keys[b, h, j, :]`,
`values[b, h, j, :]` stores KV information. This is important for book-keeping,
but also to create the causal attention masks for multi-head self attention.
In other words, we do not maintain keys and values as block-sparse tensors, but
as standard dense tensors: this is simple and allows us to use normal `PyTorch`
operators. `token_pos` matters only when creating attention masks. Moreover,
we use `torch.gather` to extract information for slots, and `torch.scatter`
to write information for new tokens into the cache.

For the CLI, a cache is identified by `kv_cache.name`, which can be a string
`{cname}-{qname}`, where `cname` determines the KV cache policy (i.e., which
slots are overwritten once the cache is full) and `qname` determines the buffer
strategy (i.e., how is the KV information stored). These KV cache policies are
currently supported:

* `dense`: [DenseKVCache](./keys_values/kvcache/basics.py#L296). Represents
  exact KV caching, in that the KV information for all tokens is stored. Can
  only be used for sequences of length up to `cache_length`.
* `lastrec`: [LastRecentlyInsertedKVCache](./keys_values/kvcache/basics.py#L478).
  This cache maintains KV information for the `cache_length` last recently
  inserted tokens in the cache (but see `init_grace_tokens` argument). When the
  cache is full, new information overwrites slots which have not been
  overwritten for the longest time.
* `smart-lastrec`: [SmartInitialLastRecentlyInsertedKVCache](./keys_values/kvcache/smart_lastrec.py#130).
  Variant of `lastrec`, where the protected range of the prompt, which is
  kept in the cache, is defined by a regular expression determining the end of
  it. If you write prompts with important information up front (e.g., a
  "system prompt"), use a string which marks the end of this. This policy needs
  some configuration in `kv_cache.cache_kwargs`, defaults for which can be
  provided with the dataset (see below).<br>
  If `kv_cache.range_is_prefix` is set to `False`, the protected range need not
  be a prefix. In fact, any left-padding tokens are excluded from the range,
  so it starts with the first non-padding token. The idea is that padding
  tokens should not be attended to.<br>
  TODO: The default for this parameter is `True`, because some initial
  experiments were not conclusive. This needs to be revisited. Why would
  left-padding tokens be useful in the cache?
* `h2o`: [H2OKVCache](./keys_values/kvcache/h2o.py#L28). Implements an improved
  variant of the heavy hitter oracle (H2O) strategy (for citation, see
  docstring). H2O scores each `(b, h, j)` by the sum of attention weights
  assigned to the KV pair since it is in the cache. Information is evicted if
  this "usage" score is lowest. In a strong sense, H2O implements the least
  recently used (LRU) strategy known from general caches. It requires scaled
  dot product attention (SDPA) to return summed attention weights.<br>
  We implement a number of simple improvements over what has been published as
  H2O.
* `qh2o`: [QuantizedH2OKVCache](./keys_values/kvcache/qh2o.py#L31).
  When H2O is combined with buffer quantization (which is recommended), it can
  be improved by taking quantization errors into account, as has been published
  in a follow-up paper (see docstring for citation).
* `h2o-vlen`: [VLengthH2OKVCache](/keys_values/kvcache/h2o.py#L334). Replaces the
  H2O cumulative attention weights score with an expected value norm score,
  which accounts for the length of value vectors as well. In the end, the
  attention output is a linear combination of value vectors, so these lengths
  should play a role. Can be used as alternative to `h2o`.
* `qh2o-vlen`: [QuantizedVLengthH2OKVCache](./keys_values/kvcache/qh2o.py#L216).
  Combination of `h2o-vlen` and `qh2o`. Can be used as alternative to `qh2o`.
* `h2o-orig`: [H2OOriginalKVCache](./keys_values/kvcache/h2o.py#L482). Implements
  the H2O cache policy as originally published. This has some shortcomings which
  we corrected with `h2o`. This cache is for comparison purposes only, we do not
  recommend to use it otherwise, use `h2o` or the other variants instead.

The KV cache information across all layers of a model often takes more space on
the GPU than the model weights. It therefore makes sense to compress KV
information by quantization (compression and decompression must be very fast).
This is directed by the buffer strategy, which can be combined the KV cache
policy. Note that KV information is maintained with the same `dtype` as model
weigths, so typically `float16` or `bfloat16`. Buffer strategies are:

* `default`: [DefaultKVCacheBuffers](./keys_values/kvcache/buffers.py#L390).
  Buffers are stored as is, no compression. This is fastest, but needs the most
  GPU memory.
* `torch-quantized4`, `torch-quantized8`:
  [TorchBasicQuantizer](./keys_values/kvcache/quantize/pytorch.py#L119). Default
  `PyTorch` quantization to 4 or 8 bits. This quantizer works on CPU as well.
* `bnb-quantized4`, `bnb-quantized8`:
  [BitsAndBytesQuantizer](./keys_values/kvcache/quantize/bitsandbytes.py#L48).
  `bitsandbytes` quantization to 4 or 8 bits. GPU only.

With 16 bit standard `dtype`, 4 bit quantization reduces GPU memory requirements
by a factor of 4, allowing you to choose a larger `cache_length`.

The most important parameters for KV caching are `kv_cache.cache_length` and
`kv_cache.chunk_size`, they are discussed [below](#cache-length-and-chunk-size).
Other important arguments can be specified as `kv_cache.cache_kwargs.*`. They
are:

* `grace_period`: Not for `dense`, `lastrec`. For a score-based cache policy, we
  can define a grace period. Tokens which enter the cache at position `t` cannot
  be evicted before position `t + grace_period` then. A grace period makes sense
  if scores are noisy when tokens are in the cache for a short time only.
* `max_chunk_size`: Not for `dense`, `lastrec`. Limits the length
  `query.shape[2]` for calls to `kv_cache.forward` except for the prefill (when
  `input_pos == 0`). This is used to speed up finding the score minimizers.
* `init_grace_tokens`: Only for `lastrec`. KV information for the first
  `init_grace_tokens` tokens remains in the cache.<br>
  **Note**: A better solution is offered by the `smart-lastrec` policy.
* `keep_initial_fraction`: Not for `dense`, `lastrec`. See docstring of
  [AttnWeightsKVCache](./keys_values/kvcache/attn_weights.py#L283).
* `normalize_scores`: Not for `dense`, `lastrec`. Scores are cumulative over
  the time (in token positions) some entry is in the cache already. This may
  favor earlier tokens. Scores are normalized by the age of the entry if
  `normalize_scores=True`.
* `cpu_offload`: If `True`, KV cache buffers are offloaded to CPU during the
  forward pass. To be precise, we iterate over cells, then layers, then chunks
  of cell, keeping KV cache buffers for the current layer in GPU memory only.
  This saves GPU memory, but can run quite a bit slower (see comments below).
* `end_initial_regex`, `max_initial_fraction`, `include_end_string`: These
  fields in `kv_cache.cache_kwargs` configure the `smart-lastrec` cache policy.
  See [SmartInitialInformation](./keys_values/kvcache/smart_lastrec.py#42)
  for details, and
  [LongBenchV2.smart_lastrec_info](./keys_values/data/longbench_v2.py#334)
  for an example. Some supported datasets provide default values for these
  arguments, so they don't have to be set in `kv_cache.cache_kwargs`.

An important property of a KV cache policy is whether its evaluation requires
attention weights (summed over the query axis) returned by SDPA or not. For
currently supported policies:

* Does not require attention weights: `dense`, `lastrec`
* Requires attention weights: `h2o`, `h2o-vlen`, `h2o-orig`, `qh2o`, `qh2o-vlen`

Attention weights are powerful information, and cache policies using them tend
to outperform those which do not. However, none of the current fast SDPA kernel
implementations return summed attention weights. There is no inherent reason for
this: it seems the significance of summed attention weights has been overlooked
so far. This library contains code to compute summed attention weights
alongside SDPA with a second `flex_attention` call. Given we observe robust and
significant improvements with `h2o` over `lastrec`, an important direction for
future work is to extend SotA SDPA implementations to return summed attention
weights at small extra cost.

> At present, CPU offloading is implemented in a suboptimal manner, in that
> memory transfers between CPU and GPU do not run in parallel with GPU computations.
> We are working on a remedy (see https://github.com/awslabs/keys_values/issues/62).
> However, at present, our recommendation is to avoid CPU offloading if possible.

### Cache Length and Chunk Size

The most important argument for a KV cache is `kv_cache.cache_length`, the
number of slots. Sequences with no more than this number of tokens are processed
with a single forward pass and no cache evictions. Also, the first *prefill*
chunk to be processed is typically of this size, while subsequent chunks (if
any) are smaller.

**Note**: Our code supports different KV cache lengths for each layer, but this
is not yet enabled for the CLI.

As a rule of thumb, choose the cache length as large as possible, before you
run out of memory. Run inference with the longest batch first, using
`--data.trainloader_longest_first True`, in order to fail fast if your choice
is too large.

The next most important parameter is `kv_cache.chunk_size`. This is not a
property of the cache (except see `max_chunk_size`), but of inference and
gradient computation. We process a batch of long sequences in chunks. The first
chunk has length close to `cache_length`, subsequent chunks are shorter,
typically of length `chunk_size`. The larger the chunk size is, the faster a
long sequence (prompt) can be processed, but there is a catch. Once a KV cache
is full, new KV information overwrites earlier content. This is done in chunks
of `chunk_size`. If chunks are too large, decisions on which slots to overwrite
are very coarse, and the approximation to exact KV caching suffers.

As an extreme case, if `chunk_size = cache_length`, the KV cache policy is not
used at all, and inference behaves as if the sequence was split into
`cache_length`-sized chunks, which are processed independently from each other!
The cache is rolled over entirely with every chunk, and KV information cannot
remain in the cache for long.

This means that `chunk_size` is a real hyper-parameter. The larger chunks are,
the faster inference and training runs. But approximation accuracy suffers
for too large chunks. Having said that, we obtained good results with cache
sizes as large as `cache_length / 4`. Based on these, our tuning recommendation
would be to choose `chunk_size` as large as possible before validation accuracy
declines.

### Optimizer

The most popular stochastic gradient optimizers from `PyTorch` can be selected,
and others can easily be added. Optimizer arguments are:

* `--optimizer {name}`: Choose among
  [SUPPORTED_OPTIMIZERS](./keys_values/finetune/args.py#L167). Defaults to
  "AdamW".
* `optimizer.learning_rate`: Base learning rate
* `optimizer.weight_decay`: Weight decay constant
* `optimizer.eps`: Eps constant
* `optimizer.momentum`: Momentum constant (if supported)
* `optimizer.dampening`: Dampening constant as part of momentum (if supported)
* `optimizer.adam_betas`: Only for `Adam` optimizers. Tuple `(beta1, beta2)`
* `optimizer.adadelta_rho`: Only for `Adadelta`
* `optimizer.rmspprop_alpha`: Only for `RMSprop`

### Multi-head Self Attention, Scaled Dot Product Attention

Key-value information supports the computation of multi-head self attention (MHA),
in the case when queries are shorter than (and aligned on the right with) keys
and values. For token generation, `query` has length 1, while for processing
a long prompt, it often has length close to `chunk_size`. In fact, our KV
cache abstraction has [KVCache.forward](./keys_values/kvcache/base.py#L197)
computing in this case, when `query`, `key`, `value` correspond to *new tokens*.
For exact KV caching, `key` and `value` would be appended to the existing
buffers. In general, they overwrite slots in the cache buffers, evicting the
information for earlier tokens if the cache is full.

The typical structure of this `forward` call is implemented in
[DefaultKVCache.forward](./keys_values/kvcache/base.py#L520). After the cache
is updated, we make a `self.mha(...)` call, passing `query` along with the
full cache content for keys and values. This
[MultiHeadSelfAttention](keys_values/attention/base.py#L95) abstraction computes
the *scaled dot product attention* (SDPA) inner part of MHA, after `query,
key, value` are determined and position encoded. SDPA is by far the
computationally most crucial primitive in LLM inference and is usually
represented by highly optimized SDPA kernels written in CUDA.

#### Position Encoding, YaRN

We implement `RoPE` for position encoding, essentially following `LitGPT`.
Position encoding can be configured by arguments starting with `--rope`. In
terms of adjusting `RoPE` for sequence length, we support different techniques:

* If `rope.yarn_variant == "none"`, we use adjusted RoPE of Llama-3 type (if
  `original_max_seq_len` is given) or linear interpolation with a fixed
  scale factor (if `original_max_seq_len` is not given). In either case, a fixed
  attention scale factor is used. Uses `rope.factor`, `rope.original_max_seq_len`
  if given.
* If `rope.yarn_variant == "dynamic"`, we use dynamic YaRN, where both scale
  factor and attention scale factor are variable, depending on the current
  maximum sequence length (which is in general different from the maximum
  sequence length the model was pre-trained for). Uses `rope.factor`,
  `rope.original_max_seq_len`, `rope.yarn_beta_slow`, `yarn_beta_fast` if
  given.
* If `rope.yarn_variant == "static"`, we use static YaRN, where scale factor
  and attention scale factor are fixed. Inverse frequencies are blended
  between extrapolation and interpolation, using a linear ramp. Uses `rope.factor`,
  `rope.original_max_seq_len`, `rope.yarn_beta_slow`, `rope.yarn_beta_fast`,
  `rope.static_yarn_truncate`, `rope.static_yarn_mscale`,
  `rope.static_yarn_mscale_all_dim` if given.

Other arguments are:

* `rope.factor`: Inverse frequencies are divided by this factor in linear
  interpolation. It also defines the "interpolation" part of the blended
  inverse frequencies used in YaRN. This value overwrites
  `config.rope_adjustments["factor"]` in the `LitGPT` configuration. 
* `rope.original_max_seq_len`: Maximum sequence length at pre-training time.
  This value overwrites `config.rope_adjustments["original_max_seq_len"]`.
* `rope.yarn_beta_slow`: Used in YaRN (static, dynamic). Also called "alpha" in
  dynamic YaRN. Overwrites `config.rope_adjustments["low_freq_factor"]`. Defaults
  to `1`.
* `rope.yarn_beta_fast`: Used in YaRN (static, dynamic). Also called "beta" in
  dynamic YaRN. Overwrites `config.rope_adjustments["high_freq_factor"]`. Defaults
  to `32`.
* `rope.static_yarn_truncate`: Used in static YaRN only. If `True`, low and high
  frequency range bounds are rounded to integers. Defaults to `True.`
* `rope.static_yarn_mscale`, `rope.static_yarn_mscale_all_dim`. Used in static
  YaRN only.

Note that KV information passed to SDPA and stored in KV caches has keys (and
queries) encoded already. This works for fine-tuning and inference with some
expected sequence length. Dynamic YaRN would adjust RoPE during inference,
this is not implemented yet. For such a use case, KV information would have to
be stored before encoding.

#### Scaled Dot Product Attention

Scaled dot product attention (SDPA) is represented by
[MultiHeadSelfAttention.__call__](keys_values/attention/base.py#L209). Ideally, its
implementations are via fast kernels, such as
[torch.nn.functional.scaled_dot_product_attention](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html),
[torch.nn.attention.flex_attention.flex_attention](https://docs.pytorch.org/docs/stable/nn.attention.flex_attention.html#torch.nn.attention.flex_attention.FlexKernelOptions),
or FlashInfer. However, we have some special requirements:

* Some KV cache policies require attention weights on top of attention outputs
  returned by SDPA. The full attention weights would be a tensor of shape
  `(batch_size, n_head, q_len, kv_len)`, where `q_len = query.shape[2]`,
  `kv_len = key.shape[2]`, which is much too big to maintain in memory. We
  ask for attention weights summed over the query axis, shape
  `(batch_size, n_head, kv_len)`, with `return_attn_weights=True`. This is
  sufficient to compute H2O and other scores. As our
  [FlashInfer integration](keys_values/attention/flashinfer_wrapper.py) shows, this
  is rather easy to add to existing kernels.
* We need the "rectangular" case, where `1 << q_len << kv_len`, not just the
  "training" (or prefill) case, `q_len == kv_len`, which many SDPA kernel
  developers focus on almost exclusively.

We are currently working actively to improve the SDPA kernel situation for this
library (and would be very happy for help, see
[CONTRIBUTING.md](./CONTRIBUTING.md)). At present, we support these kernels:

* PyTorch `flex_attention` SDPA: We use
  `torch.nn.attention.flex_attention.flex_attention`, see
  [keys_values/flex_attention.py](keys_values/attention/flex_attention.py) for details.
  These kernels are the default. We support `config.attention_logit_softcapping`
  with them, but not (currently) `config.sliding_window_size`. We also reorder
  `key`, `query` so that the new entries (corresponding to `query`) are on the
  right end. Cannot return attention weights.
* `FlashInfer` SDPA returning summed attention weights: We adapt
  [FlashInfer](https://github.com/flashinfer-ai/flashinfer) so that summed
  attention weights are returned, see
  [keys_values/flashinfer_wrapper.py](keys_values/attention/flashinfer_wrapper.py)
  for details. These kernels are the default if attention weights are needed,
  e.g. to use H2O cache strategies (`h2o`, `qh2o`). They are used in the
  default rectangular case if `flex_attention` is not asked for. We also
  reorder `key`, `query` so that the new entries (corresponding to `query`)
  are on the right end.
* Query-padded PyTorch SDPA: We use
  `torch.nn.functional.scaled_dot_product_attention`, but pad `query` with
  zeroes on the left to obtain the square "training" case. We also reorder
  `key`, `query` so that the new entries (corresponding to `query`) are on
  the right end. Cannot return attention weights. Use
  `--sdpa.flex_attention False` to activate these kernels. 
* Naive blockwise SDPA: We use an own implementation
  [scaled_dot_product_attention_in_blocks](keys_values/attention/base.py#L477).
  The computation is done in blocks so that no more than `tmp_array_limit_gb`
  GB of GPU memory is needed for the temporary buffers. These kernels are
  used for `forward` when attention weights are required.

We ran an experiment for many different `kv_len` to determine from which
`q_len` value onwards query-padded SDPA is faster than naive SDPA. However, if
attention weights are required, we currently have to use naive SDPA even for
large `q_len`.

Note that SDPA for the initial prefill call always uses the fast PyTorch SDPA.
This is because no scores are computed then, and so attention weights are not
needed even for H2O policies. This kernel is also faster than `flex_attention`
in the prefill case.

Relevant arguments are:

* `sdpa.flex_attention`: Selects `flex_attention`. Otherwise, query-padded SDPA
  is used. `sdpa.flex_extend_kv` is a parameter for `flex_attention`.
* `sdpa.flex_num_q_lens`: `flex_attention` works by compiling graphs for certain
  input sizes (which is expensive), using them over and over. We typically use
  one graph for prefill calls, several ones for subsequent chunks of different
  lengths. The most frequent chunk length is `kv_cache.chunk_size`, but the
  final chunks in batches may all have different lengths. We limit the number of
  graphs to at most `sdpa.flex_num_q_lens + 1`, namely `sdpa.flex_num_q_lens`
  at equal spacing (the last one being `kv_cache.chunk_size`), and one for
  length 1 (used to generate single tokens). We use zero-padding of queries to
  the next supported chunk length.
  If this is set to `None`, the limiting mechanism is not used. This may lead
  to `torch._dynamo.exc.FailOnRecompileLimitHit` errors.
* `sdpa.flex_num_kv_lens`: Does the same as `sdpa.flex_num_q_lens`, but padding
  keys and values instead of queries. This is particularly important when SDPA
  is called with many different KV lenghts, for example when tokens are
  generated during inference on prompts shorter than the cache length.
  If this is set to `None`, the limiting mechanism is not used. This may lead
  to `torch._dynamo.exc.FailOnRecompileLimitHit` errors. There is no downside
  to using this mechanism, since graphs are compiled only when really needed.
* `attention_forward_temp_size_gb`: Size limit (in GB) for temporary buffers
  in naive SDPA, used in `forward` pass.
* `attention_backward_temp_size_gb`: Same size limit, but for SDPA computations
  during the `backward` pass. This is discussed [below](#gradient-computation).
* `sdpa.use_flex_for_attn_weights`: KV cache policies like H2O require SDPA to
  return attention weights, summed over the query axis. Currently, none of the
  fast implementations do that. If `flex_attention` is used, we can obtain the
  weights by a second call. If this argument is `False`, we do not use this
  trick, but our eager (naive) implementation, which is slower.
* `sdpa.dynamo_cache_size_limit`: Value for
  `torch._dynamo.config.cache_size_limit`. The built-in default (8) is too small
  for our purposes, we raise it to 16. If you encounter
  `torch._dynamo.exc.FailOnRecompileLimitHit`, it may help to increase this
  number. However, excessive recompilation hints at something going wrong, see
  https://docs.pytorch.org/docs/stable/user_guide/torch_compiler/compile/programming_model.recompilation.html.

> We do not currently support `config.sliding_window_size` with any of our fast
> SDPA kernels (for reasons explained below). This feature is used in `Gemma-2`,
> `Gemma-3` or `Mistral` models. You can attain much the same effect by using
> the `lastrec` KV cache policy with cache length set to the window size. This
> not only allows to use a fast SDPA kernel, but also saves time and memory due
> to a small KV cache length (strictly speaking, using the `lastrec` policy is
> equivalent to `config.sliding_window_size` only if `kv_cache.chunk_size == 1`,
> which would run slowly; `lastrec` with an economical chunk size is a
> reasonable approximation, see [here](#cache-length-and-chunk-size)).

Why don't we support `config.sliding_window_size` with `flex_attention`? This
is because for almost all KV cache policies, the cache entries become reordered.
We can undo the reordering to support `flex_attention` with standard causal
attention mask, but not with `config.sliding_window_size`.

### Gradient Computation

For more details on how gradient are computed in the presence of KV caches
(this is a novel contribution of this library), please study the docstrings in
the codebase. We are preparing a comprehensive technical report on all novelties
implemented here.

The main difficulty of computing gradients for long context models is large
GPU memory requirements. Even if gradients are blocked for KV cache score
computations, just using `torch.autograd` is out of the question. We do not
go into full details, but our technique is a combination of several ideas:

* Splitting backward computations into cells: Think of computations as an
  array, the vertical axis being the model layers, the horizontal axis being
  the sequence chunks. The first column has entries of length close to
  `cache_length`, remaining columns have length `chunk_size`. We tile this
  array with cells. A row of cells covers up to `grad.layers_per_cell` layers,
  a column of cells covers a number of chunks.
* Activation and KV cache checkpointing: We run `torch.autograd` gradient
  computation on each cell. This needs inputs and head gradients for each cell.
  Inputs are obtained by activation checkpointing during forward pass
  (horizontal) and checkpointing KV cache buffers (vertical). Checkpoints are
  stored on CPU, possibly quantized. Since KV cache buffers are much larger,
  we only checkpoint them for the current row of cells.

To be precise, gradients are computed in two phases:

* Forward phase: This is what we also do for inference, with KV cache policies
  in action. However, we store activation checkpoints (also called layer input
  checkpoints) at each cell boundary to CPU, and we also log all KV cache
  eviction decisions into a so-called *replay log*.
* Backward phase: In this phase, we use *replay caches*. These are replicas of
  the original KV caches, but instead of running a policy depending on inputs,
  they just replay all decisions made during the forward pass. The backward
  phase moves top down over rows of cells. For each row, we first run
  forward over chunks to store KV cache checkpoints on CPU. Then, we loop
  backwards over cells, running `torch.autograd` to accumulate gradients.

Two more ideas are important. The larger cells are the faster our method runs,
because `torch.autograd` is best run as few times as possible on larger graphs.
However, `autograd` stores tensors in its compute graph which are needed during
the backward pass, which quickly fills up GPU memory. The largest such nodes
are KV cache buffers `keys`, `values` after each cache update, of size
`(batch_size, n_query_groups, cache_length, head_size)`. However, a single
chunk update of them is represented by `torch.scatter` calls with *new* entries
of size `(batch_size, n_query_groups, chunk_size, head_size)`. It is not hard
to see that we can reconstruct the sequence of cache buffers per chunk in the
backward direction, storing nodes of the latter size in the `autograd` graph
only.

Implementing this simple idea in `PyTorch` ends up quite challenging, see
[CellComputationAutogradHooks](./keys_values/kvcache/gradient/autograd_hooks.py#L382).
We use the [autograd saved tensors hooks](https://docs.pytorch.org/tutorials/intermediate/autograd_saved_tensors_hooks_tutorial.html)
mechanism. This has some shortcomings, which renders our code somewhat complex.
However, it is only with this mechanism that we can run our method with
non-trivial cell sizes (i.e., not one cell per layer and chunk). How large
should a cell be in the horizontal direction? We argue that the sum of chunk
lengths for a cell should be approximately `cache_length`. With this convention,
the size of tensors stored in the `autograd` graph scales with `cache_length`
rather than `chunk_size`, so becomes comparable to KV cache size.

Second, when using `torch.nn.functional.scaled_dot_product_attention` as
operator, we find that this creates several large arrays in the `autograd` graph.
To get around this, we implemented our own `PyTorch` operator
[KVCacheScatterUpdateAndSDPAFunction](keys_values/attention/sdpa_op.py#L474).
for SDPA fused with `torch.scatter` KV cache update. Its `backward` requires naive
blockwise SDPA. We are working on a CUDA version for this fused SDPA operator,
which will speed up computations without sacrificing memory efficiency (like
PyTorch SDPA does).

Important arguments for gradient computations are:

* `--grad.layers_per_cell`: Second phase GPU memory requirements depend
  linearly on this number. It states how many layers are processed in a cell.
  The default is 1. Larger values mean less sequential processing, so faster
  computation. Note that the CPU memory for activation checkpoints scales
  inverse linearly with this number.
* `--grad.chunks_per_cell_multiplier`: The length of a cell is the sum of
  its chunk's lengths. If `max_cell_length = int(factor * kv_cache.cache_length *
  grad.chunks_per_cell_multiplier)`, chunks are grouped into a cell until
  its length is close to `max_cell_length`, but not larger. Here,
  `factor = 2 * n_query_groups * head_size / n_embd`. By default,
  `grad.chunks_per_cell_multiplier = 1`, so that embeddings for a cell need as
  much memory as the (uncompressed) KV cache buffers (these two being the
  main memory blocks needed). For larger values of the multiplier, there are
  fewer cells per row, which speeds up computations. Second phase GPU memory
  requirements depend linearly on this number.

These two are important hyper-parameters, to be adjusted to use as much of
the available GPU as possible. Further arguments are documented in
[GradientArgs](./keys_values/finetune/args.py#L112), use them as `grad.*`.

How to choose `layers_per_cell` and `chunks_per_cell_multiplier`? They determine
GPU memory usage during the *second phase* only. Their choices becomes most
relevant when CPU offloading of the weights is used as well (so
`finetune_offload_lora`, `finetune_offload_full` modes). In that case, we free
up GPU memory specifically during the second phase by keeping only model weights
for the layers in the current row of cells in GPU memory: all this memory should
be used to increase cell size, which speeds up computations. We can increase cell
width by `chunks_per_cell_multiplier`, cell height by `layers_per_cell`. The
trade-off is:

* Maximize `chunks_per_cell_multiplier`, keep `layers_per_cell=1`: Most weights
  are offloaded, leaving most GPU memory for cells. Fewer cells run faster, less
  GPU memory for KV cache checkpoints. But more activation checkpoints are written
  and read, which is slower due to GPU-CPU synchronization.
* Maximize `layers_per_cell`, keep `chunks_per_cell_multiplier=1` (or even
  below): More weights are kept on GPU in `backward`, and there are more KV cache
  checkpoints, but less activation checkpoints are written and read.

From this perspective, it may be advantageous to keep `layers_per_cell=1` and
maximize `chunks_per_cell_multiplier`, since most weights are offloaded then.
On the other hand, this requires more activation checkpoints to be written,
which can be slower.

Other arguments for fine-tuning are:

* `--grad.layercp_qname`: Selects how activation checkpoints are stored in CPU
  memory. Same values as `qname` part of `--kv_cache.name`.
  Defaults to "torch-quantized8". For "default", the checkpoints are not
  quantized. This is more accurate, but needs more CPU memory and is slower,
  because more memory has to be transferred to CPU.
* `--grad.cachecp_qname`: Selects how KV cache checkpoints are stored in CPU
  memory. Same values as `qname` part of `--kv_cache.name`.
  Defaults to "torch-quantized8". For "default", the checkpoints are not
  quantized. This is more accurate, but needs more CPU memory and is slower,
  because more memory has to be transferred to CPU.
* `--grad.single_tokens_for_targets`: If `True`, the targets part of a sequence
  is processed token per token (i.e., with chunk size 1). This is slower, but
  more realistic, mirroring how inference looks like. If the targets part is
  short, it does not make a big time difference.
* `--grad.layer_checkpoint_chunk_size`: Only relevant if activation
  checkpointing uses quantization. We quantize and de-quantize checkpoints in
  chunks of this length (along sequence axis). Larger values save time, but
  require more GPU memory. The default value is equal to
  `--kv_cache.cache_length`.
* `--grad.layercp_pin_memory`: If `True`, the CPU memory pages for activation
  checkpoints are pinned. This can run faster, but needs more real CPU memory.
* `--grad.cachecp_pin_memory`: If `True`, the CPU memory pages for KV cache
  checkpoints are pinned. This can run faster, but needs more real CPU memory.

### Training with Very Long Sequences

Recall that we checkpoint both layer inputs and key-value cache buffers to
ensure that gradient computation works with any sequence length and number
of layers. The catch is that the combined size of checkpoints scales linearly
with sequence length and number of layers. By default, all checkpoints are
stored in CPU RAM, but this can fill up for very long sequences. Since `PyTorch`
uses the underlying OS for CPU memory management, this often leads to nasty
crashes without sensible error messaging.

Our library contains dedicated code in order to save and load checkpoints to
disk. It is designed so that available CPU memory is used first, equalized over
processes linked with each device, but files are used once CPU RAM is full up
to a fraction. It is activated by using the following arguments:

```bash
    --grad.layercp_qname torch-quantized8 \
    --grad.cachecp_qname torch-quantized8 \
    --grad.layercp_pin_memory False \
    --grad.cachecp_pin_memory False \
    --grad.checkpoint_temp_dir /opt/dlami/nvme/swapspace \
    --grad.checkpoint_frac_ram 0.1 \
```

* `--grad.layercp_qname`, `--grad.cachecp_qname`: Use quantization here, to 8
  or even to 4 bits, in order to save CPU and disk space.
* `--grad.layercp_pin_memory`, `--grad.cachecp_pin_memory`: Don't use memory
  pinning for checkpoints. Once files are used, transfer is slow anyway, and
  pinning may reduce the amount of CPU space available.
* `--grad.checkpoint_temp_dir`: Path to write checkpoint files to. Must point
  to a disk with sufficient free space, ideally some ephemeral storage local
  to compute. Our implementation works with AWS EFS as well, but this can be
  much slower than a local disk.
* `--grad.checkpoint_frac_ram`: Roughly this fraction of available CPU RAM is
  protected and will not be used to store checkpoints. If more than one device
  is used (so `--devices` larger than one), the non-protected memory is split
  between them. Defaults to 0.1. If your code crashes or freezes due to filling
  up CPU memory, consider increasing this value.

Note that training becomes quite a bit slower if most checkpoints have to be
stored to disk. It is always better to choose a compute instance with lots of
CPU memory. You can use `--grad.checkpoint_temp_dir` to be on the safe side,
since file-based checkpoints are used only if the available CPU memory fills
up.


## Evaluation of Fine-tuned Models

Our library provides scripts to evaluate fine-tuned models on test datasets.
While during fine-tuning, a metric is evaluated on a validation set, this is
usually just a part of the development set (which is split into training and
validation set). In general, we also need to compute metrics which are different
from the loss which drives the training. Some naming:

* A **setup** is given by a base model, configuration, and dataset. The
  dataset consists of a development and a test set. For fine-tuning, the
  development set is typically split into training and validation set. The
  model is fine-tuned on the training set, while a validation metric is
  periodically computed on the validation set (every `--eval.interval`
  iterations). Moreover, **checkpoints** are stored periodically (every
  `--train.save_interval` iterations). Use the validation metric values for
  early stopping, or to decide which checkpoints to use for test set
  evaluation.
* A **task** is a tuple of setup and checkpoint. For each evaluation metric,
  the goal is to compute one value per task.
* The test dataset for a setup is partitioned into batches (these are
  micro-batches in the naming used above). The evaluation scripts iterate over
  tuples `(task, batch)`. They can be run on any number of devices in parallel,
  jobs are assigned on a first-come-first-saved basis. The outcome for a job is
  a CSV file containing the metric values for data cases in a batch. These can
  be aggregated into metric values over the whole test set.

The following scripts can be used for evaluation:

* [longcontext_eval](keys_values/evaluation/longcontext_eval.py): Short `eval_long`.
  Run evaluation for a single setup.
* [longcontext_eval_ext](keys_values/evaluation/longcontext_eval_ext.py): Short
  `eval_long_ext`. Run evaluation for several setups, each with its own tasks.

### Evaluation for Single Setup: `eval_long`

Example:
```bash
python keys_values/__main__.py eval_long \
    /home/ubuntu/out/finetune/lora/qwen3_4b/helmet_hotpot_qa_64k/h2o_lr5 \
    --model_type lora \
    --verbose some \
    --devices 2 \
    --batch_size 2 \
    --use_sample_metric True \
    --sample_metric_max_generated_tokens 20 \
    --tasks "step-000310,final,step-000410" \
    --eval_dir "eval"
```

* `/home/ubuntu/out/finetune/lora/qwen3_4b/helmet_hotpot_qa_64k/h2o_lr5` is the
  `--out_dir` path passed to the training run for the setup.
* `--model_type`: Can be "lora" or "full".
* `--devices`: How many devices should the evaluation script use?
* `--batch_size`: Micro batch size for evaluation. Overrides
  `eval.micro_batch_size` from the configuration of the setup.
* `--use_sample_metric`: Some datasets define a sample-based evaluation metric.
  If `True`, this one is computed. Otherwise, the training loss function is
  computed (but on the test set).
* `--tasks`: Name of tasks (or checkpoints) for which evaluation is to run. If
  this is not given, the script runs evaluation for all checkpoints detected
  under the `out_dir`.
* `--eval_dir`: Subdirectory where evaluation result files (and generated
  samples) are written to, see below. Defaults to "eval". Use this to store
  evaluations under different conditions for the same checkpoints.

Note that dataset and configurations are taken from the hyperparameters stored
with checkpoints (these must be the same for all checkpoints). Some of them can
be overwritten:

* `--kv_cache.*`: [KVCacheArgs](./keys_values/finetune/args.py#L51). Allows to
  use a different KV cache policy or different parameters for evaluation than
  what has been used for fine-tuning.
* `--sdpa.*`: [SDPAArgs](./keys_values/finetune/args.py#L555). Allows to
  use a different SDPA kernel or different parameters for evaluation than
  what has been used for fine-tuning.
* `--lora_dropout`: Overwrites `lora.dropout`.

The evaluation script works like this:

* On each device, a list of all jobs (i.e., tuples `(task, batch)`) is created.
* These jobs are worked on in parallel, on a first-come-first-served basis. The
  outcome for a job is a file `<out_dir>/<task>/<eval_dir>/eval_metrics_<no>.csv`,
  a CSV file with one row per case in a batch. Here, `<no>` is the index of the
  first case in the batch. `<eval_dir>` is the value of `--eval_dir`, which
  defaults to "eval". For our example above, this could be
  `.../h2o_lr5/step-000310/eval/eval_metrics_256.csv`.
* Jobs are iterated over in a nested loop, tasks in outer, batches in inner loop.
* A worker locks a job by writing the result file, but with bogus content. Once
  the job is finished, this content is overwritten by the results.
* Whenever a worker switches to a new task, the respective checkpoint is loaded
  there.

Once an evaluation has finished, result files for all jobs have been written.
The script [collect_eval_results](./keys_values/scripts/collect_eval_results.py)
can be used to collect all results into a single CSV file. Currently, this script
has to be adapted to work for different setups. If a setup is stored out `out_dir`,
the outcome of this script is a file `<out_dir>/eval_metrics_all.csv`, which
collects all individual results. Moreover, the average evaluation metric per task
is printed for each task. The script also outputs the number of jobs which were
read for each task. If some of these numbers are too low, this may be due to lock
files which have not properly been removed for a failed worker. In this case,
clean up the lock files (see below) and run the script again: it will compute only
the missing jobs.

When workers are stopped before they can finish all jobs, there are in general
left-over lock files. Simply restarting the evaluation risks that metrics are not
evaluated for these jobs. In such a case, you obtain average metric values which
can be wrong. Use the script [cleanup_evaluation](./keys_values/scripts/cleanup_evaluation.py)
in order to remove left-over lock files. Currently, this script has to be adapted
to work for different setups.

### Evaluation for Several Setups: `eval_long_ext`

Example:
```bash
python keys_values/__main__.py eval_long_ext \
    ./test_eval.yaml \
    --verbose some \
    --devices 2 \
    --batch_size 2 \
    --use_sample_metric True \
    --sample_metric_max_generated_tokens 20
```

Here, `test_eval.yaml` is a YAML file describing the setups and the tasks for setup.
For example:
```yaml
- out_dir: /home/ubuntu/out/finetune/lora/qwen3_4b/helmet_hotpot_qa_64k/h2o_lr5
  model_type: lora
  eval_tasks:
    - step-000450
    - step-000010
    - final
- out_dir: /home/ubuntu/out/finetune/lora/qwen3_4b/helmet_nq_64k/slr_lr5
  model_type: lora
  eval_tasks:
    - step-000260
    - step-000010
    - final
- out_dir: /home/ubuntu/out/finetune/full/qwen3_4b/helmet_hotpot_qa_32k/h2o_lr5
  model_type: full
  eval_tasks:
    - step-000420
    - step-000010
    - final
```

A setup entry can also contain `kv_cache` and `sdpa` fields, being nested
dictionaries. If an entry does not contain a `eval_tasks` field, then all
checkpoints found there are tasks. Jobs are iterated over in a nested loop,
outer over setups, middle over tasks, inner over batches.

### Writing out Generated Samples

By default, the evaluation scripts write out metric values only. If
`--use_sample_metric True`, the metric depends on a sample sequence generated
from the model. In this case, the generated samples can be written out as
well. Example:
```bash
python keys_values/__main__.py eval_long \
    /home/ubuntu/out/finetune/lora/qwen3_4b/helmet_hotpot_qa_64k/h2o_lr5 \
    --model_type lora \
    --verbose some \
    --devices 2 \
    --batch_size 2 \
    --use_sample_metric True \
    --tasks "step-000310,final,step-000410" \
    --num_store_generated_samples 100
```

This will not only write out files for metric values, but also for generated
samples. The latter is done for at most the initial 100 cases in the dataset.
If you like to write out samples for all dataset cases, set this to a very
large number.

Generated samples are written to files
`<out_dir>/<task>/<eval_dir>/generated_samples_<no>.yaml`. Example:
```yaml
- idx: 225
  output: Debbie Gibson
  raw_target:
  - Debbie Gibson
  - American singer - songwriter - actress Debbie Gibson
  sft_target: American singer - songwriter - actress Debbie Gibson
  sub_exact_match: 1.0
- idx: 343
  output: James Lafferty
  raw_target:
  - James Martin Lafferty
  sft_target: James Martin Lafferty
  sub_exact_match: 0.0
```

- `idx`: Index of case in dataset.
- `output`: Generated sample.
- `raw_target`: List of target strings the `sub_exact_match` depends upon. This
  metric is 1 if at least one of these target strings is a substring in `output`.
- `sft_target`: Target string which would be used in supervised fine-tuning.

Extra tooling:
- Use [collect_gen_samples](./keys_values/scripts/collect_gen_samples.py) to
  collect results. This works like `collect_eval_results`.
- Use [cleanup_gen_samples](./keys_values/scripts/cleanup_gen_samples.py) to
  clean up results. This works like `cleanup_evaluation`.

### Evaluation for Single Checkpoints

The evaluation scripts can also be used for checkpoints not created by our
fine-tuning scripts. For example, you may want to compare against checkpoints
which were trained using other frameworks, or were downloaded from Hugging
Face directly.

To this end, use the `checkpoint_dir` argument. For example:
```bash
python keys_values/__main__.py eval_long \
    /home/ubuntu/out/finetune/lora/qwen3_4b/baseline/helmet_hotpot_qa_64k/h2o_lr5 \
    --checkpoint_dir /home/ubuntu/out/finetune/checkpoints/mycheckpoint \
    --model_type lora \
    --verbose some \
    --devices 2 \
    --batch_size 2 \
    --use_sample_metric True \
    --sample_metric_max_generated_tokens 20
```

* `/home/ubuntu/out/finetune/lora/qwen3_4b/baseline/helmet_hotpot_qa_64k/h2o_lr5` is the
  `--out_dir` path, but checkpoints are not loaded from there.
* Instead, a single checkpoint is read from
  `/home/ubuntu/out/finetune/checkpoints/mycheckpoint`, the value of `--checkpoint_dir`.
* Results are written to `<out_dir>/<eval_dir>/eval_metrics_<no>.csv`.

The scripts [collect_eval_results](./keys_values/scripts/collect_eval_results.py)
and [cleanup_evaluation](./keys_values/scripts/cleanup_evaluation.py) work in
the same way, except you need to pass `multiple_tasks=False` to the `main`
functions (or set `is_baseline=True`).

You can also use `eval_long_ext` to run evaluations over several checkpoints.
For example:
```bash
python keys_values/__main__.py eval_long_ext \
    ./test_eval.yaml \
    --verbose some \
    --devices 2 \
    --batch_size 2 \
    --use_sample_metric True \
    --sample_metric_max_generated_tokens 20
```

Here, `test_eval.yaml` is a YAML file describing the setups (where each setup
is a separate checkpoint). For example:
```yaml
- out_dir: /home/ubuntu/out/finetune/lora/qwen3_4b/baseline/helmet_hotpot_qa_64k/h2o_lr5
  model_type: full
  checkpoint_dir: /home/ubuntu/out/finetune/checkpoints/hotpot_qa_64k/merged
  kv_cache:
    name: h2o-torch-quantized8
    cache_length: 32768
    chunk_size: 2048
- out_dir: /home/ubuntu/out/finetune/lora/qwen3_4b/baseline/helmet_nq_64k/slr_lr5
  model_type: full
  checkpoint_dir: /home/ubuntu/out/finetune/checkpoints/nq_64k/merged
  kv_cache:
    name: smart-lastrec-torch-quantized8
    cache_length: 32768
    chunk_size: 2048
```

Note how `kv_cache` overwrites the hyperparameter setup of the checkpoint, which
is useful if you want to evaluate a checkpoint with different KV cache strategies.

#### Format of Checkpoint

Our evaluation scripts require checkpoints to be stored in a particular way,
as produced by our fine-tuning scripts. The information here is relevant if
you try to import checkpoints from elsewhere.

The script [convert_lora_to_litgpt.sh](./keys_values/scripts/convert_lora_to_litgpt/convert_lora_to_litgpt.sh)
shows how checkpoints written by Hugging Face can be imported. Please also read
[hf_lora_to_litgpt_workflow.md](./keys_values/scripts/convert_lora_to_litgpt/hf_lora_to_litgpt_workflow.md).
This is specific to LoRA and a particular base model being used, so make sure
to modify them accordingly. In a nutshell, a checkpoint directory needs to
contain:

* Model weights in LitGPT format: `lit_model.pth` for full weights
  (`model_type = "full"`) `lit_model.lora.pth` for LoRA weights only
  (`model_type = "lora"`; all others are loaded from the base model).
  If the head model has parameters as well: `head_model.pth`.
* `tokenizer.json`, `tokenizer_config.json`: Tokenizer parameters. If these
  are not part of the checkpoint, they are loaded from the base checkpoint.
* `hyperparameters.yaml`: This is specific to LitGPT and our code, so needs
  to be added for external checkpoints. It mostly specifies the dataset
  (`data` field) and the base model (`checkpoint_dir` field). Note that
  certain fields (`kv_cache`, `sdpa`) can be overwritten in the evaluation
  script. A simple way to obtain this file for your checkpoint is to run
  our fine-tuning script with a setup which uses the same base model and
  dataset you want to use. Examples for some `Helmet` datasets and the
  `Qwen/Qwen3-4B-Instruct-2507` base model are given in
  `keys_values/scripts/convert_lora_to_litgpt`.
* `model_config.yaml`: This is specific to LitGPT and our code, so needs
  to be added for external checkpoints. It specifies the configuration of
  the base model. A simple way to obtain this file for your checkpoint is to
  run our fine-tuning script with a setup which uses the same base model you
  want to use. An example for the `Qwen/Qwen3-4B-Instruct-2507` base model is
  [model_config.yaml](./keys_values/scripts/convert_lora_to_litgpt/model_config.yaml).
* `generation_config.json`: This file typically comes with Hugging Face
  checkpoints, it specifies parameters to be used for token generation.
  An example for the `Qwen/Qwen3-4B-Instruct-2507` base model is
  [generation_config.json](./keys_values/scripts/convert_lora_to_litgpt/generation_config.json).


## Implementing New KV Cache Policies

Currently supported KV cache policies are detailed
[here](#kv-cache-policy-and-configuration). We provide a clean and simple
abstraction of KV caching, which makes it simple to implement other policies.
Researchers do not need to care about details such as cache quantization
(just pick a buffer from what we provide) or scaled dot product attention, but
can focus on the essentials. Here, we detail the most important classes to
start from.

### [AttnWeightsKVCache](./keys_values/kvcache/attn_weights.py#L283)

Choose this base class to implement a KV cache policy which makes score-based
decisions. The score values may depend on attention weights (summed over the
query axis). For a concrete example, look at
[H2OKVCache](./keys_values/kvcache/h2o.py#L28). The base class supports a few
features generically:

* Score computations and eviction decision making, by way of
  `next_positions` and `_update`. This is for scores which depend on attention
  weights, so that `update_requires_attn_weights` returns `True`. Overwrite
  `_compute_scores` to implement your score.
* Grace period is implemented generically. All you need to do is to return
  scores for slots outside the grace region in `_compute_scores`.
* Support of replay logging and gradient computation. This should work out of
  the box. If replaying your cache needs more information than stored in
  [AttnWeightsReplayLog](./keys_values/kvcache/attn_weights.py#L39), you need
  to create a subclass.

**Note**: `AttnWeightsKVCache` allows the KV information for tokens to be in
the cache for some `(b, h)`, batch dimensions and heads, but not for others.
This means that `token_positions` is a genuine 3D index. If your score-based
cache policy does not require this (so that KV information for a token is
either in the cache for all `(b, h)`, or not at all), it may be better to not
inherit from `AttnWeightsKVCache`. This is because the fact that `token_positions`
is essentially 1D, is used to save time and memory downstreams.

### [KVCacheWithBuffers](./keys_values/kvcache/basics.py#L42)

Choose this base class to implement a KV cache policy which makes use of one of
the provided buffer strategies (subclasses of
[KVCacheBuffers](./keys_values/kvcache/buffers.py#L128)), and if
`AttnWeightsKVCache` does not work for you or is not needed. The separation
between KV cache policy and buffer strategy is an important aspect of our
abstraction and has a number of direct advantages. Policies and strategies can
be combined at will. Also, we support buffer de-allocation and re-allocation,
which is important to save GPU memory during the backward pass.

### [DefaultKVCache](./keys_values/kvcache/base.py#L383)

Choose this base class to implement a KV cache policy where scaled dot product
attention (SDPA) and position encoding can be factored out, and if
`KVCacheWithBuffers` does not work for you.

Maybe you like to wrap some code which comes with its own buffer strategy.
However, consider extracting the strategy and contribute it separately, so that
other cache policies can make use of it as well.

### [KVCache](./keys_values/kvcache/base.py#L68)

Choose this base class only if all others do not apply. Your code will have to
deal with SDPA, position encoding and buffer strategies. We recommend to use
this base class only to wrap existing monolithic code.


## Profiling GPU Memory and Runtime

There is nothing special about this library when it comes to profiling tools.
Here, we just review what we tried so far.

### Profiling GPU Memory

This is based on https://pytorch.org/blog/understanding-gpu-memory-1/. It shows
how to profile GPU memory usage during certain parts of forward and backward pass.

GPU memory profiling is activated with the CL argument `--record_gpu_memory_snapshots 100000`.
The number is the `max_entries` argument for `torch.cuda.memory._record_memory_history`.
The kind of profiling is chosen with `--record_gpu_memory_kind`, with values 0, 1,
2, 3. All of them write pickle files to `${OUT_DIR}/gpu_memory_snapshots/`. For
`record_gpu_memory_kind=0`:

* `${OUT_DIR}/gpu_memory_snapshots/iteration${ITER}/snapshot_initial.pickle`:
  From start of iteration until backward over top-most layer. Includes the
  forward pass for activation checkpoints and KV cache logs, as well as the
  backward for the head model.
* `${OUT_DIR}/gpu_memory_snapshots/iteration${ITER}/snapshot_layer${FST_LAYER_IDX}.pickle`:
  Backward over one row of cells. Here, `FST_LAYER_IDX` the index of the first
  layer for the row of cells.

Here, `OUT_DIR` is given by the CL option `--out_dir ${OUT_DIR}`, `ITER` is the
iteration number. Copy the snapshot files from the GPU instance.

To watch a snapshot, you can try to upload the pickle file to their web
interface at https://docs.pytorch.org/memory_viz. If this does not work for you,
you need a script from `PyTorch`. Clone the `PyTorch` sources to `PYTORCH_PATH`, then
run:
```bash
python3 ${PYTORCH_PATH}/torch/cuda/_memory_viz.py trace_plot snapshot_layer${FST_LAYER_IDX}.pickle -o snapshot_layer${FST_LAYER_IDX}.html
```
You can now open the resulting HTML file in your browser.

For a healthy run, you should see:

* Brief initial phase with little memory being used. This is the forward pass
  for KV cache checkpointing
* Train of pyramids, one for each cell in the row
* All but the last pyramid has a number of layers proportional to how many
  chunks are in the cell. There are also high but narrow spikes on top of the
  downward slope, one per chunk. The layers correspond to tensors stored in the
  `autograd` graph. If `autograd` saved tensors packing works properly, none of
  them should be as large as the KV cache buffers. The narrow spikes are
  memory required in MHA backward computations.
* The final pyramid corresponds to the cell with the prefill chunk, where
  more memory is required. Its shape depends on internals of SDPA implementations
  in `PyTorch`.
* Memory at the end of the recording should be roughly the same as at the start.
  In particular, GPU memory should not build up across several snapshots

### Profiling GPU Runtime

We focus on [Nvidia Nsight Compute](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html).

* Annotate ranges with `torch.cuda.nvtx.range_push(<name>)` (start) and
  `torch.cuda.nvtx.range_pop()` (end). You'll see these ranges in the final
  visualization.
* Run the script you'd like to profile as follows.

```bash
PYTORCH_ALLOC_CONF=expandable_segments:True \
KEYSVALS_LOG_DIR="<my_log_dir>" \
nsys profile --trace=cuda,nvtx --output <report_name> \
    python3 keys_values/__main__.py finetune_long_lora [...]
```

Once the script terminates or is stopped, results are written to
`<report_name>.nsys-rep`. You can then use `nsys-ui` to look at results.


## Publications

If you use this library, please do cite the following publication:

Matthias Seeger, Zeyu Zhang, Vihang Patil, Konstantinos Benidis, Sebastian Schelter<br>
Learning how to Forget: Fine-tuning for Long-Context Sparse Attention<br>
[arXiv:2608.19920 \[cs.CL\]](https://arxiv.org/abs/2608.19920)

```bibtex
@techreport{Seeger:26,
  author      = {Seeger, M. and Zhang, Z. and Patil, V. and Benidis, K. and Schelter, S.},
  title       = {Learning how to Forget: Fine-tuning for Long-Context Sparse Attention},
  number      = {arXiv:2608.19920 [cs.CL]},
  year        = {2026}
}
```

### Live long-context metrics with TensorBoard

For a single training dashboard, use the existing `logger_name=tensorboard`
setting. For separate worker traces alongside your usual logger, install
TensorBoard on each host and set this variable before running your existing
`finetune_long_full` or `eval_long_ext` command:

```bash
python -m pip install tensorboard
export KV_TENSORBOARD_DIR="/shared/runs/experiment-01/$(hostname)"
```

Use a fresh experiment name for each run. For distributed data parallel (DDP)
jobs, mount the same storage on each host and set the variable on each host
before launching its workers. Host subdirectories separate machines even when
rank numbers restart at zero. This records metrics for an existing job and
does not configure distributed launch. On the machine reading the shared path:

```bash
tensorboard --logdir /shared/runs/experiment-01 --host 127.0.0.1
```

Open http://127.0.0.1:6006 on that machine. Select a host and `train/rank-N`.
At the training log interval, compare `loss` and `iter_time` (seconds).
Validation writes its actual metric (typically `val_loss`) and `val_time` in
seconds only when evaluated. Reduced validation values may repeat across ranks.
`memory_cudaN` measures used GiB on each visible GPU, including other processes.

For evaluation, `eval-0/rank-N` is the first setup. Each worker logs the batch
mean and `eval_time` in seconds for batches it evaluates. Gaps in batch indices
are expected when workers divide the work. These are batch values, not a
dataset average. Writers flush every ten seconds and close on exit.

Unset `KV_TENSORBOARD_DIR` to disable the additional output. To check the
event files on CPU without training, install TensorBoard and run
`python -m pytest test/test_dashboard.py` from the repository root.
