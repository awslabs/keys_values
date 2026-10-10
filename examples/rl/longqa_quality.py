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
Inference-quality precursor: dense vs H2O on long-context key-value retrieval.

Takes ONE checkpoint and measures answer accuracy (substring exact match) on
the same set of long-context QA examples under a full (dense) KV cache vs H2O
at several cache budgets. If H2O already degrades accuracy at inference, RL
won't fix it; if it holds, the dense-vs-H2O GRPO comparison is worth running.

    python examples/rl/longqa_quality.py --device cuda \
        --model Qwen/Qwen2.5-0.5B-Instruct \
        --context-len 8192 --n-examples 40 --h2o-budgets 1024,2048,4096
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from litgpt.prompts import PromptStyle, has_prompt_style, load_prompt_style
from litgpt.tokenizer import Tokenizer
from litgpt.utils import (
    auto_download_checkpoint,
    check_valid_checkpoint_dir,
)

sys.path.insert(0, str(Path(__file__).parent))
from longqa_task import build_dataset, left_pad  # noqa: E402

from keys_values.finetune.args import KVCacheArgs, SDPAArgs
from keys_values.finetune.utils import load_checkpoint
from keys_values.rl.runtime import SingleDevice
from keys_values.config import Config
from keys_values.data.constants import LIT_MODEL_FNAME
from keys_values.evaluation.metrics import sub_exact_match
from keys_values.kvcache.factory import (
    KVCacheFactory,
)
from keys_values.kvcache.new.factory import deallocate_kv_cache_buffers_of_model
from keys_values.model import GPT
from keys_values.rl.grpo.loop import create_rollout_inference
from keys_values.rl.grpo.rollout import generate_completions
from keys_values.rl.grpo.rope import (
    rl_mha_and_cache_kwargs,
    rl_position_encoding,
)


@torch.no_grad()
def eval_accuracy(
    gpt_model,
    examples,
    cache_name,
    cache_length,
    dtype,
    max_new,
    chunk_size,
    fast_generate_chunk_size,
    batch_size,
    tokenizer,
    pad_id,
    eos_id,
    fabric,
    args,
    config,
):
    deallocate_kv_cache_buffers_of_model(gpt_model)
    # H2O-family: protect the recently read tail (see issue #140 discussion).
    ckw = (
        {"grace_period": cache_length // 16}
        if cache_name.startswith(("h2o", "qh2o")) and "orig" not in cache_name
        else {}
    )
    # Attention as finetune and eval configure it: _sdpa_mode picks PyTorch
    # SDPA for prefill, FlashInfer for chunks that need attention weights and
    # FlexAttention otherwise; the fast single-token graph runs FlexAttention
    # with these kv_lens. Also updates `ckw`: the caches build
    # their own MHA.
    # Standard RoPE at every width (rl_position_encoding, #204): the
    # caches share the model's encoding object.
    mha_kwargs = rl_mha_and_cache_kwargs(
        attention_forward_temp_size_gb=None,
        config=config,
        pos_encoding=gpt_model.mha.pos_encoding,
        kv_cache=KVCacheArgs(
            name=cache_name,
            cache_length=cache_length,
            chunk_size=chunk_size,
            cache_kwargs=ckw,
        ),
        sdpa=SDPAArgs(
            flex_attention=fabric.device.type == "cuda",  # Flex needs CUDA
            flex_extend_kv=False,
            flashinfer_attention=not args.disable_flashinfer,
        ),
        devices=1,
    )
    gpt_model.assign_kv_caches(
        KVCacheFactory.create(
            gpt_model=gpt_model,
            name=cache_name,
            max_batch_size=batch_size,
            cache_length=cache_length,
            dtype=dtype,
            cache_kwargs=ckw,
        )
    )
    # One inference object per set of caches (it keeps the caches it was
    # created with)
    inference = create_rollout_inference(
        gpt_model, chunk_size, fast_generate_chunk_size
    )
    gpt_model.eval()
    correct, total, gen_lens = 0, 0, []
    for i in range(0, len(examples), batch_size):
        batch = examples[i : i + batch_size]
        prompt_ids = left_pad([e.prompt_ids for e in batch], pad_id).to(fabric.device)
        gpt_model.set_max_seq_length(int(prompt_ids.shape[1]) + max_new)
        completions = generate_completions(
            inference=inference,
            prompt_ids=prompt_ids,
            max_new_tokens=max_new,
            temperature=1.0,
            top_k=1,
            top_p=1.0,
            eos_token_id=eos_id,
            pad_token_id=pad_id,
        )
        for row, ex in zip(completions, batch):
            toks = row[row != pad_id]
            text = tokenizer.decode(toks) if toks.numel() else ""
            gen_lens.append(int(toks.numel()))
            correct += int(sub_exact_match(text, ex.target))
            total += 1
    return correct / max(total, 1)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    p.add_argument("--context-len", type=int, default=8192)
    p.add_argument("--n-examples", type=int, default=40)
    p.add_argument("--tasks", default="needle_last,needle_first,recency")
    p.add_argument(
        "--caches",
        default="h2o-torch-quantized8,smart-lastrec-torch-quantized8,lastrec-torch-quantized8",
        help="Sparse eviction policies to compare against the dense baseline.",
    )
    p.add_argument("--h2o-budgets", default="1024,2048")
    p.add_argument("--max-new-tokens", type=int, default=16)
    p.add_argument("--chunk-size", type=int, default=512)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--access-token", default=None)
    p.add_argument(
        "--fast-generate-chunk-size",
        type=int,
        default=0,
        help="0 (default): per-token generation. N > 0: fast single-token "
        "inference: tokens are generated in chunks of N by one compiled graph "
        "(FlexAttention with kv_lens on CUDA). One inference object per "
        "cache configuration.",
    )
    p.add_argument(
        "--disable-flashinfer",
        action="store_true",
        help="Do not use the FlashInfer kernels (SDPAArgs(flashinfer_attention="
        "False)), e.g. for GQA group sizes they reject; H2O chunks then use "
        "the 2x FlexAttention baseline on CUDA.",
    )
    args = p.parse_args()

    budgets = [int(x) for x in args.h2o_budgets.split(",")]
    task_modes = [t.strip() for t in args.tasks.split(",")]
    sparse_caches = [c.strip() for c in args.caches.split(",")]
    dtype = torch.float32 if args.device == "cpu" else torch.bfloat16
    fabric = SingleDevice.create(args.device)

    checkpoint_dir = auto_download_checkpoint(
        model_name=args.model, access_token=args.access_token
    )
    tokenizer = Tokenizer(checkpoint_dir)
    config = Config.from_file(checkpoint_dir / "model_config.yaml")
    prompt_style = (
        load_prompt_style(checkpoint_dir)
        if has_prompt_style(checkpoint_dir)
        else PromptStyle.from_config(config)
    )
    pad_id = tokenizer.processor.token_to_id("<|endoftext|>")
    if pad_id is None:
        pad_id = int(tokenizer.eos_id) if tokenizer.eos_id is not None else 0
    eos_id = int(tokenizer.eos_id) if tokenizer.eos_id is not None else None

    with fabric.init_module(empty_init=True):
        gpt_model = GPT(config, pos_encoding=rl_position_encoding(config))
    check_valid_checkpoint_dir(checkpoint_dir)
    load_checkpoint(gpt_model, checkpoint_dir / LIT_MODEL_FNAME)
    gpt_model.to(fabric.device)

    print(
        f"\nmodel={args.model}  device={args.device}  target_ctx={args.context_len}  "
        f"n={args.n_examples}  budgets={budgets}"
    )
    print("accuracy = substring exact-match of the retrieved value\n")

    def run(examples, cache, cl):
        return eval_accuracy(
            gpt_model,
            examples,
            cache,
            cl,
            dtype,
            args.max_new_tokens,
            args.chunk_size,
            args.fast_generate_chunk_size,
            args.batch_size,
            tokenizer,
            pad_id,
            eos_id,
            fabric,
            args,
            config,
        )

    for mode in task_modes:
        examples = build_dataset(
            tokenizer,
            prompt_style.apply,
            args.context_len,
            args.n_examples,
            seed=args.seed,
            device=fabric.device,
            mode=mode,
        )
        lens = [int(e.prompt_ids.size(0)) for e in examples]
        max_len = max(lens)
        dense_cl = max_len + args.max_new_tokens + 8
        print(f"### task={mode}  (actual_ctx max={max_len})")
        hdr = f"{'policy':>28} {'budget':>7} | {'accuracy':>8}"
        print(hdr)
        print("-" * len(hdr))
        dense_acc = run(examples, "dense-default", dense_cl)
        print(
            f"{'dense (full attention)':>28} {'full':>7} | {dense_acc:>8.3f}  <- baseline"
        )
        for cache in sparse_caches:
            for b in budgets:
                acc = run(examples, cache, b)
                short = cache.split("-torch")[0].split("-default")[0]
                print(
                    f"{short:>28} {b:>7} | {acc:>8.3f}  ({acc - dense_acc:+.3f} vs dense)"
                )
        print()
    print("Done.")


if __name__ == "__main__":
    main()
