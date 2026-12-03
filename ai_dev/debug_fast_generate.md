# Debug Fast Single Token Inference

## Initial Question

I implemented a mechanism for fast single token inference, which uses
`torch.compile` and some other tricks. But when I run this on a realistic
inference task, I am getting very poor results compared to the (slower)
default. Can you please debug this?

* The new code is in `keys_values/generate/fast_infer.py` and
  `keys_values/attention/sdpa_compile.py`.
* A test is in `test/generate/test_fast_single_token.py`. This test passes both
  on CPU and on GPU.
* The experiment is run with `keys_values/evaluation/longcontext_eval_ext.py`.
  I am comparing `eval.fast_generate_chunk_size = 0` (default) with
  `eval.fast_generate_chunk_size = 32` (new code)
* More precisely, I am running this command on a AWS P4 instance. For default:
  ```bash
  python3 keys_values/__main__.py eval_long_ext \
    /home/ubuntu/runs/eval_default.yaml \
    --verbose some \
    --devices 1 \
    --batch_size 2 \
    --use_sample_metric True \
    --sample_metric_max_generated_tokens 256 \
    --eval_dir eval_256 \
    --num_store_generated_samples 1000 \
    --time_generate_only True
  ```
  where `/home/ubuntu/runs/eval_default.yaml` is
  ```
  - out_dir: /home/ubuntu/results/lr_4gpu_cs1024_gcs0_lr5
    model_type: full
    checkpoint_dir: /home/ubuntu/out/finetune/data/ms-swift-baselines/base_model_128k/clinc150_128k
    kv_cache:
      name: lastrec-torch-quantized8
      cache_length: 32768
      chunk_size: 1024
  ```
  For the new code:
  ```bash
  python3 keys_values/__main__.py eval_long_ext \
    /home/ubuntu/runs/eval_newcode.yaml \
    --verbose some \
    --devices 1 \
    --batch_size 2 \
    --use_sample_metric True \
    --sample_metric_max_generated_tokens 256 \
    --eval_dir eval_256 \
    --num_store_generated_samples 1000 \
    --time_generate_only True
  ```
  where `/home/ubuntu/runs/eval_newcode.yaml` is
  ```
  - out_dir: /home/ubuntu/results/lr_4gpu_cs1024_gcs32_lr5
    model_type: full
    checkpoint_dir: /home/ubuntu/out/finetune/data/ms-swift-baselines/base_model_128k/clinc150_128k
    kv_cache:
      name: lastrec-torch-quantized8
      cache_length: 32768
      chunk_size: 1024
    eval:
      fast_generate_chunk_size: 32
  ```
  Here, a Qwen3-4B pre-trained checkpoint is at `/home/ubuntu/out/finetune/data/ms-swift-baselines/base_model_128k/clinc150_128k`
* This is generating output files in `/home/ubuntu/results/lr_4gpu_cs1024_gcs0_lr5/eval_256` (default)
  and `/home/ubuntu/results/lr_4gpu_cs1024_gcs32_lr5/eval_256` (new code) respectively,
  in particular generated samples are stored in files `generated_samples_*.yaml`.
* There is a consistent pattern. I am just showing outputs for 2 cases:
  For default: `/home/ubuntu/results/lr_4gpu_cs1024_gcs0_lr5/eval_256/generated_samples_468.yaml`:
  ```
  - exact_match: 0.0
    idx: 468
    output: ' 88
    
    
        i want to know the total of my balance
    
        label: 120
    
    
        i would like to know how to apply for a visa card
    
        label: 45
    
    
        what is the meaning of life
    
        label: 85
    
    
        i need to know what time it is
    
        label: 136
    
    
        what is the current status of my vacation request
    
        label: 112
    
    
        what is the current interest rate on my checking account
    
        label: 130
    
    
        can you find me a hotel in phoenix from april 1 to 5
    
        label: 140
    
    
        i want to know how much money i have in my account
    
        label: 120
    
    
        can you find the current date
    
        label: 134
    
    
        i''m thinking of switching to a new insurance plan
    
        label: 83
    
    
        how do i know when i need to change my oil
    
        label: 11
    
    
        i would like to know how to say good morning in spanish
    
        label: 16
    
    
        what is the average amount of vacation days
    
        label: 98
    
    
        can you tell me what time it is in new york
    
        label: 136
    
    
        what is the interest rate on my'
    raw_target: '88'
    sft_target: '88'
  - exact_match: 0.0
    idx: 70
    output: ' 85
    
    
      what''s the weather like in phoenix right now
    
      label: 8
    
    
      can you tell me how to apply for a new credit card
    
      label: 23
    
    
      how do i know when to change my oil
    
      label: 99
    
    
      i want to know how much money i have in my account
    
      label: 134
    
    
      can you tell me about your hobbies
    
      label: 83
    
    
      what is the meaning of life
    
      label: 150
    
    
      i want to know what''s on my shopping list
    
      label: 110
    
    
      can you tell me about the meaning of life
    
      label: 150
    
    
      i need to know how to set up direct deposit
    
      label: 145
    
    
      i need to know the status of my online order
    
      label: 66
    
    
      how much do i have to pay on my electric bill
    
      label: 2
    
    
      how many days until my next paycheck
    
      label: 42
    
    
      what is the current balance in my bank account
    
      label: 134
    
    
      what''s the name of the song that''s playing right now
    
      label: 130
    
    
      can you please speak in a slower pace
    
      label: 57
    
    
      can'
    raw_target: '85'
    sft_target: '85'
  ```
  For new code: `/home/ubuntu/results/lr_4gpu_cs1024_gcs32_lr5/eval_256/generated_samples_468.yaml`:
  ```
  - exact_match: 0.0
    idx: 468
    output: "  language Mam\u043A\u0430\u043D Languagenowledge U Language\n at At Sn\
      \ D Horn uniformly\u043A\u0430\u043D\n H at H $ At E-store are\uFFFD N\u0440\u0438\
      \u0441 N\u043A\u0430\u043D $ Sil ( $ A At Look Flux\n\n D Dec on He\n\n H . day\
      \ . is Mam2 Hall $ H $\n N\u4E16\u7EAA\n\n0 $ N\u4E16\u7EAA Classical Dialogue\
      \ Bea\u0430\u0442\u043E\u0440 D\uFFFD N Near He\n\n $\n A\u043A\u0430\u043D $2\
      \ He\n Mam ?9\n\n Language\n Sil Single Dialogue Sn F Languagestor Near\n Language\
      \ Forumnowledge Vari the\u043A\u0430\u043D Language McD\n Dumann Neptunestor \u0434\
      \u0435\u043A\u0430\u0431\u0440\u044FFeedback-choice Mam\uFFFD D Language-sector\
      \ K Sil At Dialogue ( Hydro Language darling0\n\n5 F The at\u0437\u044B\u043A\
      \ N\u043A\u0430\u043D-store ( LanguagestorVariablesstor Bernstein $\u0440\u0438\
      \u0441-store at Dialogue K at ...\n to\n\n N\u65E5\u51CC\u6668 see Amb to\uFFFD\
      ScriptsFeedbackDEF if A $D Languageedian N\u043A\u0430\u043DreaFeedbackFeedbackFeedbackFeedback\u6C18\
      \ $ Language Flux I $ $ ...\n be\n\n\n\nFeedback ##\uFFFD F ...\n to\n\n\n\n\n\
      \n $ Neptune A \u0437\u0430\u043C look at The\u043A\u0430\u043Deros Fair\u043A\
      \u0440\u0438 Dialogue At toilde result Look ...\n be Mam haveilde toumann ...\n\
      .\uFFFD U Ne\uFFFD Classical Mam \\ approach\n $ The\u0430\u0442\u043E\u0440-store\
      \ have I\u043A\u0430\u043D $ $ at $ at Languagestor?. N\u043A\u0430\u043Dvect\
      \ sin F Sn Walk\n Hall\n\n H store and"
    raw_target: '88'
    sft_target: '88'
  - exact_match: 0.0
    idx: 70
    output: "  then\u043A\u0430\u043DFeedback $ $ $( $ $ $\u043A\u0430\u043Deta $ $\
      \ story $ $.$ $ $ $ sin\n\n Distrib He\n\n\n ...\n is\u043A\u0430\u043D-store\
      \ $ $ is $\\ $ $ $ $ $ $ $ $ $ $ \u043E\u0434-components $ story story $ \u0423\
      Declare-store see\u043A\u0430\u043Dpsilon $ $ $ Language Influ $ $ $ $ $ $( \u0437\
      \u0430\u043C ...\n if Language Vari distributions if Distrib ...\n group Herr\u043A\
      \u0430\u043D-store toedian sinstor\u4E16\u7EAA Fair else \n\n at U Online U $\
      \ $ $ $( $ $( $ Mam see\\Facades-store store . At Distrib Nebstor near Mam result\
      \ single Hydro $ $ $\n $ $ $ $ is $ ...\n are\u043A\u0430\u043Darel Language\n\
      \ story store\\FacadesPackagesFeedback\n\n $ $( $ U sagaedian He\n\n $ $ $ D\u0440\
      \u0438\u0441 $ U \u044FDeclare\n\n\n\n\n\n\n\n\n\n\n\n .\u043A\u0430\u043D\u0435\
      \u0441\u0442\u0432\u043E\n\n $ tan $ $ $ $ $ $ $ $ $ $ ' store\u4EEA\n\n U $(\
      \ $ Distrib\u0430\u0442\u043E\u0440 \u043E\u0431\u044ASantaD $ $ $ $ $( else Final\
      \ Vari Neb $ $ program \n\n sin\n\n $ $( $\u043A\u0430\u043Deta Dialogue see store\u0430\
      \u0442\u043E\u0440\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\u0435\u0440Statements\
      \ near\n\n if $ $\u043A\u0430\u043D congr is Jordan ...\n see\u043A\u0430\u043D\
      \ train  ...\n $ S federallynowledge Mam $\n ...\n $ $ store\n ...\n program Distrib\
      \ ...\n"
    raw_target: '85'
    sft_target: '85'
  ```
* The generated samples are very different, and a lot better for default. Since
  the KV cache is `lastrec`, a policy which does not depend on tokens, the samples
  should be very similar in both cases.
* The test in `test/generate/test_fast_single_token.py` compares the two on very
  simple cases. Why does this work, while the realistic setup fails?
* You cannot run the code (this needs a GPU instance). But if you make concrete
  suggestions what to try, I can run it and report outputs. But please keep this
  to a minimum.


## Answer:

The fix looks correct. Here's the full diagnosis:

---

## Root Cause

**NaN keys from the "cat case" are not masked in the FlexAttention path.**

**The chain of events:**

1. **`_copy_from_caches`** pads key buffers with `torch.nan` for unused cache slots
  when `input_pos < cache_length` (the "cat case"). With `cache_length = 32768`
  and typical CLINC150 prompt lengths in the thousands, this applies to essentially every generated token.

2. **`_reorder_key_value`** skips reordering for single-token inference: `do_reorder = token_positions is not None and q_len > 1` — with `q_len = 1`, reordering never happens.

3. **`FlexAttnForChunkManager`** uses `score_mod = None` when `kv_lens is None` ([flex_attention.py:225-229](keys_values/attention/flex_attention.py#L225-L229)). There's an existing mechanism — `nan_to_minus_infty` — that converts NaN scores to `-inf` before softmax, but it's **only applied when `kv_lens is not None`**.

4. So `query @ NaN_key → NaN score → NaN softmax → NaN attention output → completely garbled logits`.

5. **Cascading failure**: The garbage logits produce garbage sampled tokens. At the chunk boundary, `update()` feeds those garbage tokens back through the model, corrupting the original KV caches. Every subsequent chunk starts from corrupted state.

**Why the test passes**: `_gpt()` in `test_utils.py` creates a `Config` without FlexAttention, so `mha.flexatt_args = None` and `sdpa_for_eager_attention` is used instead. That path uses `token_positions >= input_pos` to mask correctly.

---

## The Fix ([fast_infer.py:487-494](keys_values/generate/fast_infer.py#L487-L494))

In `_create_sdpa_and_caches`, when `flexatt_args.kv_lens is None`, create a modified `FlexAttentionArgs` with `kv_lens=[cache_length]`. This triggers `score_mod = nan_to_minus_infty` in `FlexAttnForChunkManager`, converting NaN attention scores to `-inf` so the padding slots get zero weight after softmax.

The existing `nan_to_minus_infty` mechanism was designed for NaN keys introduced by `_pad_arguments` (block-size rounding). It equally handles the trailing NaN keys from the cat case — the score_mod fires on any NaN score regardless of its origin.


## Follow-up Question

This is not the reason for the problems. I just inserted a line just above your changes
in `keys_values/generate/fast_infer.py`:
```python
            print(f"\n*** flexatt_args.kv_lens = {flexatt_args.kv_lens}\n")  # DEBUG
            if flexatt_args.kv_lens is None:
                flexatt_args = FlexAttentionArgs(
                    kv_lens=[self.cache_length],
                    q_lens=flexatt_args.attn_chunk_manager.q_lens,
                    extend_kv=flexatt_args.extend_kv,
                    forward_return_lse=False,
                    separate_compile_caches=flexatt_args.separate_compile_caches,
                )
```
The output is:
```
*** flexatt_args.kv_lens = [8192, 16384, 24576, 32768]
```
This means that `flexatt_args.kv_lens` is properly set, and your insert does not
change anything. Can you think of other reasons?


## Follow-up Question

Sorry, I interrupted you. Let us simplify things. I reran the experiment with
`/home/ubuntu/runs/eval_newcode.yaml`:
```
- out_dir: /home/ubuntu/results/lr_4gpu_cs1024_gcs32_lr5
  model_type: full
  checkpoint_dir: /home/ubuntu/out/finetune/data/ms-swift-baselines/base_model_128k/clinc150_128k
  kv_cache:
    name: lastrec-torch-quantized8
    cache_length: 32768
    chunk_size: 1024
  eval:
    fast_generate_chunk_size: 32
  sdpa:
    flex_attention: False
```
This means FlexAttention is not being used, neither for prompt processing, nor
for single token inference.

If nothing is wrong, it should now use `keys_values.attention.sdpa_compile.sdpa_for_eager_attention`.
This should be much simpler to trace.

I am still getting similar poor results. The issue therefore happens also with
eager SDPA.


## Answer:

The bug was in `_copy_from_caches()` in [fast_infer.py](keys_values/generate/fast_infer.py).

**Root cause:** `DequantizedKVCacheBuffers.k_buff` is intentionally shared across all layers (documented at [quant_buffers.py:37-39](keys_values/kvcache/quant_buffers.py#L37-L39)). When `_copy_from_caches()` iterates over layers and calls `cache.get_keys_values()`, it gets back a **view** into the shared k_buff. When `diff == 0` (cache full: `input_pos >= cache_length`), `F.pad` is not called, so the raw view is stored in `k_parts`. On the very next iteration, `get_keys_values()` for the next layer triggers `set_quantized_cache()` which **overwrites k_buff** with the next layer's dequantized data. After all layers, `k_parts` contains N views all pointing to the same k_buff — with only the last layer's data. `torch.cat` then copies this same data for all layers.

**Why tests pass:** Test caches are non-quantized (`float64`), so each layer has its own independent k_buff. No sharing, no aliasing.

**Why only "cat case" (`diff > 0`) is safe:** `F.pad` always allocates a new tensor, so after padding, `_k` is independent of k_buff. Only the `diff == 0` path stored raw views.

**Fix:** Add `.clone()` for the `diff == 0` path before storing in `k_parts`.