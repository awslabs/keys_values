# Tests for cloning and restoring, and for sharded fast single-token inference


## Initial request:

I wrote `test/kvcache/test_clone_restore.py`. It fails for all setups with
"torch-quantized8" KV cache buffers. Can you fix the test?

* The test compares an original cache `orig_cache` with a cache `restored_cache`
  which has been restored from a clone.
* `assert_snapshots_are_the_same` compares all entries in the two snapshots.
  A snapshot (see `get_snapshot_of_cache`) contains all members of a cache
  object, plus `keys`, `values`.
* The comparison `assert_snapshots_are_the_same` at the end of the test fails
  for the `keys`, `values` entries, but not for all the others. The test
  passes if `skip_names=["keys", "values"]` is used. 
* The comparison also works for the "default" KV cache buffers. These do not
  use quantization, and do not use a `DequantizedKVCacheBuffers` (this is used
  by `QuantizedKVCacheBuffers` which is used if "torch-quantized8" cache buffers
  are chosen).
* The test can be run with the venv at `~/virtenvs/keysvals`.


## Answer:

The 4 failures in `test_switch_buffers_state.py` are pre-existing — they fail on `smart-lastrec` cache construction (missing `tokenizer`, `end_initial_regex`, `max_initial_fraction` arguments), unrelated to my changes. All other tests pass.

Here's a summary of what was changed and why:

---

**Root cause:** `QuantizedKVCacheBuffers.restore_from` copied quantizer data (int8) from `other` without invalidating `self.dequant_buffers`. Since `dequant_buffers` still thought it was associated with `self` (from an earlier prefill), the next call to `get_keys_values()` would return the **stale dequantized prefill data** instead of re-dequantizing from the restored quantizers.

Additionally, `orig_cache.dequant_buffers` held the **pre-quantization float32** from the last forward call, while `restored_cache` would correctly produce **post-quantization float32**. These two representations differ by quantization error (~1/128 for 8-bit), so the comparison was failing even after fixing the association.

**Changes:**

1. [keys_values/kvcache/quant_buffers.py:367-376](keys_values/kvcache/quant_buffers.py) — In `QuantizedKVCacheBuffers.restore_from`: after restoring the quantizers, call `dequant_buffers.reset()` (clears `_needs_write_back` to prevent stale dequant data from overwriting the just-restored quantizers) then `drop_association()` (forces re-dequantization on the next access).

2. [keys_values/kvcache/test_utils.py:356-366](keys_values/kvcache/test_utils.py) — In `get_snapshot_of_cache`: before reading `keys`/`values`, write back and drop the association for caches that have `drop_association` (i.e., quantized caches). This ensures both snapshots come from the same post-quantization float32 representation.