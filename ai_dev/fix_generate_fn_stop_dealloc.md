# Free KV cache buffers when `generate_fn` stops at a stop token (#210)

Tool: Claude Code. The assistant wrote the code, the test and this note; no
human edited them. Steering was light.

## Prompts (translated from Chinese, condensed)

1. Start contributing to `keys-vals/keys_values`: read the policies and open
   issues/PRs, look for real reproducible defects on the inference side, keep
   claimed work untouched, post nothing upstream without approval.
2. Add this note, then review, lint and test the branch on a GPU.

## Summary

The stop-sequence `return` in `generate_fn` skipped
`deallocate_kv_cache_buffers_of_model`. The fix calls it there; the regression
test covers runs with and without a stop sequence. Closing the generator early
or an exception still skips the cleanup (not changed here).
