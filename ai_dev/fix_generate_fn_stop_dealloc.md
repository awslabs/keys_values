# KV cache buffers kept after a stop token in `generate_fn` (issue #210)

Tool: Claude Code. The code, the test and this note were produced by the
assistant; no human wrote or edited the code. Steering was light. The human
request was to start contributing to this repository. The prompts below are
translated from Chinese and condensed; instructions about the contributor's own
machines and bookkeeping are left out.

## Prompts

1. Work on `awslabs/keys_values`. Read the contribution, AI and security
   policies and the open issues and PRs, so as not to duplicate or take over
   claimed work. Read the code, starting with the inference side (token
   generation), and look for real defects that can be reproduced, or
   improvements backed by profiling. Only real bug fixes, or features the
   maintainers asked for. Make local branches with a reproduction and tests.
   Do not post anything upstream without approval.
2. Add the prompt notes under `ai_dev/`, then review, lint and test the final
   branch on a GPU.

## Answer (summary)

- `generate_fn` returned early on a completed stop sequence and skipped
  `deallocate_kv_cache_buffers_of_model`, although
  `deallocate_cache_buffers=True`.
- Fix: free the buffers before that `return`.
- Regression test `test_generate_fn_deallocates_cache_buffers` in
  `test/generate/test_base.py`. On CPU the `stop=True` case failed before the
  fix and both cases pass after it.
- Not covered: closing the generator early, or an exception, still skips the
  cleanup.
