# TensorBoard metrics for long-context runs (#104)

## Contributor direction

The contributor proposed optional TensorBoard logging for training and
validation loss with a small example. After the issue author described the
metrics and the multi-instance use case, the contributor asked OpenAI Codex
to implement the request, test it, push a branch and prepare a pull request.

## Implementation decisions

- Look at both longcontext_full.py and longcontext_eval_ext.py. Reuse the
  training metrics already sent to the configured logger. Do not parse console
  output or repeat the previous validation loss at every training update.
- Keep the extra writer opt-in. Open it inside each worker after launch and
  close it on exit. Use separate directories by stage and rank, with a
  host-specific root for jobs on multiple machines.
- Log standalone evaluation batch means, elapsed seconds and visible GPU
  memory. Keep training steps separate from evaluation batch indices.
- Test with small synthetic values and read the TensorBoard files back on CPU.
  Document how to inspect the runs without starting a full training job.

Codex wrote the changes and tests and ran local checks. The contributor
directed the work. The CPU tests simulate ranks and do not verify real
multi-host DDP, GPU memory readings or throughput.
