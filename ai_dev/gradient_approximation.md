# Gradient approximation test (#15)

AI assistance was used to draft the test and run local experiments. The technical prompts, summarized, were to:

- Compare the same weights, tokens and next-token loss against direct autograd.
- Isolate changes in cell layout, saved-tensor packing and activation checkpoint precision.
- Check that a multi-cell case actually uses multiple cells, and rerun the measurements before submission.

The first experiment only measured the output head. The final test compares all trainable parameters and keeps the cache large enough to avoid eviction. The fixed seed keeps the test small. A separate sweep over 20 initializations informed the fixture-specific error bounds.
