# Single-model multi-prompt agent runtime (experiment 01)

Goal: verify inference semantics, not speed, quality or autonomy. One frozen Stories260K model, one immutable common prefix KV, per-agent private suffix KV, variable-length batched decode, deterministic simulated tool wait/resume. The local calculator is called by the harness, not the language model.

## Run

Python 3.13.5, PyTorch 2.10.0 CPU, NumPy, sentencepiece 0.2.1. CPU float32, one Torch thread, deterministic algorithms. With the dependencies installed, run `python agent_lab.py` in this directory. No network access or training is required. `results.json` is overwritten with a fresh report.

## Provenance

Public model and tokenizer: https://huggingface.co/karpathy/tinyllamas/tree/cbffbc90324256436c13dc6b4592c82c1e716354/stories260K

- stories260K.bin: 1,056,540 bytes; SHA-256 b0a507e7ad0f626624f17112325e66691f9076d622e1d3274d103d00299f2696
- tok512.model: 7,645 bytes; SHA-256 dfff07d929db979913f166ec94a6f5ecad4c70cfed8eb5c9cbe7e464455e46f5

Both were retrieved with File Bridge and independently hash-verified inside the execution container. Legacy float32 checkpoint parser based on the documented llama2.c layout: https://github.com/karpathy/llama2.c . The code implements standard RMSNorm, RoPE, GQA and SwiGLU; no upstream executable was used for cross-validation.

## Acceptance criteria

Each batched token update compared with a full causal independent replay (same token IDs, model weights and positions) using atol=1e-4, rtol=1e-5 for logits. Greedy tokens agree, inactive agent state remains unchanged, common prefix bytes remain unchanged, all agents finish. Special tokens UNK/BOS/EOS suppressed during fixed-length greedy test. Tool observation tokens are injected by the harness. No latency/throughput benchmark and no statistical generalization claimed.

## Limitations

TinyStories is not instruction tuned. Tool calls are predetermined, wait is simulated in logical ticks. Generated-only text omits observations; full_branch_text includes them. KV allocation is naive (private suffix tensors are concatenated per step); not intended as an optimized serving engine. The reference uses a separate full causal attention path but the same model parser and projections. This tests structural equivalence only. No external services are invoked.
