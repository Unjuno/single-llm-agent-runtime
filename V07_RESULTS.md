# v0.7 optimization results

## Outcome

**Correctness checks passed; the primary speed hypothesis is UNCERTAIN.** The median paired v0.7/v0.6 speedup is 1.0581x, with an exploratory paired-bootstrap 95% interval of 0.9880–1.1142x. This does not meet the prespecified lower-bound requirement. No claim of uniform acceleration or global optimality is made.

The implementation retains the same frozen checkpoint and v0.6 event scheduler. No retraining, quantization, GPU execution, new tool semantics, or oracle-driven runtime dispatch was introduced. v0.6 remains available alongside v0.7; select a backend using measurements on the intended workload.

## Measurement conditions

- CPU: Intel Xeon Platinum 8573C; affinity pinned to reported CPU index 0. Host/container scheduling and CPU clock are not controlled or calibrated.
- Linux x86-64; Python 3.12.16; PyTorch 2.10.0+cpu; NumPy 2.3.5; SentencePiece 0.2.1; GCC 14.2.0; FP32; one Torch/MKL inference thread.
- Native build: C++17, `-O3 -fPIC -shared -fopenmp-simd -march=native`; fast path uses the tested PyTorch Linux LP64 `sgemm_` symbol. That symbol is not a stable PyTorch API. System CBLAS is supported but was not the backend timed here.
- Nine fixed paired trials, rotating/reversing mode order, after one workload warm-up. No optional stopping or discarded trials. Native kernel blocks are calibrated before measurement to approximately 0.1 second or longer, then their repetition counts remain fixed.
- Cold execution includes decoder construction, prefix setup, weight/prefix hash checks and the complete scheduler. Persistent no-cache execution excludes construction and disables both output memoization and duplicate coalescing; run-level hash checks remain.
- Model loading, compilation, fixture construction and correctness scoring are excluded. Tools are pure local arithmetic and waits are logical ticks. Kernel timings exclude Python token selection, validation and scheduler overhead. Process CPU times are also retained in the JSON.
- Raw files: [v07_benchmark.json](v07_benchmark.json), [v07_verification.json](v07_verification.json), [v07_build.json](v07_build.json).

## Reversible implementation changes

1. A single grow-only native scratch allocation replaces nine per-call temporary vector allocations. The base allocation and each array start are aligned to 64 bytes. Buffers are not zero-filled when every value will be overwritten; attention accumulators remain initialized.
2. In the final Transformer layer, all new token K/V entries are computed and stored. When fewer output rows are requested, only those rows perform attention output, output projection, FFN and final normalization/head work. Equal or larger output-row lists use the full-row path and an ordered gather.
3. Native initialization does not allocate a Torch KV arena that would immediately be discarded. Grammar and compact-head column mappings are reused. Public forward checks remain, while the internal bounded frame decoder avoids repeated array-range scans.
4. Decoder resources have explicit context-manager/close behavior. Checkpoint checksums are enforced with exceptions, including under Python optimization mode.

### Why the final-layer reduction preserves the computation

In a causal decoder-only Transformer, each layer stores K/V derived from its input hidden states. Later tokens consume those stored K/V values. They do not consume earlier tokens’ final-layer post-FFN hidden states. Therefore every earlier layer must still process every row, and every final-layer K/V row must still be stored. After those writes, only the requested rows need the final attention/output/FFN computation to obtain the requested logits. This argument requires the present architecture: no later cross-token layer, no extra output-dependent cache, and no hidden state consumer outside the requested logits/KV. Output order and duplicate rows must be preserved.

The mathematical dependency argument does not establish bitwise FP32 equality. BLAS can choose different reduction orders for different row counts. The numerical tests below therefore compare all logits and every layer’s K/V against an independently unpacked causal implementation.

## Correctness evidence

| Check | Observed result |
|---|---:|
| Regression tests, v0.5 + v0.6 + v0.7 | 15 passed |
| Distinct protocol frames vs both native v0.6 and unpacked Torch | 2,322 / 2,322 |
| Full historical manifest, live v0.6 trace/status/cursor/tick equality | 2,328 / 2,328 |
| Independent arithmetic/error oracle for that manifest | 2,328 / 2,328 |
| Random ragged token sequences | 203 |
| Requested output rows compared | 624 |
| Continued decode tokens after pruned prefill | 406 |
| Maximum absolute logit difference vs unpacked Torch | 0.000110626221 |
| Maximum absolute K/V difference vs unpacked Torch | 6.86645508e-05 |
| Maximum absolute logit difference vs native v0.6 | 2.86102295e-06 |
| Fresh stress tasks, each of five concurrency configurations | 1,024 / 1,024 |

Absolute tolerance is 0.0003 and relative tolerance is 0.00002, using the same closeness rule as the existing numerical comparator. Logits and cached hidden values are dimensionless numerical quantities. Random checks include shuffled input storage order, reordered/duplicate output rows, repeated continuation steps, and all layer K/V comparisons. Grow/shrink batches of 1, 7, 128, 3 and 64 produce three workspace allocations; later smaller calls reuse the largest allocation.

The 2,322 frame checks exhaust 610 ordinary/final and 1,200 error frames, plus 512 sampled condition frames. They do not exhaust the conditional domain. The fresh stress seed is 871924; it is not asserted to be disjoint from every historical training frame. These are implementation-equivalence checks, not a new model-generalization evaluation.

## End-to-end timings

All entries are milliseconds per run: **median [minimum–maximum]** across nine trials. Speed ratio is the ratio of the two medians, while the decision uses the separately recorded paired ratios. Each workload contains 128 tasks; logical slots and physical batch are the displayed batch. `repeat32` has 32 instructions per task. `distinct1` has unique initial conditional frames but can share final frames.

| Workload / batch / regime | v0.6 ms | v0.7 ms | Ratio of medians | Paired decision |
|---|---:|---:|---:|---|
| dynamic128/32/cold | 122.20 [113.77–154.09] | 118.07 [107.37–141.89] | 1.035x | PASS |
| dynamic128/32/no_cache | 135.03 [130.10–142.30] | 127.43 [120.38–143.86] | 1.060x | UNCERTAIN |
| dynamic128/128/cold | 97.20 [91.01–192.91] | 92.85 [88.69–146.53] | 1.047x | UNCERTAIN |
| dynamic128/128/no_cache | 115.37 [101.86–131.63] | 109.55 [102.33–156.70] | 1.053x | UNCERTAIN |
| repeat32/32/cold | 47.75 [44.53–57.99] | 47.84 [43.27–53.52] | 0.998x | UNCERTAIN |
| repeat32/32/no_cache | 809.29 [750.87–901.72] | 766.64 [719.27–874.42] | 1.056x | PASS |
| repeat32/128/cold | 39.24 [33.77–49.31] | 39.00 [34.29–41.43] | 1.006x | UNCERTAIN |
| repeat32/128/no_cache | 572.36 [520.54–782.85] | 556.03 [522.94–633.84] | 1.029x | UNCERTAIN |
| distinct1/32/cold | 41.61 [37.57–55.25] | 59.31 [35.89–104.82] | 0.702x | UNCERTAIN |
| distinct1/32/no_cache | 48.66 [44.02–54.42] | 44.66 [38.30–62.31] | 1.090x | UNCERTAIN |
| distinct1/128/cold | 33.45 [28.97–37.18] | 29.39 [27.05–35.53] | 1.138x | UNCERTAIN |
| distinct1/128/no_cache | 42.05 [33.97–51.96] | 36.36 [32.45–39.69] | 1.157x | UNCERTAIN |

The fresh v0.5 Torch comparison on dynamic128/32 cold has median 682.20 ms [664.60–747.06], versus 118.07 ms for v0.7: 5.78x by ratio of medians. Most of that cumulative advantage already exists in v0.6; it must not be attributed solely to this update.

## Native-kernel ablation

Prepared inputs and compact head rows are identical. The workspace-only mode disables final-layer pruning but retains the new scratch implementation. Timings are median milliseconds per C call. Single-token decode processes all rows, so there is no final-layer row work to remove.

| Operation / batch | v0.6 | Workspace only | v0.7 pruning enabled | Paired decision vs v0.6 |
|---|---:|---:|---:|---|
| prefill/1 | 0.1857 | 0.2065 | 0.1668 | PASS |
| prefill/32 | 4.3526 | 4.9593 | 3.9785 | UNCERTAIN |
| prefill/128 | 17.1638 | 19.2485 | 15.4693 | UNCERTAIN |
| decode/1 | 0.0445 | 0.0436 | 0.0442 | UNCERTAIN |
| decode/32 | 0.6213 | 0.6580 | 0.6428 | FAIL |
| decode/128 | 2.3527 | 2.4275 | 2.3854 | UNCERTAIN |

**Negative result:** decode at batch 32 fails the paired regression criterion in this run. Reusing allocations alone is not a reliable speed improvement here. The distinct1/32 cold median also regressed with substantial variation. These results remain in the report; no universal v0.7 speed claim is supported.

## N logical states and memory

The fresh stress run preserves the same complete per-agent traces across all five configurations, after restoring original order for the reversed run. Private KV and retained scratch are reported separately. They are not total process memory.

| Logical states / physical batch / reversed | Exact oracle | Private KV bytes | Retained scratch bytes |
|---|---:|---:|---:|
| 1024/16/False | 1024/1024 | 327,680 | 489,856 |
| 1024/64/False | 1024/1024 | 1,310,720 | 1,905,536 |
| 1024/256/False | 1024/1024 | 5,242,880 | 7,180,352 |
| 32/16/True | 1024/1024 | 327,680 | 382,848 |
| 1/1/False | 1024/1024 | 20,480 | 30,784 |

For 1,024 logical states and 16 physical slots, private KV is 327,680 bytes (320 KiB), with another 489,856 bytes of scratch in this fixture. Original/packed model tensors, shared prefix, output-cache entries, Python objects, plans and full traces are additional. The independent logical/physical separation was already present in v0.6; v0.7 retains it. Scratch is retained at the largest observed shape until close.

## H / T / D / C / U

| Item | Prespecified rule or interpretation |
|---|---|
| H — falsifiable hypothesis | Same checkpoint and host, dynamic128/32, persistent decoder, no output cache/coalescing: at least 5% median paired speedup and an exploratory 95% lower bound above 1.00x. |
| T — minimum test | Nine fixed paired trials after warm-up, no optional stopping; all correctness gates must pass first. Numerical and behavioral datasets are retained. |
| D — decision | PASS: paired median at least 1.05x and lower bound above 1.00x. FAIL: paired median at most 1.00x and upper bound below 1.00x. Otherwise UNCERTAIN. Primary outcome: UNCERTAIN. |
| C — counter-explanations | Fewer final-layer rows can save work while allocation/layout changes slow full-row decode. Python/state bookkeeping can dominate cache-heavy cases. Shared-host variation can exceed the incremental optimization. |
| U — uncertainty | Bootstrap resamples the nine observed paired ratios only. Correlated host noise, uncontrolled CPU frequency, BLAS/CPU differences and workload shifts are not calibrated. No combined standard uncertainty or calibrated coverage factor is claimed. |

## Initial attempt and remaining limits

The initial measurements are retained in `v07_benchmark_initial.json` and `v07_verification_initial.json`; the initial C++ kernel is in `experiments/native_v07_initial.cpp`. That version used unaligned scratch slices and unnecessarily gathered all final-layer rows. It showed decode regressions. The later version aligns arrays and avoids that gather when it cannot reduce row work. The final measurement protocol also adds affinity, longer kernel blocks, and process CPU time. Because both code and measurement controls changed, differences between the two rounds are not a clean ablation; each round must be compared with its own paired v0.6 baseline.

The shared prefix has only 10 tokens and state frames at most 12 input tokens. Output memoization exploits a small bounded deterministic domain. Nothing here establishes bandwidth savings for long contexts, general history compression, paged/COW KV, GPU execution, quantization quality, sampling correctness, tool I/O latency, or natural-language planning. The tested design remains one model with multiple independent states, not one concatenated multi-agent answer.
