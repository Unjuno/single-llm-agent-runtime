# v0.6 optimization results

## Method

CPU: AMD EPYC 9V74 80-Core Processor; c++ (Debian 14.2.0-19) 14.2.0; PyTorch 2.10.0+cpu; NumPy 2.3.5; FP32; 1 thread; no fixed/measured CPU clock. Three trials per timing condition, rotating order; one prior reference and warm-up execution. Model checkpoint unchanged (`9d8c7790b20d08e24aa59389987bae03b5578dddeaea6fc8ef6bd57b0cd265ae`). Timing includes native construction, prefix setup, hash checks and scheduler unless warm; excludes model load, compilation and oracle scoring. All tool operations local and waits synthetic.

## Equivalence

| Test | Result |
|---|---:|
| Native vs unpacked Torch, distinct control frames | 2322/2322 |
| Full v0.5 manifest task trace equality | 2328/2328 |
| Exact arithmetic/error oracle | 2328/2328 |
| Random full causal reference comparisons | 128 |
| Max absolute logit error | 4.38690186e-05 |
| Max absolute KV error | 4.08887863e-05 |
| Regression tests (v0.5 + v0.6) | 10/10 |

Stored v0.5 reports are used for the available full manifest traces; boundary and counterfactual intervention are rerun against the old engine. The quick Python ablation uses paired fresh old/new executions. The benchmark compares fresh complete traces on every trial. The 2,322 frames exhaust plain/final/error protocol frames plus 512 sampled condition frames, not all possible conditional frames. These are equivalence tests, not new SFT holdouts.

## Benchmarks (median seconds)

| Workload / logical slots | v0.5 Torch | v0.6 Torch cold | Native MKL cold | Cold speedup | Native warm |
|---|---:|---:|---:|---:|---:|
| dynamic128/8 | 1.249381 | 1.121961 | 0.155412 | 8.04x | 0.006749 |
| dynamic128/32 | 0.537843 | 0.508628 | 0.122251 | 4.40x | 0.005603 |
| dynamic128/128 | 0.376624 | 0.277515 | 0.113555 | 3.32x | 0.005029 |
| repeat32/32 | 2.929885 | 0.122642 | 0.040209 | 72.87x | 0.020900 |
| repeat32/128 | 1.661766 | 0.067520 | 0.035539 | 46.76x | 0.021938 |
| distinct1/32 | 0.181416 | 0.124193 | 0.047009 | 3.86x | 0.003008 |
| distinct1/128 | 0.089400 | 0.047174 | 0.036632 | 2.44x | 0.002693 |

`dynamic128`: first 128 v0.5 dynamic fixture tasks, mixed faults/lengths. `repeat32`: 128 tasks x 32 calls, six recurring instructions. `distinct1`: 128 distinct initial conditional frames, shared final frames; not a zero-hit workload. Warm = explicitly prepopulated exact output cache, not raw Transformer throughput.

### Paired ablation, dynamic128 / 32 slots

| Backend | Median seconds | Speedup vs v0.5 |
|---|---:|---:|
| v05 | 0.537843 | 1.00x |
| torch_cache | 0.508628 | 1.06x |
| native_full | 0.133823 | 4.02x |
| native_compact | 0.122251 | 4.40x |
| native_no_cache | 0.149349 | 3.60x |
| native_system | 0.724533 | 0.74x |
| native_warm | 0.005603 | 95.99x |

Native system CBLAS is slower than the old baseline; the MKL ABI is required for the measured fast path. Compact head produces 13,087 logits instead of 720,896 in this fixture. Native no-cache disables memoization and coalescing. Packed projections use 620,544 extra bytes (includes RoPE tables). Exact cache hit path is useful only within identical deterministic inputs. The earlier pure Torch ablation showed modest cold speedup and some regressions, preserved in `v06_results.json`.

## N agents, independent physical KV batch

| Logical slots | Microbatch | Exact oracle | Private KV allocation | Elapsed (single trial, not a benchmark) |
|---:|---:|---:|---:|---:|
| 1024 | 16 | 1024/1024 | 320 KiB | 0.959 s |
| 1024 | 64 | 1024/1024 | 1280 KiB | 0.947 s |
| 1024 | 256 | 1024/1024 | 5120 KiB | 1.160 s |
| 32 (reverse) | 16 | 1024/1024 | 320 KiB | 1.249 s |
| 1 | 1 | 1024/1024 | 20 KiB | 1.586 s |

All five runs have identical full traces after restoring order, including retry/faults and injected observations. 1,024 logical slots with 16 physical slots achieves 64x less private KV reservation than one full 16-token private KV slot per logical agent. This excludes model weights, packing, prefix, memoized commands, temporary C++ buffers, Python objects and trace history. It is a bounded-frame result, not arbitrary long-context memory. The new stress fixture was not checked against all historical SFT frames.

## Known limitations and failed paths

- Initial native shared-object name shadowed the Python wrapper; renamed to `libnative_v06.so`. Initial quick benchmark sliced a scalar manifest field; fixed and reran. Early event-jump bug iterated dictionary keys instead of values; fixed and regression-tested tick/call budgets.
- All execution is typed greedy, local pure arithmetic. Cache is invalid for non-identical context, sampling, or changed weights/grammar. Logical scheduling semantics preserved; real asynchronous IO, network tools, arbitrary execution and per-token streaming are not supported.
- Native system BLAS fallback was slower; PyTorch MKL private LP64 symbol is platform/build-specific. No GPU/quantization benchmark. No multi-seed claim, no formal all-input FP32 equivalence, no claim of global optimality.
- New logical/microbatch separation is not general paged KV/COW for arbitrary live token histories. Full historical Git bundle retained; model binaries ignored by Git.
