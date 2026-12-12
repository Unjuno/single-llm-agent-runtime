# v0.9: SIMD shared-prefix attention and SwiGLU

The frozen 260,032-parameter checkpoint, single-model/N-state architecture, immutable shared KV, arithmetic tools, and event scheduler remain unchanged. v0.8 stays available and remains the documented default. v0.9 requires explicit mode selection.

## Decision

- `strict_gate`: preferred conservative experimental candidate. All tested numeric, historical-trace, ragged and 1,024-agent checks passed. Primary paired median speedup: 1.4451x, exploratory bootstrap 95% interval 1.3782–1.5219x.
- `vector`: faster experimental alternative. Primary paired median speedup 1.7920x, interval 1.7280–1.9372x. All tested numeric, historical-trace and new-seed ragged checks passed; not tested in the new five-configuration 1,024-task stress fixture. Its maximum difference from v0.8 was larger than that of strict_gate.
- `vector_gate`: 1.9117x on the primary timing endpoint, but FAIL against the unchanged v0.8 logit tolerance in one element; not a validated replacement even though historical traces match. Keep it for ablation.

## What changed

The source generator checks pinned v0.7 and v0.8 source SHA-256 before compiling. Shared-prefix QK and PV remain grouped GEMM. AVX-512 libmvec expf evaluates 16 exponentials at a time, AVX2 implementation evaluates 8 (the latter is not measured here). No global fast-math, quantization or retraining. SwiGLU SIMD is an optional independent ablation. The original late-normalization modes multiply the final value accumulation by the reciprocal of the sum instead of scaling all probabilities first. This is equal in real arithmetic, not necessarily FP32. The strict modes preserve baseline scalar addition order and normalize scores before the PV product; vector exp and activation rounding may still differ. This is partial vectorization/fusion, not FlashAttention or a score-free online-softmax implementation.

## Measurement method

Intel Xeon Platinum 8573C, logical CPU affinity [0], one thread, FP32, Linux x86-64, Python 3.13.5, PyTorch 2.10.0+cpu/MKL LP64 sgemm_, NumPy 2.3.5, GCC 14.2.0, glibc 2.41, C++17 -O3 -fPIC -shared -fopenmp-simd -march=native; vector variants link libmvec/libm. The MKL symbol is implementation-specific, not a stable PyTorch API. AVX2 and other hardware/OS/BLAS configurations have not been benchmarked. CPU frequency, shared-host scheduling and physical measurement uncertainty are uncontrolled.

Each suite includes 40 forward conditions: prefix 10/64/128/384/496, physical batches 1/8/32/128, prefill of eight private tokens or one-token continuation. Ten additional conditions decode 128 typed frames with batch 32/128. Output memoization and in-batch duplicate coalescing are disabled in all timings. Prefix KV reuse is enabled. Timings include Python wrapper/native forward, or full typed-command generation for frames; exclude checkpoint load, prefix construction, compilation, scoring and decoder construction. Seven samples after warmup, with fixed repetitions calibrated per condition and rotating/reversing backend order. Ratios are medians of paired individual times, not ratios of rounded medians. Intervals are exploratory paired-bootstrap intervals, not calibrated uncertainty. Original and strict suites each remeasure v0.8; do not compare their absolute times as a direct paired ablation.

Initial original run stopped on one tolerance failure at 128/128/decode. Diagnostic identified vector_gate at sequence row 109, vocabulary index 479 (v0.8 8.315910, candidate 8.315426, independent Torch reference 8.315856). Difference 0.00048446655. Argmax unchanged; the independent-reference comparison passes its absolute-plus-relative tolerance at that value. The rule against v0.8 nevertheless failed. All completed timings were preserved; unfinished conditions were resumed, including one condition interrupted by a runtime time limit. The strict suite was designed after inspecting this failure, so it is not a preregistered independent confirmation. The ragged verification uses a different seed (190913), chosen after mode selection.

## Primary workload (384 prefix / 32 batch / prefill)

| Suite / mode | Median ms | Paired speedup | Exploratory 95% interval |
|---|---:|---:|---:|
| original v0.8 | 21.951058 | 1 | — |
| late | 20.705154 | 1.0505 | 1.0287–1.1119 |
| vector | 12.131385 | 1.7920 | 1.7280–1.9372 |
| vector_gate | 11.639843 | 1.9117 | 1.8859–1.9906 |
| strict v0.8 | 22.502714 | 1 | — |
| strict_vector | 15.624053 | 1.4155 | 1.3450–1.4460 |
| strict_gate | 15.368633 | 1.4451 | 1.3782–1.5219 |

Raw primary samples in ms (each column lists seven paired observations in trial order):

    original v08:         23.174201 23.021913 22.380280 21.951058 21.470340 21.111833 21.012828
    original late:        21.384901 20.705154 20.056566 21.210574 20.437778 20.522491 20.862898
    original vector:      11.890205 12.846980 11.730732 12.703114 12.131385 10.898129 12.575379
    original vector_gate: 11.754465 11.153610 11.706743 11.639843 10.785756 12.192005 11.138567
    strict v08:           20.699143 22.592235 22.696673 21.441060 20.970691 24.122297 22.502714
    strict_vector:        15.155161 15.624053 16.034729 16.816034 15.591920 16.030602 15.583734
    strict_gate:          15.850200 15.633350 14.913217 14.987712 15.215701 15.726320 15.368633

Strict_gate batch 32 (median ms [minimum–maximum] and paired speedup):

| Prefix | Workload | v0.8 | strict_gate | Paired ratio |
|---:|---|---:|---:|---:|
| 10 | Prefill | 2.911 [2.811–3.269] | 2.534 [2.431–2.964] | 1.168 |
| 10 | Decode | 0.622 [0.575–0.759] | 0.597 [0.521–0.774] | 1.042 |
| 10 | 128 frames | 20.132 [19.052–21.882] | 18.071 [17.383–19.983] | 1.086 |
| 64 | Prefill | 5.678 [5.164–6.008] | 3.898 [3.670–4.347] | 1.384 |
| 64 | Decode | 0.999 [0.973–1.525] | 0.844 [0.766–1.356] | 1.223 |
| 64 | 128 frames | 36.059 [34.784–38.501] | 26.833 [26.150–28.047] | 1.337 |
| 128 | Prefill | 8.310 [7.868–9.045] | 6.337 [5.844–7.234] | 1.304 |
| 128 | Decode | 1.515 [1.406–2.002] | 1.130 [1.073–1.865] | 1.300 |
| 128 | 128 frames | 53.527 [52.289–57.979] | 40.978 [39.891–45.658] | 1.308 |
| 384 | Prefill | 22.503 [20.699–24.122] | 15.369 [14.913–15.850] | 1.445 |
| 384 | Decode | 3.377 [3.129–4.726] | 2.429 [2.349–3.669] | 1.361 |
| 384 | 128 frames | 134.384 [132.535–137.208] | 103.880 [101.127–112.860] | 1.282 |
| 496 | Prefill | 26.241 [24.915–29.785] | 18.745 [18.062–20.666] | 1.435 |
| 496 | Decode | 3.980 [3.784–4.788] | 2.929 [2.787–3.330] | 1.405 |
| 496 | 128 frames | 165.498 [161.913–172.679] | 127.017 [123.740–134.109] | 1.307 |

Strict_gate native forward ratios range 0.9668x (10/1/decode; interval 0.9595–1.0576) to 1.4606x (496/8/prefill). No uniform speedup. At primary workload, a provisional 1.2x median/interval-lower >1 target passes for strict_gate, but that variant was post-selected. Original vector_gate fails the joint speed+correctness criterion. No global optimality claim.

## Verification

Both suites compare 1,690 output rows per mode vs v0.8 (512 logits each), and 130 independently evaluated rows per mode against the unpacked causal Transformer plus all five layers of private KV (131 rows for the original vector_gate including the failure). Tolerance remains atol=0.0003, rtol=0.00002; all argmax choices match. Maximum absolute differences in the sweep:

| Mode | Max vs v0.8 logits | Max independent logits | Max independent KV | v0.8 tolerance violations |
|---|---:|---:|---:|---:|
| late | 0.000439644 | 0.000118732 | 0.000040054 | 0 |
| vector | 0.000349045 | 0.000090361 | 0.000033855 | 0 |
| vector_gate | 0.000484467 | 0.000430107 | 0.000049949 | 1 |
| strict_vector | 0.000226974 | 0.000071526 | 0.000061989 | 0 |
| strict_gate | 0.000159264 | 0.000095367 | 0.000038147 | 0 |

All 1,280 typed-frame comparisons per mode match with output-cache/coalescing hits zero. Each of the five candidate modes matches all 2,328 historical complete traces and logical ticks, and all are oracle-correct (historical test uses original protocol prefix and normal output-cache settings). The newer ragged suite compares 285 requested rows (including reordered/duplicated output rows and continuation) and all-layer final private KV for 135 sequences per mode. vector, strict_vector and strict_gate have zero tolerance/argmax failures in that suite. For strict_gate, max vs v0.8 logit error 0.0000953674, independent logit error 0.0001659393, independent KV error 0.0000706166. New seed does not prove training-data disjointness or all-input equality.

Strict_gate: fresh 1,024-task synthetic stress fixture passed in five logical/physical/reversed configurations (1024/16, 1024/64, 1024/128, 32/16 reversed, 1/1). Exact oracle and canonical traces all 1,024/1,024. Canonical trace SHA-256 a3043214144df0039b5dfc09a36257cacd2376f95e7b79a4c94506687c10664c. Private KV 327,680 bytes at 16 physical slots; scratch 500,736 bytes in that fixture. At prefix496/batch32/prefill shared prefix 634,880 bytes, private KV 655,360 bytes unchanged, scratch 1,007,616 -> 1,007,872 bytes (+256). These are arena allocations, not RSS or measured DRAM traffic.

## Reproduce

    python prepare_artifacts.py
    python fused_prefix_v09.py --build
    export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
    taskset -c 0 python benchmark_fused_v09.py --suite original
    taskset -c 0 python benchmark_fused_v09.py --suite strict
    taskset -c 0 python verify_fused_v09.py

Use an allowed CPU ID; build on a compatible Linux host with glibc/libmvec, AVX2 or AVX512F, and tested MKL ABI. The build recompiles v0.7/v0.8 pointer-only libraries; use earlier build commands to restore system CBLAS. The benchmark reuses completed kernel/frame entries if result files already exist, so use a clean checkout for fresh timings. `--prefix`, `--history`, `--stress` allow segmented execution. `--stress` always exercises strict_gate. The initial run was restored from the v0.6 archive and the pinned public v0.7/v0.8 native source; the local older agent_lab.py uses assert-based checkpoint checks rather than the public exception-based checks. The checkpoint SHA was independently verified; the reference math is unchanged. The three v0.9 scripts match measured Git blob hashes. No fresh full public-clone rerun was performed in this turn.

Full unrounded JSON artifacts from the experiment are supplied separately in the research conversation; the repository contains primary samples, summary, and scripts to regenerate the full reports. SHA-256:
- v09_results.json: 2ad8239655046719169352f7cd4c5d14990dd9f55d49201993e245e973b291a2
- v09_strict_results.json: fb6f3d69410a4bf0dddbd1d8dcb68c2b254e738736070bd9af11e71106a47919
- v09_ragged_results.json: df19a6e9fbfc2560b139e2a7d1eae5c7ac3199a0b14b46a96ad70680d3e54074

The model still uses synthetic local arithmetic tasks, bounded 16-token private frames and a 512-token context limit. Synthetic additional prefix tokens test implementation equivalence, not natural-language tool-use capability. Future work: adaptive mode/tile selection, genuinely tiled online softmax and measured memory traffic, paged/COW long private histories, and separately validated quantization/GPU/larger models.
