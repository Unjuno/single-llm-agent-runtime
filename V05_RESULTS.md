# v0.5 — learned retry/abort, dynamic agent slots, batched frame prefill

## Training

Parent v0.4 SHA-256 `897e413f5abd54cd491db0a273432482ae36ae1a57f364f78e8cea0eff1c6091`; v0.5 SHA-256 `9d8c7790b20d08e24aa59389987bae03b5578dddeaea6fc8ef6bd57b0cd265ae`. Full SFT, AdamW LR 0.00075, seed 20261210, batch 96, 1,200 steps, CPU FP32 3 threads, PyTorch 2.10.0+cpu, 88.16 s, no fixed clock. 115,200 samples (80,332 conditional, 18,667 plain, 11,591 error, 4,610 final), 60,949 distinct frames. Only single bounded C frames in this additional training. Final training batch loss 1.0141e-5. Teacher-forced development set was already 256/256 at baseline, so development exact score is not evidence of improvement. This is one training seed, not a multi-seed estimate.

## Verification

Final manifest contains 2,328 distinct tasks. There are 10,993 designated held-out frame occurrence checks against v0.5 training-frame hashes. Exact trace, status, final value and failure reason are scored against a separate oracle; no oracle used during execution. Per-group target exact >=95% and Wilson 95% lower >=90%, groups under 64 stress-only. Intervals are descriptive for these synthetic groups, not evidence of general LLM reliability.

| Same 1,080 conditional tasks | Exact |
|---|---:|
| v0.4 free | 1077/1080 |
| v0.4 grammar | 1077/1080 |
| v0.5 free | 1080/1080 |
| v0.5 grammar | 1080/1080 |

Grammar changed zero argmax tokens in this evaluation; this improvement cannot be attributed to grammar correction. Small number of discordant cases; no claim of statistically established superiority.

| Fault handling | Exact | Wilson lower |
|---|---:|---:|
| Transient once | 128/128 | 97.09% |
| Transient twice | 128/128 | 97.09% |
| Permanent abort | 128/128 | 97.09% |
| Retry budget reached (expected bounded failure) | 64/64 | 94.34% |

Counterfactual pairs 128/128 both exact, with reference branch changed by intervening on the observation. No ability to independently diagnose errors is claimed; their type is supplied. Retrying arbitrary non-idempotent tools is out of scope.

| Same held-out long tasks | v0.4 | v0.5 | v0.5 Wilson lower |
|---|---:|---:|---:|
| 32 calls | 64/64 | 64/64 | 94.34% |
| 128 calls | 63/64 | 64/64 | 94.34% |
| 256 calls | 29/32 | 32/32 | 89.28% (stress) |

v0.5 exact on 18,432 expected calls in these three groups. Identical traces with tokenwise and batched prefill on all 160 long tasks. The paired sample is small; the task distribution differs from the v0.4 final test. No new training after seeing these results.

## Corrected dynamic execution test

Initial `v05_eval.json` hit the global 10,000 tick limit in the serial reference (404/512 completed, 1 active timeout, 107 unadmitted). Initial batched runs all finished correctly but could not be fully compared to that truncated reference. This is a harness defect. `verify_v05_prefill.py` sets a conservative task-count-dependent cap, retains identical weights/tasks/expected outcomes, and verifies the full reference (12,838 ticks). No change to per-agent tool/retry semantics. The corrected fast serial and fast batched/reversed execution all produce identical full traces. The fast batched traces also agree with every corresponding originally completed tokenwise batch trace.

| Slots | Exact | Same as serial | Reuses |
|---:|---:|---:|---:|
| 1 | 512/512 | reference | 511 |
| 7 | 512/512 | 512/512 | 505 |
| 32 | 512/512 | 512/512 | 480 |
| 256 | 512/512 | 512/512 | 256 |
| reverse 32 | 512/512 | 512/512 | 480 |

All slots released; stale/duplicate slot operations rejected (5 checks); released slots zeroed. Each slot uses 20,480 B of reserved private KV (16 tokens at 1,280 B/token); 256 slots use 5 MiB, excluding prefix, weights, other buffers, plans and traces. This is bounded allocation, not unlimited concurrency.

## Runtime optimization

62 random ragged frames: maximum absolute prefill logit error 5.5313e-5, KV error 3.4563e-5, subsequent decode logit error 6.0081e-5 versus ordinary full causal forward. Tested in FP32 with tolerance atol 3e-4, rtol 2e-5. Original tokenwise numeric test 694 logits checks and 869 inactive-state checks. Five unittest cases passed, including enumeration of 610 normal grammar outputs and two error commands, retry/call/tick caps, slot isolation and stale handles.

Performance: Intel Xeon Platinum 8573C, CPU 2 threads, PyTorch 2.10.0+cpu, FP32; clock not fixed or measured. Three alternating timed trials + warmup per mode, 128 identical mixed tasks, 6,663 valid processed tokens per run, same frozen checkpoint and outputs. Time includes shared prefix calculation, model runtime, scheduler, local tools and traces; excludes model load, post-run scoring and JSON serialization. Not GPU or large-model evidence. See raw timing samples in `v05_followup.json`.

| Max slots | Tokenwise median (s) | Batched median (s) | Speedup | Forward batches (old/new) |
|---:|---:|---:|---:|---:|
| 8 | 6.1809 | 2.2298 | 2.772x | 2766/742 |
| 32 | 2.8429 | 1.0097 | 2.816x | 989/231 |
| 128 | 1.3774 | 0.6128 | 2.248x | 352/92 |

Batched prefill pads 948, 1,766 and 1,786 extra frame tokens respectively; extra temporary compute/memory not included in KV allocation. All traces identical across timing modes/trials. No separate ablation of padding/batched GEMM/launch overhead, no peak RSS measurement. Additional optimization is specific to this implementation and short frames.

## Remaining limitations

Fixed six-tool vocabulary and digit arguments; plan cursor and next instruction are provided by runtime. No autonomous task planning, unknown tool definitions, model-directed spawning, arbitrary external tools, or general language understanding evaluated. Max tested 256 tool calls and 256 concurrently live slots, not mathematical proof for arbitrary N. Single SFT seed. Conditional/error input frame holdout is relative to the additional v0.5 SFT, not prior v0.4 training. Synthetic data, preclassified faults and bounded repeatable local arithmetic. The dynamic group is disjoint at task level, not all constituent frames. Future work: dynamic typed tool registry and held-out tool semantics, calibrated recoverable errors, paged/COW allocation, multi-seed evaluation.
