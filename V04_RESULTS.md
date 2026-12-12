# v0.4 frozen evaluation results

All numbers are from the JSON logs. Success requires exact complete trace. Per-group Wilson 95% intervals are not adjusted for multiple comparisons.

## Original 1,286 tasks

| Group | Mode | Exact | Wilson 95% lower | Aligned calls | Decision |
|---|---|---:|---:|---:|---|
| plain_0 | P | 2/2 | 34.24% | 0/0 | Descriptive |
| plain_0 | C | 2/2 | 34.24% | 0/0 | Descriptive |
| plain_1 | P | 50/64 | 66.57% | 63/64 | FAIL |
| plain_1 | C | 64/64 | 94.34% | 64/64 | PASS |
| plain_2 | P | 48/64 | 63.18% | 117/128 | FAIL |
| plain_2 | C | 64/64 | 94.34% | 128/128 | PASS |
| plain_4 | P | 7/64 | 5.40% | 198/256 | FAIL |
| plain_4 | C | 64/64 | 94.34% | 256/256 | PASS |
| plain_8 | P | 13/64 | 12.27% | 281/512 | FAIL |
| plain_8 | C | 64/64 | 94.34% | 512/512 | PASS |
| plain_9 | P | 0/64 | 0.00% | 237/576 | FAIL |
| plain_9 | C | 64/64 | 94.34% | 576/576 | PASS |
| plain_12 | P | 0/64 | 0.00% | 149/768 | FAIL |
| plain_12 | C | 64/64 | 94.34% | 768/768 | PASS |
| plain_16 | P | 0/64 | 0.00% | 129/1024 | FAIL |
| plain_16 | C | 64/64 | 94.34% | 1024/1024 | PASS |
| plain_16 | C_window64 | 64/64 | 94.34% | 1024/1024 | PASS |
| plain_24 | P | 0/64 | 0.00% | 53/1536 | FAIL |
| plain_24 | C | 63/64 | 91.67% | 1534/1536 | PASS |
| plain_24 | C_window64 | 64/64 | 94.34% | 1536/1536 | PASS |
| plain_32 | P | 0/64 | 0.00% | 76/2048 | FAIL |
| plain_32 | C | 9/64 | 7.58% | 1870/2048 | FAIL |
| plain_32 | C_window64 | 64/64 | 94.34% | 2048/2048 | PASS |
| conditional_1 | P | 57/64 | 79.10% | 63/64 | FAIL |
| conditional_1 | C | 64/64 | 94.34% | 64/64 | PASS |
| conditional_4 | P | 3/64 | 1.61% | 115/256 | FAIL |
| conditional_4 | C | 64/64 | 94.34% | 256/256 | PASS |
| conditional_8 | P | 0/64 | 0.00% | 171/512 | FAIL |
| conditional_8 | C | 64/64 | 94.34% | 512/512 | PASS |
| conditional_12 | P | 0/64 | 0.00% | 94/768 | FAIL |
| conditional_12 | C | 61/64 | 87.10% | 762/768 | FAIL |
| conditional_12 | C_window64 | 64/64 | 94.34% | 768/768 | PASS |
| conditional_16 | P | 0/64 | 0.00% | 64/1024 | FAIL |
| conditional_16 | C | 62/64 | 89.30% | 1010/1024 | FAIL |
| conditional_16 | C_window64 | 63/64 | 91.67% | 1012/1024 | PASS |
| novel_transition_2 | P | 46/64 | 59.87% | 115/128 | FAIL |
| novel_transition_2 | C | 64/64 | 94.34% | 128/128 | PASS |
| novel_transition_4 | P | 5/64 | 3.38% | 151/256 | FAIL |
| novel_transition_4 | C | 64/64 | 94.34% | 256/256 | PASS |
| novel_transition_8 | P | 6/64 | 4.37% | 262/512 | FAIL |
| novel_transition_8 | C | 64/64 | 94.34% | 512/512 | PASS |
| long_48 | C_window64 | 16/16 | 80.64% | 768/768 | Descriptive |
| long_64 | C_window64 | 16/16 | 80.64% | 1024/1024 | Descriptive |
| long_128 | C_window64 | 16/16 | 80.64% | 2048/2048 | Descriptive |
| long_conditional_48 | C_window64 | 15/16 | 71.67% | 765/768 | Descriptive |
| long_conditional_64 | C_window64 | 15/16 | 71.67% | 1016/1024 | Descriptive |
| long_conditional_128 | C_window64 | 13/16 | 56.99% | 2037/2048 | Descriptive |

## Counterfactual branch pairs

| Mode | Natural | Intervened | Both exact | Branch tool changed |
|---|---:|---:|---:|---:|
| P | 0/100 | 0/100 | 0/100 | 23/100 |
| C | 98/100 | 94/100 | 93/100 | 95/100 |

## Original concurrency

| Batch | Exact | Identical to serial |
|---|---:|---:|
| single | 62/64 | reference |
| 3 | 3/3 | 3 |
| 8 | 8/8 | 8 |
| 32 | 31/32 | 32 |
| 64 | 62/64 | 64 |
| reverse64 | 62/64 | 64 |

## Follow-up: C_frame16, 904 fresh tasks

| Group | Mode | Exact | Wilson 95% lower | Aligned calls | Decision |
|---|---|---:|---:|---:|---|
| boundary | C_frame16 | 359/360 | 98.44% | 359/360 | PASS |
| plain_32 | C_frame16 | 64/64 | 94.34% | 2048/2048 | PASS |
| conditional_32 | C_frame16 | 63/64 | 91.67% | 2023/2048 | PASS |
| plain_128 | C_frame16 | 64/64 | 94.34% | 8192/8192 | PASS |
| conditional_128 | C_frame16 | 60/64 | 85.00% | 8132/8192 | FAIL |
| plain_256 | C_frame16 | 16/16 | 80.64% | 4096/4096 | Descriptive |
| conditional_256 | C_frame16 | 15/16 | 71.67% | 4094/4096 | Descriptive |

Boundary strata: lt 179/180, eq 36/36, gt 144/144. Example error: current value 1, instruction `?2d3b1`, expected `b11`, model emitted `d13`. Invalid message example: expected `e11`, model emitted `e111`.

Follow-up serial 256/256, simultaneous 256/256, reversed 256/256; all traces identical to serial. Per-agent allocated capacity 16 tokens, max calls 256, max ticks 4000. At 256 agents, reserved private KV 5,242,880 B; shared KV 12,800 B. This excludes weights, scratch tensors, external program and history; not peak RSS or a speed benchmark.

Main numerical checks: {'forward_batches': 120, 'forward_tokens': 154, 'logit_checks': 154, 'inactive_checks': 326, 'mixed_length_batches': 11, 'wait_decode_overlap': 19, 'max_logit_error': 5.435943603515625e-05}.
Follow-up numerical checks: {'forward_batches': 189, 'forward_tokens': 388, 'logit_checks': 388, 'inactive_checks': 1124, 'mixed_length_batches': 41, 'wait_decode_overlap': 38, 'max_logit_error': 3.4332275390625e-05}.

Elapsed evaluation time: main 99.5 s; follow-up 80.3 s.

## Interpretation

The cursor and frame protocols work substantially better than full-plan tracking for this model and task distribution. Phase-2 training favored C, so this is not a matched ablation of architectural causality. 128-call conditional groups still fail the stated threshold; 256-call groups are stress-only. No unlimited-n or general-purpose agent claim. See README for limitations and reproducing the frozen checkpoint.
