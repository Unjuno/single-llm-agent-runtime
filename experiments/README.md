# Retained initial attempt

`native_v07_initial.cpp` is the source used by `v07_benchmark_initial.json`.
It precedes the 64-byte aligned scratch layout and the full-row gather fix.
The matching numerical result is `v07_verification_initial.json`.

The initial measurement used nine fixed paired trials without CPU affinity;
kernel inner counts were 60, 12 and 4 for batches 1, 32 and 128. Final measurements
pin the reported CPU index and calibrate longer kernel blocks, while retaining
nine fixed paired trials. Do not treat the difference between rounds as a clean
code-only speed comparison. Compare each implementation against its baseline
within the same round. No initial failure or slow condition was removed.
