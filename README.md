# Single LLM Agent Runtime — v0.7

One frozen learned Transformer, **N independent logical agent states**, immutable
shared-prefix KV, and bounded typed tool-call loops. This CPU research prototype
uses a 260,032-parameter Stories260K checkpoint. Tools are six local digit-arithmetic
functions. The runtime supplies the plan cursor and explicit error observations;
this is not a general-purpose autonomous agent.

## v0.10 experimental query-axis SIMD backend

[Transposed shared-prefix attention](transposed_prefix_v10.py) maps independent queries to SIMD lanes while retaining each query's ordered FP32 reduction and private causal history. In a fresh paired CPU comparison against v0.9 strict_gate, prefix384/batch32 prefill achieved 2.550x median paired speedup, with all 2,328 historical traces and five 1,024-task stress configurations matching. Long-prefix batch-1 decode can regress, so v0.9 remains available; no default backend change. See [results, reproduction and limitations](V10_RESULTS.md), [all timing pairs](v10_timings.csv), and [benchmark](benchmark_transposed_v10.py).

## v0.9 experimental SIMD backend

[SIMD implementation](fused_prefix_v09.py) adds vector Softmax exponentials, optional SwiGLU vectorization and order-preserving variants without changing the model or agent loop. On this Intel CPU, the conservative `strict_gate` variant achieved 1.445x paired speedup on prefix384/batch32 prefill vs v0.8; `vector` reached 1.792x with larger numerical differences. The initially faster `vector_gate` variant failed one tolerance check and is retained only as an ablation. All five modes matched 2,328 historical traces. See [results and limitations](V09_RESULTS.md), [benchmark](benchmark_fused_v09.py), and [new-seed ragged verification](verify_fused_v09.py). No default backend change.

## v0.8 experimental long-prefix backend

v0.7 remains the default documented runtime. The opt-in [v0.8 backend](shared_prefix_v08.py) packs shared-prefix K/V by KV head and evaluates multiple independent queries with GEMM. No retraining or changes to the agent scheduler. In paired CPU tests with output caching disabled, the primary 384-token / batch-32 prefill workload achieved 2.74x median speedup. All 2,328 historical traces remained exact; short-prefix batch-1 decode did not improve. See [methodology and results](V08_RESULTS.md), [timing samples](v08_prefix_timings.csv), and [benchmark source](benchmark_prefix_v08.py).

## What changed

- **Persistent native scratch:** a 64-byte-aligned workspace replaces repeated
  allocations. Each internal buffer is aligned. Capacity grows to the largest
  observed call and remains reserved until the decoder closes.
- **Unused final-layer work is skipped:** every input token still produces K/V in
  every layer. Only requested output rows need the last layer's attention output,
  output projection and FFN. When every row is requested, the ordinary path runs.
- **Setup and Python overhead:** native initialization avoids a discarded Torch
  KV arena. Grammar/output-column mappings are reused. Public forward input
  checks remain; the bounded internal token loop does not repeat checks on
  arrays it has just constructed from verified tokens.
- **Reproducible snapshot:** frozen checkpoints, historical raw evidence and
  fixtures are included as lossless compressed artifacts. SHA-256 checks remain
  active under `python -O`.

The v0.6 scheduler, exact frame cache, and separate logical/physical concurrency
limits remain. The cache stores **model-generated command tokens**. Each agent
executes its own tool call and receives its own observation/fault. Model weights,
grammar, tool behavior and logical completion ticks are unchanged.

## Quick start

Tested: Linux x86-64, Python 3.12.16, PyTorch 2.10.0+cpu, NumPy 2.3.5,
SentencePiece 0.2.1, GCC 14.2, FP32, one inference thread. Earlier reports retain
their own hardware and Python conditions.

```bash
git clone https://github.com/Unjuno/single-llm-agent-runtime.git
cd single-llm-agent-runtime
python -m venv .venv
. .venv/bin/activate
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python prepare_artifacts.py

# Linux PyTorch MKL backend, no system BLAS development files needed:
NATIVE_NO_SYSTEM_BLAS=1 ./build_native_v07.sh
python demo_v07.py --agents 1024 --microbatch 16 --steps 8 --blas torch-mkl
```

The fast backend explicitly uses the Linux PyTorch build's exported LP64
`sgemm_` symbol. This is an implementation-specific ABI, **not a stable PyTorch
API**. Other operating systems/builds are not assumed compatible. Standard CBLAS
is supported with a compiler and BLAS development files (Debian packages
`g++ libblas-dev`):

```bash
./build_native_v07.sh
python demo_v07.py --agents 128 --microbatch 16 --blas system
```

System BLAS is a compatibility option, not a promise of the same speed. The build
uses `-march=native`; rebuild for each CPU or set suitable portable
`NATIVE_CXXFLAGS`. Optional `CBLAS_CFLAGS` and `CBLAS_LIBS` support nonstandard
header/library locations. Compiled `.so` files are not distributed.

## Validate and measure

The complete comparison needs both native builds and system CBLAS development
files. The v0.6 and v0.7 source implementations remain side by side.

```bash
./build_native.sh
./build_native_v07.sh
python -m unittest -v test_v05 test_v06 test_v07
python verify_v07.py
python benchmark_v07.py --trials 9
```

New scripts write separate v0.7 reports. `prepare_artifacts.py` refuses to replace
a different existing file unless `--force` is explicitly supplied. Older
version-specific benchmark scripts overwrite their old report filenames; use a
disposable checkout when rerunning historical measurements.

- [Results, methodology and limitations](V07_RESULTS.md)
- [Numerical and behavioral evidence](v07_verification.json)
- [Paired performance samples](v07_benchmark.json)
- [Initial attempt, including regressions](v07_benchmark_initial.json)
- [Source and artifact provenance](PROVENANCE.md)
- [Compressed artifact checksums](artifact_manifest.json)

## N logical agents

```python
from agent_lab import Model
from native_v07 import NativeDecoder
from runtime_v06 import run

sha = "9d8c7790b20d08e24aa59389987bae03b5578dddeaea6fc8ef6bd57b0cd265ae"
model = Model("stories260K-v05.bin", sha)
tasks = [(index % 10, ("a2", "?2b3d1", "e4")) for index in range(1024)]
with NativeDecoder(model, max_batch=16, blas="torch-mkl") as decoder:
    rows, metrics = run(model, tasks, slots=1024, decoder=decoder)
    scratch_bytes = decoder.workspace_bytes()
```

`slots` controls concurrent logical states; `max_batch` controls physical private
KV capacity. A command is decoded ahead of its logical completion event, but the
tool is dispatched only at the original EOS tick. The shared prefix has no
per-agent copy. Packing adds 620,544 bytes for this model; original parameter
tensors remain present as well.

## Validity boundaries

Exact cache reuse requires the same encoded frame and grammar mode within one
immutable model/prefix scope. Typed greedy decoding is deterministic. Sampling,
unrepresented history, changed weights/grammar, cross-user reuse and concurrent
access invalidate the contract. `run` checks source-weight and prefix hashes at
entry/exit. Native decoders are single-thread-owned and must be rebuilt after
model/configuration changes.

Low-level `forward` assumes valid causal histories: earlier positions in each
slot have been initialized and writes do not conflict. Prefer `resolve` or `run`
for the bounded protocol. The native ABI expects trusted pinned models; this is
not a general checkpoint loader or serving system.

Private KV holds at most 16 tokens per physical slot because each task state is
a complete bounded frame. This does not provide paged/COW storage for arbitrary
growing conversations. Plans, traces, packed weights, scratch, output caches and
Python objects consume additional memory. The shared prefix contains only 10
tokens; long-context bandwidth remains unmeasured. Independent new output tokens
still require model computation.

The evidence establishes tested implementation equivalence and workload-specific
speed. It does not establish unlimited concurrency, global optimality, GPU
performance, natural-language planning or general tool-use quality.

## Earlier versions

[v0.6](V06.md), [v0.6 results](V06_RESULTS.md), [v0.5](V05.md),
[v0.5 results](V05_RESULTS.md), [v0.4](V04.md), [v0.4 results](V04_RESULTS.md),
[v0.3](V03.md), [v0.2](V02.md), [original structure](STRUCTURAL.md).

Upstream attribution and dependency terms: [third-party notices](THIRD_PARTY_NOTICES.md).
