# Source and artifact provenance

This public repository is a source snapshot recovered from the completed local
experiment. The remote snapshot's commit ID is not the original experiment's
commit ID. Publication does not imply a new training run.

## Recovered inputs

| Input | Bytes | SHA-256 |
|---|---:|---|
| `single-llm-agent-runtime-v0.6.zip` | 14,452,826 | `14db08b5da97adea72a126651da7d353f9b9b9925b64d2020f47f109f0000d37` |
| `single-llm-agent-runtime-v0.5.bundle` | 7,513,651 | `33ac260f5fe72369205a0506636e95a58483842afc16020d9fa8900fcc2de0bd` |

The bundle's v0.5 tip is `1aaffb643aa0034ac6633f3c7e445334819ba3a4`.
The v0.6 archive supplies the following native runtime changes and their original
measurements. Original v0.4–v0.6 result files retain their original measured
conditions; they are not measurements on the current host.

Large JSON evidence and the checkpoints are stored in `artifacts/*.gz` to keep
the published snapshot compact. `artifact_manifest.json` records both compressed
and original byte lengths and SHA-256 digests. `python prepare_artifacts.py`
restores byte-identical files with no network access. Compression does not
change or truncate the evidence. Small reports remain plain JSON.

## Model lineage

Base model and tokenizer: [karpathy/tinyllamas, stories260K, pinned revision](https://huggingface.co/karpathy/tinyllamas/tree/cbffbc90324256436c13dc6b4592c82c1e716354/stories260K).
The upstream model card identifies the model repository as MIT-licensed and
describes its TinyStories training source. See `THIRD_PARTY_NOTICES.md`.

The model uses the legacy llama2.c FP32 checkpoint layout, 260,032 learned
parameters, five transformer layers, 512 vocabulary entries, and a 512-token
context limit. The frozen v0.5 checkpoint used by v0.6 and v0.7 has SHA-256
`9d8c7790b20d08e24aa59389987bae03b5578dddeaea6fc8ef6bd57b0cd265ae`.
The tokenizer SHA-256 is
`dfff07d929db979913f166ec94a6f5ecad4c70cfed8eb5c9cbe7e464455e46f5`.

The historical synthetic training/evaluation manifests, intermediate checkpoints,
training metadata, and full traces are retained. The protocol uses local digit
arithmetic, deterministic typed greedy generation, supplied plan cursors, and
explicit transient/permanent error observations. It is not evidence for general
natural-language planning, arbitrary tool use, or cross-user cache reuse.

## Publication scope

The public snapshot contains project code, synthetic fixtures/evidence, and the
documented model lineage. It contains no compiled native library, dependency
environment, chat transcript, credentials, or private user documents.
Native libraries must be rebuilt for the target machine. Benchmark clock rates
are uncontrolled unless a report explicitly says otherwise.
