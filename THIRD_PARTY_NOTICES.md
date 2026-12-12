# Third-party provenance

## Model and tokenizer

- Upstream: https://huggingface.co/karpathy/tinyllamas
- Pinned source: revision `cbffbc90324256436c13dc6b4592c82c1e716354`, `stories260K` directory.
- The upstream model card declares `license: mit` and identifies the llama2.c project.
- Associated project: https://github.com/karpathy/llama2.c
- The associated project's MIT notice is retained in `third_party/llama2.c_LICENSE.txt`.
- This project adds the documented synthetic supervised tool-call training. Those
  checkpoints inherit the base-model provenance; optimization v0.7 does not train
  new model weights.

## Runtime dependencies

PyTorch, NumPy, SentencePiece, the compiler, and the selected BLAS implementation
are installed separately and retain their respective licenses. Compiled third-party
libraries are not bundled in this repository. The optional PyTorch MKL backend uses
an implementation-specific Linux LP64 `sgemm_` ABI; it is not a stable public
PyTorch API. A standard system CBLAS build is also supported.

This notice records upstream terms. It does not choose a license for the original
project source code.
