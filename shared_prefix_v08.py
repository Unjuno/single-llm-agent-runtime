"""Experimental head-major shared-prefix GEMM; v0.7 ABI and frozen weights.
Only trusted local checkpoints; single-thread-owned decoders. No tool outputs cached
by the attention kernel. Build explicitly: python shared_prefix_v08.py --build.
"""
import ctypes as C
import hashlib
import os
from pathlib import Path
import shlex
import subprocess
import tempfile
import weakref

import numpy as np
import torch
from agent_lab import Prefix, cache_digest
from native_v06 import Config, Weights, ptr
from native_v07 import NativeDecoder, _destroy_workspace, _indices
from runtime_v05 import PREFIX

ROOT = Path(__file__).resolve().parent
SOURCE_SHA = '6dbbf9df86da4e41fabe1b3270efebc1636b0ae1f6d8459aeec9aa5de2fef65e'
TILE = 32
# Both products are GEMM over shared, head-major K/V, never per-agent KV copies.
# Private scores participate in the same stable normalization as prefix scores.
KERNEL = r'''
        const float scale = 1 / std::sqrt(float(D));
        const int G = H / K, tile = 32;
        float* qs = scores;
        float* ps = qs + size_t(tile) * G * D;
        float* ss = ps + size_t(tile) * G * P;
        float* av = ss + size_t(tile) * G * C;
        for (int first = 0; first < rows; first += tile) {
            const int take = std::min(tile, rows - first), count = take * G;
            for (int kh = 0; kh < K; ++kh) {
                const float* pk = w->pk + (size_t(layer) * K + kh) * P * D;
                const float* pv = w->pv + (size_t(layer) * K + kh) * D * P;
                for (int r = 0; r < take; ++r) {
                    const int i = compact ? outrows[first + r] : first + r;
                    std::memcpy(qs + size_t(r) * G * D,
                                qkv + size_t(i) * qsz + kh * G * D, G * D * sizeof(float));
                }
                linear(qs, pk, ps, count, D, P, gemm);
                for (int a = 0; a < count; ++a) {
                    const int r = first + a / G, i = compact ? outrows[r] : r;
                    const int len = pos[i] + 1;
                    const size_t start = ((size_t(layer) * B + slots[i]) * C * kd) + kh * D;
                    const float* q = qs + size_t(a) * D;
                    float* p = ps + size_t(a) * P;
                    float* s = ss + size_t(a) * C;
                    float mx = -INFINITY;
                    for (int j = 0; j < len; ++j) {
                        s[j] = dot(q, kbuf + start + size_t(j) * kd, D) * scale;
                        mx = std::max(mx, s[j]);
                    }
#pragma omp simd reduction(max:mx)
                    for (int j = 0; j < P; ++j) { p[j] *= scale; mx = std::max(mx, p[j]); }
                    float total = 0;
                    for (int j = 0; j < P; ++j) { p[j] = std::exp(p[j] - mx); total += p[j]; }
                    for (int j = 0; j < len; ++j) { s[j] = std::exp(s[j] - mx); total += s[j]; }
                    const float inv = 1 / total;
#pragma omp simd
                    for (int j = 0; j < P; ++j) p[j] *= inv;
                    for (int j = 0; j < len; ++j) s[j] *= inv;
                }
                linear(ps, pv, av, count, P, D, gemm);
                for (int a = 0; a < count; ++a) {
                    const int r = first + a / G, i = compact ? outrows[r] : r;
                    const int len = pos[i] + 1;
                    const size_t start = ((size_t(layer) * B + slots[i]) * C * kd) + kh * D;
                    float* o = av + size_t(a) * D;
                    const float* s = ss + size_t(a) * C;
                    for (int j = 0; j < len; ++j) {
                        const float* v = vbuf + start + size_t(j) * kd;
                        const float a = s[j];
#pragma omp simd
                        for (int k = 0; k < D; ++k) o[k] += a * v[k];
                    }
                    std::memcpy(y + size_t(r) * d + (kh * G + a % G) * D, o, D * sizeof(float));
                }
            }
        }
'''


def build():
    original = (ROOT / 'native_v07.cpp').read_bytes()
    if hashlib.sha256(original).hexdigest() != SOURCE_SHA:
        raise ValueError('unexpected v0.7 source hash; review before rebuilding')
    source = original.decode()
    old = '!add_block(count, 1, size_t(P) + C, offsets[6])'
    new = '!add_block(count, size_t(32) * (H / K), size_t(P) + C + 2 * size_t(D), offsets[6])'
    if source.count(old) != 1:
        raise ValueError('unexpected scratch layout')
    source = source.replace(old, new)
    start = source.index('        const float scale = 1 / std::sqrt(float(D));')
    end = source.index('        linear(y, w->wo', start)
    source = source[:start] + KERNEL + source[end:]
    flags = shlex.split(os.environ.get('NATIVE_CXXFLAGS', '-march=native'))
    common = [os.environ.get('CXX', 'c++'), '-std=c++17', '-O3', '-fPIC', '-shared', '-fopenmp-simd', '-DNATIVE_NO_SYSTEM_BLAS', *flags]
    # Same v0.7 baseline source and flags, and the derived grouped kernel.
    subprocess.run([*common, str(ROOT / 'native_v07.cpp'), '-o', str(ROOT / 'libnative_v07.so')], check=True)
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / 'grouped.cpp'
        path.write_text(source)
        subprocess.run([*common, str(path), '-o', str(ROOT / 'libnative_v08.so')], check=True)


class PrefixDecoder(NativeDecoder):
    """Explicit scalar/grouped selection; arbitrary immutable nonempty prefix.
    Retains one shared prefix layout, not both: packed arrays are also the backing
    storage for the logical torch K/V views. Only private slots are per-agent.
    This experimental path is Linux PyTorch MKL LP64 only (not a stable ABI).
    """
    @torch.inference_mode()
    def __init__(self, model, prefix_ids=PREFIX, *, grouped=False, **options):
        ids = tuple(map(int, _indices(prefix_ids, 'prefix token', model.V, model.maxlen - 16)))
        if options.get('blas', 'torch-mkl') != 'torch-mkl':
            raise ValueError('experimental build requires torch-mkl')
        options['blas'] = 'torch-mkl'
        super().__init__(model, **options)
        self.grouped = bool(grouped)
        m = self.m
        logits, cache = m.full(ids)
        k, v = [torch.stack([layer[i] for layer in cache]).contiguous().numpy() for i in (0, 1)]
        if self.grouped:
            k = np.ascontiguousarray(k.transpose(0, 2, 1, 3))
            v = np.ascontiguousarray(v.transpose(0, 2, 3, 1))
            logical_k, logical_v = k.transpose(0, 2, 1, 3), v.transpose(0, 3, 1, 2)
        else:
            logical_k, logical_v = k, v
        self.arrays[-2:] = [k, v]
        self.prefix = Prefix(ids, tuple((torch.from_numpy(logical_k[l]), torch.from_numpy(logical_v[l])) for l in range(m.L)), logits)
        self.prefix_digest = cache_digest(self.prefix.cache)
        self.weights_native = Weights(*(ptr(a) for a in self.arrays))
        self.cfg = Config(m.d, m.f, m.L, m.H, m.K, m.D, len(ids), m.V, 16, self.max_batch)
        self._config_values = tuple(getattr(self.cfg, name) for name, _ in Config._fields_)
        if self.grouped:
            old = self.lib
            lib = C.CDLL(str(ROOT / 'libnative_v08.so'))
            for name in ('create_workspace', 'destroy_workspace', 'workspace_bytes', 'workspace_growths', 'forward_frames_v07'):
                f, g = getattr(lib, name), getattr(old, name)
                f.argtypes, f.restype = g.argtypes, g.restype
            pointer = lib.create_workspace()
            if not pointer:
                raise MemoryError('could not allocate grouped workspace')
            self.close()
            self.lib = lib
            self._workspace = C.c_void_p(pointer)
            self._finalizer = weakref.finalize(self, _destroy_workspace, lib, self._workspace)

    def prefix_bytes(self):
        return sum(a.nbytes for a in self.arrays[-2:])


if __name__ == '__main__':
    import sys
    if sys.argv[1:] != ['--build']:
        raise SystemExit('usage: python shared_prefix_v08.py --build')
    build()
