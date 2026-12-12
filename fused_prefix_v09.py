"""FP32 deferred normalization and libmvec SIMD (Linux x86-64 experiment).
Requires AVX2 or AVX512F for vector modes, glibc, and PyTorch MKL LP64 ABI.
No fast-math. v0.8 storage and scheduler are unchanged.
"""
import ctypes as C
import hashlib
import os
from pathlib import Path
import shlex
import subprocess
import tempfile
import weakref
from native_v07 import _destroy_workspace
from runtime_v05 import PREFIX
from shared_prefix_v08 import PrefixDecoder, ROOT, KERNEL, SOURCE_SHA, build as build_v08

V08_SHA = 'dd28203980d5470a4e14acbbaa9307fff90bf81c6356abc4579168821ff304e6'
MODES = {'late': (0, 0, 0), 'vector': (1, 0, 0), 'vector_gate': (1, 1, 0),
         'strict_vector': (1, 0, 1), 'strict_gate': (1, 1, 1)}
HELPERS = r'''
#if V09_VECTOR
#include <immintrin.h>
#if defined(__AVX512F__)
extern "C" __m512 _ZGVeN16v_expf(__m512);
using vec = __m512;
#define WIDTH 16
#define VLOAD _mm512_loadu_ps
#define VSTORE _mm512_storeu_ps
#define VSET _mm512_set1_ps
#define VADD _mm512_add_ps
#define VSUB _mm512_sub_ps
#define VMUL _mm512_mul_ps
#define VDIV _mm512_div_ps
#define VEXP _ZGVeN16v_expf
#elif defined(__AVX2__)
extern "C" __m256 _ZGVdN8v_expf(__m256);
using vec = __m256;
#define WIDTH 8
#define VLOAD _mm256_loadu_ps
#define VSTORE _mm256_storeu_ps
#define VSET _mm256_set1_ps
#define VADD _mm256_add_ps
#define VSUB _mm256_sub_ps
#define VMUL _mm256_mul_ps
#define VDIV _mm256_div_ps
#define VEXP _ZGVdN8v_expf
#else
#error Vector variants require AVX2 or AVX512F.
#endif
#endif
static inline float exp_sum(float* p, int n, float mx) {
    int j = 0;
    float sum = 0;
#if V09_VECTOR
    const vec shift = VSET(mx);
    vec acc = VSET(0);
    for (; j + WIDTH <= n; j += WIDTH) {
        const vec e = VEXP(VSUB(VLOAD(p+j), shift));
        VSTORE(p+j, e);
#if V09_STRICT
        // Preserve the baseline scalar addition order; vector exp still differs
        // by rounding. Strict here refers to the reduction, not bit equality.
        alignas(64) float tmp[WIDTH]; VSTORE(tmp, e);
        for (float a : tmp) sum += a;
#else
        acc = VADD(acc, e);
#endif
    }
#if !V09_STRICT
    alignas(64) float tmp[WIDTH]; VSTORE(tmp, acc);
    for (float a : tmp) sum += a;
#endif
#endif
    for (; j < n; ++j) { p[j] = std::exp(p[j] - mx); sum += p[j]; }
    return sum;
}
static inline void gate_row(const float* u, float* g, int f) {
    int j = 0;
#if V09_GATE
    const vec one = VSET(1), zero = VSET(0);
    for (; j + WIDTH <= f; j += WIDTH) {
        const vec a = VLOAD(u+j), b = VLOAD(u+f+j);
        const vec e = VEXP(VSUB(zero, a));
        VSTORE(g+j, VMUL(VDIV(a, VADD(one,e)),b));
    }
#endif
    for (; j < f; ++j) { const float a = u[j]; g[j] = (a / (1 + std::exp(-a))) * u[f+j]; }
}
'''


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError('unexpected pinned source layout')
    return source.replace(old, new)


def build():
    raw = (ROOT / 'native_v07.cpp').read_bytes()
    if hashlib.sha256(raw).hexdigest() != SOURCE_SHA or hashlib.sha256((ROOT / 'shared_prefix_v08.py').read_bytes()).hexdigest() != V08_SHA:
        raise ValueError('unexpected baseline hash; review source before rebuilding')
    build_v08()
    source = raw.decode()
    source = replace_once(source, '!add_block(count, 1, size_t(P) + C, offsets[6])',
                          '!add_block(count, size_t(32) * (H / K), size_t(P) + C + 2 * size_t(D) + 1, offsets[6])')
    kernel = replace_once(KERNEL, 'float* av = ss + size_t(tile) * G * C;',
                          'float* av = ss + size_t(tile) * G * C;\n        float* invs = av + size_t(tile) * G * D;')
    start = kernel.index('                    float total = 0;')
    end = kernel.index('\n                }\n                linear(ps', start)
    kernel = kernel[:start] + '''                    float total = exp_sum(p, P, mx);
                    for (int j = 0; j < len; ++j) { s[j] = std::exp(s[j] - mx); total += s[j]; }
                    const float inv = 1 / total;
#if V09_STRICT
#pragma omp simd
                    for (int j = 0; j < P; ++j) p[j] *= inv;
                    for (int j = 0; j < len; ++j) s[j] *= inv;
#else
                    invs[a] = inv;
#endif''' + kernel[end:]
    kernel = replace_once(kernel, '                    std::memcpy(y + size_t(r) * d',
                          '#if !V09_STRICT\n                    for (int k = 0; k < D; ++k) o[k] *= invs[a];\n#endif\n                    std::memcpy(y + size_t(r) * d')
    start = source.index('        const float scale = 1 / std::sqrt(float(D));')
    end = source.index('        linear(y, w->wo', start)
    source = source[:start] + kernel + source[end:]
    source = replace_once(source, 'extern "C" {\ntypedef', HELPERS + '\nextern "C" {\ntypedef')
    start = source.index('        for (int row = 0; row < rows; ++row)\n            for (int j = 0; j < f; ++j)')
    end = source.index('        linear(g, w->w2', start)
    source = source[:start] + '        for (int row = 0; row < rows; ++row)\n            gate_row(u + size_t(row) * 2 * f, g + size_t(row) * f, f);\n' + source[end:]
    flags = shlex.split(os.environ.get('NATIVE_CXXFLAGS', '-march=native'))
    common = [os.environ.get('CXX', 'c++'), '-std=c++17', '-O3', '-fPIC', '-shared', '-fopenmp-simd', '-DNATIVE_NO_SYSTEM_BLAS', *flags]
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / 'fused.cpp'
        path.write_text(source)
        for mode, (vector, gate, strict) in MODES.items():
            subprocess.run([*common, f'-DV09_VECTOR={vector}', f'-DV09_GATE={gate}', f'-DV09_STRICT={strict}', str(path), '-lmvec', '-lm', '-o', str(ROOT / f'libnative_v09_{mode}.so')], check=True)


class FusedDecoder(PrefixDecoder):
    """Same shared-prefix storage and grammar as v0.8; explicit backend mode."""
    def __init__(self, model, prefix_ids=PREFIX, *, mode, **options):
        if mode not in MODES:
            raise ValueError('unknown v0.9 mode')
        super().__init__(model, prefix_ids, grouped=True, **options)
        self.mode = mode
        old = self.lib
        lib = C.CDLL(str(ROOT / f'libnative_v09_{mode}.so'))
        for name in ('create_workspace', 'destroy_workspace', 'workspace_bytes', 'workspace_growths', 'forward_frames_v07'):
            f, g = getattr(lib, name), getattr(old, name)
            f.argtypes, f.restype = g.argtypes, g.restype
        pointer = lib.create_workspace()
        if not pointer:
            raise MemoryError('could not allocate fused workspace')
        self.close()
        self.lib = lib
        self._workspace = C.c_void_p(pointer)
        self._finalizer = weakref.finalize(self, _destroy_workspace, lib, self._workspace)


if __name__ == '__main__':
    import sys
    if sys.argv[1:] != ['--build']:
        raise SystemExit('usage: python fused_prefix_v09.py --build')
    build()
