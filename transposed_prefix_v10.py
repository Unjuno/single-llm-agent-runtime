"""Experimental query-axis SIMD softmax with FP32 ordered sums.
One immutable shared prefix; private causal scores and normalization per query.
Linux x86-64 AVX512F/AVX2, glibc libmvec and Torch MKL LP64. Opt-in only.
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
from shared_prefix_v08 import PrefixDecoder, ROOT, SOURCE_SHA
from fused_prefix_v09 import HELPERS, replace_once

V09_SHA = 'ee7cfa25cc15d62b2fb75af6bcc93ce31de1bc5312dd73ebfcf14f6fc6e8db21'
KERNEL = r'''
        const float scale = 1 / std::sqrt(float(D));
        const int G = H / K, tile = 32, cap = tile * G;
        float* qs = scores;
        float* ps = qs + size_t(cap) * D;
        float* ss = ps + size_t(cap) * P;
        float* av = ss + size_t(cap) * C;
        float* maxima = av + size_t(cap) * D;
        float* sums = maxima + cap;
        for (int first = 0; first < rows; first += tile) {
            const int take = std::min(tile, rows - first), valid = take * G;
            const int count = ((valid + WIDTH - 1) / WIDTH) * WIDTH;
            for (int kh = 0; kh < K; ++kh) {
                const float* pk = w->pk + (size_t(layer) * K + kh) * P * D;
                const float* pv = w->pv + (size_t(layer) * K + kh) * D * P;
                for (int r = 0; r < take; ++r) {
                    const int i = compact ? outrows[first+r] : first+r;
                    std::memcpy(qs + size_t(r)*G*D,
                                qkv + size_t(i)*qsz + kh*G*D, G*D*sizeof(float));
                }
                std::fill(qs + size_t(valid)*D, qs + size_t(count)*D, 0.f);
                // [P,D] x [count,D]^T -> [P,count]. SIMD lanes now denote
                // independent queries, not positions of a single query.
                linear(pk, qs, ps, P, D, count, gemm);
                for (int a = 0; a < valid; ++a) {
                    const int r = first + a/G, i = compact ? outrows[r] : r;
                    const int len = pos[i]+1;
                    const size_t start = ((size_t(layer)*B+slots[i])*C*kd)+kh*D;
                    const float* q = qs+size_t(a)*D;
                    float* s = ss+size_t(a)*C;
                    float mx = -INFINITY;
                    for (int j=0;j<len;++j) {s[j]=dot(q,kbuf+start+size_t(j)*kd,D)*scale;mx=std::max(mx,s[j]);}
                    maxima[a]=mx;
                }
                std::fill(maxima+valid,maxima+count,0.f);
                // Preserve each query's position order while parallelizing
                // independent scalar reductions across SIMD lanes.
                for (int a=0;a<count;a+=WIDTH) {
                    vec mx=VLOAD(maxima+a), sc=VSET(scale);
                    for (int j=0;j<P;++j) {
                        float* p=ps+size_t(j)*count+a;
                        vec z=VMUL(VLOAD(p),sc);VSTORE(p,z);mx=VMAX(mx,z);
                    }
                    VSTORE(maxima+a,mx);
                    vec total=VSET(0);
                    for (int j=0;j<P;++j) {
                        float* p=ps+size_t(j)*count+a;
                        vec z=VEXP(VSUB(VLOAD(p),mx));VSTORE(p,z);total=VADD(total,z);
                    }
                    VSTORE(sums+a,total);
                }
                for (int a=0;a<valid;++a) {
                    const int r=first+a/G,i=compact?outrows[r]:r,len=pos[i]+1;
                    float* s=ss+size_t(a)*C;
                    float total=sums[a];
                    for(int j=0;j<len;++j){s[j]=std::exp(s[j]-maxima[a]);total+=s[j];}
                    const float inv=1/total;sums[a]=inv;
                    for(int j=0;j<len;++j)s[j]*=inv;
                }
                std::fill(sums+valid,sums+count,0.f);
                for(int j=0;j<P;++j)for(int a=0;a<count;a+=WIDTH){
                    float* p=ps+size_t(j)*count+a;VSTORE(p,VMUL(VLOAD(p),VLOAD(sums+a)));
                }
                // av row-major [count,D] == column-major [D,count]. Both
                // input buffers are the transposed column-major operands.
                const char t='T';const float one=1,zero=0;
                gemm(&t,&t,&D,&count,&P,&one,pv,&P,ps,&count,&zero,av,&D);
                for(int a=0;a<valid;++a){
                    const int r=first+a/G,i=compact?outrows[r]:r,len=pos[i]+1;
                    const size_t start=((size_t(layer)*B+slots[i])*C*kd)+kh*D;
                    float* o=av+size_t(a)*D;const float* s=ss+size_t(a)*C;
                    for(int j=0;j<len;++j){const float* v=vbuf+start+size_t(j)*kd;const float att=s[j];
#pragma omp simd
                        for(int k=0;k<D;++k)o[k]+=att*v[k];}
                    std::memcpy(y+size_t(r)*d+(kh*G+a%G)*D,o,D*sizeof(float));
                }
            }
        }
'''


def build():
    raw = (ROOT / 'native_v07.cpp').read_bytes()
    if hashlib.sha256(raw).hexdigest() != SOURCE_SHA or hashlib.sha256((ROOT/'fused_prefix_v09.py').read_bytes()).hexdigest() != V09_SHA:
        raise ValueError('baseline source mismatch')
    source = replace_once(raw.decode(), '!add_block(count, 1, size_t(P) + C, offsets[6])',
                         '!add_block(count, size_t(32) * (H / K), size_t(P) + C + 2 * size_t(D) + 2, offsets[6])')
    start = source.index('        const float scale = 1 / std::sqrt(float(D));')
    end = source.index('        linear(y, w->wo', start)
    source = source[:start] + KERNEL + source[end:]
    helpers = HELPERS + '\n#if defined(__AVX512F__)\n#define VMAX _mm512_max_ps\n#else\n#define VMAX _mm256_max_ps\n#endif\n'
    source = replace_once(source, 'extern "C" {\ntypedef', helpers + '\nextern "C" {\ntypedef')
    start = source.index('        for (int row = 0; row < rows; ++row)\n            for (int j = 0; j < f; ++j)')
    end = source.index('        linear(g, w->w2', start)
    source = source[:start] + '        for (int row = 0; row < rows; ++row)\n            gate_row(u + size_t(row) * 2 * f, g + size_t(row) * f, f);\n' + source[end:]
    common = [os.environ.get('CXX', 'c++'), '-std=c++17', '-O3', '-fPIC', '-shared', '-fopenmp-simd', '-DNATIVE_NO_SYSTEM_BLAS', '-DV09_VECTOR=1', '-DV09_GATE=1', '-DV09_STRICT=1', *shlex.split(os.environ.get('NATIVE_CXXFLAGS', '-march=native'))]
    with tempfile.TemporaryDirectory() as directory:
        path=Path(directory)/'transposed.cpp';path.write_text(source)
        subprocess.run([*common,str(path),'-lmvec','-lm','-o',str(ROOT/'libnative_v10.so')],check=True)


class TransposedDecoder(PrefixDecoder):
    """Explicit experimental backend; ordinary v0.9 remains available."""
    def __init__(self, model, prefix_ids=PREFIX, **options):
        super().__init__(model,prefix_ids,grouped=True,**options)
        old=self.lib;lib=C.CDLL(str(ROOT/'libnative_v10.so'))
        for name in ('create_workspace','destroy_workspace','workspace_bytes','workspace_growths','forward_frames_v07'):
            f,g=getattr(lib,name),getattr(old,name);f.argtypes,f.restype=g.argtypes,g.restype
        pointer=lib.create_workspace()
        if not pointer:raise MemoryError('could not allocate transposed workspace')
        self.close();self.lib=lib;self._workspace=C.c_void_p(pointer)
        self._finalizer=weakref.finalize(self,_destroy_workspace,lib,self._workspace)


if __name__=='__main__':
    import sys
    if sys.argv[1:]!=['--build']:raise SystemExit('usage: python transposed_prefix_v10.py --build')
    build()
