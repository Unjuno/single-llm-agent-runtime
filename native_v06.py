"""Optional native CPU FP32 ragged decoder. Build explicitly with build_native.sh.
Uses standard system CBLAS by default; optional PyTorch MKL LP64 Fortran sgemm ABI.
No external tools or network; all arrays owned by Python for the duration of a call.
"""
import ctypes as C
from pathlib import Path
import numpy as np
import torch
from runtime_v06 import FrameDecoder
from agent_lab import Prefix, cache_digest
from runtime_v05 import allowed, EOS

class Config(C.Structure):
    _fields_=[(x,C.c_int) for x in 'd f L H K D P V capacity B'.split()]
class Weights(C.Structure):
    _fields_=[(x,C.c_void_p) for x in 'emb ratt qkv wo rffn gateup w2 rf cls cs sn pk pv'.split()]

def ptr(a):return C.c_void_p(a.ctypes.data)
class NativeDecoder(FrameDecoder):
    def __init__(self,model,max_batch=128,cache_entries=4096,coalesce=True,blas='system',compact_head=True):
        super().__init__(model,max_batch,cache_entries,coalesce,packed=True,skip_forced=True)
        m=self.m;self.lib=C.CDLL(str(Path(__file__).with_name('libnative_v06.so')))
        self.blas=blas;self.mkl=None;self.gemm=None;self.compact_head=compact_head;self.heads={}
        if blas=='torch-mkl':
            if not torch.backends.mkl.is_available():raise RuntimeError('MKL unavailable')
            self.mkl=C.CDLL(str(Path(torch.__file__).resolve().parent/'lib/libtorch_cpu.so'))
            self.gemm=C.cast(self.mkl.sgemm_,C.c_void_p)
        elif blas!='system':raise ValueError('unknown BLAS ABI')
        self.lib.forward_frames.argtypes=[C.POINTER(Config),C.POINTER(Weights),C.c_void_p,C.c_int,C.c_void_p,C.c_void_p,C.c_void_p,C.c_void_p,C.c_int,C.c_void_p,C.c_int,C.c_void_p,C.c_void_p,C.c_void_p]
        self.lib.forward_frames.restype=C.c_int
        stacked=[torch.stack([p[i] for p in self.prefix.cache]).contiguous() for i in (0,1)]
        self.prefix=Prefix(self.prefix.ids,tuple((stacked[0][l],stacked[1][l]) for l in range(m.L)),self.prefix.logits)
        self.arrays=[getattr(m,x).detach().contiguous().numpy() for x in 'emb ratt qkv wo rffn gateup w2 rf cls cos sin'.split()]+[p.numpy() for p in stacked]
        self.weights_native=Weights(*(ptr(x) for x in self.arrays));self.cfg=Config(m.d,m.f,m.L,m.H,m.K,m.D,len(self.prefix.ids),m.V,16,max_batch)
        # Drop the Torch arena allocated by the base decoder; native KV is temporary per batch.
        self.native_k=np.empty((m.L,max_batch,16,m.K*m.D),np.float32);self.native_v=np.empty_like(self.native_k)
        # Native and Torch arenas are not both needed. Keep only a tiny metadata proxy.
        class Storage:
            def __init__(self,n):self.n=n
            def private_reserved_bytes(self):return self.n
        self.ar=Storage(self.native_k.nbytes+self.native_v.nbytes)
    def forward(self,ids,slots,pos,outrows,head_ids=None):
        ids,slots,pos,outrows=[np.ascontiguousarray(x,dtype=np.int32) for x in (ids,slots,pos,outrows)]
        if not len(ids)==len(slots)==len(pos) or not len(ids) or not len(outrows):raise ValueError('invalid forward lengths')
        if any(x.ndim!=1 for x in (ids,slots,pos,outrows)):raise ValueError('invalid tensor rank')
        if head_ids is None:head=self.arrays[8]
        else:
            key=tuple(head_ids)
            if key not in self.heads:self.heads[key]=np.ascontiguousarray(self.arrays[8][list(key)])
            head=self.heads[key]
        z=np.empty((len(outrows),len(head)),np.float32)
        rc=self.lib.forward_frames(C.byref(self.cfg),C.byref(self.weights_native),self.gemm,len(ids),ptr(ids),ptr(slots),ptr(pos),ptr(outrows),len(outrows),ptr(head),len(head),ptr(self.native_k),ptr(self.native_v),ptr(z))
        if rc:raise RuntimeError(f'native forward rejected inputs: {rc}')
        self.metrics['forward_batches']+=1;self.metrics['forward_tokens']+=len(ids);self.metrics['head_logits']+=z.size
        return z
    def _compute(self,keys):
        ids=[];slots=[];pos=[];last=[];lengths=[]
        for i,(seq,_) in enumerate(keys):
            if not 1<=len(seq)<=12:raise ValueError('frame exceeds native capacity')
            ids.extend(seq);slots.extend([i]*len(seq));pos.extend(range(len(seq)));last.append(len(ids)-1);lengths.append(len(seq))
        msgs=[[] for k in keys];active=list(range(len(keys)));out=[None]*len(keys)
        def heads(active):return sorted({t for i in active for t in allowed(msgs[i],keys[i][1])}) if self.compact_head else None
        hi=heads(active);z=self.forward(ids,slots,pos,last,hi)
        while active:
            next_i=[];next_t=[]
            for j,i in enumerate(active):
                legal=allowed(msgs[i],keys[i][1]);columns=legal if hi is None else [hi.index(t) for t in legal];t=legal[int(np.argmax(z[j,columns]))];msgs[i].append(t)
                if allowed(msgs[i],keys[i][1])==[EOS]:out[i]=tuple(msgs[i]);self.metrics['forced_eos']+=1;self.metrics['unused_last_token']+=1
                else:next_i.append(i);next_t.append(t)
            if not next_i:break
            hi=heads(next_i);z=self.forward(next_t,next_i,[lengths[i]+len(msgs[i])-1 for i in next_i],range(len(next_i)),hi);active=next_i
        return out
