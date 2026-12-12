"""Post-selection ragged/continuation verification on a new seed.
This is a numerical implementation check, not a tool-training holdout.
"""
import hashlib, json, os, contextlib
import numpy as np
import torch
from agent_lab import Model
from runtime_v05 import PREFIX
from shared_prefix_v08 import PrefixDecoder, ROOT
from fused_prefix_v09 import FusedDecoder
from benchmark_fused_v09 import SHA, close

SEED=190913
MODES=('v08','vector','strict_vector','strict_gate')

def main():
    torch.set_num_threads(1)
    path=ROOT/'stories260K-v05.bin'
    if hashlib.sha256(path.read_bytes()).hexdigest()!=SHA:raise ValueError('checkpoint mismatch')
    m=Model(path,SHA);rng=np.random.default_rng(SEED)
    report=dict(seed=SEED,cpu_affinity=sorted(os.sched_getaffinity(0)),cases={},modes=MODES,atol=3e-4,rtol=2e-5)
    for p in (10,63,127,383,496):
        prefix=tuple(PREFIX)+tuple(map(int,rng.integers(3,m.V,p-len(PREFIX))))
        for b in (1,7,19):
            lengths=rng.integers(1,15,b);seq=[list(map(int,rng.integers(3,m.V,int(n)))) for n in lengths]
            records=[(i,j,v) for i,s in enumerate(seq) for j,v in enumerate(s)];rng.shuffle(records)
            slots,pos,ids=map(lambda v:np.asarray(v,dtype=np.int32),zip(*records))
            # Request last rows in shuffled order, with a duplicate row.
            last=[records.index((i,len(s)-1,s[-1])) for i,s in enumerate(seq)];rng.shuffle(last);last=np.asarray(last+[last[0]],np.int32)
            cont=rng.integers(3,m.V,b,dtype=np.int32);order=rng.permutation(b).astype(np.int32)
            with contextlib.ExitStack() as stack:
                opt=dict(max_batch=b,cache_entries=0,coalesce=False)
                ds=[stack.enter_context(PrefixDecoder(m,prefix,grouped=True,**opt))]+[stack.enter_context(FusedDecoder(m,prefix,mode=k,**opt)) for k in MODES[1:]]
                # Duplicated/reordered outputs only; writes remain unique.
                outs=[d.forward(ids,slots,pos,last) for d in ds]
                phases=[(outs,[int(slots[i]) for i in last],False)]
                outs2=[d.forward(cont[order],order,lengths[order].astype(np.int32),np.arange(b,dtype=np.int32)) for d in ds]
                phases.append((outs2,list(map(int,order)),True))
                refs=[m.full(prefix+tuple(s))[0].numpy() for s in seq]
                continued_refs=[m.full(prefix+tuple(s+[int(cont[i])])) for i,s in enumerate(seq)]
                result={}
                for k,d in zip(MODES,ds):
                    ix=MODES.index(k);a=dict(output_rows=0,ref_kv_sequences=0,max_v08=0.,max_ref=0.,max_kv=0.,v08_violations=0,ref_violations=0,kv_violations=0,v08_argmax_mismatch=0,ref_argmax_mismatch=0)
                    for outs,which,continued in phases:
                        o=outs[ix];err,bad=close(o,outs[0]);a['max_v08']=max(a['max_v08'],err);a['v08_violations']+=bad;a['output_rows']+=len(which);a['v08_argmax_mismatch']+=int(np.count_nonzero(o.argmax(1)!=outs[0].argmax(1)))
                        for row,i in enumerate(which):
                            z=continued_refs[i][0].numpy() if continued else refs[i];err,bad=close(o[row],z);a['max_ref']=max(a['max_ref'],err);a['ref_violations']+=bad;a['ref_argmax_mismatch']+=int(o[row].argmax()!=z.argmax())
                    for i,s in enumerate(seq):
                        _,kv=continued_refs[i]
                        for l,(rk,rv) in enumerate(kv):
                            for arr,target in ((d.native_k,rk),(d.native_v,rv)):
                                err,bad=close(arr[l,i,:len(s)+1].reshape(len(s)+1,m.K,m.D),target[p:].numpy());a['max_kv']=max(a['max_kv'],err);a['kv_violations']+=bad
                        a['ref_kv_sequences']+=1
                    d.validate();result[k]=a
                report['cases'][f'{p}/{b}']=result
                (ROOT/'v09_ragged_results.json').write_text(json.dumps(report,indent=2)+'\n')
                print(p,b,{k:sum(v for n,v in a.items() if 'violations' in n or 'mismatch' in n) for k,a in result.items()},flush=True)
    (ROOT/'v09_ragged_results.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main()
