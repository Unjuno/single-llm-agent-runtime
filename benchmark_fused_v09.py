"""Paired ablation, frozen model. Run kernel prefix parts separately or all.
Output JSON retains samples and reports failures rather than selecting trials.
"""
import argparse, contextlib, hashlib, json, os, platform, statistics, subprocess, time
import numpy as np
import torch
from agent_lab import Model, cache_digest
from eval_v05 import load_manifest, score, trace_oracle
from runtime_v05 import PREFIX
from runtime_v06 import run
from shared_prefix_v08 import PrefixDecoder, ROOT
from fused_prefix_v09 import FusedDecoder

SHA = '9d8c7790b20d08e24aa59389987bae03b5578dddeaea6fc8ef6bd57b0cd265ae'
SEED = 90927
MODES = ('v08','late','vector','vector_gate')
TRIALS = 7
PREFIXES = (10,64,128,384,496)
BATCHES = (1,8,32,128)
OUT = ROOT / 'v09_results.json'

def decoders(stack,m,prefix,B,cache=False):
    opt=dict(max_batch=B,cache_entries=4096 if cache else 0,coalesce=cache)
    return [stack.enter_context(PrefixDecoder(m,prefix,grouped=True,**opt))]+[stack.enter_context(FusedDecoder(m,prefix,mode=k,**opt)) for k in MODES[1:]]

def paired(fs):
    estimates=[]
    for f in fs:
        f();t=time.perf_counter();f();estimates.append(time.perf_counter()-t)
    repetitions=max(1,min(40,int(.012/max(estimates))))
    values={k:[] for k in MODES}
    for i in range(TRIALS):
        order=list(range(len(fs))); order=order[i%len(fs):]+order[:i%len(fs)]
        if i%2:order.reverse()
        for j in order:
            t=time.perf_counter_ns()
            for _ in range(repetitions):fs[j]()
            values[MODES[j]].append((time.perf_counter_ns()-t)/repetitions/1e9)
    base=np.array(values['v08']);stats={}
    for k in MODES:
        ratio=base/np.array(values[k]);res=np.random.default_rng(SEED).choice(ratio,(10000,TRIALS),replace=True)
        stats[k]={'median_s':statistics.median(values[k]),'paired_speedup':float(np.median(ratio)),'bootstrap95':np.quantile(np.median(res,axis=1),[.025,.975]).tolist()}
    return {'seconds':values,'repetitions':repetitions,'stats':stats}

def close(a,b):
    delta=np.abs(a-b)
    return float(np.max(delta)), int(np.count_nonzero(~np.isclose(a,b,atol=3e-4,rtol=2e-5)))

def kernel(m,r,p):
    rng=np.random.default_rng(SEED+p); prefix=tuple(PREFIX)+tuple(map(int,rng.integers(3,m.V,p-len(PREFIX))))
    for B in BATCHES:
        with contextlib.ExitStack() as stack:
            ds=decoders(stack,m,prefix,B);S=8
            ids=rng.integers(3,m.V,B*S,dtype=np.int32);slots=np.repeat(np.arange(B,dtype=np.int32),S);pos=np.tile(np.arange(S,dtype=np.int32),B);last=np.arange(S-1,B*S,S,dtype=np.int32);one=np.arange(B,dtype=np.int32);new=rng.integers(3,m.V,B,dtype=np.int32)
            for phase,args in [('prefill',(ids,slots,pos,last)),('decode',(new,one,np.full(B,S,dtype=np.int32),one))]:
                name=f'{p}/{B}/{phase}';outs=[d.forward(*args) for d in ds];n=S+(phase=='decode');metrics={}
                if name in r['kernel']:
                    continue
                for k,d,o in zip(MODES,ds,outs):
                    err,bad=close(o,outs[0]); mismatch=int(np.count_nonzero(o.argmax(1)!=outs[0].argmax(1)))
                    bad_rows=np.flatnonzero(np.any(~np.isclose(o,outs[0],atol=3e-4,rtol=2e-5),axis=1) | (o.argmax(1)!=outs[0].argmax(1)))
                    ref_rows=sorted(set(range(min(4,B)))|set(map(int,bad_rows)))
                    a=metrics[k]={'vs_v08':err,'vs_v08_violations':bad,'vs_v08_argmax_mismatch':mismatch,'max_reference_logit':0.,'max_reference_kv':0.,'reference_logit_violations':0,'reference_kv_violations':0,'reference_argmax_mismatch':0,'output_rows':B,'reference_rows':len(ref_rows),'bad_rows':list(map(int,bad_rows))}
                    for i in ref_rows:
                        seq=list(map(int,ids[i*S:(i+1)*S]))+([int(new[i])] if phase=='decode' else [])
                        ref,kv=m.full(prefix+tuple(seq));z=ref.numpy();err,bad=close(o[i],z);a['max_reference_logit']=max(a['max_reference_logit'],err);a['reference_logit_violations']+=bad;a['reference_argmax_mismatch']+=int(o[i].argmax()!=z.argmax())
                        for l,(rk,rv) in enumerate(kv):
                            for arr,target in ((d.native_k,rk),(d.native_v,rv)):
                                err,bad=close(arr[l,i,:n].reshape(n,m.K,m.D),target[p:].numpy());a['max_reference_kv']=max(a['max_reference_kv'],err);a['reference_kv_violations']+=bad
                    d.validate();assert np.shares_memory(d.arrays[-2],d.prefix.cache[0][0].numpy());assert np.shares_memory(d.arrays[-1],d.prefix.cache[0][1].numpy())
                out=paired([lambda d=d:d.forward(*args) for d in ds]);out['numeric']=metrics;out['memory']={k:dict(prefix=d.prefix_bytes(),private=d.ar.private_reserved_bytes(),scratch=d.workspace_bytes()) for k,d in zip(MODES,ds)}
                r['kernel'][name]=out;save(r);print(name,{k:round(out['stats'][k]['paired_speedup'],3) for k in MODES[1:]},flush=True)
    for B in (32,128):
        if f'{p}/{B}' in r['frames']:continue
        with contextlib.ExitStack() as stack:
            ds=decoders(stack,m,prefix,B);fs=[(f'C{i%10}?{i//10%9+1}a{i//90%10}d{i//9%10}.',False) for i in range(128)];base=ds[0].resolve(fs)
            matches={k:sum(a==b for a,b in zip(base,d.resolve(fs))) for k,d in zip(MODES,ds)}
            out=paired([lambda d=d:d.resolve(fs) for d in ds]);out['identical']=matches;out['hits']={k:d.metrics['cache_hits']+d.metrics['coalesced'] for k,d in zip(MODES,ds)};assert not any(out['hits'].values());r['frames'][f'{p}/{B}']=out;save(r);print('frames',p,B,{k:round(out['stats'][k]['paired_speedup'],3) for k in MODES[1:]},flush=True)

def history(m,r):
    with contextlib.ExitStack() as stack:
        ds=decoders(stack,m,PREFIX,64,cache=True)
        for name,g in load_manifest()['sets'].items():
            kw=dict(slots=64,faults=g.get('faults'),overrides=g.get('overrides'),max_ticks=max(10000,sum(32*(len(t[1])+1) for t in g['tasks'])))
            rows=[];ticks=[]
            for d in ds:
                a,b=run(m,g['tasks'],decoder=d,**kw);rows.append(a);ticks.append(b['ticks'])
            assert all(a==rows[0] for a in rows[1:]) and len(set(ticks))==1
            z=score(rows[0],g,g.get('overrides'));assert z['exact']==len(rows[0]);r['history'][name]=dict(tasks=len(rows[0]),exact=z['exact'],ticks=ticks[0],trace_sha256=hashlib.sha256(json.dumps(rows[0],sort_keys=True).encode()).hexdigest());save(r);print('history',name,z['exact'],flush=True)

def stress(m,r):
    rng=np.random.default_rng(SEED+1);ops='abcdeg';ts=[];faults=[];over=[]
    for i in range(1024):
        seq=[]
        for j in range(i%16+1):
            a,b=rng.choice(list(ops),2,replace=False)
            seq.append(f'?{rng.integers(1,10)}{a}{rng.integers(10)}{b}{rng.integers(10)}' if j%3==0 else f'{a}{rng.integers(10)}')
        ts.append((int(rng.integers(10)),tuple(seq)));faults.append({0:1} if i%13==0 else {0:'permanent'} if i%17==0 else {});over.append({0:int(rng.integers(10))} if i%7==0 else {})
    oracle=[trace_oracle(t,f,o) for t,f,o in zip(ts,faults,over)];base=None
    for slots,B,reverse in ((1024,16,False),(1024,64,False),(1024,128,False),(32,16,True),(1,1,False)):
        d=FusedDecoder(m,max_batch=B,mode='strict_gate');t,f,o=[list(reversed(x)) for x in (ts,faults,over)] if reverse else (ts,faults,over)
        rows,met=run(m,t,slots=slots,faults=f,overrides=o,decoder=d,max_ticks=500000)
        if reverse:rows.reverse()
        keys=[(x['trace'],x['status'],x['final'],x['failure']) for x in rows];assert keys==oracle
        if base is None:base=keys
        assert keys==base
        r['stress'][f'{slots}/{B}/{reverse}']=dict(exact=len(keys),private=d.ar.private_reserved_bytes(),scratch=d.workspace_bytes(),trace_sha256=hashlib.sha256(json.dumps(keys,sort_keys=True).encode()).hexdigest());d.close();save(r);print('stress',slots,B,reverse,len(keys),flush=True)

def save(r):OUT.write_text(json.dumps(r,indent=2)+'\n')
def main():
    global MODES, OUT
    parser=argparse.ArgumentParser();parser.add_argument('--suite',choices=['original','strict'],default='strict');parser.add_argument('--prefix',type=int,choices=PREFIXES);parser.add_argument('--history',action='store_true');parser.add_argument('--stress',action='store_true');a=parser.parse_args();torch.set_num_threads(1)
    if a.suite=='strict':
        MODES=('v08','strict_vector','strict_gate');OUT=ROOT/'v09_strict_results.json'
    path=ROOT/'stories260K-v05.bin';assert hashlib.sha256(path.read_bytes()).hexdigest()==SHA;m=Model(path,SHA)
    meta=dict(seed=SEED,checkpoint_sha256=SHA,trials=TRIALS,cpu=next(l.split(':',1)[1].strip() for l in open('/proc/cpuinfo') if l.startswith('model name')),affinity=sorted(os.sched_getaffinity(0)),clock='uncontrolled',python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,compiler=subprocess.check_output(['c++','--version'],text=True).splitlines()[0],libc=list(platform.libc_ver()),threads=1,flags=os.environ.get('NATIVE_CXXFLAGS','-march=native'),primary='384/32/prefill '+('strict_gate' if a.suite=='strict' else 'vector_gate'))
    r=json.loads(OUT.read_text()) if OUT.exists() else dict(meta=meta,kernel={},frames={},history={},stress={});assert r['meta']==json.loads(json.dumps(meta))
    if a.prefix is not None:kernel(m,r,a.prefix)
    elif a.history:history(m,r)
    elif a.stress:stress(m,r)
    else:
        for p in PREFIXES:kernel(m,r,p)
        history(m,r);stress(m,r)
    save(r)
if __name__=='__main__':main()
