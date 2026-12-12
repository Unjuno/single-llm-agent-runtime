"""Fixed paired CPU benchmark, frozen model and independent reference."""
import hashlib,json,os,platform,statistics,subprocess,time
import numpy as np
import torch
from agent_lab import Model,cache_digest
from eval_v05 import load_manifest,score
from runtime_v05 import PREFIX
from runtime_v06 import run
from shared_prefix_v08 import PrefixDecoder,ROOT
SHA='9d8c7790b20d08e24aa59389987bae03b5578dddeaea6fc8ef6bd57b0cd265ae'
SEED=8172026
TRIALS=7

def paired(a,b):
    times=[]
    for f in (a,b):
        f();st=time.perf_counter();f();times.append(time.perf_counter()-st)
    repeats=max(1,min(40,int(.015/min(times))))
    s=[[],[]]
    for trial in range(TRIALS):
        for j in ((0,1) if trial%2==0 else (1,0)):
            st=time.perf_counter()
            for _ in range(repeats): (a,b)[j]()
            s[j].append((time.perf_counter()-st)/repeats)
    r=np.array(s[0])/np.array(s[1]);boot=np.random.default_rng(SEED).choice(r,(10000,TRIALS),replace=True)
    return dict(repeats=repeats,scalar_s=s[0],grouped_s=s[1],scalar_median_s=statistics.median(s[0]),grouped_median_s=statistics.median(s[1]),paired_speedup=float(np.median(r)),bootstrap95=np.quantile(np.median(boot,axis=1),[.025,.975]).tolist())

def main():
    torch.set_num_threads(1);rng=np.random.default_rng(SEED);weight=ROOT/'stories260K-v05.bin'
    if hashlib.sha256(weight.read_bytes()).hexdigest()!=SHA:raise ValueError('checkpoint mismatch')
    m=Model(weight,SHA);opts=dict(cache_entries=0,coalesce=False)
    r=dict(seed=SEED,trials=TRIALS,checkpoint_sha256=SHA,dtype='FP32',threads=1,affinity=sorted(os.sched_getaffinity(0)),clock='not fixed or measured',cpu=next(l.split(':',1)[1].strip() for l in open('/proc/cpuinfo') if l.startswith('model name')),torch=torch.__version__,numpy=np.__version__,python=platform.python_version(),compiler=subprocess.check_output(['c++','--version'],text=True).splitlines()[0],primary='384/32/prefill',kernel={},numeric={},frames={},history={})
    path=ROOT/'v08_prefix_results.json'
    if os.environ.get('RESUME')=='1':
        old=json.loads(path.read_text()); assert all(old[k]==r[k] for k in ('seed','trials','checkpoint_sha256','cpu','affinity','torch','numpy','python','compiler'));r=old
    def save():path.write_text(json.dumps(r,indent=2)+'\n')
    for p in (10,64,128,384,496):
        prefix=tuple(PREFIX)+tuple(map(int,rng.integers(3,m.V,size=p-len(PREFIX))))
        for B in (1,8,32,128):
            with PrefixDecoder(m,prefix,max_batch=B,grouped=False,**opts) as a,PrefixDecoder(m,prefix,max_batch=B,grouped=True,**opts) as b:
                S=8;ids=rng.integers(3,m.V,B*S,dtype=np.int32);slots=np.repeat(np.arange(B,dtype=np.int32),S);pos=np.tile(np.arange(S,dtype=np.int32),B);last=np.arange(S-1,B*S,S,dtype=np.int32);one=np.arange(B,dtype=np.int32);new=rng.integers(3,m.V,B,dtype=np.int32)
                for phase,args in [('prefill',(ids,slots,pos,last)),('decode',(new,one,np.full(B,S,dtype=np.int32),one))]:
                    key=f'{p}/{B}/{phase}'
                    if key in r['kernel']:
                        a.forward(*args);b.forward(*args);continue
                    x,y=a.forward(*args),b.forward(*args);np.testing.assert_allclose(x,y,atol=3e-4,rtol=2e-5)
                    np.testing.assert_array_equal(x.argmax(1),y.argmax(1));n=S+(phase=='decode');maxlog=maxkv=0.
                    for i in range(min(B,8)):
                        seq=list(map(int,ids[i*S:(i+1)*S]))+([int(new[i])] if phase=='decode' else [])
                        ref,kv=m.full(prefix+tuple(seq));z=ref.numpy()
                        for d,out in ((a,x),(b,y)):
                            np.testing.assert_allclose(out[i],z,atol=3e-4,rtol=2e-5);np.testing.assert_equal(out[i].argmax(),z.argmax());maxlog=max(maxlog,float(np.max(np.abs(out[i]-z))))
                            for l,(k,v) in enumerate(kv):
                                for arr,target in ((d.native_k,k),(d.native_v,v)):
                                    u=arr[l,i,:n].reshape(n,m.K,m.D);w=target[p:].numpy();np.testing.assert_allclose(u,w,atol=3e-4,rtol=2e-5);maxkv=max(maxkv,float(np.max(np.abs(u-w))))
                    key=f'{p}/{B}/{phase}';r['numeric'][key]=dict(output_rows=B,independent_rows=min(B,8),max_logit=maxlog,max_kv=maxkv,max_grouped_scalar=float(np.max(np.abs(x-y))))
                    z=paired(lambda:a.forward(*args),lambda:b.forward(*args));z.update(prefix_bytes=b.prefix_bytes(),private_bytes=b.ar.private_reserved_bytes(),scalar_scratch=a.workspace_bytes(),grouped_scratch=b.workspace_bytes());r['kernel'][key]=z
                    print(key,round(z['paired_speedup'],3),flush=True);save()
                for d in (a,b):
                    if cache_digest(d.prefix.cache)!=d.prefix_digest or not np.shares_memory(d.arrays[-2],d.prefix.cache[0][0].numpy()) or not np.shares_memory(d.arrays[-1],d.prefix.cache[0][1].numpy()):raise AssertionError('prefix changed or duplicated')
        fs=[(f'C{i%10}?{i//10%9+1}a{i//90%10}d{i//9%10}.',False) for i in range(128)]
        for B in (32,128):
            if f'{p}/{B}' in r['frames']:continue
            with PrefixDecoder(m,prefix,max_batch=B,grouped=False,**opts) as a,PrefixDecoder(m,prefix,max_batch=B,grouped=True,**opts) as b:
                if a.resolve(fs)!=b.resolve(fs):raise AssertionError('typed command mismatch')
                z=paired(lambda:a.resolve(fs),lambda:b.resolve(fs));z.update(identical=len(fs),cache_hits=a.metrics['cache_hits']+b.metrics['cache_hits'],coalesced=a.metrics['coalesced']+b.metrics['coalesced']);r['frames'][f'{p}/{B}']=z;print('frames',p,B,round(z['paired_speedup'],3),flush=True);save()
    with PrefixDecoder(m,max_batch=64,grouped=False) as a,PrefixDecoder(m,max_batch=64,grouped=True) as b:
        for name,g in load_manifest()['sets'].items():
            if name in r['history']:continue
            kw=dict(slots=64,faults=g.get('faults'),overrides=g.get('overrides'),max_ticks=max(10000,sum(32*(len(t[1])+1) for t in g['tasks'])))
            x,mx=run(m,g['tasks'],decoder=a,**kw);y,my=run(m,g['tasks'],decoder=b,**kw)
            if x!=y or mx['ticks']!=my['ticks']:raise AssertionError('historical mismatch '+name)
            z=score(y,g,g.get('overrides'));r['history'][name]=dict(tasks=len(y),exact=z['exact'],ticks=my['ticks']);print('history',name,len(y),z['exact'],flush=True);save()
            if z['exact']!=len(y):raise AssertionError('oracle mismatch')
    r['complete']=True;save()
if __name__=='__main__':main()
