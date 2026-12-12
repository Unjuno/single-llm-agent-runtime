"""Matched-token decode benchmark: v0.2 dynamic KV vs v0.3 static arena.
No timing of prefill, allocation, tools, SFT, or validation. CPU only.
"""
import argparse,json,platform,random,statistics,time
from pathlib import Path
import torch
from agent_lab import Model,Prefix,Agent,cache_digest
from optimized_decode import Arena
ROOT=Path(__file__).resolve().parent

def cpu_model():
    return next((line.split(':',1)[1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines() if line.startswith('model name')),platform.processor())

def trial_stats(values,n):
    return {'seconds':values,'median_seconds':statistics.median(values),'min_seconds':min(values),'max_seconds':max(values),'tokens_per_second_median':n/statistics.median(values)}

@torch.inference_mode()
def bench(m,P,B,S,steps,repeats,seed=3):
    rng=random.Random(seed+P+B);ids=tuple([1]+[rng.randrange(3,m.V) for _ in range(P-1)]);lo,pc=m.full(ids);p=Prefix(ids,pc,lo);pd=cache_digest(pc)
    # Same initial private lengths and exact same future token schedule in both implementations.
    suffixes=[[rng.randrange(3,m.V) for _ in range(S-i%5)] for i in range(B)]
    initial=[]
    for suffix in suffixes:
        logits,kv=m.full(ids+tuple(suffix));initial.append((logits,[(k[P:].clone(),v[P:].clone()) for k,v in kv]))
    schedule=[([i for i in range(B) if B==1 or (i+t)%7!=0],[rng.randrange(3,m.V) for i in range(B) if B==1 or (i+t)%7!=0]) for t in range(steps)]
    n=sum(len(i) for i,t in schedule);capacity=S+steps
    def make(which):
        if which=='v02':
            bs=[Agent(str(i),p,[(k.clone(),v.clone()) for k,v in kv],ids=list(suffixes[i]),logits=logits.clone()) for i,(logits,kv) in enumerate(initial)]
            return m.step,bs,None
        a=Arena(m,p,B,capacity,pack_prefix=(which=='packed'));bs=[a.spawn(str(i)) for i in range(B)]
        for i,(logits,kv) in enumerate(initial):
            b=bs[i];b.ids=list(suffixes[i]);b.logits=logits.clone();l=len(b.ids)
            for j,(k,v) in enumerate(kv):a.k[j,i,:,:l,:]=k.permute(1,0,2);a.v[j,i,:,:l,:]=v.permute(1,0,2)
        return a.step,bs,a
    step0,b0,_=make('v02');step1,b1,a=make('v03');err=0.;checks=0;isolation=0;argmax_matches=0
    for ix,ts in schedule:
        outside=[(i,cache_digest(a.branch_cache(b1[i])),tuple(b1[i].ids),b1[i].logits.clone()) for i in range(B) if i not in ix]
        z0=step0([b0[i] for i in ix],ts);z1=step1([b1[i] for i in ix],ts)
        torch.testing.assert_close(z0,z1,atol=2e-4,rtol=1e-5);err=max(err,(z0-z1).abs().max().item());checks+=len(ix);argmax_matches+=int((z0.argmax(-1)==z1.argmax(-1)).sum())
        for i,d,seq,l in outside:
            assert d==cache_digest(a.branch_cache(b1[i])) and seq==tuple(b1[i].ids) and torch.equal(l,b1[i].logits);isolation+=1
        assert pd==cache_digest(pc)
    # Independent full recomputation for each final branch.
    for b in b1:
        ref,_=m.full(p.ids+tuple(b.ids));torch.testing.assert_close(b.logits,ref,atol=2e-4,rtol=1e-5);err=max(err,(b.logits-ref).abs().max().item())
    times={'v02':[],'v03':[],'packed':[]}
    for r in range(repeats+1):
        order=['v02','v03','packed'];order=order[r%3:]+order[:r%3]
        for which in order:
            step,bs,_=make(which);t0=time.perf_counter()
            for ix,ts in schedule:step([bs[i] for i in ix],ts)
            elapsed=time.perf_counter()-t0
            if r:times[which].append(elapsed)
    old=trial_stats(times['v02'],n);new=trial_stats(times['v03'],n);packed=trial_stats(times['packed'],n)
    base_bytes=sum(2*m.L*m.K*m.D*len(b.ids)*4 for b in b0)
    return {'prefix_tokens':P,'batch_slots':B,'initial_private_max':S,'steps':steps,'tokens_per_trial':n,'v02':old,'v03':new,'v03_packed':packed,'packed_speedup':old['median_seconds']/packed['median_seconds'],'speedup':old['median_seconds']/new['median_seconds'],'max_logit_error':err,'comparisons':checks,'argmax_matches':argmax_matches,'isolation_checks':isolation,'v02_live_private_bytes_end':base_bytes,'v03_reserved_private_bytes':a.private_reserved_bytes(),'v03_extra_prefix_bytes':a.prefix_extra_bytes(),'packed_extra_prefix_bytes':2*m.L*m.K*m.D*P*4}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--threads',type=int,default=1);ap.add_argument('--repeats',type=int,default=7);args=ap.parse_args()
    torch.set_num_threads(args.threads);torch.manual_seed(3);torch.use_deterministic_algorithms(True);m=Model()
    results=[]
    for P in (16,128,384):
        for B in (1,8,32):
            r=bench(m,P,B,24,12,args.repeats);results.append(r);print(P,B,round(r['speedup'],3),r['max_logit_error'],flush=True)
    (ROOT/'decode_benchmark.json').write_text(json.dumps({'environment':{'cpu':cpu_model(),'threads':args.threads,'torch':torch.__version__,'python':platform.python_version(),'dtype':'FP32','clock':'not fixed or measured','device':'CPU'},'repeats':args.repeats,'warmup':1,'conditions':'Same teacher-forced token schedule with staggered active branches, rotating order across three variants; packed-prefix timings are exploratory (v0.3 view variant has full correctness checks); no prefill or allocator init in timed region. CPU kernel times only; no memory-bandwidth measurement. Model: original Stories260K.','results':results},indent=2))
if __name__=='__main__':main()
