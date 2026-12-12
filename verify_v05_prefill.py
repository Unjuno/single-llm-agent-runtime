"""Post-hoc evaluation correction and paired runtime prefill ablation.
The initial evaluation exhausted a global tick cap in the serial comparator.
No checkpoint, task, tool, or expected result is changed here.
"""
import json, time, random, statistics, platform
import torch
from agent_lab import Model, Prefix, cache_digest
from tune_n import ROOT, PREFIX
from runtime_v05 import run, DynamicArena
from frame_prefill import PrefillArena
from eval_v05 import load_manifest, score, sha, trace_oracle

def key(r):return r['trace'],r['status'],r['final'],r['failure']

def run_group(m,g,slots,fast,check=False):
    # Conservative upper bound for all serial execution: per completed cursor, at
    # most 3 attempts * (4 message tokens + 3 wait ticks + 2 error tokens + slack).
    budget=max(10000,sum(32*(len(t[1])+1) for t in g['tasks']))
    st=time.perf_counter();rows,met=run(m,g['tasks'],slots=slots,typed=True,faults=g.get('faults'),check=check,fast_prefill=fast,max_ticks=budget);elapsed=time.perf_counter()-st
    return dict(score(rows,g),runtime=met,seconds=elapsed,max_ticks=budget)

def prefill_numeric(m):
    rng=random.Random(1241);lo,kv=m.full(PREFIX);p=Prefix(PREFIX,kv,lo);ar=PrefillArena(m,p,16,16);states=[ar.spawn(str(i)) for i in range(16)];count=0;mx=0.;kv_err=0.;decode_err=0.
    for k in range(8):
        # Noncontiguous active slots, random ragged lengths, including capacity boundary.
        ix=rng.sample(range(16),rng.randrange(2,15));bs=[states[i] for i in ix];old={i:(tuple(s.ids),cache_digest(ar.branch_cache(s)),s.logits.clone()) for i,s in enumerate(states) if i not in ix}
        seqs=[[rng.randrange(3,m.V) for _ in range(1+(k+i)%16)] for i in ix]
        for s in bs:ar.reset(s)
        ar.prefill(bs,seqs)
        for s,ids in zip(bs,seqs):
            ref,refkv=m.full(PREFIX+tuple(ids));mx=max(mx,(ref-s.logits).abs().max().item());torch.testing.assert_close(ref,s.logits,atol=3e-4,rtol=2e-5)
            for (a,b),(c,d) in zip(ar.branch_cache(s),refkv):
                c=c[len(PREFIX):];d=d[len(PREFIX):];kv_err=max(kv_err,(a-c).abs().max().item(),(b-d).abs().max().item());torch.testing.assert_close(a,c,atol=3e-4,rtol=2e-5);torch.testing.assert_close(b,d,atol=3e-4,rtol=2e-5)
            count+=1
        for i,(ids,h,l) in old.items():s=states[i];assert tuple(s.ids)==ids and cache_digest(ar.branch_cache(s))==h and torch.equal(s.logits,l)
        ds=[s for s in bs if len(s.ids)<16];ts=[rng.randrange(3,m.V) for s in ds]
        if ds:
            ar.step(ds,ts)
            for s in ds:
                ref,_=m.full(PREFIX+tuple(s.ids));decode_err=max(decode_err,(ref-s.logits).abs().max().item());torch.testing.assert_close(ref,s.logits,atol=3e-4,rtol=2e-5)
    for s in states:ar.release(s)
    return dict(random_ragged_frames=count,max_prefill_logit_error=mx,max_kv_error=kv_err,max_next_token_logit_error=decode_err,all_slots_released=True)

def main():
    torch.set_num_threads(2);tr=json.loads((ROOT/'v05_training.json').read_text());m=Model(ROOT/'stories260K-v05.bin',tr['checkpoint_sha256']);base=Model(ROOT/'stories260K-n.bin',tr['parent_sha256']);sets=load_manifest()['sets'];initial=json.loads((ROOT/'v05_eval.json').read_text());assert initial['complete'];start=time.monotonic();report=dict(checkpoint_sha256=tr['checkpoint_sha256'],manifest_sha256=sha(ROOT/'v05_manifest.json'),initial_eval_sha256=sha(ROOT/'v05_eval.json'),cpu=next((l.split(':',1)[1].strip() for l in open('/proc/cpuinfo') if l.startswith('model name')),'unknown'),torch=torch.__version__,threads=2,dtype='FP32',concurrency={},long_ablation={},benchmarks={},notes='Corrected global scheduler tick budget; unchanged data and weights. Timing includes model prefill, scheduler, local tools, and event trace; excludes model load, JSON scoring; CPU clock not fixed.')
    def save():report['elapsed_seconds']=time.monotonic()-start;(ROOT/'v05_followup.json').write_text(json.dumps(report,indent=2))
    report['prefill_numeric']=prefill_numeric(m);save();print('numeric',report['prefill_numeric'],flush=True)
    # Same tasks as initial evaluation, complete serial comparator with fast prefill.
    g=sets['dynamic512'];ref=run_group(m,g,1,True);report['concurrency']['serial']=ref;save();print('serial corrected',ref['exact'],ref['n'],ref['seconds'],flush=True)
    for n in [7,32,256]:
        r=run_group(m,g,n,True);r['identical_to_serial']=sum(key(a)==key(b) for a,b in zip(ref['rows'],r['rows']));old=initial['concurrency'][str(n)];r['identical_to_original_prefill']=sum(key(a)==key(b) for a,b in zip(old['rows'],r['rows']));report['concurrency'][str(n)]=r;save();print('slots',n,r['exact'],r['identical_to_serial'],r['identical_to_original_prefill'],r['runtime']['slot_reuses'],round(r['seconds'],2),flush=True)
    rev={'tasks':list(reversed(g['tasks'])),'faults':list(reversed(g['faults']))};r=run_group(m,rev,32,True);r['identical_to_serial']=sum(key(a)==key(b) for a,b in zip(ref['rows'],reversed(r['rows'])));report['concurrency']['reverse32']=r;save();print('reverse',r['identical_to_serial'],flush=True)
    # Paired long-task comparison; do not compare accuracy across different old/new manifests.
    for name in ['long32','long128','long256']:
        r=run_group(base,sets[name],64,True);new=run_group(m,sets[name],64,True);new['identical_to_original_prefill']=sum(key(a)==key(b) for a,b in zip(initial['groups'][name]['rows'],new['rows']));report['long_ablation'][name]={'v04':r,'v05':new};save();print('paired',name,r['exact'],new['exact'],r['n'],'prefill equal',new['identical_to_original_prefill'],flush=True)
    # Alternating benchmark order. Identical inputs, outputs, slots, weights, 3 trials + warmup per mode.
    small={k:v[:128] for k,v in g.items()};warm={k:v[:16] for k,v in small.items()}
    for slots in [8,32,128]:
        for fast in [False,True]:run_group(m,warm,min(slots,16),fast)
        samples={'tokenwise':[],'batched':[]};met={};canonical=None
        for trial in range(3):
            for fast in ([False,True] if trial%2==0 else [True,False]):
                r=run_group(m,small,slots,fast);k='batched' if fast else 'tokenwise';samples[k].append(r['seconds']);met[k]=r['runtime'];keys=[key(x) for x in r['rows']]
                if canonical is None:canonical=keys
                else:assert keys==canonical
        med={k:statistics.median(v) for k,v in samples.items()};report['benchmarks'][str(slots)]={'samples_seconds':samples,'median_seconds':med,'speedup':med['tokenwise']/med['batched'],'tasks':128,'trials':3,'metrics':met,'all_traces_identical':True};save();print('bench',slots,med,report['benchmarks'][str(slots)]['speedup'],flush=True)
    report['complete']=True;save();print('DONE',round(report['elapsed_seconds'],2),flush=True)
if __name__=='__main__':main()
