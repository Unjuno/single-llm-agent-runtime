"""Fresh manifests, independent trace oracle, fixed held-out frame partition.
The experiment is a synthetic local arithmetic protocol, not general tool use.
"""
import argparse, hashlib, json, random, time, platform, math
from collections import Counter
from pathlib import Path
import torch
from tune_n import ROOT, OPS, OPLIST, task, sig, partition, aggregate, choose
from tune_v05 import bucket
from runtime_v05 import run, frame, error_frame, DynamicArena, Prefix, PREFIX, encode
from eval_n import independent
from agent_lab import Model, cache_digest
SEED=25121005

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def trace_oracle(t,faults=None,over=None,max_retries=2):
    calls,values,final=independent(t,over);trace=[];faults=faults or {}
    for j,(c,v) in enumerate(zip(calls,values)):
        fault=faults.get(j,0)
        if fault=='permanent':return trace+[{'event':'call','command':c},{'event':'error','kind':'permanent'},{'event':'abort'}],'ABORT',None,None
        for a in range(fault):
            trace.extend([{'event':'call','command':c},{'event':'error','kind':'transient'},{'event':'retry'}])
            if a>=max_retries:return trace,'FAIL',None,'retry_budget'
        trace.extend([{'event':'call','command':c},{'event':'result','value':v}])
    return trace+[{'event':'final','value':final}],'DONE',final,None

def build_manifest():
    rng=random.Random(SEED);tr=json.loads((ROOT/'n_training.json').read_text());seen=set(tr['train_task_hashes'])
    for fn in ['n_eval_manifest.json','n_frame_manifest.json']:
        prev=json.loads((ROOT/fn).read_text());seen.update(sig((x[0],tuple(x[1]))) for xs in prev['sets'].values() for x in xs)
    sets={};old_seen=len(seen)
    def accept(t):
        h=sig(t)
        if partition(t) not in (1,2) or h in seen:return False
        seen.add(h);return True
    # Stratified one-frame conditional evaluation; v0.5 SFT never observes these frames.
    ts=[]
    for v in range(10):
        for th in range(1,10):
            for _ in range(12):
                while True:
                    a,b=rng.sample(OPLIST,2);s='?'+str(th)+a+str(rng.randrange(10))+b+str(rng.randrange(10));t=(v,(s,))
                    if bucket(frame(v,s))==0 and accept(t):ts.append(t);break
    sets['boundary']={'tasks':ts}
    # Every conditional instruction in long tasks is a heldout v0.5 frame under the oracle trajectory.
    for length,n in [(32,64),(128,64),(256,32)]:
        ts=[]
        while len(ts)<n:
            start=v=rng.randrange(10);steps=[]
            for j in range(length):
                if rng.random()<.5:
                    while True:
                        a,b=rng.sample(OPLIST,2);s='?'+str(rng.randrange(1,10))+a+str(rng.randrange(10))+b+str(rng.randrange(10))
                        if bucket(frame(v,s))==0:break
                else:s=rng.choice(OPLIST)+str(rng.randrange(10))
                steps.append(s);v=independent((v,(s,)))[2]
            t=(start,tuple(steps))
            if accept(t):ts.append(t)
        sets['long'+str(length)]={'tasks':ts}
    # One or two injected transient errors; explicit permanent failure and exhausted budget.
    for name,fault,n in [('retry_once',1,128),('retry_twice',2,128),('permanent','permanent',128),('budget',3,64)]:
        ts=[];fs=[];used=set()
        while len(ts)<n:
            t=task(rng,rng.randrange(2,9),'test',True,False);calls,_,_=independent(t);j=rng.randrange(len(calls));ef=error_frame(calls[j],'permanent' if fault=='permanent' else 'transient')
            # Distinct error frames if possible; only ~120 holdout frames per kind, so allow repeats for n=128.
            if bucket(ef)!=0 or (len(used)<64 and ef in used):continue
            if accept(t):ts.append(t);fs.append({j:fault});used.add(ef)
        sets[name]={'tasks':ts,'faults':fs,'distinct_error_frames':len(used)}
    # Intervention always changes the expected branch; both conditional frames held out for v0.5 SFT.
    ts=[];ovs=[];idx=[]
    while len(ts)<128:
        t=task(rng,rng.randrange(2,9),'test',True,False);_,vs,_=independent(t);j=next((j for j,s in enumerate(t[1]) if j and s[0]=='?'),None)
        if j is None:continue
        s=t[1][j];th=int(s[1]);v=vs[j-1];v2=th-1 if v>=th else th
        if bucket(frame(v,s))!=0 or bucket(frame(v2,s))!=0:continue
        if accept(t):ts.append(t);ovs.append({j-1:v2});idx.append(j)
    sets['counterfactual']={'tasks':ts,'overrides':ovs,'indices':idx}
    # 512 tasks, varying lifetimes and faults, reuse slots under a bounded concurrency limit.
    ts=[];fs=[]
    while len(ts)<512:
        t=task(rng,rng.randrange(1,9),'test',True,False)
        if not accept(t):continue
        j=rng.randrange(len(t[1]));fault=rng.choice([0,0,0,1,2,'permanent']);ts.append(t);fs.append({j:fault} if fault else {})
    sets['dynamic512']={'tasks':ts,'faults':fs}
    m=dict(seed=SEED,prior_excluded_task_hashes=old_seen,unique_tasks=sum(len(x['tasks']) for x in sets.values()),sets=sets,decision='Task exact trace/status/final/reason, >=95% and Wilson 95% lower >=90% for >=64 tasks; long256 stress-only; serial/batch/reverse identical; no external tools; retries max 2.',heldout='v0.5 new SFT conditional/error input frames bucket==0 excluded; v0.4 training may have seen individual conditional frames, not tasks; plain frames intentionally reused.')
    path=ROOT/'v05_manifest.json';path.write_text(json.dumps(m,indent=2));print('manifest',m['unique_tasks'],sha(path),flush=True)
    return m

def load_manifest():
    m=json.loads((ROOT/'v05_manifest.json').read_text())
    for g in m['sets'].values():
        g['tasks']=[(x[0],tuple(x[1])) for x in g['tasks']]
        for k in ['faults','overrides']:
            if k in g:g[k]=[{int(j):v for j,v in d.items()} for d in g[k]]
    return m

def score(rows,g,over=None):
    fs=g.get('faults',[{}]*len(rows));over=over or [{}]*len(rows);fails=Counter();calls=0;aligned=0;errors=0
    for r,t,f,o in zip(rows,g['tasks'],fs,over):
        expected,status,value,reason=trace_oracle(t,f,o);r['expected']=dict(trace=expected,status=status,final=value,failure=reason);r['exact']=r['trace']==expected and r['status']==status and r['final']==value and r['failure']==reason
        calls+=sum(x['event']=='call' for x in expected);errors+=sum(x['event']=='error' for x in expected)
        actual_calls=[x['command'] for x in r['trace'] if x['event']=='call'];expected_calls=[x['command'] for x in expected if x['event']=='call'];aligned+=sum(a==b for a,b in zip(actual_calls,expected_calls))
        if not r['exact']:fails[r['failure'] or ('wrong_trace' if r['trace']!=expected else 'wrong_status')]+=1
    n=len(rows);k=sum(r['exact'] for r in rows);p=k/n;z=1.95996398454;den=1+z*z/n;lo=(p+z*z/(2*n)-z*math.sqrt(p*(1-p)/n+z*z/(4*n*n)))/den
    return dict(n=n,exact=k,rate=p,wilson95_lower=lo,expected_attempts=calls,aligned_correct_calls=aligned,expected_errors=errors,failures=dict(fails),decision='STRESS' if n<64 else 'PASS' if p>=.95 and lo>=.90 else 'FAIL',rows=rows)

def eval_group(m,g,slots=64,typed=True,over=None,check=False):
    st=time.monotonic();r,met=run(m,g['tasks'],slots=slots,typed=typed,faults=g.get('faults'),overrides=over,check=check);out=score(r,g,over);out.update(runtime=met,seconds=time.monotonic()-st);return out

def dynamic_tests(m):
    lo,kv=m.full(PREFIX);p=Prefix(PREFIX,kv,lo);ar=DynamicArena(m,p,2,16);a=ar.spawn('a');b=ar.spawn('b');ar.step([a,b],encode('CC'));d=cache_digest(ar.branch_cache(b));ar.release(a);c=ar.spawn('c');assert c.slot==a.slot and not c.ids and torch.equal(c.logits,p.logits);assert torch.count_nonzero(ar.k[:,c.slot])==0 and torch.count_nonzero(ar.v[:,c.slot])==0
    checks=0
    for f in [lambda:ar.step([a],[encode('1')[0]]),lambda:ar.branch_cache(a),lambda:ar.release(a),lambda:ar.reset(a),lambda:ar.step([c,c],encode('11'))]:
        try:f()
        except ValueError:checks+=1
        else:raise AssertionError('stale/duplicate handle accepted')
    ar.step([c],encode('C'));assert cache_digest(ar.branch_cache(b))==d;ar.release(c);ar.release(b);assert len(ar.free)==2
    return dict(stale_or_duplicate_rejected=checks,release_zeroed=True,other_slot_unchanged=True,all_slots_released=True)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--manifest-only',action='store_true');ap.add_argument('--threads',type=int,default=2);args=ap.parse_args();torch.set_num_threads(args.threads)
    if args.manifest_only:build_manifest();return
    man=load_manifest();sets=man['sets'];tr=json.loads((ROOT/'v05_training.json').read_text());parent=Model(ROOT/'stories260K-n.bin',tr['parent_sha256']);m=Model(ROOT/'stories260K-v05.bin',tr['checkpoint_sha256']);train=set(tr['training_frame_hashes']);start=time.monotonic();report=dict(manifest_sha256=sha(ROOT/'v05_manifest.json'),checkpoint_sha256=tr['checkpoint_sha256'],parent_sha256=tr['parent_sha256'],threads=args.threads,torch=torch.__version__,dtype='FP32',cpu=platform.processor(),groups={},ablation={},concurrency={},frame_holdout_checks=0)
    def save():
        report['elapsed_seconds']=time.monotonic()-start;(ROOT/'v05_eval.json').write_text(json.dumps(report,indent=2))
    def summary(name,r):print(name,r['exact'],'/',r['n'],'lower',round(r['wilson95_lower'],4),r['failures'],'seconds',round(r['seconds'],1),flush=True)
    # Verify frame-level disjointness under the reference trajectory, not just task hashes.
    for name,g in sets.items():
        for i,t in enumerate(g['tasks']):
            calls,vals,_=independent(t);vs=[t[0]]+vals[:-1]
            if name=='boundary' or name.startswith('long'):
                for v,s in zip(vs,t[1]):
                    if s[0]=='?':f=frame(v,s);assert bucket(f)==0 and hashlib.sha256(f.encode()).hexdigest() not in train;report['frame_holdout_checks']+=1
            if name in ('retry_once','retry_twice','permanent','budget'):
                for j,fault in g['faults'][i].items():
                    f=error_frame(calls[j],'permanent' if fault=='permanent' else 'transient');assert bucket(f)==0 and hashlib.sha256(f.encode()).hexdigest() not in train;report['frame_holdout_checks']+=1
            if name=='counterfactual':
                j=g['indices'][i];s=t[1][j];v=vs[j];v2=g['overrides'][i][j-1]
                for z in [v,v2]:
                    f=frame(z,s);assert bucket(f)==0 and hashlib.sha256(f.encode()).hexdigest() not in train;report['frame_holdout_checks']+=1
    report['slot_unit_tests']=dynamic_tests(m);save()
    for label,model,typed in [('v04_free',parent,False),('v04_typed',parent,True),('v05_free',m,False),('v05_typed',m,True)]:
        r=eval_group(model,sets['boundary'],slots=128,typed=typed);report['ablation'][label]=r;save();summary(label,r)
    for name in ['retry_once','retry_twice','permanent','budget','long32','long128','long256']:
        r=eval_group(m,sets[name],slots=64);report['groups'][name]=r;save();summary(name,r)
    g=sets['counterfactual'];a=eval_group(m,g);b=eval_group(m,g,over=g['overrides']);report['counterfactual']=dict(n=a['n'],natural=a,intervention=b,both_exact=sum(x['exact'] and y['exact'] for x,y in zip(a['rows'],b['rows'])))
    save();summary('counterfactual natural',a);summary('counterfactual changed',b);print('joint',report['counterfactual']['both_exact'],flush=True)
    g=sets['dynamic512'];serial=eval_group(m,g,slots=1);report['concurrency']['serial']=serial;save();summary('dynamic serial',serial)
    def key(r):return r['trace'],r['status'],r['final'],r['failure']
    for n in [7,32,256]:
        r=eval_group(m,g,slots=n);r['identical_to_serial']=sum(key(x)==key(y) for x,y in zip(serial['rows'],r['rows']));report['concurrency'][str(n)]=r;save();summary('dynamic '+str(n),r);print('reuse',r['runtime']['slot_reuses'],'same',r['identical_to_serial'],flush=True)
    rev={'tasks':list(reversed(g['tasks'])),'faults':list(reversed(g['faults']))};r=eval_group(m,rev,slots=32);r['identical_to_serial']=sum(key(x)==key(y) for x,y in zip(serial['rows'],reversed(r['rows'])));report['concurrency']['reverse32']=r;save();print('reverse',r['identical_to_serial'],flush=True)
    subset={k:v[:12] for k,v in g.items()};r=eval_group(m,subset,slots=4,check=True);report['numeric']=r;report['complete']=True;save();print('DONE',report['elapsed_seconds'],flush=True)
if __name__=='__main__':main()
