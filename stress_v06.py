"""Stress logical concurrency independently of native microbatch allocation."""
import hashlib,json,random,time
import torch
from agent_lab import Model
from tune_n import ROOT,OPLIST
from native_v06 import NativeDecoder
from runtime_v06 import run
from eval_v05 import trace_oracle
from benchmark_v06 import key

def main():
    torch.set_num_threads(1);sha=json.loads((ROOT/'v05_training.json').read_text())['checkpoint_sha256'];m=Model(ROOT/'stories260K-v05.bin',sha);rng=random.Random(871923);ts=[];fs=[];ovs=[]
    for i in range(1024):
        steps=[]
        for j in range(1+i%16):
            if rng.random()<.4:
                a,b=rng.sample(OPLIST,2);steps.append('?'+str(rng.randrange(1,10))+a+str(rng.randrange(10))+b+str(rng.randrange(10)))
            else:steps.append(rng.choice(OPLIST)+str(rng.randrange(10)))
        ts.append((rng.randrange(10),tuple(steps)));fault=rng.choice([0,0,0,1,2,3,'permanent']);fs.append({rng.randrange(len(steps)):fault} if fault else {});ovs.append({rng.randrange(len(steps)):rng.randrange(10)} if i%7==0 else {})
    expected=[trace_oracle(t,f,o) for t,f,o in zip(ts,fs,ovs)];canonical=None;report={'seed':871923,'tasks':len(ts),'fixture_sha256':hashlib.sha256(json.dumps([ts,fs,ovs],sort_keys=True).encode()).hexdigest(),'conditions':{},'note':'Fresh synthetic stress fixture, not a training-data-disjoint test. Different concurrency caps change logical finish time; all command traces must match.'}
    for slots,batch,reverse in [(1024,16,False),(1024,64,False),(1024,256,False),(32,16,True),(1,1,False)]:
        t,f,o=(list(reversed(x)) for x in (ts,fs,ovs)) if reverse else (ts,fs,ovs);start=time.perf_counter();d=NativeDecoder(m,max_batch=batch,blas='torch-mkl');rows,met=run(m,t,slots=slots,faults=f,overrides=o,decoder=d,max_ticks=200000);elapsed=time.perf_counter()-start
        if reverse:rows=list(reversed(rows))
        keys=[key(x) for x in rows];correct=sum((x['trace'],x['status'],x['final'],x['failure'])==v for x,v in zip(rows,expected))
        if canonical is None:canonical=keys
        else:assert canonical==keys
        report['conditions'][f'{slots}/{batch}/{reverse}']={'logical_slots':slots,'microbatch':batch,'reverse':reverse,'elapsed_seconds_single_trial':elapsed,'oracle_exact':correct,'identical':len(rows),'metrics':met,'trace_sha256':hashlib.sha256(json.dumps(keys,sort_keys=True).encode()).hexdigest()};print(slots,batch,reverse,correct,round(elapsed,3),met['reserved_private_bytes'],flush=True)
    report['complete']=True;(ROOT/'stress_v06_results.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':main()
