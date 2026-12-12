"""Follow-up, post-hoc frame reset experiment on new holdout tasks.
Uses same frozen checkpoint and shared prefix; no learned parameters modified.
C protocol: explicit current observation and current instruction, no previous private KV.
Only local pure arithmetic tools. Resource limits remain finite.
"""
from eval_n import independent, compact
from tune_n import *

SEED=681045
CAPACITY=16

def main():
    torch.set_num_threads(2);start=time.monotonic()
    tr=json.loads((ROOT/'n_training.json').read_text());old=json.loads((ROOT/'n_eval_manifest.json').read_text());m=Model(ROOT/'stories260K-n.bin',tr['checkpoint_sha256'])
    seen=set(tr['train_task_hashes'])|{sig((x[0],tuple(x[1]))) for xs in old['sets'].values() for x in xs}
    rng=random.Random(SEED);sets={}
    def collect(name,n,num,cond=False,novel=False):
        ts=[]
        while len(ts)<num:
            t=task(rng,n,'test',cond,novel);h=sig(t)
            if h not in seen:seen.add(h);ts.append(t)
        sets[name]=ts
    for n,num in [(32,64),(128,64),(256,16)]:
        collect(f'plain_{n}',n,num,False,True)
        collect(f'conditional_{n}',n,num,True,True)
    # Dedicated comparison boundary: every value/threshold pair, independent held-out task per pair.
    boundary=[]
    for v in range(10):
        for th in range(1,10):
            for _ in range(4):
                while True:
                    a,b=rng.sample(OPLIST,2);t=(v,('?'+str(th)+a+str(rng.randrange(10))+b+str(rng.randrange(10)),));h=sig(t)
                    if partition(t) in (1,2) and h not in seen:seen.add(h);boundary.append(t);break
    sets['boundary']=boundary
    # Mixed-length load test, unique tasks, independent of both manifests.
    mixed=[]
    for i in range(256):
        while True:
            n=1+i%8;t=task(rng,n,'test',i%3==0,False);h=sig(t)
            if h not in seen:seen.add(h);mixed.append(t);break
    sets['mixed256']=mixed
    manifest={'seed':SEED,'checkpoint_sha256':tr['checkpoint_sha256'],'prior_manifest_sha256':hashlib.sha256((ROOT/'n_eval_manifest.json').read_bytes()).hexdigest(),'capacity':CAPACITY,'max_calls':256,'max_ticks':4000,'sets':sets,'train_and_prior_test_overlap':0,'decision_rule':'64 task groups PASS iff exact>=0.95 and Wilson95 lower>=0.90; 16 task groups stress-only; boundary stratified descriptive; mixed batch requires identical traces to serial.'}
    (ROOT/'n_frame_manifest.json').write_text(json.dumps(manifest,indent=2))
    report={'checkpoint_sha256':tr['checkpoint_sha256'],'manifest_sha256':hashlib.sha256((ROOT/'n_frame_manifest.json').read_bytes()).hexdigest(),'capacity':CAPACITY,'threads':2,'torch':torch.__version__,'dtype':'FP32','cpu':'Intel Xeon Platinum 8573C','groups':{},'concurrency':{}}
    def save():
        report['elapsed_seconds']=time.monotonic()-start;(ROOT/'n_frame_eval.json').write_text(json.dumps(report,indent=2))
    def run(ts,batch=64,check=False):
        rows=[];metrics=Counter();err=0.
        for j in range(0,len(ts),batch):
            rr,mm=run_batch(m,ts[j:j+batch],'C',rollover=1,max_calls=256,check=check,capacity=CAPACITY,max_ticks=4000);rows.extend(rr);err=max(err,mm.pop('max_logit_error'));metrics.update(mm)
        for t,row in zip(ts,rows):
            a,b,c=independent(t);assert (a,b,c)==(row['expected_calls'],row['expected_observations'],row['expected_final']);assert row['success']==(row['status']=='DONE' and row['calls']==a and row['observations']==b and row['final']==c)
            if row['success']:assert row['rollovers']==len(a)
        return dict(aggregate(rows),rows=rows,runtime=dict(metrics,max_logit_error=err))
    # Run short diagnostic first, then long sequences, then 256-state comparison.
    b=run(boundary);cats={}
    for cat,fn in [('lt',lambda v,t:v<t),('eq',lambda v,t:v==t),('gt',lambda v,t:v>t)]:
        cats[cat]=aggregate([r for r in b['rows'] if fn(r['task'][0],int(r['task'][1][0][1]))])
    b['strata']=cats;report['groups']['boundary']=b;save();print('boundary',b['exact'],b['n'],[(k,v['exact'],v['n']) for k,v in cats.items()],flush=True)
    for name,ts in sets.items():
        if name in ('boundary','mixed256'):continue
        r=run(ts);report['groups'][name]=r;save();print(name,r['exact'],r['n'],r['failures'],flush=True)
    ref=run(mixed,batch=1);report['concurrency']['serial']=ref;save();print('serial256',ref['exact'],ref['n'],flush=True)
    def key(r):return r['calls'],r['observations'],r['final'],r['status']
    for label,ts in [('batch256',mixed),('reverse256',list(reversed(mixed)))]:
        r=run(ts,batch=256);rr=r['rows'] if label=='batch256' else list(reversed(r['rows']));eq=sum(key(a)==key(b) for a,b in zip(ref['rows'],rr));report['concurrency'][label]={'result':r,'identical_to_serial':eq,'n':256};save();print(label,r['exact'],eq,flush=True)
    check=run(mixed[:8],batch=8,check=True);report['numeric']=check;report['private_reserved_bytes_256']=2*m.L*256*m.K*CAPACITY*m.D*4;report['shared_prefix_bytes']=2*m.L*len(PREFIX)*m.K*m.D*4;report['complete']=True;save();print('DONE',round(report['elapsed_seconds'],1),flush=True)
if __name__=='__main__':main()
