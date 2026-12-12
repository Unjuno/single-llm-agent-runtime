"""Frozen evaluation protocol, held-out task hashes, counterfactual branch pairs.
All execution is offline and bounded. JSON includes individual trajectories and failures.
"""
from tune_n import *
import sys

def independent(t,over=None):
    val,steps=t;calls=[];values=[]
    for i,s in enumerate(steps):
        if s.startswith('?'):
            threshold=int(s[1]);offset=2 if val>=threshold else 4;op=s[offset];arg=int(s[offset+1])
        else:op=s[0];arg=int(s[1])
        calls.append(f'{op}{val}{arg}')
        # Independent implementation; no calls to training/runtime oracle.
        if op=='a':result=(val+arg)%10
        elif op=='b':result=val if val>=arg else arg
        elif op=='c':result=val if val<=arg else arg
        elif op=='d':result=max(val-arg,arg-val)
        elif op=='e':result=(val*arg)%10
        elif op=='g':result=1 if val==arg else 0
        else:raise ValueError(op)
        val=(over or {}).get(i,result);values.append(val)
    return calls,values,val

def compact(r):return {k:v for k,v in r.items() if k not in ('rows','runtime')}
def build_manifest():
    rng=random.Random(482097);sets={}
    for n in [0,1,2,4,8,9,12,16,24,32]:sets[f'plain_{n}']=unique(rng,n,64)
    for n in [1,4,8,12,16]:sets[f'conditional_{n}']=unique(rng,n,64,cond=True)
    for n in [2,4,8]:sets[f'novel_transition_{n}']=unique(rng,n,64,novel=True)
    for n in [48,64,128]:sets[f'long_{n}']=unique(rng,n,16,novel=True)
    for n in [48,64,128]:sets[f'long_conditional_{n}']=unique(rng,n,16,cond=True,novel=True)
    pair=[];over=[];change_index=[];seen={t for ts in sets.values() for t in ts}
    while len(pair)<100:
        t=task(rng,4 if len(pair)<50 else 8,'test',True,False)
        if t in seen:continue
        j=next((i for i,s in enumerate(t[1]) if i>0 and s[0]=='?'),None)
        if j is None:continue
        _,v,_=independent(t);th=int(t[1][j][1]);override={j-1:th-1 if v[j-1]>=th else th}
        a,_,_=independent(t);b,_,_=independent(t,override)
        assert a[j][0]!=b[j][0]
        seen.add(t);pair.append(t);over.append(override);change_index.append(j)
    sets['counterfactual']=pair
    return sets,over,change_index

def main():
    torch.set_num_threads(2);start=time.monotonic();tr=json.loads((ROOT/'n_training.json').read_text());m=Model(ROOT/'stories260K-n.bin',tr['checkpoint_sha256']);train=set(tr['train_task_hashes']);sets,over,idx=build_manifest()
    assert sum(map(len,sets.values())) == len({t for ts in sets.values() for t in ts})
    for name,ts in sets.items():
        assert len(set(ts))==len(ts)
        assert not (set(map(sig,ts))&train),name
        for t in ts:assert oracle(t)==independent(t)
    # Check all 600 registered numeric input combinations using independent implementation.
    for op in OPLIST:
        for a in range(10):
            for b in range(10):assert tool(op+str(a)+str(b))==independent((a,(op+str(b),)))[2]
    manifest={'seed':482097,'sets':sets,'counterfactual_overrides':over,'counterfactual_change_indices':idx,'acceptance':'exact trace rate >= .95 and Wilson 95% lower >= .90 on a predeclared group; n=0 is descriptive only.','train_test_hash_overlap':0,'unique_test_tasks':sum(map(len,sets.values())),'registry_checks':600,'held_transition_scope':'adjacent unconditional op labels in plan only; conditional execution may contain the same op pairs'}
    (ROOT/'n_eval_manifest.json').write_text(json.dumps(manifest,indent=2))
    report={'checkpoint_sha256':tr['checkpoint_sha256'],'manifest_sha256':hashlib.sha256((ROOT/'n_eval_manifest.json').read_bytes()).hexdigest(),'threads':2,'dtype':'FP32','torch':torch.__version__,'cpu':platform.processor(),'groups':{},'counterfactual':{},'concurrency':{},'acceptance':manifest['acceptance']}
    def save():
        report['elapsed_seconds']=time.monotonic()-start;(ROOT/'n_eval.json').write_text(json.dumps(report,indent=2))
    def scored(model,ts,mode,overrides=None,window=False,batch=64,check=False):
        r=evaluate(model,ts,mode,overrides,window,batch,check)
        for i,row in enumerate(r['rows']):
            a,b,c=independent(ts[i],None if overrides is None else overrides[i]);assert (a,b,c)==(row['expected_calls'],row['expected_observations'],row['expected_final'])
            assert row['success']==(row['status']=='DONE' and row['calls']==a and row['observations']==b and row['final']==c)
        return r
    # Baseline: the previous checkpoint, zero-shot on the new protocol, not a tuned baseline.
    prev=Model(ROOT/'stories260K-control.bin',tr['parent_sha256']);report['baseline']={mode:scored(prev,sets['plain_1'],mode) for mode in ['P','C']};save();print('baseline',[(k,v['exact'],v['n']) for k,v in report['baseline'].items()],flush=True)
    for name,ts in sets.items():
        if name=='counterfactual' or name.startswith('long_'):continue
        report['groups'][name]={}
        for mode in ('P','C'):
            r=scored(m,ts,mode);report['groups'][name][mode]=r;save();print(name,mode,r['exact'],r['n'],r['failures'],flush=True)
    for name,ts in sets.items():
        if not name.startswith('long_'):continue
        r=scored(m,ts,'C',window=64,batch=16);report['groups'][name]={'C_window64':r};save();print(name,'C_window64',r['exact'],r['n'],r['failures'],'rollovers',r['rollovers'],flush=True)
    for name in ('plain_16','plain_24','plain_32','conditional_12','conditional_16'):
        r=scored(m,sets[name],'C',window=64);report['groups'][name]['C_window64']=r;save();print(name,'C_window64',r['exact'],r['n'],r['failures'],flush=True)
    for mode in ('P','C'):
        a=scored(m,sets['counterfactual'],mode);b=scored(m,sets['counterfactual'],mode,overrides=over)
        changed=sum(len(x['calls'])>j and len(y['calls'])>j and x['calls'][j][0]!=y['calls'][j][0] for x,y,j in zip(a['rows'],b['rows'],idx));joint=sum(x['success'] and y['success'] for x,y in zip(a['rows'],b['rows']))
        report['counterfactual'][mode]={'natural':a,'intervention':b,'joint_exact':joint,'tool_choice_changed':changed,'n':len(over)};save();print('counterfactual',mode,a['exact'],b['exact'],'joint',joint,'changed',changed,flush=True)
    # Mixed lengths, identical tasks evaluated at different batch sizes and with reversed ordering.
    names=['plain_0','plain_1','novel_transition_2','conditional_4','plain_8','conditional_12','plain_16','plain_24'];tasks=[sets[names[i%8]][(i//8)%2 if i%8==0 else i] for i in range(64)]
    # n=0 only has two unique tasks: repeated here deliberately for load/isolation test.
    solo=scored(m,tasks,'C',batch=1);report['concurrency']['single']=solo;save();print('concurrency single',solo['exact'],flush=True)
    for count in (3,8,32,64):
        rs=scored(m,tasks[:count],'C',batch=count);eq=sum((a['calls'],a['observations'],a['final'],a['status'])==(b['calls'],b['observations'],b['final'],b['status']) for a,b in zip(solo['rows'],rs['rows']));report['concurrency'][str(count)]={'result':rs,'identical_to_serial':eq,'n':count};save();print('concurrency',count,'exact',rs['exact'],'same',eq,flush=True)
    rev=scored(m,list(reversed(tasks)),'C',batch=64);eq=sum((a['calls'],a['observations'],a['final'],a['status'])==(b['calls'],b['observations'],b['final'],b['status']) for a,b in zip(solo['rows'],reversed(rev['rows'])));report['concurrency']['reverse64']={'result':rev,'identical_to_serial':eq,'n':64};save();print('reverse',eq,flush=True)
    checks=scored(m,[sets['plain_0'][0],sets['plain_2'][0],sets['conditional_4'][0],sets['plain_8'][0]],'C',batch=4,check=True);report['runtime_numerical']=checks;save();print('numerical',checks['runtime'],flush=True)
    report['complete']=True;save();print('DONE',round(report['elapsed_seconds'],1),flush=True)
if __name__=='__main__':main()
