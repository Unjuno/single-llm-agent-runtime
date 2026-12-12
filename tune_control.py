"""Learn final vs local arithmetic call, including two successive calls."""
import argparse,json,platform,random,re,time
from pathlib import Path
import torch
import torch.nn.functional as F
import sentencepiece as spm
from agent_lab import Model,Prefix,cache_digest,verify,TOK_SHA
from tune_tools import Trainable,pack,CONTEXT,obs,tool_value,parse_call
from optimized_decode import Arena
ROOT=Path(__file__).resolve().parent

def text(t):
    if t[0]=='direct':return f'{t[1]} {t[2]}.'
    _,op,a,b,*rest=t
    p=f'{"Sum" if op=="add" else "Bigger"} {a} {b}'
    if rest:p+=f' then {"sum" if rest[0]=="add" else "bigger"} {rest[1]}'
    return p+'.'

def split():
    groups=[([],[]) for _ in range(3)]
    for i,verb in enumerate(('Say','Tell')):
        for a in range(10):groups[0][(a+i)%2==0].append(('direct',verb,a))
    for op in ('add','max'):
        for a in range(10):
            for b in range(10):groups[1][(a+3*b)%5==0].append(('one',op,a,b))
        for op2 in ('add','max'):
            for a in range(5):
                for b in range(5):
                    for c in range(5):groups[2][(a+2*b+3*c)%5==0].append(('two',op,a,b,op2,c))
    return groups

def expected(t,overrides=None):
    if t[0]=='direct':return [],t[2]
    _,op,a,b,*rest=t;calls=[(op,a,b)];vals=iter(overrides) if overrides is not None else None
    v=next(vals) if vals is not None else tool_value(*calls[-1])
    if rest:calls.append((rest[0],v,rest[1]));v=next(vals) if vals is not None else tool_value(*calls[-1])
    return calls,v

def make_example(tok,t,rng):
    overrides=None
    if t[0]!='direct' and rng.random()<.35:overrides=[rng.randrange(20)] if t[0]=='one' else [rng.randrange(10),rng.randrange(20)]
    calls,final=expected(t,overrides);ids=[];targets=[]
    def append(tokens,learn=False):ids.extend(tokens);targets.extend(tokens if learn else [-100]*len(tokens))
    append([tok.bos_id()]+tok.encode(CONTEXT)+tok.encode(text(t)))
    for i,call in enumerate(calls):
        append(tok.encode(' '.join(map(str,call)))+[tok.eos_id()],True)
        append(tok.encode(obs(overrides[i] if overrides is not None else tool_value(*call))))
    append(tok.encode(f'final {final}')+[tok.eos_id()],True)
    assert tok.unk_id() not in ids
    return ids[:-1],targets[1:]

@torch.inference_mode()
def run_batch(m,tok,tasks,overrides=None,check=False):
    pids=tuple([tok.bos_id()]+tok.encode(CONTEXT));lo,cache=m.full(pids);p=Prefix(pids,cache,lo);digest=cache_digest(cache)
    arena=Arena(m,p,len(tasks),min(160,m.maxlen-len(pids)));branches=[arena.spawn(str(i)) for i in range(len(tasks))]
    rows=[{'task':list(t),'prompt':text(t),'status':'READY','message':[],'calls':[],'observations':[],'final':None} for t in tasks]
    comparisons=0;maxerr=0.;isolation=0;overlap=0;events=[]
    def step(indices,ids):
        nonlocal comparisons,maxerr,isolation
        if not indices:return
        others=[(i,tuple(b.ids),cache_digest(arena.branch_cache(b)),b.logits.clone()) for i,b in enumerate(branches) if i not in indices] if check else []
        arena.step([branches[i] for i in indices],ids)
        if check:
            for i in indices:
                b=branches[i];ref,_=m.full(p.ids+tuple(b.ids));err=(ref-b.logits).abs().max().item();maxerr=max(maxerr,err);comparisons+=1
                torch.testing.assert_close(b.logits,ref,atol=2e-4,rtol=1e-5)
            for i,ids,d,logits in others:
                b=branches[i];assert tuple(b.ids)==ids and cache_digest(arena.branch_cache(b))==d and torch.equal(b.logits,logits);isolation+=1
    def feed(indices,seqs):
        for j in range(max(map(len,seqs),default=0)):
            pairs=[(i,s[j]) for i,s in zip(indices,seqs) if j<len(s)];step([i for i,_ in pairs],[v for _,v in pairs])
    feed(list(range(len(tasks))),[tok.encode(text(t)) for t in tasks])
    for tick in range(100):
        ready_obs=[i for i,r in enumerate(rows) if r['status']=='WAIT' and r['due']<=tick]
        if ready_obs:
            feed(ready_obs,[tok.encode(obs(rows[i]['observations'][-1])) for i in ready_obs])
            for i in ready_obs:
                rows[i]['status']='READY'
                if check:events.append([tick,i,'resume',rows[i]['observations'][-1]])
        active=[i for i,r in enumerate(rows) if r['status']=='READY']
        if active and any(r['status']=='WAIT' for r in rows):overlap+=1
        tokens=[int(branches[i].logits.argmax()) for i in active];step(active,tokens)
        for i,v in zip(active,tokens):
            r=rows[i]
            if v!=tok.eos_id():
                r['message'].append(v)
                if len(r['message'])>=20:r['status']='FAIL';r['failure']='message limit'
                continue
            msg=tok.decode(r['message']).strip();r['message']=[]
            final=re.fullmatch(r'final (0|[1-9][0-9]?)',msg)
            if final:
                r['final']=int(final.group(1));r['status']='DONE'
                if check:events.append([tick,i,'final',r['final']])
                continue
            call=parse_call(msg)
            if not call or len(r['calls'])>=3:
                r['status']='FAIL';r['failure']='invalid message or call budget';r['invalid']=msg;continue
            r['calls'].append(list(call));val=tool_value(*call)
            if overrides is not None and overrides[i] is not None and len(r['calls'])<=len(overrides[i]):val=overrides[i][len(r['calls'])-1]
            r['observations'].append(val);r['status']='WAIT';r['due']=tick+2+i%3
            if check:events.append([tick,i,'call',msg,val])
        if all(r['status'] in ('DONE','FAIL') for r in rows):break
    for i,(r,t) in enumerate(zip(rows,tasks)):
        calls,final=expected(t,None if overrides is None else overrides[i]);r['expected_calls']=[list(c) for c in calls];r['expected_final']=final
        r['success']=r['status']=='DONE' and r['calls']==r['expected_calls'] and r['final']==final
        if r['status'] not in ('DONE','FAIL'):r['status']='FAIL';r['failure']='tick limit'
        r.pop('due',None);r.pop('message',None)
    assert cache_digest(cache)==digest
    return rows,{'comparisons':comparisons,'max_logit_error':maxerr,'inactive_checks':isolation,'wait_decode_overlap':overlap,'events':events}

def evaluate(m,tok,tasks,overrides=None):
    rows=[]
    for j in range(0,len(tasks),16):rows+=run_batch(m,tok,tasks[j:j+16],None if overrides is None else overrides[j:j+16])[0]
    return {'n':len(rows),'success':sum(r['success'] for r in rows),'rows':rows}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--steps',type=int,default=500);ap.add_argument('--batch',type=int,default=24);ap.add_argument('--threads',type=int,default=2);args=ap.parse_args()
    torch.set_num_threads(args.threads);torch.manual_seed(2026);rng=random.Random(2026)
    verify(ROOT/'tok512.model',TOK_SHA);tok=spm.SentencePieceProcessor(model_file=str(ROOT/'tok512.model'))
    sha=json.loads((ROOT/'tuning_results.json').read_text())['tuned_sha256'];base=Model(ROOT/'stories260K-tools.bin',sha);net=Trainable(base)
    groups=split();trace=[];print('split',[(len(a),len(b)) for a,b in groups],flush=True)
    opt=torch.optim.AdamW(net.parameters(),lr=.0015,weight_decay=.01);start=time.monotonic()
    for k in range(1,args.steps+1):
        data=[make_example(tok,rng.choice(groups[i%3][0]),rng) for i in range(args.batch)]
        x,y=pack(data);opt.zero_grad(set_to_none=True);loss=F.cross_entropy(net(x).flatten(0,1),y.flatten(),ignore_index=-100);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.0);opt.step()
        if k==1 or k%100==0 or k==args.steps:trace.append([k,loss.item()]);print('step',k,loss.item(),round(time.monotonic()-start,2),flush=True)
    train_seconds=time.monotonic()-start;ck=ROOT/'stories260K-control.bin';newsha=net.save_legacy(ck);m=Model(ck,newsha)
    results={}
    for name,(_,test) in zip(('direct','one','two'),groups):
        results[name]=evaluate(m,tok,test);print(name,results[name]['success'],results[name]['n'],flush=True)
    two=groups[2][1];overrides=[[((tool_value(t[1],t[2],t[3])+1)%10),((tool_value(t[4],(tool_value(t[1],t[2],t[3])+1)%10,t[5])+1)%20)] for t in two]
    intervention=evaluate(m,tok,two,overrides);print('intervention',intervention['success'],intervention['n'],flush=True)
    demo,checks=run_batch(m,tok,[groups[0][1][0],groups[1][1][0],groups[2][1][10]],check=True)
    report={'checkpoint_sha256':newsha,'parent_sha256':sha,'train_counts':[len(a) for a,b in groups],'test_counts':[len(b) for a,b in groups],'seed':2026,'steps':args.steps,'batch_size':args.batch,'threads':args.threads,'torch':torch.__version__,'python':platform.python_version(),'dtype':'FP32','train_seconds':train_seconds,'loss_trace':trace,'heldout':results,'intervention':intervention,'demo':demo,'runtime_checks':checks,'limitations':['Fixed synthetic templates and local arithmetic only.','Held-out verb-number combinations and operand tuples, not OOD language.','Artificial observation overrides included in training; no grammar mask; allowlist and call budget.','Fixed one prefix; no branch reuse or real async I/O.']}
    (ROOT/'control_results.json').write_text(json.dumps(report,indent=2));print('demo',demo,checks,flush=True)
if __name__=='__main__':main()
