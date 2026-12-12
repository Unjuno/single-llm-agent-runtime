"""Variable-length local tool calling. P: full plan; C: streamed cursor.
All tool calls are model-generated, limited to six pure arithmetic functions.
"""
import argparse, hashlib, json, math, platform, random, time
from collections import Counter
from pathlib import Path
import torch
import torch.nn.functional as F
import sentencepiece as spm
from agent_lab import Model, Prefix, cache_digest, verify, TOK_SHA
from tune_tools import Trainable, pack
from optimized_decode import Arena
ROOT=Path(__file__).resolve().parent
OPS={'a':lambda a,b:(a+b)%10,'b':max,'c':min,'d':lambda a,b:abs(a-b),'e':lambda a,b:(a*b)%10,'g':lambda a,b:int(a==b)}
OPLIST=tuple(OPS); HOLD={('a','b'),('c','d'),('e','g')}
verify(ROOT/'tok512.model',TOK_SHA)
TOK=spm.SentencePieceProcessor(model_file=str(ROOT/'tok512.model'))
ID={c:TOK.piece_to_id(c) for c in '0123456789abcdegTPCRF.?'}
assert len(set(ID.values()))==len(ID) and TOK.unk_id() not in ID.values()
REV={v:k for k,v in ID.items()}; EOS=TOK.eos_id(); PREFIX=tuple([TOK.bos_id()]+[ID[c] for c in 'Tabcdeg.F'])
def enc(s):return [ID[c] for c in s]
def dec(xs):return ''.join(REV.get(x,'#'+str(x)+'#') for x in xs)
def sig(t):return hashlib.sha256(json.dumps(t,separators=(',',':')).encode()).hexdigest()
def partition(t):return int(sig(t)[:8],16)%10

def task(rng,n,split,cond=False,novel=False):
    while True:
        start=rng.randrange(10);steps=[]
        for j in range(n):
            if cond and rng.random()<.4:
                a,b=rng.sample(OPLIST,2);steps.append('?'+str(rng.randrange(1,10))+a+str(rng.randrange(10))+b+str(rng.randrange(10)))
            else:steps.append(rng.choice(OPLIST)+str(rng.randrange(10)))
        if bool({(a[0],b[0]) for a,b in zip(steps,steps[1:])}&HOLD)!=novel:continue
        if cond and n and not any(s[0]=='?' for s in steps):continue
        t=start,tuple(steps)
        if n==0:
            if (split=='train' and start<8) or (split=='test' and start>=8):return t
        elif (split=='train' and partition(t)>=3) or (split=='val' and partition(t)==0) or (split=='test' and partition(t) in (1,2)):return t

def choose(s,v):
    if s[0]!='?':return s[0]+str(v)+s[1]
    a=s[2:4] if v>=int(s[1]) else s[4:6];return a[0]+str(v)+a[1]
def tool(c):return OPS[c[0]](int(c[1]),int(c[2]))
def initial(t,mode):
    v,s=t;return enc(mode+str(v)+(''.join(s) if mode=='P' else (s[0] if s else ''))+'.')
def obs(v,s,i,mode):return enc('R'+str(v)+((s[i] if i<len(s) else '')+'.' if mode=='C' else ''))
def oracle(t,over=None):
    v,s=t;calls=[];values=[]
    for i,x in enumerate(s):
        c=choose(x,v);calls.append(c);v=tool(c)
        if over and i in over:v=over[i]
        values.append(v)
    return calls,values,v

def example(rng,t,mode):
    v,s=t;ids=list(PREFIX)+initial(t,mode);y=[-100]*len(ids)
    def append(xs,learn):ids.extend(xs);y.extend(xs if learn else [-100]*len(xs))
    for i,x in enumerate(s):
        c=choose(x,v);append(enc(c)+[EOS],True);v=tool(c)
        if rng.random()<.45:v=rng.randrange(10)
        append(obs(v,s,i+1,mode),False)
    append(enc('F'+str(v))+[EOS],True);return ids[:-1],y[1:]

@torch.inference_mode()
def run_batch(m,tasks,mode='P',overrides=None,rollover=False,max_calls=160,check=False,capacity=None,max_ticks=2000):
    """Only generated commands are executed. Oracle is used after execution for scoring."""
    lo,cache=m.full(PREFIX);prefix=Prefix(PREFIX,cache,lo);digest=cache_digest(cache)
    ar=Arena(m,prefix,len(tasks),m.maxlen-len(PREFIX) if capacity is None else capacity);bs=[ar.spawn(str(i)) for i in range(len(tasks))]
    rows=[dict(task=t,mode=mode,status='READY',calls=[],observations=[],final=None,msg=[],failure=None,rollovers=0) for t in tasks]
    metrics=Counter();maxerr=0.
    def fail(i,msg):rows[i].update(status='FAIL',failure=msg)
    def step(ix,ts):
        nonlocal maxerr
        ix2=[];ts2=[]
        for i,v in zip(ix,ts):
            if len(bs[i].ids)>=ar.capacity:fail(i,'context_limit')
            else:ix2.append(i);ts2.append(v)
        if not ix2:return
        inactive=[(i,tuple(b.ids),cache_digest(ar.branch_cache(b)),b.logits.clone()) for i,b in enumerate(bs) if i not in ix2] if check else []
        ar.step([bs[i] for i in ix2],ts2);metrics['forward_batches']+=1;metrics['forward_tokens']+=len(ix2)
        if len({len(bs[i].ids) for i in ix2})>1:metrics['mixed_length_batches']+=1
        if check:
            for i in ix2:
                ref,_=m.full(PREFIX+tuple(bs[i].ids));maxerr=max(maxerr,(ref-bs[i].logits).abs().max().item());metrics['logit_checks']+=1
                torch.testing.assert_close(bs[i].logits,ref,atol=3e-4,rtol=2e-5)
            for i,ids,d,l in inactive:
                assert tuple(bs[i].ids)==ids and cache_digest(ar.branch_cache(bs[i]))==d and torch.equal(bs[i].logits,l);metrics['inactive_checks']+=1
    def feed(ix,seqs):
        for j in range(max(map(len,seqs),default=0)):
            sel=[(i,s[j]) for i,s in zip(ix,seqs) if j<len(s) and rows[i]['status'] not in ('DONE','FAIL')];step([i for i,_ in sel],[v for _,v in sel])
    feed(list(range(len(tasks))),[initial(t,mode) for t in tasks])
    for tick in range(max_ticks):
        ready=[i for i,r in enumerate(rows) if r['status']=='WAIT' and r['due']<=tick];seqs=[]
        for i in ready:
            r=rows[i];v=r['observations'][-1];s=tasks[i][1];cursor=len(r['calls']);o=obs(v,s,cursor,mode)
            if mode=='C' and rollover and len(bs[i].ids)+len(o)+8>min(ar.capacity, rollover if type(rollover) is int else ar.capacity):
                bs[i].ids.clear();bs[i].logits=prefix.logits.clone();r['rollovers']+=1;o=initial((v,s[cursor:]),mode)
            seqs.append(o);r['status']='READY'
        feed(ready,seqs)
        active=[i for i,r in enumerate(rows) if r['status']=='READY']
        if active and any(r['status']=='WAIT' for r in rows):metrics['wait_decode_overlap']+=1
        ts=[int(bs[i].logits.argmax()) for i in active];step(active,ts)
        for i,v in zip(active,ts):
            r=rows[i]
            if r['status']=='FAIL':continue
            if v!=EOS:
                r['msg'].append(v)
                if len(r['msg'])>5:fail(i,'message_limit')
                continue
            msg=dec(r['msg']);r['msg']=[]
            if len(msg)==2 and msg[0]=='F' and msg[1].isdigit():r['final']=int(msg[1]);r['status']='DONE';continue
            if not(len(msg)==3 and msg[0] in OPS and msg[1:].isdigit()):fail(i,'invalid_message');r['invalid']=msg;continue
            if len(r['calls'])>=max_calls:fail(i,'call_budget');continue
            r['calls'].append(msg);v=tool(msg);j=len(r['calls'])-1
            if overrides and overrides[i] and j in overrides[i]:v=overrides[i][j]
            r['observations'].append(v);r['status']='WAIT';r['due']=tick+2+i%4
        if all(r['status'] in ('DONE','FAIL') for r in rows):break
    for i,r in enumerate(rows):
        if r['status'] not in ('DONE','FAIL'):fail(i,'tick_limit')
        exp,values,final=oracle(tasks[i],None if overrides is None else overrides[i]);r.update(expected_calls=exp,expected_observations=values,expected_final=final)
        r['success']=r['status']=='DONE' and r['calls']==exp and r['observations']==values and r['final']==final
        r['matched_prefix_calls']=next((j for j,(a,b) in enumerate(zip(r['calls'],exp)) if a!=b),min(len(r['calls']),len(exp)))
        if not r['success'] and r['failure'] is None:r['failure']='premature_final' if len(r['calls'])<len(exp) else 'extra_calls' if len(r['calls'])>len(exp) else 'wrong_call' if r['calls']!=exp else 'wrong_final'
        r.pop('msg',None);r.pop('due',None)
    assert cache_digest(cache)==digest
    return rows,dict(metrics,max_logit_error=maxerr)

def aggregate(rows):
    n=len(rows);k=sum(r['success'] for r in rows);p=k/n;z=1.95996398454;den=1+z*z/n;mid=(p+z*z/(2*n))/den;rad=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return dict(n=n,exact=k,rate=p,wilson95=[max(0.,mid-rad),min(1.,mid+rad)],expected_calls=sum(len(r['expected_calls']) for r in rows),aligned_correct_calls=sum(sum(a==b for a,b in zip(r['calls'],r['expected_calls'])) for r in rows),correct_prefix_calls=sum(r['matched_prefix_calls'] for r in rows),final_value_correct=sum(r['final']==r['expected_final'] for r in rows),call_count_correct=sum(len(r['calls'])==len(r['expected_calls']) for r in rows),failures=dict(Counter(r['failure'] for r in rows if not r['success'])),rollovers=sum(r['rollovers'] for r in rows))

def evaluate(m,tasks,mode,overrides=None,rollover=False,batch=32,check=False):
    rows=[];met=Counter();err=0.
    for j in range(0,len(tasks),batch):
        r,c=run_batch(m,tasks[j:j+batch],mode,None if overrides is None else overrides[j:j+batch],rollover,check=check);rows.extend(r);err=max(err,c.pop('max_logit_error'));met.update(c)
    return dict(aggregate(rows),rows=rows,runtime=dict(met,max_logit_error=err))

def unique(rng,n,count,split='test',cond=False,novel=False):
    if n==0:return [(8,()),(9,())]
    seen=set();res=[]
    while len(res)<count:
        t=task(rng,n,split,cond,novel)
        if t not in seen:seen.add(t);res.append(t)
    return res

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--steps',type=int,default=1000);ap.add_argument('--batch',type=int,default=32);ap.add_argument('--threads',type=int,default=3);ap.add_argument('--seed',type=int,default=604);args=ap.parse_args()
    torch.set_num_threads(args.threads);torch.manual_seed(args.seed);rng=random.Random(args.seed);verify(ROOT/'tok512.model',TOK_SHA)
    parent=json.loads((ROOT/'control_results.json').read_text())['checkpoint_sha256'];net=Trainable(Model(ROOT/'stories260K-control.bin',parent));ck=ROOT/'stories260K-n.bin';trace=[];seen=set();counts=Counter();start=time.monotonic();opt=torch.optim.AdamW(net.parameters(),lr=.0015,weight_decay=.01)
    for k in range(1,args.steps+1):
        n=0 if rng.random()<.06 else rng.randrange(1,9);data=[]
        for b in range(args.batch):
            mode='C' if b%2==0 else 'P';cond=n>0 and rng.random()<.35;t=task(rng,n,'train',cond);seen.add(sig(t));counts[(mode,n,cond)]+=1;data.append(example(rng,t,mode))
        x,y=pack(data);opt.zero_grad(set_to_none=True);loss=F.cross_entropy(net(x).flatten(0,1),y.flatten(),ignore_index=-100);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.0);opt.step()
        if k==1 or k%100==0 or k==args.steps:trace.append([k,float(loss.detach())]);print('step',k,round(float(loss.detach()),5),round(time.monotonic()-start,1),flush=True)
        if k%200==0 or k==args.steps:
            sha=net.save_legacy(ck);(ROOT/'n_training.json').write_text(json.dumps(dict(checkpoint_sha256=sha,parent_sha256=parent,seed=args.seed,steps=k,batch_size=args.batch,threads=args.threads,train_seconds=time.monotonic()-start,trace=trace,train_unique=len(seen),train_counts={str(k):v for k,v in counts.items()},training_lengths=[0,8],train_task_hashes=sorted(seen),torch=torch.__version__,python=platform.python_version(),dtype='FP32',protocol='P and C',held_transitions=sorted(HOLD)),indent=2))
if __name__=='__main__':main()
