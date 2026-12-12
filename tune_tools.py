"""Local-only supervised tool-call tuning and model-driven shared-prefix runtime."""
import argparse, hashlib, json, platform, re, random, time
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
import sentencepiece as spm
from agent_lab import Model, Prefix, Agent, cache_digest, verify, TOK_SHA, WEIGHT_SHA
ROOT=Path(__file__).resolve().parent
FIELDS=('emb','ratt','wq','wk','wv','wo','rffn','w1','w2','w3','rf')
CONTEXT='Tools: add, max.'

class Trainable(nn.Module):
    def __init__(self, base):
        super().__init__(); self.base=base
        for key in FIELDS: setattr(self,key,nn.Parameter(getattr(base,key).clone()))
        self.tied=base.cls is base.emb
        if not self.tied: self.cls=nn.Parameter(base.cls.clone())
    def forward(self, ids):
        m=self.base; B,T=ids.shape
        x=self.emb[ids]; a=torch.arange(T,device=x.device).float()[:,None,None]*m.inv[None,None,:]
        def rope(t):
            r,s=t[...,::2],t[...,1::2]
            return torch.stack((r*a.cos()-s*a.sin(),r*a.sin()+s*a.cos()),-1).flatten(-2)
        for l in range(m.L):
            z=m.norm(x,self.ratt[l])
            q=rope(F.linear(z,self.wq[l]).view(B,T,m.H,m.D)).transpose(1,2)
            k=rope(F.linear(z,self.wk[l]).view(B,T,m.K,m.D)).transpose(1,2).repeat_interleave(m.rep,dim=1)
            v=F.linear(z,self.wv[l]).view(B,T,m.K,m.D).transpose(1,2).repeat_interleave(m.rep,dim=1)
            y=F.scaled_dot_product_attention(q,k,v,is_causal=True).transpose(1,2).reshape(B,T,m.d)
            x=x+F.linear(y,self.wo[l]); z=m.norm(x,self.rffn[l]); x=x+F.linear(F.silu(F.linear(z,self.w1[l]))*F.linear(z,self.w3[l]),self.w2[l])
        return F.linear(m.norm(x,self.rf),self.emb if self.tied else self.cls)
    def export(self):
        m=Model()
        for key in FIELDS: setattr(m,key,getattr(self,key).detach().clone())
        m.cls=m.emb if self.tied else self.cls.detach().clone()
        return m
    def save_legacy(self,path):
        raw=(ROOT/'stories260K.bin').read_bytes(); offset=28+sum(getattr(self,k).numel()*4 for k in FIELDS)
        rope_bytes=self.base.maxlen*self.base.D*4
        parts=[raw[:28]]+[getattr(self,k).detach().contiguous().numpy().astype('<f4',copy=False).tobytes() for k in FIELDS]+[raw[offset:offset+rope_bytes]]
        if not self.tied: parts.append(self.cls.detach().contiguous().numpy().astype('<f4',copy=False).tobytes())
        path.write_bytes(b''.join(parts)); assert path.stat().st_size==len(raw)
        return hashlib.sha256(path.read_bytes()).hexdigest()

def prompt(op,a,b): return f'{"Sum" if op=="add" else "Bigger"} {a} {b}.'
def tool_value(op,a,b): return a+b if op=='add' else max(a,b)
def obs(value): return f'Result {value}.'
def parse_call(text):
    match=re.fullmatch(r'(add|max) ([0-9]) ([0-9])',text.strip())
    if not match: return None
    name,a,b=match.groups(); return name,int(a),int(b)
def split():
    train=[]; test=[]
    for op in ('add','max'):
        for a in range(10):
            for b in range(10):
                (test if (a+3*b)%5==0 else train).append((op,a,b))
    return train,test

def make_example(tok,item):
    op,a,b=item; value=tool_value(op,a,b)
    prefix=[tok.bos_id()]+tok.encode(CONTEXT)+tok.encode(prompt(op,a,b)); call=tok.encode(f'{op} {a} {b}')+[tok.eos_id()]
    observation=tok.encode(obs(value)); final=tok.encode(str(value))+[tok.eos_id()]
    ids=prefix+call+observation+final; target=[-100]*len(prefix)+call+[-100]*len(observation)+final
    assert tok.unk_id() not in ids
    return ids[:-1],target[1:]

def pack(examples):
    n=max(len(x) for x,_ in examples); x=torch.zeros(len(examples),n,dtype=torch.long); y=torch.full_like(x,-100)
    for i,(a,b) in enumerate(examples): x[i,:len(a)]=torch.tensor(a);y[i,:len(b)]=torch.tensor(b)
    return x,y

def new_agent(m,prefix,name):
    return Agent(name,prefix,[(torch.empty(0,m.K,m.D),torch.empty(0,m.K,m.D)) for _ in range(m.L)],logits=prefix.logits.clone())

@torch.inference_mode()
def run_batch(m,tok,items,record=False,observation_override=None):
    """Free greedy decoding. EOS ends a message; strict parser dispatches local math."""
    pids=tuple([tok.bos_id()]+tok.encode(CONTEXT)); logits,cache=m.full(pids); prefix=Prefix(pids,cache,logits)
    digest=cache_digest(cache); agents=[new_agent(m,prefix,str(i)) for i in range(len(items))]
    payload=[tok.encode(prompt(*item)) for item in items]
    def feed(states, seqs):
        for j in range(max(map(len,seqs),default=0)):
            pairs=[(s,seq[j]) for s,seq in zip(states,seqs) if j<len(seq)]
            m.step([s for s,_ in pairs],[v for _,v in pairs])
    feed(agents,payload)
    state=[{'item':list(item),'phase':'CALL','message':[],'call':None,'observation':None,'final':None,'due':None,'failure':None} for item in items]
    events=[]; comparisons=0; max_error=0.; isolation=0; overlap=0
    for tick in range(48):
        for i,(a,s) in enumerate(zip(agents,state)):
            if s['phase']=='WAIT' and tick>=s['due']:
                feed([a],[tok.encode(obs(s['observation']))]); s['phase']='FINAL'; s['message']=[]
                if record: events.append({'tick':tick,'agent':i,'event':'RESUME','value':s['observation']})
        active=[i for i,s in enumerate(state) if s['phase'] in ('CALL','FINAL')]
        if not active:
            if all(s['phase'] in ('DONE','FAIL') for s in state): break
            continue
        if any(s['phase']=='WAIT' for s in state): overlap+=1
        inactive=[(i,tuple(a.ids),cache_digest(a.private)) for i,a in enumerate(agents) if i not in active] if record else []
        tokens=[int(agents[i].logits.argmax()) for i in active]
        m.step([agents[i] for i in active],tokens)
        if record:
            for i in active:
                ref,_=m.full(prefix.ids+tuple(agents[i].ids)); err=(ref-agents[i].logits).abs().max().item();max_error=max(max_error,err);comparisons+=1
                torch.testing.assert_close(ref,agents[i].logits,atol=2e-4,rtol=1e-5)
            for i,ids,d in inactive:
                assert tuple(agents[i].ids)==ids and cache_digest(agents[i].private)==d;isolation+=1
        for i,v in zip(active,tokens):
            s=state[i]
            if v==tok.eos_id():
                msg=tok.decode(s['message']).strip()
                if s['phase']=='CALL':
                    s['call']=msg; call=parse_call(msg)
                    if call is None: s['phase']='FAIL';s['failure']='invalid call';continue
                    s['observation']=tool_value(*call)
                    if observation_override is not None:
                        s['actual_tool_value']=s['observation'];s['observation']=observation_override[i]
                    s['phase']='WAIT';s['due']=tick+2+i%3
                    if record: events.append({'tick':tick,'agent':i,'event':'CALL','call':msg,'due':s['due']})
                else:
                    s['final']=msg;s['phase']='DONE'
                    if record: events.append({'tick':tick,'agent':i,'event':'DONE','final':msg})
            else:
                s['message'].append(v)
                if len(s['message'])>=18:
                    s['failure']='message token limit';s['phase']='FAIL'
        if all(s['phase'] in ('DONE','FAIL') for s in state): break
    assert cache_digest(cache)==digest
    for s,item in zip(state,items):
        if s['phase'] not in ('DONE','FAIL'):s['phase']='FAIL';s['failure']='tick limit'
        s['call_correct']=parse_call(s['call'] or '')==item
        s['final_correct']=s['final']==str(tool_value(*item))
        s['success']=s['call_correct'] and s['final_correct'] and s['phase']=='DONE'
        s.pop('message',None);s.pop('due',None)
    return state,{'events':events,'comparisons':comparisons,'max_logit_error':max_error,'inactive_checks':isolation,'ticks_with_wait_and_decode':overlap,'prefix_unchanged':True}

def evaluate(m,tok,items,batch=10):
    rows=[]
    for j in range(0,len(items),batch): rows.extend(run_batch(m,tok,items[j:j+batch])[0])
    return {'n':len(rows),'valid_call':sum(parse_call(r['call'] or '') is not None for r in rows),'exact_call':sum(r['call_correct'] for r in rows),'exact_final':sum(r['final_correct'] for r in rows),'end_to_end':sum(r['success'] for r in rows),'rows':rows}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--steps',type=int,default=500);ap.add_argument('--batch',type=int,default=24);ap.add_argument('--threads',type=int,default=2);ap.add_argument('--seed',type=int,default=42);args=ap.parse_args()
    torch.set_num_threads(args.threads);torch.manual_seed(args.seed);rng=random.Random(args.seed)
    tok=spm.SentencePieceProcessor(model_file=str(ROOT/'tok512.model'));verify(ROOT/'tok512.model',TOK_SHA)
    train,test=split();base=Model();net=Trainable(base)
    with torch.no_grad():
        sample,_=make_example(tok,train[0]); ref,_=base.full(sample);torch.testing.assert_close(net(torch.tensor([sample]))[0,-1],ref,atol=1e-4,rtol=1e-5)
    print('BASELINE',flush=True); before=evaluate(base,tok,test);print({k:v for k,v in before.items() if k!='rows'},flush=True)
    data=[make_example(tok,item) for item in train];opt=torch.optim.AdamW(net.parameters(),lr=0.002,weight_decay=0.01)
    trace=[];started=time.monotonic()
    for step in range(1,args.steps+1):
        x,y=pack([rng.choice(data) for _ in range(args.batch)])
        opt.zero_grad(set_to_none=True);loss=F.cross_entropy(net(x).flatten(0,1),y.flatten(),ignore_index=-100);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.0);opt.step()
        if step==1 or step%50==0 or step==args.steps:
            trace.append({'step':step,'loss':loss.item()});print('TRAIN',step,round(loss.item(),5),round(time.monotonic()-started,2),flush=True)
    train_s=time.monotonic()-started;model=net.export(); sha=net.save_legacy(ROOT/'stories260K-tools.bin')
    after=evaluate(model,tok,test);train_eval=evaluate(model,tok,train)
    demo=[('add',1,3),('max',2,1),('add',4,2)];assert all(i in test for i in demo)
    rows,struct=run_batch(model,tok,demo,record=True)
    report={'model':'karpathy/tinyllamas/stories260K','parameters':base.params,'source_sha256':WEIGHT_SHA,'tuned_sha256':sha,'tokenizer_sha256':TOK_SHA,'seed':args.seed,'steps':args.steps,'batch_size':args.batch,'training_seconds':train_s,'environment':{'python':platform.python_version(),'torch':torch.__version__,'device':'CPU','dtype':'FP32','threads':args.threads},'training_examples':len(train),'heldout_examples':len(test),'loss_trace':trace,'baseline':before,'tuned_train':train_eval,'tuned_test':after,'demo':rows,'runtime_checks':struct,'limitations':['Synthetic English fixed templates, single tool call per task, digits 0-9 only; no arbitrary tool use or general instruction following.','Greedy unconstrained generation; tool calls are parsed and allowlisted, not executed as code.','Tool wait is simulated. Held-out operand pairs, not new templates or tools.','No external I/O.']}
    (ROOT/'tuning_results.json').write_text(json.dumps(report,indent=2))
    print('TUNED TEST',{k:v for k,v in after.items() if k!='rows'},flush=True);print('DEMO',rows,struct,flush=True)
if __name__=='__main__':main()
