"""Offline arithmetic runtime v0.6: bounded exact-frame memoization and packed CPU projections.
Only deterministic, typed greedy generation; no arbitrary tools or external actions.
Model weights, prefix, tokenizer and grammar are immutable for a decoder's lifetime.
"""
from collections import Counter, OrderedDict
from dataclasses import dataclass, field
import torch
import torch.nn.functional as F
from agent_lab import Model, Prefix, cache_digest
from frame_prefill import PrefillArena
from runtime_v05 import PREFIX, EOS, OPS, allowed, encode, decode, frame, error_frame, tool

class PackedModel(Model):
    """Same FP32 operations, fewer linear launches; immutable packed weights."""
    def __init__(self, model):
        self.__dict__.update(vars(model))
        self.qkv=torch.cat((self.wq,self.wk,self.wv),dim=1).contiguous()
        self.gateup=torch.cat((self.w1,self.w3),dim=1).contiguous()
        angles=torch.arange(self.maxlen,dtype=torch.float32)[:,None,None]*self.inv[None,None,:]
        self.cos=angles.cos();self.sin=angles.sin()
        self.extra_bytes=sum(t.numel()*t.element_size() for t in (self.qkv,self.gateup,self.cos,self.sin))
    def project(self,x,l,pos):
        z=F.linear(self.norm(x,self.ratt[l]),self.qkv[l]);n=len(x)
        q,k,v=z.split((self.d,self.K*self.D,self.K*self.D),dim=-1)
        c=self.cos[pos];s=self.sin[pos]
        def rotate(t):
            r,i=t[...,::2],t[...,1::2]
            return torch.stack((r*c-i*s,r*s+i*c),-1).flatten(-2)
        return rotate(q.reshape(n,self.H,self.D)),rotate(k.reshape(n,self.K,self.D)),v.reshape(n,self.K,self.D)
    def finish(self,x,y,l):
        x=x+F.linear(y.reshape(-1,self.d),self.wo[l]);g,u=F.linear(self.norm(x,self.rffn[l]),self.gateup[l]).chunk(2,-1)
        return x+F.linear(F.silu(g)*u,self.w2[l])

class FrameDecoder:
    """Cache model-generated command tokens, not tool calls/observations.
    Key is (exact token tuple, error grammar flag). Scope is one immutable model/prefix.
    LRU capacity is in entries, not bytes. Identical misses can be coalesced.
    """
    @torch.inference_mode()
    def __init__(self,model,max_batch=128,cache_entries=4096,coalesce=True,packed=True,skip_forced=True):
        if max_batch<1 or cache_entries<0:raise ValueError('invalid decoder limits')
        self.source=model;self.m=PackedModel(model) if packed else model
        self.weight_names=tuple(k for k,v in vars(model).items() if isinstance(v,torch.Tensor))
        # Inference tensors may have no version counter, so use a weight hash once per run.
        self.fingerprint=self.weight_digest()
        lo,kv=self.m.full(PREFIX);self.prefix=Prefix(PREFIX,kv,lo);self.prefix_digest=cache_digest(kv)
        self.ar=PrefillArena(self.m,self.prefix,max_batch,16)
        self.max_batch=max_batch;self.limit=cache_entries;self.coalesce=coalesce;self.skip_forced=skip_forced
        self.cache=OrderedDict();self.metrics=Counter()
    def weight_digest(self):
        import hashlib
        h=hashlib.sha256()
        for name in self.weight_names:
            t=getattr(self.source,name);h.update(t.detach().contiguous().numpy().tobytes())
        return h.digest()
    def validate(self):
        if self.weight_digest()!=self.fingerprint:raise ValueError('model changed; rebuild decoder')
        if cache_digest(self.prefix.cache)!=self.prefix_digest:raise ValueError('prefix changed; rebuild decoder')
    @torch.inference_mode()
    def _compute(self,keys):
        bs=[self.ar.spawn(str(i)) for i in range(len(keys))];msgs=[[] for _ in keys];out=[None]*len(keys)
        try:
            seqs=[list(k[0]) for k in keys];self.ar.prefill(bs,seqs)
            self.metrics['forward_batches']+=1;self.metrics['forward_tokens']+=sum(map(len,seqs));self.metrics['padded_tokens']+=len(seqs)*max(map(len,seqs))-sum(map(len,seqs))
            pending=list(range(len(keys)))
            while pending:
                step_ix=[];step_tokens=[]
                for i in pending:
                    legal=allowed(msgs[i],keys[i][1]);z=bs[i].logits
                    t=legal[0] if len(legal)==1 else legal[int(z[legal].argmax())]
                    if t==EOS:
                        out[i]=tuple(msgs[i]);self.metrics['forced_eos']+=1
                        if not self.skip_forced:step_ix.append(i);step_tokens.append(t)
                    else:
                        msgs[i].append(t)
                        if self.skip_forced and allowed(msgs[i],keys[i][1])==[EOS]:
                            out[i]=tuple(msgs[i]);self.metrics['forced_eos']+=1;self.metrics['unused_last_token']+=1
                        else:step_ix.append(i);step_tokens.append(t)
                if step_ix:
                    self.ar.step([bs[i] for i in step_ix],step_tokens);self.metrics['forward_batches']+=1;self.metrics['forward_tokens']+=len(step_ix)
                pending=[i for i in pending if out[i] is None]
            return out
        finally:
            for b in bs:self.ar.release(b)
    @torch.inference_mode()
    def resolve(self,frames):
        keys=[(tuple(encode(t)),e) for t,e in frames];out=[None]*len(keys);misses=[];groups={}
        self.metrics['requests']+=len(keys)
        for i,k in enumerate(keys):
            if k in self.cache:
                self.cache.move_to_end(k);out[i]=self.cache[k];self.metrics['cache_hits']+=1
            elif self.coalesce and k in groups:
                groups[k].append(i);self.metrics['coalesced']+=1
            else:
                misses.append((k,[i]))
                if self.coalesce:groups[k]=misses[-1][1]
        for start in range(0,len(misses),self.max_batch):
            chunk=misses[start:start+self.max_batch];ks=[k for k,_ in chunk];vals=self._compute(ks)
            self.metrics['computed_frames']+=len(ks)
            for (k,ix),v in zip(chunk,vals):
                for i in ix:out[i]=v
                if self.limit:
                    self.cache[k]=v;self.cache.move_to_end(k)
                    if len(self.cache)>self.limit:self.cache.popitem(last=False);self.metrics['evictions']+=1
        return out

@dataclass
class State:
    index:int
    task:tuple
    value:int
    cursor:int=0
    attempt:int=0
    status:str='READY'
    error:str|None=None
    pending:str|None=None
    due:int=0
    command:str|None=None
    trace:list=field(default_factory=list)
    final:int|None=None

@torch.inference_mode()
def run(model,tasks,slots=64,faults=None,overrides=None,max_calls=512,max_retries=2,max_ticks=10000,decoder=None,jump=True,**decoder_options):
    """Preserve v0.5 logical completion ticks, traces, retry and call budgets.
    Frame decoding can occur ahead of logical EOS because state frames and model are immutable;
    no tool executes before EOS. Only a local pure digit-arithmetic registry is supported.
    """
    if slots<1 or max_retries<0 or max_ticks<1:raise ValueError('invalid limits')
    capacity=min(slots,max(1,len(tasks)))
    if decoder is None:decoder=FrameDecoder(model,max_batch=capacity,**decoder_options)
    elif decoder.source is not model:raise ValueError('foreign model decoder')
    decoder.validate();before=decoder.metrics.copy()
    active={};rows=[None]*len(tasks);metrics=Counter();next_id=0;tick=0
    faults=faults or [{} for _ in tasks];overrides=overrides or [{} for _ in tasks]
    if len(faults)!=len(tasks) or len(overrides)!=len(tasks):raise ValueError('misaligned fixture')
    def normal(s):return frame(s.value,s.task[1][s.cursor] if s.cursor<len(s.task[1]) else '')
    def finish(s,status,reason=None):
        rows[s.index]=dict(task=s.task,status=status,trace=s.trace,final=s.final,failure=reason,cursor=s.cursor);del active[s.index];metrics['released']+=1
    def dispatch(s,command,tick):
        if s.cursor>=max_calls:finish(s,'FAIL','call_budget');return
        if not(len(command)==3 and command[0] in OPS and all(c in '0123456789' for c in command[1:])):finish(s,'FAIL','invalid_call');return
        s.pending=command;s.attempt+=1;s.status='WAIT';s.due=tick+1+(s.index+s.cursor+s.attempt)%3
        s.trace.append({'event':'call','command':command});metrics['attempts']+=1
    while tick<max_ticks:
        feeds=[]
        while next_id<len(tasks) and len(active)<capacity:
            i=next_id;next_id+=1;t=tasks[i];s=State(i,t,t[0]);active[i]=s;feeds.append((s,normal(s)));metrics['admitted']+=1
            metrics['peak_slots']=max(metrics['peak_slots'],len(active))
        for s in list(active.values()):
            if s.status!='WAIT' or s.due>tick:continue
            fault=faults[s.index].get(s.cursor,0);kind='permanent' if fault=='permanent' else 'transient' if s.attempt<=fault else None
            if kind:
                s.trace.append({'event':'error','kind':kind});s.error=kind;feeds.append((s,error_frame(s.pending,kind)))
            else:
                s.value=overrides[s.index].get(s.cursor,tool(s.pending));s.trace.append({'event':'result','value':s.value});s.cursor+=1;s.attempt=0;s.error=None;s.pending=None;feeds.append((s,normal(s)))
        if feeds:
            messages=decoder.resolve([(text,s.error is not None) for s,text in feeds])
            for (s,_),tokens in zip(feeds,messages):
                s.command=decode(tokens);s.status='DECODE';s.due=tick+len(tokens)
        for s in list(active.values()):
            if s.status!='DECODE' or s.due>tick:continue
            command=s.command;s.command=None
            if s.error is not None:
                if command=='X':s.trace.append({'event':'abort'});finish(s,'ABORT')
                elif command=='Y':
                    s.trace.append({'event':'retry'})
                    if s.attempt>max_retries:finish(s,'FAIL','retry_budget')
                    else:dispatch(s,s.pending,tick)
                else:finish(s,'FAIL','invalid_error_command')
            elif len(command)==2 and command[0]=='F' and command[1] in '0123456789':
                s.final=int(command[1]);s.trace.append({'event':'final','value':s.final});finish(s,'DONE')
            else:dispatch(s,command,tick)
        metrics['scheduler_iterations']+=1
        if next_id==len(tasks) and not active:break
        if not jump or (next_id<len(tasks) and len(active)<capacity):tick+=1
        else:tick=max(tick+1,min(s.due for s in active.values()))
    for s in list(active.values()):finish(s,'FAIL','tick_budget')
    for i in range(next_id,len(tasks)):rows[i]=dict(task=tasks[i],status='FAIL',trace=[],final=None,failure='admission_tick_budget',cursor=0)
    decoder.validate();delta=decoder.metrics-before
    return rows,dict(metrics,**delta,ticks=min(tick+1,max_ticks),cache_entries=len(decoder.cache),reserved_private_bytes=decoder.ar.private_reserved_bytes(),packed_extra_bytes=getattr(decoder.m,'extra_bytes',0),prefix_unchanged=True)
