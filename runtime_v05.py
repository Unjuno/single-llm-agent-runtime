"""Bounded offline arithmetic agent runtime. Typed decoding constrains syntax only.
Dynamic slot reuse and model-selected retry/abort; no external tools or network.
"""
from collections import Counter
from dataclasses import dataclass, field
import heapq
import torch
from tune_n import ROOT, OPS, OPLIST, ID, REV, EOS, TOK, PREFIX, enc, dec, initial, tool, cache_digest, Prefix
from optimized_decode import Arena, Branch

EXTRA={c:TOK.piece_to_id(c) for c in 'EY!X'}
assert len(set(EXTRA.values()))==4 and not set(EXTRA.values())&set(ID.values()) and TOK.unk_id() not in EXTRA.values()
SYMBOLS={**ID,**EXTRA}; REVERSE={v:k for k,v in SYMBOLS.items()}
DIGITS=[ID[c] for c in '0123456789']; CALLS=[ID[c] for c in OPLIST]

def encode(text):return [SYMBOLS[c] for c in text]
def decode(tokens):return ''.join(REVERSE.get(int(t),f'#{int(t)}#') for t in tokens)
def frame(value,instruction=''):return 'C'+str(value)+instruction+'.'
def error_frame(call,kind):return ('E' if kind=='transient' else '!')+call+'.'
def allowed(message,error):
    # No plan, operands, observed values, or error subtype passed to this grammar.
    if error:return [EXTRA['Y'],EXTRA['X']] if not message else [EOS]
    if not message:return CALLS+[ID['F']]
    if message[0]==ID['F']:return DIGITS if len(message)==1 else [EOS]
    return DIGITS if len(message)<3 else [EOS]

class DynamicArena(Arena):
    def __init__(self,*a,**kw):
        super().__init__(*a,**kw);self.branches=[None]*self.slots;self.free=list(range(self.slots));self.generations=[0]*self.slots;self.reuses=0;self.peak=0
    def spawn(self,name):
        if not self.free:raise ValueError('arena full')
        slot=heapq.heappop(self.free);self.reuses+=int(self.generations[slot]>0);self.generations[slot]+=1
        b=Branch(name,slot,logits=self.prefix.logits.clone());self.branches[slot]=b;self.peak=max(self.peak,self.slots-len(self.free));return b
    def live(self,b):
        if not 0<=b.slot<self.slots or self.branches[b.slot] is not b:raise ValueError('stale or foreign branch')
    def reset(self,b):
        self.live(b);b.ids.clear();b.logits=self.prefix.logits.clone()
    def release(self,b):
        self.live(b);self.k[:,b.slot].zero_();self.v[:,b.slot].zero_();self.branches[b.slot]=None;heapq.heappush(self.free,b.slot)
    def branch_cache(self,b):self.live(b);return super().branch_cache(b)
    def step(self,states,tokens):
        for s in states:self.live(s)
        return super().step(states,tokens)

@dataclass
class State:
    index:int
    task:tuple
    branch:Branch
    value:int
    cursor:int=0
    attempt:int=0
    message:list=field(default_factory=list)
    status:str='READY'
    error:str|None=None
    pending:str|None=None
    due:int=0
    trace:list=field(default_factory=list)
    final:int|None=None
    failure:str|None=None

@torch.inference_mode()
def run(model,tasks,slots=64,typed=True,faults=None,overrides=None,check=False,max_calls=512,max_retries=2,max_ticks=10000,fast_prefill=False):
    """faults[i][cursor] = 'permanent' or count of injected transient failures.
    Overrides affect successful observations only. Scheduler never selects a tool or branch condition.
    Calls are limited to local digit arithmetic. Fixed concurrency capacity, dynamic admission/release.
    """
    if slots<1 or max_retries<0:raise ValueError('invalid limits')
    lo,kv=model.full(PREFIX);p=Prefix(PREFIX,kv,lo);digest=cache_digest(kv)
    if fast_prefill:
        from frame_prefill import PrefillArena
        arena_cls=PrefillArena
    else:arena_cls=DynamicArena
    ar=arena_cls(model,p,min(slots,max(1,len(tasks))),16);active={};rows=[None]*len(tasks);metrics=Counter();maxerr=0.;next_id=0
    faults=faults or [{} for _ in tasks];overrides=overrides or [{} for _ in tasks]
    if len(faults)!=len(tasks) or len(overrides)!=len(tasks):raise ValueError('misaligned fixture')
    def step(ss,ts):
        nonlocal maxerr
        if not ss:return
        if any(len(s.branch.ids)>=ar.capacity for s in ss):raise RuntimeError('frame capacity')
        inactive=[(s,tuple(s.branch.ids),cache_digest(ar.branch_cache(s.branch)),s.branch.logits.clone()) for s in active.values() if s.index not in {a.index for a in ss}] if check else []
        ar.step([s.branch for s in ss],ts);metrics['forward_batches']+=1;metrics['forward_tokens']+=len(ss)
        if check:
            for s in ss:
                ref,_=model.full(PREFIX+tuple(s.branch.ids));maxerr=max(maxerr,(ref-s.branch.logits).abs().max().item());torch.testing.assert_close(ref,s.branch.logits,atol=3e-4,rtol=2e-5);metrics['logit_checks']+=1
            for s,ids,h,l in inactive:
                assert tuple(s.branch.ids)==ids and cache_digest(ar.branch_cache(s.branch))==h and torch.equal(s.branch.logits,l);metrics['inactive_checks']+=1
    def feed(items):
        for s,text in items:ar.reset(s.branch);s.message=[];s.status='READY'
        seqs=[encode(text) for _,text in items]
        if fast_prefill and items:
            nonlocal maxerr
            ss=[s for s,_ in items]
            ids={s.index for s in ss}
            inactive=[(s,tuple(s.branch.ids),cache_digest(ar.branch_cache(s.branch)),s.branch.logits.clone()) for s in active.values() if s.index not in ids] if check else []
            ar.prefill([s.branch for s in ss],seqs);metrics['forward_batches']+=1;metrics['forward_tokens']+=sum(map(len,seqs));metrics['prefill_batches']+=1;metrics['padded_frame_tokens']+=len(seqs)*max(map(len,seqs))-sum(map(len,seqs))
            if check:
                for s in ss:
                    ref,_=model.full(PREFIX+tuple(s.branch.ids));maxerr=max(maxerr,(ref-s.branch.logits).abs().max().item());torch.testing.assert_close(ref,s.branch.logits,atol=3e-4,rtol=2e-5);metrics['logit_checks']+=1
                for s,ids0,h,l in inactive:
                    assert tuple(s.branch.ids)==ids0 and cache_digest(ar.branch_cache(s.branch))==h and torch.equal(s.branch.logits,l);metrics['inactive_checks']+=1
            return
        for j in range(max(map(len,seqs),default=0)):
            pairs=[(s,seq[j]) for (s,_),seq in zip(items,seqs) if j<len(seq)];step([s for s,_ in pairs],[t for _,t in pairs])
    def normal(s):return frame(s.value,s.task[1][s.cursor] if s.cursor<len(s.task[1]) else '')
    def finish(s,status,reason=None):
        s.status=status;s.failure=reason;rows[s.index]=dict(task=s.task,status=status,trace=s.trace,final=s.final,failure=reason,cursor=s.cursor)
        ar.release(s.branch);del active[s.index];metrics['released']+=1
    def dispatch(s,command,tick):
        if s.cursor>=max_calls:finish(s,'FAIL','call_budget');return
        if not(len(command)==3 and command[0] in OPS and all(c in '0123456789' for c in command[1:])):finish(s,'FAIL','invalid_call');return
        s.pending=command;s.attempt+=1;s.status='WAIT';s.due=tick+1+(s.index+s.cursor+s.attempt)%3
        s.trace.append({'event':'call','command':command});metrics['attempts']+=1
    for tick in range(max_ticks):
        feeds=[]
        while next_id<len(tasks) and ar.free:
            i=next_id;next_id+=1;t=tasks[i];s=State(i,t,ar.spawn(str(i)),t[0]);active[i]=s;feeds.append((s,normal(s)));metrics['admitted']+=1
        for s in list(active.values()):
            if s.status!='WAIT' or s.due>tick:continue
            fault=faults[s.index].get(s.cursor,0)
            kind='permanent' if fault=='permanent' else 'transient' if s.attempt<=fault else None
            if kind:
                s.trace.append({'event':'error','kind':kind});s.error=kind;feeds.append((s,error_frame(s.pending,kind)))
            else:
                s.value=overrides[s.index].get(s.cursor,tool(s.pending));s.trace.append({'event':'result','value':s.value});s.cursor+=1;s.attempt=0;s.error=None;s.pending=None;feeds.append((s,normal(s)))
        feed(feeds)
        ready=[s for s in active.values() if s.status=='READY']
        if ready and any(s.status=='WAIT' for s in active.values()):metrics['wait_decode_overlap']+=1
        tokens=[]
        for s in ready:
            z=s.branch.logits;raw=int(z.argmax())
            if typed:
                legal=allowed(s.message,s.error is not None);chosen=legal[int(z[legal].argmax())];metrics['mask_changes']+=int(raw!=chosen)
            else:chosen=raw
            tokens.append(chosen)
        step(ready,tokens)
        for s,t in zip(ready,tokens):
            if t!=EOS:
                s.message.append(t)
                if len(s.message)>5:finish(s,'FAIL','message_limit')
                continue
            command=decode(s.message);s.message=[]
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
        if next_id==len(tasks) and not active:break
    for s in list(active.values()):finish(s,'FAIL','tick_budget')
    for i in range(next_id,len(tasks)):rows[i]=dict(task=tasks[i],status='FAIL',trace=[],final=None,failure='admission_tick_budget',cursor=0)
    assert all(r is not None for r in rows) and len(ar.free)==ar.slots and cache_digest(kv)==digest
    return rows,dict(metrics,peak_slots=ar.peak,slot_reuses=ar.reuses,reserved_private_bytes=ar.private_reserved_bytes(),max_logit_error=maxerr,ticks=tick+1,prefix_unchanged=True)
