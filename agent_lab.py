"""Single frozen Llama2.c checkpoint; shared immutable prefix, private branches.
CPU FP32. No network, external tools, training, or performance measurement.
Run: python agent_lab.py
"""
from pathlib import Path
from dataclasses import dataclass, field
import hashlib, struct, json, platform
import torch
import torch.nn.functional as F
import numpy as np
import sentencepiece as spm

ROOT = Path(__file__).resolve().parent
WEIGHT_SHA = 'b0a507e7ad0f626624f17112325e66691f9076d622e1d3274d103d00299f2696'
TOK_SHA = 'dfff07d929db979913f166ec94a6f5ecad4c70cfed8eb5c9cbe7e464455e46f5'

def verify(path, sha):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != sha:
        raise ValueError(f"SHA-256 mismatch: {path}")
    return data

class Model:
    def __init__(self, checkpoint=None, sha256=None):
        if checkpoint is None:
            checkpoint, sha256 = ROOT/'stories260K.bin', WEIGHT_SHA
        elif sha256 is None:
            raise ValueError("A trusted SHA-256 is required for a custom checkpoint")
        raw = verify(Path(checkpoint), sha256)
        self.d,self.f,self.L,self.H,self.K,v,self.maxlen = struct.unpack_from('<7i',raw)
        self.V=abs(v); self.D=self.d//self.H; self.rep=self.H//self.K
        a=np.frombuffer(raw, dtype='<f4',offset=28).copy(); i=0
        def take(*shape):
            nonlocal i
            n=int(np.prod(shape)); out=torch.from_numpy(a[i:i+n].reshape(shape)); i+=n
            return out
        d,f,L,H,K,D,V=self.d,self.f,self.L,self.H,self.K,self.D,self.V
        self.emb=take(V,d); self.ratt=take(L,d)
        self.wq=take(L,H*D,d); self.wk=take(L,K*D,d); self.wv=take(L,K*D,d)
        self.wo=take(L,d,d); self.rffn=take(L,d)
        self.w1=take(L,f,d); self.w2=take(L,d,f); self.w3=take(L,f,d)
        self.rf=take(d)
        # Legacy llama2.c checkpoint stores unused RoPE tables after final RMS weight.
        take(self.maxlen,D//2); take(self.maxlen,D//2)
        self.cls=self.emb if v>0 else take(V,d)
        if i != len(a):
            raise ValueError(f"Checkpoint payload length mismatch: {i} != {len(a)}")
        self.inv=10000.0**(-torch.arange(0,D,2,dtype=torch.float32)/D)
        self.params=sum(x.numel() for x in (self.emb,self.ratt,self.wq,self.wk,self.wv,self.wo,self.rffn,self.w1,self.w2,self.w3,self.rf))+(0 if v>0 else self.cls.numel())
    def norm(self,x,w):
        return x*torch.rsqrt(x.square().mean(-1,keepdim=True)+1e-5)*w
    def rope(self,x,pos):
        # x: [tokens, heads, head_dim]; pos: [tokens]
        a=pos.float()[:,None,None]*self.inv[None,None,:]
        r,s=x[...,::2],x[...,1::2]
        return torch.stack((r*a.cos()-s*a.sin(),r*a.sin()+s*a.cos()),-1).flatten(-2)
    def project(self,x,l,pos):
        x=self.norm(x,self.ratt[l]); n=x.shape[0]
        q=self.rope(F.linear(x,self.wq[l]).view(n,self.H,self.D),pos)
        k=self.rope(F.linear(x,self.wk[l]).view(n,self.K,self.D),pos)
        v=F.linear(x,self.wv[l]).view(n,self.K,self.D)
        return q,k,v
    def finish(self,x,y,l):
        x=x+F.linear(y.reshape(-1,self.d),self.wo[l])
        z=self.norm(x,self.rffn[l]); return x+F.linear(F.silu(F.linear(z,self.w1[l]))*F.linear(z,self.w3[l]),self.w2[l])
    def full(self,ids):
        """Reference: ordinary causal full-sequence forward, no shared cache."""
        n=len(ids); assert 0<n<=self.maxlen
        x=self.emb[torch.tensor(ids)]; pos=torch.arange(n); cache=[]
        mask=torch.ones(n,n,dtype=torch.bool).tril()
        for l in range(self.L):
            q,k,v=self.project(x,l,pos); cache.append((k,v))
            kk=k.repeat_interleave(self.rep,dim=1); vv=v.repeat_interleave(self.rep,dim=1)
            scores=torch.einsum('thd,shd->hts',q,kk)/(self.D**.5)
            a=scores.masked_fill(~mask[None],-torch.inf).softmax(-1)
            y=torch.einsum('hts,shd->thd',a,vv)
            x=self.finish(x,y,l)
        return F.linear(self.norm(x,self.rf),self.cls)[-1],tuple(cache)
    def step(self,states,tokens):
        """One token per active branch. One batched weight application per layer.
        The prefix KV is read once logically, never appended to private caches.
        Temporary score/value tensors are not persistent KV storage.
        """
        assert len(states)==len(tokens)>0
        assert all(s.prefix is states[0].prefix for s in states)
        B=len(states); prefix=states[0].prefix
        pos=torch.tensor([len(prefix.ids)+len(s.ids) for s in states]); assert int(pos.max())<self.maxlen
        x=self.emb[torch.tensor(tokens)]
        lens=torch.tensor([len(s.ids)+1 for s in states]); S=int(lens.max()); P=len(prefix.ids)
        mask=torch.arange(S)[None,:]<lens[:,None]
        for l in range(self.L):
            q,k,v=self.project(x,l,pos)
            pk,pv=prefix.cache[l]
            # Per-branch GQA query shape [batch, KV heads, query groups, head dim].
            q=q.reshape(B,self.K,self.rep,self.D)
            sk=torch.zeros(B,S,self.K,self.D); sv=torch.zeros_like(sk)
            for b,s in enumerate(states):
                oldk,oldv=s.private[l]
                nk=torch.cat((oldk,k[b:b+1]),0); nv=torch.cat((oldv,v[b:b+1]),0)
                s.private[l]=(nk,nv); sk[b,:len(nk)]=nk; sv[b,:len(nv)]=nv
            ps=torch.einsum('bkgd,pkd->bkgp',q,pk)/(self.D**.5)
            ss=torch.einsum('bkgd,bskd->bkgs',q,sk)/(self.D**.5)
            ss=ss.masked_fill(~mask[:,None,None,:],-torch.inf)
            att=torch.cat((ps,ss),-1).softmax(-1)
            y=torch.einsum('bkgp,pkd->bkgd',att[...,:P],pv)+torch.einsum('bkgs,bskd->bkgd',att[...,P:],sv)
            x=self.finish(x,y,l)
        logits=F.linear(self.norm(x,self.rf),self.cls)
        for b,s in enumerate(states):
            s.ids.append(int(tokens[b])); s.logits=logits[b].clone()
        return logits

@dataclass(frozen=True)
class Prefix:
    ids: tuple
    cache: tuple
    logits: torch.Tensor

@dataclass
class Agent:
    name: str
    prefix: Prefix
    private: list
    ids: list=field(default_factory=list)
    generated: list=field(default_factory=list)
    status: str='READY'
    logits: torch.Tensor|None=None
    due: int|None=None
    pending: tuple|None=None
    observations: list=field(default_factory=list)

def cache_digest(cache):
    h=hashlib.sha256()
    for k,v in cache:
        h.update(k.contiguous().numpy().tobytes()); h.update(v.contiguous().numpy().tobytes())
    return h.hexdigest()

def run():
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    m=Model(); verify(ROOT/'tok512.model',TOK_SHA)
    tok=spm.SentencePieceProcessor(model_file=str(ROOT/'tok512.model'))
    context='Once upon a time, there was a little'
    prompts={'A':'girl named Lily.', 'B':'dog named Max.', 'C':'boy who liked to play.'}
    prefix_ids=tuple([tok.bos_id()]+tok.encode(context)); logits,c=m.full(prefix_ids)
    prefix=Prefix(prefix_ids,c,logits); digest=cache_digest(c)
    agents=[Agent(name,prefix,[(torch.empty(0,m.K,m.D),torch.empty(0,m.K,m.D)) for _ in range(m.L)],logits=logits.clone()) for name in prompts]
    events=[]; checks=0; max_error=0.; max_prob_error=0.; greedy_checks=0; isolation_checks=0; mixed_batch=0
    def check(s):
        nonlocal checks,max_error,max_prob_error
        ref,_=m.full(prefix.ids+tuple(s.ids)); diff=(ref-s.logits).abs().max().item(); prob=(ref.softmax(-1)-s.logits.softmax(-1)).abs().max().item()
        max_error=max(max_error,diff); max_prob_error=max(max_prob_error,prob); checks+=1
        torch.testing.assert_close(s.logits,ref,atol=1e-4,rtol=1e-5)
        return ref
    def feed(xs,seqs):
        nonlocal isolation_checks,mixed_batch
        for t in range(max(map(len,seqs),default=0)):
            selected=[(s,ids[t]) for s,ids in zip(xs,seqs) if t<len(ids)]
            active=[s for s,_ in selected]; active_names={s.name for s in active}
            others=[(s,tuple(s.ids),cache_digest(s.private),s.logits.clone()) for s in agents if s.name not in active_names]
            if len(active)>1 and len({len(s.ids) for s in active})>1: mixed_batch+=1
            m.step(active,[v for _,v in selected])
            for s in active: check(s)
            for s,ids,d,lo in others:
                assert tuple(s.ids)==ids and cache_digest(s.private)==d and torch.equal(s.logits,lo)
                isolation_checks+=1
            assert cache_digest(prefix.cache)==digest
    # Ragged prompt prefill.
    feed(agents,[tok.encode(p) for p in prompts.values()])
    # The runtime deliberately requests a local calculator at a specified decode step.
    # The pretrained story model is not instruction tuned and is NOT choosing tools.
    schedule={('A',2):(3,(2,3)),('A',5):(2,(3,9)),('B',4):(2,(7,4))}
    target=8
    for tick in range(40):
        for s in agents:
            if s.status=='WAIT_TOOL' and tick>=s.due:
                assert s.pending is not None
                answer=sum(s.pending); s.pending=None; observation=f'The answer was {answer}.'
                feed([s],[tok.encode(observation)]); s.observations.append(observation)
                s.status='READY'; events.append({'tick':tick,'agent':s.name,'event':'RESUME','observation':observation})
        active=[s for s in agents if s.status=='READY']; batch=[]
        for s in active:
            ref=check(s)
            def select(z):
                z=z.clone(); z[:3]=-torch.inf # suppress UNK/BOS/EOS for fixed-length structural test
                return int(z.argmax())
            v=select(s.logits); assert v==select(ref); greedy_checks+=1
            s.generated.append(v); batch.append([v])
        if active:
            feed(active,batch); events.append({'tick':tick,'agents':[s.name for s in active],'event':'DECODE','tokens':[z[0] for z in batch]})
        for s in active:
            if (s.name,len(s.generated)) in schedule:
                delay,operands=schedule[(s.name,len(s.generated))]; s.pending=operands; s.status='WAIT_TOOL'; s.due=tick+delay
                events.append({'tick':tick,'agent':s.name,'event':'WAIT_TOOL','due':s.due,'tool':'sum','operands':list(operands)})
            elif len(s.generated)==target:
                s.status='DONE'; events.append({'tick':tick,'agent':s.name,'event':'DONE'})
        if all(s.status=='DONE' for s in agents): break
    assert all(s.status=='DONE' and len(s.generated)==target for s in agents)
    assert len(agents[0].observations)==2 and len(agents[1].observations)==1 and not agents[2].observations
    assert all(s.prefix is prefix for s in agents)
    assert cache_digest(prefix.cache)==digest and mixed_batch>0 and isolation_checks>0
    assert all(len(s.ids)==len(s.private[0][0]) for s in agents)
    def nbytes(cache): return sum(x.numel()*x.element_size() for kv in cache for x in kv)
    report={'status':'PASS','model':'karpathy/tinyllamas/stories260K','parameters':m.params,'model_sha256':WEIGHT_SHA,'tokenizer_sha256':TOK_SHA,'environment':{'python':platform.python_version(),'torch':torch.__version__,'sentencepiece':spm.__version__,'device':'CPU','dtype':'float32','threads':1},'checks':{'logit_vector_comparisons':checks,'max_abs_logit_difference':max_error,'max_abs_probability_difference':max_prob_error,'greedy_token_agreements':greedy_checks,'inactive_branch_checks':isolation_checks,'mixed_length_batches':mixed_batch,'shared_prefix_unchanged':True,'all_agents_finished':True,'atol':1e-4,'rtol':1e-5},'prefix':{'text':context,'tokens':len(prefix_ids),'persistent_kv_bytes':nbytes(c)},'agents':[{'name':s.name,'prompt':prompts[s.name],'status':s.status,'generated_tokens':len(s.generated),'generated_tokens_only_text':tok.decode(s.generated),'full_branch_text':tok.decode(list(prefix.ids)+s.ids),'suffix_tokens':len(s.ids),'private_kv_bytes':nbytes(s.private),'observations':s.observations} for s in agents],'events':events,'limitations':['No autonomous model-driven tool calling; local sum tool calls and simulated wait ticks are scheduled by the test harness (not actual concurrent I/O).','No model training or performance measurements.','Greedy fixed-length test suppresses UNK/BOS/EOS.','Reference uses same parsed weights but independent full causal attention implementation; not cross-validated against upstream llama2.c executable.']}
    (ROOT/'results.json').write_text(json.dumps(report,indent=2,ensure_ascii=False))
    print(json.dumps(report,indent=2,ensure_ascii=False))

if __name__=='__main__':
    with torch.inference_mode(): run()
