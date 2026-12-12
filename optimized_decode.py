"""Preallocated branch KV arena, grouped shared-prefix GEMM. CPU FP32."""
from dataclasses import dataclass, field
import torch
import torch.nn.functional as F

@dataclass
class Branch:
    name: str
    slot: int
    ids: list = field(default_factory=list)
    logits: torch.Tensor | None = None

class Arena:
    def __init__(self, model, prefix, slots, capacity, pack_prefix=False):
        self.m,self.prefix,self.slots,self.capacity=model,prefix,slots,capacity
        if slots<1 or not 1<=capacity<=model.maxlen-len(prefix.ids):raise ValueError('invalid capacity')
        self.k=torch.zeros(model.L,slots,model.K,capacity,model.D);self.v=torch.zeros_like(self.k)
        self.pack_prefix=pack_prefix
        self.pk=[k.permute(1,2,0) for k,_ in prefix.cache]
        self.pv=[v.permute(1,0,2) for _,v in prefix.cache]
        if pack_prefix:
            self.pk=[t.contiguous() for t in self.pk];self.pv=[t.contiguous() for t in self.pv]
        else:
            assert all(k.untyped_storage().data_ptr()==pk.untyped_storage().data_ptr() and v.untyped_storage().data_ptr()==pv.untyped_storage().data_ptr() for (k,v),pk,pv in zip(prefix.cache,self.pk,self.pv))
        self.branches=[];self.positions=torch.arange(capacity)
    def spawn(self,name):
        if len(self.branches)>=self.slots:raise ValueError('arena full')
        b=Branch(name,len(self.branches),logits=self.prefix.logits.clone());self.branches.append(b);return b
    def step(self,states,tokens):
        m=self.m;B=len(states);P=len(self.prefix.ids)
        if B!=len(tokens) or not B:raise ValueError('invalid batch')
        if len({s.slot for s in states})!=B or any(self.branches[s.slot] is not s for s in states):raise ValueError('invalid slots')
        slots=[s.slot for s in states];idx=torch.tensor(slots);contiguous=slots==list(range(slots[0],slots[0]+B));lengths=torch.tensor([len(s.ids) for s in states]);S=int(lengths.max())+1
        if S>self.capacity:raise ValueError('context full')
        pos=lengths+P;mask=self.positions[:S][None,:]<=lengths[:,None];x=m.emb[torch.tensor(tokens)];scale=m.D**-0.5
        for l in range(m.L):
            q,k,v=m.project(x,l,pos);self.k[l,idx,:,lengths,:]=k;self.v[l,idx,:,lengths,:]=v
            qg=q.reshape(B,m.K,m.rep,m.D);qp=qg.permute(1,0,2,3).reshape(m.K,B*m.rep,m.D)
            ps=torch.bmm(qp,self.pk[l]).reshape(m.K,B,m.rep,P).permute(1,0,2,3)*scale
            if contiguous:
                sk=self.k[l,slots[0]:slots[0]+B,:,:S,:].reshape(B*m.K,S,m.D)
                sv=self.v[l,slots[0]:slots[0]+B,:,:S,:].reshape(B*m.K,S,m.D)
            else:
                sk=self.k[l,:,:,:S,:].index_select(0,idx).reshape(B*m.K,S,m.D)
                sv=self.v[l,:,:,:S,:].index_select(0,idx).reshape(B*m.K,S,m.D)
            ss=torch.bmm(qg.reshape(B*m.K,m.rep,m.D),sk.transpose(1,2)).reshape(B,m.K,m.rep,S)*scale
            ss=ss.masked_fill(~mask[:,None,None,:],-torch.inf);att=torch.cat((ps,ss),-1).softmax(-1)
            ap=att[...,:P].permute(1,0,2,3).reshape(m.K,B*m.rep,P)
            yp=torch.bmm(ap,self.pv[l]).reshape(m.K,B,m.rep,m.D).permute(1,0,2,3)
            ys=torch.bmm(att[...,P:].reshape(B*m.K,m.rep,S),sv).reshape(B,m.K,m.rep,m.D)
            x=m.finish(x,yp+ys,l)
        logits=F.linear(m.norm(x,m.rf),m.cls)
        for i,s in enumerate(states):s.ids.append(int(tokens[i]));s.logits=logits[i].clone()
        return logits
    def branch_cache(self,s):
        n=len(s.ids);return tuple((self.k[l,s.slot,:,:n,:].permute(1,0,2),self.v[l,s.slot,:,:n,:].permute(1,0,2)) for l in range(self.m.L))
    def private_reserved_bytes(self):return (self.k.numel()+self.v.numel())*self.k.element_size()
    def prefix_extra_bytes(self):return sum(t.numel()*t.element_size() for t in self.pk+self.pv) if self.pack_prefix else 0
