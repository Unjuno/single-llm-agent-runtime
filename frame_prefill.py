"""Shared-prefix, ragged frame prefill in one batched causal forward.
CPU FP32. Padded positions are never part of a live branch's visible history.
"""
import torch
import torch.nn.functional as F
from runtime_v05 import DynamicArena

class PrefillArena(DynamicArena):
    @torch.inference_mode()
    def prefill(self,states,seqs):
        m=self.m;B=len(states);P=len(self.prefix.ids)
        if B==0 or B!=len(seqs) or len({s.slot for s in states})!=B:raise ValueError('invalid batch')
        for s in states:
            self.live(s)
            if s.ids:raise ValueError('prefill requires reset')
        lengths=torch.tensor([len(s) for s in seqs]);T=int(lengths.max())
        if int(lengths.min())<1 or T>self.capacity:raise ValueError('invalid frame length')
        slots=torch.tensor([s.slot for s in states]);pos=torch.arange(T);ids=torch.zeros(B,T,dtype=torch.long)
        for i,seq in enumerate(seqs):ids[i,:len(seq)]=torch.tensor(seq)
        x=m.emb[ids].reshape(B*T,m.d);pos_full=(pos+P).repeat(B);scale=m.D**-.5
        causal=pos[None,:]<=pos[:,None]
        valid=pos[None,:]<lengths[:,None]
        for l in range(m.L):
            q,k,v=m.project(x,l,pos_full);q=q.reshape(B,T,m.K,m.rep,m.D);k=k.reshape(B,T,m.K,m.D).permute(0,2,1,3);v=v.reshape(B,T,m.K,m.D).permute(0,2,1,3)
            self.k[l,slots,:,:T,:]=k;self.v[l,slots,:,:T,:]=v
            # Shared prefix GEMM: no batch-sized KV expansion.
            qp=q.permute(2,0,1,3,4).reshape(m.K,B*T*m.rep,m.D)
            ps=torch.bmm(qp,self.pk[l]).reshape(m.K,B,T,m.rep,P).permute(1,0,2,3,4)*scale
            qs=q.permute(0,2,1,3,4).reshape(B*m.K,T*m.rep,m.D);ks=k.reshape(B*m.K,T,m.D);vs=v.reshape(B*m.K,T,m.D)
            ss=torch.bmm(qs,ks.transpose(1,2)).reshape(B,m.K,T,m.rep,T)*scale
            ss=ss.masked_fill(~(causal[None,None,:,None,:]&valid[:,None,None,None,:]),-torch.inf)
            att=torch.cat((ps,ss),-1).softmax(-1)
            ap=att[...,:P].permute(1,0,2,3,4).reshape(m.K,B*T*m.rep,P)
            yp=torch.bmm(ap,self.pv[l]).reshape(m.K,B,T,m.rep,m.D).permute(1,0,2,3,4)
            ys=torch.bmm(att[...,P:].reshape(B*m.K,T*m.rep,T),vs).reshape(B,m.K,T,m.rep,m.D)
            y=(yp+ys).permute(0,2,1,3,4).reshape(B*T,m.H,m.D)
            x=m.finish(x,y,l)
        last=x.reshape(B,T,m.d)[torch.arange(B),lengths-1];logits=F.linear(m.norm(last,m.rf),m.cls)
        for i,s in enumerate(states):s.ids.extend(int(t) for t in seqs[i]);s.logits=logits[i].clone()
        return logits
