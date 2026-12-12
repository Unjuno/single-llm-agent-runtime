"""Frame-level SFT; new conditional/error frames held out by hash."""
import argparse, hashlib, json, random, time, platform
from collections import Counter
import torch
import torch.nn.functional as F
from tune_n import ROOT, OPLIST, PREFIX, EOS, choose
from tune_tools import Trainable, pack
from agent_lab import Model
from runtime_v05 import frame, encode, error_frame

def bucket(text):return int(hashlib.sha256(text.encode()).hexdigest()[:8],16)%5

def example(text,target):
    x=list(PREFIX)+encode(text);y=encode(target)+[EOS];return (x+y)[:-1],([-100]*len(x)+y)[1:]

def make_sample(rng):
    kind=rng.choices(['conditional','plain','error','final'],[.70,.16,.10,.04])[0]
    if kind=='final':v=rng.randrange(10);return frame(v),'F'+str(v),kind
    if kind=='plain':v=rng.randrange(10);s=rng.choice(OPLIST)+str(rng.randrange(10));return frame(v,s),choose(s,v),kind
    if kind=='error':
        while True:
            c=rng.choice(OPLIST)+str(rng.randrange(10))+str(rng.randrange(10));e=rng.choice(['transient','permanent']);f=error_frame(c,e)
            if bucket(f)!=0:return f,'Y' if e=='transient' else 'X',kind
    while True:
        th=rng.randrange(1,10);rel=rng.randrange(3)
        if rel==2 and th==9:continue
        v=rng.randrange(th) if rel==0 else th if rel==1 else rng.randrange(th+1,10)
        a,b=rng.sample(OPLIST,2);s='?'+str(th)+a+str(rng.randrange(10))+b+str(rng.randrange(10));f=frame(v,s)
        if bucket(f)!=0:return f,choose(s,v),kind

def validation(rng):
    items={}
    while len(items)<256:
        f,y,k=make_sample(rng)
        if k=='conditional':items[f]=y
    return list(items.items())

@torch.no_grad()
def dev_score(net,items):
    x,y=pack([example(f,y) for f,y in items]);lo=net(x);pred=lo.argmax(-1);mask=y!=-100
    return int(((pred==y)|~mask).all(-1).sum()),float(F.cross_entropy(lo.flatten(0,1),y.flatten(),ignore_index=-100))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--steps',type=int,default=1200);ap.add_argument('--batch',type=int,default=96);ap.add_argument('--threads',type=int,default=3);ap.add_argument('--seed',type=int,default=20261210);args=ap.parse_args()
    torch.set_num_threads(args.threads);torch.manual_seed(args.seed);rng=random.Random(args.seed);dev=validation(random.Random(59187));devset={f for f,_ in dev};parent=json.loads((ROOT/'n_training.json').read_text())['checkpoint_sha256'];net=Trainable(Model(ROOT/'stories260K-n.bin',parent));opt=torch.optim.AdamW(net.parameters(),lr=.00075,weight_decay=.01);counts=Counter();seen=set();trace=[];start=time.monotonic()
    baseline=dev_score(net,dev);print('dev baseline',baseline,flush=True)
    for k in range(1,args.steps+1):
        batch=[]
        while len(batch)<args.batch:
            f,y,kind=make_sample(rng)
            if f in devset:continue
            seen.add(f);counts[kind]+=1;batch.append(example(f,y))
        x,y=pack(batch);opt.zero_grad(set_to_none=True);loss=F.cross_entropy(net(x).flatten(0,1),y.flatten(),ignore_index=-100);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
        if k==1 or k%100==0 or k==args.steps:
            score,vl=dev_score(net,dev);trace.append(dict(step=k,loss=float(loss.detach()),dev_exact_teacher_forced=score,dev_n=len(dev),dev_loss=vl));print('train',k,round(float(loss.detach()),6),score,'/256',round(time.monotonic()-start,1),flush=True)
        if k%300==0 or k==args.steps:
            sha=net.save_legacy(ROOT/'stories260K-v05.bin');report=dict(checkpoint_sha256=sha,parent_sha256=parent,steps=k,seed=args.seed,batch_size=args.batch,threads=args.threads,learning_rate=.00075,seconds=time.monotonic()-start,trace=trace,dev_baseline=baseline,counts=dict(counts),unique_frames=len(seen),training_frame_hashes=sorted(hashlib.sha256(f.encode()).hexdigest() for f in seen),dev_frame_hashes=sorted(hashlib.sha256(f.encode()).hexdigest() for f in devset),heldout_bucket=0,torch=torch.__version__,python=platform.python_version(),dtype='FP32',training_context='single bounded C frame, not long chains')
            (ROOT/'v05_training.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':main()
