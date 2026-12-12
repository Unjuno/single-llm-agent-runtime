"""Second-stage balanced comparator SFT using only training partition.
The validation partition identified a false-branch bias, particularly at equality.
Replay both protocols; emphasize single conditional frames and conditional continuations.
"""
from tune_n import *

def balanced_single(rng):
    while True:
        threshold=rng.randrange(1,10);kind=rng.randrange(4)
        if kind==0:v=threshold
        elif kind==1:v=threshold-1
        elif kind==2:v=rng.randrange(threshold,10)
        else:v=rng.randrange(threshold)
        a,b=rng.sample(OPLIST,2);t=(v,('?'+str(threshold)+a+str(rng.randrange(10))+b+str(rng.randrange(10)),))
        if partition(t)>=3:return t

def balanced_example(rng,t,mode):
    v,s=t;ids=list(PREFIX)+initial(t,mode);y=[-100]*len(ids)
    def append(xs,learn):ids.extend(xs);y.extend(xs if learn else [-100]*len(xs))
    for i,x in enumerate(s):
        c=choose(x,v);append(enc(c)+[EOS],True);v=tool(c)
        if i+1<len(s) and s[i+1][0]=='?' and rng.random()<.85:
            th=int(s[i+1][1]);v=rng.choice([th,th-1,rng.randrange(th,10),rng.randrange(th)])
        elif rng.random()<.35:v=rng.randrange(10)
        append(obs(v,s,i+1,mode),False)
    append(enc('F'+str(v))+[EOS],True);return ids[:-1],y[1:]

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--steps',type=int,default=1200);ap.add_argument('--batch',type=int,default=48);ap.add_argument('--threads',type=int,default=3);ap.add_argument('--seed',type=int,default=606);args=ap.parse_args()
    torch.set_num_threads(args.threads);torch.manual_seed(args.seed);rng=random.Random(args.seed);phase1=json.loads((ROOT/'n_training_phase1.json').read_text());net=Trainable(Model(ROOT/'stories260K-n-phase1.bin',phase1['checkpoint_sha256']));opt=torch.optim.AdamW(net.parameters(),lr=.0009,weight_decay=.01);start=time.monotonic();seen=set(phase1['train_task_hashes']);trace=[];counts=Counter();ck=ROOT/'stories260K-n.bin'
    for k in range(1,args.steps+1):
        # Dedicated short batches teach comparator; periodic replay retains longer histories.
        kind=rng.choices(['single','chain','replay'],[.48,.37,.15])[0];n=rng.randrange(2,9) if kind=='chain' else (0 if rng.random()<.08 else rng.randrange(1,9)) if kind=='replay' else 1;data=[]
        for b in range(args.batch):
            mode='C' if kind!='replay' or b%2==0 else 'P'
            if kind=='single':t=balanced_single(rng)
            else:t=task(rng,n,'train',cond=n>0 and (kind=='chain' or rng.random()<.35))
            seen.add(sig(t));counts[kind,mode,n]+=1;data.append(balanced_example(rng,t,mode))
        x,y=pack(data);opt.zero_grad(set_to_none=True);loss=F.cross_entropy(net(x).flatten(0,1),y.flatten(),ignore_index=-100);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.0);opt.step()
        if k==1 or k%100==0 or k==args.steps:trace.append([k,float(loss.detach())]);print('balance',k,round(float(loss.detach()),6),round(time.monotonic()-start,1),flush=True)
        if k%300==0 or k==args.steps:
            sha=net.save_legacy(ck);report={**phase1,'checkpoint_sha256':sha,'steps':phase1['steps']+k,'train_seconds':phase1['train_seconds']+time.monotonic()-start,'train_unique':len(seen),'train_task_hashes':sorted(seen),'phase2':dict(steps=k,seed=args.seed,batch_size=args.batch,threads=args.threads,learning_rate=.0009,trace=trace,train_counts={str(k):v for k,v in counts.items()},train_seconds=time.monotonic()-start,parent_sha256=phase1['checkpoint_sha256'])};(ROOT/'n_training.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':main()
