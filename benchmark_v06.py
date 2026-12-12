"""Paired evaluation and reproducible optimization ablation. Offline CPU only."""
import argparse,json,random,statistics,time,platform,hashlib
import torch
from agent_lab import Model
from tune_n import ROOT, OPLIST
from eval_v05 import load_manifest,score
from runtime_v05 import run as baseline,encode,allowed,EOS,PREFIX
from runtime_v06 import run,FrameDecoder

def key(r):return r['trace'],r['status'],r['final'],r['failure'],r['cursor']
def ref_frame(m,text,error):
    ids=list(PREFIX)+encode(text);msg=[]
    while True:
        legal=allowed(msg,error);z,_=m.full(tuple(ids));t=legal[int(z[legal].argmax())]
        if t==EOS:return tuple(msg)
        msg.append(t);ids.append(t)

def fixtures():
    rng=random.Random(83106)
    high=[(i%10,tuple(rng.choice(('a1','b2','c3','d4','e5','g6')) for _ in range(32))) for i in range(128)]
    low=[];used=set()
    while len(low)<128:
        v=rng.randrange(10);a,b=rng.sample(OPLIST,2);s='?'+str(rng.randrange(1,10))+a+str(rng.randrange(10))+b+str(rng.randrange(10));t=(v,(s,))
        if t not in used:used.add(t);low.append(t)
    return {'repeat32':{'tasks':high},'distinct1':{'tasks':low}}

def invoke(m,g,slots,mode,decoder=None):
    common=dict(slots=slots,faults=g.get('faults'),overrides=g.get('overrides'),max_ticks=max(10000,sum(32*(len(t[1])+1) for t in g['tasks'])))
    t=time.perf_counter()
    if mode=='v05':r,met=baseline(m,g['tasks'],fast_prefill=True,**common)
    else:
        options={'cache_entries':0,'coalesce':False,'packed':False,'skip_forced':False,'jump':False}
        if mode in ('skip','packed','coalesced','cache','warm'):options.update(skip_forced=True,jump=True)
        if mode in ('packed','coalesced','cache','warm'):options.update(packed=True)
        if mode in ('coalesced','cache','warm'):options.update(coalesce=True)
        if mode in ('cache','warm'):options.update(cache_entries=4096)
        r,met=run(m,g['tasks'],decoder=decoder,**common,**options)
    return r,met,time.perf_counter()-t

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--trials',type=int,default=3);ap.add_argument('--threads',type=int,default=1);ap.add_argument('--quick',action='store_true');a=ap.parse_args();torch.set_num_threads(a.threads)
    sha=json.loads((ROOT/'v05_training.json').read_text())['checkpoint_sha256'];m=Model(ROOT/'stories260K-v05.bin',sha);sets=load_manifest()['sets'];rng=random.Random(106)
    report={'checkpoint_sha256':sha,'cpu':next(l.split(':',1)[1].strip() for l in open('/proc/cpuinfo') if l.startswith('model name')),'torch':torch.__version__,'python':platform.python_version(),'threads':a.threads,'dtype':'FP32','clock':'not fixed or measured','trials':a.trials,'equivalence':{},'benchmarks':{},'quick':a.quick,'note':'Timing includes decoder construction and hash checks except warm cache; model load and scoring excluded. Tool calls pure and synthetic wait ticks.'}
    def save(): (ROOT/'v06_results.json').write_text(json.dumps(report,indent=2))
    fs=[]
    for _ in range(128 if a.quick else 512):
        v=rng.randrange(10);x,y=rng.sample(OPLIST,2);fs.append((f'C{v}?{rng.randrange(1,10)}{x}{rng.randrange(10)}{y}{rng.randrange(10)}.',False))
    fs += [(f'C{v}{op}{w}.',False) for v in range(10) for op in OPLIST for w in range(10)]
    fs += [(f'C{v}.',False) for v in range(10)] + [(f'{e}{op}{v}{w}.',True) for e in 'E!' for op in OPLIST for v in range(10) for w in range(10)]
    if a.quick:fs=fs[:128]+fs[128::8]
    dec=FrameDecoder(m,max_batch=64,cache_entries=128);out=dec.resolve(fs);agree=sum(x==ref_frame(m,*f) for f,x in zip(fs,out));assert agree==len(fs),(agree,len(fs));report['independent_frame_checks']={'agreement':agree,'n':len(fs),'unique':len(set(fs)),'metrics':dict(dec.metrics)};save();print('independent frames',agree,len(fs),flush=True)
    for name in ['boundary','retry_once','retry_twice','permanent','budget','counterfactual','dynamic512','long32','long128','long256']:
        g=sets[name];g={k:v[:(8 if name.startswith('long') else 64)] if isinstance(v,list) else v for k,v in g.items()} if a.quick else g
        r,met,_=invoke(m,g,64,'v05');s,mt,_=invoke(m,g,64,'cache');assert r==s and met['ticks']==mt['ticks'],name
        z=score(s,g,g.get('overrides'));report['equivalence'][name]={'tasks':len(r),'identical':len(r),'exact_oracle':z['exact'],'ticks':mt['ticks'],'metrics':mt,'trace_sha256':hashlib.sha256(json.dumps([key(x) for x in s],sort_keys=True).encode()).hexdigest()};save();print('equivalence',name,len(r),z['exact'],flush=True)
    g=sets['dynamic512'];g={k:v[:128] for k,v in g.items()};workloads={'dynamic128':g,**fixtures()}
    for name,work in workloads.items():
        for slots in ([8,32,128] if name=='dynamic128' else [32,128]):
            modes=['v05','skip','packed','coalesced','cache','warm'] if name=='dynamic128' and slots==32 else ['v05','cache','warm']
            canonical,base_metrics,_=invoke(m,work,slots,'v05');warm=FrameDecoder(m,max_batch=slots);w,_,_=invoke(m,work,slots,'warm',warm);assert canonical==w
            samples={k:[] for k in modes};metrics={}
            for trial in range(a.trials):
                order=modes[trial%len(modes):]+modes[:trial%len(modes)]
                for mode in order:
                    rows,mt,elapsed=invoke(m,work,slots,mode,warm if mode=='warm' else None);assert rows==canonical and mt['ticks']==base_metrics['ticks'];samples[mode].append(elapsed);metrics[mode]=mt
            med={k:statistics.median(v) for k,v in samples.items()};report['benchmarks'][f'{name}/{slots}']={'tasks':len(canonical),'samples_seconds':samples,'median_seconds':med,'speedup':{k:med['v05']/v for k,v in med.items()},'metrics':metrics,'all_traces_identical':True};save();print('benchmark',name,slots,{k:round(v,3) for k,v in med.items()},flush=True)
    report['complete']=True;save()
if __name__=='__main__':main()
