"""Independent full-forward numerical comparison, all v0.5 tasks, and native ablations."""
import argparse, hashlib, json, random, statistics, time, platform, subprocess
import numpy as np
import torch
from agent_lab import Model, cache_digest
from tune_n import ROOT, OPLIST
from runtime_v05 import PREFIX, encode
from runtime_v06 import FrameDecoder
from native_v06 import NativeDecoder
from benchmark_v06 import invoke, fixtures, key, ref_frame
from eval_v05 import load_manifest, score

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--trials',type=int,default=5);ap.add_argument('--threads',type=int,default=1);ap.add_argument('--quick',action='store_true');a=ap.parse_args();torch.set_num_threads(a.threads)
    sha=json.loads((ROOT/'v05_training.json').read_text())['checkpoint_sha256'];m=Model(ROOT/'stories260K-v05.bin',sha);sets=load_manifest()['sets'];rng=random.Random(260006)
    report={'checkpoint_sha256':sha,'cpu':next(l.split(':',1)[1].strip() for l in open('/proc/cpuinfo') if l.startswith('model name')),'torch':torch.__version__,'numpy':np.__version__,'python':platform.python_version(),'compiler':subprocess.check_output(['c++','--version'],text=True).splitlines()[0],'threads':a.threads,'dtype':'FP32','blas':'torch-mkl LP64 sgemm_ exported by this build; system CBLAS is a portability fallback','clock':'not fixed or measured','trials':a.trials,'equivalence':{},'benchmarks':{},'quick':a.quick,'note':'Cold timing includes decoder initialization and hash checks, warm excludes construction. Model load, compile and scoring excluded. Synthetic tool waits, no GPU.'}
    def save(): (ROOT/'native_v06_results.json').write_text(json.dumps(report,indent=2))
    # Compare every ordinary and error frame, plus randomly selected condition frames.
    fs=[(f'C{v}{op}{w}.',False) for v in range(10) for op in OPLIST for w in range(10)]
    fs += [(f'C{v}.',False) for v in range(10)] + [(f'{e}{op}{v}{w}.',True) for e in 'E!' for op in OPLIST for v in range(10) for w in range(10)]
    for _ in range(512):
        v=rng.randrange(10);x,y=rng.sample(OPLIST,2);fs.append((f'C{v}?{rng.randrange(1,10)}{x}{rng.randrange(10)}{y}{rng.randrange(10)}.',False))
    fs=list(dict.fromkeys(fs));d=NativeDecoder(m,max_batch=128,cache_entries=256,blas='torch-mkl');out=d.resolve(fs);ref=FrameDecoder(m,max_batch=128,cache_entries=0,coalesce=False,packed=False,skip_forced=False).resolve(fs);assert out==ref;report['frame_checks']={'n':len(fs),'native_equals_unpacked_torch':len(fs),'exhaustive_normal':610,'exhaustive_error':1200,'sampled_conditional':len(fs)-1810,'head_logits':d.metrics['head_logits']};print('frames',len(fs),flush=True);save()
    # Independent random token sequences with mixed ragged lengths, full logits and every KV layer.
    maxlog=maxkv=0.;count=0
    for rep in range(8):
        seqs=[[rng.randrange(3,m.V) for i in range(rng.randrange(1,15))] for j in range(16)];ids=[];slots=[];pos=[];last=[]
        for i,s in enumerate(seqs):ids+=s;slots+=[i]*len(s);pos+=list(range(len(s)));last.append(len(ids)-1)
        z=d.forward(ids,slots,pos,last)
        for j,s in enumerate(seqs):
            ref,kv=m.full(PREFIX+tuple(s));np.testing.assert_allclose(ref.numpy(),z[j],atol=3e-4,rtol=2e-5);maxlog=max(maxlog,float(np.max(np.abs(ref.numpy()-z[j]))));count+=1
            for l,(k,v) in enumerate(kv):
                for native,expected in ((d.native_k,k),(d.native_v,v)):
                    x=native[l,j,:len(s)].reshape(len(s),m.K,m.D);y=expected[len(PREFIX):].numpy();np.testing.assert_allclose(x,y,atol=3e-4,rtol=2e-5);maxkv=max(maxkv,float(np.max(np.abs(x-y))))
    report['numeric']={'random_frames':count,'max_abs_logits':maxlog,'max_abs_KV':maxkv};save();print('numeric',report['numeric'],flush=True)
    # Baseline stored v0.5 results (full same manifest); additionally run paired actual Torch comparator on a subset.
    stored=json.loads((ROOT/'v05_eval.json').read_text());follow=json.loads((ROOT/'v05_followup.json').read_text())
    for name,g in sets.items():
        r,met,_=invoke(m,g,64,'cache',NativeDecoder(m,max_batch=64,blas='torch-mkl'))
        if name=='dynamic512':previous=follow['concurrency']['32']['rows']
        elif name=='counterfactual':previous=None
        else:previous=stored.get('groups',{}).get(name,{}).get('rows')
        if previous is None:
            previous,_,_=invoke(m,g,64,'v05')
        assert [key(x) for x in r]==[key(x) for x in previous],name
        z=score(r,g,g.get('overrides'));report['equivalence'][name]={'tasks':len(r),'identical':len(r),'exact_oracle':z['exact'],'metrics':met,'trace_sha256':hashlib.sha256(json.dumps([key(x) for x in r],sort_keys=True).encode()).hexdigest()};save();print('equivalence',name,len(r),z['exact'],flush=True)
    # Paired timings: no reuse across trials except explicitly named warm mode.
    g=sets['dynamic512'];g={k:v[:128] for k,v in g.items()};workloads={'dynamic128':g,**fixtures()}
    for name,work in workloads.items():
        for slots in ([8,32,128] if name=='dynamic128' else [32,128]):
            modes=['v05','torch_cache','native_full','native_compact','native_no_cache','native_system','native_warm'] if name=='dynamic128' and slots==32 else ['v05','torch_cache','native_compact','native_warm']
            reference,base_metrics,_=invoke(m,work,slots,'v05');warm=NativeDecoder(m,max_batch=slots,blas='torch-mkl');w,_,_=invoke(m,work,slots,'cache',warm);assert reference==w
            samples={k:[] for k in modes};metrics={}
            for trial in range(a.trials):
                order=modes[trial%len(modes):]+modes[:trial%len(modes)]
                for mode in order:
                    st=time.perf_counter()
                    if mode=='v05':rows,mt,_=invoke(m,work,slots,'v05')
                    elif mode=='torch_cache':rows,mt,_=invoke(m,work,slots,'cache')
                    else:
                        if mode=='native_warm':d=warm
                        else:d=NativeDecoder(m,max_batch=slots,blas='system' if mode=='native_system' else 'torch-mkl',compact_head=mode!='native_full',cache_entries=0 if mode=='native_no_cache' else 4096,coalesce=mode!='native_no_cache')
                        rows,mt,_=invoke(m,work,slots,'cache',d)
                    elapsed=time.perf_counter()-st;assert rows==reference and mt['ticks']==base_metrics['ticks'];samples[mode].append(elapsed);metrics[mode]=mt
            med={k:statistics.median(v) for k,v in samples.items()};report['benchmarks'][f'{name}/{slots}']={'tasks':len(reference),'samples_seconds':samples,'median_seconds':med,'speedup':{k:med['v05']/v for k,v in med.items()},'metrics':metrics,'all_traces_identical':True};save();print('bench',name,slots,{k:round(v,4) for k,v in med.items()},flush=True)
    report['complete']=True;save()
if __name__=='__main__':main()
