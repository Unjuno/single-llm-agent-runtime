"""Regression tests for exact cache, budgets, independent logical/microbatch limits."""
import json,random,unittest
import torch
from agent_lab import Model
from tune_n import ROOT, OPLIST
from runtime_v05 import run as baseline
from runtime_v06 import FrameDecoder, run
from benchmark_v06 import ref_frame
from eval_v05 import trace_oracle

class RuntimeV06Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1);cls.sha=json.loads((ROOT/'v05_training.json').read_text())['checkpoint_sha256'];cls.m=Model(ROOT/'stories260K-v05.bin',cls.sha)
    def test_cache_lru_and_coalescing(self):
        d=FrameDecoder(self.m,2,cache_entries=2);a=('C1a2.',False);b=('C2b3.',False);c=('C3d4.',False)
        out=d.resolve([a,a,b]);self.assertEqual(out,[ref_frame(self.m,*a),ref_frame(self.m,*a),ref_frame(self.m,*b)]);self.assertEqual(d.metrics['computed_frames'],2);self.assertEqual(d.metrics['coalesced'],1)
        d.resolve([a,c]);self.assertEqual(d.metrics['cache_hits'],1);self.assertEqual(d.metrics['evictions'],1);self.assertNotIn((tuple(__import__('runtime_v05').encode(b[0])),b[1]),d.cache)
        d.resolve([b]);self.assertEqual(d.metrics['computed_frames'],4);self.assertEqual(len(d.cache),2)
    def test_model_change_rejected(self):
        m=Model(ROOT/'stories260K-v05.bin',self.sha);d=FrameDecoder(m,2);m.emb=m.emb.clone();m.emb[0,0]+=1
        with self.assertRaisesRegex(ValueError,'model changed'):run(m,[(1,('a2',))],decoder=d)
    def test_prefix_change_rejected(self):
        d=FrameDecoder(self.m,1);k=d.prefix.cache[0][0]
        with torch.inference_mode():k[0,0,0]+=1
        with self.assertRaisesRegex(ValueError,'prefix changed'):run(self.m,[(1,('a2',))],decoder=d)
    def test_budget_and_faults(self):
        ts=[(i,('a2','?2b3d1','e4')) for i in range(4)];faults=[{0:1},{1:'permanent'},{0:3},{}];ovs=[{}, {}, {}, {0:7}];d=FrameDecoder(self.m,2)
        for tick in range(1,35):
            a,x=baseline(self.m,ts,slots=2,faults=faults,overrides=ovs,fast_prefill=True,max_ticks=tick)
            b,y=run(self.m,ts,slots=2,faults=faults,overrides=ovs,max_ticks=tick,decoder=d)
            self.assertEqual(a,b);self.assertEqual(x['ticks'],y['ticks'])
        for calls in [0,1,2,3]:
            a,_=baseline(self.m,ts,slots=2,faults=faults,overrides=ovs,fast_prefill=True,max_calls=calls);b,_=run(self.m,ts,slots=2,faults=faults,overrides=ovs,decoder=d,max_calls=calls);self.assertEqual(a,b)
    def test_microbatch_and_agent_isolation(self):
        from native_v06 import NativeDecoder
        if not (ROOT/'libnative_v06.so').exists():self.skipTest('native backend not built')
        rng=random.Random(601);ts=[(i%10,tuple(rng.choice(OPLIST)+str(rng.randrange(10)) for _ in range(i%5+1))) for i in range(129)];faults=[{0:i%4} for i in range(len(ts))];d=NativeDecoder(self.m,max_batch=7,blas='torch-mkl');a,x=run(self.m,ts,slots=129,faults=faults,decoder=d);b,y=run(self.m,ts,slots=129,faults=faults,decoder=NativeDecoder(self.m,max_batch=64,blas='torch-mkl'));self.assertEqual(a,b);self.assertEqual(x['ticks'],y['ticks']);self.assertLess(x['reserved_private_bytes'],y['reserved_private_bytes']);rev,_=run(self.m,list(reversed(ts)),slots=31,faults=list(reversed(faults)),decoder=d);self.assertEqual(a,list(reversed(rev)))
if __name__=='__main__':unittest.main(verbosity=2)
