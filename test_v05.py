"""Small deterministic unit tests for grammar and bounded scheduling."""
import json, unittest
import torch
from agent_lab import Model
from tune_n import ROOT, OPLIST, EOS
from runtime_v05 import allowed, decode, run
from eval_v05 import dynamic_tests, trace_oracle

class RuntimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1);p=json.loads((ROOT/'v05_training.json').read_text());cls.model=Model(ROOT/'stories260K-v05.bin',p['checkpoint_sha256'])
    def test_grammar(self):
        def enumerate_messages(error):
            stack=[[]];out=set()
            while stack:
                msg=stack.pop();self.assertLessEqual(len(msg),3)
                for t in allowed(msg,error):
                    if t==EOS:out.add(decode(msg))
                    else:stack.append(msg+[t])
            return out
        healthy={f'{op}{a}{b}' for op in OPLIST for a in range(10) for b in range(10)}|{f'F{a}' for a in range(10)}
        self.assertEqual(enumerate_messages(False),healthy);self.assertEqual(enumerate_messages(True),{'Y','X'})
    def test_stale_slot_rejection(self):
        self.assertEqual(dynamic_tests(self.model)['stale_or_duplicate_rejected'],5)
    def test_retry_limits(self):
        t=(2,('a4','b3'))
        for fast in [False,True]:
            for fault in [0,1,2,3,'permanent']:
                rows,_=run(self.model,[t],slots=1,faults=[{0:fault}],fast_prefill=fast)
                tr,status,final,reason=trace_oracle(t,{0:fault});r=rows[0];self.assertEqual((r['trace'],r['status'],r['final'],r['failure']),(tr,status,final,reason))
    def test_scheduler_budget(self):
        tasks=[(i,('a1','b2')) for i in range(4)]
        rows,met=run(self.model,tasks,slots=1,max_ticks=1,fast_prefill=True)
        self.assertEqual(len(rows),4);self.assertEqual(rows[0]['failure'],'tick_budget');self.assertTrue(all(r['failure']=='admission_tick_budget' for r in rows[1:]));self.assertEqual(met['released'],1)
    def test_call_budget(self):
        rows,_=run(self.model,[(2,('a4','b3'))],slots=1,max_calls=0,fast_prefill=True)
        self.assertEqual(rows[0]['failure'],'call_budget');self.assertEqual(rows[0]['trace'],[])
if __name__=='__main__':unittest.main(verbosity=2)
