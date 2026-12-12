"""Reload v0.3 checkpoint, replay all recorded cases on the final no-copy arena."""
import json,torch,sentencepiece as spm
from pathlib import Path
from agent_lab import Model,verify,TOK_SHA
from tune_control import evaluate,run_batch
ROOT=Path(__file__).resolve().parent

def main():
    torch.set_num_threads(2)
    r=json.loads((ROOT/'control_results.json').read_text());m=Model(ROOT/'stories260K-control.bin',r['checkpoint_sha256']);verify(ROOT/'tok512.model',TOK_SHA);tok=spm.SentencePieceProcessor(model_file=str(ROOT/'tok512.model'))
    results={}
    for name,expected in [*r['heldout'].items(),('intervention',r['intervention'])]:
        tasks=[tuple(x['task']) for x in expected['rows']]
        overrides=[x['observations'] for x in expected['rows']] if name=='intervention' else None
        actual=evaluate(m,tok,tasks,overrides)
        assert actual==expected,name
        results[name]={'n':actual['n'],'success':actual['success'],'identical_rows':True}
    demo,checks=run_batch(m,tok,[tuple(x['task']) for x in r['demo']],check=True);assert demo==r['demo']
    result={'checkpoint_sha256':r['checkpoint_sha256'],'replay':results,'checks':checks,'notes':'Final no-copy prefix arena; original SFT evaluation ran packed-prefix arena. Equality of all saved rows, not bitwise equality of logits.'}
    (ROOT/'control_validation.json').write_text(json.dumps(result,indent=2));print(result)
if __name__=='__main__':main()
