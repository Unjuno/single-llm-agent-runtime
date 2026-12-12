"""Reload the raw tuned checkpoint and test the effect of interventions on observations."""
from pathlib import Path
import json, torch, sentencepiece as spm
from agent_lab import Model,verify,TOK_SHA
from tune_tools import split,run_batch,evaluate,tool_value
ROOT=Path(__file__).resolve().parent

def main():
    torch.set_num_threads(2)
    report=json.loads((ROOT/'tuning_results.json').read_text())
    model=Model(ROOT/'stories260K-tools.bin',report['tuned_sha256'])
    verify(ROOT/'tok512.model',TOK_SHA)
    tok=spm.SentencePieceProcessor(model_file=str(ROOT/'tok512.model'))
    _,test=split(); reloaded=evaluate(model,tok,test)
    assert reloaded['rows']==report['tuned_test']['rows'], 'Reload differs from in-memory evaluation'
    # Explicitly falsify observation in a controlled test; normal execution never does this.
    # All alternate values are valid result-domain integers, distinct from the true tool result.
    rows=[]
    for start in range(0,len(test),10):
        items=test[start:start+10]
        alternates=[(tool_value(*item)+7)%19 for item in items]
        rows.extend(run_batch(model,tok,items,observation_override=alternates)[0])
    out={'checkpoint_sha256_verified':True,'reload_matches_original':True,'heldout':len(test),'reloaded_end_to_end':reloaded['end_to_end'],'counterfactual_observation':{'n':len(rows),'follows_observation':sum(r['final']==str(r['observation']) for r in rows),'reports_true_result':sum(r['final_correct'] for r in rows),'correct_calls':sum(r['call_correct'] for r in rows),'rows':rows},'limitation':'Controlled intervention, not a normal tool response. This probes observation dependence in a small fixed-template domain, not general reasoning.'}
    (ROOT/'checkpoint_validation.json').write_text(json.dumps(out,indent=2))
    print({k:v for k,v in out.items() if k!='counterfactual_observation'})
    print({k:v for k,v in out['counterfactual_observation'].items() if k!='rows'})
if __name__=='__main__': main()
