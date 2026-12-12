"""v0.10 vs v0.9 strict_gate, with existing numerical/behavioral fixtures.
Use --prefix N, --history, --stress, or --ragged. Timings disable output caching.
The unchanged v09 comparator's 'v08' key denotes the v09 baseline here.
"""
import sys
import json
from pathlib import Path
import numpy as np
import torch
import benchmark_fused_v09 as b
import verify_fused_v09 as verify
from agent_lab import Model
from fused_prefix_v09 import FusedDecoder
from transposed_prefix_v10 import TransposedDecoder, ROOT
from runtime_v05 import PREFIX

SEED=101071

def decoders(stack,m,prefix,B,cache=False):
    opt=dict(max_batch=B,cache_entries=4096 if cache else 0,coalesce=cache)
    return [stack.enter_context(FusedDecoder(m,prefix,mode='strict_gate',**opt)),stack.enter_context(TransposedDecoder(m,prefix,**opt))]

class Candidate(TransposedDecoder):
    def __init__(self,model,prefix_ids=PREFIX,*,mode=None,**opts):
        super().__init__(model,prefix_ids,**opts)

class Baseline(FusedDecoder):
    def __init__(self,model,prefix_ids=PREFIX,*,grouped=True,**opts):
        super().__init__(model,prefix_ids,mode='strict_gate',**opts)

def ragged():
    # Reuse the reviewed independent reference checks with a new seed and
    # explicit v0.9 baseline. Redirect just the output file, not model paths.
    import inspect
    src=inspect.getsource(verify.main).replace("'v09_ragged_results.json'","'v10_ragged_results.json'")
    env=dict(vars(verify),SEED=SEED+1,MODES=('v09','v10'),PrefixDecoder=Baseline,FusedDecoder=Candidate)
    exec(src,env);env['main']()

if __name__=='__main__':
    if sys.argv[1:]==['--ragged']:
        ragged();raise SystemExit
    b.SEED=SEED;b.MODES=('v08','transposed');b.OUT=ROOT/'v10_results.json';b.decoders=decoders;b.FusedDecoder=Candidate
    # Existing suite parser resets mode and output for 'strict'; use original
    # mode to retain the two explicitly overridden comparison backends.
    sys.argv.extend(['--suite','original']);b.main()
