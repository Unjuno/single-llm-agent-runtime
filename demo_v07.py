"""Run N independent bounded tool loops using one fixed small model.

This demonstration uses only synthetic digit-arithmetic tools. Plans and error
types are provided by the runtime; the model generates command tokens.
"""
import argparse
import json
import random
import time

import torch

from agent_lab import Model
from eval_v05 import trace_oracle
from native_v07 import NativeDecoder
from runtime_v06 import run
from tune_n import ROOT, OPLIST

SHA = '9d8c7790b20d08e24aa59389987bae03b5578dddeaea6fc8ef6bd57b0cd265ae'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--agents', type=int, default=64)
    parser.add_argument('--microbatch', type=int, default=16)
    parser.add_argument('--steps', type=int, default=8)
    parser.add_argument('--blas', choices=['system', 'torch-mkl'], default='system')
    parser.add_argument('--no-cache', action='store_true')
    args = parser.parse_args()
    if args.agents < 1 or args.microbatch < 1 or not 0 <= args.steps <= 256:
        parser.error('positive agents/microbatch and 0..256 steps required')
    torch.set_num_threads(1)
    model = Model(ROOT / 'stories260K-v05.bin', SHA)
    rng = random.Random(7607)
    tasks = [(rng.randrange(10), tuple(rng.choice(OPLIST) + str(rng.randrange(10))
                                     for _ in range(args.steps))) for _ in range(args.agents)]
    faults = [{0: 1} if args.steps and i % 5 == 0 else {} for i in range(args.agents)]
    started = time.perf_counter()
    with NativeDecoder(model, max_batch=args.microbatch,
                       cache_entries=0 if args.no_cache else 4096,
                       coalesce=not args.no_cache, blas=args.blas) as decoder:
        rows, metrics = run(model, tasks, slots=args.agents, faults=faults,
                            decoder=decoder, max_ticks=200000)
        scratch_bytes = decoder.workspace_bytes()
    elapsed = time.perf_counter() - started
    exact = sum((row['trace'], row['status'], row['final'], row['failure']) == trace_oracle(task, fault)
                for row, task, fault in zip(rows, tasks, faults))
    print(json.dumps({'agents': args.agents, 'physical_microbatch': args.microbatch,
                      'steps_per_plan': args.steps, 'oracle_exact': exact,
                      'wall_seconds_single_demo_not_benchmark': elapsed,
                      'native_scratch_bytes': scratch_bytes, 'metrics': metrics,
                      'first_agent_trace': rows[0]['trace']}, indent=2))
    if exact != len(tasks):
        raise SystemExit('One or more task traces differed from the independent oracle')


if __name__ == '__main__':
    main()
