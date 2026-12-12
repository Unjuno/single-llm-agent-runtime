"""Independent numerical checks and live v0.6/v0.7 behavioral comparison.

No timings here: benchmark_v07.py measures performance separately. The model
weights are frozen; these checks evaluate implementation equivalence, not new
model generalization. Run after prepare_artifacts.py and both native builds.
"""
import argparse
import hashlib
import json
import platform
from pathlib import Path
import random
import subprocess

import numpy as np
import torch

from agent_lab import Model
from benchmark_v06 import invoke, key
from eval_v05 import load_manifest, trace_oracle
from native_v06 import NativeDecoder as V06
from native_v07 import NativeDecoder as V07
from runtime_v05 import PREFIX
from runtime_v06 import FrameDecoder, run
from tune_n import ROOT, OPLIST

CHECKPOINT_SHA = '9d8c7790b20d08e24aa59389987bae03b5578dddeaea6fc8ef6bd57b0cd265ae'


def environment():
    cpu = next((line.split(':', 1)[1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines()
                if line.startswith('model name')), 'unknown')
    return {'cpu': cpu, 'python': platform.python_version(), 'torch': torch.__version__,
            'numpy': np.__version__, 'dtype': 'FP32', 'threads': torch.get_num_threads(),
            'clock': 'not fixed or measured', 'gpu': False,
            'compiler': subprocess.check_output(['c++', '--version'], text=True).splitlines()[0],
            'checkpoint_sha256': CHECKPOINT_SHA,
            'blas': 'Linux PyTorch libtorch_cpu.so exported LP64 sgemm_; implementation-specific ABI'}


def control_frames(seed=710732):
    rng = random.Random(seed)
    frames = [(f'C{value}{op}{argument}.', False)
              for value in range(10) for op in OPLIST for argument in range(10)]
    frames += [(f'C{value}.', False) for value in range(10)]
    frames += [(f'{error}{op}{a}{b}.', True)
               for error in 'E!' for op in OPLIST for a in range(10) for b in range(10)]
    conditional = set()
    while len(conditional) < 512:
        first, second = rng.sample(OPLIST, 2)
        conditional.add((f'C{rng.randrange(10)}?{rng.randrange(1, 10)}'
                         f'{first}{rng.randrange(10)}{second}{rng.randrange(10)}.', False))
    return frames + sorted(conditional)


def assert_equal(actual, expected, label):
    if actual != expected:
        raise AssertionError(label)


@torch.inference_mode()
def numeric_checks(model):
    rng = random.Random(77121)
    old = V06(model, max_batch=128, cache_entries=0, blas='torch-mkl')
    new = V07(model, max_batch=128, cache_entries=0, blas='torch-mkl')
    plain = V07(model, max_batch=128, cache_entries=0, blas='torch-mkl', prune_final=False)
    maximum_logits = maximum_kv = maximum_vs_v06 = 0.0
    frames = output_rows = continuation_rows = 0
    growth = []
    for batch_index, batch in enumerate((1, 7, 128, 3, 64)):
        sequences = [[rng.randrange(3, model.V) for _ in range(1 + (i * 3 + batch_index) % 14)]
                     for i in range(batch)]
        triples = [(slot, pos, token) for slot, seq in enumerate(sequences) for pos, token in enumerate(seq)]
        rng.shuffle(triples)  # Storage order does not define each slot's causal order.
        indices = {(slot, pos): row for row, (slot, pos, _) in enumerate(triples)}
        requested_slots = list(reversed(range(batch))) + [0]
        requested_rows = [indices[(slot, len(sequences[slot]) - 1)] for slot in requested_slots]
        ids = [x[2] for x in triples]
        slots = [x[0] for x in triples]
        positions = [x[1] for x in triples]
        for continuation in range(3):
            if continuation:
                ids = [rng.randrange(3, model.V) for _ in sequences]
                slots = list(range(batch))
                positions = [len(seq) for seq in sequences]
                requested_rows = requested_slots
                for sequence, token in zip(sequences, ids):
                    sequence.append(token)
                continuation_rows += len(ids)
            got = new.forward(ids, slots, positions, requested_rows)
            baseline = old.forward(ids, slots, positions, requested_rows)
            unpruned = plain.forward(ids, slots, positions, requested_rows)
            np.testing.assert_allclose(got, baseline, atol=3e-4, rtol=2e-5)
            np.testing.assert_allclose(got, unpruned, atol=3e-4, rtol=2e-5)
            maximum_vs_v06 = max(maximum_vs_v06, float(np.max(np.abs(got - baseline))))
            references = {}
            for slot, sequence in enumerate(sequences):
                logits, cache = model.full(PREFIX + tuple(sequence))
                references[slot] = logits.numpy()
                for layer, (key_cache, value_cache) in enumerate(cache):
                    for actual, expected in ((new.native_k, key_cache), (new.native_v, value_cache)):
                        actual = actual[layer, slot, :len(sequence)].reshape(len(sequence), model.K, model.D)
                        expected = expected[len(PREFIX):].numpy()
                        np.testing.assert_allclose(actual, expected, atol=3e-4, rtol=2e-5)
                        maximum_kv = max(maximum_kv, float(np.max(np.abs(actual - expected))))
                # Last-layer K/V must also survive the pruned prefill.
                for actual, expected in ((new.native_k, old.native_k), (new.native_v, old.native_v),
                                         (new.native_k, plain.native_k), (new.native_v, plain.native_v)):
                    np.testing.assert_allclose(actual[:, slot, :len(sequence)],
                                               expected[:, slot, :len(sequence)], atol=3e-4, rtol=2e-5)
            for row, slot in enumerate(requested_slots):
                np.testing.assert_allclose(got[row], references[slot], atol=3e-4, rtol=2e-5)
                maximum_logits = max(maximum_logits, float(np.max(np.abs(got[row] - references[slot]))))
            output_rows += len(requested_rows)
        frames += batch
        growth.append({'batch': batch, 'workspace_bytes': new.workspace_bytes(),
                       'workspace_growths': new.workspace_growths()})
    if growth[-1]['workspace_growths'] != growth[2]['workspace_growths']:
        raise AssertionError('shrinking batches unexpectedly grew the scratch workspace')
    new.close()
    plain.close()
    return {'distinct_ragged_sequences': frames, 'output_rows_checked': output_rows,
            'continuation_tokens_checked': continuation_rows, 'shapes': growth,
            'max_abs_logits_vs_unpacked_torch': maximum_logits,
            'max_abs_KV_vs_unpacked_torch': maximum_kv,
            'max_abs_logits_vs_native_v06': maximum_vs_v06,
            'absolute_tolerance': 3e-4, 'relative_tolerance': 2e-5,
            'reordered_input_rows': True, 'reordered_duplicate_output_rows': True,
            'all_layers_KV_compared': True}


def stress_fixture(count=1024, seed=871924):
    rng = random.Random(seed)
    tasks, faults, overrides = [], [], []
    for i in range(count):
        steps = []
        for _ in range(1 + i % 16):
            if rng.random() < .4:
                a, b = rng.sample(OPLIST, 2)
                steps.append(f'?{rng.randrange(1, 10)}{a}{rng.randrange(10)}{b}{rng.randrange(10)}')
            else:
                steps.append(rng.choice(OPLIST) + str(rng.randrange(10)))
        tasks.append((rng.randrange(10), tuple(steps)))
        fault = rng.choice([0, 0, 0, 1, 2, 3, 'permanent'])
        faults.append({rng.randrange(len(steps)): fault} if fault else {})
        overrides.append({rng.randrange(len(steps)): rng.randrange(10)} if i % 7 == 0 else {})
    return {'tasks': tasks, 'faults': faults, 'overrides': overrides}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'v07_verification.json')
    args = parser.parse_args()
    torch.set_num_threads(1)
    model = Model(ROOT / 'stories260K-v05.bin', CHECKPOINT_SHA)
    report = {'complete': False, 'environment': environment(), 'frames': {}, 'manifest': {}, 'stress': {}}

    def save():
        args.output.write_text(json.dumps(report, indent=2) + '\n')

    frames = control_frames()
    with V07(model, max_batch=128, cache_entries=0, coalesce=False, blas='torch-mkl') as new:
        got = new.resolve(frames)
    baseline = V06(model, max_batch=128, cache_entries=0, coalesce=False, blas='torch-mkl').resolve(frames)
    unpacked = FrameDecoder(model, max_batch=128, cache_entries=0, coalesce=False,
                            packed=False, skip_forced=False).resolve(frames)
    assert_equal(got, baseline, 'native v0.6 frame commands differ')
    assert_equal(got, unpacked, 'unpacked Torch frame commands differ')
    report['frames'] = {'distinct': len(frames), 'exact': len(frames), 'plain_final_exhaustive': 610,
                        'error_exhaustive': 1200, 'conditional_sample': 512, 'output_cache_disabled': True}
    print('control frames', len(frames), flush=True)
    report['numeric'] = numeric_checks(model)
    save()
    print('numerical checks', report['numeric']['output_rows_checked'], flush=True)

    for name, group in load_manifest()['sets'].items():
        baseline, old_metrics, _ = invoke(model, group, 64, 'cache', V06(model, 64, blas='torch-mkl'))
        with V07(model, 64, blas='torch-mkl') as decoder:
            rows, metrics, _ = invoke(model, group, 64, 'cache', decoder)
            scratch = decoder.workspace_bytes()
        assert_equal(rows, baseline, name + ': full trace/status/cursor differs')
        assert_equal(metrics['ticks'], old_metrics['ticks'], name + ': logical ticks differ')
        fs = group.get('faults', [{} for _ in rows])
        os = group.get('overrides', [{} for _ in rows])
        exact = sum((r['trace'], r['status'], r['final'], r['failure']) == trace_oracle(t, f, o)
                    for r, t, f, o in zip(rows, group['tasks'], fs, os))
        assert_equal(exact, len(rows), name + ': arithmetic/error oracle mismatch')
        report['manifest'][name] = {'tasks': len(rows), 'live_v06_identical': len(rows), 'oracle_exact': exact,
                                    'ticks': metrics['ticks'], 'scratch_bytes': scratch, 'metrics': metrics,
                                    'trace_sha256': hashlib.sha256(json.dumps([key(r) for r in rows], sort_keys=True).encode()).hexdigest()}
        save()
        print('manifest', name, len(rows), flush=True)

    fixture = stress_fixture()
    expected = [trace_oracle(t, f, o) for t, f, o in zip(fixture['tasks'], fixture['faults'], fixture['overrides'])]
    canonical = None
    for logical, physical, reverse in ((1024, 16, False), (1024, 64, False), (1024, 256, False),
                                       (32, 16, True), (1, 1, False)):
        group = {k: list(reversed(v)) if reverse else v for k, v in fixture.items()}
        with V07(model, physical, blas='torch-mkl') as decoder:
            rows, metrics = run(model, group['tasks'], slots=logical, faults=group['faults'],
                                overrides=group['overrides'], decoder=decoder, max_ticks=200000)
            scratch = decoder.workspace_bytes()
        if reverse:
            rows.reverse()
        commands = [key(row) for row in rows]
        if canonical is None:
            canonical = commands
        else:
            assert_equal(commands, canonical, 'logical/physical concurrency changed traces')
        exact = sum((r['trace'], r['status'], r['final'], r['failure']) == oracle
                    for r, oracle in zip(rows, expected))
        assert_equal(exact, len(rows), 'fresh stress oracle mismatch')
        report['stress'][f'{logical}/{physical}/{reverse}'] = {
            'logical_slots': logical, 'physical_batch': physical, 'reversed': reverse,
            'oracle_exact': exact, 'tasks': len(rows), 'scratch_bytes': scratch,
            'metrics': metrics, 'trace_sha256': hashlib.sha256(json.dumps(commands, sort_keys=True).encode()).hexdigest()}
        save()
        print('stress', logical, physical, reverse, exact, flush=True)
    report['stress_seed'] = 871924
    report['stress_fixture_sha256'] = hashlib.sha256(json.dumps(fixture, sort_keys=True).encode()).hexdigest()
    report['limitations'] = ('Synthetic bounded-frame protocol; equality on tested cases is not an all-input '
                             'FP32 proof. Fresh stress tasks are not guaranteed disjoint from historical training frames.')
    report['complete'] = True
    save()


if __name__ == '__main__':
    main()
