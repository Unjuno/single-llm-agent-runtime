"""Paired v0.7 performance measurements, separate from correctness evaluation.

Primary endpoint: dynamic128, 32 logical/physical slots, persistent decoder,
output cache and duplicate coalescing both disabled. Fixed nine paired trials
by default; no optional stopping. PASS requires median paired speedup >=1.05
and the exploratory paired-bootstrap 95% lower bound >1.00. This is a measured
host/workload decision, not a calibrated hardware-independent confidence claim.
"""
import argparse
import ctypes as C
import hashlib
import json
import math
import os
from pathlib import Path
import random
import statistics
import time

import numpy as np
import torch

from agent_lab import Model
from benchmark_v06 import fixtures, invoke
from eval_v05 import load_manifest
from native_v06 import NativeDecoder as V06, ptr
from native_v07 import NativeDecoder as V07
from runtime_v05 import allowed, encode
from tune_n import ROOT
from verify_v07 import CHECKPOINT_SHA, control_frames, environment


def summary(values):
    return {'median': statistics.median(values), 'min': min(values), 'max': max(values)}


def paired_result(baseline, candidate):
    ratios = [old / new for old, new in zip(baseline, candidate)]
    rng = random.Random(73217)
    boot = sorted(statistics.median(rng.choices(ratios, k=len(ratios))) for _ in range(5000))
    lo, hi = boot[125], boot[4874]
    median = statistics.median(ratios)
    decision = 'PASS' if median >= 1.05 and lo > 1.0 else 'FAIL' if median <= 1.0 and hi < 1.0 else 'UNCERTAIN'
    return {'paired_speedups': ratios, 'median_paired_speedup': median,
            'exploratory_bootstrap95': [lo, hi], 'decision': decision,
            'caveat': 'Fixed observed paired samples; excludes uncontrolled clock, host load and cross-machine uncertainty.'}


def rotate(items, index):
    offset = index % len(items)
    order = items[offset:] + items[:offset]
    return list(reversed(order)) if index % 2 else order


def raw_kernel(decoder, sequences, decode):
    """Construct a constant C-call argument block outside the timed loop."""
    tokens, slots, positions, outputs = [], [], [], []
    for slot, sequence in enumerate(sequences):
        tokens.extend(sequence)
        slots.extend([slot] * len(sequence))
        positions.extend(range(len(sequence)))
        outputs.append(len(tokens) - 1)
    decoder.forward(tokens, slots, positions, outputs)
    if decode:
        tokens = [sequence[-1] for sequence in sequences]
        slots = list(range(len(sequences)))
        positions = [len(sequence) for sequence in sequences]
        outputs = list(range(len(sequences)))
    arrays = [np.asarray(x, dtype=np.int32) for x in (tokens, slots, positions, outputs)]
    head = np.ascontiguousarray(decoder.arrays[8][sorted(allowed([], False))])
    result = np.empty((len(outputs), len(head)), dtype=np.float32)
    args = (C.byref(decoder.cfg), C.byref(decoder.weights_native), decoder.gemm, len(tokens),
            *(ptr(a) for a in arrays), len(outputs), ptr(head), len(head),
            ptr(decoder.native_k), ptr(decoder.native_v), ptr(result))
    if isinstance(decoder, V07):
        args = (decoder._workspace, *args, int(decoder.prune_final))
        function = decoder.lib.forward_frames_v07
    else:
        function = decoder.lib.forward_frames

    def call():
        return function(*args)

    # Keep numpy storage, not only ctypes addresses, alive for every timed call.
    call.storage = arrays, head, result, decoder
    return call, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trials', type=int, default=9)
    parser.add_argument('--output', type=Path, default=ROOT / 'v07_benchmark.json')
    args = parser.parse_args()
    if args.trials < 7:
        parser.error('Use at least seven fixed paired trials')
    affinity = {'status': 'unavailable'}
    try:
        available = sorted(os.sched_getaffinity(0))
        os.sched_setaffinity(0, {available[0]})
        affinity = {'status': 'pinned', 'cpu_index': available[0],
                    'available_cpus_before': available}
    except (OSError, AttributeError) as exc:
        affinity = {'status': 'unavailable', 'reason': type(exc).__name__}
    torch.set_num_threads(1)
    model = Model(ROOT / 'stories260K-v05.bin', CHECKPOINT_SHA)
    report = {'complete': False, 'benchmark_revision': 2, 'environment': environment(), 'affinity': affinity, 'trials': args.trials,
              'stopping_rule': 'fixed sample count selected before timing; no optional stopping',
              'primary_endpoint': 'dynamic128/32/no_cache',
              'primary_threshold': 'median paired speedup >=1.05 and exploratory bootstrap95 lower >1.0',
              'timing_notes': 'Model load, compile, fixture setup and result comparison excluded. No profiler. '
                              'Cold includes decoder setup/hash checks; persistent includes run hash checks but excludes construction. '
                              'Output cache disabled where named. Tool waits are logical synthetic ticks. '
                              'Revision 2 also records process CPU time and uses >=0.1-second calibrated kernel blocks '
                              'to reduce short-interval scheduler noise; earlier measurements are retained separately.',
              'kernels': {}, 'runtime': {}, 'initialization': {}}

    def save():
        args.output.write_text(json.dumps(report, indent=2) + '\n')

    # Kernel ablation: identical prepared arrays and BLAS, no Python validation,
    # token selection, cache lookup, trace building, or decoder construction.
    conditional = control_frames()[-512:]
    for kind in ('prefill', 'decode'):
        for batch in (1, 32, 128):
            sequences = [encode(text) for text, _ in conditional[:batch]]
            decoders = {'v06': V06(model, batch, blas='torch-mkl'),
                        'workspace': V07(model, batch, blas='torch-mkl', prune_final=False),
                        'pruned': V07(model, batch, blas='torch-mkl', prune_final=True)}
            functions = {name: raw_kernel(decoder, sequences, kind == 'decode')
                         for name, decoder in decoders.items()}
            for function, _ in functions.values():
                if function() != 0:
                    raise RuntimeError('native warm-up failed')
            for _, result in functions.values():
                np.testing.assert_allclose(result, functions['v06'][1], atol=3e-4, rtol=2e-5)
            started = time.perf_counter()
            for _ in range(4):
                functions['v06'][0]()
            estimated = (time.perf_counter() - started) / 4
            repeats = max(8, min(8192, math.ceil(.1 / estimated)))
            samples = {name: [] for name in functions}
            cpu_samples = {name: [] for name in functions}
            for trial in range(args.trials):
                for name in rotate(list(functions), trial):
                    function, _ = functions[name]
                    cpu_started = time.process_time()
                    started = time.perf_counter()
                    for _ in range(repeats):
                        status = function()
                    duration = (time.perf_counter() - started) / repeats
                    cpu_duration = (time.process_time() - cpu_started) / repeats
                    if status:
                        raise RuntimeError('native timed call failed')
                    samples[name].append(duration)
                    cpu_samples[name].append(cpu_duration)
            report['kernels'][f'{kind}/{batch}'] = {
                'batch': batch, 'frame_tokens': len(sequences[0]), 'calls_per_trial': repeats,
                'samples_seconds_per_call': samples, 'seconds_per_call': {k: summary(v) for k, v in samples.items()},
                'samples_cpu_seconds_per_call': cpu_samples,
                'cpu_seconds_per_call': {k: summary(v) for k, v in cpu_samples.items()},
                'workspace_vs_v06': paired_result(samples['v06'], samples['workspace']),
                'pruned_vs_v06': paired_result(samples['v06'], samples['pruned']),
                'pruned_workspace_bytes': decoders['pruned'].workspace_bytes(),
                'workspace_allocations_after_warmup': decoders['pruned'].workspace_growths()}
            for decoder in decoders.values():
                if isinstance(decoder, V07):
                    decoder.close()
            save()
            print('kernel', kind, batch, {k: round(statistics.median(v) * 1000, 4) for k, v in samples.items()}, flush=True)

    original = load_manifest()['sets']['dynamic512']
    workloads = {'dynamic128': {k: v[:128] for k, v in original.items()}, **fixtures()}
    for name, group in workloads.items():
        for batch in (32, 128):
            baseline, baseline_metrics, _ = invoke(model, group, batch, 'cache', V06(model, batch, blas='torch-mkl'))
            for regime in ('cold', 'no_cache'):
                modes = ['v06', 'v07']
                if name == 'dynamic128' and batch == 32:
                    modes.append('v07_unpruned')
                    if regime == 'cold':
                        modes.append('v05_torch')
                persistent = {}
                if regime == 'no_cache':
                    for mode in modes:
                        cls = V06 if mode == 'v06' else V07
                        kw = {'prune_final': False} if mode == 'v07_unpruned' else {}
                        persistent[mode] = cls(model, batch, cache_entries=0, coalesce=False, blas='torch-mkl', **kw)
                samples, cpu_samples, metrics = {mode: [] for mode in modes}, {mode: [] for mode in modes}, {}

                def execute(mode):
                    if mode == 'v05_torch':
                        return invoke(model, group, batch, 'v05')[:2]
                    cls = V06 if mode == 'v06' else V07
                    kw = {'prune_final': False} if mode == 'v07_unpruned' else {}
                    decoder = persistent.get(mode)
                    owned = decoder is None
                    if owned:
                        decoder = cls(model, batch, blas='torch-mkl', **kw)
                    rows, met, _ = invoke(model, group, batch, 'cache', decoder)
                    if isinstance(decoder, V07):
                        met['scratch_bytes'] = decoder.workspace_bytes()
                        if owned:
                            decoder.close()
                    return rows, met

                for mode in modes:
                    rows, _ = execute(mode)
                    if rows != baseline:
                        raise AssertionError('warm-up traces changed')
                for trial in range(args.trials):
                    for mode in rotate(modes, trial):
                        cpu_started = time.process_time()
                        started = time.perf_counter()
                        rows, met = execute(mode)
                        elapsed = time.perf_counter() - started
                        cpu_elapsed = time.process_time() - cpu_started
                        if rows != baseline or met['ticks'] != baseline_metrics['ticks']:
                            raise AssertionError('timed trace or tick mismatch')
                        if regime == 'no_cache' and met.get('cache_hits', 0):
                            raise AssertionError('no-cache run reused outputs')
                        samples[mode].append(elapsed)
                        cpu_samples[mode].append(cpu_elapsed)
                        metrics[mode] = met
                report['runtime'][f'{name}/{batch}/{regime}'] = {
                    'tasks': len(group['tasks']), 'logical_slots': batch, 'physical_batch': batch,
                    'samples_seconds': samples, 'seconds': {k: summary(v) for k, v in samples.items()},
                    'samples_cpu_seconds': cpu_samples, 'cpu_seconds': {k: summary(v) for k, v in cpu_samples.items()},
                    'v07_vs_v06': paired_result(samples['v06'], samples['v07']),
                    'cpu_v07_vs_v06': paired_result(cpu_samples['v06'], cpu_samples['v07']),
                    'metrics': metrics, 'all_traces_and_ticks_identical': True,
                    'fixture_sha256': hashlib.sha256(json.dumps(group, sort_keys=True).encode()).hexdigest()}
                for decoder in persistent.values():
                    if isinstance(decoder, V07):
                        decoder.close()
                save()
                print('runtime', name, batch, regime, {k: round(statistics.median(v), 5) for k, v in samples.items()}, flush=True)

    report['primary_decision'] = report['runtime'][report['primary_endpoint']]['v07_vs_v06']
    report['complete'] = True
    save()


if __name__ == '__main__':
    main()
