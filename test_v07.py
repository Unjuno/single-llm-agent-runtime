"""Focused regressions for native workspace ownership and preserved loop semantics.

Full model/logit/KV equivalence belongs to verify_v07.py. These tests exercise
resource reuse, public input checks, cache behavior and scheduler boundaries.
"""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import torch

from agent_lab import Model, verify
from native_v07 import NativeDecoder
from runtime_v05 import encode, run as baseline
from runtime_v06 import FrameDecoder, run
from tune_n import ROOT


class NativeV07Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not (ROOT / 'libnative_v07.so').exists():
            raise unittest.SkipTest('native v0.7 backend not built')
        torch.set_num_threads(1)
        cls.sha = json.loads((ROOT / 'v05_training.json').read_text())['checkpoint_sha256']
        cls.model = Model(ROOT / 'stories260K-v05.bin', cls.sha)
        cls.blas = 'torch-mkl' if torch.backends.mkl.is_available() else 'system'

    def decoder(self, model=None, **options):
        return NativeDecoder(self.model if model is None else model,
                             blas=self.blas, **options)

    def test_workspace_reuse_and_closed_lifecycle(self):
        with self.decoder(max_batch=2) as decoder:
            self.assertFalse(decoder.closed)
            self.assertEqual(decoder.workspace_bytes(), 0)
            self.assertEqual(decoder.workspace_growths(), 0)
            sequence = encode('C1a2.')

            def prefill(tokens):
                # Writing the complete history from position zero makes each
                # repeated call valid independently of the previous slot state.
                return decoder.forward(tokens, [0] * len(tokens),
                                       list(range(len(tokens))), [len(tokens) - 1])

            first = prefill(sequence)
            reserved = decoder.workspace_bytes()
            growths = decoder.workspace_growths()
            self.assertGreater(reserved, 0)
            self.assertEqual(growths, 1)
            np.testing.assert_array_equal(first, prefill(sequence))
            prefill(encode('C1.'))
            self.assertEqual(decoder.workspace_bytes(), reserved)
            self.assertEqual(decoder.workspace_growths(), growths)

            # These must fail before narrowing to int32 or calling native code.
            for invalid in ([2**32], [-1], [1.5], [[1]]):
                with self.subTest(invalid_tokens=invalid):
                    with self.assertRaises(ValueError):
                        decoder.forward(invalid, [0], [0], [0])

        self.assertTrue(decoder.closed)
        decoder.close()  # Idempotent cleanup is required for context/finalizer use.
        for operation in (lambda: decoder.resolve([('C1.', False)]),
                          decoder.workspace_bytes, decoder.workspace_growths,
                          decoder.__enter__):
            with self.assertRaisesRegex(RuntimeError, 'closed'):
                operation()

    def test_exact_cache_coalescing_and_eviction(self):
        a, b, c = ('C1a2.', False), ('C2b3.', False), ('C3d4.', False)
        error = ('Ea12.', True)
        for capacity in (2, 0):
            with self.subTest(cache_entries=capacity):
                reference = FrameDecoder(self.model, max_batch=2,
                                         cache_entries=capacity, coalesce=True)
                with self.decoder(max_batch=2, cache_entries=capacity,
                                  coalesce=True) as decoder:
                    for frames in ([a, a, b], [a, c], [b, error, error], [a]):
                        self.assertEqual(decoder.resolve(frames), reference.resolve(frames))
                        self.assertEqual(list(decoder.cache.items()),
                                         list(reference.cache.items()))
                        for key in ('requests', 'cache_hits', 'computed_frames',
                                    'coalesced', 'evictions'):
                            self.assertEqual(decoder.metrics[key], reference.metrics[key], key)
                    self.assertGreater(decoder.metrics['coalesced'], 0)
                    self.assertLessEqual(len(decoder.cache), capacity)
                    if capacity:
                        self.assertGreater(decoder.metrics['cache_hits'], 0)
                        self.assertGreater(decoder.metrics['evictions'], 0)
                    else:
                        self.assertEqual(decoder.metrics['cache_hits'], 0)
                        self.assertEqual(decoder.metrics['evictions'], 0)

    def test_tick_call_and_retry_boundaries(self):
        tasks = [(i, ('a2', '?2b3d1', 'e4')) for i in range(4)]
        fixtures = dict(slots=2, faults=[{0: 1}, {1: 'permanent'}, {0: 3}, {}],
                        overrides=[{}, {}, {}, {0: 7}])
        cases = ([{'max_ticks': value} for value in (1, 3, 4, 7, 19)] +
                 [{'max_calls': value} for value in (0, 1, 3)] +
                 [{'max_retries': value} for value in (0, 1, 2, 3)])
        # One physical slot serves two logical agents. Reusing a warm frame
        # cache must not alter independent tool executions or logical ticks.
        with self.decoder(max_batch=1) as decoder:
            for limits in cases:
                with self.subTest(**limits):
                    expected, before = baseline(self.model, tasks, fast_prefill=True,
                                                **fixtures, **limits)
                    actual, after = run(self.model, tasks, decoder=decoder,
                                        **fixtures, **limits)
                    self.assertEqual(actual, expected)
                    self.assertEqual(after['ticks'], before['ticks'])

    def test_source_mutation_rejects_cached_run(self):
        model = Model(ROOT / 'stories260K-v05.bin', self.sha)
        with self.decoder(model, max_batch=1) as decoder:
            decoder.resolve([('C1a2.', False)])
            self.assertEqual(len(decoder.cache), 1)
            model.emb = model.emb.clone()
            with torch.inference_mode():
                model.emb[0, 0] += 1
            with self.assertRaisesRegex(ValueError, 'model changed'):
                run(model, [(1, ('a2',))], decoder=decoder)


class CheckpointVerificationTests(unittest.TestCase):
    def test_bad_sha_rejected_with_python_optimization(self):
        payload = b'checksum regression fixture, not a model'
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'checkpoint.bin'
            path.write_bytes(payload)
            self.assertEqual(verify(path, hashlib.sha256(payload).hexdigest()), payload)
            code = '''
import sys
from pathlib import Path
from agent_lab import verify
try:
    verify(Path(sys.argv[1]), '0' * 64)
except ValueError as exc:
    if 'SHA-256 mismatch' not in str(exc):
        raise
    print('checksum rejected under -O')
else:
    raise SystemExit('incorrect checksum was accepted under -O')
'''
            result = subprocess.run([sys.executable, '-O', '-c', code, str(path)],
                                    cwd=ROOT, capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn('checksum rejected under -O', result.stdout)


if __name__ == '__main__':
    unittest.main(verbosity=2)
