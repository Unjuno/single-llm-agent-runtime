"""CPU FP32 decoder with reusable native scratch and optional last-layer pruning.

The model, grammar and prefix are immutable for one decoder lifetime. Each
decoder is owned by one thread. ``forward`` is a low-level causal-cache API:
callers must initialize each slot's earlier positions before reading them and
must not submit conflicting writes to the same slot/position. ``resolve`` is
the intended bounded-frame interface and satisfies those history conditions.
"""
from collections import Counter, OrderedDict
import ctypes as C
import operator
from pathlib import Path
import weakref

import numpy as np
import torch

from agent_lab import Prefix, cache_digest
from native_v06 import Config, Weights, ptr
from runtime_v05 import PREFIX, EOS, SYMBOLS, allowed
from runtime_v06 import FrameDecoder, PackedModel


_INT_MAX = np.iinfo(np.int32).max


def _integer(value, name, minimum=1):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f'{name} must be an integer')
    try:
        value = operator.index(value)
    except TypeError as exc:
        raise ValueError(f'{name} must be an integer') from exc
    if not minimum <= value <= _INT_MAX:
        raise ValueError(f'{name} is outside the native integer range')
    return value


def _indices(values, name, upper, max_count):
    a = np.asarray(values)
    if a.ndim != 1 or not 1 <= a.size <= max_count:
        raise ValueError(f'invalid {name} length or rank')
    # Check before casting: neither floating-point truncation nor int32 wrapping
    # should silently change a requested token or cache location.
    if a.dtype.kind not in 'iu' or np.any(a < 0) or np.any(a >= upper):
        raise ValueError(f'invalid {name} indices')
    return np.ascontiguousarray(a, dtype=np.int32)


class _Storage:
    def __init__(self, size):
        self.size = size

    def private_reserved_bytes(self):
        return self.size


def _destroy_workspace(library, pointer):
    # Holding the library here keeps its function address alive until cleanup.
    library.destroy_workspace(pointer)


class NativeDecoder(FrameDecoder):
    """FrameDecoder semantics with one reusable, explicitly closable workspace.

    ``prune_final=False`` retains all final-layer row work for an ablation.
    Both modes retain every input token's K/V in every Transformer layer.
    ``workspace_bytes()`` reports current scratch reservation separately from
    private KV, weights, compact head matrices, and Python caches.
    """

    @torch.inference_mode()
    def __init__(self, model, max_batch=128, cache_entries=4096, coalesce=True,
                 blas='system', compact_head=True, prune_final=True):
        max_batch = _integer(max_batch, 'max_batch')
        cache_entries = _integer(cache_entries, 'cache_entries', minimum=0)
        if not isinstance(prune_final, (bool, np.bool_)):
            raise ValueError('prune_final must be a boolean')
        if not isinstance(compact_head, (bool, np.bool_)):
            raise ValueError('compact_head must be a boolean')
        dims = {name: _integer(getattr(model, name), name)
                for name in ('d', 'f', 'L', 'H', 'K', 'D', 'V', 'maxlen')}
        d, f, h, k, hd = (dims[name] for name in ('d', 'f', 'H', 'K', 'D'))
        if (h * hd != d or h % k or hd % 2 or
                d + 2 * k * hd > _INT_MAX or 2 * f > _INT_MAX or
                len(PREFIX) + 16 > dims['maxlen']):
            raise ValueError('unsupported native model dimensions')
        if max_batch * 16 > _INT_MAX:
            raise ValueError('native batch token limit exceeds int32')
        for name, tensor in vars(model).items():
            if isinstance(tensor, torch.Tensor) and (
                    tensor.device.type != 'cpu' or tensor.dtype != torch.float32):
                raise ValueError(f'{name} must be a CPU FP32 tensor')

        # Same immutable model/prefix/cache contract as FrameDecoder, without
        # allocating the Torch PrefillArena that native inference never uses.
        self.source = model
        self.m = PackedModel(model)
        self.weight_names = tuple(name for name, value in vars(model).items()
                                  if isinstance(value, torch.Tensor))
        self.fingerprint = self.weight_digest()
        m = self.m
        logits, cache = m.full(PREFIX)
        stacked = [torch.stack([layer[i] for layer in cache]).contiguous()
                   for i in (0, 1)]
        self.prefix = Prefix(PREFIX, tuple((stacked[0][layer], stacked[1][layer])
                                          for layer in range(m.L)), logits)
        self.prefix_digest = cache_digest(self.prefix.cache)
        self.max_batch = max_batch
        self.limit = cache_entries
        self.coalesce = coalesce
        self.skip_forced = True
        self.cache = OrderedDict()
        self.metrics = Counter()

        self.arrays = [getattr(m, name).detach().contiguous().numpy()
                       for name in 'emb ratt qkv wo rffn gateup w2 rf cls cos sin'.split()]
        self.arrays += [value.numpy() for value in stacked]
        kd = m.K * m.D
        expected_shapes = [(m.V, m.d), (m.L, m.d), (m.L, m.d + 2 * kd, m.d),
                           (m.L, m.d, m.d), (m.L, m.d), (m.L, 2 * m.f, m.d),
                           (m.L, m.d, m.f), (m.d,), (m.V, m.d),
                           (m.maxlen, 1, m.D // 2), (m.maxlen, 1, m.D // 2),
                           (m.L, len(PREFIX), m.K, m.D),
                           (m.L, len(PREFIX), m.K, m.D)]
        if any(a.shape != shape or a.dtype != np.float32
               for a, shape in zip(self.arrays, expected_shapes)):
            raise ValueError('native weight shape or dtype mismatch')
        self.weights_native = Weights(*(ptr(value) for value in self.arrays))
        self.cfg = Config(m.d, m.f, m.L, m.H, m.K, m.D, len(PREFIX), m.V, 16, max_batch)
        self._config_values = tuple(getattr(self.cfg, name) for name, _ in Config._fields_)
        self.native_k = np.empty((m.L, max_batch, 16, kd), np.float32)
        self.native_v = np.empty_like(self.native_k)
        self.ar = _Storage(self.native_k.nbytes + self.native_v.nbytes)

        self.lib = C.CDLL(str(Path(__file__).with_name('libnative_v07.so')))
        self.lib.create_workspace.argtypes = []
        self.lib.create_workspace.restype = C.c_void_p
        self.lib.destroy_workspace.argtypes = [C.c_void_p]
        self.lib.destroy_workspace.restype = None
        for name in ('workspace_bytes', 'workspace_growths'):
            function = getattr(self.lib, name)
            function.argtypes = [C.c_void_p]
            function.restype = C.c_size_t
        self.lib.native_has_system_blas.argtypes = []
        self.lib.native_has_system_blas.restype = C.c_int
        self.lib.forward_frames_v07.argtypes = [
            C.c_void_p, C.POINTER(Config), C.POINTER(Weights), C.c_void_p,
            C.c_int, C.c_void_p, C.c_void_p, C.c_void_p, C.c_void_p,
            C.c_int, C.c_void_p, C.c_int, C.c_void_p, C.c_void_p,
            C.c_void_p, C.c_int]
        self.lib.forward_frames_v07.restype = C.c_int
        self.blas = blas
        self.mkl = None
        self.gemm = None
        if blas == 'torch-mkl':
            if not torch.backends.mkl.is_available():
                raise RuntimeError('MKL unavailable')
            self.mkl = C.CDLL(str(Path(torch.__file__).resolve().parent / 'lib/libtorch_cpu.so'))
            self.gemm = C.cast(self.mkl.sgemm_, C.c_void_p)
        elif blas == 'system':
            if not self.lib.native_has_system_blas():
                raise RuntimeError('native library was built without system BLAS')
        else:
            raise ValueError('unknown BLAS ABI')
        self.compact_head = bool(compact_head)
        self.prune_final = bool(prune_final)
        self.heads = OrderedDict()
        self._grammar = {}
        self._head_plans = {}
        pointer = self.lib.create_workspace()
        if not pointer:
            raise MemoryError('could not allocate native workspace')
        self._workspace = C.c_void_p(pointer)
        self._finalizer = weakref.finalize(self, _destroy_workspace, self.lib, self._workspace)

    @property
    def closed(self):
        return not self._finalizer.alive

    def _ensure_open(self):
        if self.closed:
            raise RuntimeError('decoder is closed')

    def close(self):
        self._finalizer()

    def __enter__(self):
        self._ensure_open()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    def workspace_bytes(self):
        self._ensure_open()
        return self.lib.workspace_bytes(self._workspace)

    def workspace_growths(self):
        self._ensure_open()
        return self.lib.workspace_growths(self._workspace)

    def validate(self):
        self._ensure_open()
        return super().validate()

    def resolve(self, frames):
        self._ensure_open()
        return super().resolve(frames)

    def _check_config(self):
        if tuple(getattr(self.cfg, name) for name, _ in Config._fields_) != self._config_values:
            raise ValueError('native configuration changed; rebuild decoder')

    def forward(self, ids, slots, pos, outrows, head_ids=None):
        """Checked low-level entry point; callers own the causal slot histories."""
        self._ensure_open()
        self._check_config()
        max_tokens = self.max_batch * self.cfg.capacity
        ids = _indices(ids, 'token', self.cfg.V, max_tokens)
        slots = _indices(slots, 'slot', self.max_batch, max_tokens)
        pos = _indices(pos, 'position', self.cfg.capacity, max_tokens)
        if not len(ids) == len(slots) == len(pos):
            raise ValueError('invalid forward lengths')
        outrows = _indices(outrows, 'output row', len(ids), max_tokens)
        if head_ids is not None:
            hi = _indices(head_ids, 'head token', self.cfg.V, self.cfg.V)
            head_ids = tuple(map(int, hi))
        return self._forward(ids, slots, pos, outrows, head_ids)

    def _forward(self, ids, slots, pos, outrows, head_ids):
        """Invoke native code with already validated, contiguous int32 arrays.

        Called only by ``forward`` after public input checks, or by ``_compute``
        with tokenizer/grammar token IDs and bounded generated slot positions.
        The model/configuration is immutable and one thread owns this decoder.
        """
        self._ensure_open()
        if head_ids is None:
            head = self.arrays[8]
        else:
            if head_ids not in self.heads:
                self.heads[head_ids] = np.ascontiguousarray(self.arrays[8][list(head_ids)])
                if len(self.heads) > 16:
                    self.heads.popitem(last=False)
            self.heads.move_to_end(head_ids)
            head = self.heads[head_ids]
        result = np.empty((len(outrows), len(head)), np.float32)
        previous_growths = self.lib.workspace_growths(self._workspace)
        rc = self.lib.forward_frames_v07(
            self._workspace, C.byref(self.cfg), C.byref(self.weights_native), self.gemm,
            len(ids), ptr(ids), ptr(slots), ptr(pos), ptr(outrows), len(outrows),
            ptr(head), len(head), ptr(self.native_k), ptr(self.native_v), ptr(result),
            int(self.prune_final))
        if rc:
            if rc == 5:
                raise MemoryError('native workspace allocation failed')
            raise RuntimeError(f'native forward rejected inputs: {rc}')
        self.metrics['forward_batches'] += 1
        self.metrics['forward_tokens'] += len(ids)
        self.metrics['head_logits'] += result.size
        self.metrics['workspace_grows'] += self.lib.workspace_growths(self._workspace) - previous_growths
        self.metrics['final_layer_query_rows'] += min(len(outrows), len(ids)) if self.prune_final else len(ids)
        return result

    def _legal(self, message, error):
        # The fixed v0.5 grammar depends on error mode, length, and whether the
        # first token is F; numeric arguments never affect its legal token set.
        state = (bool(error), len(message), bool(message and message[0] == SYMBOLS['F']))
        if state not in self._grammar:
            self._grammar[state] = tuple(allowed(message, error))
        return self._grammar[state]

    def _head_plan(self, legal):
        distinct = tuple(sorted(set(legal)))
        key = (self.compact_head, distinct)
        if key not in self._head_plans:
            head = tuple(sorted({token for group in distinct for token in group})) if self.compact_head else None
            index = {token: i for i, token in enumerate(head)} if head is not None else None
            columns = {group: [index[token] for token in group] if index is not None else list(group)
                       for group in distinct}
            self._head_plans[key] = head, columns
        return self._head_plans[key]

    def _compute(self, keys):
        self._ensure_open()
        self._check_config()
        if not 1 <= len(keys) <= self.cfg.B:
            raise ValueError('invalid native frame batch size')
        ids, slots, positions, last, lengths = [], [], [], [], []
        for slot, (sequence, _) in enumerate(keys):
            if not 1 <= len(sequence) <= 12:
                raise ValueError('frame exceeds native capacity')
            ids.extend(sequence)
            slots.extend([slot] * len(sequence))
            positions.extend(range(len(sequence)))
            last.append(len(ids) - 1)
            lengths.append(len(sequence))
        messages = [[] for _ in keys]
        active = list(range(len(keys)))
        output = [None] * len(keys)
        legal = [self._legal(messages[i], keys[i][1]) for i in active]
        head, columns = self._head_plan(legal)
        # resolve() supplies exact encoded frames in max_batch-sized chunks.
        # These arrays have known bounds; repeated public range scans would add
        # work on every model-generated token without checking a new input.
        arrays = [np.asarray(values, dtype=np.int32)
                  for values in (ids, slots, positions, last)]
        logits = self._forward(*arrays, head)
        while active:
            next_active, next_tokens = [], []
            for row, i in enumerate(active):
                choices = legal[row]
                token = choices[int(np.argmax(logits[row, columns[choices]]))]
                messages[i].append(token)
                if self._legal(messages[i], keys[i][1]) == (EOS,):
                    output[i] = tuple(messages[i])
                    self.metrics['forced_eos'] += 1
                    self.metrics['unused_last_token'] += 1
                else:
                    next_active.append(i)
                    next_tokens.append(token)
            if not next_active:
                break
            active = next_active
            legal = [self._legal(messages[i], keys[i][1]) for i in active]
            head, columns = self._head_plan(legal)
            arrays = [np.asarray(values, dtype=np.int32) for values in (
                next_tokens, active,
                [lengths[i] + len(messages[i]) - 1 for i in active])]
            logits = self._forward(*arrays, np.arange(len(active), dtype=np.int32), head)
        return output
