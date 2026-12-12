// Deterministic FP32 ragged inference, with reusable scratch and optional final-layer pruning.
// The shared prefix and model weights are read-only. A workspace is single-thread-owned.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#ifndef NATIVE_NO_SYSTEM_BLAS
#include <cblas.h>
#endif

extern "C" {
typedef void (*gemm_fn)(const char*, const char*, const int*, const int*, const int*,
                        const float*, const float*, const int*, const float*,
                        const int*, const float*, float*, const int*);
struct Config { int d, f, L, H, K, D, P, V, capacity, B; };
struct Weights {
    const float *emb, *ratt, *qkv, *wo, *rffn, *gateup, *w2, *rf, *cls,
                *cs, *sn, *pk, *pv;
};
}

namespace {
constexpr size_t scratch_alignment = 64;
constexpr size_t aligned_floats = scratch_alignment / sizeof(float);

struct AlignedFree {
    void operator()(float* pointer) const noexcept { std::free(pointer); }
};

struct Workspace {
    std::unique_ptr<float, AlignedFree> data;
    size_t capacity = 0;
    size_t growths = 0;

    // Scratch has no values worth retaining. Every read below follows a write in
    // the same forward. Allocation deliberately omits zero-fill. Each array's
    // start is aligned too: aligning only the arena would leave the head rows
    // misaligned after the variable-sized attention-score buffer.
    void reserve(size_t count) {
        if (count <= capacity) return;
        auto fresh = std::unique_ptr<float, AlignedFree>(
            static_cast<float*>(std::aligned_alloc(scratch_alignment, count * sizeof(float))));
        if (!fresh) throw std::bad_alloc();
        data.swap(fresh);
        capacity = count;
        ++growths;
    }
};

inline float dot(const float* a, const float* b, int n) {
    float result = 0;
#pragma omp simd reduction(+:result)
    for (int i = 0; i < n; ++i) result += a[i] * b[i];
    return result;
}

void linear(const float* x, const float* w, float* y,
            int rows, int input, int output, gemm_fn gemm) {
    if (gemm) {
        const char transpose = 'T', normal = 'N';
        const float one = 1, zero = 0;
        gemm(&transpose, &normal, &output, &rows, &input, &one,
             w, &input, x, &input, &zero, y, &output);
    } else {
#ifndef NATIVE_NO_SYSTEM_BLAS
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                    rows, output, input, 1, x, input, w, input, 0, y, output);
#endif
    }
}

void norm(const float* x, const float* w, float* y, int rows, int d) {
    for (int row = 0; row < rows; ++row) {
        const float* a = x + size_t(row) * d;
        float* b = y + size_t(row) * d;
        float scale = 1 / std::sqrt(dot(a, a, d) / d + 1e-5f);
        for (int i = 0; i < d; ++i) b[i] = a[i] * scale * w[i];
    }
}

bool add_product(size_t& total, size_t count, size_t width) {
    const size_t limit = std::numeric_limits<size_t>::max() / sizeof(float);
    if (width && count > (limit - total) / width) return false;
    total += count * width;
    return true;
}

bool add_block(size_t& total, size_t count, size_t width, size_t& offset) {
    offset = total;
    if (!add_product(total, count, width)) return false;
    const size_t padding = (aligned_floats - total % aligned_floats) % aligned_floats;
    const size_t limit = std::numeric_limits<size_t>::max() / sizeof(float);
    if (total > limit - padding) return false;
    total += padding;
    return true;
}
}

extern "C" void* create_workspace() {
    return new (std::nothrow) Workspace;
}

extern "C" void destroy_workspace(void* workspace) {
    delete static_cast<Workspace*>(workspace);
}

extern "C" size_t workspace_bytes(void* workspace) {
    return workspace ? static_cast<Workspace*>(workspace)->capacity * sizeof(float) : 0;
}

extern "C" size_t workspace_growths(void* workspace) {
    return workspace ? static_cast<Workspace*>(workspace)->growths : 0;
}

extern "C" int native_has_system_blas() {
#ifdef NATIVE_NO_SYSTEM_BLAS
    return 0;
#else
    return 1;
#endif
}

extern "C" int forward_frames_v07(
    void* workspace, const Config* c, const Weights* w, gemm_fn gemm,
    int n, const int* ids, const int* slots, const int* pos,
    const int* outrows, int outputs, const float* head, int head_rows,
    float* kbuf, float* vbuf, float* logits, int prune_final) {
    if (!workspace || !c || !w || !ids || !slots || !pos || !outrows ||
        !head || !kbuf || !vbuf || !logits) return 4;
    const int d = c->d, f = c->f, L = c->L, H = c->H, K = c->K,
              D = c->D, P = c->P, V = c->V, C = c->capacity, B = c->B;
    if (d < 1 || f < 1 || L < 1 || H < 1 || K < 1 || D < 2 ||
        D % 2 || H % K || int64_t(H) * D != d || P < 0 || V < 1 ||
        C < 1 || B < 1 || (prune_final != 0 && prune_final != 1) ||
        int64_t(P) + C > std::numeric_limits<int>::max() ||
        int64_t(d) + 2 * int64_t(K) * D > std::numeric_limits<int>::max() ||
        int64_t(f) * 2 > std::numeric_limits<int>::max()) return 4;
    if (n < 1 || outputs < 1 || head_rows < 1 || head_rows > V) return 1;
#ifdef NATIVE_NO_SYSTEM_BLAS
    if (!gemm) return 6;  // No silent backend substitution in a pointer-only build.
#endif
    for (int i = 0; i < n; ++i)
        if (ids[i] < 0 || ids[i] >= V || slots[i] < 0 || slots[i] >= B ||
            pos[i] < 0 || pos[i] >= C) return 2;
    for (int i = 0; i < outputs; ++i)
        if (outrows[i] < 0 || outrows[i] >= n) return 3;

    const int kd = K * D, qsz = d + 2 * kd;
    // Compact only when work is actually removed. Decode normally requests all
    // n rows: keep its residual in x and gather at the end, as in the reference.
    // Repeated/reordered lists of length >= n use the same full-row path.
    const bool prune_rows = prune_final && outputs < n;
    size_t count = 0;
    size_t offsets[9];
    if (!add_block(count, n, d, offsets[0]) ||
        !add_block(count, n, d, offsets[1]) ||
        !add_block(count, n, qsz, offsets[2]) ||
        !add_block(count, n, d, offsets[3]) ||
        !add_block(count, n, 2 * size_t(f), offsets[4]) ||
        !add_block(count, n, f, offsets[5]) ||
        !add_block(count, 1, size_t(P) + C, offsets[6]) ||
        !add_block(count, outputs, d, offsets[7]) ||
        !add_block(count, outputs, d, offsets[8])) return 5;
    Workspace& ws = *static_cast<Workspace*>(workspace);
    try {
        ws.reserve(count);
    } catch (const std::bad_alloc&) {
        return 5;
    }
    float* x = ws.data.get() + offsets[0];
    float* z = ws.data.get() + offsets[1];
    float* qkv = ws.data.get() + offsets[2];
    float* y = ws.data.get() + offsets[3];
    float* u = ws.data.get() + offsets[4];
    float* g = ws.data.get() + offsets[5];
    float* scores = ws.data.get() + offsets[6];
    float* last = ws.data.get() + offsets[7];
    float* hn = ws.data.get() + offsets[8];

    for (int i = 0; i < n; ++i)
        std::memcpy(x + size_t(i) * d, w->emb + size_t(ids[i]) * d, d * sizeof(float));
    for (int layer = 0; layer < L; ++layer) {
        norm(x, w->ratt + size_t(layer) * d, z, n, d);
        linear(z, w->qkv + size_t(layer) * qsz * d, qkv, n, d, qsz, gemm);
        for (int i = 0; i < n; ++i) {
            float* a = qkv + size_t(i) * qsz;
            const float* cs = w->cs + size_t(P + pos[i]) * (D / 2);
            const float* sn = w->sn + size_t(P + pos[i]) * (D / 2);
            for (int h = 0; h < H + K; ++h) {
                for (int j = 0; j < D / 2; ++j) {
                    float r = a[h * D + 2 * j], s = a[h * D + 2 * j + 1];
                    a[h * D + 2 * j] = r * cs[j] - s * sn[j];
                    a[h * D + 2 * j + 1] = r * sn[j] + s * cs[j];
                }
            }
            size_t offset = ((size_t(layer) * B + slots[i]) * C + pos[i]) * kd;
            // All new K/V entries survive, including at the final layer.
            std::memcpy(kbuf + offset, a + d, kd * sizeof(float));
            std::memcpy(vbuf + offset, a + d + kd, kd * sizeof(float));
        }

        const bool compact = prune_rows && layer == L - 1;
        const int rows = compact ? outputs : n;
        float* residual = compact ? last : x;
        if (compact)
            for (int row = 0; row < rows; ++row)
                std::memcpy(last + size_t(row) * d, x + size_t(outrows[row]) * d, d * sizeof(float));
        const float scale = 1 / std::sqrt(float(D));
        for (int row = 0; row < rows; ++row) {
            const int i = compact ? outrows[row] : row;
            const int length = pos[i] + 1;
            const size_t start = (size_t(layer) * B + slots[i]) * C * kd;
            float* o = y + size_t(row) * d;
            const float* q = qkv + size_t(i) * qsz;
            for (int h = 0; h < H; ++h) {
                const int kh = h / (H / K);
                const float* pk = w->pk + size_t(layer) * P * kd + kh * D;
                const float* pv = w->pv + size_t(layer) * P * kd + kh * D;
                const float* sk = kbuf + start + kh * D;
                const float* sv = vbuf + start + kh * D;
                const float* qq = q + h * D;
                float mx = -INFINITY;
                for (int j = 0; j < P + length; ++j) {
                    float value = dot(qq, j < P ? pk + size_t(j) * kd : sk + size_t(j - P) * kd, D) * scale;
                    scores[j] = value;
                    mx = std::max(mx, value);
                }
                float total = 0;
                for (int j = 0; j < P + length; ++j) {
                    scores[j] = std::exp(scores[j] - mx);
                    total += scores[j];
                }
                float* output = o + h * D;
                std::fill(output, output + D, 0.f);
                for (int j = 0; j < P + length; ++j) {
                    const float* value = j < P ? pv + size_t(j) * kd : sv + size_t(j - P) * kd;
                    float attention = scores[j];
                    for (int k = 0; k < D; ++k) output[k] += attention * value[k];
                }
                for (int k = 0; k < D; ++k) output[k] /= total;
            }
        }
        linear(y, w->wo + size_t(layer) * d * d, z, rows, d, d, gemm);
        for (size_t i = 0; i < size_t(rows) * d; ++i) residual[i] += z[i];
        norm(residual, w->rffn + size_t(layer) * d, z, rows, d);
        linear(z, w->gateup + size_t(layer) * 2 * f * d, u, rows, d, 2 * f, gemm);
        for (int row = 0; row < rows; ++row)
            for (int j = 0; j < f; ++j) {
                float a = u[size_t(row) * 2 * f + j];
                g[size_t(row) * f + j] = (a / (1 + std::exp(-a))) * u[size_t(row) * 2 * f + f + j];
            }
        linear(g, w->w2 + size_t(layer) * d * f, z, rows, f, d, gemm);
        for (size_t i = 0; i < size_t(rows) * d; ++i) residual[i] += z[i];
    }
    if (!prune_rows)
        for (int i = 0; i < outputs; ++i)
            std::memcpy(last + size_t(i) * d, x + size_t(outrows[i]) * d, d * sizeof(float));
    norm(last, w->rf, hn, outputs, d);
    linear(hn, head, logits, outputs, d, head_rows, gemm);
    return 0;
}
