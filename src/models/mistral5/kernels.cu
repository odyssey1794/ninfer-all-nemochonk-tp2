#include "models/mistral5/device_math.cuh"

#include "core/device_launch.h"
#include "ops/common/device_tier.h"
#include "ops/linear/sm70/sm70_gemm.h"
#include "ops/linear/sm70/sm70_bf16_f16.cuh"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <stdexcept>

namespace ninfer::models::mistral5::kernels {
namespace {

template <bool Max = false>
__device__ float reduce(float x) {
    __shared__ float partial[32];
    int tid = threadIdx.x;
    for (int i = 16; i; i >>= 1) {
        float other = __shfl_xor_sync(0xffffffff, x, i);
        x           = Max ? fmaxf(x, other) : x + other;
    }
    if (!(tid & 31)) { partial[tid / 32] = x; }
    __syncthreads();
    x = (tid & 31) < blockDim.x / 32 ? partial[tid & 31] : (Max ? -FLT_MAX : 0.f);
    __syncthreads();
    for (int i = 16; i; i >>= 1) {
        float other = __shfl_xor_sync(0xffffffff, x, i);
        x           = Max ? fmaxf(x, other) : x + other;
    }
    return x;
}

// Four values a load; 256 threads take the 3072 of a token in three turns.
constexpr int kTurns = hidden / 4 / 256;

__device__ __forceinline__ float4 quad(const B* x, int i) {
    const uint2 bits = reinterpret_cast<const uint2*>(x)[i];
    const float2 a = pair_of(bits.x), b = pair_of(bits.y);
    return {a.x, a.y, b.x, b.y};
}

// Both readers of the token embedding load a row before they use any of it, since the table may be
// in host memory (Residency::Mapped).
__global__ void embed_kernel(const int* ids, Weight embedding, float* residual) {
    const int t  = blockIdx.x;
    const B* row = static_cast<const B*>(embedding) + std::int64_t(ids[t]) * hidden;
    float4 x[kTurns];
#pragma unroll
    for (int j = 0; j < kTurns; ++j) { x[j] = quad(row, j * 256 + threadIdx.x); }
    auto* out = reinterpret_cast<float4*>(residual + std::int64_t(t) * 3 * hidden) + threadIdx.x;
#pragma unroll
    for (int s = 0; s < 3; ++s) {
#pragma unroll
        for (int j = 0; j < kTurns; ++j) { out[(s * kTurns + j) * 256] = x[j]; }
    }
}

__global__ void read_kernel(const float* streams, Weight logit, Weight norm, B* x) {
    const auto* r =
        reinterpret_cast<const float4*>(streams + std::int64_t(blockIdx.x) * 3 * hidden);
    auto* y          = reinterpret_cast<uint2*>(x + std::int64_t(blockIdx.x) * hidden);
    const float w[3] = {sigmoid(get(logit, 0)), sigmoid(get(logit, 1)), sigmoid(get(logit, 2))};
    float4 z[kTurns];
    float sq = 0;
#pragma unroll
    for (int j = 0; j < kTurns; ++j) {
        const int i = j * 256 + threadIdx.x;
        z[j]        = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int s = 0; s < 3; ++s) {
            const float4 v = r[i + s * (hidden / 4)];
            z[j].x += w[s] * v.x, z[j].y += w[s] * v.y, z[j].z += w[s] * v.z, z[j].w += w[s] * v.w;
        }
        sq += z[j].x * z[j].x + z[j].y * z[j].y + z[j].z * z[j].z + z[j].w * z[j].w;
    }
    const float inv = rsqrtf(reduce(sq) / hidden + 1e-5f);
#pragma unroll
    for (int j = 0; j < kTurns; ++j) {
        const int i    = j * 256 + threadIdx.x;
        const float4 g = quad(static_cast<const B*>(norm), i);
        y[i]           = {pack(z[j].x * inv * g.x, z[j].y * inv * g.y),
                          pack(z[j].z * inv * g.z, z[j].w * inv * g.w)};
    }
}

__global__ void write_kernel(float* r, Weight write, Weight retain, const B* update,
                             const B* extra) {
    const int s   = blockIdx.y;
    const float a = 1.f - 0.1f * sigmoid(-get(retain, s)), b = 2.f * sigmoid(get(write, s));
    const std::int64_t pos = std::int64_t(blockIdx.x) * hidden;
    auto* to               = reinterpret_cast<float4*>(r + 3 * pos + s * hidden);
#pragma unroll
    for (int j = 0; j < kTurns; ++j) {
        const int i = j * 256 + threadIdx.x;
        float4 x    = quad(update + pos, i);
        if (extra) {
            const float4 e = quad(extra + pos, i);
            x.x += e.x, x.y += e.y, x.z += e.z, x.w += e.w;
        }
        const float4 v = to[i];
        to[i] = {a * v.x + b * x.x, a * v.y + b * x.y, a * v.z + b * x.z, a * v.w + b * x.w};
    }
}

__global__ void widen_kernel(const B* from, float* to, int count) {
#pragma unroll
    for (int j = 0; j < kTurns; ++j) {
        const int i = (blockIdx.x * kTurns + j) * 256 + threadIdx.x;
        if (i < count) { to[i] = get(from, i); }
    }
}

// One token a block row: a tile's values of its output of `rows`, which `to` starts at.
__global__ void round_kernel(const float* from, B* to, int tile, int rows) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= tile) { return; }
    const std::int64_t t = blockIdx.y;
    to[t * rows + i]     = __float2bfloat16_rn(from[t * tile + i]);
}

// The half plane of a wide product rounded into BF16 rows (eight values a thread when both the
// band and the row stride are multiples of eight and the target is 16-byte aligned).
__global__ void round_half_kernel(const __half* __restrict__ from, B* __restrict__ to, int tile,
                                  int rows) {
    const int v = blockIdx.x * 256 + threadIdx.x, vecs = tile / 8;
    if (v >= vecs) { return; }
    const std::int64_t t = blockIdx.y;
    const uint4 raw =
        *reinterpret_cast<const uint4*>(from + std::int64_t(t) * tile + 8 * std::int64_t(v));
    uint4 out;
    auto* o            = reinterpret_cast<__nv_bfloat162*>(&out);
    const auto* h      = reinterpret_cast<const __half2*>(&raw);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = __half22float2(h[i]);
        o[i]           = __floats2bfloat162_rn(f.x, f.y);
    }
    *reinterpret_cast<uint4*>(to + t * rows + 8 * std::int64_t(v)) = out;
}

__global__ void round_half_scalar_kernel(const __half* __restrict__ from, B* __restrict__ to,
                                         int tile, int rows) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= tile) { return; }
    const std::int64_t t = blockIdx.y;
    to[t * rows + i] = __float2bfloat16_rn(__half2float(from[t * tile + i]));
}

__global__ void activate_kernel(B* x, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) { x[i] = __float2bfloat16_rn(relu2(get(x, i))); }
}

// Bias changes only the ranking. Break ties in favor of the smaller expert ID.
__global__ void route_kernel(const float* logits, const float* bias, int* ids, float* weights) {
    int t = blockIdx.x, i = threadIdx.x;
    float p    = sigmoid(logits[t * experts + i]);
    float rank = p + bias[i];
    __shared__ int best[16];
    __shared__ float prob[selected];
    for (int k = 0; k < selected; ++k) {
        float top    = reduce<true>(rank);
        unsigned tie = __ballot_sync(0xffffffff, rank == top);
        if (!(i & 31)) { best[i / 32] = tie ? i + __ffs(tie) - 1 : experts; }
        __syncthreads();
        int id = i < 16 ? best[i] : experts;
        for (int d = 8; d; d >>= 1) { id = min(id, __shfl_xor_sync(0xffffffff, id, d)); }
        if (i == 0) { ids[t * selected + k] = id; }
        __syncthreads();
        if (i == ids[t * selected + k]) {
            prob[k] = p;
            rank    = -FLT_MAX;
        }
    }
    __syncthreads();
    if (i < selected) {
        float sum = 0;
        for (float v : prob) { sum += v; }
        weights[t * selected + i] = prob[i] * (3.16f / fmaxf(sum, FLT_MIN));
    }
}

__global__ void combine_kernel(const B* products, const float* weights, Weight norm, B* y) {
    int t = blockIdx.x;
    float vals[3], sq = 0.f;
    for (int j = 0; j < 3; ++j) {
        int i   = j * 256 + threadIdx.x;
        float z = 0;
        for (int k = 0; k < selected; ++k) {
            int pair = t * selected + k;
            z += weights[pair] * get(products, pair * latent + i);
        }
        vals[j] = z;
        sq += z * z;
    }
    float inv = rsqrtf(reduce(sq) / latent + 1e-5f);
    for (int j = 0; j < 3; ++j) {
        int i             = j * 256 + threadIdx.x;
        y[t * latent + i] = __float2bfloat16_rn(vals[j] * inv * get(norm, i));
    }
}

// Expert parallelism: the part of a token's weighted latent sum that one rank's experts
// contribute (ids[pair] < 0 marks a pair another rank holds; combine() accumulates all ten
// pairs in one kernel). The parts add in FP32 and the sum is normalized by norm_kernel.
__global__ void partial_kernel(const B* products, const float* weights, const int* ids,
                               float* out) {
    int t = blockIdx.x;
    for (int j = 0; j < 3; ++j) {
        int i   = j * 256 + threadIdx.x;
        float z = 0;
        for (int k = 0; k < selected; ++k) {
            const int pair = t * selected + k;
            if (ids[pair] < 0) { continue; }
            z += weights[pair] * get(products, pair * latent + i);
        }
        out[t * latent + i] = z;
    }
}

__global__ void add_kernel(float* into, const float* from, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) { into[i] += from[i]; }
}

__global__ void norm_kernel(const float* z, Weight norm, B* y) {
    int t = blockIdx.x;
    float vals[3], sq = 0.f;
    for (int j = 0; j < 3; ++j) {
        int i   = j * 256 + threadIdx.x;
        vals[j] = z[t * latent + i];
        sq += vals[j] * vals[j];
    }
    float inv = rsqrtf(reduce(sq) / latent + 1e-5f);
    for (int j = 0; j < 3; ++j) {
        int i             = j * 256 + threadIdx.x;
        y[t * latent + i] = __float2bfloat16_rn(vals[j] * inv * get(norm, i));
    }
}

// Keep the last three raw projections, independent of prompt chunk boundaries.
template <int Dim>
__global__ void conv_kernel(B* x, Weight weights, B* past, int n) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= Dim) { return; }
    float u = get(past, c), v = get(past, c + Dim), w = get(past, c + 2 * Dim);
    float a = get(weights, 4 * c), b = get(weights, 4 * c + 1);
    float d = get(weights, 4 * c + 2), e = get(weights, 4 * c + 3);
    for (int t = 0; t < n; ++t) {
        float z        = get(x, t * Dim + c);
        float s        = a * u + b * v + d * w + e * z;
        x[t * Dim + c] = __float2bfloat16_rn(s * sigmoid(s));
        u              = v;
        v              = w;
        w              = z;
    }
    past[c]           = __float2bfloat16_rn(u);
    past[c + Dim]     = __float2bfloat16_rn(v);
    past[c + 2 * Dim] = __float2bfloat16_rn(w);
}

// Block (piece, row j, token t): row j of the three that token t + 1 convolves with.
__global__ void history_kernel(const B* x, const B* past, B* trail, std::int64_t stride, int dim) {
    const int row = int(blockIdx.z) - 2 + int(blockIdx.y), i = blockIdx.x * 1024 + 4 * threadIdx.x;
    if (i >= dim) { return; }
    const B* from = row < 0 ? past + (row + 3) * dim : x + row * dim;
    *reinterpret_cast<uint2*>(trail + blockIdx.z * stride + blockIdx.y * dim + i) =
        *reinterpret_cast<const uint2*>(from + i);
}

// Each warp owns one complete row of the transition matrix. Decay once per
// token, then apply the three rank-one corrections in checkpoint order.
__global__ void delta_kernel(Delta d, Weight a_log, Weight dt, float* state, int n, Trail trail) {
    int h = blockIdx.y, j = 8 * blockIdx.x + threadIdx.x / 32, lane = threadIdx.x & 31;
    const int at = (h * value + j) * key + lane;
    state += at;
    float s[4];
    for (int i = 0; i < 4; ++i) { s[i] = state[i * 32]; }
    float neg = -expf(get(a_log, h)), bias = get(dt, h);
    for (int t = 0; t < n; ++t) {
        int th      = t * heads + h;
        float a     = get(d.decay, th) + bias;
        float decay = expf(neg * (a > 20.f ? a : log1pf(expf(a))));
        for (auto& x : s) { x *= decay; }
#pragma unroll
        for (int u = 0; u < 3; ++u) {
            int sub = th * 3 + u;
            float k[4], sq = 0.f, dot = 0.f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                k[i] = get(d.k, sub * key + i * 32 + lane);
                sq += k[i] * k[i];
                dot += s[i] * k[i];
            }
            float inv   = rsqrtf(warp_sum(sq) + 1e-6f);
            float err   = get(d.v, sub * value + j) - warp_sum(dot) * inv;
            float scale = sigmoid(get(d.beta, sub)) * err * inv;
            for (int i = 0; i < 4; ++i) { s[i] += scale * k[i]; }
        }
        float sq = 0.f, dot = 0.f;
        for (int i = 0; i < 4; ++i) {
            float q = get(d.q, th * key + i * 32 + lane);
            sq += q * q;
            dot += q * s[i];
        }
        float z = warp_sum(dot) * rsqrtf(key * (warp_sum(sq) + 1e-6f));
        if (!lane) { d.out[th * value + j] = __float2bfloat16_rn(z); }
        if (trail.p && t + 1 < n) {
            auto* kept = reinterpret_cast<float*>(trail.p + t * trail.stride) + at;
            for (int i = 0; i < 4; ++i) { kept[i * 32] = s[i]; }
        }
    }
    for (int i = 0; i < 4; ++i) { state[i * 32] = s[i]; }
}

__global__ void gate_kernel(B* out, const B* gate, Weight norm) {
    int i     = blockIdx.x * value + threadIdx.x;
    float g   = get(gate, i);
    float x   = get(out, i) * (g * sigmoid(g));
    float inv = rsqrtf(reduce(x * x) / value + 1e-5f);
    out[i]    = __float2bfloat16_rn(x * inv * get(norm, i % (heads * value)));
}

__global__ void norm_kernel(const B* x, Weight w, Weight bias, B* y, int dim) {
    int off   = blockIdx.x * dim;
    float sum = 0.f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) { sum += get(x, off + i); }
    float mean = reduce(sum) / dim, sq = 0.f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float z = get(x, off + i) - mean;
        sq += z * z;
    }
    float inv = rsqrtf(reduce(sq) / dim + 1e-6f);
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        y[off + i] = __float2bfloat16_rn((get(x, off + i) - mean) * inv * get(w, i) + get(bias, i));
    }
}

// One shared power of two `s` per 128 elements. Round to E4M3 times s: exactly an E4M3 code times
// s, and a BF16 value.
__device__ float round_fp8(float x, float& s) {
    unsigned bits = __float_as_uint(reduce<true>(fabsf(x)) / 448.f);
    s             = __uint_as_float((bits + 0x7fffffU) & 0x7f800000U);
    if (!s) { return 0.f; }
    float z    = fminf(448.f, fabsf(x) / s);
    float step = fmaxf(0x1p-9f, __uint_as_float(__float_as_uint(z) & 0x7f800000U) * .125f);
    return copysignf(nearbyintf(z / step) * step * s, x);
}

__global__ void store_kernel(Attention a, void* cache, const int* position, int shift) {
    int t = blockIdx.x, part = blockIdx.y, i = threadIdx.x;
    if (*position + t + shift < 0) { return; }
    float s;
    if (part >= 5) {
        int q      = t * 512 + (part - 5) * 128 + i;
        a.idx_q[q] = __float2bfloat16_rn(round_fp8(get(a.idx_q, q), s));
        return;
    }
    float x = part < 4 ? get(part < 2 ? a.k : a.v, t * 256 + (part % 2) * 128 + i)
                       : (a.idx_k ? get(a.idx_k, t * 128 + i) : 0.f);
    const std::int64_t at = *position + t + shift;
    if (!a.fp8_kv) {
        static_cast<B*>(cache)[at * cache_width + part * 128 + i] =
            __float2bfloat16_rn(part == 4 || a.round_kv ? round_fp8(x, s) : x);
        return;
    }
    const float r = round_fp8(x, s);
    auto* row     = static_cast<unsigned char*>(cache) + at * fp8_row;
    row[part * 128 + i] = s ? __nv_cvt_float_to_fp8(r / s, __NV_SATFINITE, __NV_E4M3) : 0;
    if (!i) { row[640 + part] = static_cast<unsigned char>(__float_as_uint(s) >> 23); }
    if (!part && i < fp8_row - 645) { row[645 + i] = 0; }
}

// A split covers one of `pieces` interleaved stripes for H adjacent heads. Share the
// widened keys and values across those heads but keep their original FP32 reduction order.
template <bool Fp8, int H = 1>
__global__ void attention_split_kernel(Attention a, const void* cache, const int* position,
                                       float* parts, int pieces) {
    // H > 1 only for 64 stripes (at most 32 keys each).
    __shared__ float score[H][H == 1 ? index_top / 2 : index_top / 64];
    const auto* base = static_cast<const unsigned char*>(cache);
    const int row = blockIdx.x * H, t = row / 16, head = row % 16, tid = threadIdx.x, lane = tid & 31;
    const int end = *position + t + 1, count = min(end, index_top), piece = blockIdx.y;
    const int* top = end > index_top ? a.top + t * index_top : nullptr;
    float q[H][8], high[H], sum[H]{}, out[H]{};
#pragma unroll
    for (int h = 0; h < H; ++h) {
        high[h] = -FLT_MAX;
#pragma unroll
        for (int j = 0; j < 8; ++j) { q[h][j] = get(a.q, (row + h) * 256 + j * 32 + lane); }
    }
    for (int i = tid / 32; piece + pieces * i < count; i += 8) {
        const int p = piece + pieces * i, pos = top ? top[p] : p;
        float dot[H]{};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float k = cached<Fp8>(cache, pos, j * 32 + lane);
#pragma unroll
            for (int h = 0; h < H; ++h) { dot[h] += q[h][j] * k; }
        }
#pragma unroll
        for (int h = 0; h < H; ++h) {
            const float z = warp_sum(dot[h]) * (1.f / 16.f);
            if (!lane) { score[h][i] = z; }
            high[h] = fmaxf(high[h], z);
        }
    }
#pragma unroll
    for (int h = 0; h < H; ++h) { high[h] = reduce<true>(high[h]); }
    for (int i = tid; piece + pieces * i < count; i += 256) {
#pragma unroll
        for (int h = 0; h < H; ++h) {
            const float w = expf(score[h][i] - high[h]);
            score[h][i] = w;
            sum[h] += w;
        }
    }
#pragma unroll
    for (int h = 0; h < H; ++h) { sum[h] = reduce(sum[h]); }
    for (int i = 0; piece + pieces * i < count; ++i) {
        const int p = piece + pieces * i, pos = top ? top[p] : p;
        float v;
        if constexpr (Fp8) {
            const auto* r = base + std::int64_t(pos) * fp8_row;
            const unsigned e = r[642 + (tid >> 7)], c = r[256 + tid];
            v = fp8_plain(e) ? fp8_bits(c) * fp8_scale120(e) : fp8_times(c, fp8_scale(e));
        } else {
            v = get(cache, pos * cache_width + 256 + tid);
        }
#pragma unroll
        for (int h = 0; h < H; ++h) { out[h] += score[h][i] * v; }
    }
#pragma unroll
    for (int h = 0; h < H; ++h) {
        float* part = parts + ((std::int64_t(t) * pieces + piece) * 16 + head + h) * 258;
        part[tid] = out[h];
        if (tid == 0) { part[256] = high[h], part[257] = sum[h]; }
    }
}

// Reuse the index scores after selection. Only K and V are needed, not the 128 index
// columns. Each row costs exactly 256 score words. Do not read past a sequence's live end
// when the batch limit comes from another sequence or a captured graph.
constexpr int kv_columns = 512;
__global__ void stage_kv_kernel(const unsigned char* cache, B* kv, const int* position, int n) {
    const int row = blockIdx.x * 4 + threadIdx.x / 64;
    if (row >= *position + n) { return; }
    const int d = (threadIdx.x % 64) * 8;
    const auto* src = cache + std::int64_t(row) * fp8_row;
    float v[8];
    widen8<true>(src + d, src[640 + d / 128], v);
    *reinterpret_cast<uint4*>(kv + std::int64_t(row) * kv_columns + d) =
        make_uint4(pack(v[0], v[1]), pack(v[2], v[3]), pack(v[4], v[5]), pack(v[6], v[7]));
}

// Block (token, head group): four heads of one token, sharing every cache row they read (one
// 16-byte load a lane covers a row's 256 values; the four heads' dots and weighted sums use it).
// Blocks: n * 4.
template <bool Fp8, int Pitch = cache_width>
__global__ void __launch_bounds__(256) attention_kernel(Attention a, const void* cache,
                                                       const int* position) {
    // Half precision keeps the four heads' score rows in 16 KiB, the two-head kernel's footprint.
    __shared__ __align__(16) __half score[4][index_top];
    const int bx = blockIdx.x, t = bx / 4, group = bx % 4, tid = threadIdx.x, lane = tid & 31;
    const int row = t * 16 + 4 * group;
    const int end = *position + t + 1, count = min(end, index_top);
    const int* top = end > index_top ? a.top + t * index_top : nullptr;
    // Lane l holds columns 8 l .. 8 l + 7 of the 256: one 16-byte load a row and a key.
    float2 q0[4], q1[4], q2[4], q3[4];
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        const uint4 qh = *reinterpret_cast<const uint4*>(a.q + (row + h) * 256 + 8 * lane);
        q0[h]         = pair_of(qh.x), q1[h] = pair_of(qh.y), q2[h] = pair_of(qh.z),
        q3[h]         = pair_of(qh.w);
    }
    float high[4] = {-FLT_MAX, -FLT_MAX, -FLT_MAX, -FLT_MAX};
    const auto* base = static_cast<const unsigned char*>(cache);
    for (int p = tid / 32; p < count; p += 8) {
        const int at = end > index_top ? top[p] : p;
        float dot[4];
        if constexpr (Fp8) {
            const auto* r = base + std::int64_t(at) * fp8_row;
            float k[8];
            widen8<true>(r + 8 * lane, r[640 + lane / 16], k);
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                float d = 0.f;
                d       = fmaf(q0[h].x, k[0], d), d = fmaf(q0[h].y, k[1], d);
                d       = fmaf(q1[h].x, k[2], d), d = fmaf(q1[h].y, k[3], d);
                d       = fmaf(q2[h].x, k[4], d), d = fmaf(q2[h].y, k[5], d);
                d       = fmaf(q3[h].x, k[6], d), d = fmaf(q3[h].y, k[7], d);
                dot[h]  = d;
            }
        } else {
            const uint4 kb = *reinterpret_cast<const uint4*>(
                static_cast<const B*>(cache) + std::int64_t(at) * Pitch + 8 * lane);
            const float2 k0 = pair_of(kb.x), k1 = pair_of(kb.y), k2 = pair_of(kb.z),
                         k3 = pair_of(kb.w);
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                float d = 0.f;
                d       = fmaf(q0[h].x, k0.x, d), d = fmaf(q0[h].y, k0.y, d);
                d       = fmaf(q1[h].x, k1.x, d), d = fmaf(q1[h].y, k1.y, d);
                d       = fmaf(q2[h].x, k2.x, d), d = fmaf(q2[h].y, k2.y, d);
                d       = fmaf(q3[h].x, k3.x, d), d = fmaf(q3[h].y, k3.y, d);
                dot[h]  = d;
            }
        }
        // Two heads' reductions share one butterfly: both partial dots scale by 1/16 first, so
        // the packed halves stay around the score's own magnitude. Halves the shuffle count.
#pragma unroll
        for (int h = 0; h < 4; h += 2) {
            __half2 v = __floats2half2_rn(dot[h] * (1.f / 16.f), dot[h + 1] * (1.f / 16.f));
#pragma unroll
            for (int i = 16; i; i >>= 1) { v = __hadd2(v, __shfl_xor_sync(0xffffffffu, v, i)); }
            const float2 z = __half22float2(v);
            if (!lane) {
                score[h][p]     = __float2half_rn(z.x);
                score[h + 1][p] = __float2half_rn(z.y);
            }
            high[h]     = fmaxf(high[h], z.x);
            high[h + 1] = fmaxf(high[h + 1], z.y);
        }
    }
#pragma unroll
    for (int h = 0; h < 4; ++h) { high[h] = reduce<true>(high[h]); }
    float sum0 = 0.f, sum1 = 0.f, sum2 = 0.f, sum3 = 0.f;
    for (int p = tid; p < count; p += 256) {
        const float w0 = expf(__half2float(score[0][p]) - high[0]);
        const float w1 = expf(__half2float(score[1][p]) - high[1]);
        const float w2 = expf(__half2float(score[2][p]) - high[2]);
        const float w3 = expf(__half2float(score[3][p]) - high[3]);
        score[0][p] = __float2half_rn(w0), score[1][p] = __float2half_rn(w1);
        score[2][p] = __float2half_rn(w2), score[3][p] = __float2half_rn(w3);
        sum0 += w0, sum1 += w1, sum2 += w2, sum3 += w3;
    }
    sum0 = reduce(sum0), sum1 = reduce(sum1), sum2 = reduce(sum2), sum3 = reduce(sum3);
    float o[4] = {0.f, 0.f, 0.f, 0.f};
    const float sums[4] = {sum0, sum1, sum2, sum3};
    // One value column of position `pos` (column 256 + tid), from an E4M3 or BF16 row.
    const auto value = [&](int pos) -> float {
        if constexpr (Fp8) {
            const auto* r = base + std::int64_t(pos) * fp8_row;
            const unsigned e = r[642 + (tid >> 7)];
            if (fp8_plain(e)) { return fp8_bits(r[256 + tid]) * fp8_scale120(e); }
            return fp8_times(r[256 + tid], fp8_scale(e));
        } else {
            return get(cache, pos * Pitch + 256 + tid);
        }
    };
    // Four keys at a time: the loads issue together instead of one up the other's latency, and a
    // score pair (p, p + 1) comes from one shared half2 read.
    int p = 0;
    for (; p + 4 <= count; p += 4) {
        const int s0 = end > index_top ? top[p] : p, s1 = end > index_top ? top[p + 1] : p + 1;
        const int s2 = end > index_top ? top[p + 2] : p + 2,
                  s3 = end > index_top ? top[p + 3] : p + 3;
        const float v0 = value(s0), v1 = value(s1), v2 = value(s2), v3 = value(s3);
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            const float2 wa = __half22float2(*reinterpret_cast<const __half2*>(&score[h][p]));
            const float2 wb = __half22float2(*reinterpret_cast<const __half2*>(&score[h][p + 2]));
            o[h] = fmaf(wa.x, v0, o[h]), o[h] = fmaf(wa.y, v1, o[h]);
            o[h] = fmaf(wb.x, v2, o[h]), o[h] = fmaf(wb.y, v3, o[h]);
        }
    }
    for (; p < count; ++p) {
        const int pos = end > index_top ? top[p] : p;
        const float v = value(pos);
#pragma unroll
        for (int h = 0; h < 4; ++h) { o[h] = fmaf(__half2float(score[h][p]), v, o[h]); }
    }
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        a.out[(row + h) * 256 + tid] = __float2bfloat16_rn(o[h] / sums[h]);
    }
}

__global__ void pair_kernel(const int* ids, Weight embedding, const B* prior, const B* current,
                            Weight norm_e, Weight norm_h, B* paired) {
    int t         = blockIdx.x;
    const B* emb  = static_cast<const B*>(embedding) + std::int64_t(ids ? ids[t] : t) * hidden;
    const B* prev = t ? current + (t - 1) * hidden : prior;
    const B* x    = blockIdx.y ? prev : emb;
    const B* norm = static_cast<const B*>(blockIdx.y ? norm_h : norm_e);
    float4 z[kTurns];
    float sq = 0;
#pragma unroll
    for (int j = 0; j < kTurns; ++j) { z[j] = quad(x, j * 256 + threadIdx.x); }
#pragma unroll
    for (int j = 0; j < kTurns; ++j) {
        sq += z[j].x * z[j].x + z[j].y * z[j].y + z[j].z * z[j].z + z[j].w * z[j].w;
    }
    const float inv = rsqrtf(reduce(sq) / hidden + 1e-5f);
    auto* y         = reinterpret_cast<uint2*>(paired + (2 * t + blockIdx.y) * hidden);
#pragma unroll
    for (int j = 0; j < kTurns; ++j) {
        const int i    = j * 256 + threadIdx.x;
        const float4 w = quad(norm, i);
        y[i]           = {pack(z[j].x * inv * w.x, z[j].y * inv * w.y),
                          pack(z[j].z * inv * w.z, z[j].w * inv * w.w)};
    }
}

__global__ void residual_kernel(const B* residual, const B* a, const B* b, Weight norm, B* sum,
                                B* out) {
    const int base = blockIdx.x * hidden;
    float z[hidden / 256], sq = 0;
    for (int j = 0; j < hidden / 256; ++j) {
        int i        = base + j * 256 + threadIdx.x;
        float update = (a ? get(a, i) : 0.f) + (b ? get(b, i) : 0.f);
        z[j]         = get(residual, i) + update;
        sq += z[j] * z[j];
        if (sum) { sum[i] = __float2bfloat16_rn(z[j]); }
    }
    float inv = rsqrtf(reduce(sq) / hidden + 1e-5f);
    for (int j = 0; j < hidden / 256; ++j) {
        int i         = j * 256 + threadIdx.x;
        out[base + i] = __float2bfloat16_rn(z[j] * inv * get(norm, i));
    }
}

} // namespace

void draft_input(const int* ids, Weight embedding, const B* prior, const B* current, Weight norm_e,
                 Weight norm_h, B* paired, int n, cudaStream_t stream) {
    pair_kernel<<<dim3(n, 2), 256, 0, stream>>>(ids, embedding, prior, current, norm_e, norm_h,
                                                paired);
    CUDA_CHECK(cudaGetLastError());
}

void draft_cache(Attention a, void* cache, const int* position, int n, cudaStream_t stream) {
    store_kernel<<<dim3(n, 5), 128, 0, stream>>>(a, cache, position, -1);
    CUDA_CHECK(cudaGetLastError());
}

void residual_norm(const B* residual, const B* a, const B* b, Weight norm, B* sum, B* out, int n,
                   cudaStream_t stream) {
    residual_kernel<<<n, 256, 0, stream>>>(residual, a, b, norm, sum, out);
    CUDA_CHECK(cudaGetLastError());
}

void embed(const int* tokens, Weight embedding, float* streams, int n, cudaStream_t stream) {
    embed_kernel<<<n, 256, 0, stream>>>(tokens, embedding, streams);
    CUDA_CHECK(cudaGetLastError());
}

void read(const float* streams, Weight logit, Weight norm, B* x, int n, cudaStream_t stream) {
    read_kernel<<<n, 256, 0, stream>>>(streams, logit, norm, x);
    CUDA_CHECK(cudaGetLastError());
}

void write(float* streams, const Connection& c, const B* update, const B* extra, int n,
           cudaStream_t stream) {
    write_kernel<<<dim3(n, 3), 256, 0, stream>>>(streams, c.write, c.retention, update, extra);
    CUDA_CHECK(cudaGetLastError());
}

std::size_t linear_fp16_scratch_bytes(int rows, int cols, int n) {
    return ops::detail::sm70::bf16_product_bytes(rows, cols, n);
}

void linear_fp16(Weight weights, const B* x, void* y, int stride, int rows, int cols, int n,
                 bool fp32, void* scratch, std::size_t scratch_bytes, float* out_plane,
                 int out_plane_values, cudaStream_t stream, bool reuse_x, bool f16_weights) {
    auto* const bytes = static_cast<std::byte*>(scratch);
    const std::size_t act = ops::detail::sm70::activation_bytes(cols, n);
    if (scratch_bytes <= act) { throw std::logic_error("Mistral 5 Nano: fp16 product scratch"); }
    int band;
    if (f16_weights) {
        // The weights are already FP16: scratch holds only the activation plane; the output plane
        // (FP32, or FP16 of twice the values) is the band's limit.
        const std::int64_t out_cap = std::int64_t(out_plane_values) * (fp32 ? 1 : 2);
        band = rows;
        while (band > 1 && !(fp32 || std::int64_t(band) * n <= out_cap)) { band = band * 3 / 4; }
        band = std::max(8, band / 8 * 8);
    } else {
        band = int((scratch_bytes - act) / (std::size_t(cols) * 2 + 4));
        band = std::min(std::max(band, 1), rows);
        const auto fits = [&](int b) {
            return ops::detail::sm70::bf16_product_bytes(b, cols, n) <= scratch_bytes &&
                   (fp32 || std::int64_t(b) * n <= out_plane_values);
        };
        while (band > 1 && !fits(band)) { band = band * 3 / 4; }
    }
    for (int first = 0; first < rows; first += band) {
        const int count = std::min(band, rows - first);
        const B* wband  = static_cast<const B*>(weights) + std::int64_t(first) * cols;
        const __half* hband = static_cast<const __half*>(weights) + std::int64_t(first) * cols;
        // The FP16 activation plane at the head of `scratch` serves every band and, when the
        // caller says so, every projection of the same input.
        const bool convert_x = !(reuse_x || first > 0);
        if (fp32) {
            if (f16_weights) {
                ops::detail::sm70::f16_product(hband, count, cols, x, n,
                                               static_cast<float*>(y) + first, stride, bytes,
                                               stream, convert_x);
            } else {
                ops::detail::sm70::bf16_product(wband, count, cols, x, n,
                                                static_cast<float*>(y) + first, stride, bytes,
                                                stream, convert_x);
            }
        } else if (f16_weights) {
            auto* const half_plane = reinterpret_cast<__half*>(out_plane);
            ops::detail::sm70::f16_product_half(hband, count, cols, x, n, half_plane, count, bytes,
                                                stream, convert_x);
            B* const target = static_cast<B*>(y) + first;
            if (count % 8 == 0 && stride % 8 == 0 &&
                (reinterpret_cast<std::uintptr_t>(target) % 16) == 0) {
                round_half_kernel<<<dim3((count / 8 + 255) / 256, n), 256, 0, stream>>>(
                    half_plane, target, count, stride);
            } else {
                round_half_scalar_kernel<<<dim3((count + 255) / 256, n), 256, 0, stream>>>(
                    half_plane, target, count, stride);
            }
        } else {
            ops::detail::sm70::bf16_product(wband, count, cols, x, n, out_plane, count, bytes,
                                            stream, convert_x);
            round_kernel<<<dim3((count + 255) / 256, n), 256, 0, stream>>>(
                out_plane, static_cast<B*>(y) + first, count, stride);
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

namespace {

// Eight values per thread: one 16-byte BF16 load, one 16-byte FP16 store, the wide products'
// saturation (sm70::bf16x2_to_f16x2).
__global__ void dense_to_f16_kernel(const uint4* __restrict__ from, uint4* __restrict__ to,
                                    std::int64_t vectors) {
    const std::int64_t i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < vectors) {
        const uint4 v = from[i];
        to[i]         = make_uint4(ops::detail::sm70::bf16x2_to_f16x2(v.x),
                                   ops::detail::sm70::bf16x2_to_f16x2(v.y),
                                   ops::detail::sm70::bf16x2_to_f16x2(v.z),
                                   ops::detail::sm70::bf16x2_to_f16x2(v.w));
    }
}

__global__ void dense_to_f16_scalar_kernel(__nv_bfloat16* p, std::int64_t count) {
    const std::int64_t i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) {
        __nv_bfloat16* at = p + i;
        __half h          = __float2half_rn(__bfloat162float(*at));
        *reinterpret_cast<__half*>(at) = h;
    }
}

} // namespace

void dense_to_f16(Weight weights, std::int64_t values, cudaStream_t stream) {
    auto* const p = const_cast<std::uint8_t*>(static_cast<const std::uint8_t*>(weights));
    if ((reinterpret_cast<std::uintptr_t>(p) % 16) == 0 && (values % 8) == 0) {
        const std::int64_t vectors = values / 8;
        dense_to_f16_kernel<<<unsigned((vectors + 255) / 256), 256, 0, stream>>>(
            reinterpret_cast<const uint4*>(p), reinterpret_cast<uint4*>(p), vectors);
    } else {
        dense_to_f16_scalar_kernel<<<unsigned((values + 255) / 256), 256, 0, stream>>>(
            reinterpret_cast<__nv_bfloat16*>(p), values);
    }
    CUDA_CHECK(cudaGetLastError());
}

void linear_fp32(Weight weights, const B* x, void* y, int stride, int rows, int cols, int n,
                 bool fp32, float* space, cublasHandle_t blas, cudaStream_t stream) {
    const auto widen = [&](const B* from, float* to, int count) {
        constexpr int block = kTurns * 256;
        widen_kernel<<<(count + block - 1) / block, 256, 0, stream>>>(from, to, count);
    };
    const int tokens = std::min(n, product_input / cols);
    const int tile   = std::min({rows, product_weights / cols, product_output / tokens});
    float* inputs    = space + product_weights;
    float* outputs   = inputs + product_input;
    for (int t = 0; t < n; t += tokens) {
        const int m = std::min(tokens, n - t);
        widen(x + std::int64_t(t) * cols, inputs, m * cols);
        for (int r = 0; r < rows; r += tile) {
            const int count = std::min(tile, rows - r);
            widen(static_cast<const B*>(weights) + std::int64_t(r) * cols, space, count * cols);
            const std::int64_t at = std::int64_t(t) * stride + r;
            float* out            = fp32 ? static_cast<float*>(y) + at : outputs;
            const float one = 1.f, zero = 0.f;
            if (cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, count, m, cols, &one, space, cols,
                            inputs, cols, &zero, out, fp32 ? stride : count) !=
                CUBLAS_STATUS_SUCCESS) {
                throw std::runtime_error("Mistral 5 Nano: cublasSgemm failed");
            }
            if (!fp32) {
                round_kernel<<<dim3((count + 255) / 256, m), 256, 0, stream>>>(
                    outputs, static_cast<B*>(y) + at, count, stride);
            }
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

void activate(B* x, int count, cudaStream_t stream) {
    activate_kernel<<<(count + 255) / 256, 256, 0, stream>>>(x, count);
    CUDA_CHECK(cudaGetLastError());
}

void route(const float* logits, Weight bias, int* ids, float* weights, int n, cudaStream_t stream) {
    route_kernel<<<n, experts, 0, stream>>>(logits, static_cast<const float*>(bias), ids, weights);
    CUDA_CHECK(cudaGetLastError());
}

void moe(const Layer& l, const void* const* table, const int* ids, const float* weights,
         const B* input, B* intermediate, B* products, B* result, void* workspace, int n,
         cudaStream_t stream) {
    if (n * selected >= grouped_pairs) {
        grouped_experts(l, table, ids, input, intermediate, products, workspace, n, stream);
    } else {
        narrow_experts(l, table, ids, input, intermediate, products, n, stream);
    }
    combine(l, products, weights, result, n, stream);
}

void combine(const Layer& l, const B* products, const float* weights, B* result, int n,
             cudaStream_t stream) {
    combine_kernel<<<n, 256, 0, stream>>>(products, weights, l.latent_norm, result);
    CUDA_CHECK(cudaGetLastError());
}

void combine_partial(const B* products, const float* weights, const int* ids, float* out, int n,
                     cudaStream_t stream) {
    partial_kernel<<<n, 256, 0, stream>>>(products, weights, ids, out);
    CUDA_CHECK(cudaGetLastError());
}

void combine_norm(const float* z, Weight norm, B* result, int n, cudaStream_t stream) {
    norm_kernel<<<n, 256, 0, stream>>>(z, norm, result);
    CUDA_CHECK(cudaGetLastError());
}

void add_partial(float* into, const float* from, int count, cudaStream_t stream) {
    add_kernel<<<(count + 255) / 256, 256, 0, stream>>>(into, from, count);
    CUDA_CHECK(cudaGetLastError());
}

void delta(const Layer& l, Delta d, B* conv, float* state, void* workspace, int n, Trail trail,
           cudaStream_t stream) {
    if (n >= span_tokens) {
        delta_spans(l, d, conv, state, workspace, n, stream);
    } else {
        if (trail.p && n > 1) {
            int offset      = 0;
            const auto keep = [&](const B* x, int dim) {
                history_kernel<<<dim3((dim + 1023) / 1024, 3, n - 1), 256, 0, stream>>>(
                    x, conv + offset,
                    reinterpret_cast<B*>(trail.p + state_values * sizeof(float)) + offset,
                    std::int64_t(trail.stride / sizeof(B)), dim);
                offset += 3 * dim;
            };
            keep(d.q, 3072);
            keep(d.k, 9216);
            keep(d.v, 4608);
        }
        conv_kernel<3072><<<12, 256, 0, stream>>>(d.q, l.q_conv, conv, n);
        conv_kernel<9216><<<36, 256, 0, stream>>>(d.k, l.k_conv, conv + 3 * 3072, n);
        conv_kernel<4608><<<18, 256, 0, stream>>>(d.v, l.v_conv, conv + 3 * (3072 + 9216), n);
        delta_kernel<<<dim3(value / 8, heads), 256, 0, stream>>>(d, l.a_log, l.dt, state, n, trail);
    }
    gate_kernel<<<n * heads, value, 0, stream>>>(d.out, d.gate, l.o_norm);
    CUDA_CHECK(cudaGetLastError());
}

void norm(const B* x, Weight weight, Weight bias, B* out, int dim, int n, cudaStream_t stream) {
    norm_kernel<<<n, 256, 0, stream>>>(x, weight, bias, out, dim);
    CUDA_CHECK(cudaGetLastError());
}

void attend(Attention a, void* cache, const int* position, int limit, int rows, float* parts, int n,
            cudaStream_t stream) {
    store_kernel<<<dim3(n, a.idx_q ? 9 : 5), 128, 0, stream>>>(a, cache, position, 0);
    if (limit > index_top) { select_positions(a, cache, position, limit, rows, n, stream); }
    if (!attend_tiles(a, cache, position, parts, n, stream)) {
        int pieces = 1;
        while (pieces < 64 && n * 16 * pieces < 2048) { pieces *= 2; }
        if (pieces == 1) {
            // The next selector cannot reuse scores until attention finishes on this stream.
            // index_stride(limit) >= limit, so 256 score rows cover every packed K/V row.
            static_assert(kv_columns * sizeof(B) == 256 * sizeof(unsigned));
            if (a.fp8_kv && rows >= 256 && a.scores &&
                reinterpret_cast<std::uintptr_t>(a.scores) % alignof(uint4) == 0 &&
                ops::current_device_volta()) {
                auto* kv = reinterpret_cast<B*>(a.scores);
                stage_kv_kernel<<<(limit + 3) / 4, 256, 0, stream>>>(
                    static_cast<const unsigned char*>(cache), kv, position, n);
                attention_kernel<false, kv_columns><<<n * 4, 256, 0, stream>>>(a, kv, position);
            } else if (a.fp8_kv) {
                attention_kernel<true><<<n * 4, 256, 0, stream>>>(a, cache, position);
            } else {
                attention_kernel<false><<<n * 4, 256, 0, stream>>>(a, cache, position);
            }
        } else {
            if (a.fp8_kv && pieces == 64 && limit >= 128 && ops::current_device_volta()) {
                constexpr int heads_per_block = 4;
                attention_split_kernel<true, heads_per_block>
                    <<<dim3(n * (16 / heads_per_block), pieces), 256, 0, stream>>>(
                        a, cache, position, parts, pieces);
            } else if (a.fp8_kv) {
                attention_split_kernel<true>
                    <<<dim3(n * 16, pieces), 256, 0, stream>>>(a, cache, position, parts, pieces);
            } else {
                attention_split_kernel<false>
                    <<<dim3(n * 16, pieces), 256, 0, stream>>>(a, cache, position, parts, pieces);
            }
            merge_attention(a, parts, pieces, n, stream);
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

namespace {
constexpr int vision_dim = 2048;

__global__ void vision_norm_kernel(B* x, const B* update, Weight norm, B* out) {
    int t = blockIdx.x;
    float z[8], sq = 0;
    for (int j = 0; j < 8; ++j) {
        int i = t * vision_dim + j * 256 + threadIdx.x;
        if (update) { x[i] = __float2bfloat16_rn(get(x, i) + get(update, i)); }
        z[j] = get(x, i);
        sq += z[j] * z[j];
    }
    float inv = rsqrtf(reduce(sq) / vision_dim + 1e-5f);
    for (int j = 0; j < 8; ++j) {
        int c                   = j * 256 + threadIdx.x;
        out[t * vision_dim + c] = __float2bfloat16_rn(z[j] * inv * get(norm, c));
    }
}

// Pixtral concatenates the even y frequencies and the odd x frequencies.
__global__ void vision_rope_kernel(B* q, B* k, int grid_width) {
    int t = blockIdx.x, j = threadIdx.x % 64;
    int position  = j < 32 ? t / grid_width : t % grid_width;
    int frequency = (j % 32) * 2 + (j / 32);
    float s, c;
    sincosf(position * powf(10000.f, -float(frequency) / 64.f), &s, &c);
    for (int i = threadIdx.x; i < vision_dim / 2; i += blockDim.x) {
        int a    = t * vision_dim + 2 * i;
        float q0 = get(q, a), q1 = get(q, a + 1), k0 = get(k, a), k1 = get(k, a + 1);
        q[a]     = __float2bfloat16_rn(q0 * c - q1 * s);
        q[a + 1] = __float2bfloat16_rn(q1 * c + q0 * s);
        k[a]     = __float2bfloat16_rn(k0 * c - k1 * s);
        k[a + 1] = __float2bfloat16_rn(k1 * c + k0 * s);
    }
}

__global__ void vision_act_kernel(B* gate, const B* up, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) { return; }
    float x = get(gate, i);
    float y = up ? x * sigmoid(x) * get(up, i)
                 : .5f * x * (1.f + tanhf(.7978845608028654f * (x + .044715f * x * x * x)));
    gate[i] = __float2bfloat16_rn(y);
}

__global__ void merge_kernel(const B* x, B* out, int grid_width) {
    int cell = blockIdx.x;
    int base = (cell / (grid_width / 2)) * 2 * grid_width + (cell % (grid_width / 2)) * 2;
    for (int i = threadIdx.x; i < vision_dim; ++i) {
        for (int j = 0; j < 4; ++j) {
            out[(cell * vision_dim + i) * 4 + j] =
                x[(base + j / 2 * grid_width + j % 2) * vision_dim + i];
        }
    }
}

// Older devices use an online softmax, one warp per output head.
__global__ void vision_simt(const B* q, const B* k, const B* v, B* out, int n) {
    int lane = threadIdx.x % 32, head = (blockIdx.x * 4 + threadIdx.x / 32);
    int base  = head * 128;
    float sum = 0, high = -FLT_MAX, z[4] = {};
    for (int t = 0; t < n; ++t) {
        int at    = t * vision_dim + (head % 16) * 128;
        float dot = 0;
        for (int j = 0; j < 4; ++j) {
            dot += get(q, base + 32 * j + lane) * get(k, at + 32 * j + lane);
        }
        dot        = warp_sum(dot) * rsqrtf(128.f);
        float next = fmaxf(dot, high), weight = expf(dot - next), decay = expf(high - next);
        sum = sum * decay + weight;
        for (int j = 0; j < 4; ++j) { z[j] = z[j] * decay + weight * get(v, at + 32 * j + lane); }
        high = next;
    }
    for (int j = 0; j < 4; ++j) { out[base + 32 * j + lane] = __float2bfloat16_rn(z[j] / sum); }
}

__global__ void overlay_kernel(float* r, const B* x) {
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        float value = get(x, blockIdx.x * hidden + i);
        for (int s = 0; s < 3; ++s) { r[(3 * blockIdx.x + s) * hidden + i] = value; }
    }
}

__global__ void save_kernel(const float* r, B* out) {
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        out[blockIdx.x * hidden + i] = __float2bfloat16_rn(r[3 * blockIdx.x * hidden + i]);
    }
}
} // namespace

void vision_norm(B* x, const B* update, Weight norm, B* out, int n, cudaStream_t stream) {
    vision_norm_kernel<<<n, 256, 0, stream>>>(x, update, norm, out);
    CUDA_CHECK(cudaGetLastError());
}

void vision_rope(B* q, B* k, int n, int grid_width, cudaStream_t stream) {
    vision_rope_kernel<<<n, 256, 0, stream>>>(q, k, grid_width);
    CUDA_CHECK(cudaGetLastError());
}

void vision_activation(B* gate, const B* up, int count, cudaStream_t stream) {
    vision_act_kernel<<<(count + 255) / 256, 256, 0, stream>>>(gate, up, count);
    CUDA_CHECK(cudaGetLastError());
}

void vision_merge(const B* x, B* out, int n, int grid_width, cudaStream_t stream) {
    merge_kernel<<<n / 4, 256, 0, stream>>>(x, out, grid_width);
    CUDA_CHECK(cudaGetLastError());
}

void vision_attention_simt(const B* q, const B* k, const B* v, B* out, int n, cudaStream_t stream) {
    vision_simt<<<n * 4, 128, 0, stream>>>(q, k, v, out, n);
    CUDA_CHECK(cudaGetLastError());
}

void overlay(float* streams, const B* vectors, int n, cudaStream_t stream) {
    overlay_kernel<<<n, 256, 0, stream>>>(streams, vectors);
    CUDA_CHECK(cudaGetLastError());
}

void save_embeddings(const float* streams, B* out, int n, cudaStream_t stream) {
    save_kernel<<<n, 256, 0, stream>>>(streams, out);
    CUDA_CHECK(cudaGetLastError());
}
} // namespace ninfer::models::mistral5::kernels
