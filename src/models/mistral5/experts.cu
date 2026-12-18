// The routed MXFP4 experts of a prompt chunk, with the pairs grouped by expert.
//
// An expert's rows are 17-byte blocks of 32 columns: an E8M0 scale and 32 E2M1 codes, the low
// nibble of code byte j column j and its high nibble column j + 16. Every E2M1 value is exact in
// BF16, so a block enters BF16 m16n8k16 products as its codes. The products of one block start from
// zero, take the block's scale in FP32 and join the row's FP32 sum in column order: a sum depends
// only on its row and its pair, not on the pairs around it.
#include "models/mistral5/device_math.cuh"

#include "core/device_launch.h"
#include "ops/common/device_tier.h"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"
#include "ops/linear/gguf/ggml_bridge.h"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace ninfer::models::mistral5::kernels {
namespace {

constexpr int kRows = 64, kPairs = 128, kCols = 32, kPitch = kCols + 8, kWarps = 8, kStages = 3;
constexpr int kBlock = 17;

__device__ __forceinline__ float block_scale(unsigned exponent) {
    return exponent ? __uint_as_float(exponent << 23) : 0x1p-127f;
}

// Four codes, one a byte of `codes` from bit `shift`, as BF16 pairs.
__device__ __forceinline__ void codes_bf16(unsigned codes, int shift, unsigned& a, unsigned& b) {
    codes >>= shift;
    unsigned pick = codes & 0x07070707u;
    pick          = __byte_perm(pick | (pick >> 4), 0, 0x4420) & 0x7777u;
    // The low and the high bytes of 0, .5, 1, 1.5, 2, 3, 4 and 6.
    const unsigned low  = __byte_perm(0xC0800000u, 0xC0804000u, pick);
    const unsigned high = __byte_perm(0x3F3F3F00u, 0x40404040u, pick) | (codes & 0x08080808u) << 4;
    a                   = __byte_perm(low, high, 0x5140);
    b                   = __byte_perm(low, high, 0x7362);
}

// Block (row tile, active slot): 64 rows of one expert against its pairs, 128 at a time. Thread
// (row, quarter) unpacks eight codes of its row a step, from two aligned words loaded two steps
// ahead; the pairs' inputs arrive with cp.async.
template <int K, int N, bool Up>
__global__ void __launch_bounds__(kWarps * 32, 2)
    grouped_kernel(Weight base, const void* const* table, const int* __restrict__ bounds,
                   const int* __restrict__ sorted, const int* __restrict__ active,
                   const int* __restrict__ active_count, const B* __restrict__ x,
                   B* __restrict__ y) {
#if !defined(NINFER_PRE_SM80_DEVICE)
    static_assert(N % kRows == 0 && K % kCols == 0 && K / kCols % 2 == 0);
    if (int(blockIdx.y) >= *active_count) { return; }
    constexpr int kSteps = K / kCols, kStride = kSteps * kBlock;
    __shared__ __align__(16) B ws[2][kRows][kPitch];
    __shared__ float scales[2][kRows];
    __shared__ __align__(16) B xs[kStages][kPairs][kPitch];
    const int e = active[blockIdx.y], begin = bounds[e], end = bounds[e + 1];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tig = lane & 3;
    const int wm = warp & 1, wn = warp >> 1, row0 = blockIdx.x * kRows;
    const int own = tid >> 2, quarter = tid & 3;
    const auto* w = table ? static_cast<const unsigned char*>(table[(Up ? 0 : 3) * experts + e])
                          : static_cast<const unsigned char*>(base) + std::int64_t(e) * N * kStride;
    w += (row0 + own) * kStride + 1 + 4 * quarter;

    struct Codes {
        unsigned low, high, scale;
    };

    const auto fetch = [&](Codes& c, int step) {
        if (step >= kSteps) { return; }
        const auto at = reinterpret_cast<std::uintptr_t>(w + step * kBlock);
        c.low         = *reinterpret_cast<const unsigned*>(at & ~std::uintptr_t(3));
        c.high        = *reinterpret_cast<const unsigned*>((at + 3) & ~std::uintptr_t(3));
        if (quarter == 0) { c.scale = w[step * kBlock - 1]; }
    };
    const auto unpack = [&](const Codes& c, int step) {
        if (step >= kSteps) { return; }
        const unsigned shift =
            8 * (unsigned(reinterpret_cast<std::uintptr_t>(w + step * kBlock)) & 3);
        const unsigned codes = __funnelshift_rc(c.low, c.high, shift);
        uint2 a, b;
        codes_bf16(codes, 0, a.x, a.y);
        codes_bf16(codes, 4, b.x, b.y);
        B* row                                            = ws[step & 1][own];
        *reinterpret_cast<uint2*>(row + 4 * quarter)      = a;
        *reinterpret_cast<uint2*>(row + 16 + 4 * quarter) = b;
        if (quarter == 0) { scales[step & 1][own] = block_scale(c.scale); }
    };
    for (int g = begin; g < end; g += kPairs) {
        const int n = min(kPairs, end - g);
        const B* from[2];
#    pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int p = 64 * i + own;
            from[i] = p < n ? x + std::int64_t(Up ? sorted[g + p] / selected : sorted[g + p]) * K +
                                  8 * quarter
                            : nullptr;
        }
        const auto load = [&](int step) {
            if (step < kSteps) {
#    pragma unroll
                for (int i = 0; i < 2; ++i) {
                    if (from[i]) {
                        ops::cp_async<16, ops::Cache::cg>(
                            &xs[step % kStages][64 * i + own][8 * quarter], from[i] + step * kCols);
                    }
                }
            }
            ops::cp_commit();
        };
        const bool computes = 32 * wn < n;
        float acc[2][4][4];
#    pragma unroll
        for (int i = 0; i < 32; ++i) { acc[i / 16][i / 4 % 4][i % 4] = 0.f; }
        const auto run = [&](int step) {
            if (!computes) { return; }
            const auto& a_rows = ws[step & 1];
            const auto& b_rows = xs[step % kStages];
            float part[2][4][4];
#    pragma unroll
            for (int i = 0; i < 32; ++i) { part[i / 16][i / 4 % 4][i % 4] = 0.f; }
#    pragma unroll
            for (int k = 0; k < kCols; k += 16) {
                unsigned a[2][4], b[4][2];
#    pragma unroll
                for (int m = 0; m < 2; ++m) {
                    ops::ldmatrix_x4(
                        a[m][0], a[m][1], a[m][2], a[m][3],
                        ops::smem_addr(
                            &a_rows[32 * wm + 16 * m + (lane & 15)][k + 8 * (lane >> 4)]));
                    ops::ldmatrix_x4(
                        b[2 * m][0], b[2 * m][1], b[2 * m + 1][0], b[2 * m + 1][1],
                        ops::smem_addr(&b_rows[32 * wn + 16 * m + (lane & 7) + 8 * (lane >> 4)]
                                              [k + 8 * ((lane >> 3) & 1)]));
                }
#    pragma unroll
                for (int i = 0; i < 8; ++i) {
                    auto& c       = part[i / 4][i % 4];
                    const auto& u = a[i / 4];
                    ops::mma_bf16(c[0], c[1], c[2], c[3], u[0], u[1], u[2], u[3], b[i % 4][0],
                                  b[i % 4][1]);
                }
            }
#    pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float scale = scales[step & 1][32 * wm + 16 * (i / 2) + 8 * (i % 2) + gid];
#    pragma unroll
                for (int j = 0; j < 8; ++j) {
                    float& sum = acc[i / 2][j / 2][2 * (i % 2) + j % 2];
                    sum        = fmaf(part[i / 2][j / 2][2 * (i % 2) + j % 2], scale, sum);
                }
            }
        };
        Codes even{}, odd{};
        __syncthreads(); // the previous pairs' last reads are done
        fetch(even, 0);
        fetch(odd, 1);
        load(0);
        load(1);
        unpack(even, 0);
        fetch(even, 2);
        const auto advance = [&](Codes& next, int step) {
            ops::cp_wait<kStages - 2>();
            __syncthreads(); // this step's rows and pairs are in place, the last step's read
            unpack(next, step + 1);
            fetch(next, step + 3);
            load(step + 2);
            run(step);
        };
        for (int step = 0; step < kSteps; step += 2) {
            advance(odd, step);
            advance(even, step + 1);
        }
        if (!computes) { continue; }
#    pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int p = 32 * wn + 8 * (j / 2) + 2 * tig + j % 2;
            if (p >= n) { continue; }
            B* out = y + std::int64_t(sorted[g + p]) * N + row0 + 32 * wm + gid;
#    pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float sum                 = acc[i / 2][j / 2][2 * (i % 2) + j % 2];
                out[16 * (i / 2) + 8 * (i % 2)] = __float2bfloat16_rn(Up ? relu2(sum) : sum);
            }
        }
    }
#endif
}

// The same grouping without tensor cores: eight rows a block, 32 pairs at a time, lane l
// multiplying columns [8 l, 8 l + 8) of every 256. A row's codes are decoded once for its pairs.
template <int K, int N, bool Up>
__global__ void __launch_bounds__(128)
    grouped_simt_kernel(Weight base, const void* const* table, const int* __restrict__ bounds,
                        const int* __restrict__ sorted, const int* __restrict__ active,
                        const int* __restrict__ active_count, const B* __restrict__ x,
                        B* __restrict__ y) {
    if (int(blockIdx.y) >= *active_count) { return; }
    constexpr int kStride = K / kCols * kBlock, kGroup = 32, kPiece = 256;
    static_assert(K % kPiece == 0 && N % 8 == 0);
    __shared__ __align__(16) B xs[kGroup][kPiece];
    const int e = active[blockIdx.y], begin = bounds[e], end = bounds[e + 1];
    const int tid = threadIdx.x, lane = tid & 31, row0 = blockIdx.x * 8 + 2 * (tid >> 5);
    const auto* w = table ? static_cast<const unsigned char*>(table[(Up ? 0 : 3) * experts + e])
                          : static_cast<const unsigned char*>(base) + std::int64_t(e) * N * kStride;
    w += row0 * kStride + lane / 4 * kBlock;
    const int byte = 1 + 8 * (lane & 1), shift = lane & 2 ? 4 : 0;
    for (int g = begin; g < end; g += kGroup) {
        const int n = min(kGroup, end - g);
        float acc[2][kGroup];
#pragma unroll
        for (int i = 0; i < 2 * kGroup; ++i) { acc[i / kGroup][i % kGroup] = 0.f; }
        for (int c = 0; c < K; c += kPiece) {
            __syncthreads();
            for (int i = tid; i < n * (kPiece / 8); i += 128) {
                const int p = i / (kPiece / 8), v = i % (kPiece / 8);
                const std::int64_t from =
                    std::int64_t(Up ? sorted[g + p] / selected : sorted[g + p]);
                reinterpret_cast<uint4*>(xs[p])[v] =
                    *reinterpret_cast<const uint4*>(x + from * K + c + 8 * v);
            }
            __syncthreads();
            float wf[2][8];
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const auto* block = w + r * kStride + c / kCols * kBlock;
                const float scale = block_scale(block[0]);
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    unsigned codes = 0, a, b;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        codes |= unsigned(block[byte + 4 * i + j]) << 8 * j;
                    }
                    codes_bf16(codes, shift, a, b);
                    const float2 p = pair_of(a), q = pair_of(b);
                    wf[r][4 * i] = p.x * scale, wf[r][4 * i + 1] = p.y * scale;
                    wf[r][4 * i + 2] = q.x * scale, wf[r][4 * i + 3] = q.y * scale;
                }
            }
#pragma unroll
            for (int p = 0; p < kGroup; ++p) {
                if (p >= n) { break; }
                const uint4 bits  = reinterpret_cast<const uint4*>(xs[p])[lane];
                const float2 f[4] = {pair_of(bits.x), pair_of(bits.y), pair_of(bits.z),
                                     pair_of(bits.w)};
#pragma unroll
                for (int r = 0; r < 2; ++r) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        acc[r][p] = fmaf(wf[r][2 * j], f[j].x, acc[r][p]);
                        acc[r][p] = fmaf(wf[r][2 * j + 1], f[j].y, acc[r][p]);
                    }
                }
            }
        }
#pragma unroll
        for (int r = 0; r < 2; ++r) {
#pragma unroll
            for (int p = 0; p < kGroup; ++p) {
                if (p >= n) { break; }
                const float sum = warp_sum(acc[r][p]);
                if (!lane) {
                    y[std::int64_t(sorted[g + p]) * N + row0 + r] =
                        __float2bfloat16_rn(Up ? relu2(sum) : sum);
                }
            }
        }
    }
}

// A few pairs, those with an expert (an ID of -1: another stage's pair): block (row tile, pair), 32
// rows of one expert against one input. Thread (row, quarter) holds eight of the row's 32 columns
// modulo 32 as FP32 sums of their own, which end in one fixed tree; it loads the codes of kAhead
// blocks at a time. The CPU's rows (cpu_rows.h) are these bit for bit: every weight is exact, and
// each sum one fused operation a column.
template <int K, int N, bool Up>
__global__ void __launch_bounds__(128)
    narrow_kernel(Weight base, const void* const* table, const int* __restrict__ ids,
                  const B* __restrict__ x, B* __restrict__ y) {
    constexpr int kSteps = K / kCols, kStride = kSteps * kBlock, kAhead = 8, kTile = 32;
    static_assert(kSteps % kAhead == 0 && N % kTile == 0);
    __shared__ __align__(16) float xs[K];
    const int tid = threadIdx.x, pair = blockIdx.y, e = ids[pair];
    if (e < 0) { return; }
    const int row = blockIdx.x * kTile + (tid >> 2), quarter = tid & 3;
    const auto* from =
        reinterpret_cast<const uint2*>(x + std::int64_t(Up ? pair / selected : pair) * K);
    const auto* w = table ? static_cast<const unsigned char*>(table[(Up ? 0 : 3) * experts + e])
                          : static_cast<const unsigned char*>(base) + std::int64_t(e) * N * kStride;
    w += row * kStride;
    for (int i = tid; i < K / 4; i += 128) {
        const uint2 bits = from[i];
        const float2 a = pair_of(bits.x), b = pair_of(bits.y);
        reinterpret_cast<float4*>(xs)[i] = {a.x, a.y, b.x, b.y};
    }
    float acc[2][4] = {};
    __syncthreads();
    for (int first = 0; first < kSteps; first += kAhead) {
        unsigned low[kAhead], high[kAhead], scale[kAhead];
#pragma unroll
        for (int i = 0; i < kAhead; ++i) {
            const auto* block = w + (first + i) * kBlock;
            const auto at     = reinterpret_cast<std::uintptr_t>(block + 1 + 4 * quarter);
            low[i]            = *reinterpret_cast<const unsigned*>(at & ~std::uintptr_t(3));
            high[i]           = *reinterpret_cast<const unsigned*>((at + 3) & ~std::uintptr_t(3));
            scale[i]          = *block;
        }
#pragma unroll
        for (int i = 0; i < kAhead; ++i) {
            const auto at        = reinterpret_cast<std::uintptr_t>(w + (first + i) * kBlock + 1);
            const unsigned codes = __funnelshift_rc(low[i], high[i], 8 * (unsigned(at) & 3));
            const float s        = block_scale(scale[i]);
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const float4 v = *reinterpret_cast<const float4*>(
                    &xs[(first + i) * kCols + 16 * half + 4 * quarter]);
                unsigned a, b;
                codes_bf16(codes, 4 * half, a, b);
                const float2 p = pair_of(a), q = pair_of(b);
                acc[half][0] = __fmaf_rn(__fmul_rn(p.x, s), v.x, acc[half][0]);
                acc[half][1] = __fmaf_rn(__fmul_rn(p.y, s), v.y, acc[half][1]);
                acc[half][2] = __fmaf_rn(__fmul_rn(q.x, s), v.z, acc[half][2]);
                acc[half][3] = __fmaf_rn(__fmul_rn(q.y, s), v.w, acc[half][3]);
            }
        }
    }
    float sum = ((acc[0][0] + acc[1][0]) + (acc[0][1] + acc[1][1])) +
                ((acc[0][2] + acc[1][2]) + (acc[0][3] + acc[1][3]));
    sum += __shfl_xor_sync(0xffffffff, sum, 1);
    sum += __shfl_xor_sync(0xffffffff, sum, 2);
    if (!quarter) { y[std::int64_t(pair) * N + row] = __float2bfloat16_rn(Up ? relu2(sum) : sum); }
}

// Volta's tensor-core route for the MXFP4 experts (ops::gguf::moe_matrix_product, sm_70): the
// products of at most kSm70Tokens tokens (its pairs) per call, so the FP32 planes and FP16
// activation planes stay within `expert_workspace_bytes`'s extra room.
constexpr int kSm70Tokens = 2048;

std::size_t sm70_product_bytes(int tokens) {
    const std::size_t pairs = std::size_t(tokens) * selected;
    return ops::gguf::moe_matrix_activation_bytes(latent, int(pairs)) +
           pairs * width * sizeof(float) + ops::gguf::moe_matrix_activation_bytes(width, int(pairs)) +
           pairs * latent * sizeof(float);
}

// The FP32 up products through the experts' activation into the BF16 intermediate rows, and the
// FP32 down products rounded to the BF16 rows `combine` reads.
__global__ void sm70_activate_kernel(const float* __restrict__ from, B* __restrict__ to,
                                     std::int64_t count) {
    const std::int64_t i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) { to[i] = __float2bfloat16_rn(relu2(from[i])); }
}

__global__ void sm70_round_kernel(const float* __restrict__ from, B* __restrict__ to,
                                  std::int64_t count) {
    const std::int64_t i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) { to[i] = __float2bfloat16_rn(from[i]); }
}

// Block p: the CPU's row of pair p, which neither stage of the call computed.
__global__ void take_kernel(const uint4* from, uint4* to, const int* cached, const int* missing,
                            const int* cpu) {
    const int p = blockIdx.x;
    if (!*cpu || cached[p] >= 0 || missing[p] >= 0) { return; }
    const int i = p * (latent / 8) + threadIdx.x;
    to[i]       = from[i];
}


// ---- Volta: prepacked MXFP4 expert banks (mma.m8n8k4 fragment layout) --------------------------
// Layout of one expert's matrix (rows N, columns K), same bytes as the GGUF blocks: first
// [tile N/32][group K/16][lane 32] uint2 codes, then [tile][group/2][lane 32] E8M0 bytes. Lane l
// of a tile holds 16 codes (in the k-order below) of row col(l) = ((l >> 2) & 3) * 8 + (l & 3) +
// ((l & 16) ? 4 : 0); the byte is the scale of the 32-value block the group lies in. With the
// k-order, pk_fp4x8()'s out[i] = (position i, position i + 4) is the adjacent-k half2 pair the MMA's
// B fragment takes (from dnv2003/v100-skinny / the vLLM SM70 MoE prepack).
__device__ constexpr unsigned char kPrepackKOrder[16] = {0, 2, 4, 6, 1, 3, 5, 7,
                                                         8, 10, 12, 14, 9, 11, 13, 15};

__global__ void prepack_mxfp4_kernel(const std::uint8_t* __restrict__ src,
                                     std::uint8_t* __restrict__ dst, int rows, int k,
                                     std::int64_t stride, int groups, int tiles) {
    const int g = int(blockIdx.x), tile = int(blockIdx.y), e = int(blockIdx.z);
    const int lane = int(threadIdx.x);
    const int row  = tile * 32 + ((lane >> 2) & 3) * 8 + (lane & 3) + ((lane & 16) ? 4 : 0);
    if (row >= rows) { return; }
    const std::int64_t row_bytes = std::int64_t(k / 32) * 17;
    const std::uint8_t* blk =
        src + std::int64_t(e) * stride + row * row_bytes + std::int64_t(g >> 1) * 17;
    const int shift = (g & 1) * 4;
    unsigned lo = 0, hi = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const unsigned a = (blk[1 + kPrepackKOrder[2 * j]] >> shift) & 0xFu;
        const unsigned b = (blk[1 + kPrepackKOrder[2 * j + 1]] >> shift) & 0xFu;
        lo |= (a | (b << 4)) << (8 * j);
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const unsigned a = (blk[1 + kPrepackKOrder[8 + 2 * j]] >> shift) & 0xFu;
        const unsigned b = (blk[1 + kPrepackKOrder[8 + 2 * j + 1]] >> shift) & 0xFu;
        hi |= (a | (b << 4)) << (8 * j);
    }
    std::uint8_t* out = dst + std::int64_t(e) * stride;
    reinterpret_cast<uint2*>(out)[(std::size_t(tile) * groups + g) * 32 + lane] =
        make_uint2(lo, hi);
    if ((g & 1) == 0) {
        out[std::size_t(tiles) * groups * 32 * 8 +
            (std::size_t(tile) * (groups / 2) + (g >> 1)) * 32 + lane] = blk[0];
    }
}

// Eight E2M1 codes (a word's nibbles 0..7): out[i] = half2(code i, code i + 4) as the card's
// 2^-14-biased binary16 value (exact), so out[i] * 2^14 is the code's value.
__device__ __forceinline__ void pk_fp4x8(unsigned q, half2* out) {
    const unsigned evens = ((q << 4) & 0x80808080u) | ((q << 1) & 0x0e0e0e0eu);
    const unsigned odds  = (q & 0x80808080u) | ((q >> 3) & 0x0e0e0e0eu);
    const unsigned w[4]  = {__byte_perm(evens, 0, 0x2404), __byte_perm(odds, 0, 0x2404),
                            __byte_perm(evens, 0, 0x3414), __byte_perm(odds, 0, 0x3414)};
    out[0]               = *reinterpret_cast<const half2*>(&w[0]);
    out[1]               = *reinterpret_cast<const half2*>(&w[1]);
    out[2]               = *reinterpret_cast<const half2*>(&w[2]);
    out[3]               = *reinterpret_cast<const half2*>(&w[3]);
}

__device__ __forceinline__ float pk_pair_lo(unsigned w) {
    return __bfloat162float(__ushort_as_bfloat16(static_cast<unsigned short>(w & 0xFFFFu)));
}
__device__ __forceinline__ float pk_pair_hi(unsigned w) {
    return __bfloat162float(__ushort_as_bfloat16(static_cast<unsigned short>(w >> 16)));
}

__device__ __forceinline__ void pk_mma884(float (&c)[8], unsigned a0, unsigned a1, unsigned b0,
                                          unsigned b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
    asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]),
                   "+f"(c[6]), "+f"(c[7])
                 : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
#else
    (void)c;
    (void)a0;
    (void)a1;
    (void)b0;
    (void)b1;
#endif
}

// The prefill product of one (expert, 32-pair tile): a block of eight warps x 32 output columns.
// Activations are the MMA's A (eight tokens a fragment), weights the B (quad pairs split the 32
// columns). Each block stages the tile's activation rows in shared memory (one chunk of four
// 16-k groups at a time, double buffered) instead of each warp re-reading them from global; the
// lane count of token tiles is a template parameter so the MMA loops carry no predicates.
template <int K, int N, int NRB, bool Up>
__device__ __forceinline__ void pk_tile(
    const uint2* __restrict__ cb, const std::uint8_t* __restrict__ sb,
    const __half* __restrict__ plane, std::int64_t k_padded, int first, int columns,
    const std::int32_t* __restrict__ sorted, const float* __restrict__ factors, const int lane,
    const int r8, const int qp, const int h, const int nt, __half (*sa)[32][72],
    void* __restrict__ out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
    constexpr int G = K / 16, CH = 4, chunks = G / CH;
    const int tid = int(threadIdx.x);
    float acc[NRB][8];
#pragma unroll
    for (int rb = 0; rb < NRB; ++rb) {
#pragma unroll
        for (int i = 0; i < 8; ++i) { acc[rb][i] = 0.f; }
    }
    const auto load_chunk = [&](int c, int buf) {
        const int tok = tid >> 3, seg = tid & 7;
        const uint4 v = *reinterpret_cast<const uint4*>(
            plane + std::int64_t(first + (tok < columns ? tok : 0)) * k_padded + c * 64 + seg * 8);
        *reinterpret_cast<uint4*>(&sa[buf][tok][seg * 8]) = v;
    };
    load_chunk(0, 0);
    const half2 fold = __float2half2_rn(16384.f);
    for (int c = 0; c < chunks; ++c) {
        __syncthreads();
        const int buf = c & 1;
        const int g0  = c * CH;
#pragma unroll
        for (int j = 0; j < CH; ++j) {
            const int g        = g0 + j;
            const uint2 q      = cb[std::size_t(g) * 32];
            const unsigned se  = sb[std::size_t(g >> 1) * 32];
            const float sf     = se ? __uint_as_float(unsigned(se) << 23) : 0x1p-127f;
            const __half2 sc   = __half2half2(__float2half_rn(sf));
            half2 t[8];
            pk_fp4x8(q.x, t);
            pk_fp4x8(q.y, t + 4);
#pragma unroll
            for (int i = 0; i < 8; ++i) { t[i] = __hmul2(__hmul2(t[i], fold), sc); }
            const unsigned* bb = reinterpret_cast<const unsigned*>(t);
            uint4 a0[NRB], a1[NRB];
#pragma unroll
            for (int rb = 0; rb < NRB; ++rb) {
                const __half* xr = &sa[buf][rb * 8 + r8][j * 16];
                a0[rb]           = *reinterpret_cast<const uint4*>(xr);
                a1[rb]           = *reinterpret_cast<const uint4*>(xr + 8);
            }
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const unsigned b0 = bb[2 * e], b1 = bb[2 * e + 1];
#pragma unroll
                for (int rb = 0; rb < NRB; ++rb) {
                    const unsigned x0 = (e < 2) ? (e == 0 ? a0[rb].x : a0[rb].z)
                                                : (e == 2 ? a1[rb].x : a1[rb].z);
                    const unsigned x1 = (e < 2) ? (e == 0 ? a0[rb].y : a0[rb].w)
                                                : (e == 2 ? a1[rb].y : a1[rb].w);
                    pk_mma884(acc[rb], x0, x1, b0, b1);
                }
            }
        }
        if (c + 1 < chunks) { load_chunk(c + 1, buf ^ 1); }
    }
#pragma unroll
    for (int rb = 0; rb < NRB; ++rb) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int row = rb * 8 + ((i & 2) | (h ? 4 : 0) | (lane & 1));
            const int col = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
            if (row < columns) {
                const float v    = acc[rb][i] * factors[first + row];
                const std::int64_t at =
                    std::int64_t(sorted[first + row]) * N + nt * 32 + qp * 8 + col;
                static_cast<B*>(out)[at] =
                    __float2bfloat16_rn(Up ? relu2(v) : v);
            }
        }
    }
#endif
}

template <int K, int N, bool Up>
__global__ void __launch_bounds__(256) prepacked_moe_kernel(
    const void* const* __restrict__ table, std::int64_t k_padded,
    const __half* __restrict__ plane, const float* __restrict__ factors,
    const std::int32_t* __restrict__ bounds, const std::int32_t* __restrict__ sorted,
    const std::int32_t* __restrict__ tiles, const std::int32_t* __restrict__ tile_count,
    void* __restrict__ out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
    constexpr int G = K / 16, kTiles = N / 32;
    if (int(blockIdx.y) >= *tile_count) { return; }
    const int tile    = tiles[blockIdx.y];
    const int expert  = tile & 0xFFFF;
    const int first   = bounds[expert] + (tile >> 16) * 32;
    const int columns = min(32, bounds[expert + 1] - first);
    const int nrb     = (columns + 7) >> 3;
    const int nt      = int(blockIdx.x) * 8 + int(threadIdx.x >> 5);
    const int lane    = int(threadIdx.x & 31), qp = (lane >> 2) & 3, h = lane >> 4;
    const int r8      = (lane & 3) + 4 * h;
    const uint2* codes = static_cast<const uint2*>(table[expert]);
    const std::uint8_t* scales =
        reinterpret_cast<const std::uint8_t*>(codes + std::size_t(kTiles) * G * 32);
    const uint2* cb        = codes + std::size_t(nt) * G * 32 + lane;
    const std::uint8_t* sb = scales + std::size_t(nt) * (G / 2) * 32 + lane;
    __shared__ __align__(16) __half sa[2][32][72];
    if (nrb == 4) {
        pk_tile<K, N, 4, Up>(cb, sb, plane, k_padded, first, columns, sorted, factors, lane, r8, qp,
                             h, nt, sa, out);
    } else if (nrb == 3) {
        pk_tile<K, N, 3, Up>(cb, sb, plane, k_padded, first, columns, sorted, factors, lane, r8, qp,
                             h, nt, sa, out);
    } else if (nrb == 2) {
        pk_tile<K, N, 2, Up>(cb, sb, plane, k_padded, first, columns, sorted, factors, lane, r8, qp,
                             h, nt, sa, out);
    } else {
        pk_tile<K, N, 1, Up>(cb, sb, plane, k_padded, first, columns, sorted, factors, lane, r8, qp,
                             h, nt, sa, out);
    }
#else
    (void)table; (void)k_padded; (void)plane; (void)factors; (void)bounds; (void)sorted;
    (void)tiles; (void)tile_count; (void)out;
#endif
}

// Few pairs on Volta from the prepacked layout: block (row tile of 32, pair), eight warps
// splitting the K groups; lane l owns row col(l). Eight warps (not four) because a verify batch
// offers only ~300 active blocks: twice the warps keep the SM's issue and memory slots busy.
template <int K, int N, bool Up>
__global__ void __launch_bounds__(512) pk_narrow_kernel(const void* const* __restrict__ table,
                                                        const int* __restrict__ ids,
                                                        const B* __restrict__ x,
                                                        B* __restrict__ y) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
    constexpr int G = K / 16, kTiles = N / 32;
    __shared__ float xs[K];
    __shared__ float part[16][32];
    const int pair = int(blockIdx.y), e = ids[pair];
    if (e < 0) { return; }
    const int tid = int(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const auto* from = reinterpret_cast<const uint2*>(
        x + std::int64_t(Up ? pair / selected : pair) * K);
    for (int i = tid; i < K / 4; i += 512) {
        const uint2 bits = from[i];
        reinterpret_cast<float4*>(xs)[i] =
            make_float4(pk_pair_lo(bits.x), pk_pair_hi(bits.x), pk_pair_lo(bits.y),
                        pk_pair_hi(bits.y));
    }
    __syncthreads();
    const uint2* codes = static_cast<const uint2*>(table[(Up ? 0 : 3) * experts + e]);
    const std::uint8_t* scales =
        reinterpret_cast<const std::uint8_t*>(codes + std::size_t(kTiles) * G * 32);
    const int tile          = int(blockIdx.x);
    const uint2* cb         = codes + std::size_t(tile) * G * 32 + lane;
    const std::uint8_t* sb  = scales + std::size_t(tile) * (G / 2) * 32 + lane;
    float acc = 0.f;
    for (int g = warp; g < G; g += 16) {
        const uint2 q     = cb[std::size_t(g) * 32];
        const unsigned se = sb[std::size_t(g >> 1) * 32];
        const float sff   = se ? __uint_as_float((unsigned(se) + 14u) << 23) : 0x1p-113f;
        half2 w[8];
        pk_fp4x8(q.x, w);
        pk_fp4x8(q.y, w + 4);
        const float* xg = xs + g * 16;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float2 wf = __half22float2(w[j]);
            acc = fmaf(__fmul_rn(wf.x, sff), xg[2 * j], acc);
            acc = fmaf(__fmul_rn(wf.y, sff), xg[2 * j + 1], acc);
        }
    }
    part[warp][lane] = acc;
    __syncthreads();
    if (warp == 0) {
        float sum = (part[0][lane] + part[1][lane]) + (part[2][lane] + part[3][lane]);
        sum += (part[4][lane] + part[5][lane]) + (part[6][lane] + part[7][lane]);
        sum += (part[8][lane] + part[9][lane]) + (part[10][lane] + part[11][lane]);
        sum += (part[12][lane] + part[13][lane]) + (part[14][lane] + part[15][lane]);
        const int row   = ((lane >> 2) & 3) * 8 + (lane & 3) + ((lane & 16) ? 4 : 0);
        y[std::int64_t(pair) * N + tile * 32 + row] =
            __float2bfloat16_rn(Up ? relu2(sum) : sum);
    }
#else
    (void)table;
    (void)ids;
    (void)x;
    (void)y;
#endif
}

} // namespace

void take_rows(const void* rows, B* products, const int* cached, const int* missing, const int* cpu,
               int n, cudaStream_t stream) {
    take_kernel<<<n * selected, latent / 8, 0, stream>>>(
        static_cast<const uint4*>(rows), reinterpret_cast<uint4*>(products), cached, missing, cpu);
    CUDA_CHECK(cudaGetLastError());
}

void narrow_experts(const Layer& l, const void* const* table, const int* ids, const B* input,
                    B* intermediate, B* products, int n, cudaStream_t stream, bool prepacked) {
    if (prepacked) {
        pk_narrow_kernel<latent, width, true><<<dim3(width / 32, n * selected), 512, 0, stream>>>(
            table, ids, input, intermediate);
        pk_narrow_kernel<width, latent, false><<<dim3(latent / 32, n * selected), 512, 0, stream>>>(
            table, ids, intermediate, products);
    } else {
        narrow_kernel<latent, width, true>
            <<<dim3(width / 32, n * selected), 128, 0, stream>>>(l.w1, table, ids, input,
                                                                 intermediate);
        narrow_kernel<width, latent, false><<<dim3(latent / 32, n * selected), 128, 0, stream>>>(
            l.w2, table, ids, intermediate, products);
    }
    CUDA_CHECK(cudaGetLastError());
}

// Host: the product kernels' launch over the routing's 32-pair tiles.
template <int K, int N, bool Up>
static void launch_prepacked(const void* const* table, const ops::gguf::MoeRouting& routing,
                             int max_active, int pairs, int k_padded, const void* activation,
                             void* out, cudaStream_t stream) {
    const auto* plane   = static_cast<const __half*>(activation);
    const auto* factors = reinterpret_cast<const float*>(plane + std::size_t(pairs) * k_padded);
    const int listed    = (pairs + 31) / 32 + max_active;
    if (listed > routing.tile_capacity) {
        throw std::invalid_argument("mistral5 prepacked experts: too few listed tiles");
    }
    prepacked_moe_kernel<K, N, Up><<<dim3(N / 256, listed), 256, 0, stream>>>(
        table, k_padded, plane, factors, routing.bounds, routing.sorted,
        routing.tiles + std::size_t(routing.tile_capacity), routing.tile_count + 1, out);
    CUDA_CHECK(cudaGetLastError());
}

void prepack_mxfp4_experts(void* bank, int count, int rows, int k, void* temp,
                           std::size_t temp_bytes, cudaStream_t stream) {
    if (count <= 0 || rows <= 0 || rows % 32 != 0 || k <= 0 || k % 32 != 0) {
        throw std::invalid_argument("mistral5 prepack: unsupported expert bank geometry");
    }
    const std::int64_t stride = std::int64_t(rows) * (k / 32 * 17);
    const int groups = k / 16, tiles = rows / 32;
    const int chunk = std::max(1, std::min(count, int(temp_bytes / std::size_t(stride))));
    auto* const bytes = static_cast<std::uint8_t*>(bank);
    for (int e0 = 0; e0 < count; e0 += chunk) {
        const int m = std::min(chunk, count - e0);
        CUDA_CHECK(cudaMemcpyAsync(temp, bytes + std::int64_t(e0) * stride,
                                   std::size_t(m) * stride, cudaMemcpyDeviceToDevice, stream));
        prepack_mxfp4_kernel<<<dim3(groups, tiles, m), 32, 0, stream>>>(
            static_cast<const std::uint8_t*>(temp), bytes + std::int64_t(e0) * stride, rows, k,
            stride, groups, tiles);
    }
    CUDA_CHECK(cudaGetLastError());
}

std::size_t expert_workspace_bytes(int n) {
    std::size_t bytes = ops::gguf::moe_routing_bytes(experts, n * selected);
    if (ops::current_device_tier() == ops::DeviceTier::Volta) {
        bytes += sm70_product_bytes(kSm70Tokens) + 4 * std::size_t(experts) * sizeof(const void*) + 256;
    }
    return bytes;
}

template <int K, int N, bool Up>
static void launch_prepacked(const void* const* table, const ops::gguf::MoeRouting& routing,
                             int max_active, int pairs, int k_padded, const void* activation,
                             void* out, cudaStream_t stream);

// Volta: the FP16 tensor-core products over the same MXFP4 blocks, the pairs grouped by expert
// for each chunk of kSm70Tokens tokens.
void volta_experts(const Layer& l, const void* const* table, const int* ids, const B* input,
                   B* intermediate, B* products, void* workspace, int n, cudaStream_t stream,
                   bool prepacked) {
    auto* const extra = reinterpret_cast<std::byte*>(
        (reinterpret_cast<std::uintptr_t>(workspace) +
         ops::gguf::moe_routing_bytes(experts, n * selected) + 255) /
        256 * 256);
    auto* const table_slot = reinterpret_cast<const void**>(extra);
    const void* const* tables = table;
    std::vector<const void*> pointers;
    if (tables == nullptr) {
        // The banks' layout: expert e's rows of w1 (width rows of latent) then of w2 (latent rows
        // of width), packed as 17-byte MXFP4 blocks.
        pointers.assign(4 * std::size_t(experts), nullptr);
        const auto* w1 = static_cast<const std::byte*>(l.w1);
        const auto* w2 = static_cast<const std::byte*>(l.w2);
        for (int e = 0; e < experts; ++e) {
            pointers[e] = w1 + std::int64_t(e) * width * (latent / 32 * 17);
            pointers[3 * std::size_t(experts) + e] =
                w2 + std::int64_t(e) * latent * (width / 32 * 17);
        }
        CUDA_CHECK(cudaMemcpyAsync(table_slot, pointers.data(), pointers.size() * sizeof(void*),
                                   cudaMemcpyHostToDevice, stream));
        tables = table_slot;
    }
    auto* const plane1 = reinterpret_cast<std::byte*>(table_slot + 4 * std::size_t(experts) + 32);
    const std::size_t max_pairs = std::size_t(kSm70Tokens) * selected;
    const std::size_t act1 = ops::gguf::moe_matrix_activation_bytes(latent, int(max_pairs));
    const std::size_t act2 = ops::gguf::moe_matrix_activation_bytes(width, int(max_pairs));
    auto* const act_in = plane1;
    auto* const up_out = reinterpret_cast<float*>(plane1 + act1);
    auto* const middle = plane1 + act1 + max_pairs * width * sizeof(float);
    auto* const down_out =
        reinterpret_cast<float*>(plane1 + act1 + max_pairs * width * sizeof(float) + act2);
    const ops::gguf::MoeTable w1{static_cast<const void* const*>(tables),
                                 std::int64_t(latent / 32 * kBlock), width, latent, true, false};
    const ops::gguf::MoeTable w2{static_cast<const void* const*>(tables) + 3 * std::size_t(experts),
                                 std::int64_t(width / 32 * kBlock), latent, width, true, false};
    const auto plan1 = ops::gguf::moe_matrix_activation(ops::gguf::GgmlType::MXFP4, latent, false);
    const auto plan2 = ops::gguf::moe_matrix_activation(ops::gguf::GgmlType::MXFP4, width, false);
    for (int t0 = 0; t0 < n; t0 += kSm70Tokens) {
        const int m     = std::min(kSm70Tokens, n - t0);
        const int pairs = m * selected;
        const int* chunk_ids = ids + std::int64_t(t0) * selected;
        const auto r = ops::gguf::moe_sort_routes(chunk_ids, pairs, experts, workspace, stream);
        const int active = std::max(1, std::min(pairs, experts));
        auto* const inter    = intermediate + std::int64_t(t0) * selected * width;
        auto* const out_rows = products + std::int64_t(t0) * selected * latent;
        const auto* const x = input + std::int64_t(t0) * latent;
        ops::gguf::quantize_moe_matrix_activation(plan1, x, r, pairs, selected, act_in, stream);
        const std::int64_t up_count = std::int64_t(pairs) * width;
        if (prepacked) {
            // The prepacked kernel writes the BF16 intermediate itself (relu2 + round): no FP32
            // up plane and no separate activation pass.
            launch_prepacked<latent, width, true>(static_cast<const void* const*>(tables), r,
                                                  active, pairs, plan1.k_padded, act_in, inter,
                                                  stream);
        } else {
            ops::gguf::moe_matrix_product(ops::gguf::GgmlType::MXFP4, w1, r, active, pairs, true,
                                          act_in, up_out, stream);
            sm70_activate_kernel<<<unsigned((up_count + 255) / 256), 256, 0, stream>>>(
                up_out, inter, up_count);
        }
        ops::gguf::quantize_moe_matrix_activation(plan2, inter, r, pairs, 1, middle, stream);
        const std::int64_t down_count = std::int64_t(pairs) * latent;
        if (prepacked) {
            launch_prepacked<width, latent, false>(static_cast<const void* const*>(tables) +
                                                       3 * std::size_t(experts),
                                                   r, active, pairs, plan2.k_padded, middle,
                                                   out_rows, stream);
        } else {
            ops::gguf::moe_matrix_product(ops::gguf::GgmlType::MXFP4, w2, r, active, pairs, true,
                                          middle, down_out, stream);
            sm70_round_kernel<<<unsigned((down_count + 255) / 256), 256, 0, stream>>>(
                down_out, out_rows, down_count);
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

void grouped_experts(const Layer& l, const void* const* table, const int* ids, const B* input,
                     B* intermediate, B* products, void* workspace, int n, cudaStream_t stream,
                     bool prepacked) {
    const int pairs = n * selected;
    const auto r    = ops::gguf::moe_sort_routes(ids, pairs, experts, workspace, stream);
    const int slots = std::min(pairs, experts);
    const auto tier = ops::current_device_tier();
    if (tier == ops::DeviceTier::Ampere || tier == ops::DeviceTier::Blackwell) {
        grouped_kernel<latent, width, true><<<dim3(width / kRows, slots), kWarps * 32, 0, stream>>>(
            l.w1, table, r.bounds, r.sorted, r.active, r.active_count, input, intermediate);
        grouped_kernel<width, latent, false>
            <<<dim3(latent / kRows, slots), kWarps * 32, 0, stream>>>(
                l.w2, table, r.bounds, r.sorted, r.active, r.active_count, intermediate, products);
    } else if (tier == ops::DeviceTier::Volta) {
        volta_experts(l, table, ids, input, intermediate, products, workspace, n, stream,
                      prepacked);
        return;
    } else {
        grouped_simt_kernel<latent, width, true><<<dim3(width / 8, slots), 128, 0, stream>>>(
            l.w1, table, r.bounds, r.sorted, r.active, r.active_count, input, intermediate);
        grouped_simt_kernel<width, latent, false><<<dim3(latent / 8, slots), 128, 0, stream>>>(
            l.w2, table, r.bounds, r.sorted, r.active, r.active_count, intermediate, products);
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::models::mistral5::kernels
