// The BF16 projections of a few tokens: several matrices with one input in one launch, so that a
// decode step streams a layer's weights without a launch's ramp for each matrix.
#include "models/mistral5/device_math.cuh"

#include "core/device_launch.h"
#include "ops/common/device_tier.h"
#include "ops/hyper_connection/coded_bf16.cuh"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <stdexcept>

namespace ninfer::models::mistral5::kernels {
namespace {

constexpr int kWarps = 8, kChunk = 256; // a block's warps, a load's columns

struct Parts {
    Projection at[projection_parts];
    int count = 0;
};

// Eight columns of WR rows (a warp's), as BF16 words or in their 12-bit form
// (ops/hyper_connection/coded_bf16.cuh).
template <bool Coded, int WR>
struct Columns;

template <int WR>
struct Columns<false, WR> {
    uint4 w[WR];

    __device__ __forceinline__ void load(const unsigned char* at, int r, int cols, int c,
                                         int lane) {
        w[r] = *reinterpret_cast<const uint4*>(at + std::int64_t(r) * cols * 2 + 512 * c +
                                               16 * lane);
    }

    __device__ __forceinline__ uint4 words(int r, int) const { return w[r]; }
};

template <int WR>
struct Columns<true, WR> {
    uint2 low[WR];
    unsigned codes[WR];
    uint4 tail[WR];

    __device__ __forceinline__ void load(const unsigned char* at, int r, int cols, int c,
                                         int lane) {
        constexpr std::int64_t bytes = ops::detail::kCodedBytes<kChunk>;
        const auto* p = at + (std::int64_t(r) * (cols / kChunk) + c) * bytes;
        low[r]        = *reinterpret_cast<const uint2*>(p + 8 * lane);
        codes[r]      = *reinterpret_cast<const unsigned*>(p + kChunk + 4 * lane);
        tail[r]       = *reinterpret_cast<const uint4*>(p + kChunk / 2 * 3);
    }

    __device__ __forceinline__ uint4 words(int r, int lane) const {
        uint4 out = ops::detail::coded_words(low[r].x, low[r].y, codes[r],
                                             ops::detail::coded_base4(tail[r]));
        for (int k = 0; k < ops::detail::coded_exceptions(tail[r]); ++k) {
            const unsigned record = ops::detail::coded_exception(tail[r], k);
            const int index       = int(record & 511u) - 8 * lane;
            if (index < 0 || index >= 8) { continue; }
            unsigned& word  = index < 4 ? (index < 2 ? out.x : out.y) : (index < 6 ? out.z : out.w);
            const int shift = index & 1 ? 24 : 8;
            word            = (word & ~(0x7fu << shift)) | (record >> 9) << shift;
        }
        return out;
    }
};

// Weight pairs of one word: BF16 bits, or FP16 bits on the converted (Volta/Turing) matrices.
template <bool Half>
__device__ __forceinline__ float2 wpair(unsigned word) {
    if constexpr (Half) {
        return __half22float2(*reinterpret_cast<const half2*>(&word));
    } else {
        return pair_of(word);
    }
}

// Warp w of a block holds WR rows, each as 32 partial FP32 sums; lane l multiplies columns
// 8 l .. 8 l + 7 of every 256, the next 256 already on their way.
template <int N, int WR, bool Coded, bool Half = false>
__device__ __forceinline__ void project_rows(const Projection& part, int first,
                                             const B* __restrict__ x, int cols, int n) {
    const int lane = threadIdx.x & 31, chunks = cols / kChunk;
    const std::int64_t row_bytes =
        Coded ? chunks * ops::detail::kCodedBytes<kChunk> : std::int64_t(cols) * 2;
    const auto* w = static_cast<const unsigned char*>(part.weights.data) + first * row_bytes;
    const auto* v = reinterpret_cast<const uint4*>(x) + lane;

    struct Chunk {
        Columns<Coded, WR> w;
        uint4 x[N];
    };

    const auto load = [&](Chunk& z, int c) {
        if (c >= chunks) { return; }
#pragma unroll
        for (int r = 0; r < WR; ++r) {
            if (first + r < part.rows) { z.w.load(w, r, cols, c, lane); }
        }
#pragma unroll
        for (int t = 0; t < N; ++t) {
            if (t < n) { z.x[t] = v[t * (cols / 8) + 32 * c]; }
        }
    };
    float sum[WR][N] = {};
    Chunk even{}, odd{};
    const auto add = [&](const Chunk& z, int c) {
        if (c >= chunks) { return; }
#pragma unroll
        for (int r = 0; r < WR; ++r) {
            const uint4 words = z.w.words(r, lane);
            const float2 a = wpair<Half>(words.x), b = wpair<Half>(words.y),
                         d = wpair<Half>(words.z), e = wpair<Half>(words.w);
#pragma unroll
            for (int t = 0; t < N; ++t) {
                const float2 p = pair_of(z.x[t].x), q = pair_of(z.x[t].y), s = pair_of(z.x[t].z),
                             u = pair_of(z.x[t].w);
                float f        = sum[r][t];
                f = fmaf(a.x, p.x, f), f = fmaf(a.y, p.y, f);
                f = fmaf(b.x, q.x, f), f = fmaf(b.y, q.y, f);
                f = fmaf(d.x, s.x, f), f = fmaf(d.y, s.y, f);
                f = fmaf(e.x, u.x, f), f = fmaf(e.y, u.y, f);
                sum[r][t] = f;
            }
        }
    };
    load(even, 0);
    load(odd, 1);
    for (int c = 0; c < chunks; c += 2) {
        Chunk now = even;
        load(even, c + 2);
        add(now, c);
        now = odd;
        load(odd, c + 3);
        add(now, c + 1);
    }
#pragma unroll
    for (int r = 0; r < WR; ++r) {
#pragma unroll
        for (int t = 0; t < N; ++t) {
            const float z = warp_sum(sum[r][t]);
            if (lane || t >= n || first + r >= part.rows) { continue; }
            const std::int64_t at =
                std::int64_t(t) * (part.stride > 0 ? part.stride : part.rows) + first + r;
            if (part.fp32) {
                static_cast<float*>(part.out)[at] = z;
            } else {
                static_cast<B*>(part.out)[at] = __float2bfloat16_rn(z);
            }
        }
    }
}

// Block b: kWarps * WR rows of one matrix.
template <int N, int WR>
__global__ void __launch_bounds__(256, WR == 2 ? 2 : 1)
    project_kernel(Parts parts, const B* __restrict__ x, int cols, int n) {
    constexpr int rows = kWarps * WR;
    int tile = blockIdx.x, which = 0;
    while (tile >= (parts.at[which].rows + rows - 1) / rows) {
        tile -= (parts.at[which++].rows + rows - 1) / rows;
    }
    const Projection& part = parts.at[which];
    const int first        = tile * rows + (threadIdx.x >> 5) * WR;
    if constexpr (N == 3) {
        // Two MTP drafts and the current token. Only all-F16 lists take this specialization.
        project_rows<3, WR, false, true>(part, first, x, cols, 3);
    } else if (part.weights.coded) {
        project_rows<N, WR, true>(part, first, x, cols, n);
    } else if (part.weights.f16) {
        project_rows<N, WR, false, true>(part, first, x, cols, n);
    } else {
        project_rows<N, WR, false>(part, first, x, cols, n);
    }
}

} // namespace

void project(const Projection* list, int count, const B* x, int cols, int n, cudaStream_t stream) {
    if (count < 1 || count > projection_parts || n < 1 || n > projection_tokens || cols % kChunk) {
        throw std::logic_error("Mistral 5 projections: invalid shape");
    }
    Parts parts;
    parts.count = count;
    bool coded = false, all_f16 = true;
    for (int i = 0; i < count; ++i) {
        parts.at[i] = list[i];
        coded |= list[i].weights.coded;
        all_f16 &= list[i].weights.f16;
    }
    // A launch of fewer blocks than the card holds in a few waves leaves its rows' bandwidth on
    // the table: smaller blocks (fewer rows a warp) split the same rows over more of them.
    const auto blocks_with = [&](int rows) {
        int total = 0;
        for (int i = 0; i < count; ++i) { total += (list[i].rows + rows - 1) / rows; }
        return total;
    };
    const int tiles32 = blocks_with(kWarps * 4), tiles16 = blocks_with(kWarps * 2),
              tiles8  = blocks_with(kWarps);
    const int narrow = tiles32 >= 160 ? 2 : tiles16 >= 160 ? 2 : 1;
    const auto launch = [&]<int N>() {
        if (narrow == 4 && N != 3) {
            project_kernel<N, 4><<<tiles32, 256, 0, stream>>>(parts, x, cols, n);
        } else if (narrow >= 2) {
            project_kernel<N, 2><<<tiles16, 256, 0, stream>>>(parts, x, cols, n);
        } else {
            project_kernel<N, 1><<<tiles8, 256, 0, stream>>>(parts, x, cols, n);
        }
    };
    if (n == 1) {
        launch.template operator()<1>();
    } else if (n == 2 && !coded) { // on Blackwell the kernel for four reads 12-bit words faster
        launch.template operator()<2>();
    } else if (n == 3 && all_f16 && !coded && ops::current_device_volta()) {
        launch.template operator()<3>();
    } else if (n <= 4) {
        launch.template operator()<4>();
    } else {
        launch.template operator()<8>();
    }
    CUDA_CHECK(cudaGetLastError());
}

void decode(const Matrix& matrix, int first, int rows, int cols, B* out, cudaStream_t stream) {
    ops::detail::launch_coded_decode(
        kChunk, static_cast<const unsigned char*>(matrix.data) + matrix_bytes(matrix, first, cols),
        std::int64_t(rows) * cols, out, stream);
}

namespace {
// One warp a 32-value block of a Q5_0 row: d = max / 15 (code 31 is +15 d, code 0 is -16 d).
__global__ void quantize_q5_0_kernel(const B* __restrict__ from, std::uint8_t* __restrict__ to,
                                     int blocks_per_row) {
    const int block = blockIdx.x, lane = threadIdx.x;
    const int row = block / blocks_per_row, b = block % blocks_per_row;
    const float v = __bfloat162float(from[std::int64_t(row) * blocks_per_row * 32 + b * 32 + lane]);
    float amax = fabsf(v);
#pragma unroll
    for (int i = 16; i; i >>= 1) { amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, i)); }
    const float d   = amax / 15.0f;
    const float inv = d > 0.0f ? 1.0f / d : 0.0f;
    const int q     = d > 0.0f ? max(0, min(31, __float2int_rn(v * inv) + 16)) : 16;
    const unsigned qh = __ballot_sync(0xffffffffu, ((q >> 4) & 1) != 0);
    const int hi = __shfl_xor_sync(0xffffffffu, q, 16);
    if (lane >= 16) { return; }
    std::uint8_t* block_bytes = to + std::int64_t(block) * 22;
    if (lane == 0) {
        const __half h = __float2half(d);
        unsigned short bits;
        std::memcpy(&bits, &h, sizeof(bits));
        block_bytes[0] = static_cast<std::uint8_t>(bits & 0xFFu);
        block_bytes[1] = static_cast<std::uint8_t>(bits >> 8);
        for (int i = 0; i < 4; ++i) {
            block_bytes[2 + i] = static_cast<std::uint8_t>((qh >> (8 * i)) & 0xFFu);
        }
    }
    block_bytes[6 + lane] = static_cast<std::uint8_t>((q & 0xFu) | ((hi & 0xFu) << 4));
}
} // namespace

void quantize_q5_0(const B* from, void* blocks, int rows, int cols, cudaStream_t stream) {
    if (cols % 32) { throw std::logic_error("Mistral 5 Q5_0 head: columns not whole blocks"); }
    const int blocks_per_row = cols / 32;
    quantize_q5_0_kernel<<<unsigned(std::int64_t(rows) * blocks_per_row), 32, 0, stream>>>(
        from, static_cast<std::uint8_t*>(blocks), blocks_per_row);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::models::mistral5::kernels
