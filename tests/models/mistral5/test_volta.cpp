// Volta Mistral 5: cache representation and verification dispatch must not change results.
#include <cstdint>
#include "models/mistral5/kernels.h"
#include "core/device_buffer.h"
#include "cuda_availability.h"
#include <cuda_fp16.h>

#include <cmath>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
using namespace ninfer;
using namespace ninfer::models::mistral5;
namespace k = kernels;
using k::B;

void check(cudaError_t err) {
    if (err != cudaSuccess) { throw std::runtime_error(cudaGetErrorString(err)); }
}

std::mt19937 gen(915);

template <class T>
T* inputs(DeviceBuffer& buf, bool sign = false) {
    // Multiples of 1/16 up to 1/2 survive row-scaled E4M3 exactly. A signed half
    // query also makes every scaled partial dot exactly representable in FP16.
    std::vector<T> v(buf.bytes / sizeof(T));
    for (T& x : v) {
        x = T(sign ? (gen() & 1 ? .5f : -.5f) : float(int(gen() % 17) - 8) / 16.f);
    }
    buf.copy_from_host(v.data(), buf.bytes);
    return static_cast<T*>(buf.p);
}

std::vector<unsigned char> load(const DeviceBuffer& buf, int n) {
    check(cudaStreamSynchronize(nullptr));
    std::vector<unsigned char> bytes(n);
    buf.copy_to_host(bytes.data(), bytes.size());
    return bytes;
}

std::vector<B> host(const DeviceBuffer& buf) {
    std::vector<B> v(buf.bytes / sizeof(B));
    buf.copy_to_host(v.data(), buf.bytes);
    return v;
}

void attention() {
    // A partial last staging block, then an MTP verification using the same prefix. The
    // host limit is deliberately larger than the live end. Both formats round to E4M3.
    constexpr int n = 131, limit = 160, rows = 256;
    DeviceBuffer q(n * 4096 * sizeof(B)), key(n * 256 * sizeof(B)), val(key.bytes), out(q.bytes);
    DeviceBuffer pos(sizeof(int)), partial(4 << 20), scores(rows * k::index_stride(limit) * 4);
    DeviceBuffer compact((n + 3) * k::fp8_row), plain((n + 3) * k::bf16_row);
    k::Attention a{inputs<B>(q, true), inputs<B>(key), inputs<B>(val), nullptr, nullptr, nullptr,
                   static_cast<B*>(out.p), static_cast<unsigned*>(scores.p), nullptr};
    const auto Q = host(q), K = host(key), V = host(val);
    for (int start : {0, n}) {
        pos.copy_from_host(&start, sizeof(start));
        const int m = start ? 3 : n;
        auto run = [&](bool fp8, int available) {
            a.fp8_kv = fp8;
            out.fill(fp8 ? 0x35 : 0x51);
            k::attend(a, fp8 ? compact.p : plain.p, static_cast<int*>(pos.p), limit, available,
                      static_cast<float*>(partial.p), m, nullptr);
            return load(out, m * 4096 * sizeof(B));
        };
        const auto reference = run(false, rows);
        if (run(true, rows) != reference || run(true, rows - 1) != reference) {
            throw std::runtime_error("cache representation changed attention");
        }
        // Independent causal softmax on boundary tokens. The three appended keys
        // come from the start of the same input buffer, not the end of the prefix.
        const auto Y = host(out);
        for (int t : {0, m - 1}) {
            for (int h = 0; h < 16; ++h) {
                const int off = (16 * t + h) * 256;
                double z[256]{}, sum = 0;
                for (int p = 0; p <= start + t; ++p) {
                    const int row = (p % n) * 256;
                    double dot = 0;
                    for (int j = 0; j < 256; ++j) { dot += double(Q[off + j]) * double(K[row + j]); }
                    const double w = std::exp(dot / 16.);
                    sum += w;
                    for (int j = 0; j < 256; ++j) { z[j] += w * double(V[row + j]); }
                }
                for (int j = 0; j < 256; ++j) {
                    const double expected = z[j] / sum;
                    // BF16 output plus FP16 weight rounding in the wide numerator.
                    const double atol = start ? 2e-6 : 0.00025;
                    if (!(std::abs(double(Y[off + j]) - expected) <= atol + .004 * std::abs(expected))) {
                        throw std::runtime_error("attention differs from FP64");
                    }
                }
            }
        }
    }
}

void verify() {
    // All values are exactly representable in both formats. The two matrices exercise
    // both the all-half specialization and the mixed-list fallback, including padding.
    constexpr int n = 3, rows = 257, pitch = 272, cols = 768;
    DeviceBuffer x(n * cols * sizeof(B)), bf(rows * cols * sizeof(B)), hf(bf.bytes);
    B* in = inputs<B>(x);
    auto seed = gen;
    inputs<B>(bf);
    gen = seed;
    inputs<__half>(hf);
    DeviceBuffer out(n * pitch * (sizeof(B) + sizeof(float)));
    auto run = [&](bool first, bool second) {
        out.fill(0x42);
        k::Projection list[] = {
            {{first ? hf.p : bf.p, false, first}, out.p, rows, true, pitch},
            {{second ? hf.p : bf.p, false, second}, static_cast<float*>(out.p) + n * pitch, rows,
             false, pitch}};
        k::project(list, 2, in, cols, n, nullptr);
        return load(out, int(out.bytes));
    };
    const auto reference = run(false, false);
    if (run(true, true) != reference || run(true, false) != reference) {
        throw std::runtime_error("three-token projection changed with matrix format");
    }
    const auto X = host(x), W = host(bf);
    for (int t = 0; t < n; ++t) {
        for (int r = 0; r < rows; ++r) {
            double z = 0;
            for (int j = 0; j < cols; ++j) { z += double(X[t * cols + j]) * double(W[r * cols + j]); }
            const int at = t * pitch + r;
            float fp;
            B rounded;
            std::memcpy(&fp, reference.data() + at * sizeof(float), sizeof(float));
            std::memcpy(&rounded, reference.data() + n * pitch * sizeof(float) + at * sizeof(B), sizeof(B));
            if (fp != z || float(rounded) != float(B(float(z)))) {
                throw std::runtime_error("projection differs from FP64");
            }
        }
    }
}
void indexed() {
    // Packed index keys share the score workspace after reserving 64 rows. Prefix keys stay
    // zero, which also exercises ties in the top-2048 selection. Compare the plain BF16 path,
    // the packed path, the misaligned fallback and batches smaller than the live row count.
    constexpr int n = 130, base = 2048, limit = base + n, rows = 256;
    DeviceBuffer q(n * 4096 * sizeof(B)), key(n * 256 * sizeof(B)), val(key.bytes);
    DeviceBuffer idxq(n * 512 * sizeof(B)), idxk(n * 128 * sizeof(B)), idxw(n * 4 * sizeof(B));
    DeviceBuffer pos(sizeof(int)), partial(4 << 20), top(n * index_top * sizeof(int));
    DeviceBuffer scores(std::size_t(rows) * k::index_stride(limit) * sizeof(unsigned) + 64);
    DeviceBuffer compact(std::size_t(limit) * k::fp8_row), plain(std::size_t(limit) * k::bf16_row);
    DeviceBuffer out(q.bytes);
    B* iq = inputs<B>(idxq, true);
    inputs<B>(idxk);
    inputs<B>(idxw);
    k::Attention a{inputs<B>(q, true), inputs<B>(key), inputs<B>(val), iq, inputs<B>(idxk),
                   inputs<B>(idxw), static_cast<B*>(out.p), static_cast<unsigned*>(scores.p),
                   static_cast<int*>(top.p)};
    compact.fill(0);
    plain.fill(0);
    pos.copy_from_host(&base, sizeof(base));
    auto run = [&](bool fp8, int available) {
        a.fp8_kv   = fp8;
        a.round_kv = true;
        out.fill(fp8 ? 0x35 : 0x51);
        top.fill(0);
        k::attend(a, fp8 ? compact.p : plain.p, static_cast<int*>(pos.p), limit, available,
                  static_cast<float*>(partial.p), n, nullptr);
        return std::pair{load(out, q.bytes), load(top, top.bytes)};
    };
    const auto reference = run(false, rows);
    if (run(true, rows) != reference || run(true, rows - 1) != reference ||
        run(true, 64) != reference) {
        throw std::runtime_error("packed index or selection batch changed attention");
    }
}

void verify_large() {
    // Wide projections select two-row warp tiles on Volta; the FP64 oracle must stay exact for
    // one, two and three tokens.
    constexpr int rows = 4096, cols = 768;
    DeviceBuffer x(3 * cols * sizeof(B)), weights(rows * cols * sizeof(B));
    DeviceBuffer out(3 * rows * sizeof(B));
    B* in = inputs<B>(x);
    inputs<__half>(weights);
    std::vector<__half> W(rows * cols);
    weights.copy_to_host(W.data(), weights.bytes);
    std::vector<B> X(3 * cols);
    x.copy_to_host(X.data(), x.bytes);
    for (int n = 1; n <= 3; ++n) {
        out.fill(0x42);
        k::Projection one{{weights.p, false, true}, out.p, rows, false, 0};
        k::project(&one, 1, in, cols, n, nullptr);
        std::vector<B> Y(std::size_t(n) * rows);
        out.copy_to_host(Y.data(), Y.size() * sizeof(B));
        for (int t = 0; t < n; ++t) {
            for (int r = 0; r < rows; ++r) {
                double z = 0;
                for (int j = 0; j < cols; ++j) {
                    z += double(X[t * cols + j]) * double(float(W[r * cols + j]));
                }
                if (float(Y[t * rows + r]) != float(B(float(z)))) {
                    throw std::runtime_error("wide projection differs from FP64");
                }
            }
        }
    }
}

} // namespace

int main() {
    try {
        int count = 0;
        auto err = cudaGetDeviceCount(&count);
        if (ninfer::test::cuda_unavailable(err) || (err == cudaSuccess && !count)) { return 77; }
        check(err);
        cudaDeviceProp prop{};
        check(cudaGetDeviceProperties(&prop, 0));
        if (prop.major != 7 || prop.minor != 0) { return 77; }
        verify();
        verify_large();
        attention();
        indexed();
        std::cout << "Mistral 5 Volta cache and verify parity passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
