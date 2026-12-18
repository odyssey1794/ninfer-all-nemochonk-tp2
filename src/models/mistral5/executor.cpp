#include "models/mistral5/executor.h"

#include "core/decode_graph.h"
#include "core/expert_parallel.h"
#include "models/weight_read_ahead.h"
#include "core/device_buffer.h"
#include "core/device_wait.h"
#include "core/pinned_memory.h"
#include "models/mistral5/cpu_experts.h"
#include "models/mistral5/kernels.h"
#include "models/inkling2/vision_kernels.h"

#include "ninfer/ops/argmax.h"
#include "ninfer/ops/linear.h"
#include "ops/linear/gguf/ggml_bridge.h"
#include "ops/linear/sm70/sm70_gemm.h"
#include <cublas_v2.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace ninfer::models::mistral5 {
namespace {

using kernels::B;
using Tokens  = std::span<const std::int32_t>;
using Indices = std::span<const std::uint32_t>;

void check_blas(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string("Mistral 5 projection failed, ") +
                                 cublasGetStatusString(status));
    }
}

struct Blas {
    cublasHandle_t handle{};

    Blas() { check_blas(cublasCreate(&handle)); }

    ~Blas() { cublasDestroy(handle); }

    Blas(const Blas&)            = delete;
    Blas& operator=(const Blas&) = delete;
};

struct Sequence {
    std::uint32_t position{};
    std::vector<std::int32_t> proposed;
    DeviceBuffer recurrence, kv, checkpoint, image;
    // The recurrent state after each token of the last verification but its final one, or before
    // it.
    DeviceBuffer trail;
    std::vector<qwen3_5::VisionItem> items;
    std::vector<std::shared_ptr<const qwen3_5::PreparedMediaPayload>> payloads;
    std::size_t next_image = 0;
    bool encoded           = false;
    std::optional<CudaEventTimer> vision_timer;
    double prior_vision_ms = 0;
    bool timed             = false;
};

constexpr std::size_t state_stride =
    kernels::state_values * sizeof(float) + kernels::history * sizeof(B);

} // namespace

struct Executor::Impl {
    const Model& model;
    Options options;
    cudaStream_t stream;
    bool tensor_cores;
    Memory memory;
    Blas blas;
    std::vector<Sequence> sequences;
    DeviceBuffer products32; // linear_fp32()'s, on a card without tensor cores for BF16
    DeviceBuffer sm70_product; // linear_fp16()'s: FP16 planes of the Volta/Turing wide product
    DeviceBuffer draft_head, draft_act; // Q5_0 draft copy of the logits head (no proposal head)
    DeviceBuffer draft_head_hi, draft_act_hi, draft_logits_hi; // its rank 1 rows [head_split, vocab)
    DeviceBuffer k_hi_x, k_hi_out; // TP narrow M-layer mixer: x and wk output on rank 1
    cudaEvent_t k_begin = nullptr, k_done = nullptr; // k split: x ready / wk rows done
    cudaStream_t k_stream = nullptr; // rank 1's stream for the wk projection (beside its experts)
    bool k_split_ready = false;
    DeviceBuffer attention_split; // merge parts of a split SIMT attention call of a few tokens
    cudaEvent_t head_begin = nullptr, head_done = nullptr; // TP head split: x ready / peer rows done
    bool head_split_ready = false;
    DeviceBuffer head_x, head_hi; // rank 1's copy of the state rows and its half of the logits
    // The BF16 words of a coded matrix for a wide call's products: the whole matrix, or a band of
    // the head's rows. In a span of several chunks the coded matrices of the layer that runs stay
    // there after its first chunk (`decoded`, their offsets), so each is decoded once a span.
    DeviceBuffer words;
    std::vector<std::pair<Weight, std::int64_t>> decoded;
    std::int64_t decoded_end = 0;
    bool keeps_decoded       = false;
    // A wide call multiplies the head a band of rows at a time, either form, so that a 12-bit head
    // gives the products of the BF16 one.
    static constexpr int kHeadRows = 8192;
    DeviceBuffer handle_workspace, scratch, logits, tokens, position, streams, indices, scores, top;
    DeviceBuffer router, weights, branch, routing;
    int index_rows = 0;
    std::unique_ptr<CpuExperts> cpu_experts; // outlives `delivery`, whose service calls it
    std::unique_ptr<ExpertDelivery> delivery;
    // Expert parallelism (`--tensor-parallel`): rank 0 runs every layer; the ranks past it hold
    // ranges of the routed experts of every MoE block, receive each call's expert input through
    // ExpertParallelExchange, run the pairs their experts own and reply their FP32 partial
    // latent sum. `expert_lanes` holds one lane per rank (rank 0's own share included).
    struct ExpertLane {
        cudaStream_t stream = nullptr;
        std::vector<DeviceBuffer> tables, helds; // [MoE block]: 4*experts pointers, INT32 flags
        DeviceBuffer intermediate, products, routing, partial, ids_local;
    };
    DeviceContext& context;
    std::unique_ptr<ExpertParallelExchange> expert_exchange;
    std::vector<ExpertLane> expert_lanes;
    std::size_t pending_slot = 0; // experts_begin's exchange slot
    DeviceBuffer expert_pack;
    // The first sequence's decode step (index 0) and verifications of two to kGraphTokens tokens,
    // and each of its draft steps.
    static constexpr std::uint32_t kGraphTokens = 4;
    std::vector<DecodeGraphExecutable> graphs, draft_graphs;
    // Reads a narrow call's weights into the L2 cache beside the kernels before those that take
    // them. Null where the device's cache is too small (ops::weight_read_ahead_budget).
    std::unique_ptr<models::WeightReadAhead> ahead;
    bool reads_ahead = false; // the call that runs

    // The side stream of fork_experts().
    struct Side {
        cudaStream_t stream = nullptr;

        ~Side() {
            if (stream) { (void)cudaStreamDestroy(stream); }
        }
    } side;

    struct Mark {
        cudaEvent_t event = nullptr;

        Mark() { CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming)); }

        ~Mark() { (void)cudaEventDestroy(event); }
    } forked, joined;

    // A streamed tower's window (Model::Vision::streamed): block i's matrices go to slot i % 2 on
    // `copy` while block i - 1 computes from the other.
    struct Window {
        DeviceBuffer slot[2];
        std::size_t bytes = 0;
        cudaStream_t copy = nullptr;
        Mark copied[2], used[2];

        ~Window() {
            if (copy) { (void)cudaStreamDestroy(copy); }
        }
    };
    std::unique_ptr<Window> window;

    ExpertDelivery::Call call; // of the MoE layer that runs
    DeviceBuffer draft_ids, draft_probs, draft_state, image_input;
    std::unique_ptr<PinnedHostBuffer> drafted; // the drafts and then their log-probabilities
    DeviceBuffer pixels, vision_scores, vision_prob;
    static constexpr int tile = 64;
    std::unique_ptr<WorkspaceArena> head_space;
    // A prompt step (prompt_step()): one chunk, or a span of up to kSpanChunks of them that run
    // layer by layer: with host or disk experts, so that a layer's missing experts cross the bus
    // once for the span, and with device experts beside 12-bit matrices, decoded once for it
    // (coded_span()). Every chunk computes the bits it would alone.
    static constexpr std::uint32_t kSpanChunks = 8;
    std::uint32_t span_tokens                  = 0;
    // A verification keeps the state after each of its tokens, so that a round that rejects drafts
    // takes the one after its last kept token. With many sequences it keeps only the state before
    // the call (`replays`), and the kept tokens run again.
    std::size_t trail_rows = 0;
    bool replays           = false;

    // One sequence's rows of a call: all of them, or beside other sequences' a few from `first` on.
    struct Part {
        Sequence* sequence;
        int first, n;
        kernels::Trail trail;
    };

    using Parts = std::span<const Part>;

    std::size_t recurrent_bytes() const {
        return state_stride * model.recurrent + (model.mtp ? hidden * sizeof(B) : 0);
    }

    // The target layers keep their caches in E4M3 rows (--kv-dtype fp8) or BF16 ones (bf16); the MTP
    // layer, whose keys and values are not rounded, in BF16 rows after them.
    bool fp8_cache(int state) const {
        return options.fp8_cache && (!model.mtp || state != model.mtp->layer.state);
    }
    std::size_t row_bytes(int state) const {
        return fp8_cache(state) ? kernels::fp8_row : kernels::bf16_row;
    }
    // The bytes of a position in the caches of the layers before `state`, of all of them by default.
    std::size_t position_bytes(int state = -1) const {
        std::size_t bytes = 0;
        for (int i = 0; i < (state < 0 ? model.attention : state); ++i) { bytes += row_bytes(i); }
        return bytes;
    }
    void* layer_cache(const Sequence& s, int state) const {
        return static_cast<std::byte*>(s.kv.p) + position_bytes(state) * options.max_context;
    }

    B* last_hidden(Sequence& s) const {
        return reinterpret_cast<B*>(static_cast<std::byte*>(s.recurrence.p) +
                                    model.recurrent * state_stride);
    }

    Impl(const Model& m, DeviceContext& device, Options opt)
        : model(m), options(std::move(opt)), stream(device.entry().stream),
          tensor_cores(device.entry().compute_capability() >= 80), sequences(options.sequences),
          context(device) {
        if (const std::size_t drafts = std::max(options.lookup_tokens, options.mtp_tokens)) {
            constexpr std::size_t kMost = std::size_t(1) << 30;
            trail_rows = drafts * recurrent_bytes() * options.sequences <= kMost ? drafts : 1;
            replays    = trail_rows < drafts;
        }
        for (auto& s : sequences) {
            s.recurrence = DeviceBuffer(recurrent_bytes());
            s.kv         = DeviceBuffer(position_bytes() * options.max_context);
            s.checkpoint = DeviceBuffer(s.recurrence.bytes);
            if (trail_rows) { s.trail = DeviceBuffer(trail_rows * s.recurrence.bytes); }
            memory.kv_bytes += s.recurrence.bytes + s.kv.bytes + s.checkpoint.bytes + s.trail.bytes;
        }
        memory.kv_backed_bytes = memory.kv_bytes;
        const std::size_t n    = options.prefill_chunk;
        auto reserve           = [&](DeviceBuffer& block, std::size_t bytes) {
            block = DeviceBuffer(bytes);
            memory.workspace_bytes += bytes;
        };
        reserve(handle_workspace, 8U << 20);
        check_blas(cublasSetStream(blas.handle, stream));
        check_blas(cublasSetWorkspace(blas.handle, handle_workspace.p, handle_workspace.bytes));
        if (!tensor_cores) { reserve(products32, kernels::product_space * sizeof(float)); }
        if (!tensor_cores && ops::detail::sm70::takes_bf16_product()) {
            const int chunk = options.prefill_chunk;
            reserve(sm70_product,
                    std::max(kernels::linear_fp16_scratch_bytes(12288, hidden, chunk),
                             kernels::linear_fp16_scratch_bytes(hidden, 12288, chunk)) +
                        1024);
        }
        reserve(attention_split, std::size_t(4) << 20);
        reserve(branch, recurrent_bytes());
        reserve(logits, std::size_t(kMaxLogitRows) * vocab * sizeof(B));
        reserve(position, kSpanChunks * sizeof(int));
        reserve(router, n * experts * sizeof(float));
        reserve(indices, n * selected * sizeof(int));
        reserve(weights, n * selected * sizeof(float));
        if (options.max_context > index_top) {
            index_rows = kernels::index_rows(options.max_context, n);
            reserve(scores, index_rows * std::size_t(kernels::index_stride(options.max_context)) *
                                sizeof(unsigned));
            reserve(top, n * index_top * sizeof(int));
        }
        // Three independent hidden-width slots, a latent vector and the larger of the
        // mixer, dense and routed MLP workspaces. Reuse starts at a stream boundary. The mixer
        // rounds its projections' tokens up to whole spans.
        reserve(scratch, n * (3 * hidden + latent + selected * (width + latent)) * sizeof(B) +
                             kernels::span_workspace_bytes(1));
        if (!m.expert_parallel()) {
            reserve(routing, kernels::expert_workspace_bytes(int(n)));
        }
        if (m.vision) {
            const std::size_t cells = options.image_cells;
            // Patches, residual and projected activations share storage over disjoint lifetimes.
            reserve(pixels, 4 * cells * 8 * 2048 * sizeof(B));
            if (tensor_cores) {
                reserve(vision_scores, 4 * cells * 16 * tile * sizeof(float));
                reserve(vision_prob, 4 * cells * 16 * tile * sizeof(B));
            }
            if (m.mtp) { reserve(image_input, n * hidden * sizeof(B)); }
            memory.vision_encode_bytes = pixels.bytes + vision_scores.bytes + vision_prob.bytes;
            for (auto& seq : sequences) {
                reserve(seq.image, cells * hidden * sizeof(B));
                seq.vision_timer.emplace(device, stream);
            }
            if (m.vision->streamed) {
                window = std::make_unique<Window>();
                for (const Matrix* w : block_matrices(m.vision->blocks[0])) {
                    window->bytes += slot_bytes(*w);
                }
                memory.vision_pinned_bytes = window->bytes * std::size(m.vision->blocks);
                for (auto& slot : window->slot) { reserve(slot, window->bytes); }
                memory.vision_window_bytes = 2 * window->bytes;
                CUDA_CHECK(cudaStreamCreateWithFlags(&window->copy, cudaStreamNonBlocking));
            }
        }
        if (m.mtp) {
            draft_ids   = DeviceBuffer((1 + options.mtp_tokens) * sizeof(int));
            draft_probs = DeviceBuffer(options.mtp_tokens * sizeof(float));
            draft_state = DeviceBuffer(hidden * sizeof(B));
            auto bytes  = ops::argmax_logprobs_workspace_bytes(vocab, 1);
            if (const auto& head = m.mtp->head) {
                bytes = std::max(
                    bytes, ops::linear_workspace_capacity_bytes(head->qtype, vocab, hidden,
                                                                ops::LinearPolicy::AllowA8, 1, 1));
            }
            head_space = std::make_unique<WorkspaceArena>(bytes);
            drafted    = std::make_unique<PinnedHostBuffer>(options.mtp_tokens * 2 * sizeof(float));
            memory.drafter_bytes = draft_ids.bytes + draft_probs.bytes + draft_state.bytes + bytes;
        }
        if (tensor_cores) { ahead = std::make_unique<models::WeightReadAhead>(); }
        if (ahead && !ahead->active()) { ahead.reset(); }
        if (m.banks.empty() && n >= 64) { // fork_experts() needs room in `scratch`
            CUDA_CHECK(cudaStreamCreateWithFlags(&side.stream, cudaStreamNonBlocking));
        }
        span_tokens = plan_span();
        if (m.coded) {
            const std::int64_t band = m.head.coded ? std::int64_t(kHeadRows) * hidden : 0;
            const std::int64_t span = span_tokens > n ? layer_values() : 0;
            reserve(words, std::max({m.coded_values, band, span}) * sizeof(B));
        }
        // MTP draft steps read the logits head once each; without a proposal head in the artifact
        // they use the whole head. On Volta a Q4_0 copy (0.43 GiB) drafts from a quarter of the
        // bytes; the target's exact logits still verify every draft.
        if (!tensor_cores && m.mtp && !m.mtp->head && !m.head.coded) {
            // (This artifact's head is plain BF16 words.)
            const std::int64_t blocks_per_row = hidden / 32;
            draft_head = DeviceBuffer(std::size_t(vocab) * std::size_t(blocks_per_row) * 22);
            draft_act  = DeviceBuffer(4096);
            kernels::quantize_q5_0(static_cast<const B*>(m.head.data), draft_head.p, vocab, hidden,
                                   stream);
            // Tensor parallel: rank 1 drafts the rows [head_split, vocab) from its own Q5_0 copy
            // of head_peer (still BF16 here: the FP16 conversion runs below).
            if (m.head_peer.data && m.head_split > 0 && device.size() > 1) {
                RankBinding bind(device, 1);
                const int hi_rows = vocab - m.head_split;
                draft_head_hi = DeviceBuffer(std::size_t(hi_rows) * std::size_t(blocks_per_row) * 22);
                draft_act_hi  = DeviceBuffer(4096);
                draft_logits_hi = DeviceBuffer(std::size_t(hi_rows) * sizeof(B));
                kernels::quantize_q5_0(static_cast<const B*>(m.head_peer.data), draft_head_hi.p,
                                       hi_rows, hidden, nullptr);
                CUDA_CHECK(cudaDeviceSynchronize());
            }
        }

        // Volta/Turing: convert the dense BF16 matrices to FP16 once, in place (same bytes per
        // value; exact within FP16's normal range, the saturation the per-call weight conversion
        // applied). The wide products then skip converting weight rows on every chunk, and the
        // small-batch projections read the FP16 words. idx_w has four rows: its stride misses the
        // wide route's alignment and it stays BF16.
        if (!tensor_cores && ops::detail::sm70::takes_bf16_product()) {
            const auto convert = [&](const Matrix& m) {
                if (!m.data || m.coded || m.f16) { return; }
                kernels::dense_to_f16(m.data, m.values, stream);
                m.f16 = true;
            };
            const auto convert_layer = [&](const Layer& l) {
                convert(l.q), convert(l.k), convert(l.v), convert(l.out), convert(l.decay),
                    convert(l.beta), convert(l.gate), convert(l.idx_q), convert(l.idx_k),
                    convert(l.up), convert(l.down), convert(l.router), convert(l.compress),
                    convert(l.expand);
                if (l.k_peer.data) {
                    RankBinding bind(device, 1);
                    kernels::dense_to_f16(l.k_peer.data, l.k_peer.values, nullptr);
                    CUDA_CHECK(cudaDeviceSynchronize());
                    l.k_peer.f16 = true;
                }
            };
            for (const Layer& l : model.layers) { convert_layer(l); }
            if (model.mtp) {
                convert_layer(model.mtp->layer);
                convert(model.mtp->linear);
            }
            convert(model.head);
            if (model.head_peer.data) {
                RankBinding bind(device, 1);
                kernels::dense_to_f16(model.head_peer.data, model.head_peer.values, nullptr);
                CUDA_CHECK(cudaDeviceSynchronize());
                model.head_peer.f16 = true;
            }
        }
        reserve(tokens, span_tokens * sizeof(int));
        reserve(streams, span_tokens * span_row);
        if (!m.banks.empty()) {
            std::vector<ExpertDeliveryLayer> sources;
            for (const auto& bank : m.banks) { sources.push_back(bank.delivery); }
            ExpertDeliveryOptions transport;
            transport.pair_capacity = options.prefill_chunk * selected;
            transport.top_k         = selected;
            transport.cache_bytes   = options.expert_cache_bytes;
            transport.disk          = options.disk;
            transport.device_waits  = options.cuda_graphs;
            const float dma_share   = options.expert_dma_share.value_or(0.F);
            if (!(dma_share >= 0 && dma_share <= 1) || options.expert_cpu_threads > 256) {
                throw std::invalid_argument(
                    "Mistral 5 Nano: the DMA share must be 0..1 and CPU threads 0..256");
            }
            if (dma_share < 1) {
                constexpr int most          = (kernels::grouped_pairs - 1) / selected;
                cpu_experts                 = std::make_unique<CpuExperts>();
                transport.cpu.products      = cpu_experts.get();
                transport.cpu.input_bytes   = CpuExperts::input_bytes(most);
                transport.cpu.product_bytes = CpuExperts::product_bytes(most);
                transport.cpu.share         = 1.0 - double(dma_share);
                transport.cpu.balance       = !options.expert_dma_share;
                transport.cpu.threads       = options.expert_cpu_threads;
            }
            delivery = std::make_unique<ExpertDelivery>(device.entry(), m.files, std::move(sources),
                                                        transport);
        }
        if (m.expert_parallel()) { allocate_expert_parallel(device); }
    }

    // MXFP4 row bytes: 17-byte blocks of 32 columns (an E8M0 scale and 32 E2M1 codes).
    static std::size_t mxfp4_row_bytes(std::size_t columns) { return columns / 32 * 17; }

    // Bytes of one expert-parallel call: the down rows [n][latent] BF16, the ids [n*selected]
    // INT32 and the weights [n*selected] FP32, each 256-byte aligned.
    struct ExpertPack {
        std::size_t down = 0, ids = 0, weights = 0, bytes = 0;
    };
    static ExpertPack expert_pack_layout(int n) {
        const auto up = [](std::size_t v) { return (v + 255) / 256 * 256; };
        ExpertPack p;
        p.ids     = up(std::size_t(n) * latent * sizeof(B));
        p.weights = up(p.ids + std::size_t(n) * selected * sizeof(int));
        p.bytes   = up(p.weights + std::size_t(n) * selected * sizeof(float));
        return p;
    }

    // The exchange, one lane per rank, and per MoE block each rank's expert pointer table
    // (global expert id -> its piece of the row) and held flags.
    void allocate_expert_parallel(DeviceContext& device) {
        const int most         = int(options.prefill_chunk);
        const std::size_t part = std::size_t(most) * latent * sizeof(float);
        expert_exchange =
            std::make_unique<ExpertParallelExchange>(device, expert_pack_layout(most).bytes, part);
        expert_pack      = DeviceBuffer(expert_pack_layout(most).bytes);
        const std::size_t pairs  = std::size_t(most) * selected;
        const std::size_t blocks = model.expert_shares.size();
        expert_lanes.resize(device.size());
        for (std::size_t r = 0; r < device.size(); ++r) {
            RankBinding bind(device, r);
            ExpertLane& lane = expert_lanes[r];
            lane.stream      = r == 0 ? stream : nullptr;
            if (r > 0) { CUDA_CHECK(cudaStreamCreateWithFlags(&lane.stream, cudaStreamNonBlocking)); }
            // Volta: permute this rank's expert banks in place into the mma.m8n8k4 fragment
            // layout the prepacked products read (a chunk of experts at a time through a 32 MiB
            // staging buffer).
            if (!tensor_cores && ops::detail::sm70::takes_bf16_product()) {
                DeviceBuffer prepack_temp(std::size_t(32) << 20);
                for (std::size_t block = 0; block < blocks; ++block) {
                    const auto& share = model.expert_shares[block][r];
                    if (share.experts == 0) { continue; }
                    kernels::prepack_mxfp4_experts(const_cast<void*>(share.w1), int(share.experts),
                                                   width, latent, prepack_temp.p, prepack_temp.bytes,
                                                   lane.stream);
                    kernels::prepack_mxfp4_experts(const_cast<void*>(share.w2), int(share.experts),
                                                   latent, width, prepack_temp.p, prepack_temp.bytes,
                                                   lane.stream);
                }
                CUDA_CHECK(cudaStreamSynchronize(lane.stream));
            }
            lane.intermediate = DeviceBuffer(pairs * width * sizeof(B));
            lane.products     = DeviceBuffer(pairs * latent * sizeof(B));
            lane.routing      = DeviceBuffer(kernels::expert_workspace_bytes(most));
            lane.partial      = DeviceBuffer(std::size_t(most) * latent * sizeof(float));
            lane.ids_local    = DeviceBuffer(pairs * sizeof(int));
            lane.tables.resize(blocks);
            lane.helds.resize(blocks);
            for (std::size_t block = 0; block < blocks; ++block) {
                const auto held   = model.experts_held(block, r);
                const auto& share = model.expert_shares[block][r];
                std::vector<const void*> table(4 * std::size_t(experts), nullptr);
                std::vector<int> flags(std::size_t(experts), 0);
                for (std::size_t i = 0; i < held.size(); ++i) {
                    const std::uint32_t e = held[i];
                    table[e]              = static_cast<const std::byte*>(share.w1) +
                                            std::int64_t(i) * width * mxfp4_row_bytes(latent);
                    table[3 * std::size_t(experts) + e] =
                        static_cast<const std::byte*>(share.w2) +
                        std::int64_t(i) * latent * mxfp4_row_bytes(width);
                    flags[e] = 1;
                }
                lane.tables[block] = DeviceBuffer(table.size() * sizeof(void*));
                lane.tables[block].copy_from_host(table.data(), table.size() * sizeof(void*));
                lane.helds[block] = DeviceBuffer(flags.size() * sizeof(int));
                lane.helds[block].copy_from_host(flags.data(), flags.size() * sizeof(int));
            }
        }
        if (model.head_peer && model.head_split > 0 && device.size() > 1) {
            // The verify head split's events and rank 1's local buffers: a kernel writing its rows
            // straight into rank 0's logits through peer memory is slow (2-byte stores per row),
            // so rank 1 works in its own memory and one 2-D peer copy moves the rows over.
            {
                RankBinding bind(device, 0);
                CUDA_CHECK(cudaEventCreateWithFlags(&head_begin, cudaEventDisableTiming));
            }
            {
                RankBinding bind(device, 1);
                CUDA_CHECK(cudaEventCreateWithFlags(&head_done, cudaEventDisableTiming));
                head_x  = DeviceBuffer(std::size_t(kernels::projection_tokens) * hidden * sizeof(B));
                head_hi = DeviceBuffer(std::size_t(kernels::projection_tokens) *
                                       std::size_t(vocab - model.head_split) * sizeof(B));
            }
            head_split_ready = true;
        }
        const auto any_k = std::any_of(model.layers.begin(), model.layers.end(),
                                       [](const Layer& l) { return l.k_peer.data != nullptr; });
        if (any_k && device.size() > 1) {
            {
                RankBinding bind(device, 0);
                CUDA_CHECK(cudaEventCreateWithFlags(&k_begin, cudaEventDisableTiming));
            }
            {
                RankBinding bind(device, 1);
                CUDA_CHECK(cudaEventCreateWithFlags(&k_done, cudaEventDisableTiming));
                CUDA_CHECK(cudaStreamCreateWithFlags(&k_stream, cudaStreamNonBlocking));
                k_hi_x   = DeviceBuffer(std::size_t(kernels::projection_tokens) * hidden * sizeof(B));
                k_hi_out = DeviceBuffer(std::size_t(kernels::projection_tokens) * 9216 * sizeof(B));
            }
            k_split_ready = true;
        }
        memory.workspace_bytes += expert_pack.bytes;
    }

    struct Rows {
        const Matrix& weights;
        int rows, cols = hidden;
    };

    void read_ahead(std::initializer_list<Rows> matrices) {
        if (!reads_ahead) { return; }
        models::WeightSpans spans;
        for (const Rows& m : matrices) {
            spans.add(m.weights.data, kernels::matrix_bytes(m.weights, m.rows, m.cols));
        }
        ahead->launch(spans, stream);
    }

    static constexpr std::size_t span_row = 3 * hidden * sizeof(float); // a token's residual

    // The most chunks (kSpanChunks, 4 or 2, within the context) whose residual rows fit beside two
    // whole-layer banks: beside an automatic expert cache in an eighth of its memory, which the
    // span's other chunks must save in copies, beside a fixed one in half the memory left.
    std::uint32_t plan_span() const {
        const std::uint32_t chunk = options.prefill_chunk;
        if (chunk < 64) { return chunk; }
        if (model.banks.empty()) { return coded_span(); }
        std::uint64_t slot = 0;
        for (const auto& blob : model.banks.front().delivery.experts.front()) {
            slot += (blob.bytes + blob.zero_tail + 255) / 256 * 256;
        }
        const std::uint64_t bank = slot * experts, all = bank * model.banks.size();
        std::size_t free = 0, total = 0;
        CUDA_CHECK(cudaMemGetInfo(&free, &total));
        const std::uint64_t fixed = ExpertDeliveryOptions{}.keep_free_bytes + chunk * span_row +
                                    2 * bank + options.expert_cache_bytes.value_or(0);
        if (free <= fixed) { return chunk; }
        const std::uint64_t room = free - fixed, cache = options.expert_cache_bytes.value_or(room);
        if (cache >= all) { return chunk; }
        for (std::uint32_t chunks = kSpanChunks; chunks >= 2; chunks /= 2) {
            const std::uint32_t tokens = std::min(options.max_context, chunks * chunk);
            if (tokens <= chunk) { continue; }
            const std::uint64_t extra  = std::uint64_t(tokens - chunk) * span_row;
            const std::uint64_t others = (tokens + chunk - 1) / chunk - 1;
            if (options.expert_cache_bytes ? 2 * extra <= room
                                           : 8 * extra <= room && others * (all - cache) > extra) {
                return tokens;
            }
        }
        return chunk;
    }

    // The most values of one layer's coded matrices.
    std::int64_t layer_values() const {
        std::int64_t most = 0;
        for (const Layer& l : model.layers) {
            std::int64_t sum = 0;
            for (const Matrix* w : {&l.q, &l.k, &l.v, &l.out, &l.decay, &l.beta, &l.gate, &l.idx_q,
                                    &l.idx_k, &l.idx_w, &l.up, &l.down, &l.router, &l.compress,
                                    &l.expand}) {
                sum += w->coded ? w->values : 0;
            }
            most = std::max(most, sum);
        }
        return most;
    }

    // With device experts, coded matrices take spans of up to kSpanChunks chunks layer by layer,
    // so that a long prompt decodes each matrix once a span and not once a chunk; the span's
    // residual rows and a layer's words take at most half the free memory.
    std::uint32_t coded_span() const {
        const std::uint32_t chunk = options.prefill_chunk;
        if (!model.coded) { return chunk; }
        std::size_t free = 0, total = 0;
        CUDA_CHECK(cudaMemGetInfo(&free, &total));
        const std::uint64_t words = std::uint64_t(layer_values()) * sizeof(B);
        for (std::uint32_t chunks = kSpanChunks; chunks >= 2; chunks /= 2) {
            const std::uint32_t tokens = std::min(options.max_context, chunks * chunk);
            if (tokens <= chunk) { continue; }
            const std::uint64_t extra = std::uint64_t(tokens - chunk) * span_row + words;
            if (2 * (extra + ExpertDeliveryOptions{}.keep_free_bytes) <= free) { return tokens; }
        }
        return chunk;
    }

    // The BF16 words of coded rows first .. first + rows - 1 of `w` for a wide call.
    const B* words_of(const Matrix& w, int first, int rows, int cols) {
        auto* base = static_cast<B*>(words.p);
        if (!keeps_decoded) {
            kernels::decode(w, first, rows, cols, base, stream);
            return base;
        }
        for (const auto& [data, at] : decoded) {
            if (data == w.data) { return base + at; }
        }
        const std::int64_t values = std::int64_t(rows) * cols;
        if ((decoded_end + values) * std::int64_t(sizeof(B)) > std::int64_t(words.bytes)) {
            decoded.clear();
            decoded_end = 0;
        }
        kernels::decode(w, first, rows, cols, base + decoded_end, stream);
        decoded.emplace_back(w.data, decoded_end);
        decoded_end += values;
        return base + decoded.back().second;
    }

    // Returns whether the FP16 activation plane of the wide Volta/Turing product now holds `x`
    // (the sm70 scratch), so the next projection of the same input can pass reuse_x.
    bool linear(const Matrix& w, const B* x, void* out, int rows, int cols, int n,
                bool fp32 = false, bool reuse_x = false) {
        const bool w16 = w.f16 && !w.coded;
        if (n <= kernels::projection_tokens && cols % 256 == 0) {
            const kernels::Projection one{w, out, rows, fp32};
            kernels::project(&one, 1, x, cols, n, stream);
            return false;
        }
        const int band = &w == &model.head ? kHeadRows : rows;
        bool prepared  = reuse_x;
        bool used      = false;
        for (int first = 0; first < rows; first += band) {
            const int count = std::min(band, rows - first);
            Weight weights  = static_cast<const B*>(w.data) + std::int64_t(first) * cols;
            if (w.coded) { weights = words_of(w, first, count, cols); }
            used |= wide_linear(
                weights, x,
                static_cast<std::byte*>(out) + first * (fp32 ? sizeof(float) : sizeof(B)), rows,
                count, cols, n, fp32, prepared, w16);
            prepared = used;
        }
        return used;
    }

    // Token t's `rows` products start at value t * stride of `out`.
    bool wide_linear(Weight w, const B* x, void* out, int stride, int rows, int cols, int n,
                     bool fp32, bool reuse_x = false, bool f16_weights = false) {
        if (!tensor_cores) {
            if (ops::detail::sm70::takes_bf16_product() && sm70_product.p != nullptr &&
                cols > 0 && cols % 8 == 0 && hidden % 8 == 0 && stride % 8 == 0 && rows > 0) {
                // Volta/Turing: the FP16 tensor-core product (cuBLAS on FP16 operands, FP32
                // accumulate) with the saturated activations added back.
                kernels::linear_fp16(
                    w, x, out, stride, rows, cols, n, fp32, sm70_product.p, sm70_product.bytes,
                    static_cast<float*>(products32.p) + kernels::product_weights +
                        kernels::product_input,
                    kernels::product_output, stream, reuse_x, f16_weights);
                return true;
            }
            if (f16_weights) { throw std::logic_error("Mistral 5 Nano: FP16 weight fallback"); }
            kernels::linear_fp32(w, x, out, stride, rows, cols, n, fp32,
                                 static_cast<float*>(products32.p), blas.handle, stream);
            return false;
        }
        if (f16_weights) { throw std::logic_error("Mistral 5 Nano: FP16 weight outside Volta"); }
        const float alpha = 1.f, beta = 0.f;
        check_blas(cublasGemmEx(blas.handle, CUBLAS_OP_T, CUBLAS_OP_N, rows, n, cols, &alpha, w,
                                CUDA_R_16BF, cols, x, CUDA_R_16BF, cols, &beta, out,
                                fp32 ? CUDA_R_32F : CUDA_R_16BF, stride, CUBLAS_COMPUTE_32F,
                                CUBLAS_GEMM_DEFAULT));
        return false;
    }

    // Several matrices over one input: in one launch for a few tokens.
    void linears(std::span<const kernels::Projection> parts, const B* x, int cols, int n) {
        if (n <= kernels::projection_tokens) {
            kernels::project(parts.data(), int(parts.size()), x, cols, n, stream);
            return;
        }
        bool prepared = false;
        for (const auto& p : parts) {
            prepared = linear(p.weights, x, p.out, p.rows, cols, n, p.fp32, prepared);
        }
    }

    void vision_attention(B* q, B* k, B* v, B* out, int n) {
        if (!tensor_cores) {
            kernels::vision_attention_simt(q, k, v, out, n, stream);
            return;
        }
        constexpr int h = 2048, d = 128;
        const float scale = 1.f / std::sqrt(float(d)), one = 1.f, zero = 0.f;
        auto* score = static_cast<float*>(vision_scores.p);
        auto* prob  = static_cast<B*>(vision_prob.p);
        for (int first = 0; first < n; first += tile) {
            int m = std::min(n - first, tile);
            check_blas(cublasGemmStridedBatchedEx(
                blas.handle, CUBLAS_OP_T, CUBLAS_OP_N, n, m, d, &scale, k, CUDA_R_16BF, h, d,
                q + first * h, CUDA_R_16BF, h, d, &zero, score, CUDA_R_32F, n, n * m, 16,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
            inkling2::vision_kernels::softmax_rows(score, 16 * m, n, prob, stream);
            check_blas(cublasGemmStridedBatchedEx(blas.handle, CUBLAS_OP_N, CUBLAS_OP_N, d, m, n,
                                                  &one, v, CUDA_R_16BF, h, d, prob, CUDA_R_16BF, n,
                                                  n * m, &zero, out + first * h, CUDA_R_16BF, h, d,
                                                  16, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
        }
    }

    using Block = Model::Vision::Block;

    // A tower block's matrices, in their order in a window slot.
    static std::array<const Matrix*, 7> block_matrices(const Block& b) {
        return {&b.q, &b.k, &b.v, &b.out, &b.gate, &b.up, &b.down};
    }
    static std::array<Matrix*, 7> block_matrices(Block& b) {
        return {&b.q, &b.k, &b.v, &b.out, &b.gate, &b.up, &b.down};
    }

    // A block matrix's bytes in a window slot: 2048 x 2048, or 6144 x 2048 and 2048 x 6144 for the
    // MLP, rounded up to 256.
    static std::size_t slot_bytes(const Matrix& w) {
        return (std::size_t(w.values) / 2048 * (w.coded ? 400 * 8 : 2048 * sizeof(B)) + 255) / 256 *
               256;
    }

    // Block i's matrices in window slot `s`.
    Block staged(int i, int s) const {
        Block block  = model.vision->blocks[i];
        auto* cursor = static_cast<std::byte*>(window->slot[s].p);
        for (Matrix* w : block_matrices(block)) {
            w->data = cursor;
            cursor += slot_bytes(*w);
        }
        return block;
    }

    // Copies block i to slot `s` once the slot's last block has run; the slot's next user waits
    // for `copied`.
    void upload(int i, int s) {
        CUDA_CHECK(cudaStreamWaitEvent(window->copy, window->used[s].event, 0));
        auto* cursor = static_cast<std::byte*>(window->slot[s].p);
        for (const Matrix* w : block_matrices(model.vision->blocks[i])) {
            CUDA_CHECK(cudaMemcpyAsync(
                cursor, w->data, std::size_t(kernels::matrix_bytes(*w, w->values / 2048, 2048)),
                cudaMemcpyHostToDevice, window->copy));
            cursor += slot_bytes(*w);
        }
        CUDA_CHECK(cudaEventRecord(window->copied[s].event, window->copy));
    }

    void encode_image(Sequence& seq, const qwen3_5::VisionItem& item) {
        constexpr int h = 2048;
        int n           = item.grid.height * item.grid.width;
        const auto data = seq.payloads.at(seq.next_image)->span();
        if (!model.vision || !n || item.grid.height % 2 || item.grid.width % 2 ||
            data.size() != std::size_t(n) * 588 || std::size_t(n) > 4 * options.image_cells) {
            throw std::invalid_argument("Invalid Mistral 5 image grid");
        }
        auto& tower    = *model.vision;
        auto* residual = static_cast<B*>(pixels.p);
        B* x           = residual + n * h;
        B* a           = x + n * h;
        B* b           = a + 3 * n * h;
        CUDA_CHECK(
            cudaMemcpyAsync(x, data.data(), data.size_bytes(), cudaMemcpyHostToDevice, stream));
        linear(tower.patch, x, residual, h, 588, n);
        kernels::vision_norm(residual, nullptr, tower.pre, residual, n, stream);
        B* update           = nullptr;
        const int count     = int(std::size(tower.blocks));
        const bool streamed = window != nullptr;
        if (streamed) { upload(0, 0); }
        for (int i = 0; i < count; ++i) {
            if (streamed) {
                // The next block goes to the other slot while this one computes.
                if (i + 1 < count) { upload(i + 1, 1 - i % 2); }
                CUDA_CHECK(cudaStreamWaitEvent(stream, window->copied[i % 2].event, 0));
            }
            const Block block = streamed ? staged(i, i % 2) : tower.blocks[i];
            kernels::vision_norm(residual, update, block.attention_norm, x, n, stream);
            B* q = a;
            B* k = a + n * h;
            B* v = k + n * h;
            linear(block.q, x, q, h, h, n);
            linear(block.k, x, k, h, h, n);
            linear(block.v, x, v, h, h, n);
            kernels::vision_rope(q, k, n, item.grid.width, stream);
            vision_attention(q, k, v, b, n);
            linear(block.out, b, a, h, h, n);
            kernels::vision_norm(residual, a, block.ffn_norm, x, n, stream);
            linear(block.gate, x, a, 3 * h, h, n);
            linear(block.up, x, b, 3 * h, h, n);
            kernels::vision_activation(a, b, 3 * n * h, stream);
            linear(block.down, a, x, h, 3 * h, n);
            update = x;
            if (streamed) { CUDA_CHECK(cudaEventRecord(window->used[i % 2].event, stream)); }
        }
        kernels::vision_norm(residual, update, tower.norm, b, n, stream);
        kernels::vision_merge(b, x, n, item.grid.width, stream);
        linear(tower.merge, x, a, h, 4 * h, n / 4);
        linear(tower.input, a, b, hidden, h, n / 4);
        kernels::vision_activation(b, nullptr, hidden * (n / 4), stream);
        linear(tower.output, b, static_cast<B*>(seq.image.p), hidden, hidden, n / 4);
    }

    // Only the cells occupy image embeddings. Row separators and the image end
    // use their normal token vectors, even when a chunk ends in an image.
    bool inject(Sequence& seq, int n, float* residual) {
        const auto from = std::size_t(seq.position), until = from + n;
        bool injected = false;
        bool started  = false;
        while (seq.next_image < seq.items.size()) {
            const auto& item = seq.items[seq.next_image];
            if (item.token_spans.front().begin >= until) { break; }
            if (!seq.encoded) {
                // One event pair per sequence. Read it at the prompt fence, or before
                // another chunk with a new image needs to use the same pair.
                if (!started) {
                    if (seq.timed) {
                        CUDA_CHECK(ninfer::wait_for_stream(stream));
                        seq.prior_vision_ms += seq.vision_timer->elapsed_ms();
                    }
                    seq.vision_timer->start();
                    started = true;
                }
                encode_image(seq, item);
                seq.encoded = true;
            }
            std::size_t offset = 0;
            for (auto span : item.token_spans) {
                auto start = std::max(from, span.begin),
                     end   = std::min(until, span.begin + span.count);
                if (start < end) {
                    auto* embeddings =
                        static_cast<B*>(seq.image.p) + (offset + start - span.begin) * hidden;
                    kernels::overlay(residual + (start - from) * 3 * hidden, embeddings,
                                     int(end - start), stream);
                    injected = true;
                }
                offset += span.count;
            }
            const auto last = item.token_spans.back();
            if (last.begin + last.count > until) { break; }
            seq.payloads[seq.next_image++].reset();
            seq.encoded = false;
        }
        if (started) {
            seq.vision_timer->record_stop();
            seq.timed = true;
        }
        return injected;
    }

    // `at`: the device cell with the rows' first position, one a part; `limit`: the longest context
    // after them.
    void mixer(const Layer& l, Parts parts, const B* x, B* y, B* tmp, int n, const int* at,
               int limit) {
        // Each sequence's rows advance its own state. One sequence's are the call's n, which may be
        // a chunk of its part.
        const auto each = [&](auto&& advance) {
            if (parts.size() == 1) { return advance(parts.front(), 0, n, at); }
            for (std::size_t i = 0; i < parts.size(); ++i) {
                advance(parts[i], parts[i].first, parts[i].n, at + i);
            }
        };
        std::array<kernels::Projection, kernels::projection_parts> matrices;
        int count    = 0;
        auto project = [&](const Matrix& w, int dim) {
            B* out = tmp;
            tmp += (dim * n + 15) / 16 * 16; // the kernels load 16 bytes at once
            matrices[count++] = {w, out, dim, false};
            return out;
        };
        const auto run_projections = [&] {
            linears(std::span(std::as_const(matrices)).first(count), x, hidden, n);
        };
        if (l.kind == 'M') {
            kernels::Delta d{project(l.q, 3072),
                             project(l.k, 9216),
                             project(l.v, 4608),
                             project(l.beta, 72),
                             project(l.decay, 24),
                             project(l.gate, 1536),
                             tmp};
            // A few tokens with the k split: rank 1 reads the whole wk beside rank 0's other
            // five projections; one peer copy fills d.k.
            if (k_split_ready && l.k_peer.data && n <= kernels::projection_tokens) {
                const auto bytes = std::size_t(hidden) * n * sizeof(B);
                CUDA_CHECK(cudaMemcpyPeerAsync(k_hi_x.p, 1, x, 0, bytes, stream));
                CUDA_CHECK(cudaEventRecord(k_begin, stream));
                kernels::Projection rest[kernels::projection_parts];
                int rest_count = 0;
                for (int i = 0; i < count; ++i) {
                    if (i == 1) { continue; } // matrices[1] is wk
                    rest[rest_count++] = matrices[i];
                }
                kernels::project(rest, rest_count, x, hidden, n, stream);
                {
                    RankBinding bind(context, 1);
                    CUDA_CHECK(cudaStreamWaitEvent(k_stream, k_begin, 0));
                    const kernels::Projection one{l.k_peer, k_hi_out.p, 9216, false};
                    kernels::project(&one, 1, static_cast<const B*>(k_hi_x.p), hidden, n, k_stream);
                    CUDA_CHECK(cudaEventRecord(k_done, k_stream));
                }
                CUDA_CHECK(cudaStreamWaitEvent(stream, k_done, 0));
                CUDA_CHECK(cudaMemcpyPeerAsync(d.k, 0, k_hi_out.p, 1,
                                               std::size_t(9216) * n * sizeof(B), stream));
            } else {
                run_projections();
            }
            read_ahead({{l.out, hidden, 1536}, {l.up, width}, {l.down, hidden, width}});
            each([&](const Part& part, int row, int m, const int*) {
                auto* state = reinterpret_cast<float*>(
                    static_cast<std::byte*>(part.sequence->recurrence.p) + l.state * state_stride);
                auto* conv = reinterpret_cast<B*>(state + kernels::state_values);
                kernels::Trail kept;
                if (part.trail.p) {
                    kept = {part.trail.p + l.state * state_stride, part.trail.stride};
                }
                const kernels::Delta rows{
                    d.q + row * 3072,   d.k + row * 9216,    d.v + row * 4608,  d.beta + row * 72,
                    d.decay + row * 24, d.gate + row * 1536, d.out + row * 1536};
                kernels::delta(l, rows, conv, state, d.out + n * heads * value, m, kept, stream);
            });
            linear(l.out, d.out, y, hidden, 1536, n);
            return;
        }
        kernels::Attention a{};
        a.fp8_kv           = fp8_cache(l.state);
        a.round_kv         = !model.mtp || &l != &model.mtp->layer;
        const bool indexed = options.max_context > index_top,
                   selects = indexed && limit > index_top;
        a.q                = project(l.q, 4096);
        a.k                = project(l.k, 256);
        a.v                = project(l.v, 256);
        if (indexed) { a.idx_k = project(l.idx_k, 128); }
        if (selects) { a.idx_weight = project(l.idx_w, 4); }
        run_projections();
        read_ahead({{l.out, hidden, 4096}, {l.up, width}, {l.down, hidden, width}});
        if (indexed) {
            kernels::norm(a.idx_k, l.idx_k_norm, l.idx_k_bias, a.idx_k, 128, n, stream);
        }
        if (selects) {
            kernels::norm(x, l.idx_norm, l.idx_bias, y, hidden, n, stream);
            a.idx_q = tmp;
            tmp += 512 * n;
            linear(l.idx_q, y, a.idx_q, 512, hidden, n);
        }
        a.out    = tmp;
        a.scores = static_cast<unsigned*>(scores.p);
        a.top    = static_cast<int*>(top.p);
        tmp += 4096 * n;
        // The partial results of a few tokens; a wide call leaves none. A few tokens' split
        // Volta/Pascal attention parts get a buffer of their own sized for every piece count.
        auto* results =
            n <= kernels::split_attention_tokens
                ? static_cast<float*>(attention_split.p)
                : reinterpret_cast<float*>((reinterpret_cast<std::uintptr_t>(tmp) + 15) / 16 * 16);
        each([&](const Part& part, int row, int m, const int* at) {
            kernels::Attention rows = a;
            rows.q += row * 4096, rows.k += row * 256, rows.v += row * 256, rows.out += row * 4096;
            if (indexed) { rows.idx_k += row * 128; }
            if (selects) { rows.idx_weight += row * 4, rows.idx_q += row * 512; }
            kernels::attend(rows, layer_cache(*part.sequence, l.state), at, limit, index_rows,
                            results, m, stream);
        });
        linear(l.out, a.out, y, hidden, 4096, n);
    }

    // A call whose pairs run one by one, in two stages around the transfer of missing experts.
    static bool narrow(int n) { return n * selected < kernels::grouped_pairs; }

    void route(const Layer& l, const B* in, B* down, int n) {
        auto* ids  = static_cast<int*>(indices.p);
        auto* gate = static_cast<float*>(router.p);
        linears(std::array<kernels::Projection, 2>{{{l.router, gate, experts, true},
                                                    {l.compress, down, latent, false}}},
                in, hidden, n);
        kernels::route(gate, l.bias, ids, static_cast<float*>(weights.p), n, stream);
        if (delivery) {
            const ExpertDelivery::Input input{down, CpuExperts::input_bytes(n)};
            call = delivery->begin(l.bank, ids, n * selected, stream,
                                   cpu_experts && narrow(n)
                                       ? std::span(&input, 1)
                                       : std::span<const ExpertDelivery::Input>());
        }
    }

    // One rank's share of a MoE call: the products of the pairs whose expert the rank holds
    // (the others become -1), and the FP32 latent sum of those pairs into `partial`.
    void expert_part(const Layer& l, ExpertLane& lane, const B* input, const int* ids,
                     const float* weights, float* partial, int n) {
        const int count = n * selected;
        auto* local     = static_cast<int*>(lane.ids_local.p);
        ops::gguf::moe_keep_experts(ids, count, static_cast<const int*>(lane.helds.at(l.bank).p),
                                    local, lane.stream);
        const auto* table = static_cast<const void* const*>(lane.tables.at(l.bank).p);
        auto* inter       = static_cast<B*>(lane.intermediate.p);
        auto* products    = static_cast<B*>(lane.products.p);
        if (!narrow(n)) {
            kernels::grouped_experts(l, table, local, input, inter, products, lane.routing.p, n,
                                     lane.stream, true);
        } else {
            kernels::narrow_experts(l, table, local, input, inter, products, n, lane.stream, true);
        }
        kernels::combine_partial(products, weights, local, partial, n, lane.stream);
    }

    // Expert parallelism's MoE call, in two halves around the layer's mixer and shared MLP:
    // `experts_begin` has rank 0 send the down rows, ids and weights and queues every peer's part
    // on its own stream; `experts_end` runs rank 0's own part, collects the replies, adds the
    // parts and normalizes the sum into `x` (the combined latent rows). The peers therefore run
    // beside rank 0's dense work of the same layer.
    void experts_begin(const Layer& l, const B* down, int n) {
        const auto layout = expert_pack_layout(n);
        auto* pack        = static_cast<std::byte*>(expert_pack.p);
        CUDA_CHECK(cudaMemcpyAsync(pack + layout.down, down, std::size_t(n) * latent * sizeof(B),
                                   cudaMemcpyDeviceToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(pack + layout.ids, indices.p,
                                   std::size_t(n) * selected * sizeof(int), cudaMemcpyDeviceToDevice,
                                   stream));
        CUDA_CHECK(cudaMemcpyAsync(pack + layout.weights, weights.p,
                                   std::size_t(n) * selected * sizeof(float),
                                   cudaMemcpyDeviceToDevice, stream));
        pending_slot = expert_exchange->send(pack, layout.bytes, stream);
        for (std::size_t r = 1; r < expert_lanes.size(); ++r) {
            RankBinding bind(context, r);
            ExpertLane& lane = expert_lanes[r];
            auto* input      = static_cast<std::byte*>(
                expert_exchange->receive(r, layout.bytes, pending_slot, lane.stream));
            expert_part(l, lane, reinterpret_cast<const B*>(input + layout.down),
                        reinterpret_cast<const int*>(input + layout.ids),
                        reinterpret_cast<const float*>(input + layout.weights),
                        static_cast<float*>(expert_exchange->part(r)), n);
            expert_exchange->reply(r, std::size_t(n) * latent * sizeof(float), pending_slot,
                                   lane.stream);
        }
    }

    void experts_end(const Layer& l, const B* down, B* sum, const float* share, int n) {
        const std::size_t part_bytes = std::size_t(n) * latent * sizeof(float);
        ExpertLane& own              = expert_lanes[0];
        auto* partial                = static_cast<float*>(own.partial.p);
        expert_part(l, own, down, static_cast<const int*>(indices.p), share, partial, n);
        for (void* received : expert_exchange->collect(part_bytes, pending_slot, stream)) {
            kernels::add_partial(partial, static_cast<const float*>(received), n * latent, stream);
        }
        kernels::combine_norm(partial, l.latent_norm, sum, n, stream);
    }

    void feed_forward(const Layer& l, const B* x, B* y, B* tmp, int n) {
        int dim = l.kind == '-' ? 12288 : width;
        linear(l.up, x, tmp, dim, hidden, n);
        kernels::activate(tmp, n * dim, stream);
        linear(l.down, tmp, y, hidden, dim, n);
    }

    // The routed experts after route(): `sum` takes their latent sum.
    void routed_experts(const Layer& l, const B* down, B* sum, B* routed, B* tmp, int n) {
        const auto table  = delivery ? delivery->tables(l.bank) : nullptr;
        const auto* share = static_cast<const float*>(weights.p);
        B* products       = tmp + n * selected * width;
        if (model.expert_parallel()) {
            experts_end(l, down, sum, share, n);
        } else if (delivery && narrow(n)) {
            // The experts at hand run while the others arrive or the CPU computes them.
            const auto stage = [&](const int* ids) {
                kernels::narrow_experts(l, table, ids, down, tmp, products, n, stream);
            };
            stage(call.cached_ids);
            delivery->await(stream);
            stage(call.missing_ids);
            if (call.cpu) {
                kernels::take_rows(call.products, products, call.cached_ids, call.missing_ids,
                                   call.cpu, n, stream);
            }
            kernels::combine(l, products, share, sum, n, stream);
        } else {
            if (delivery) { delivery->await(stream); }
            kernels::moe(l, table, static_cast<int*>(indices.p), share, down, tmp, products, sum,
                         routing.p, n, stream);
        }
        linear(l.expand, sum, routed, hidden, latent, n);
    }

    // The routed branch of a narrow call, from its input `routed`: on the side stream, beside the
    // layer's mixer and shared MLP, until join(). Both read the layer's input and neither reads the
    // other. Its buffers lie at the end of `scratch`, past what the others take of a narrow call.
    void fork_experts(const Layer& l, B* routed, int n) {
        B* end  = static_cast<B*>(scratch.p) + scratch.bytes / sizeof(B) / 16 * 16;
        B* tmp  = end - n * selected * (width + latent);
        B* sum  = tmp - n * latent;
        B* down = sum - n * latent;
        CUDA_CHECK(cudaEventRecord(forked.event, stream));
        CUDA_CHECK(cudaStreamWaitEvent(side.stream, forked.event, 0));
        std::swap(stream, side.stream);
        route(l, routed, down, n);
        routed_experts(l, down, sum, routed, tmp, n);
        std::swap(stream, side.stream);
    }

    void join_experts() {
        CUDA_CHECK(cudaEventRecord(joined.event, side.stream));
        CUDA_CHECK(cudaStreamWaitEvent(stream, joined.event, 0));
    }

    // Their projections must not take cuBLAS, whose handle runs on one stream.
    bool forks(int n) const {
        return side.stream && !model.expert_parallel() && n <= kernels::projection_tokens;
    }

    // Only the MTP block's keys, values and index keys survive a target pass.
    // The target token at p pairs with the previous hidden state in cell p-1.
    void advance_draft(Sequence& seq, const int* ids, const int* at, B* current, B* tmp, int n,
                       bool image) {
        auto& d     = *model.mtp;
        auto& l     = d.layer;
        auto* prior = last_hidden(seq);
        kernels::draft_input(image ? nullptr : ids, image ? image_input.p : model.embedding, prior,
                             current, d.norm_e, d.norm_h, tmp, n, stream);
        CUDA_CHECK(cudaMemcpyAsync(prior, current + (n - 1) * hidden, hidden * sizeof(B),
                                   cudaMemcpyDeviceToDevice, stream));
        B* projected = tmp + 2 * n * hidden;
        linear(d.linear, tmp, projected, hidden, 2 * hidden, n);
        kernels::residual_norm(projected, nullptr, nullptr, l.mixer.norm, nullptr, tmp, n, stream);
        kernels::Attention a{};
        a.fp8_kv   = false;
        a.round_kv = false;
        a.k        = projected;
        a.v      = a.k + n * 256;
        linear(l.k, tmp, a.k, 256, hidden, n);
        linear(l.v, tmp, a.v, 256, hidden, n);
        if (options.max_context > index_top) {
            a.idx_k = a.v + n * 256;
            linear(l.idx_k, tmp, a.idx_k, 128, hidden, n);
            kernels::norm(a.idx_k, l.idx_k_norm, l.idx_k_bias, a.idx_k, 128, n, stream);
        }
        kernels::draft_cache(a, layer_cache(seq, l.state), at, n, stream);
    }

    // Draft step j of `seq`, whose position is in cell j; `limit` is the context after it.
    void draft_step(Sequence& seq, int j, int limit) {
        const auto& d   = *model.mtp;
        const auto& l   = d.layer;
        B* x            = static_cast<B*>(scratch.p);
        B* y            = x + hidden;
        B* routed       = y + hidden;
        B* sum          = routed + hidden;
        B* down         = sum + hidden;
        B* tmp          = down + latent;
        const int* at   = static_cast<int*>(position.p) + j;
        auto* ids       = static_cast<int*>(draft_ids.p);
        auto* state     = static_cast<B*>(draft_state.p);
        const Part part = {&seq, 0, 1, {}};
        kernels::draft_input(ids + j, model.embedding, j ? state : last_hidden(seq), nullptr,
                             d.norm_e, d.norm_h, tmp, 1, stream);
        linear(d.linear, tmp, sum, hidden, 2 * hidden, 1);
        kernels::residual_norm(sum, nullptr, nullptr, l.pre_norm, nullptr, routed, 1, stream);
        const bool forked = forks(1);
        if (forked) {
            fork_experts(l, routed, 1);
        } else {
            route(l, routed, down, 1);
            if (model.expert_parallel()) { experts_begin(l, down, 1); }
        }
        kernels::residual_norm(sum, nullptr, nullptr, l.mixer.norm, nullptr, x, 1, stream);
        mixer(l, Parts(&part, 1), x, y, tmp, 1, at, limit);
        kernels::residual_norm(sum, y, nullptr, l.ffn.norm, sum, x, 1, stream);
        feed_forward(l, x, y, tmp, 1);
        if (forked) {
            join_experts();
        } else {
            routed_experts(l, down, x, routed, tmp, 1);
        }
        kernels::residual_norm(sum, y, routed, d.norm, nullptr, state, 1, stream);
        Tensor head(logits.p, DType::BF16, {vocab, 1});
        if (d.head) {
            auto scope = head_space->scope();
            ops::linear(Tensor(state, DType::BF16, {hidden, 1}), *d.head, head,
                        ops::LinearPolicy::AllowA8, *head_space, stream);
        } else if (draft_head.p && draft_head_hi.p) {
            // The Q5_0 copy split over the two cards: rank 0 drafts rows [0, head_split), rank 1
            // the rest from its own copy; one peer copy brings rank 1's rows into the logits.
            const int split = model.head_split, hi_rows = vocab - split;
            // Rank 1's state copy and its start event go out first: rank 1 reads its half beside
            // rank 0's, not after it.
            CUDA_CHECK(cudaMemcpyPeerAsync(head_x.p, 1, state, 0, hidden * sizeof(B), stream));
            CUDA_CHECK(cudaEventRecord(head_begin, stream));
            ops::gguf::quantize_vector_activation(state, hidden, 1, nullptr, draft_act.p, stream);
            ops::gguf::VectorOutput out{};
            out.bf16          = static_cast<__nv_bfloat16*>(logits.p);
            out.column_stride = vocab;
            out.epilogue      = ops::gguf::Epilogue::Store;
            ops::gguf::vector_product(ops::gguf::GgmlType::Q5_0, draft_head.p, hidden / 32 * 22, split,
                                      hidden, draft_act.p, 1, out, stream);
            {
                RankBinding bind(context, 1);
                const cudaStream_t s1 = expert_lanes[1].stream;
                CUDA_CHECK(cudaStreamWaitEvent(s1, head_begin, 0));
                ops::gguf::quantize_vector_activation(static_cast<const __nv_bfloat16*>(head_x.p),
                                                      hidden, 1, nullptr, draft_act_hi.p, s1);
                ops::gguf::VectorOutput hi{};
                hi.bf16          = static_cast<__nv_bfloat16*>(draft_logits_hi.p);
                hi.column_stride = hi_rows;
                hi.epilogue      = ops::gguf::Epilogue::Store;
                ops::gguf::vector_product(ops::gguf::GgmlType::Q5_0, draft_head_hi.p, hidden / 32 * 22,
                                          hi_rows, hidden, draft_act_hi.p, 1, hi, s1);
                CUDA_CHECK(cudaEventRecord(head_done, s1));
            }
            CUDA_CHECK(cudaStreamWaitEvent(stream, head_done, 0));
            CUDA_CHECK(cudaMemcpyPeerAsync(static_cast<B*>(logits.p) + split, 0, draft_logits_hi.p, 1,
                                           std::size_t(hi_rows) * sizeof(B), stream));
        } else if (draft_head.p) {
            // The Q5_0 copy of the head: the draft logits from about a third of the bytes.
            ops::gguf::quantize_vector_activation(state, hidden, 1, nullptr, draft_act.p, stream);
            ops::gguf::VectorOutput out{};
            out.bf16          = static_cast<__nv_bfloat16*>(logits.p);
            out.column_stride = vocab;
            out.epilogue      = ops::gguf::Epilogue::Store;
            ops::gguf::vector_product(ops::gguf::GgmlType::Q5_0, draft_head.p, hidden / 32 * 22, vocab,
                                      hidden, draft_act.p, 1, out, stream);
        } else {
            linear(model.head, state, logits.p, vocab, hidden, 1);
        }
        Tensor token(ids + j + 1, DType::I32, {1}),
            logprob(static_cast<float*>(draft_probs.p) + j, DType::FP32, {1});
        auto scope = head_space->scope();
        ops::argmax_logprobs(head, nullptr, vocab, token, logprob, *head_space, stream);
    }

    void propose(std::uint32_t slot, int anchor, int steps, int* result, float* confidence) {
        auto& seq = sequences.at(slot);
        std::array<int, kSpanChunks> at{};
        for (int j = 0; j < steps; ++j) { at[j] = int(seq.position) - 1 + j; }
        auto* ids = static_cast<int*>(draft_ids.p);
        CUDA_CHECK(cudaMemcpyAsync(ids, &anchor, sizeof(int), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(
            cudaMemcpyAsync(position.p, at.data(), sizeof(at), cudaMemcpyHostToDevice, stream));
        for (int j = 0; j < steps; ++j) {
            if (slot == 0 && std::size_t(j) < draft_graphs.size()) {
                draft_graphs[j].launch(stream);
            } else {
                draft_step(seq, j, at[j] + 1);
            }
        }
        // A copy to pageable memory waits for the stream inside the driver, with the driver's lock:
        // the expert service, whose copies the graphs wait for, could then create no event.
        auto* token = static_cast<int*>(drafted->data());
        auto* log   = static_cast<float*>(drafted->data()) + options.mtp_tokens;
        CUDA_CHECK(
            cudaMemcpyAsync(token, ids + 1, sizeof(int) * steps, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(log, draft_probs.p, sizeof(float) * steps,
                                   cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(ninfer::wait_for_stream(stream));
        std::copy_n(token, steps, result);
        std::transform(log, log + steps, confidence, [](float p) { return std::exp(p); });
    }

    // `n` tokens that end at position `limit`; the last `rows` of them leave logits from `first`.
    // Images arrive one chunk at a time (inject()).
    void run(Parts parts, int n, int limit, int rows, int first) {
        const int chunk = std::min(n, int(options.prefill_chunk));
        auto* residual  = static_cast<float*>(streams.p);
        auto* ids       = static_cast<int*>(tokens.p);
        auto* at        = static_cast<int*>(position.p);
        auto* x         = static_cast<B*>(scratch.p);
        B* y            = x + chunk * hidden;
        B* routed       = y + chunk * hidden;
        B* down         = routed + chunk * hidden;
        B* tmp          = down + chunk * latent;
        kernels::embed(ids, model.embedding, residual, n, stream);
        const bool image = model.vision && parts.size() == 1 && n == chunk &&
                           inject(*parts.front().sequence, n, residual);
        if (image && model.mtp) {
            kernels::save_embeddings(residual, static_cast<B*>(image_input.p), n, stream);
        }
        const bool forked = forks(n);
        // Beside the forked experts a verification's kernels leave the memory nothing to read ahead
        // with: two drafts on an RTX PRO 6000 ran 202 tok/s with it and 206 without.
        reads_ahead      = ahead && n <= (forked ? 1 : ahead->columns());
        const auto layer = [&](const Layer& l, float* residual, const int* at, int n, int limit) {
            if (l.kind == 'M') {
                read_ahead({{l.q, 3072}, {l.k, 9216}, {l.v, 4608}, {l.gate, 1536}});
            } else if (l.kind != '-') {
                read_ahead({{l.q, 4096}, {l.k, 256}, {l.v, 256}});
            }
            if (l.bank >= 0) {
                // Both readers see the same pre-mixer residual. Overlap the expert
                // transfer with the mixer and the shared MLP.
                kernels::read(residual, l.shortcut, l.pre_norm, routed, n, stream);
                if (forked) {
                    fork_experts(l, routed, n);
                } else {
                    route(l, routed, down, n);
                    if (model.expert_parallel()) { experts_begin(l, down, n); }
                }
            }
            if (l.kind != '-') {
                kernels::read(residual, l.mixer.read, l.mixer.norm, x, n, stream);
                mixer(l, parts, x, y, tmp, n, at, limit);
                kernels::write(residual, l.mixer, y, nullptr, n, stream);
                if (l.bank < 0) { return; }
            }
            kernels::read(residual, l.ffn.read, l.ffn.norm, x, n, stream);
            feed_forward(l, x, y, tmp, n);
            if (l.bank >= 0) {
                if (forked) {
                    join_experts();
                } else {
                    routed_experts(l, down, x, routed, tmp, n);
                }
            }
            kernels::write(residual, l.ffn, y, l.bank >= 0 ? routed : nullptr, n, stream);
        };
        keeps_decoded = model.coded && n > chunk;
        for (const Layer& l : model.layers) {
            decoded.clear();
            decoded_end = 0;
            for (int row = 0; row < n; row += chunk) {
                const int m = std::min(chunk, n - row);
                layer(l, residual + std::int64_t(row) * 3 * hidden, at + row / chunk, m,
                      limit - n + row + m);
            }
        }
        keeps_decoded = false;
        for (int row = 0; row < n; row += chunk) {
            const int m = std::min(chunk, n - row), kept = row + m == n ? rows : 0;
            const int outputs = model.mtp ? m : kept;
            if (!outputs) { continue; }
            kernels::read(residual + std::int64_t(row + m - outputs) * 3 * hidden, model.readout,
                          model.norm, x, outputs, stream);
            if (model.mtp) {
                for (std::size_t i = 0; i < parts.size(); ++i) {
                    const Part& part = parts[i];
                    const int from = part.first, count = parts.size() == 1 ? m : part.n;
                    if (part.trail.p && count > 1) {
                        CUDA_CHECK(cudaMemcpy2DAsync(part.trail.p + model.recurrent * state_stride,
                                                     part.trail.stride, x + from * hidden,
                                                     hidden * sizeof(B), hidden * sizeof(B),
                                                     count - 1, cudaMemcpyDeviceToDevice, stream));
                    }
                    advance_draft(*part.sequence, ids + row + from, at + row / chunk + i,
                                  x + from * hidden, tmp, count, image);
                }
            }
            if (kept) {
                const B* xh = x + (outputs - kept) * hidden;
                if (head_split_ready && kept <= kernels::projection_tokens && hidden % 256 == 0 &&
                    model.head_split % 256 == 0) {
                    // Both cards take half of the head's rows: rank 0 on the main stream, rank 1 on
                    // its lane stream, reading x of rank 0's buffer and writing its rows of the
                    // logits into rank 0's buffer through peer memory.
                    B* out = static_cast<B*>(logits.p) + std::int64_t(first) * vocab;
                    CUDA_CHECK(cudaMemcpyPeerAsync(head_x.p, 1, xh, 0,
                                                   std::size_t(kept) * hidden * sizeof(B), stream));
                    CUDA_CHECK(cudaEventRecord(head_begin, stream));
                    const kernels::Projection lo{model.head, out, model.head_split, false, vocab};
                    kernels::project(&lo, 1, xh, hidden, kept, stream);
                    {
                        RankBinding bind(context, 1);
                        const cudaStream_t s1 = expert_lanes[1].stream;
                        CUDA_CHECK(cudaStreamWaitEvent(s1, head_begin, 0));
                        const kernels::Projection hi{model.head_peer, head_hi.p,
                                                     vocab - model.head_split, false, 0};
                        kernels::project(&hi, 1, static_cast<const B*>(head_x.p), hidden, kept, s1);
                        CUDA_CHECK(cudaEventRecord(head_done, s1));
                    }
                    CUDA_CHECK(cudaStreamWaitEvent(stream, head_done, 0));
                    const std::size_t tail = std::size_t(vocab - model.head_split) * sizeof(B);
                    CUDA_CHECK(cudaMemcpy2DAsync(out + model.head_split,
                                                 std::size_t(vocab) * sizeof(B), head_hi.p, tail,
                                                 tail, std::size_t(kept), cudaMemcpyDeviceToDevice,
                                                 stream));
                } else {
                    linear(model.head, xh, static_cast<B*>(logits.p) + first * vocab, vocab, hidden,
                           kept);
                }
            }
        }
        if (reads_ahead) { ahead->join(stream); }
        reads_ahead = false;
    }

    // A first prompt would load the prompt's kernels, cuBLAS's among them, as it reaches them:
    // about 0.15 s. With host or disk experts only the products run here, not the experts'
    // transfer.
    void load_prompt_kernels() {
        const int n = int(std::min(options.prefill_chunk, options.max_context - 1));
        if (!delivery) {
            const int from = std::min(int(options.max_context) - n, 2 * index_top);
            CUDA_CHECK(cudaMemsetAsync(tokens.p, 0, n * sizeof(int), stream));
            CUDA_CHECK(
                cudaMemcpyAsync(position.p, &from, sizeof(int), cudaMemcpyHostToDevice, stream));
            run(std::array{Part{&sequences.front(), 0, n, {}}}, n, from + n, 1, 0);
        } else {
            CUDA_CHECK(cudaMemsetAsync(scratch.p, 0, n * hidden * sizeof(B), stream));
            auto* x = static_cast<B*>(scratch.p);
            linear(model.layers.front().up ? model.layers.front().up : model.head, x,
                   x + n * hidden, latent, hidden, n);
        }
    }

    // The trail a verification of `slot` writes.
    kernels::Trail trail(std::uint32_t slot) {
        auto& s = sequences.at(slot);
        if (replays) { return {}; }
        return {static_cast<std::byte*>(s.trail.p), s.recurrence.bytes};
    }

    void step(std::uint32_t slot, Tokens input, std::uint32_t rows, std::uint32_t first = 0,
              bool verifies = false) {
        auto& seq = sequences.at(slot);
        if (input.size() > options.prefill_chunk && input.size() <= span_tokens &&
            seq.next_image < seq.items.size()) {
            for (; input.size() > options.prefill_chunk;
                 input = input.subspan(options.prefill_chunk)) {
                step(slot, input.first(options.prefill_chunk), 0);
            }
        }
        if (input.empty() || input.size() > span_tokens ||
            rows > (input.size() - 1) % options.prefill_chunk + 1 || first + rows > kMaxLogitRows ||
            input.size() > options.max_context - seq.position ||
            std::any_of(input.begin(), input.end(), [](int id) { return id < 0 || id >= vocab; })) {
            throw std::invalid_argument("Invalid Mistral 5 token, context or logit range");
        }
        CUDA_CHECK(cudaMemcpyAsync(tokens.p, input.data(), input.size_bytes(),
                                   cudaMemcpyHostToDevice, stream));
        std::array<int, kSpanChunks> at{};
        for (std::uint32_t i = 0; i < kSpanChunks; ++i) {
            at[i] = int(seq.position + i * options.prefill_chunk);
        }
        CUDA_CHECK(
            cudaMemcpyAsync(position.p, at.data(), sizeof(at), cudaMemcpyHostToDevice, stream));
        const int n = int(input.size());
        if (slot == 0 && !first && rows == input.size() && input.size() <= graphs.size() &&
            (n == 1 || verifies) && seq.next_image == seq.items.size()) {
            graphs[n - 1].launch(stream);
        } else {
            run(std::array{Part{&seq, 0, n, verifies ? trail(slot) : kernels::Trail{}}}, n,
                int(seq.position) + n, int(rows), int(first));
        }
        seq.position += std::uint32_t(input.size());
    }

    // A few tokens of each of several sequences, all with their logits, in calls of up to
    // projection_tokens: the calls read the fixed weights once for their sequences.
    void together(Indices slots, Tokens input, Indices widths, bool verifies) {
        std::array<Part, kernels::projection_tokens> parts;
        std::array<int, kernels::projection_tokens> at{};
        static_assert(kernels::projection_tokens <= int(kSpanChunks));
        for (std::size_t i = 0, row = 0; i < slots.size();) {
            int n = 0, count = 0, limit = 0;
            const std::size_t first = i;
            for (; i < slots.size() && n + int(widths[i]) <= kernels::projection_tokens; ++i) {
                auto& s = sequences.at(slots[i]);
                if (s.next_image != s.items.size() ||
                    widths[i] > options.max_context - s.position) {
                    break;
                }
                at[count]      = int(s.position);
                parts[count++] = {&s, n, int(widths[i]),
                                  verifies ? trail(slots[i]) : kernels::Trail{}};
                n += int(widths[i]);
                limit = std::max(limit, int(s.position + widths[i]));
            }
            if (count < 2) { // the sequence alone, with its checks and graphs
                i = first + 1;
                step(slots[first], input.subspan(row, widths[first]), widths[first],
                     std::uint32_t(row), verifies);
                row += widths[first];
                continue;
            }
            const Tokens ids = input.subspan(row, n);
            if (row + n > kMaxLogitRows ||
                std::any_of(ids.begin(), ids.end(), [](int id) { return id < 0 || id >= vocab; })) {
                throw std::invalid_argument("Invalid Mistral 5 token or logit range");
            }
            CUDA_CHECK(cudaMemcpyAsync(tokens.p, ids.data(), ids.size_bytes(),
                                       cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(position.p, at.data(), count * sizeof(int),
                                       cudaMemcpyHostToDevice, stream));
            run(Parts(parts).first(count), n, limit, n, int(row));
            for (int j = 0; j < count; ++j) {
                parts[j].sequence->position += std::uint32_t(parts[j].n);
            }
            row += std::size_t(n);
        }
    }

    void copy(const DeviceBuffer& src, DeviceBuffer& dst) { copy(src, dst, src.bytes); }

    void copy(const DeviceBuffer& src, DeviceBuffer& dst, std::size_t bytes, std::size_t from = 0) {
        CUDA_CHECK(cudaMemcpyAsync(dst.p, static_cast<const std::byte*>(src.p) + from, bytes,
                                   cudaMemcpyDeviceToDevice, stream));
    }

    void image(Sequence& seq, std::uint32_t at, bool saved, std::span<std::byte* const> pages,
               std::size_t page_bytes, bool load) {
        std::size_t off = 0;
        auto transfer   = [&](void* p, std::size_t bytes) {
            auto* data = static_cast<std::byte*>(p);
            while (bytes) {
                if (!page_bytes || off / page_bytes >= pages.size()) {
                    throw std::invalid_argument("Truncated Mistral 5 context image");
                }
                std::byte* host = pages[off / page_bytes] + off % page_bytes;
                const auto n    = std::min(bytes, page_bytes - off % page_bytes);
                if (load) {
                    CUDA_CHECK(cudaMemcpyAsync(data, host, n, cudaMemcpyHostToDevice, stream));
                } else {
                    CUDA_CHECK(cudaMemcpyAsync(host, data, n, cudaMemcpyDeviceToHost, stream));
                }
                off += n;
                data += n;
                bytes -= n;
            }
        };
        transfer(saved ? seq.checkpoint.p : seq.recurrence.p, seq.recurrence.bytes);
        for (int i = 0; i < model.attention; ++i) {
            transfer(layer_cache(seq, i), at * row_bytes(i));
        }
    }
};

Executor::Executor(const Model& m, DeviceContext& device, Options options)
    : impl_(std::make_unique<Impl>(m, device, std::move(options))) {}

Executor::~Executor() = default;

const Options& Executor::options() const { return impl_->options; }

std::uint32_t Executor::prompt_step() const { return impl_->span_tokens; }

Memory Executor::memory() const {
    auto out = impl_->memory;
    if (impl_->delivery) { out.experts = impl_->delivery->memory(); }
    return out;
}

cudaStream_t Executor::head_stream() const { return impl_->stream; }

void Executor::check_experts() const {
    if (impl_->delivery) { impl_->delivery->check(); }
}

ExpertDeliveryStats Executor::expert_stats() const {
    return impl_->delivery ? impl_->delivery->stats() : ExpertDeliveryStats{};
}

ExpertRouteCounts Executor::expert_totals() const {
    return impl_->delivery ? impl_->delivery->totals() : ExpertRouteCounts{};
}

std::string Executor::expert_cpu_description() const {
    return impl_->delivery ? impl_->delivery->cpu_description() : std::string{};
}

void Executor::warm_up() {
    auto& p = *impl_;
    p.load_prompt_kernels();
    for (std::uint32_t i = 0; i < options().sequences; ++i) { reset(i); }
    if (options().cuda_graphs) {
        CUDA_CHECK(ninfer::wait_for_stream(p.stream));
        const auto record = [&](auto&& body) {
            DecodeGraphDefinition definition;
            definition.capture(p.stream, body);
            DecodeGraphExecutable out;
            out.instantiate(definition);
            out.upload(p.stream);
            return out;
        };
        auto& seq                = p.sequences.front();
        const int limit          = int(options().max_context);
        const auto drafts        = std::max(options().lookup_tokens, options().mtp_tokens);
        const std::uint32_t most = std::min(drafts + 1, Impl::kGraphTokens);
        for (std::uint32_t n = 1; n <= most; ++n) {
            const Impl::Part part{&seq, 0, int(n), n == 1 ? kernels::Trail{} : p.trail(0)};
            p.graphs.push_back(
                record([&] { p.run(Impl::Parts(&part, 1), int(n), limit, int(n), 0); }));
        }
        for (std::uint32_t j = 0; j < options().mtp_tokens; ++j) {
            p.draft_graphs.push_back(record([&] { p.draft_step(seq, int(j), limit); }));
        }
        CUDA_CHECK(ninfer::wait_for_stream(p.stream));
    }
    if (p.delivery) { p.delivery->prime(options().profile ? &*options().profile : nullptr); }
}

void Executor::set_media(std::uint32_t slot, const qwen3_5::PreparedPromptData& prompt) {
    auto& seq           = impl_->sequences.at(slot);
    seq.items           = prompt.vision_items;
    seq.payloads        = prompt.media_payloads;
    seq.next_image      = 0;
    seq.encoded         = false;
    seq.timed           = false;
    seq.prior_vision_ms = 0;
}

double Executor::vision_seconds(std::uint32_t slot) const {
    const auto& seq = impl_->sequences.at(slot);
    return seq.timed ? (seq.prior_vision_ms + seq.vision_timer->elapsed_ms()) / 1000.0 : 0.0;
}

void Executor::reset(std::uint32_t slot) {
    auto& s    = impl_->sequences.at(slot);
    s.position = 0;
    s.items.clear();
    s.payloads.clear();
    s.next_image = 0;
    CUDA_CHECK(cudaMemsetAsync(s.recurrence.p, 0, s.recurrence.bytes, head_stream()));
}

std::uint32_t Executor::position(std::uint32_t slot) const {
    return impl_->sequences.at(slot).position;
}

void Executor::forward(std::uint32_t slot, Tokens input, std::uint32_t rows, std::uint32_t) {
    impl_->step(slot, input, rows);
}

void Executor::score(std::uint32_t slot, Tokens input, std::size_t first, const LogitRows& take) {
    score_chunks(input, std::min(kMaxLogitRows, options().prefill_chunk), {&take, first},
                 [&](Tokens part, std::uint32_t rows) {
                     forward(slot, part, rows);
                     return rows ? logits(rows) : Tensor{};
                 });
}

void Executor::forward_branches(std::uint32_t slot, Tokens input, Indices lengths) {
    auto& s       = impl_->sequences.at(slot);
    const auto at = s.position;
    impl_->copy(s.recurrence, impl_->branch);
    std::uint32_t row = 0;
    for (auto n : lengths) {
        impl_->step(slot, input.first(n), 1, row++);
        impl_->copy(impl_->branch, s.recurrence);
        s.position = at;
        input      = input.subspan(n);
    }
}

void Executor::forward_prompt_branches(std::uint32_t slot, Tokens prompt, Tokens input,
                                       Indices lengths) {
    forward(slot, prompt, 0);
    forward_branches(slot, input, lengths);
}

void Executor::forward_pieces(std::span<const Piece> pieces) {
    std::uint32_t row = 0;
    for (const auto& p : pieces) {
        impl_->step(p.sequence, p.tokens, p.logits ? 1 : 0, row);
        row += p.logits;
    }
}

void Executor::decode(Indices slots, Tokens input) {
    impl_->together(slots, input, std::vector<std::uint32_t>(slots.size(), 1), false);
}

Tensor Executor::logits(std::uint32_t rows) const {
    if (!rows || rows > kMaxLogitRows) {
        throw std::invalid_argument("Invalid Mistral 5 logit rows");
    }
    return Tensor(impl_->logits.p, DType::BF16, {vocab, int(rows)});
}

void Executor::draft(Indices slots, Tokens anchors, std::uint32_t steps, std::span<int> drafts,
                     std::span<float> confidence) {
    for (std::size_t i = 0; i < slots.size(); ++i) {
        impl_->propose(slots[i], anchors[i], int(steps), drafts.data() + i * steps,
                       confidence.data() + i * steps);
    }
}

void Executor::verify(Indices slots, Tokens input, Indices widths) {
    std::uint32_t first = 0;
    for (std::size_t i = 0; i < slots.size(); ++i) {
        auto& s         = impl_->sequences.at(slots[i]);
        const auto part = input.subspan(first, widths[i]);
        s.proposed.assign(part.begin(), part.end());
        if (impl_->replays) { impl_->copy(s.recurrence, s.trail, s.recurrence.bytes); }
        first += widths[i];
    }
    impl_->together(slots, input, widths, true);
}

void Executor::commit(Indices slots, Indices kept) {
    for (std::size_t i = 0; i < slots.size(); ++i) {
        auto& s = impl_->sequences.at(slots[i]);
        if (kept[i] < s.proposed.size()) {
            if (impl_->replays) {
                s.position -= std::uint32_t(s.proposed.size());
                impl_->copy(s.trail, s.recurrence, s.recurrence.bytes);
                if (kept[i]) { impl_->step(slots[i], Tokens(s.proposed).first(kept[i]), 0); }
            } else if (kept[i]) {
                s.position -= std::uint32_t(s.proposed.size()) - kept[i];
                impl_->copy(s.trail, s.recurrence, s.recurrence.bytes,
                            (kept[i] - 1) * s.recurrence.bytes);
            } else {
                throw std::logic_error("A Mistral 5 round keeps its first token");
            }
        }
        s.proposed.clear();
    }
}

void Executor::snapshot(std::uint32_t slot, Snapshot& at) {
    auto& s     = impl_->sequences.at(slot);
    at.position = s.position;
    impl_->copy(s.recurrence, s.checkpoint);
}

void Executor::restore(std::uint32_t slot, const Snapshot& at) {
    auto& s = impl_->sequences.at(slot);
    impl_->copy(s.checkpoint, s.recurrence);
    s.position = at.position;
}

std::uint64_t Executor::image_bytes(std::uint32_t at) const {
    return impl_->recurrent_bytes() + impl_->position_bytes() * at;
}

Snapshot Executor::save_image(std::uint32_t slot, const Snapshot* at,
                              std::span<std::byte* const> pages, std::size_t page_bytes,
                              std::size_t first) {
    if (first) { throw std::logic_error("A Mistral 5 image starts at its recurrent state"); }
    auto& s = impl_->sequences.at(slot);
    auto n  = at ? at->position : s.position;
    impl_->image(s, n, at != nullptr, pages, page_bytes, false);
    return {n};
}

void Executor::load_image(std::uint32_t slot, const Snapshot& at, std::span<std::byte* const> pages,
                          std::size_t page_bytes) {
    auto& s = impl_->sequences.at(slot);
    impl_->image(s, at.position, false, pages, page_bytes, true);
    s.position = at.position;
}

} // namespace ninfer::models::mistral5
