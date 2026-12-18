#pragma once

#include "core/weight.h"
#include "models/mistral5/weights.h"
#include "models/expert_banks.h"
#include "models/expert_parallel.h"
#include "models/qwen3_5/model.h"
#include "models/qwen3_5/frontend/resources.h"
#include "ninfer/model_enums.h"

#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace ninfer::models::mistral5 {

struct Model {
    artifact::MaterializedArtifact backing;
    qwen3_5::FrontendResources frontend;
    qwen3_5::InstanceInfo identity;
    ExpertResidency placement{};
    std::vector<std::filesystem::path> files;
    Weight embedding{}, readout{}, norm{};
    Matrix head{};
    Matrix head_peer{};  // TP: the logits head rows [head_split, vocab) on rank 1
    int head_split = 0;  // rows of head on rank 0 when head_peer is bound; 0 otherwise
    bool coded = false; // some matrix is (Matrix::coded)
    // Values of the largest coded matrix but the head, which a wide call decodes whole.
    std::int64_t coded_values = 0;

    struct Vision {
        struct Block {
            Matrix q{}, k{}, v{}, out{}, gate{}, up{}, down{};
            Weight attention_norm{}, ffn_norm{};
        };

        Matrix patch{}, merge{}, input{}, output{};
        Weight pre{}, norm{};
        Block blocks[30]{};
        // --vision-residency overlay: the blocks' matrices stay in pinned host memory and pass
        // through two device slots as the tower runs; their norms and the other matrices stay on
        // the device.
        bool streamed = false;
    };

    std::optional<Vision> vision;

    struct Drafter {
        Layer layer;
        Weight norm_e{}, norm_h{}, norm{};
        Matrix linear{};
        // The artifact's draft head (proposal/head, every vocabulary row); without it the drafts
        // take the target's head.
        std::optional<ninfer::Weight> head;
    };

    std::optional<Drafter> mtp;
    std::vector<Layer> layers;
    std::vector<ExpertBanks> banks;
    int recurrent = 0, attention = 0, routed = 0;
    // Expert parallelism (--tensor-parallel): owners[layer][rank] = ascending expert ids that rank
    // holds of MoE block `layer` (blocks in order). Empty without expert parallelism.
    ExpertOwners expert_owners;
    // One rank's piece of a MoE block's routed expert banks (device pointers): the rows of the
    // expert ids that rank holds, in that order (w1: width rows of latent per expert; w2: latent
    // rows of width per expert).
    struct ExpertShare {
        Weight w1{}, w2{};
        std::uint32_t experts = 0;
    };
    std::vector<std::vector<ExpertShare>> expert_shares;

    [[nodiscard]] bool expert_parallel() const noexcept { return !expert_owners.empty(); }
    [[nodiscard]] std::span<const std::uint32_t> experts_held(std::size_t block,
                                                              std::size_t rank) const {
        return expert_owners.at(block).at(rank);
    }

    const auto& resources() const { return frontend; }

    const auto& info() const { return identity; }

    const auto& storage_stats() const { return backing.stats(); }

    ExpertResidency expert_residency() const { return placement; }
};

bool is_mistral5(const artifact::Reader& reader);

// Expert parallelism's split when --tensor-split gives none (models::default_expert_split):
// rank 0 also holds every parameter that is not a routed expert.
[[nodiscard]] std::vector<double> default_expert_split(const artifact::Reader& reader,
                                                       std::span<const std::uint64_t> free_bytes,
                                                       std::span<const double> speed);

std::unique_ptr<Model> load(const artifact::Reader& reader, const std::filesystem::path& path,
                            ExpertResidency placement, std::optional<std::uint64_t> host_bytes,
                            bool mtp, bool draft_head, bool vision, bool stream_vision,
                            bool host_embedding, DeviceContext& device,
                            const StartupObserver* observer, ExpertOwners owners = {});

} // namespace ninfer::models::mistral5
