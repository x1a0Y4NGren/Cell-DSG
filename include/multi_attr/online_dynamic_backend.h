#pragma once

#include "data_wrapper.h"
#include "multi_attr/attribute_store.h"
#include "multi_attr/cell_dsg.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace multi_attr {

using OnlineBackendDiagnostics = CellDsgDiagnostics;

enum class OnlineBackendKind {
    CellDsg,
    HnswPostFilter,
    PrimaryDsg,
};

struct OnlineBackendOptions {
    OnlineBackendKind kind = OnlineBackendKind::CellDsg;
    std::size_t final_capacity = 0U;
    std::uint32_t seed = 2025U;
    std::size_t hnsw_m = 16U;
    std::size_t hnsw_ef_construction = 200U;
    std::uint32_t dsg_k = 16U;
    std::uint32_t dsg_ef_construction = 200U;
    std::uint32_t dsg_ef_max = 500U;
    float dsg_alpha = 1.2F;
    std::uint32_t segments_per_attr = 4U;
    std::size_t min_cell_size = 64U;
    std::string scratch_directory;
};

struct OnlineSearchParameters {
    std::size_t query_k = 0U;
    std::size_t candidate_pool_size = 0U;
    std::size_t search_ef = 0U;
};

struct OnlineBackendSearchResult {
    std::vector<int> labels;
    std::size_t candidate_count = 0U;
    std::size_t returned_after_filter = 0U;
    std::size_t touched_cells = 0U;
    std::size_t touched_nodes = 0U;
};

struct OnlineMaintenanceResult {
    std::size_t inserted_count = 0U;
    double maintenance_time_ms = 0.0;
    std::size_t brute_to_dsg_transitions = 0U;
};

class OnlineDynamicBackend {
public:
    virtual ~OnlineDynamicBackend() = default;

    virtual OnlineMaintenanceResult insertBatch(
        const std::vector<unsigned> &labels) = 0;
    virtual OnlineBackendSearchResult search(
        const float *query,
        const MultiAttributeBounds &bounds,
        const OnlineSearchParameters &parameters) = 0;
    virtual std::size_t indexedLabelCount() const noexcept = 0;
    virtual double initialBuildTimeMs() const noexcept = 0;
    virtual std::uintmax_t initialIndexSizeBytes() const noexcept = 0;
    virtual std::optional<OnlineBackendDiagnostics> diagnostics() const = 0;
};

std::unique_ptr<OnlineDynamicBackend> BuildOnlineDynamicBackend(
    DataWrapper *data,
    const AttributeStore &attributes,
    const std::vector<unsigned> &initial_labels,
    const std::vector<unsigned> &remaining_labels,
    const OnlineBackendOptions &options);

}  // namespace multi_attr
