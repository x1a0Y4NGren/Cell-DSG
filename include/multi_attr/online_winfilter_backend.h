#pragma once

#include "data_wrapper.h"
#include "multi_attr/attribute_store.h"
#include "multi_attr/online_dynamic_backend.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace multi_attr {

struct OnlineWinFilterOptions {
    std::size_t rebuild_period = 1U;
    std::size_t min_node_size = 64U;
    std::size_t hnsw_m = 16U;
    std::size_t hnsw_ef_construction = 200U;
    std::uint32_t seed = 2025U;
    std::string scratch_directory;
};

struct OnlineWinFilterMaintenanceResult {
    std::size_t inserted_count = 0U;
    bool rebuilt = false;
    std::size_t delta_appended_count = 0U;
    double delta_append_time_ms = 0.0;
    double rebuild_time_ms = 0.0;
    double total_maintenance_time_ms = 0.0;
    std::uintmax_t rebuilt_index_size_bytes = 0U;
};

struct OnlineWinFilterSearchPair {
    OnlineBackendSearchResult stale;
    OnlineBackendSearchResult delta;
    double stale_query_time_ms = 0.0;
    double delta_query_time_ms = 0.0;
    double delta_scan_time_ms = 0.0;
    std::size_t delta_scanned_labels = 0U;
};

class OnlineWinFilterBackend {
public:
    ~OnlineWinFilterBackend();
    OnlineWinFilterBackend(OnlineWinFilterBackend &&) noexcept;
    OnlineWinFilterBackend &operator=(OnlineWinFilterBackend &&) noexcept;
    OnlineWinFilterBackend(const OnlineWinFilterBackend &) = delete;
    OnlineWinFilterBackend &operator=(const OnlineWinFilterBackend &) = delete;

    static OnlineWinFilterBackend Build(
        DataWrapper *data,
        const AttributeStore &attributes,
        const std::vector<unsigned> &initial_labels,
        const OnlineWinFilterOptions &options);

    OnlineWinFilterMaintenanceResult appendBatch(
        const std::vector<unsigned> &labels,
        std::size_t batch_index);

    OnlineWinFilterSearchPair search(
        const float *query,
        const MultiAttributeBounds &bounds,
        const OnlineSearchParameters &parameters);

    std::size_t snapshotLabelCount() const noexcept;
    std::size_t deltaLabelCount() const noexcept;
    std::size_t activeLabelCount() const noexcept;
    std::size_t rebuildCount() const noexcept;
    double initialBuildTimeMs() const noexcept;
    std::uintmax_t initialIndexSizeBytes() const noexcept;
    std::uintmax_t currentIndexSizeBytes() const noexcept;
    const std::vector<unsigned> &snapshotLabels() const noexcept;

private:
    struct Impl;
    OnlineWinFilterBackend();
    std::unique_ptr<Impl> impl_;
};

}  // namespace multi_attr
