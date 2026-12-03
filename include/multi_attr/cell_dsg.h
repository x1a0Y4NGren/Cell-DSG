#pragma once

#include "data_wrapper.h"
#include "multi_attr/attribute_store.h"
#include "multi_attr/cell_dsg_metadata.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace multi_attr {

struct CellDsgBuildOptions {
    std::uint32_t segments_per_attr = 0;
    std::size_t min_cell_size = 64;
    std::uint32_t dsg_k = 0;
    std::uint32_t ef_construction = 0;
    std::uint32_t ef_max = 0;
    float alpha = 1.0F;
    std::uint32_t seed = 2025;
};

struct CellDsgBuildStats {
    double build_time_ms = 0.0;
    std::uintmax_t index_size_bytes = 0;
    std::uint64_t total_cells = 0;
    std::size_t non_empty_cells = 0;
    std::size_t dsg_cells = 0;
    std::size_t brute_cells = 0;
    double average_cell_size = 0.0;
    std::size_t minimum_cell_size = 0;
    std::size_t maximum_cell_size = 0;
};

struct CellDsgSearchResult {
    std::vector<int> labels;
    std::size_t touched_cells = 0;
    std::size_t candidate_count = 0;
    std::size_t returned_after_filter = 0;
};

struct CellDsgInsertResult {
    std::uint64_t cell_id = 0;
    bool created_cell = false;
    bool brute_to_dsg_transition = false;
};

struct CellDsgCellOccupancy {
    std::uint64_t cell_id = 0U;
    std::size_t cell_size = 0U;
    std::string representation;
};

struct CellDsgDiagnostics {
    std::uint64_t total_cells = 0U;
    std::size_t non_empty_cells = 0U;
    std::size_t dsg_cells = 0U;
    std::size_t exact_list_cells = 0U;
    double average_cell_size = 0.0;
    std::size_t minimum_cell_size = 0U;
    std::size_t maximum_cell_size = 0U;
    double cell_size_p50 = 0.0;
    double cell_size_p90 = 0.0;
    double cell_size_p99 = 0.0;
    std::size_t brute_to_dsg_transition_count = 0U;
    std::uintmax_t index_size_bytes = 0U;
    std::size_t indexed_label_count = 0U;
    std::vector<CellDsgCellOccupancy> cell_occupancy;
};

class CellDSGIndex {
public:
    ~CellDSGIndex();
    CellDSGIndex(CellDSGIndex &&) noexcept;
    CellDSGIndex &operator=(CellDSGIndex &&) noexcept;
    CellDSGIndex(const CellDSGIndex &) = delete;
    CellDSGIndex &operator=(const CellDSGIndex &) = delete;

    static CellDsgBuildStats buildAndSave(
        const DataWrapper &data,
        const AttributeStore &attributes,
        const std::string &index_dir,
        const CellDsgBuildOptions &options);

    static CellDsgBuildStats buildSubsetAndSave(
        const DataWrapper &data,
        const AttributeStore &attributes,
        const std::string &index_dir,
        const CellDsgBuildOptions &options,
        const std::vector<unsigned> &initial_labels);

    // load() and loadDynamic() borrow `data` and `attributes`. Both objects
    // must outlive the returned index, including every search or insertion.
    static CellDSGIndex load(const DataWrapper *data,
                             const AttributeStore &attributes,
                             const std::string &index_dir,
                             std::uint32_t expected_segments_per_attr);
    static CellDSGIndex loadDynamic(
        const DataWrapper *data,
        const AttributeStore &attributes,
        const std::string &index_dir,
        std::uint32_t expected_segments_per_attr);

    void prepareRemainingLabels(
        const std::vector<unsigned> &remaining_labels);
    CellDsgInsertResult insert(const AttributeStore &attributes,
                               unsigned label);

    CellDsgSearchResult search(const AttributeStore &attributes,
                               const float *query,
                               const MultiAttributeBounds &bounds,
                               std::size_t query_k,
                               std::size_t candidate_pool_size,
                               std::size_t search_ef);

    CellDsgDiagnostics diagnostics() const;

    const CellDsgMetadata &metadata() const noexcept;
    const std::vector<int> &results() const noexcept;
    std::uint64_t totalCells() const noexcept;
    std::size_t nonEmptyCells() const noexcept;
    std::size_t lastTouchedCells() const noexcept;
    std::size_t lastCandidateCount() const noexcept;
    std::uintmax_t indexSizeBytes() const noexcept;
    std::size_t indexedLabelCount() const noexcept;
    std::size_t preparedRemainingCount() const noexcept;
    std::size_t bruteToDsgTransitionCount() const noexcept;
    bool containsLabel(unsigned label) const noexcept;

private:
    friend CellDSGIndex LoadIndex(
        const DataWrapper *data,
        const AttributeStore &attributes,
        const std::string &index_dir,
        std::uint32_t expected_segments_per_attr,
        bool dynamic_mode);
    struct Impl;
    CellDSGIndex();
    std::unique_ptr<Impl> impl_;
};

}  // namespace multi_attr
