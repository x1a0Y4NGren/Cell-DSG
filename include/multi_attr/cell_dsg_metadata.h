#pragma once

#include "multi_attr/attribute_store.h"
#include "multi_attr/cell_partition_layout.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace multi_attr {

enum class CellBackend : std::uint8_t { Dsg = 1, BruteForce = 2 };

struct CellRecord {
    std::uint64_t cell_id = 0;
    std::uint64_t label_offset = 0;
    std::uint64_t label_count = 0;
    CellBackend backend = CellBackend::BruteForce;
};

struct CellDsgMetadata {
    static constexpr std::uint32_t kMagic = 0x43445347U;
    static constexpr std::uint32_t kLegacyVersion = 1U;
    static constexpr std::uint32_t kVersion = 2U;

    std::uint64_t point_count = 0;
    std::uint64_t indexed_label_count = 0;
    std::uint32_t vector_dim = 0;
    std::uint32_t attr_dim = 0;
    std::uint32_t segments_per_attr = 0;
    std::uint64_t total_cells = 0;
    std::uint64_t min_cell_size = 64;
    std::uint32_t dsg_k = 0;
    std::uint32_t ef_construction = 0;
    std::uint32_t ef_max = 0;
    float alpha = 1.0F;
    std::uint32_t seed = 2025;
    std::uint64_t attr_fingerprint = 0;
    std::vector<SecondaryDimensionPartition> dimensions;
    std::vector<CellRecord> cells;

    void validate() const;
    void save(const std::string &path) const;
    static CellDsgMetadata load(const std::string &path);
    CellPartitionLayout partition() const;
};

void SaveCellLabels(const std::string &path,
                    const std::vector<std::uint32_t> &labels);
std::vector<std::uint32_t> LoadCellLabels(const std::string &path,
                                          std::size_t expected_count);
void ValidateCellAssignments(const CellDsgMetadata &metadata,
                             const std::vector<std::uint32_t> &labels,
                             const AttributeStore &attributes);

}  // namespace multi_attr
