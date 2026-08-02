#pragma once

#include "multi_attr/attribute_store.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace multi_attr {

struct BucketInterval {
    std::int32_t lower = 0;
    std::int32_t upper = 0;
    bool empty = true;

    bool operator==(const BucketInterval &other) const noexcept {
        return lower == other.lower && upper == other.upper &&
               empty == other.empty;
    }
};

struct SecondaryDimensionPartition {
    std::int32_t minimum = 0;
    std::int32_t maximum = 0;
    std::vector<BucketInterval> buckets;
};

class CellPartitionLayout {
public:
    static CellPartitionLayout build(const AttributeStore &attributes,
                                     std::uint32_t segments_per_attr);
    static CellPartitionLayout fromPersisted(
        std::uint32_t attr_dim,
        std::uint32_t segments_per_attr,
        std::vector<SecondaryDimensionPartition> dimensions);

    std::uint32_t attrDim() const noexcept;
    std::uint32_t segmentsPerAttr() const noexcept;
    std::uint64_t totalCells() const noexcept;
    const std::vector<SecondaryDimensionPartition> &dimensions() const noexcept;
    std::uint32_t bucketFor(std::uint32_t secondary_dimension,
                            std::int32_t value) const;
    std::uint64_t cellId(const AttributeStore &attributes,
                         std::size_t label) const;
    std::vector<std::uint32_t> decodeCellId(std::uint64_t cell_id) const;
    bool intersects(std::uint64_t cell_id,
                    const MultiAttributeBounds &bounds) const;

private:
    CellPartitionLayout(
        std::uint32_t attr_dim,
        std::uint32_t segments_per_attr,
        std::uint64_t total_cells,
        std::vector<SecondaryDimensionPartition> dimensions);

    std::uint32_t attr_dim_ = 0;
    std::uint32_t segments_per_attr_ = 0;
    std::uint64_t total_cells_ = 0;
    std::vector<SecondaryDimensionPartition> dimensions_;
};

std::uint64_t ComputeAttributeFingerprint(const AttributeStore &attributes);
std::size_t ComputePerCellPool(std::size_t candidate_pool_size,
                               std::size_t query_k,
                               std::size_t touched_cells);

}  // namespace multi_attr
