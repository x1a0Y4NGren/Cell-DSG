#include "multi_attr/cell_partition_layout.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace multi_attr {
namespace {

std::uint64_t ComputeTotalCells(std::uint32_t attr_dim,
                                std::uint32_t segments_per_attr) {
    if (attr_dim < 2) {
        throw std::invalid_argument("cell partition attr_dim must be at least 2");
    }
    if (segments_per_attr == 0) {
        throw std::invalid_argument("cell partition segments must be positive");
    }
    if (segments_per_attr == 1) {
        return 1;
    }

    std::uint64_t total_cells = 1;
    for (std::uint32_t dimension = 1; dimension < attr_dim; ++dimension) {
        if (total_cells > std::numeric_limits<std::uint64_t>::max() /
                              segments_per_attr) {
            throw std::invalid_argument("cell partition total_cells overflow");
        }
        total_cells *= segments_per_attr;
    }
    return total_cells;
}

std::uint64_t CeilDivide(std::uint64_t numerator, std::uint64_t denominator) {
    const auto quotient = numerator / denominator;
    const auto remainder = numerator % denominator;
    return quotient + static_cast<std::uint64_t>(remainder != 0);
}

std::vector<BucketInterval> BuildIntervals(std::int32_t minimum,
                                           std::int32_t maximum,
                                           std::uint32_t segments_per_attr) {
    std::vector<BucketInterval> intervals(segments_per_attr);
    if (minimum == maximum) {
        for (auto &interval : intervals) {
            interval.lower = 1;
            interval.upper = 0;
            interval.empty = true;
        }
        intervals.back() = BucketInterval{minimum, maximum, false};
        return intervals;
    }

    const auto range = static_cast<std::uint64_t>(
        static_cast<std::int64_t>(maximum) - static_cast<std::int64_t>(minimum));
    for (std::uint32_t bucket = 0; bucket < segments_per_attr; ++bucket) {
        const auto lower_offset =
            CeilDivide(range * bucket, segments_per_attr);
        const auto upper_offset =
            bucket == segments_per_attr - 1
                ? range
                : CeilDivide(range * (static_cast<std::uint64_t>(bucket) + 1U),
                             segments_per_attr) -
                      1U;
        auto &interval = intervals[bucket];
        interval.lower = static_cast<std::int32_t>(
            static_cast<std::int64_t>(minimum) +
            static_cast<std::int64_t>(lower_offset));
        interval.upper = static_cast<std::int32_t>(
            static_cast<std::int64_t>(minimum) +
            static_cast<std::int64_t>(upper_offset));
        interval.empty = interval.lower > interval.upper;
    }
    return intervals;
}

void FeedByte(std::uint64_t &fingerprint, std::uint8_t byte) {
    constexpr std::uint64_t kFnvPrime = 1099511628211ULL;
    fingerprint ^= byte;
    fingerprint *= kFnvPrime;
}

void FeedUint32LittleEndian(std::uint64_t &fingerprint, std::uint32_t value) {
    for (std::uint32_t byte = 0; byte < 4; ++byte) {
        FeedByte(fingerprint,
                 static_cast<std::uint8_t>((value >> (byte * 8U)) & 0xffU));
    }
}

void FeedUint64LittleEndian(std::uint64_t &fingerprint, std::uint64_t value) {
    for (std::uint32_t byte = 0; byte < 8; ++byte) {
        FeedByte(fingerprint,
                 static_cast<std::uint8_t>((value >> (byte * 8U)) & 0xffU));
    }
}

}  // namespace

CellPartitionLayout::CellPartitionLayout(
    std::uint32_t attr_dim,
    std::uint32_t segments_per_attr,
    std::uint64_t total_cells,
    std::vector<SecondaryDimensionPartition> dimensions)
    : attr_dim_(attr_dim),
      segments_per_attr_(segments_per_attr),
      total_cells_(total_cells),
      dimensions_(std::move(dimensions)) {}

CellPartitionLayout CellPartitionLayout::build(
    const AttributeStore &attributes,
    std::uint32_t segments_per_attr) {
    const auto total_cells = ComputeTotalCells(attributes.dim(), segments_per_attr);
    std::vector<SecondaryDimensionPartition> dimensions;
    dimensions.reserve(attributes.dim() - 1U);
    for (std::uint32_t dimension = 1; dimension < attributes.dim(); ++dimension) {
        auto minimum = attributes.get(0, dimension);
        auto maximum = minimum;
        for (std::size_t label = 1; label < attributes.size(); ++label) {
            const auto value = attributes.get(label, dimension);
            minimum = std::min(minimum, value);
            maximum = std::max(maximum, value);
        }
        dimensions.push_back(SecondaryDimensionPartition{
            minimum, maximum,
            BuildIntervals(minimum, maximum, segments_per_attr)});
    }
    return CellPartitionLayout(attributes.dim(), segments_per_attr, total_cells,
                               std::move(dimensions));
}

CellPartitionLayout CellPartitionLayout::fromPersisted(
    std::uint32_t attr_dim,
    std::uint32_t segments_per_attr,
    std::vector<SecondaryDimensionPartition> dimensions) {
    const auto total_cells = ComputeTotalCells(attr_dim, segments_per_attr);
    if (dimensions.size() != static_cast<std::size_t>(attr_dim - 1U)) {
        throw std::invalid_argument(
            "persisted cell partition dimension count does not match attr_dim");
    }
    for (const auto &dimension : dimensions) {
        if (dimension.minimum > dimension.maximum) {
            throw std::invalid_argument(
                "persisted cell partition dimension minimum exceeds maximum");
        }
        if (dimension.buckets.size() != segments_per_attr) {
            throw std::invalid_argument(
                "persisted cell partition bucket count does not match segments");
        }
    }

    CellPartitionLayout layout(attr_dim, segments_per_attr, total_cells,
                               std::move(dimensions));
    for (std::size_t dimension_index = 0;
         dimension_index < layout.dimensions_.size(); ++dimension_index) {
        const auto public_dimension =
            static_cast<std::uint32_t>(dimension_index + 1U);
        const auto &dimension = layout.dimensions_[dimension_index];
        const auto expected = BuildIntervals(dimension.minimum, dimension.maximum,
                                             segments_per_attr);
        for (std::uint32_t bucket = 0; bucket < segments_per_attr; ++bucket) {
            const auto &interval = dimension.buckets[bucket];
            if (interval.empty && interval.lower <= interval.upper) {
                throw std::invalid_argument(
                    "persisted cell partition has an invalid empty interval");
            }
            if (!(interval == expected[bucket])) {
                throw std::invalid_argument(
                    "persisted cell partition interval is not canonical");
            }
            if (interval.empty) {
                continue;
            }
            if (interval.lower > interval.upper ||
                interval.lower < dimension.minimum ||
                interval.upper > dimension.maximum) {
                throw std::invalid_argument(
                    "persisted cell partition interval is outside its dimension");
            }
            if (layout.bucketFor(public_dimension, interval.lower) != bucket ||
                layout.bucketFor(public_dimension, interval.upper) != bucket) {
                throw std::invalid_argument(
                    "persisted cell partition interval endpoints route incorrectly");
            }
            if (interval.lower > dimension.minimum &&
                layout.bucketFor(public_dimension,
                                 static_cast<std::int32_t>(interval.lower - 1)) ==
                    bucket) {
                throw std::invalid_argument(
                    "persisted cell partition interval omits its lower neighbor");
            }
            if (interval.upper < dimension.maximum &&
                layout.bucketFor(public_dimension,
                                 static_cast<std::int32_t>(interval.upper + 1)) ==
                    bucket) {
                throw std::invalid_argument(
                    "persisted cell partition interval omits its upper neighbor");
            }
        }
    }
    return layout;
}

std::uint32_t CellPartitionLayout::attrDim() const noexcept { return attr_dim_; }

std::uint32_t CellPartitionLayout::segmentsPerAttr() const noexcept {
    return segments_per_attr_;
}

std::uint64_t CellPartitionLayout::totalCells() const noexcept {
    return total_cells_;
}

const std::vector<SecondaryDimensionPartition> &
CellPartitionLayout::dimensions() const noexcept {
    return dimensions_;
}

std::uint32_t CellPartitionLayout::bucketFor(
    std::uint32_t secondary_dimension,
    std::int32_t value) const {
    if (secondary_dimension == 0 || secondary_dimension >= attr_dim_) {
        throw std::invalid_argument(
            "cell partition secondary dimension is out of range");
    }
    const auto &partition = dimensions_[secondary_dimension - 1U];
    if (value < partition.minimum || value > partition.maximum) {
        throw std::invalid_argument(
            "cell partition value is outside the persisted dimension range");
    }

    const std::uint64_t range = static_cast<std::uint64_t>(
        static_cast<std::int64_t>(partition.maximum) -
        static_cast<std::int64_t>(partition.minimum));
    if (range == 0) {
        return segments_per_attr_ - 1U;
    }
    const std::uint64_t offset = static_cast<std::uint64_t>(
        static_cast<std::int64_t>(value) -
        static_cast<std::int64_t>(partition.minimum));
    const std::uint64_t raw = offset * segments_per_attr_ / range;
    return static_cast<std::uint32_t>(
        std::min<std::uint64_t>(segments_per_attr_ - 1U, raw));
}

std::uint64_t CellPartitionLayout::cellId(const AttributeStore &attributes,
                                          std::size_t label) const {
    if (attributes.dim() != attr_dim_) {
        throw std::invalid_argument(
            "attribute store dimension does not match the cell partition");
    }
    std::uint64_t cell_id = 0;
    for (std::uint32_t dimension = 1; dimension < attr_dim_; ++dimension) {
        cell_id = cell_id * segments_per_attr_ +
                  bucketFor(dimension, attributes.get(label, dimension));
    }
    return cell_id;
}

std::vector<std::uint32_t> CellPartitionLayout::decodeCellId(
    std::uint64_t cell_id) const {
    if (cell_id >= total_cells_) {
        throw std::invalid_argument("cell partition cell_id is out of range");
    }
    std::vector<std::uint32_t> buckets(attr_dim_ - 1U);
    for (std::size_t dimension = buckets.size(); dimension > 0; --dimension) {
        buckets[dimension - 1U] =
            static_cast<std::uint32_t>(cell_id % segments_per_attr_);
        cell_id /= segments_per_attr_;
    }
    return buckets;
}

bool CellPartitionLayout::intersects(
    std::uint64_t cell_id,
    const MultiAttributeBounds &bounds) const {
    if (bounds.size() != attr_dim_) {
        throw std::invalid_argument(
            "cell partition query dimension does not match attr_dim");
    }
    for (const auto &bound : bounds) {
        if (bound.first > bound.second) {
            throw std::invalid_argument(
                "cell partition query lower bound exceeds upper bound");
        }
    }

    const auto buckets = decodeCellId(cell_id);
    for (std::size_t dimension = 0; dimension < dimensions_.size(); ++dimension) {
        const auto &interval = dimensions_[dimension].buckets[buckets[dimension]];
        const auto &bound = bounds[dimension + 1U];
        if (interval.empty || interval.upper < bound.first ||
            interval.lower > bound.second) {
            return false;
        }
    }
    return true;
}

std::uint64_t ComputeAttributeFingerprint(const AttributeStore &attributes) {
    constexpr std::uint64_t kFnvOffsetBasis = 14695981039346656037ULL;
    std::uint64_t fingerprint = kFnvOffsetBasis;
    FeedUint64LittleEndian(fingerprint,
                           static_cast<std::uint64_t>(attributes.size()));
    FeedUint32LittleEndian(fingerprint, attributes.dim());
    for (std::size_t label = 0; label < attributes.size(); ++label) {
        for (std::uint32_t dimension = 0; dimension < attributes.dim(); ++dimension) {
            FeedUint32LittleEndian(
                fingerprint,
                static_cast<std::uint32_t>(attributes.get(label, dimension)));
        }
    }
    return fingerprint;
}

std::size_t ComputePerCellPool(std::size_t candidate_pool_size,
                               std::size_t query_k,
                               std::size_t touched_cells) {
    if (candidate_pool_size < query_k) {
        throw std::invalid_argument(
            "candidate_pool_size must be at least query_k");
    }
    if (touched_cells == 0) {
        throw std::invalid_argument("touched_cells must be positive");
    }
    const auto quotient = candidate_pool_size / touched_cells;
    const auto remainder = candidate_pool_size % touched_cells;
    const auto fair_share = quotient + static_cast<std::size_t>(remainder != 0);
    return std::max(query_k, fair_share);
}

}  // namespace multi_attr
