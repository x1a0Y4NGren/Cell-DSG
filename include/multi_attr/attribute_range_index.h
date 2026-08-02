#pragma once

#include "multi_attr/attribute_store.h"

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace multi_attr {

struct IndexedFilterResult {
    std::vector<unsigned> labels;
    std::size_t primary_candidate_count = 0;
    std::size_t final_candidate_count = 0;
    std::uint32_t primary_dimension = 0;
};

class AttributeRangeIndex {
public:
    explicit AttributeRangeIndex(const AttributeStore &attributes);

    IndexedFilterResult filter(const AttributeStore &attributes,
                               const MultiAttributeBounds &bounds) const;

    std::size_t pointCount() const noexcept { return point_count_; }
    std::uint32_t dim() const noexcept {
        return static_cast<std::uint32_t>(sorted_entries_.size());
    }

private:
    using Entry = std::pair<std::int32_t, unsigned>;

    std::vector<std::vector<Entry>> sorted_entries_;
    std::size_t point_count_ = 0;
};

}  // namespace multi_attr
