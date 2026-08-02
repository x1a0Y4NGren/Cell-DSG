#include "multi_attr/attribute_range_index.h"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace multi_attr {
namespace {

using Entry = std::pair<std::int32_t, unsigned>;

std::pair<std::vector<Entry>::const_iterator,
          std::vector<Entry>::const_iterator>
RangeSlice(const std::vector<Entry> &entries, const AttributeBound &bound) {
    const Entry lower_key{bound.first, 0U};
    const Entry upper_key{bound.second,
                          std::numeric_limits<unsigned>::max()};
    return {std::lower_bound(entries.begin(), entries.end(), lower_key),
            std::upper_bound(entries.begin(), entries.end(), upper_key)};
}

}  // namespace

AttributeRangeIndex::AttributeRangeIndex(const AttributeStore &attributes)
    : sorted_entries_(attributes.dim()), point_count_(attributes.size()) {
    for (std::uint32_t dimension = 0; dimension < attributes.dim();
         ++dimension) {
        auto &entries = sorted_entries_[dimension];
        entries.reserve(attributes.size());
        for (std::size_t label = 0; label < attributes.size(); ++label) {
            if (label > std::numeric_limits<unsigned>::max()) {
                throw std::overflow_error(
                    "attribute label does not fit unsigned");
            }
            entries.emplace_back(attributes.get(label, dimension),
                                 static_cast<unsigned>(label));
        }
        std::sort(entries.begin(), entries.end());
    }
}

IndexedFilterResult AttributeRangeIndex::filter(
    const AttributeStore &attributes,
    const MultiAttributeBounds &bounds) const {
    if (attributes.size() != point_count_ || attributes.dim() != dim() ||
        bounds.size() != dim()) {
        throw std::invalid_argument(
            "attribute or bounds dimension does not match range index");
    }
    for (const auto &bound : bounds) {
        if (bound.first > bound.second) {
            throw std::invalid_argument(
                "attribute bound lower endpoint exceeds upper endpoint");
        }
    }

    IndexedFilterResult result;
    std::size_t smallest_count = std::numeric_limits<std::size_t>::max();
    for (std::uint32_t dimension = 0; dimension < dim(); ++dimension) {
        const auto [first, last] =
            RangeSlice(sorted_entries_[dimension], bounds[dimension]);
        const auto count = static_cast<std::size_t>(last - first);
        if (count < smallest_count) {
            smallest_count = count;
            result.primary_dimension = dimension;
        }
    }

    result.primary_candidate_count = smallest_count;
    const auto [first, last] =
        RangeSlice(sorted_entries_[result.primary_dimension],
                   bounds[result.primary_dimension]);
    result.labels.reserve(smallest_count);
    for (auto iterator = first; iterator != last; ++iterator) {
        const unsigned label = iterator->second;
        if (attributes.satisfies(label, bounds)) {
            result.labels.push_back(label);
        }
    }
    result.final_candidate_count = result.labels.size();
    return result;
}

}  // namespace multi_attr
