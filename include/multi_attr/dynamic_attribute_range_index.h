#pragma once

#include "multi_attr/attribute_store.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace multi_attr {

struct DynamicAttributeRangeIndexPersistence {
    std::size_t dataset_point_count = 0;
    std::uint32_t attr_dim = 0;
    std::string attr_sha256;
    std::string initial_sha256;
    std::string remaining_sha256;
};

class DynamicAttributeRangeIndex {
public:
    DynamicAttributeRangeIndex();
    ~DynamicAttributeRangeIndex();
    DynamicAttributeRangeIndex(DynamicAttributeRangeIndex &&) noexcept;
    DynamicAttributeRangeIndex &operator=(
        DynamicAttributeRangeIndex &&) noexcept;
    DynamicAttributeRangeIndex(const DynamicAttributeRangeIndex &) = delete;
    DynamicAttributeRangeIndex &operator=(
        const DynamicAttributeRangeIndex &) = delete;

    void build(const AttributeStore &attributes,
               const std::vector<unsigned> &initial_labels);
    void save(const std::string &directory,
              const DynamicAttributeRangeIndexPersistence &identity) const;
    static DynamicAttributeRangeIndex load(
        const std::string &directory, const AttributeStore &attributes,
        const DynamicAttributeRangeIndexPersistence &expected_identity);
    void insert(const AttributeStore &attributes, unsigned label);
    std::size_t rangeCount(std::size_t dimension,
                           std::int32_t lower,
                           std::int32_t upper) const;
    std::vector<unsigned> rangeLabels(std::size_t dimension,
                                      std::int32_t lower,
                                      std::int32_t upper) const;
    std::vector<unsigned> indexedLabels() const;
    std::size_t indexedCount() const noexcept;
    std::size_t pointCount() const noexcept;
    std::uint32_t dim() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace multi_attr
