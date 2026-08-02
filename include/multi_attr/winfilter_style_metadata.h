#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace multi_attr {

struct WinFilterHnswNode {
    std::uint64_t id = 0;
    std::uint64_t begin = 0;
    std::uint64_t end = 0;
};

inline bool operator==(const WinFilterHnswNode &left,
                       const WinFilterHnswNode &right) noexcept {
    return left.id == right.id && left.begin == right.begin &&
           left.end == right.end;
}

struct WinFilterStyleMetadata {
    static constexpr std::uint32_t kMagic = 0x4D574653U;
    static constexpr std::uint32_t kVersion1 = 1U;
    static constexpr std::uint32_t kVersion = 2U;

    std::uint64_t dataset_point_count = 0;
    std::uint64_t indexed_point_count = 0;
    std::uint32_t vector_dim = 0;
    std::uint32_t attr_dim = 0;
    std::uint64_t min_node_size = 0;
    std::uint32_t M = 0;
    std::uint32_t ef_construction = 0;
    std::uint32_t seed = 0;
    std::vector<std::int32_t> sorted_attr0;
    std::vector<std::uint32_t> sorted_labels;
    std::vector<WinFilterHnswNode> hnsw_nodes;

    void validate() const;
    void save(const std::string &path) const;
    static WinFilterStyleMetadata load(const std::string &path);
};

}  // namespace multi_attr
