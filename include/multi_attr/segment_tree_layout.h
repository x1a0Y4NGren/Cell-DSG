#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace multi_attr {

struct SegmentTreeNode {
    std::uint64_t id = 0;
    std::size_t begin = 0;
    std::size_t end = 0;

    std::size_t size() const noexcept { return end - begin; }
};

inline bool operator==(const SegmentTreeNode &left,
                       const SegmentTreeNode &right) noexcept {
    return left.id == right.id && left.begin == right.begin &&
           left.end == right.end;
}

class SegmentTreeLayout {
public:
    explicit SegmentTreeLayout(std::size_t leaf_count);

    std::size_t leafCount() const noexcept { return leaf_count_; }
    std::vector<SegmentTreeNode> canonicalCover(std::size_t begin,
                                                std::size_t end) const;
    std::vector<SegmentTreeNode> nodesAtLeast(
        std::size_t min_node_size) const;

private:
    std::size_t leaf_count_ = 0;
};

std::size_t ComputePerNodePool(std::size_t candidate_pool_size,
                               std::size_t query_k,
                               std::size_t touched_nodes);

}  // namespace multi_attr
