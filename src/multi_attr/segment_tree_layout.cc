#include "multi_attr/segment_tree_layout.h"

#include <algorithm>
#include <stdexcept>

namespace multi_attr {
namespace {

void Cover(std::uint64_t id, std::size_t node_begin,
           std::size_t node_end, std::size_t query_begin,
           std::size_t query_end, std::vector<SegmentTreeNode> &output) {
    if (query_end <= node_begin || node_end <= query_begin) {
        return;
    }
    if (query_begin <= node_begin && node_end <= query_end) {
        output.push_back({id, node_begin, node_end});
        return;
    }
    if (node_end - node_begin <= 1) {
        return;
    }
    const std::size_t middle =
        node_begin + (node_end - node_begin) / 2;
    Cover(id * 2, node_begin, middle, query_begin, query_end, output);
    Cover(id * 2 + 1, middle, node_end, query_begin, query_end, output);
}

void CollectLarge(std::uint64_t id, std::size_t begin, std::size_t end,
                  std::size_t min_node_size,
                  std::vector<SegmentTreeNode> &output) {
    if (end - begin < min_node_size) {
        return;
    }
    output.push_back({id, begin, end});
    if (end - begin <= 1) {
        return;
    }
    const std::size_t middle = begin + (end - begin) / 2;
    CollectLarge(id * 2, begin, middle, min_node_size, output);
    CollectLarge(id * 2 + 1, middle, end, min_node_size, output);
}

}  // namespace

SegmentTreeLayout::SegmentTreeLayout(std::size_t leaf_count)
    : leaf_count_(leaf_count) {
    if (leaf_count == 0) {
        throw std::invalid_argument("leaf_count must be positive");
    }
}

std::vector<SegmentTreeNode> SegmentTreeLayout::canonicalCover(
    std::size_t begin, std::size_t end) const {
    if (begin > end) {
        throw std::invalid_argument("range begin must not exceed end");
    }
    if (end > leaf_count_) {
        throw std::invalid_argument("range end exceeds leaf_count");
    }
    std::vector<SegmentTreeNode> output;
    if (begin != end) {
        Cover(1, 0, leaf_count_, begin, end, output);
    }
    return output;
}

std::vector<SegmentTreeNode> SegmentTreeLayout::nodesAtLeast(
    std::size_t min_node_size) const {
    if (min_node_size == 0) {
        throw std::invalid_argument("min_node_size must be positive");
    }
    std::vector<SegmentTreeNode> output;
    CollectLarge(1, 0, leaf_count_, min_node_size, output);
    return output;
}

std::size_t ComputePerNodePool(std::size_t candidate_pool_size,
                               std::size_t query_k,
                               std::size_t touched_nodes) {
    if (candidate_pool_size < query_k) {
        throw std::invalid_argument(
            "candidate_pool_size must be at least query_k");
    }
    if (touched_nodes == 0) {
        throw std::invalid_argument("touched_nodes must be positive");
    }
    const std::size_t divided = candidate_pool_size / touched_nodes;
    const std::size_t remainder = candidate_pool_size % touched_nodes;
    return std::max(query_k, divided + (remainder == 0 ? 0U : 1U));
}

}  // namespace multi_attr
