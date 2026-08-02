#include "multi_attr/segment_tree_layout.h"

#include <cassert>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

template <typename Callable>
void ExpectInvalidArgumentContaining(Callable &&callable,
                                     const std::string &needle) {
    bool threw = false;
    try {
        callable();
    } catch (const std::invalid_argument &error) {
        threw = true;
        assert(std::string(error.what()).find(needle) != std::string::npos);
    }
    assert(threw);
}

}  // namespace

int main() {
    const multi_attr::SegmentTreeLayout layout(8);
    assert(layout.leafCount() == 8);
    assert((layout.canonicalCover(0, 8) ==
            std::vector<multi_attr::SegmentTreeNode>{{1, 0, 8}}));
    assert((layout.canonicalCover(1, 7) ==
            std::vector<multi_attr::SegmentTreeNode>{
                {9, 1, 2}, {5, 2, 4}, {6, 4, 6}, {14, 6, 7}}));
    assert(layout.canonicalCover(3, 3).empty());

    const auto large = layout.nodesAtLeast(4);
    assert((large == std::vector<multi_attr::SegmentTreeNode>{
                         {1, 0, 8}, {2, 0, 4}, {3, 4, 8}}));

    assert(multi_attr::ComputePerNodePool(100, 10, 4) == 25);
    assert(multi_attr::ComputePerNodePool(10, 10, 4) == 10);
    assert(multi_attr::ComputePerNodePool(101, 10, 4) == 26);

    ExpectInvalidArgumentContaining(
        [] { (void)multi_attr::SegmentTreeLayout(0); }, "leaf_count");
    ExpectInvalidArgumentContaining(
        [&] { (void)layout.canonicalCover(7, 6); }, "begin");
    ExpectInvalidArgumentContaining(
        [&] { (void)layout.canonicalCover(0, 9); }, "end");
    ExpectInvalidArgumentContaining(
        [&] { (void)layout.nodesAtLeast(0); }, "min_node_size");
    ExpectInvalidArgumentContaining(
        [] { (void)multi_attr::ComputePerNodePool(9, 10, 1); },
        "candidate_pool_size");
    ExpectInvalidArgumentContaining(
        [] { (void)multi_attr::ComputePerNodePool(10, 10, 0); },
        "touched_nodes");
    return 0;
}
