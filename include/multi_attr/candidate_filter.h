#pragma once

#include "multi_attr/attribute_store.h"

#include <cstddef>
#include <utility>
#include <vector>

namespace multi_attr {

using ScoredCandidate = std::pair<float, unsigned>;

struct FilteredCandidateResult {
    std::vector<int> labels;
    std::size_t matched_candidate_count = 0;
};

FilteredCandidateResult FilterAndRankCandidates(
    const AttributeStore &attributes,
    const MultiAttributeBounds &bounds,
    const std::vector<ScoredCandidate> &candidates,
    std::size_t topk);

}  // namespace multi_attr
