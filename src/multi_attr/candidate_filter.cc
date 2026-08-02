#include "multi_attr/candidate_filter.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace multi_attr {
namespace {

bool IsFiniteDistance(float value) {
    static_assert(sizeof(float) == sizeof(std::uint32_t));
    static_assert(std::numeric_limits<float>::is_iec559);
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    constexpr std::uint32_t kExponentMask = 0x7f800000U;
    return (bits & kExponentMask) != kExponentMask;
}

}  // namespace

FilteredCandidateResult FilterAndRankCandidates(
    const AttributeStore &attributes,
    const MultiAttributeBounds &bounds,
    const std::vector<ScoredCandidate> &candidates,
    std::size_t topk) {
    if (topk == 0) {
        throw std::invalid_argument("topk must be positive");
    }
    if (bounds.size() != attributes.dim()) {
        throw std::invalid_argument("candidate-filter bound dimension mismatch");
    }
    for (const auto &[lower, upper] : bounds) {
        if (lower > upper) {
            throw std::invalid_argument(
                "candidate-filter lower bound exceeds upper bound");
        }
    }

    std::unordered_map<unsigned, float> best;
    best.reserve(candidates.size());
    for (const auto &[distance, label] : candidates) {
        if (label >= attributes.size()) {
            throw std::out_of_range("candidate label is outside AttributeStore");
        }
        if (!IsFiniteDistance(distance)) {
            throw std::invalid_argument("candidate distance must be finite");
        }
        const auto inserted = best.emplace(label, distance);
        if (!inserted.second && distance < inserted.first->second) {
            inserted.first->second = distance;
        }
    }

    std::vector<ScoredCandidate> matched;
    matched.reserve(best.size());
    for (const auto &[label, distance] : best) {
        if (attributes.satisfies(label, bounds)) {
            matched.emplace_back(distance, label);
        }
    }
    std::sort(matched.begin(), matched.end(),
              [](const auto &left, const auto &right) {
                  return left.first < right.first ||
                         (left.first == right.first &&
                          left.second < right.second);
              });

    FilteredCandidateResult result;
    result.matched_candidate_count = matched.size();
    const auto count = std::min(topk, matched.size());
    result.labels.reserve(count);
    for (std::size_t index = 0; index < count; ++index) {
        result.labels.push_back(static_cast<int>(matched[index].second));
    }
    return result;
}

}  // namespace multi_attr
