#include "multi_attr/online_dynamic.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace multi_attr {
namespace {

void ValidateRecall(double value, const char *name) {
    if (!std::isfinite(value) || value < 0.0 || value > 1.0) {
        throw std::invalid_argument(std::string(name) + " must be in [0,1]");
    }
}

bool IsFiniteFloat(float value) {
    std::uint32_t bits = 0U;
    static_assert(sizeof(bits) == sizeof(value), "unexpected float width");
    std::memcpy(&bits, &value, sizeof(bits));
    return (bits & 0x7F800000U) != 0x7F800000U;
}

std::unordered_set<int> UniqueLabels(const std::vector<int> &labels,
                                     const char *name) {
    std::unordered_set<int> unique;
    unique.reserve(labels.size());
    for (const auto label : labels) {
        if (label < 0 || !unique.insert(label).second) {
            throw std::invalid_argument(std::string(name) +
                                        " contains an invalid or duplicate label");
        }
    }
    return unique;
}

}  // namespace

DistributionSummary SummarizeCounts(std::vector<std::size_t> values) {
    if (values.empty()) {
        throw std::invalid_argument("cannot summarize an empty count distribution");
    }
    std::sort(values.begin(), values.end());
    double sum = 0.0;
    for (const auto value : values) {
        sum += static_cast<double>(value);
    }
    const auto quantile = [&values](double probability) {
        const double position =
            static_cast<double>(values.size() - 1U) * probability;
        const auto lower = static_cast<std::size_t>(std::floor(position));
        const auto upper = static_cast<std::size_t>(std::ceil(position));
        const double fraction = position - static_cast<double>(lower);
        return static_cast<double>(values[lower]) * (1.0 - fraction) +
               static_cast<double>(values[upper]) * fraction;
    };
    return {sum / static_cast<double>(values.size()), quantile(0.50),
            quantile(0.90), quantile(0.99)};
}

OnlineCheckpointSchedule BuildOnlineCheckpointSchedule(
    std::size_t initial_size,
    std::size_t batch_size,
    std::size_t final_size) {
    if (initial_size == 0U || batch_size == 0U || final_size <= initial_size) {
        throw std::invalid_argument(
            "online schedule requires 0 < initial < final and a positive batch");
    }
    const auto remaining = final_size - initial_size;
    if (remaining % batch_size != 0U) {
        throw std::invalid_argument(
            "online schedule remainder must be divisible by batch size");
    }

    OnlineCheckpointSchedule schedule;
    schedule.initial_size = initial_size;
    schedule.batch_size = batch_size;
    schedule.final_size = final_size;
    const auto batch_count = remaining / batch_size;
    schedule.checkpoints.reserve(batch_count);
    for (std::size_t batch = 1U; batch <= batch_count; ++batch) {
        schedule.checkpoints.push_back(
            {batch, initial_size + batch * batch_size});
    }
    return schedule;
}

bool ShouldRebuildAfterBatch(std::size_t batch_index,
                             std::size_t rebuild_period) {
    if (batch_index == 0U || rebuild_period == 0U) {
        throw std::invalid_argument(
            "batch index and rebuild period must be positive");
    }
    return batch_index % rebuild_period == 0U;
}

std::vector<std::size_t> RebuildBatchIndices(
    const OnlineCheckpointSchedule &schedule,
    std::size_t rebuild_period) {
    if (rebuild_period == 0U) {
        throw std::invalid_argument("rebuild period must be positive");
    }
    std::vector<std::size_t> result;
    for (const auto &checkpoint : schedule.checkpoints) {
        if (ShouldRebuildAfterBatch(checkpoint.batch_index, rebuild_period)) {
            result.push_back(checkpoint.batch_index);
        }
    }
    return result;
}

std::vector<std::vector<unsigned>> SliceInsertionBatches(
    const std::vector<unsigned> &remaining_labels,
    std::size_t batch_size) {
    if (remaining_labels.empty() || batch_size == 0U ||
        remaining_labels.size() % batch_size != 0U) {
        throw std::invalid_argument(
            "remaining labels must be non-empty and divisible by batch size");
    }
    std::vector<std::vector<unsigned>> batches;
    batches.reserve(remaining_labels.size() / batch_size);
    for (std::size_t offset = 0; offset < remaining_labels.size();
         offset += batch_size) {
        batches.emplace_back(remaining_labels.begin() +
                                 static_cast<std::ptrdiff_t>(offset),
                             remaining_labels.begin() +
                                 static_cast<std::ptrdiff_t>(offset + batch_size));
    }
    return batches;
}

QueryCompleteness ComputeCompleteness(std::size_t returned_count,
                                      std::size_t eligible_count,
                                      std::size_t query_k) {
    if (query_k == 0U || returned_count > query_k ||
        returned_count > eligible_count) {
        throw std::invalid_argument("invalid completeness counts");
    }
    return {returned_count == std::min(query_k, eligible_count),
            returned_count == query_k};
}

double RecallAtKChecked(const std::vector<int> &groundtruth,
                        const std::vector<int> &results,
                        std::size_t query_k) {
    if (query_k == 0U) {
        throw std::invalid_argument("query_k must be positive");
    }
    const auto truth = UniqueLabels(groundtruth, "groundtruth");
    const auto actual = UniqueLabels(results, "results");
    const auto denominator = std::min(query_k, truth.size());
    if (denominator == 0U) {
        return actual.empty() ? 1.0 : 0.0;
    }
    std::size_t hits = 0U;
    for (const auto label : actual) {
        hits += truth.count(label);
    }
    return static_cast<double>(hits) / static_cast<double>(denominator);
}

FreshnessMetrics ComputeFreshnessMetrics(
    const std::vector<int> &current_groundtruth,
    const std::vector<int> &final_results,
    const std::vector<int> &last_rebuilt_labels,
    std::size_t last_rebuilt_size,
    std::size_t current_size,
    double snapshot_index_recall,
    double current_state_recall) {
    if (current_size == 0U || last_rebuilt_size > current_size) {
        throw std::invalid_argument("invalid snapshot/current sizes");
    }
    ValidateRecall(snapshot_index_recall, "snapshot_index_recall");
    ValidateRecall(current_state_recall, "current_state_recall");
    const auto truth = UniqueLabels(current_groundtruth, "current groundtruth");
    const auto results = UniqueLabels(final_results, "final results");
    const auto snapshot = UniqueLabels(last_rebuilt_labels, "snapshot labels");
    if (snapshot.size() != last_rebuilt_size) {
        throw std::invalid_argument(
            "snapshot label membership does not match last rebuilt size");
    }

    std::size_t new_truth_count = 0U;
    std::size_t new_truth_hits = 0U;
    for (const auto label : truth) {
        if (snapshot.count(label) == 0U) {
            ++new_truth_count;
            new_truth_hits += results.count(label);
        }
    }

    FreshnessMetrics metrics;
    metrics.visible_data_ratio =
        static_cast<double>(last_rebuilt_size) /
        static_cast<double>(current_size);
    metrics.freshness_loss = snapshot_index_recall - current_state_recall;
    metrics.current_gt_new_item_fraction =
        truth.empty() ? 0.0
                      : static_cast<double>(new_truth_count) /
                            static_cast<double>(truth.size());
    if (new_truth_count != 0U) {
        metrics.new_item_hit_ratio =
            static_cast<double>(new_truth_hits) /
            static_cast<double>(new_truth_count);
    }
    return metrics;
}

OnlineRankedResult MergeDeduplicateAndRerank(
    const std::vector<OnlineScoredCandidate> &snapshot_candidates,
    const std::vector<OnlineScoredCandidate> &delta_candidates,
    std::size_t topk) {
    if (topk == 0U) {
        throw std::invalid_argument("topk must be positive");
    }
    std::unordered_map<unsigned, float> best;
    best.reserve(snapshot_candidates.size() + delta_candidates.size());
    const auto consume = [&best](const OnlineScoredCandidate &candidate) {
        if (!IsFiniteFloat(candidate.distance) || candidate.distance < 0.0F ||
            candidate.label >
                static_cast<unsigned>(std::numeric_limits<int>::max())) {
            throw std::invalid_argument("candidate is invalid");
        }
        const auto found = best.find(candidate.label);
        if (found == best.end() || candidate.distance < found->second) {
            best[candidate.label] = candidate.distance;
        }
    };
    for (const auto &candidate : snapshot_candidates) {
        consume(candidate);
    }
    for (const auto &candidate : delta_candidates) {
        consume(candidate);
    }

    std::vector<std::pair<float, unsigned>> ranked;
    ranked.reserve(best.size());
    for (const auto &entry : best) {
        ranked.emplace_back(entry.second, entry.first);
    }
    std::sort(ranked.begin(), ranked.end(),
              [](const auto &left, const auto &right) {
                  if (left.first != right.first) {
                      return left.first < right.first;
                  }
                  return left.second < right.second;
              });

    OnlineRankedResult result;
    result.unique_candidate_count = ranked.size();
    const auto count = std::min(topk, ranked.size());
    result.labels.reserve(count);
    result.distances.reserve(count);
    for (std::size_t index = 0; index < count; ++index) {
        result.distances.push_back(ranked[index].first);
        result.labels.push_back(static_cast<int>(ranked[index].second));
    }
    return result;
}

}  // namespace multi_attr
