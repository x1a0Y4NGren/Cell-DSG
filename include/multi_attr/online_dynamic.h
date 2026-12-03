#pragma once

#include <cstddef>
#include <optional>
#include <vector>

namespace multi_attr {

struct DistributionSummary {
    double mean = 0.0;
    double p50 = 0.0;
    double p90 = 0.0;
    double p99 = 0.0;
};

DistributionSummary SummarizeCounts(std::vector<std::size_t> values);

struct OnlineCheckpoint {
    std::size_t batch_index = 0;
    std::size_t current_size = 0;
};

struct OnlineCheckpointSchedule {
    std::size_t initial_size = 0;
    std::size_t batch_size = 0;
    std::size_t final_size = 0;
    std::vector<OnlineCheckpoint> checkpoints;
};

OnlineCheckpointSchedule BuildOnlineCheckpointSchedule(
    std::size_t initial_size,
    std::size_t batch_size,
    std::size_t final_size);

bool ShouldRebuildAfterBatch(std::size_t batch_index,
                             std::size_t rebuild_period);

std::vector<std::size_t> RebuildBatchIndices(
    const OnlineCheckpointSchedule &schedule,
    std::size_t rebuild_period);

std::vector<std::vector<unsigned>> SliceInsertionBatches(
    const std::vector<unsigned> &remaining_labels,
    std::size_t batch_size);

struct QueryCompleteness {
    bool eligible_aware = false;
    bool legacy_topk = false;
};

QueryCompleteness ComputeCompleteness(std::size_t returned_count,
                                      std::size_t eligible_count,
                                      std::size_t query_k);

double RecallAtKChecked(const std::vector<int> &groundtruth,
                        const std::vector<int> &results,
                        std::size_t query_k);

struct FreshnessMetrics {
    double visible_data_ratio = 0.0;
    double freshness_loss = 0.0;
    double current_gt_new_item_fraction = 0.0;
    std::optional<double> new_item_hit_ratio;
};

FreshnessMetrics ComputeFreshnessMetrics(
    const std::vector<int> &current_groundtruth,
    const std::vector<int> &final_results,
    const std::vector<int> &last_rebuilt_labels,
    std::size_t last_rebuilt_size,
    std::size_t current_size,
    double snapshot_index_recall,
    double current_state_recall);

struct OnlineScoredCandidate {
    float distance = 0.0F;
    unsigned label = 0;
};

struct OnlineRankedResult {
    std::vector<int> labels;
    std::vector<float> distances;
    std::size_t unique_candidate_count = 0;
};

OnlineRankedResult MergeDeduplicateAndRerank(
    const std::vector<OnlineScoredCandidate> &snapshot_candidates,
    const std::vector<OnlineScoredCandidate> &delta_candidates,
    std::size_t topk);

}  // namespace multi_attr
