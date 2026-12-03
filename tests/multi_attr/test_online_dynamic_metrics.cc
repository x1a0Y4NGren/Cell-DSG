#include "multi_attr/online_dynamic.h"

#include <cassert>
#include <cmath>
#include <limits>
#include <optional>
#include <stdexcept>
#include <vector>

namespace {

bool Near(double left, double right) {
    return std::fabs(left - right) <= 1e-12;
}

template <typename Callable>
void ExpectInvalidArgument(Callable &&callable) {
    bool threw = false;
    try {
        callable();
    } catch (const std::invalid_argument &) {
        threw = true;
    }
    assert(threw);
}

}  // namespace

int main() {
    const auto singleton = multi_attr::SummarizeCounts({1U});
    assert(Near(singleton.mean, 1.0));
    assert(Near(singleton.p50, 1.0));
    assert(Near(singleton.p90, 1.0));
    assert(Near(singleton.p99, 1.0));

    const auto even = multi_attr::SummarizeCounts({1U, 2U, 3U, 4U});
    assert(Near(even.mean, 2.5));
    assert(Near(even.p50, 2.5));
    assert(Near(even.p90, 3.7));
    assert(Near(even.p99, 3.97));

    const auto skewed = multi_attr::SummarizeCounts({0U, 0U, 10U, 10U, 100U});
    assert(Near(skewed.mean, 24.0));
    assert(Near(skewed.p50, 10.0));
    assert(Near(skewed.p90, 64.0));
    assert(Near(skewed.p99, 96.4));
    ExpectInvalidArgument([] { (void)multi_attr::SummarizeCounts({}); });

    const std::vector<int> current_truth{1, 2, 3, 4};
    const std::vector<int> result{1, 3, 9};
    assert(Near(multi_attr::RecallAtKChecked(current_truth, result, 4U), 0.5));

    const auto complete =
        multi_attr::ComputeCompleteness(/*returned_count=*/3U,
                                        /*eligible_count=*/3U,
                                        /*query_k=*/10U);
    assert(complete.eligible_aware);
    assert(!complete.legacy_topk);

    const auto incomplete =
        multi_attr::ComputeCompleteness(/*returned_count=*/2U,
                                        /*eligible_count=*/3U,
                                        /*query_k=*/10U);
    assert(!incomplete.eligible_aware);
    assert(!incomplete.legacy_topk);

    const auto full =
        multi_attr::ComputeCompleteness(/*returned_count=*/10U,
                                        /*eligible_count=*/25U,
                                        /*query_k=*/10U);
    assert(full.eligible_aware);
    assert(full.legacy_topk);

    const auto freshness = multi_attr::ComputeFreshnessMetrics(
        /*current_groundtruth=*/{1, 2, 7, 8},
        /*final_results=*/{1, 7, 9, 10},
        /*last_rebuilt_labels=*/{1, 2, 3, 4},
        /*last_rebuilt_size=*/4U,
        /*current_size=*/8U,
        /*snapshot_index_recall=*/0.75,
        /*current_state_recall=*/0.50);
    assert(Near(freshness.visible_data_ratio, 0.5));
    assert(Near(freshness.freshness_loss, 0.25));
    assert(Near(freshness.current_gt_new_item_fraction, 0.5));
    assert(freshness.new_item_hit_ratio.has_value());
    assert(Near(*freshness.new_item_hit_ratio, 0.5));

    const auto no_new_truth = multi_attr::ComputeFreshnessMetrics(
        {1, 2}, {1, 2}, {1, 2, 3, 4}, 4U, 4U, 1.0, 1.0);
    assert(!no_new_truth.new_item_hit_ratio.has_value());

    const std::vector<multi_attr::OnlineScoredCandidate> snapshot{
        {4.0F, 4U}, {1.0F, 1U}, {2.0F, 2U}};
    const std::vector<multi_attr::OnlineScoredCandidate> delta{
        {0.5F, 5U}, {3.0F, 1U}, {1.5F, 3U}};
    const auto merged =
        multi_attr::MergeDeduplicateAndRerank(snapshot, delta, 4U);
    assert((merged.labels == std::vector<int>{5, 1, 3, 2}));
    assert(merged.unique_candidate_count == 5U);
    assert(Near(merged.distances[0], 0.5));
    assert(Near(merged.distances[1], 1.0));

    const auto tie = multi_attr::MergeDeduplicateAndRerank(
        {{1.0F, 8U}}, {{1.0F, 7U}}, 2U);
    assert((tie.labels == std::vector<int>{7, 8}));

    ExpectInvalidArgument([] {
        (void)multi_attr::RecallAtKChecked({1, 2}, {1}, 0U);
    });
    ExpectInvalidArgument([] {
        (void)multi_attr::ComputeCompleteness(4U, 3U, 10U);
    });
    ExpectInvalidArgument([] {
        (void)multi_attr::MergeDeduplicateAndRerank(
            {{std::numeric_limits<float>::quiet_NaN(), 1U}}, {}, 1U);
    });

    return 0;
}
