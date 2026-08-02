#include "multi_attr/online_dynamic.h"

#include <cassert>
#include <stdexcept>
#include <vector>

namespace {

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
    const auto schedule =
        multi_attr::BuildOnlineCheckpointSchedule(25000U, 5000U, 100000U);
    assert(schedule.initial_size == 25000U);
    assert(schedule.batch_size == 5000U);
    assert(schedule.final_size == 100000U);
    assert(schedule.checkpoints.size() == 15U);
    assert(schedule.checkpoints.front().batch_index == 1U);
    assert(schedule.checkpoints.front().current_size == 30000U);
    assert(schedule.checkpoints.back().batch_index == 15U);
    assert(schedule.checkpoints.back().current_size == 100000U);

    const auto p3 = multi_attr::RebuildBatchIndices(schedule, 3U);
    const auto p5 = multi_attr::RebuildBatchIndices(schedule, 5U);
    assert((p3 == std::vector<std::size_t>{3U, 6U, 9U, 12U, 15U}));
    assert((p5 == std::vector<std::size_t>{5U, 10U, 15U}));
    assert(multi_attr::ShouldRebuildAfterBatch(15U, 1U));
    assert(multi_attr::ShouldRebuildAfterBatch(6U, 3U));
    assert(!multi_attr::ShouldRebuildAfterBatch(5U, 3U));

    const std::vector<unsigned> remaining{8U, 3U, 7U, 4U, 9U, 2U};
    const auto batches = multi_attr::SliceInsertionBatches(remaining, 2U);
    assert(batches.size() == 3U);
    assert((batches[0] == std::vector<unsigned>{8U, 3U}));
    assert((batches[1] == std::vector<unsigned>{7U, 4U}));
    assert((batches[2] == std::vector<unsigned>{9U, 2U}));

    ExpectInvalidArgument([] {
        (void)multi_attr::BuildOnlineCheckpointSchedule(0U, 1U, 2U);
    });
    ExpectInvalidArgument([] {
        (void)multi_attr::BuildOnlineCheckpointSchedule(2U, 0U, 4U);
    });
    ExpectInvalidArgument([] {
        (void)multi_attr::BuildOnlineCheckpointSchedule(4U, 2U, 4U);
    });
    ExpectInvalidArgument([] {
        (void)multi_attr::BuildOnlineCheckpointSchedule(4U, 4U, 10U);
    });
    ExpectInvalidArgument([] {
        (void)multi_attr::ShouldRebuildAfterBatch(1U, 0U);
    });
    ExpectInvalidArgument([&] {
        (void)multi_attr::SliceInsertionBatches(remaining, 4U);
    });

    return 0;
}
