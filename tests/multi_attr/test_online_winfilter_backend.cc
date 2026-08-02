#include "multi_attr/online_winfilter_backend.h"

#include <cassert>
#include <filesystem>
#include <limits>
#include <vector>

namespace {

DataWrapper BuildData() {
    DataWrapper data(1, 3, "toy", 12);
    data.data_dim = 2U;
    data.nodes.resize(12U, 2U);
    for (std::size_t label = 0U; label < 12U; ++label) {
        const float value[2]{static_cast<float>(label), 0.0F};
        data.nodes.assign_row(label, value);
    }
    return data;
}

}  // namespace

int main() {
    auto data = BuildData();
    const auto attributes =
        multi_attr::AttributeStore::GenerateSynthetic(12U, 3U, 2025U, 11);
    const std::vector<unsigned> initial{0U, 1U, 2U};
    const auto root = std::filesystem::temp_directory_path() /
                      "phase61_online_winfilter_test";
    std::filesystem::remove_all(root);

    multi_attr::OnlineWinFilterOptions options;
    options.rebuild_period = 3U;
    options.min_node_size = 2U;
    options.hnsw_m = 4U;
    options.hnsw_ef_construction = 16U;
    options.seed = 2025U;
    options.scratch_directory = root.string();
    auto backend = multi_attr::OnlineWinFilterBackend::Build(
        &data, attributes, initial, options);
    assert(backend.snapshotLabelCount() == 3U);
    assert(backend.deltaLabelCount() == 0U);
    assert(backend.rebuildCount() == 1U);

    const multi_attr::MultiAttributeBounds broad{
        {0, 11},
        {std::numeric_limits<std::int32_t>::min(),
         std::numeric_limits<std::int32_t>::max()},
        {std::numeric_limits<std::int32_t>::min(),
         std::numeric_limits<std::int32_t>::max()}};
    const float query[2]{5.0F, 0.0F};
    const multi_attr::OnlineSearchParameters search{/*query_k=*/2U,
                                                    /*pool=*/8U,
                                                    /*ef=*/16U};

    auto first = backend.appendBatch({3U, 4U, 5U}, 1U);
    assert(!first.rebuilt);
    assert(first.delta_appended_count == 3U);
    assert(backend.snapshotLabelCount() == 3U);
    assert(backend.deltaLabelCount() == 3U);
    const auto stale_and_delta = backend.search(query, broad, search);
    assert(!stale_and_delta.stale.labels.empty());
    for (const auto label : stale_and_delta.stale.labels) assert(label < 3);
    assert(stale_and_delta.delta.labels.front() == 5);
    assert(stale_and_delta.delta_scanned_labels == 3U);
    assert(stale_and_delta.delta_scan_time_ms > 0.0);

    auto second = backend.appendBatch({6U, 7U, 8U}, 2U);
    assert(!second.rebuilt);
    auto third = backend.appendBatch({9U, 10U, 11U}, 3U);
    assert(third.rebuilt);
    assert(third.rebuild_time_ms > 0.0);
    assert(backend.snapshotLabelCount() == 12U);
    assert(backend.deltaLabelCount() == 0U);
    assert(backend.rebuildCount() == 2U);

    const auto fresh = backend.search(query, broad, search);
    assert(fresh.delta_scanned_labels == 0U);
    assert(fresh.stale.labels == fresh.delta.labels);

    std::filesystem::remove_all(root);
    return 0;
}
