#include "multi_attr/online_dynamic_backend.h"

#include <cassert>
#include <filesystem>
#include <limits>
#include <string>
#include <vector>

namespace {

DataWrapper BuildData() {
    DataWrapper data(1, 3, "toy", 8);
    data.data_dim = 2U;
    data.nodes.resize(8U, 2U);
    const float values[8][2] = {
        {0.0F, 0.0F}, {1.0F, 0.0F}, {2.0F, 0.0F}, {3.0F, 0.0F},
        {4.0F, 0.0F}, {5.0F, 0.0F}, {6.0F, 0.0F}, {7.0F, 0.0F}};
    for (std::size_t row = 0U; row < 8U; ++row) {
        data.nodes.assign_row(row, values[row]);
    }
    return data;
}

multi_attr::OnlineBackendOptions Options(
    multi_attr::OnlineBackendKind kind,
    const std::filesystem::path &scratch) {
    multi_attr::OnlineBackendOptions options;
    options.kind = kind;
    options.final_capacity = 8U;
    options.seed = 2025U;
    options.hnsw_m = 4U;
    options.hnsw_ef_construction = 16U;
    options.dsg_k = 4U;
    options.dsg_ef_construction = 16U;
    options.dsg_ef_max = 32U;
    options.dsg_alpha = 1.2F;
    options.segments_per_attr = 2U;
    options.min_cell_size = 64U;
    options.scratch_directory = scratch.string();
    return options;
}

void Exercise(multi_attr::OnlineBackendKind kind,
              const std::filesystem::path &scratch) {
    auto data = BuildData();
    const auto attrs =
        multi_attr::AttributeStore::GenerateSynthetic(8U, 3U, 2025U, 7);
    const std::vector<unsigned> initial{0U, 1U, 2U, 3U};
    const std::vector<unsigned> remaining{4U, 5U, 6U, 7U};
    auto backend = multi_attr::BuildOnlineDynamicBackend(
        &data, attrs, initial, remaining, Options(kind, scratch));
    assert(backend->indexedLabelCount() == 4U);
    assert(backend->initialBuildTimeMs() > 0.0);
    const auto initial_diagnostics = backend->diagnostics();
    if (kind == multi_attr::OnlineBackendKind::CellDsg) {
        assert(initial_diagnostics.has_value());
        assert(initial_diagnostics->indexed_label_count == 4U);
        assert(initial_diagnostics->cell_occupancy.size() ==
               initial_diagnostics->total_cells);
    } else {
        assert(!initial_diagnostics.has_value());
    }

    const float query[2]{7.0F, 0.0F};
    const multi_attr::MultiAttributeBounds broad{
        {0, 7},
        {std::numeric_limits<std::int32_t>::min(),
         std::numeric_limits<std::int32_t>::max()},
        {std::numeric_limits<std::int32_t>::min(),
         std::numeric_limits<std::int32_t>::max()}};
    const auto before = backend->search(
        query, broad, {/*query_k=*/3U, /*candidate_pool_size=*/8U,
                       /*search_ef=*/16U});
    assert(!before.labels.empty());
    for (const auto label : before.labels) {
        assert(label >= 0 && label < 4);
    }

    const auto maintenance = backend->insertBatch(remaining);
    assert(maintenance.inserted_count == 4U);
    assert(maintenance.maintenance_time_ms > 0.0);
    assert(backend->indexedLabelCount() == 8U);
    const auto after = backend->search(
        query, broad, {/*query_k=*/3U, /*candidate_pool_size=*/8U,
                       /*search_ef=*/16U});
    assert(!after.labels.empty());
    assert(after.labels.front() == 7);
    assert(after.candidate_count >= after.labels.size());
    assert(after.returned_after_filter == after.labels.size());
    const auto final_diagnostics = backend->diagnostics();
    if (kind == multi_attr::OnlineBackendKind::CellDsg) {
        assert(final_diagnostics.has_value());
        assert(final_diagnostics->indexed_label_count == 8U);
    } else {
        assert(!final_diagnostics.has_value());
    }
}

}  // namespace

int main() {
    const auto root = std::filesystem::temp_directory_path() /
                      "phase61_online_backend_test";
    std::filesystem::remove_all(root);
    std::filesystem::create_directories(root);
    Exercise(multi_attr::OnlineBackendKind::CellDsg, root / "cell");
    Exercise(multi_attr::OnlineBackendKind::HnswPostFilter, root / "hnsw");
    Exercise(multi_attr::OnlineBackendKind::PrimaryDsg, root / "primary");
    std::filesystem::remove_all(root);
    return 0;
}
