#include "multi_attr/online_dynamic_workload.h"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

template <typename Exception, typename Callable>
void ExpectThrows(Callable &&callable) {
    bool threw = false;
    try {
        callable();
    } catch (const Exception &) {
        threw = true;
    }
    assert(threw);
}

void CopyPrefix(const std::filesystem::path &source,
                const std::filesystem::path &destination,
                std::uintmax_t bytes_to_remove) {
    std::ifstream input(source, std::ios::binary);
    const std::vector<char> bytes(
        (std::istreambuf_iterator<char>(input)),
        std::istreambuf_iterator<char>());
    assert(bytes.size() > bytes_to_remove);
    std::ofstream output(destination, std::ios::binary | std::ios::trunc);
    output.write(bytes.data(),
                 static_cast<std::streamsize>(bytes.size() - bytes_to_remove));
}

}  // namespace

int main() {
    const auto small_split =
        multi_attr::BuildOnlineQuerySplit(12U, 9U, 3U);
    const auto small_test_ids = multi_attr::OnlineQueryIds(
        small_split, multi_attr::OnlineQueryPartition::Test);
    const auto small_validation_ids = multi_attr::OnlineQueryIds(
        small_split, multi_attr::OnlineQueryPartition::Validation);
    assert((small_test_ids ==
            std::vector<std::uint32_t>{0U, 1U, 2U, 3U, 4U, 5U, 6U, 7U, 8U}));
    assert((small_validation_ids ==
            std::vector<std::uint32_t>{9U, 10U, 11U}));
    for (const auto query_id : small_test_ids) {
        assert(std::find(small_validation_ids.begin(), small_validation_ids.end(),
                         query_id) == small_validation_ids.end());
    }
    ExpectThrows<std::invalid_argument>([] {
        (void)multi_attr::BuildOnlineQuerySplit(11U, 9U, 3U);
    });

    const auto query_split =
        multi_attr::BuildOnlineQuerySplit(1200U, 1000U, 200U);
    assert(query_split.test_begin == 0U);
    assert(query_split.test_end == 1000U);
    assert(query_split.validation_begin == 1000U);
    assert(query_split.validation_end == 1200U);
    assert(query_split.partitionOf(999U) ==
           multi_attr::OnlineQueryPartition::Test);
    assert(query_split.partitionOf(1000U) ==
           multi_attr::OnlineQueryPartition::Validation);
    ExpectThrows<std::invalid_argument>([] {
        (void)multi_attr::BuildOnlineQuerySplit(1199U, 1000U, 200U);
    });

    FlatVectors<float> points(6U, 2U);
    const float values[6][2] = {
        {0.0F, 0.0F}, {10.0F, 0.0F}, {2.0F, 0.0F},
        {3.0F, 0.0F}, {1.0F, 0.0F},  {20.0F, 0.0F}};
    for (std::size_t row = 0; row < 6U; ++row) {
        points.assign_row(row, values[row]);
    }
    const auto attributes =
        multi_attr::AttributeStore::GenerateSynthetic(6U, 3U, 2025U, 99);
    const multi_attr::MultiAttributeBounds broad{
        {0, 5},
        {std::numeric_limits<std::int32_t>::min(),
         std::numeric_limits<std::int32_t>::max()},
        {std::numeric_limits<std::int32_t>::min(),
         std::numeric_limits<std::int32_t>::max()}};
    const float query[2]{0.0F, 0.0F};
    const auto exact = multi_attr::ExactTopKForLabelsChecked(
        points, query, attributes, broad, 2U, {4U, 2U, 0U});
    assert(exact.eligible_count == 3U);
    assert((exact.labels == std::vector<int>{0, 4}));
    assert(exact.distances.size() == 2U);
    assert(exact.distances[0] == 0.0F);
    assert(exact.distances[1] == 1.0F);

    FlatVectors<float> partial_queries(2U, 2U);
    partial_queries.assign_row(0U, query);
    partial_queries.assign_row(1U, query);
    const auto partial_split =
        multi_attr::BuildOnlineQuerySplit(2U, 1U, 1U);
    const std::vector<std::vector<multi_attr::MultiAttributeBounds>>
        partial_ranges{{broad, broad}};
    ExpectThrows<std::invalid_argument>([&] {
        (void)multi_attr::BuildOnlineGroundTruthArtifact(
            points, partial_queries, attributes, {0.01}, partial_ranges, 2U,
            {0U, 2U, 4U}, {{1U}}, partial_split);
    });
    const auto partial = multi_attr::BuildOnlineGroundTruthArtifact(
        points, partial_queries, attributes, {0.01}, partial_ranges, 2U,
        {0U, 2U, 4U}, {{1U}}, partial_split, true);
    assert((partial.prefix_sizes == std::vector<std::uint64_t>{3U, 4U}));
    assert(partial.point_count == 6U);

    multi_attr::OnlineGroundTruthArtifact artifact;
    artifact.point_count = 6U;
    artifact.vector_dim = 2U;
    artifact.attr_dim = 3U;
    artifact.query_count = 1200U;
    artifact.test_query_count = 1000U;
    artifact.validation_query_count = 200U;
    artifact.topk = 2U;
    artifact.ratios = {0.01, 0.08, 0.64};
    artifact.prefix_sizes = {3U, 6U};
    artifact.records.push_back(
        {0U, multi_attr::OnlineQueryPartition::Test, 0.01, 3U,
         exact.labels, exact.distances, exact.eligible_count});
    artifact.records.push_back(
        {1000U, multi_attr::OnlineQueryPartition::Validation, 0.64, 6U,
         {0, 4}, {0.0F, 1.0F}, 6U});

    const auto directory =
        std::filesystem::temp_directory_path() / "phase61_online_workload_test";
    std::filesystem::remove_all(directory);
    std::filesystem::create_directories(directory);
    const auto path = directory / "groundtruth.odgt";
    multi_attr::SaveOnlineGroundTruth(path.string(), artifact);
    const auto loaded = multi_attr::LoadOnlineGroundTruth(path.string());
    assert(loaded.point_count == artifact.point_count);
    assert(loaded.ratios == artifact.ratios);
    assert(loaded.prefix_sizes == artifact.prefix_sizes);
    assert(loaded.records.size() == artifact.records.size());
    assert(loaded.records[0].labels == exact.labels);
    assert(loaded.records[0].distances == exact.distances);
    assert(loaded.records[0].eligible_count == 3U);

    multi_attr::ValidateOnlineGroundTruth(
        loaded, points, attributes, {{0U, 2U, 4U}, {0U, 1U, 2U, 3U, 4U, 5U}},
        {broad, broad});

    const auto truncated = directory / "truncated.odgt";
    CopyPrefix(path, truncated, 1U);
    ExpectThrows<std::runtime_error>([&] {
        (void)multi_attr::LoadOnlineGroundTruth(truncated.string());
    });

    const auto trailing = directory / "trailing.odgt";
    std::filesystem::copy_file(path, trailing,
                               std::filesystem::copy_options::overwrite_existing);
    {
        std::ofstream output(trailing, std::ios::binary | std::ios::app);
        output.put('\0');
    }
    ExpectThrows<std::runtime_error>([&] {
        (void)multi_attr::LoadOnlineGroundTruth(trailing.string());
    });

    auto wrong = loaded;
    wrong.records[0].labels[0] = 1;
    ExpectThrows<std::runtime_error>([&] {
        multi_attr::ValidateOnlineGroundTruth(
            wrong, points, attributes,
            {{0U, 2U, 4U}, {0U, 1U, 2U, 3U, 4U, 5U}}, {broad, broad});
    });

    std::filesystem::remove_all(directory);
    return 0;
}
