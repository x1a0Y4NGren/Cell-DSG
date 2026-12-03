#include "multi_attr/multi_attribute_workload.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <vector>

#include <omp.h>

namespace {

using Byte = unsigned char;

template <typename Callable>
void ExpectRuntimeError(Callable &&callable) {
    bool threw = false;
    try {
        callable();
    } catch (const std::runtime_error &) {
        threw = true;
    }
    assert(threw);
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

void OverwriteUint32(const std::filesystem::path &path,
                     std::streamoff offset,
                     std::uint32_t value) {
    std::fstream stream(path, std::ios::binary | std::ios::in | std::ios::out);
    assert(stream);
    stream.seekp(offset);
    const std::array<char, 4> bytes{
        static_cast<char>(value & 0xffU),
        static_cast<char>((value >> 8U) & 0xffU),
        static_cast<char>((value >> 16U) & 0xffU),
        static_cast<char>((value >> 24U) & 0xffU),
    };
    stream.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    assert(stream);
}

std::vector<Byte> ReadBytes(const std::filesystem::path &path) {
    std::ifstream stream(path, std::ios::binary);
    assert(stream);
    return std::vector<Byte>(std::istreambuf_iterator<char>(stream),
                             std::istreambuf_iterator<char>());
}

void WriteBytes(const std::filesystem::path &path, const std::vector<Byte> &bytes) {
    std::ofstream stream(path, std::ios::binary | std::ios::trunc);
    assert(stream);
    stream.write(reinterpret_cast<const char *>(bytes.data()),
                 static_cast<std::streamsize>(bytes.size()));
    assert(stream);
}

void CheckRangesEqual(const std::vector<multi_attr::MultiAttributeBounds> &actual,
                      const std::vector<multi_attr::MultiAttributeBounds> &expected) {
    assert(actual.size() == expected.size());
    for (std::size_t query = 0; query < expected.size(); ++query) {
        assert(actual[query].size() == expected[query].size());
        for (std::size_t dimension = 0; dimension < expected[query].size(); ++dimension) {
            assert(actual[query][dimension].first == expected[query][dimension].first);
            assert(actual[query][dimension].second == expected[query][dimension].second);
        }
    }
}

void CheckNeighborsEqual(const FlatVectors<int> &actual,
                         const FlatVectors<int> &expected) {
    assert(actual.size() == expected.size());
    assert(actual.dim() == expected.dim());
    for (std::size_t query = 0; query < expected.size(); ++query) {
        for (std::size_t neighbor = 0; neighbor < expected.dim(); ++neighbor) {
            assert(actual(query, neighbor) == expected(query, neighbor));
        }
    }
}

}  // namespace

int main() {
    assert(multi_attr::BuildWorkloadFileName(
               0.01, 10, 1000, 100000, 3, multi_attr::WorkloadFileKind::Ranges) ==
           "range_01pct_top10_q1000_N100000_A3_ranges.bin");
    assert(multi_attr::BuildWorkloadFileName(
               0.64, 10, 1000, 100000, 3, multi_attr::WorkloadFileKind::Neighbors) ==
           "range_64pct_top10_q1000_N100000_A3_neighbors.bin");

    const std::vector<multi_attr::MultiAttributeBounds> ranges{
        {{0, 3}, {10, 20}},
        {{4, 7}, {30, 40}},
    };
    FlatVectors<int> neighbors(2, 3);
    const int row0[]{1, 2, 3};
    const int row1[]{4, 5, 6};
    neighbors.assign_row(0, row0);
    neighbors.assign_row(1, row1);

    const auto test_directory =
        std::filesystem::temp_directory_path() / "dynamic_segment_graph_workload_test";
    std::filesystem::remove_all(test_directory);
    std::filesystem::create_directories(test_directory);

    const auto exact_attributes_path = test_directory / "exact_attributes.bin";
    const std::vector<Byte> exact_attributes_bytes{
        0x52, 0x54, 0x54, 0x41,                          // magic: ATTR
        0x01, 0x00, 0x00, 0x00,                          // version: 1
        0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,  // point_count: 4
        0x02, 0x00, 0x00, 0x00,                          // attr_dim: 2
        0x00, 0x00, 0x00, 0x00, 0x05, 0x00, 0x00, 0x00,  // payload[0]: (0, 5)
        0x01, 0x00, 0x00, 0x00, 0x05, 0x00, 0x00, 0x00,  // payload[1]: (1, 5)
        0x02, 0x00, 0x00, 0x00, 0x05, 0x00, 0x00, 0x00,  // payload[2]: (2, 5)
        0x03, 0x00, 0x00, 0x00, 0x09, 0x00, 0x00, 0x00,  // payload[3]: (3, 9)
    };
    WriteBytes(exact_attributes_path, exact_attributes_bytes);
    const auto exact_attributes =
        multi_attr::AttributeStore::load(exact_attributes_path.string());

    assert(multi_attr::CountEligible(exact_attributes, {{0, 2}, {5, 5}}) == 3);
    assert(multi_attr::CountEligible(exact_attributes, {{3, 3}, {9, 9}}) == 1);
    ExpectInvalidArgument([&] {
        (void)multi_attr::CountEligible(exact_attributes, {{0, 2}});
    });
    ExpectInvalidArgument([&] {
        (void)multi_attr::CountEligible(exact_attributes, {{2, 1}, {5, 9}});
    });

    FlatVectors<float> exact_points(4, 1);
    exact_points(0, 0) = -1.0F;
    exact_points(1, 0) = 1.0F;
    exact_points(2, 0) = 2.0F;
    exact_points(3, 0) = 9.0F;
    const float exact_query[]{0.0F};
    assert(multi_attr::ExactTopK(exact_points, exact_query, exact_attributes,
                                 {{0, 2}, {5, 5}}, 2) ==
           std::vector<int>({0, 1}));
    assert(multi_attr::ExactTopK(exact_points, exact_query, exact_attributes,
                                 {{1, 2}, {5, 5}}, 2) ==
           std::vector<int>({1, 2}));

    auto non_finite_points = exact_points;
    non_finite_points(0, 0) = std::numeric_limits<float>::quiet_NaN();
    ExpectRuntimeError([&] {
        (void)multi_attr::ExactTopK(non_finite_points, exact_query,
                                    exact_attributes, {{0, 3}, {5, 9}}, 2);
    });

    constexpr std::size_t many_point_count = 128;
    const auto many_attributes = multi_attr::AttributeStore::GenerateSynthetic(
        many_point_count, 1, 404, 9);
    FlatVectors<float> many_points(many_point_count, 1);
    for (std::size_t label = 0; label < many_point_count; ++label) {
        many_points(label, 0) = static_cast<float>(label / 2U + 1U);
    }
    const auto checked_exact = multi_attr::ExactTopKChecked(
        many_points, exact_query, many_attributes,
        {{0, static_cast<std::int32_t>(many_point_count - 1U)}}, 5);
    assert(checked_exact.labels == std::vector<int>({0, 1, 2, 3, 4}));
    assert(checked_exact.eligible_count == many_point_count);

    const auto range_attributes =
        multi_attr::AttributeStore::GenerateSynthetic(100, 3, 303, 99);
    const auto generated_ranges =
        multi_attr::GenerateRanges(range_attributes, 10, 5, 0.01, 808);
    const auto repeated_ranges =
        multi_attr::GenerateRanges(range_attributes, 10, 5, 0.01, 808);
    CheckRangesEqual(repeated_ranges, generated_ranges);

    const auto other_seed_ranges =
        multi_attr::GenerateRanges(range_attributes, 10, 5, 0.01, 809);
    bool seed_changed_a_bound = false;
    std::vector<multi_attr::AttributeBound> observed_domains(
        range_attributes.dim(),
        {std::numeric_limits<std::int32_t>::max(),
         std::numeric_limits<std::int32_t>::min()});
    for (std::size_t label = 0; label < range_attributes.size(); ++label) {
        for (std::uint32_t dimension = 0; dimension < range_attributes.dim();
             ++dimension) {
            const auto value = range_attributes.get(label, dimension);
            observed_domains[dimension].first =
                std::min(observed_domains[dimension].first, value);
            observed_domains[dimension].second =
                std::max(observed_domains[dimension].second, value);
        }
    }
    for (std::size_t query_index = 0; query_index < generated_ranges.size();
         ++query_index) {
        std::size_t eligible = 0;
        for (std::size_t label = 0; label < range_attributes.size(); ++label) {
            eligible += range_attributes.satisfies(
                label, generated_ranges[query_index]);
        }
        assert(eligible >= 5);
        for (std::uint32_t dimension = 0; dimension < range_attributes.dim();
             ++dimension) {
            const auto &bound = generated_ranges[query_index][dimension];
            assert(bound.first >= observed_domains[dimension].first);
            assert(bound.second <= observed_domains[dimension].second);
            seed_changed_a_bound |=
                bound != other_seed_ranges[query_index][dimension];
        }
    }
    assert(seed_changed_a_bound);

    const auto matched_ranges = multi_attr::GenerateMatchedSelectivityRanges(
        range_attributes, 20, 0.08, 2025);
    const auto repeated_matched_ranges =
        multi_attr::GenerateMatchedSelectivityRanges(
            range_attributes, 20, 0.08, 2025);
    CheckRangesEqual(repeated_matched_ranges, matched_ranges);
    assert(matched_ranges.size() == 20);
    for (const auto &bounds : matched_ranges) {
        assert(multi_attr::CountEligible(range_attributes, bounds) == 8);
        for (std::uint32_t dimension = 1;
             dimension < range_attributes.dim(); ++dimension) {
            assert(bounds[dimension] != observed_domains[dimension]);
        }
    }
    const auto other_matched_ranges =
        multi_attr::GenerateMatchedSelectivityRanges(
            range_attributes, 20, 0.08, 2026);
    bool matched_seed_changed_a_bound = false;
    for (std::size_t query = 0; query < matched_ranges.size(); ++query) {
        matched_seed_changed_a_bound |=
            matched_ranges[query] != other_matched_ranges[query];
    }
    assert(matched_seed_changed_a_bound);
    ExpectRuntimeError([&] {
        (void)multi_attr::GenerateMatchedSelectivityRanges(
            range_attributes, 1, 0.0, 2025);
    });
    ExpectRuntimeError([&] {
        (void)multi_attr::GenerateMatchedSelectivityRanges(
            range_attributes, 1, 1.01, 2025);
    });

    std::vector<multi_attr::MultiAttributeBounds> frozen_primary_ranges;
    for (std::int32_t query = 0; query < 20; ++query) {
        frozen_primary_ranges.push_back(
            {{query, 99 - query}, {0, 99}, {0, 99}});
    }
    const auto distribution_matched =
        multi_attr::GenerateDistributionMatchedRanges(
            range_attributes, frozen_primary_ranges, 0.08, 2025);
    const auto repeated_distribution_matched =
        multi_attr::GenerateDistributionMatchedRanges(
            range_attributes, frozen_primary_ranges, 0.08, 2025);
    CheckRangesEqual(repeated_distribution_matched, distribution_matched);
    assert(distribution_matched.size() == frozen_primary_ranges.size());
    for (std::size_t query = 0; query < distribution_matched.size(); ++query) {
        assert(distribution_matched[query][0] == frozen_primary_ranges[query][0]);
        assert(distribution_matched[query][1].first <=
               distribution_matched[query][1].second);
        assert(distribution_matched[query][2].first <=
               distribution_matched[query][2].second);
        const auto actual =
            multi_attr::CountEligible(range_attributes, distribution_matched[query]);
        assert(actual >= 7U && actual <= 9U);
    }

    const auto fully_expanded_ranges =
        multi_attr::GenerateRanges(range_attributes, 1, 100, 0.000000001, 808);
    assert(fully_expanded_ranges.size() == 1);
    assert(fully_expanded_ranges.front() == observed_domains);
    ExpectRuntimeError([&] {
        (void)multi_attr::GenerateRanges(range_attributes, 1, 101, 0.01, 808);
    });
    ExpectRuntimeError([&] {
        (void)multi_attr::GenerateRanges(range_attributes, 1, 5, 0.0, 808);
    });
    ExpectRuntimeError([&] {
        (void)multi_attr::GenerateRanges(range_attributes, 1, 5, 1.01, 808);
    });
    ExpectRuntimeError([&] {
        (void)multi_attr::GenerateRanges(
            range_attributes, 1, 5,
            std::numeric_limits<double>::quiet_NaN(), 808);
    });
    ExpectRuntimeError([&] {
        (void)multi_attr::GenerateRanges(
            range_attributes, 1, 5,
            std::numeric_limits<double>::infinity(), 808);
    });

    FlatVectors<float> workload_queries(2, 1);
    workload_queries(0, 0) = 0.0F;
    workload_queries(1, 0) = 2.5F;
    constexpr std::uint32_t workload_topk = 2;
    const auto workload = multi_attr::BuildExactWorkload(
        exact_points, workload_queries, exact_attributes, workload_topk, 0.5, 919);
    assert(workload.ranges.size() == workload_queries.size());
    assert(workload.groundtruth.size() == workload_queries.size());
    assert(workload.groundtruth.dim() == workload_topk);
    assert(workload.attr_dim == exact_attributes.dim());
    assert(workload.topk == workload_topk);

    const int previous_thread_count = omp_get_max_threads();
    const int previous_dynamic = omp_get_dynamic();
    omp_set_dynamic(0);
    omp_set_num_threads(1);
    const auto one_thread_workload = multi_attr::BuildExactWorkload(
        exact_points, workload_queries, exact_attributes, workload_topk, 0.5, 919);
    omp_set_num_threads(std::max(2, std::min(4, omp_get_num_procs())));
    const auto multiple_thread_workload = multi_attr::BuildExactWorkload(
        exact_points, workload_queries, exact_attributes, workload_topk, 0.5, 919);
    CheckRangesEqual(multiple_thread_workload.ranges, one_thread_workload.ranges);
    CheckNeighborsEqual(multiple_thread_workload.groundtruth,
                        one_thread_workload.groundtruth);
    for (std::size_t query_index = 0; query_index < workload_queries.size();
         ++query_index) {
        const auto serial_exact = multi_attr::ExactTopK(
            exact_points, workload_queries[query_index], exact_attributes,
            one_thread_workload.ranges[query_index], workload_topk);
        for (std::size_t neighbor = 0; neighbor < serial_exact.size(); ++neighbor) {
            assert(one_thread_workload.groundtruth(query_index, neighbor) ==
                   serial_exact[neighbor]);
        }
    }

    auto invalid_parallel_points = exact_points;
    invalid_parallel_points(0, 0) = std::numeric_limits<float>::quiet_NaN();
    ExpectRuntimeError([&] {
        (void)multi_attr::BuildExactWorkload(
            invalid_parallel_points, workload_queries, exact_attributes, 4, 0.5,
            919);
    });
    omp_set_num_threads(previous_thread_count);
    omp_set_dynamic(previous_dynamic);

    const FlatVectors<float> empty_workload_queries(0, 1);
    const auto empty_workload = multi_attr::BuildExactWorkload(
        exact_points, empty_workload_queries, exact_attributes,
        workload_topk, 0.5, 919);
    assert(empty_workload.ranges.empty());
    assert(empty_workload.groundtruth.empty());
    assert(empty_workload.groundtruth.dim() == workload_topk);
    assert(empty_workload.attr_dim == exact_attributes.dim());
    assert(empty_workload.topk == workload_topk);

    const auto generated_ranges_path = test_directory / "generated_ranges.bin";
    const auto generated_neighbors_path = test_directory / "generated_neighbors.bin";
    multi_attr::SaveRanges(generated_ranges_path.string(), workload.ranges,
                           workload.attr_dim);
    multi_attr::SaveNeighbors(generated_neighbors_path.string(), workload.groundtruth);
    CheckRangesEqual(
        multi_attr::LoadRanges(generated_ranges_path.string(), workload.attr_dim),
        workload.ranges);
    CheckNeighborsEqual(
        multi_attr::LoadNeighbors(generated_neighbors_path.string(), workload.topk),
        workload.groundtruth);

    const std::vector<int> exact_predictions{
        workload.groundtruth(0, 0), workload.groundtruth(0, 1)};
    const std::vector<int> partial_predictions{workload.groundtruth(0, 0)};
    assert(multi_attr::RecallAtK(workload.groundtruth[0], workload_topk,
                                 exact_predictions) == 1.0);
    assert(multi_attr::RecallAtK(workload.groundtruth[0], workload_topk,
                                 partial_predictions) < 1.0);
    const int prefix_truth[]{0, 1};
    const std::vector<int> late_truth_predictions{9, 8, 0, 1};
    assert(multi_attr::RecallAtK(prefix_truth, 2, late_truth_predictions) == 0.0);
    const std::vector<int> duplicate_predictions{0, 0};
    assert(multi_attr::RecallAtK(prefix_truth, 2, duplicate_predictions) == 0.5);

    const auto ranges_path = test_directory / "ranges.bin";
    multi_attr::SaveRanges(ranges_path.string(), ranges, 2);
    const std::vector<Byte> expected_ranges_bytes{
        0x47, 0x52, 0x41, 0x4d,  // magic: 0x4D415247
        0x01, 0x00, 0x00, 0x00,  // version: 1
        0x02, 0x00, 0x00, 0x00,  // query_count: 2
        0x02, 0x00, 0x00, 0x00,  // attr_dim: 2
        0x00, 0x00, 0x00, 0x00,  // ranges[0][0].lower: 0
        0x03, 0x00, 0x00, 0x00,  // ranges[0][0].upper: 3
        0x0a, 0x00, 0x00, 0x00,  // ranges[0][1].lower: 10
        0x14, 0x00, 0x00, 0x00,  // ranges[0][1].upper: 20
        0x04, 0x00, 0x00, 0x00,  // ranges[1][0].lower: 4
        0x07, 0x00, 0x00, 0x00,  // ranges[1][0].upper: 7
        0x1e, 0x00, 0x00, 0x00,  // ranges[1][1].lower: 30
        0x28, 0x00, 0x00, 0x00,  // ranges[1][1].upper: 40
    };
    assert(std::filesystem::file_size(ranges_path) == expected_ranges_bytes.size());
    assert(ReadBytes(ranges_path) == expected_ranges_bytes);
    CheckRangesEqual(multi_attr::LoadRanges(ranges_path.string(), 2), ranges);

    const auto empty_ranges_path = test_directory / "empty_ranges.bin";
    multi_attr::SaveRanges(empty_ranges_path.string(), {}, 2);
    const std::vector<Byte> expected_empty_ranges_bytes{
        0x47, 0x52, 0x41, 0x4d,  // magic: 0x4D415247
        0x01, 0x00, 0x00, 0x00,  // version: 1
        0x00, 0x00, 0x00, 0x00,  // query_count: 0
        0x02, 0x00, 0x00, 0x00,  // attr_dim: 2
    };
    assert(ReadBytes(empty_ranges_path) == expected_empty_ranges_bytes);
    assert(multi_attr::LoadRanges(empty_ranges_path.string(), 2).empty());

    const auto reversed_ranges_save = test_directory / "reversed_ranges_save.bin";
    const std::vector<Byte> range_sentinel{0x73, 0x61, 0x66, 0x65};
    WriteBytes(reversed_ranges_save, range_sentinel);
    ExpectInvalidArgument([&] {
        multi_attr::SaveRanges(reversed_ranges_save.string(),
                               {{{4, 3}, {10, 20}}}, 2);
    });
    assert(ReadBytes(reversed_ranges_save) == range_sentinel);

    const auto reversed_ranges_load = test_directory / "reversed_ranges_load.bin";
    std::filesystem::copy_file(ranges_path, reversed_ranges_load);
    OverwriteUint32(reversed_ranges_load, 16, 4U);
    ExpectRuntimeError([&] {
        (void)multi_attr::LoadRanges(reversed_ranges_load.string(), 2);
    });

    const auto zero_dim_ranges_save = test_directory / "zero_dim_ranges_save.bin";
    ExpectRuntimeError(
        [&] { multi_attr::SaveRanges(zero_dim_ranges_save.string(), {}, 0); });

    const auto zero_dim_ranges_load = test_directory / "zero_dim_ranges_load.bin";
    const std::vector<Byte> zero_dim_ranges_bytes{
        0x47, 0x52, 0x41, 0x4d,  // magic: 0x4D415247
        0x01, 0x00, 0x00, 0x00,  // version: 1
        0x00, 0x00, 0x00, 0x00,  // query_count: 0
        0x00, 0x00, 0x00, 0x00,  // attr_dim: 0
    };
    WriteBytes(zero_dim_ranges_load, zero_dim_ranges_bytes);
    ExpectRuntimeError(
        [&] { (void)multi_attr::LoadRanges(zero_dim_ranges_load.string(), 0); });

    const auto neighbors_path = test_directory / "neighbors.bin";
    multi_attr::SaveNeighbors(neighbors_path.string(), neighbors);
    const std::vector<Byte> expected_neighbors_bytes{
        0x4e, 0x4e, 0x41, 0x4d,  // magic: 0x4D414E4E
        0x01, 0x00, 0x00, 0x00,  // version: 1
        0x02, 0x00, 0x00, 0x00,  // query_count: 2
        0x03, 0x00, 0x00, 0x00,  // topk: 3
        0x01, 0x00, 0x00, 0x00,  // neighbors[0][0]: 1
        0x02, 0x00, 0x00, 0x00,  // neighbors[0][1]: 2
        0x03, 0x00, 0x00, 0x00,  // neighbors[0][2]: 3
        0x04, 0x00, 0x00, 0x00,  // neighbors[1][0]: 4
        0x05, 0x00, 0x00, 0x00,  // neighbors[1][1]: 5
        0x06, 0x00, 0x00, 0x00,  // neighbors[1][2]: 6
    };
    assert(std::filesystem::file_size(neighbors_path) == expected_neighbors_bytes.size());
    assert(ReadBytes(neighbors_path) == expected_neighbors_bytes);
    CheckNeighborsEqual(multi_attr::LoadNeighbors(neighbors_path.string(), 3), neighbors);

    const auto empty_neighbors_path = test_directory / "empty_neighbors.bin";
    const FlatVectors<int> empty_neighbors(0, 3);
    multi_attr::SaveNeighbors(empty_neighbors_path.string(), empty_neighbors);
    const std::vector<Byte> expected_empty_neighbors_bytes{
        0x4e, 0x4e, 0x41, 0x4d,  // magic: 0x4D414E4E
        0x01, 0x00, 0x00, 0x00,  // version: 1
        0x00, 0x00, 0x00, 0x00,  // query_count: 0
        0x03, 0x00, 0x00, 0x00,  // topk: 3
    };
    assert(ReadBytes(empty_neighbors_path) == expected_empty_neighbors_bytes);
    const auto loaded_empty_neighbors =
        multi_attr::LoadNeighbors(empty_neighbors_path.string(), 3);
    assert(loaded_empty_neighbors.empty());
    assert(loaded_empty_neighbors.dim() == 3);

    const auto zero_topk_neighbors_save = test_directory / "zero_topk_neighbors_save.bin";
    const FlatVectors<int> zero_topk_neighbors;
    ExpectRuntimeError([&] {
        multi_attr::SaveNeighbors(zero_topk_neighbors_save.string(), zero_topk_neighbors);
    });

    const auto zero_topk_neighbors_load = test_directory / "zero_topk_neighbors_load.bin";
    const std::vector<Byte> zero_topk_neighbors_bytes{
        0x4e, 0x4e, 0x41, 0x4d,  // magic: 0x4D414E4E
        0x01, 0x00, 0x00, 0x00,  // version: 1
        0x00, 0x00, 0x00, 0x00,  // query_count: 0
        0x00, 0x00, 0x00, 0x00,  // topk: 0
    };
    WriteBytes(zero_topk_neighbors_load, zero_topk_neighbors_bytes);
    ExpectRuntimeError(
        [&] { (void)multi_attr::LoadNeighbors(zero_topk_neighbors_load.string(), 0); });

    const auto negative_neighbors_save = test_directory / "negative_neighbors_save.bin";
    FlatVectors<int> negative_neighbors(1, 1);
    negative_neighbors(0, 0) = -1;
    ExpectRuntimeError([&] {
        multi_attr::SaveNeighbors(negative_neighbors_save.string(), negative_neighbors);
    });

    const auto negative_neighbors_load = test_directory / "negative_neighbors_load.bin";
    const std::vector<Byte> negative_neighbors_bytes{
        0x4e, 0x4e, 0x41, 0x4d,  // magic: 0x4D414E4E
        0x01, 0x00, 0x00, 0x00,  // version: 1
        0x01, 0x00, 0x00, 0x00,  // query_count: 1
        0x01, 0x00, 0x00, 0x00,  // topk: 1
        0xff, 0xff, 0xff, 0xff,  // neighbors[0][0]: -1
    };
    WriteBytes(negative_neighbors_load, negative_neighbors_bytes);
    ExpectRuntimeError(
        [&] { (void)multi_attr::LoadNeighbors(negative_neighbors_load.string(), 1); });

    const auto bad_ranges_magic = test_directory / "bad_ranges_magic.bin";
    std::filesystem::copy_file(ranges_path, bad_ranges_magic);
    OverwriteUint32(bad_ranges_magic, 0, 0U);
    ExpectRuntimeError([&] { (void)multi_attr::LoadRanges(bad_ranges_magic.string(), 2); });

    const auto bad_ranges_version = test_directory / "bad_ranges_version.bin";
    std::filesystem::copy_file(ranges_path, bad_ranges_version);
    OverwriteUint32(bad_ranges_version, sizeof(std::uint32_t), 2U);
    ExpectRuntimeError([&] { (void)multi_attr::LoadRanges(bad_ranges_version.string(), 2); });

    const auto truncated_ranges = test_directory / "truncated_ranges.bin";
    std::filesystem::copy_file(ranges_path, truncated_ranges);
    std::filesystem::resize_file(truncated_ranges,
                                 std::filesystem::file_size(truncated_ranges) - 1U);
    ExpectRuntimeError([&] { (void)multi_attr::LoadRanges(truncated_ranges.string(), 2); });

    const auto truncated_ranges_header = test_directory / "truncated_ranges_header.bin";
    std::filesystem::copy_file(ranges_path, truncated_ranges_header);
    std::filesystem::resize_file(truncated_ranges_header, 15U);
    ExpectRuntimeError(
        [&] { (void)multi_attr::LoadRanges(truncated_ranges_header.string(), 2); });

    const auto overflowing_ranges = test_directory / "overflowing_ranges.bin";
    std::filesystem::copy_file(ranges_path, overflowing_ranges);
    OverwriteUint32(overflowing_ranges, 8, UINT32_MAX);
    ExpectRuntimeError([&] { (void)multi_attr::LoadRanges(overflowing_ranges.string(), 2); });

    const auto trailing_ranges = test_directory / "trailing_ranges.bin";
    std::filesystem::copy_file(ranges_path, trailing_ranges);
    std::filesystem::resize_file(trailing_ranges,
                                 std::filesystem::file_size(trailing_ranges) + 1U);
    ExpectRuntimeError([&] { (void)multi_attr::LoadRanges(trailing_ranges.string(), 2); });

    const auto bad_neighbors_magic = test_directory / "bad_neighbors_magic.bin";
    std::filesystem::copy_file(neighbors_path, bad_neighbors_magic);
    OverwriteUint32(bad_neighbors_magic, 0, 0U);
    ExpectRuntimeError(
        [&] { (void)multi_attr::LoadNeighbors(bad_neighbors_magic.string(), 3); });

    const auto bad_neighbors_version = test_directory / "bad_neighbors_version.bin";
    std::filesystem::copy_file(neighbors_path, bad_neighbors_version);
    OverwriteUint32(bad_neighbors_version, sizeof(std::uint32_t), 2U);
    ExpectRuntimeError(
        [&] { (void)multi_attr::LoadNeighbors(bad_neighbors_version.string(), 3); });

    const auto truncated_neighbors = test_directory / "truncated_neighbors.bin";
    std::filesystem::copy_file(neighbors_path, truncated_neighbors);
    std::filesystem::resize_file(truncated_neighbors,
                                 std::filesystem::file_size(truncated_neighbors) - 1U);
    ExpectRuntimeError(
        [&] { (void)multi_attr::LoadNeighbors(truncated_neighbors.string(), 3); });

    const auto truncated_neighbors_header =
        test_directory / "truncated_neighbors_header.bin";
    std::filesystem::copy_file(neighbors_path, truncated_neighbors_header);
    std::filesystem::resize_file(truncated_neighbors_header, 15U);
    ExpectRuntimeError(
        [&] { (void)multi_attr::LoadNeighbors(truncated_neighbors_header.string(), 3); });

    const auto overflowing_neighbors = test_directory / "overflowing_neighbors.bin";
    std::filesystem::copy_file(neighbors_path, overflowing_neighbors);
    OverwriteUint32(overflowing_neighbors, 8, UINT32_MAX);
    ExpectRuntimeError(
        [&] { (void)multi_attr::LoadNeighbors(overflowing_neighbors.string(), 3); });

    const auto trailing_neighbors = test_directory / "trailing_neighbors.bin";
    std::filesystem::copy_file(neighbors_path, trailing_neighbors);
    std::filesystem::resize_file(trailing_neighbors,
                                 std::filesystem::file_size(trailing_neighbors) + 1U);
    ExpectRuntimeError(
        [&] { (void)multi_attr::LoadNeighbors(trailing_neighbors.string(), 3); });

    ExpectRuntimeError([&] { (void)multi_attr::LoadRanges(ranges_path.string(), 3); });
    ExpectRuntimeError([&] { (void)multi_attr::LoadNeighbors(neighbors_path.string(), 2); });

    std::filesystem::remove_all(test_directory);
    return 0;
}
