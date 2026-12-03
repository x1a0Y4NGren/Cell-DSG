#include "multi_attr/attribute_store.h"
#include "multi_attr/cell_partition_layout.h"
#include "multi_attr/dynamic_label_split.h"
#include "multi_attr/multi_attribute_workload.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

namespace {
namespace fs = std::filesystem;

struct Config {
    std::string attrs;
    std::string initial;
    std::string remaining;
    std::string occupancy_output;
    std::string promotion_output;
    std::string selectivity_output;
    std::string ranges_dir;
    std::string frozen_ranges_dir;
    std::uint32_t segments = 0U;
    std::size_t threshold = 0U;
    std::size_t batch_size = 0U;
    std::uint32_t query_count = 0U;
    std::uint32_t query_k = 10U;
    std::uint32_t seed = 0U;
};

std::uint32_t ParseU32(const std::string &text, const std::string &flag,
                       bool positive = true) {
    std::size_t parsed = 0U;
    const auto value = std::stoull(text, &parsed);
    if (parsed != text.size() ||
        value > std::numeric_limits<std::uint32_t>::max() ||
        (positive && value == 0U)) {
        throw std::invalid_argument("invalid " + flag);
    }
    return static_cast<std::uint32_t>(value);
}

Config Parse(int argc, char **argv) {
    const std::unordered_set<std::string> known{
        "-attrs_path",          "-initial_labels_path",
        "-remaining_labels_path", "-segments",
        "-threshold",           "-batch_size",
        "-query_count",         "-query_k",
        "-seed",                "-occupancy_output",
        "-promotion_output",    "-selectivity_output",
        "-ranges_dir",           "-frozen_ranges_dir"};
    const std::unordered_set<std::string> required{
        "-attrs_path",          "-initial_labels_path",
        "-remaining_labels_path", "-segments",
        "-threshold",           "-batch_size",
        "-query_count",         "-seed",
        "-occupancy_output",    "-promotion_output",
        "-selectivity_output",  "-ranges_dir",
        "-frozen_ranges_dir"};
    std::unordered_set<std::string> seen;
    Config config;
    for (int index = 1; index < argc; ++index) {
        const std::string flag = argv[index];
        if (!known.count(flag) || !seen.insert(flag).second || index + 1 >= argc) {
            throw std::invalid_argument(
                "unknown, duplicate, or valueless flag: " + flag);
        }
        const std::string value = argv[++index];
        if (flag == "-attrs_path") config.attrs = value;
        else if (flag == "-initial_labels_path") config.initial = value;
        else if (flag == "-remaining_labels_path") config.remaining = value;
        else if (flag == "-segments") config.segments = ParseU32(value, flag);
        else if (flag == "-threshold") config.threshold = ParseU32(value, flag);
        else if (flag == "-batch_size") config.batch_size = ParseU32(value, flag);
        else if (flag == "-query_count") config.query_count = ParseU32(value, flag);
        else if (flag == "-query_k") config.query_k = ParseU32(value, flag);
        else if (flag == "-seed") config.seed = ParseU32(value, flag, false);
        else if (flag == "-occupancy_output") config.occupancy_output = value;
        else if (flag == "-promotion_output") config.promotion_output = value;
        else if (flag == "-selectivity_output") config.selectivity_output = value;
        else if (flag == "-ranges_dir") config.ranges_dir = value;
        else config.frozen_ranges_dir = value;
    }
    for (const auto &flag : required) {
        if (!seen.count(flag)) {
            throw std::invalid_argument("missing flag: " + flag);
        }
    }
    return config;
}

void RefuseExisting(const fs::path &path) {
    if (fs::exists(path)) {
        throw std::runtime_error("output exists; refusing overwrite: " +
                                 path.string());
    }
    if (!path.parent_path().empty()) {
        fs::create_directories(path.parent_path());
    }
}

void Run(const Config &config) {
    const auto attributes = multi_attr::AttributeStore::load(config.attrs);
    if (attributes.dim() < 2U || attributes.size() == 0U) {
        throw std::runtime_error("audit requires non-empty multi-attribute data");
    }
    const auto initial = multi_attr::LoadDynamicLabelFile(
        config.initial, multi_attr::DynamicSplitRole::Initial,
        attributes.size());
    const auto remaining = multi_attr::LoadDynamicLabelFile(
        config.remaining, multi_attr::DynamicSplitRole::Remaining,
        attributes.size());
    multi_attr::ValidateDynamicLabelSplit(
        {attributes.size(), initial, remaining}, attributes.size());
    const auto layout = multi_attr::CellPartitionLayout::build(
        attributes, config.segments);
    const auto cell_count = static_cast<std::size_t>(layout.totalCells());
    std::vector<std::size_t> initial_occupancy(cell_count, 0U);
    std::vector<std::size_t> final_occupancy(cell_count, 0U);
    std::vector<std::size_t> current_occupancy(cell_count, 0U);
    std::vector<std::size_t> crossing_batch(cell_count, 0U);
    for (const auto label : initial) {
        const auto cell = static_cast<std::size_t>(layout.cellId(attributes, label));
        ++initial_occupancy[cell];
        ++current_occupancy[cell];
    }
    for (std::size_t index = 0U; index < remaining.size(); ++index) {
        const auto cell = static_cast<std::size_t>(
            layout.cellId(attributes, remaining[index]));
        ++current_occupancy[cell];
        if (crossing_batch[cell] == 0U &&
            initial_occupancy[cell] < config.threshold &&
            current_occupancy[cell] > config.threshold) {
            crossing_batch[cell] = index / config.batch_size + 1U;
        }
    }
    for (std::size_t label = 0U; label < attributes.size(); ++label) {
        ++final_occupancy[static_cast<std::size_t>(
            layout.cellId(attributes, label))];
    }
    if (current_occupancy != final_occupancy) {
        throw std::runtime_error("split order does not reproduce final occupancy");
    }

    RefuseExisting(config.occupancy_output);
    std::ofstream occupancy(config.occupancy_output);
    occupancy << "cell_id,initial_occupancy,final_occupancy\n";
    for (std::size_t cell = 0U; cell < cell_count; ++cell) {
        occupancy << cell << ',' << initial_occupancy[cell] << ','
                  << final_occupancy[cell] << '\n';
    }
    occupancy.close();
    if (!occupancy) throw std::runtime_error("failed to write occupancy CSV");

    RefuseExisting(config.promotion_output);
    std::ofstream promotions(config.promotion_output);
    promotions << "cell_id,initial_occupancy,final_occupancy,"
                  "estimated_crossing_batch\n";
    std::size_t potential_promotions = 0U;
    for (std::size_t cell = 0U; cell < cell_count; ++cell) {
        if (initial_occupancy[cell] < config.threshold &&
            final_occupancy[cell] > config.threshold) {
            if (crossing_batch[cell] == 0U) {
                throw std::runtime_error("promotion candidate lacks crossing batch");
            }
            promotions << cell << ',' << initial_occupancy[cell] << ','
                       << final_occupancy[cell] << ',' << crossing_batch[cell]
                       << '\n';
            ++potential_promotions;
        }
    }
    promotions.close();
    if (!promotions) throw std::runtime_error("failed to write promotion CSV");

    if (fs::exists(config.ranges_dir)) {
        throw std::runtime_error("ranges directory exists; refusing overwrite");
    }
    fs::create_directories(config.ranges_dir);
    RefuseExisting(config.selectivity_output);
    std::ofstream selectivity(config.selectivity_output);
    selectivity << "target_ratio,query_id,target_count,actual_count,"
                   "absolute_error,relative_error,eligible_fraction,"
                   "a0_lower,a0_upper,a0_width,a1_lower,a1_upper,a1_width,"
                   "a1_marginal_coverage,a2_lower,a2_upper,a2_width,"
                   "a2_marginal_coverage,logical_cells_intersected,"
                   "nonempty_cells_intersected\n";
    constexpr std::array<double, 3U> ratios{0.01, 0.08, 0.64};
    constexpr std::array<std::uint32_t, 3U> offsets{0U, 3U, 6U};
    for (std::size_t ratio_index = 0U; ratio_index < ratios.size();
         ++ratio_index) {
        const auto frozen_path = fs::path(config.frozen_ranges_dir) /
            multi_attr::BuildWorkloadFileName(
                ratios[ratio_index], config.query_k, config.query_count,
                attributes.size(), attributes.dim(),
                multi_attr::WorkloadFileKind::Ranges);
        const auto frozen = multi_attr::LoadRanges(
            frozen_path.string(), attributes.dim());
        if (frozen.size() != config.query_count) {
            throw std::runtime_error("frozen RANGE query count mismatch");
        }
        const auto ranges = multi_attr::GenerateDistributionMatchedRanges(
            attributes, frozen, ratios[ratio_index],
            config.seed + offsets[ratio_index]);
        const auto path = fs::path(config.ranges_dir) /
            multi_attr::BuildWorkloadFileName(
                ratios[ratio_index], config.query_k, config.query_count,
                attributes.size(), attributes.dim(),
                multi_attr::WorkloadFileKind::Ranges);
        multi_attr::SaveRanges(path.string(), ranges, attributes.dim());
        for (std::size_t query = 0U; query < ranges.size(); ++query) {
            if (ranges[query][0U] != frozen[query][0U]) {
                throw std::runtime_error(
                    "distribution-matched audit modified frozen attr0 bounds");
            }
            const auto eligible = multi_attr::CountEligible(attributes, ranges[query]);
            const auto target = static_cast<std::size_t>(std::llround(
                ratios[ratio_index] * static_cast<double>(attributes.size())));
            const auto absolute_error = eligible > target
                ? eligible - target : target - eligible;
            std::array<std::size_t, 2U> marginal_counts{0U, 0U};
            for (std::size_t label = 0U; label < attributes.size(); ++label) {
                for (std::uint32_t dimension = 1U; dimension < 3U; ++dimension) {
                    const auto value = attributes.get(label, dimension);
                    marginal_counts[dimension - 1U] +=
                        value >= ranges[query][dimension].first &&
                        value <= ranges[query][dimension].second;
                }
            }
            std::size_t logical_touched = 0U;
            std::size_t nonempty_touched = 0U;
            for (std::size_t cell = 0U; cell < cell_count; ++cell) {
                if (layout.intersects(cell, ranges[query])) {
                    ++logical_touched;
                    nonempty_touched += final_occupancy[cell] > 0U;
                }
            }
            selectivity << std::fixed << std::setprecision(2)
                        << ratios[ratio_index] << ',' << query << ','
                        << target << ',' << eligible << ',' << absolute_error
                        << ',' << std::setprecision(12)
                        << static_cast<double>(absolute_error) /
                               static_cast<double>(target)
                        << ','
                        << static_cast<double>(eligible) /
                               static_cast<double>(attributes.size())
                        << ',' << ranges[query][0U].first
                        << ',' << ranges[query][0U].second
                        << ',' << static_cast<std::int64_t>(ranges[query][0U].second) -
                                      ranges[query][0U].first + 1
                        << ',' << ranges[query][1U].first
                        << ',' << ranges[query][1U].second
                        << ',' << static_cast<std::int64_t>(ranges[query][1U].second) -
                                      ranges[query][1U].first + 1
                        << ',' << static_cast<double>(marginal_counts[0U]) /
                                      static_cast<double>(attributes.size())
                        << ',' << ranges[query][2U].first
                        << ',' << ranges[query][2U].second
                        << ',' << static_cast<std::int64_t>(ranges[query][2U].second) -
                                      ranges[query][2U].first + 1
                        << ',' << static_cast<double>(marginal_counts[1U]) /
                                      static_cast<double>(attributes.size())
                        << ',' << logical_touched << ',' << nonempty_touched
                        << '\n';
        }
    }
    selectivity.close();
    if (!selectivity) throw std::runtime_error("failed to write selectivity CSV");
    std::cout << "[Phase8Audit] TotalCells=" << cell_count
              << " PotentialPromotionCells=" << potential_promotions
              << " QueryCount=" << config.query_count << '\n';
}

}  // namespace

int main(int argc, char **argv) {
    try {
        Run(Parse(argc, argv));
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }
}
