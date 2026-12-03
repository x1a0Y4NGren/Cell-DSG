#include "data_wrapper.h"
#include "multi_attr/attribute_store.h"
#include "multi_attr/cell_dsg.h"
#include "multi_attr/cell_partition_layout.h"
#include "reader.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {
namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

struct Config {
    std::string dataset;
    std::string data_path;
    std::string attrs_path;
    fs::path output_csv;
    fs::path scratch_root;
    std::size_t point_count = 0U;
    std::uint32_t segments = 4U;
    std::size_t min_cell_size = 64U;
    std::uint32_t dsg_k = 16U;
    std::uint32_t dsg_ef_construction = 200U;
    std::uint32_t dsg_ef_max = 500U;
    float dsg_alpha = 1.2F;
    std::uint32_t seed = 2025U;
    std::size_t warmup_repetitions = 5U;
    std::size_t timed_repetitions = 50U;
};

struct Row {
    std::size_t repetition = 0U;
    std::size_t event_index = 0U;
    unsigned label = 0U;
    std::uint64_t cell_id = 0U;
    std::size_t size_before = 0U;
    std::size_t size_after = 0U;
    std::string representation_before;
    std::string representation_after;
    bool transition = false;
    std::uint64_t latency_ns = 0U;
};

std::uint64_t Unsigned(const std::string &value, const std::string &flag,
                       bool positive = true) {
    if (value.empty()) throw std::invalid_argument("invalid " + flag);
    std::size_t parsed = 0U;
    const auto result = std::stoull(value, &parsed);
    if (parsed != value.size() || (positive && result == 0U)) {
        throw std::invalid_argument("invalid " + flag);
    }
    return result;
}

float PositiveFloat(const std::string &value, const std::string &flag) {
    std::size_t parsed = 0U;
    const auto result = std::stof(value, &parsed);
    if (parsed != value.size() || !(result > 0.0F)) {
        throw std::invalid_argument("invalid " + flag);
    }
    return result;
}

Config Parse(int argc, char **argv) {
    const std::unordered_set<std::string> known{
        "--dataset", "--data", "--attrs", "--point-count", "--output-csv",
        "--scratch-root", "--segments-per-attr", "--min-cell-size", "--dsg-k",
        "--dsg-ef-construction", "--dsg-ef-max", "--dsg-alpha", "--seed",
        "--warmup-repetitions", "--timed-repetitions"};
    std::unordered_map<std::string, std::string> values;
    for (int index = 1; index < argc; ++index) {
        const std::string flag = argv[index];
        if (flag == "--help") {
            std::cout
                << "Usage: " << argv[0]
                << " --dataset NAME --data DATA --attrs ATTR --point-count N"
                   " --output-csv CSV --scratch-root DIR"
                   " [--segments-per-attr 4] [--min-cell-size 64]"
                   " [--dsg-k 16] [--dsg-ef-construction 200]"
                   " [--dsg-ef-max 500] [--dsg-alpha 1.2] [--seed 2025]"
                   " [--warmup-repetitions 5] [--timed-repetitions 50]\n";
            std::exit(0);
        }
        if (!known.count(flag) || !values.emplace(flag, "").second ||
            index + 1 >= argc) {
            throw std::invalid_argument("unknown, duplicate, or valueless flag: " + flag);
        }
        values.at(flag) = argv[++index];
    }
    for (const auto *flag : {"--dataset", "--data", "--attrs", "--point-count",
                             "--output-csv", "--scratch-root"}) {
        if (!values.count(flag)) throw std::invalid_argument("missing flag: " + std::string(flag));
    }
    Config config;
    config.dataset = values.at("--dataset");
    config.data_path = values.at("--data");
    config.attrs_path = values.at("--attrs");
    config.point_count = Unsigned(values.at("--point-count"), "--point-count");
    config.output_csv = values.at("--output-csv");
    config.scratch_root = values.at("--scratch-root");
    const auto set_unsigned = [&](const char *flag, auto &destination, bool positive = true) {
        if (values.count(flag)) {
            const auto parsed = Unsigned(values.at(flag), flag, positive);
            if (parsed > static_cast<std::uint64_t>(
                             std::numeric_limits<std::decay_t<decltype(destination)>>::max())) {
                throw std::invalid_argument("value is too large: " + std::string(flag));
            }
            destination = static_cast<std::decay_t<decltype(destination)>>(parsed);
        }
    };
    set_unsigned("--segments-per-attr", config.segments);
    set_unsigned("--min-cell-size", config.min_cell_size);
    set_unsigned("--dsg-k", config.dsg_k);
    set_unsigned("--dsg-ef-construction", config.dsg_ef_construction);
    set_unsigned("--dsg-ef-max", config.dsg_ef_max);
    set_unsigned("--seed", config.seed, false);
    set_unsigned("--warmup-repetitions", config.warmup_repetitions, false);
    set_unsigned("--timed-repetitions", config.timed_repetitions);
    if (values.count("--dsg-alpha")) {
        config.dsg_alpha = PositiveFloat(values.at("--dsg-alpha"), "--dsg-alpha");
    }
    if (config.min_cell_size < 5U || config.point_count <= config.min_cell_size + 8U ||
        config.output_csv.empty() || config.scratch_root.empty()) {
        throw std::invalid_argument("promotion benchmark configuration is inconsistent");
    }
    return config;
}

const multi_attr::CellDsgCellOccupancy &TargetCell(
    const multi_attr::CellDsgDiagnostics &diagnostics, std::uint64_t cell_id) {
    const auto found = std::find_if(
        diagnostics.cell_occupancy.begin(), diagnostics.cell_occupancy.end(),
        [cell_id](const auto &cell) { return cell.cell_id == cell_id; });
    if (found == diagnostics.cell_occupancy.end()) {
        throw std::runtime_error("target cell disappeared from diagnostics");
    }
    return *found;
}

std::pair<std::uint64_t, std::vector<unsigned>> SelectTargetLabels(
    const multi_attr::AttributeStore &attributes, std::uint32_t segments,
    std::size_t required) {
    const auto layout = multi_attr::CellPartitionLayout::build(attributes, segments);
    std::map<std::uint64_t, std::vector<unsigned>> labels;
    for (std::size_t label = 0; label < attributes.size(); ++label) {
        labels[layout.cellId(attributes, label)].push_back(static_cast<unsigned>(label));
    }
    const auto selected = std::max_element(
        labels.begin(), labels.end(), [](const auto &left, const auto &right) {
            if (left.second.size() != right.second.size()) {
                return left.second.size() < right.second.size();
            }
            return left.first > right.first;
        });
    if (selected == labels.end() || selected->second.size() < required) {
        throw std::runtime_error("no logical cell has enough labels for the benchmark");
    }
    auto result = selected->second;
    result.resize(required);
    return {selected->first, std::move(result)};
}

std::vector<Row> Benchmark(const Config &config, DataWrapper &data,
                           const multi_attr::AttributeStore &attributes) {
    const std::size_t initial_size = config.min_cell_size - 4U;
    const std::size_t final_size = config.min_cell_size + 8U;
    const auto [target_cell, selected] = SelectTargetLabels(
        attributes, config.segments, final_size);
    std::vector<unsigned> initial(selected.begin(), selected.begin() +
        static_cast<std::ptrdiff_t>(initial_size));
    std::vector<unsigned char> is_initial(config.point_count, 0U);
    for (const auto label : initial) is_initial[label] = 1U;
    std::vector<unsigned> remaining;
    remaining.reserve(config.point_count - initial.size());
    for (std::size_t label = 0; label < config.point_count; ++label) {
        if (is_initial[label] == 0U) remaining.push_back(static_cast<unsigned>(label));
    }

    if (fs::exists(config.scratch_root)) {
        throw std::runtime_error("scratch root exists; refusing overwrite");
    }
    fs::create_directories(config.scratch_root);
    std::vector<Row> rows;
    const auto total_repetitions = config.warmup_repetitions + config.timed_repetitions;
    for (std::size_t iteration = 0; iteration < total_repetitions; ++iteration) {
        const auto directory = config.scratch_root / ("repeat_" + std::to_string(iteration));
        {
            multi_attr::CellDsgBuildOptions options;
            options.segments_per_attr = config.segments;
            options.min_cell_size = config.min_cell_size;
            options.dsg_k = config.dsg_k;
            options.ef_construction = config.dsg_ef_construction;
            options.ef_max = config.dsg_ef_max;
            options.alpha = config.dsg_alpha;
            options.seed = config.seed;
            (void)multi_attr::CellDSGIndex::buildSubsetAndSave(
                data, attributes, directory.string(), options, initial);
            auto index = multi_attr::CellDSGIndex::loadDynamic(
                &data, attributes, directory.string(), config.segments);
            index.prepareRemainingLabels(remaining);
            std::size_t transition_count = 0U;
            for (std::size_t event = initial_size; event < final_size; ++event) {
                const auto before = TargetCell(index.diagnostics(), target_cell);
                const auto begin = Clock::now();
                const auto result = index.insert(attributes, selected[event]);
                const auto end = Clock::now();
                const auto after = TargetCell(index.diagnostics(), target_cell);
                if (result.cell_id != target_cell || before.cell_size != event ||
                    after.cell_size != event + 1U) {
                    throw std::runtime_error("target cell insertion identity mismatch");
                }
                const bool expected_transition = after.cell_size == config.min_cell_size;
                if (result.brute_to_dsg_transition != expected_transition ||
                    before.representation != (expected_transition ? "exact_list" :
                        (before.cell_size < config.min_cell_size ? "exact_list" : "dsg")) ||
                    after.representation != (after.cell_size < config.min_cell_size ?
                        "exact_list" : "dsg")) {
                    throw std::runtime_error("production promotion threshold mismatch");
                }
                transition_count += result.brute_to_dsg_transition ? 1U : 0U;
                if (iteration >= config.warmup_repetitions) {
                    rows.push_back({iteration - config.warmup_repetitions + 1U,
                        event - initial_size + 1U, selected[event], target_cell,
                        before.cell_size, after.cell_size, before.representation,
                        after.representation, result.brute_to_dsg_transition,
                        static_cast<std::uint64_t>(std::chrono::duration_cast<
                            std::chrono::nanoseconds>(end - begin).count())});
                }
            }
            if (transition_count != 1U || index.bruteToDsgTransitionCount() != 1U) {
                throw std::runtime_error("benchmark did not observe exactly one promotion");
            }
        }
        std::error_code error;
        fs::remove_all(directory, error);
        if (error) throw std::runtime_error("failed to remove repetition scratch directory");
    }
    std::error_code error;
    fs::remove(config.scratch_root, error);
    if (error) throw std::runtime_error("failed to remove empty scratch root");
    return rows;
}

void Write(const Config &config, const std::vector<Row> &rows) {
    if (fs::exists(config.output_csv)) {
        throw std::runtime_error("output exists; refusing overwrite");
    }
    fs::create_directories(fs::absolute(config.output_csv).parent_path());
    const auto temporary = config.output_csv.string() + ".tmp";
    std::ofstream output(temporary, std::ios::trunc);
    if (!output) throw std::runtime_error("failed to create promotion CSV");
    output << "Repetition,EventIndex,Label,CellId,CellSizeBefore,CellSizeAfter,"
              "RepresentationBefore,RepresentationAfter,PromotionEvent,"
              "InsertionLatencyNs,MinCellSize,SegmentsPerAttr,DsgK,"
              "DsgEfConstruction,DsgEfMax,DsgAlpha,TargetCellInitialSize\n";
    output << std::setprecision(9);
    for (const auto &row : rows) {
        output << row.repetition << ',' << row.event_index << ',' << row.label << ','
               << row.cell_id << ',' << row.size_before << ',' << row.size_after << ','
               << row.representation_before << ',' << row.representation_after << ','
               << (row.transition ? "true" : "false") << ',' << row.latency_ns << ','
               << config.min_cell_size << ',' << config.segments << ',' << config.dsg_k
               << ',' << config.dsg_ef_construction << ',' << config.dsg_ef_max << ','
               << config.dsg_alpha << ',' << config.min_cell_size - 4U << '\n';
    }
    output.close();
    if (!output) throw std::runtime_error("failed to write promotion CSV");
    fs::rename(temporary, config.output_csv);
}

}  // namespace

int main(int argc, char **argv) {
    try {
        const auto config = Parse(argc, argv);
        const auto attributes = multi_attr::AttributeStore::load(config.attrs_path);
        if (attributes.size() != config.point_count) {
            throw std::runtime_error("attribute count mismatch");
        }
        DataWrapper data(0, 1, config.dataset, static_cast<int>(config.point_count));
        ReadBinaryVectors(config.data_path, data.nodes,
                          static_cast<std::int64_t>(config.point_count));
        data.data_dim = data.nodes.dim();
        if (data.nodes.size() != config.point_count) {
            throw std::runtime_error("dataset point count mismatch");
        }
        const auto rows = Benchmark(config, data, attributes);
        if (rows.size() != config.timed_repetitions * 12U) {
            throw std::runtime_error("promotion CSV row count mismatch");
        }
        Write(config, rows);
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "promotion benchmark error: " << error.what() << '\n';
        return 1;
    }
}
