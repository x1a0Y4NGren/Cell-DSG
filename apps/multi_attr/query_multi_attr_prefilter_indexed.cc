#include "data_wrapper.h"
#include "multi_attr/attribute_range_index.h"
#include "multi_attr/attribute_store.h"
#include "multi_attr/multi_attribute_workload.h"
#include "reader.h"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <system_error>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {

struct Config {
    std::string dataset;
    std::uint32_t data_size = 0;
    std::string dataset_path;
    std::string query_path;
    std::string attrs_path;
    std::uint32_t attr_dim = 0;
    std::uint32_t query_num = 0;
    std::uint32_t query_k = 0;
    std::string groundtruth_root;
};

struct VectorShape {
    std::uint32_t count = 0;
    std::uint32_t dimension = 0;
};

void PrintUsage(const char *program) {
    std::cout
        << "Usage: " << program
        << " -dataset NAME -N DATA_SIZE -dataset_path DATA -query_path QUERIES"
           " -attrs_path ATTRS -attr_dim DIM -query_num NUM -query_k TOPK"
           " -groundtruth_root DIR\n";
}

std::string RequireValue(int &index, int argc, char **argv,
                         const std::string &flag) {
    if (index + 1 >= argc) {
        throw std::invalid_argument(flag + " requires a value");
    }
    return argv[++index];
}

std::uint32_t ParsePositiveUint32(const std::string &text,
                                  const std::string &flag) {
    if (text.empty()) {
        throw std::invalid_argument(flag +
                                    " requires an ASCII unsigned integer");
    }
    for (const char character : text) {
        if (character < '0' || character > '9') {
            throw std::invalid_argument(
                flag + " requires an ASCII unsigned integer");
        }
    }

    std::uint32_t value = 0;
    const auto parsed =
        std::from_chars(text.data(), text.data() + text.size(), value);
    if (parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size() ||
        value == 0) {
        throw std::invalid_argument(flag + " is out of range");
    }
    return value;
}

Config ParseArguments(int argc, char **argv) {
    Config config;
    std::unordered_set<std::string> supplied;
    const std::unordered_set<std::string> known_flags{
        "-dataset",   "-N",         "-dataset_path", "-query_path",
        "-attrs_path", "-attr_dim", "-query_num",    "-query_k",
        "-groundtruth_root"};

    for (int index = 1; index < argc; ++index) {
        const std::string flag = argv[index];
        if (flag == "-h" || flag == "--help") {
            PrintUsage(argv[0]);
            std::exit(0);
        }
        if (known_flags.count(flag) == 0) {
            throw std::invalid_argument("unknown flag: " + flag);
        }
        if (!supplied.insert(flag).second) {
            throw std::invalid_argument("duplicate flag: " + flag);
        }

        const auto value = RequireValue(index, argc, argv, flag);
        if (flag == "-dataset") {
            config.dataset = value;
        } else if (flag == "-N") {
            config.data_size = ParsePositiveUint32(value, flag);
        } else if (flag == "-dataset_path") {
            config.dataset_path = value;
        } else if (flag == "-query_path") {
            config.query_path = value;
        } else if (flag == "-attrs_path") {
            config.attrs_path = value;
        } else if (flag == "-attr_dim") {
            config.attr_dim = ParsePositiveUint32(value, flag);
        } else if (flag == "-query_num") {
            config.query_num = ParsePositiveUint32(value, flag);
        } else if (flag == "-query_k") {
            config.query_k = ParsePositiveUint32(value, flag);
        } else {
            config.groundtruth_root = value;
        }
    }

    for (const auto &flag : known_flags) {
        if (supplied.count(flag) == 0) {
            throw std::invalid_argument("missing required flag: " + flag);
        }
    }

    const auto dataset_component = std::filesystem::path(config.dataset);
    if (config.dataset.empty() || config.dataset == "." ||
        config.dataset == ".." || dataset_component.is_absolute() ||
        config.dataset.find('/') != std::string::npos ||
        config.dataset.find('\\') != std::string::npos) {
        throw std::invalid_argument(
            "dataset must be one safe relative path component");
    }
    if (config.dataset_path.empty() || config.query_path.empty() ||
        config.attrs_path.empty() || config.groundtruth_root.empty()) {
        throw std::invalid_argument("paths must not be empty");
    }
    if (config.query_k > config.data_size) {
        throw std::invalid_argument("-query_k must not exceed -N");
    }
    return config;
}

VectorShape InspectVectorFile(const std::string &path,
                              const std::string &description) {
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        throw std::runtime_error("failed to open " + description +
                                 " file: " + path);
    }

    VectorShape shape;
    if (!input.read(reinterpret_cast<char *>(&shape.count),
                    sizeof(shape.count)) ||
        !input.read(reinterpret_cast<char *>(&shape.dimension),
                    sizeof(shape.dimension))) {
        throw std::runtime_error("failed to read " + description +
                                 " vector header");
    }
    if (shape.dimension == 0) {
        throw std::runtime_error(description +
                                 " vector dimension must be positive");
    }

    constexpr std::uintmax_t header_size = 2U * sizeof(std::uint32_t);
    const auto count = static_cast<std::uintmax_t>(shape.count);
    const auto dimension = static_cast<std::uintmax_t>(shape.dimension);
    if (count > (std::numeric_limits<std::uintmax_t>::max() - header_size) /
                    dimension / sizeof(float)) {
        throw std::runtime_error(description + " vector shape is too large");
    }
    const auto expected_size = header_size + count * dimension * sizeof(float);
    std::error_code error;
    const auto actual_size = std::filesystem::file_size(path, error);
    if (error || actual_size != expected_size) {
        throw std::runtime_error(description +
                                 " vector payload does not match its shape");
    }
    return shape;
}

std::filesystem::path WorkloadDirectory(const Config &config) {
    return std::filesystem::path(config.groundtruth_root) / config.dataset /
           ("A" + std::to_string(config.attr_dim));
}

void ValidateGroundtruth(const FlatVectors<int> &groundtruth,
                         const Config &config) {
    if (groundtruth.size() != config.query_num ||
        groundtruth.dim() != config.query_k) {
        throw std::runtime_error(
            "workload groundtruth shape does not match query configuration");
    }
    for (std::size_t query_id = 0; query_id < groundtruth.size(); ++query_id) {
        for (std::size_t neighbor = 0; neighbor < groundtruth.dim();
             ++neighbor) {
            const int label = groundtruth(query_id, neighbor);
            if (label < 0 ||
                static_cast<std::uint32_t>(label) >= config.data_size) {
                throw std::runtime_error(
                    "workload neighbor label is outside the dataset");
            }
        }
    }
}

std::vector<int> RankExact(const FlatVectors<float> &points,
                           const float *query,
                           const std::vector<unsigned> &candidates,
                           std::size_t topk) {
    std::vector<std::pair<float, int>> scored;
    scored.reserve(candidates.size());
    for (const unsigned label : candidates) {
        float distance = 0.0F;
        for (std::size_t dimension = 0; dimension < points.dim();
             ++dimension) {
            const float delta = points[label][dimension] - query[dimension];
            distance += delta * delta;
        }
        scored.emplace_back(distance, static_cast<int>(label));
    }
    std::sort(scored.begin(), scored.end());
    if (scored.size() > topk) {
        scored.resize(topk);
    }

    std::vector<int> labels;
    labels.reserve(scored.size());
    for (const auto &[distance, label] : scored) {
        static_cast<void>(distance);
        labels.push_back(label);
    }
    return labels;
}

bool Evaluate(const Config &config) {
    const auto point_shape = InspectVectorFile(config.dataset_path, "point");
    const auto query_shape = InspectVectorFile(config.query_path, "query");
    if (point_shape.count != config.data_size) {
        throw std::runtime_error("point count does not match -N");
    }
    if (query_shape.count < config.query_num) {
        throw std::runtime_error(
            "query file contains fewer vectors than -query_num");
    }
    if (point_shape.dimension != query_shape.dimension) {
        throw std::runtime_error("point and query dimensions do not match");
    }

    const auto attributes = multi_attr::AttributeStore::load(config.attrs_path);
    if (attributes.size() != config.data_size) {
        throw std::runtime_error("attribute count does not match -N");
    }
    if (attributes.dim() != config.attr_dim) {
        throw std::runtime_error(
            "attribute dimension does not match -attr_dim");
    }

    FlatVectors<float> points;
    FlatVectors<float> queries;
    ReadBinaryVectors(config.dataset_path, points, config.data_size);
    ReadBinaryVectors(config.query_path, queries, config.query_num);
    if (points.size() != config.data_size ||
        points.dim() != point_shape.dimension) {
        throw std::runtime_error(
            "loaded point shape does not match its header");
    }
    if (queries.size() != config.query_num ||
        queries.dim() != query_shape.dimension) {
        throw std::runtime_error(
            "loaded query shape does not match the requested shape");
    }

    const multi_attr::AttributeRangeIndex index(attributes);
    bool exact_for_all_ratios = true;
    const auto workload_dir = WorkloadDirectory(config);
    for (const double ratio : DataWrapper::kRangeRatios) {
        const auto range_path =
            workload_dir /
            multi_attr::BuildWorkloadFileName(
                ratio, config.query_k, config.query_num, config.data_size,
                config.attr_dim, multi_attr::WorkloadFileKind::Ranges);
        const auto neighbors_path =
            workload_dir /
            multi_attr::BuildWorkloadFileName(
                ratio, config.query_k, config.query_num, config.data_size,
                config.attr_dim, multi_attr::WorkloadFileKind::Neighbors);
        const auto ranges =
            multi_attr::LoadRanges(range_path.string(), config.attr_dim);
        const auto groundtruth =
            multi_attr::LoadNeighbors(neighbors_path.string(), config.query_k);
        if (ranges.size() != config.query_num) {
            throw std::runtime_error(
                "workload range count does not match -query_num");
        }
        ValidateGroundtruth(groundtruth, config);

        double recall_sum = 0.0;
        std::uint64_t primary_sum = 0;
        std::uint64_t final_sum = 0;
        std::uint32_t incomplete = 0;
        std::chrono::steady_clock::duration elapsed{};
        for (std::size_t query_id = 0; query_id < config.query_num;
             ++query_id) {
            const auto started = std::chrono::steady_clock::now();
            const auto filtered =
                index.filter(attributes, ranges[query_id]);
            const auto labels = RankExact(
                points, queries[query_id], filtered.labels, config.query_k);
            const auto stopped = std::chrono::steady_clock::now();

            elapsed += stopped - started;
            recall_sum += multi_attr::RecallAtK(
                groundtruth[query_id], config.query_k, labels);
            primary_sum +=
                static_cast<std::uint64_t>(filtered.primary_candidate_count);
            final_sum +=
                static_cast<std::uint64_t>(filtered.final_candidate_count);
            incomplete += labels.size() < config.query_k ? 1U : 0U;
        }

        const auto query_count = static_cast<double>(config.query_num);
        const double average_recall = recall_sum / query_count;
        const double total_milliseconds =
            std::chrono::duration<double, std::milli>(elapsed).count();
        const double latency_milliseconds = total_milliseconds / query_count;
        const double qps = total_milliseconds > 0.0
                               ? query_count * 1000.0 / total_milliseconds
                               : 0.0;
        const double average_primary =
            static_cast<double>(primary_sum) / query_count;
        const double average_final =
            static_cast<double>(final_sum) / query_count;

        std::cout << std::fixed << std::setprecision(4)
                  << "[MA-Prefilter-Indexed][Range ratio " << ratio * 100.0
                  << "%] Recall=" << average_recall << std::setprecision(6)
                  << " Latency=" << latency_milliseconds << " ms"
                  << std::setprecision(2) << " QPS=" << qps
                  << std::setprecision(4)
                  << " AvgPrimaryCandidateCount=" << average_primary
                  << " AvgFinalCandidateCount=" << average_final
                  << " IncompleteQueryCount=" << incomplete << '\n';
        if (std::abs(average_recall - 1.0) > 1e-12) {
            exact_for_all_ratios = false;
        }
    }
    return exact_for_all_ratios;
}

}  // namespace

int main(int argc, char **argv) {
    try {
        const auto config = ParseArguments(argc, argv);
        return Evaluate(config) ? 0 : 1;
    } catch (const std::exception &error) {
        std::cerr << "Error: " << error.what() << '\n';
        PrintUsage(argv[0]);
        return 1;
    }
}
