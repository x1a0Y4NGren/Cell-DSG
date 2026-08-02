#include "data_wrapper.h"
#include "multi_attr/attribute_store.h"
#include "multi_attr/dynamic_label_split.h"
#include "multi_attr/multi_attribute_workload.h"
#include "reader.h"

#include <algorithm>
#include <charconv>
#include <chrono>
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
    std::string initial_labels_path;
    std::string remaining_labels_path;
    std::string groundtruth_root;
    std::uint32_t query_num = 0;
    std::uint32_t query_k = 0;
};

struct VectorShape {
    std::uint32_t count = 0;
    std::uint32_t dimension = 0;
};

struct LoadedWorkload {
    double ratio = 0.0;
    std::vector<multi_attr::MultiAttributeBounds> ranges;
    FlatVectors<int> groundtruth;
};

void PrintUsage(const char *program) {
    std::cout << "Usage: " << program
              << " -dataset NAME -N DATA_SIZE -dataset_path DATA"
                 " -query_path QUERIES -attrs_path ATTRS -attr_dim DIM"
                 " -initial_labels_path INITIAL -remaining_labels_path REMAINING"
                 " -groundtruth_root DIR -query_num NUM -query_k TOPK\n";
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
        throw std::invalid_argument(flag + " requires an unsigned integer");
    }
    std::uint32_t value = 0;
    const auto parsed = std::from_chars(text.data(), text.data() + text.size(), value);
    if (parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size() ||
        value == 0U) {
        throw std::invalid_argument(flag + " is out of range");
    }
    return value;
}

bool IsSafeDatasetComponent(const std::string &dataset) {
    const auto path = std::filesystem::path(dataset);
    return !dataset.empty() && dataset != "." && dataset != ".." &&
           !path.is_absolute() && dataset.find('/') == std::string::npos &&
           dataset.find('\\') == std::string::npos;
}

Config ParseArguments(int argc, char **argv) {
    Config config;
    std::unordered_set<std::string> supplied;
    const std::unordered_set<std::string> known_flags{
        "-dataset", "-N", "-dataset_path", "-query_path", "-attrs_path",
        "-attr_dim", "-initial_labels_path", "-remaining_labels_path",
        "-groundtruth_root", "-query_num", "-query_k",
    };
    for (int index = 1; index < argc; ++index) {
        const std::string flag = argv[index];
        if (flag == "-h" || flag == "--help") {
            PrintUsage(argv[0]);
            std::exit(0);
        }
        if (known_flags.count(flag) == 0U) {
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
        } else if (flag == "-initial_labels_path") {
            config.initial_labels_path = value;
        } else if (flag == "-remaining_labels_path") {
            config.remaining_labels_path = value;
        } else if (flag == "-groundtruth_root") {
            config.groundtruth_root = value;
        } else if (flag == "-query_num") {
            config.query_num = ParsePositiveUint32(value, flag);
        } else {
            config.query_k = ParsePositiveUint32(value, flag);
        }
    }
    for (const auto &flag : known_flags) {
        if (supplied.count(flag) == 0U) {
            throw std::invalid_argument("missing required flag: " + flag);
        }
    }
    if (!IsSafeDatasetComponent(config.dataset)) {
        throw std::invalid_argument("dataset must be one safe path component");
    }
    if (config.dataset_path.empty() || config.query_path.empty() ||
        config.attrs_path.empty() || config.initial_labels_path.empty() ||
        config.remaining_labels_path.empty() || config.groundtruth_root.empty()) {
        throw std::invalid_argument("paths must not be empty");
    }
    if (config.attr_dim < 2U) {
        throw std::invalid_argument("-attr_dim must be at least 2");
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
        throw std::runtime_error("failed to open " + description + " file: " + path);
    }
    VectorShape shape;
    if (!input.read(reinterpret_cast<char *>(&shape.count), sizeof(shape.count)) ||
        !input.read(reinterpret_cast<char *>(&shape.dimension), sizeof(shape.dimension))) {
        throw std::runtime_error("failed to read " + description + " vector header");
    }
    if (shape.count == 0U || shape.dimension == 0U) {
        throw std::runtime_error(description + " vector shape must be positive");
    }
    constexpr std::uintmax_t header_size = 2U * sizeof(std::uint32_t);
    const auto count = static_cast<std::uintmax_t>(shape.count);
    const auto dimension = static_cast<std::uintmax_t>(shape.dimension);
    if (count > (std::numeric_limits<std::uintmax_t>::max() - header_size) /
                    dimension / sizeof(float)) {
        throw std::runtime_error(description + " vector shape is too large");
    }
    const auto expected = header_size + count * dimension * sizeof(float);
    std::error_code error;
    const auto actual = std::filesystem::file_size(path, error);
    if (error || actual != expected) {
        throw std::runtime_error(description + " vector payload does not match shape");
    }
    return shape;
}

std::filesystem::path WorkloadDirectory(const Config &config) {
    return std::filesystem::path(config.groundtruth_root) / config.dataset /
           ("A" + std::to_string(config.attr_dim));
}

std::vector<LoadedWorkload> LoadWorkloads(const Config &config) {
    std::vector<LoadedWorkload> workloads;
    const auto directory = WorkloadDirectory(config);
    for (const double ratio : DataWrapper::kRangeRatios) {
        LoadedWorkload workload;
        workload.ratio = ratio;
        workload.ranges = multi_attr::LoadRanges(
            (directory / multi_attr::BuildWorkloadFileName(
                             ratio, config.query_k, config.query_num,
                             config.data_size, config.attr_dim,
                             multi_attr::WorkloadFileKind::Ranges))
                .string(),
            config.attr_dim);
        workload.groundtruth = multi_attr::LoadNeighbors(
            (directory / multi_attr::BuildWorkloadFileName(
                             ratio, config.query_k, config.query_num,
                             config.data_size, config.attr_dim,
                             multi_attr::WorkloadFileKind::Neighbors))
                .string(),
            config.query_k);
        if (workload.ranges.size() != config.query_num ||
            workload.groundtruth.size() != config.query_num) {
            throw std::runtime_error("workload query count mismatch");
        }
        for (std::size_t query_id = 0; query_id < workload.groundtruth.size();
             ++query_id) {
            for (std::size_t rank = 0; rank < workload.groundtruth.dim(); ++rank) {
                const int label = workload.groundtruth(query_id, rank);
                if (label < 0 || static_cast<std::uint32_t>(label) >= config.data_size) {
                    throw std::runtime_error("groundtruth label is out of range");
                }
            }
        }
        workloads.push_back(std::move(workload));
    }
    return workloads;
}

float SquaredL2(const float *left, const float *right, std::size_t dimension) {
    float distance = 0.0F;
    for (std::size_t dim = 0; dim < dimension; ++dim) {
        const float difference = left[dim] - right[dim];
        distance += difference * difference;
    }
    return distance;
}

void InsertAndEvaluate(const Config &config) {
    const auto point_shape = InspectVectorFile(config.dataset_path, "point");
    const auto query_shape = InspectVectorFile(config.query_path, "query");
    if (point_shape.count != config.data_size || query_shape.count < config.query_num ||
        point_shape.dimension != query_shape.dimension) {
        throw std::runtime_error("point/query vector shape mismatch");
    }
    const auto attributes = multi_attr::AttributeStore::load(config.attrs_path);
    if (attributes.size() != config.data_size || attributes.dim() != config.attr_dim) {
        throw std::runtime_error("attribute shape mismatch");
    }
    const auto split = multi_attr::LoadAndValidateDynamicLabelSplit(
        config.initial_labels_path, config.remaining_labels_path, config.data_size);

    FlatVectors<float> points;
    FlatVectors<float> queries;
    ReadBinaryVectors(config.dataset_path, points, config.data_size);
    ReadBinaryVectors(config.query_path, queries, config.query_num);
    if (points.size() != config.data_size || points.dim() != point_shape.dimension ||
        queries.size() != config.query_num || queries.dim() != query_shape.dimension) {
        throw std::runtime_error("loaded vector shape mismatch");
    }
    const auto workloads = LoadWorkloads(config);

    std::vector<std::uint8_t> indexed(config.data_size, 0U);
    for (const auto label : split.initial_labels) {
        indexed[label] = 1U;
    }
    std::cout << "[DynamicExactScan][BuildContext] InitialSize="
              << split.initial_labels.size() << " RemainingSize="
              << split.remaining_labels.size() << '\n';

    const auto insert_started = std::chrono::steady_clock::now();
    for (const auto label : split.remaining_labels) {
        indexed[label] = 1U;
    }
    const auto insert_stopped = std::chrono::steady_clock::now();
    if (std::find(indexed.begin(), indexed.end(), 0U) != indexed.end()) {
        throw std::runtime_error("post-insertion exact label set is incomplete");
    }
    const double insert_ms = std::chrono::duration<double, std::milli>(
                                 insert_stopped - insert_started)
                                 .count();
    const double insert_qps = insert_ms > 0.0
        ? static_cast<double>(split.remaining_labels.size()) * 1000.0 / insert_ms
        : 0.0;
    std::cout << std::fixed << std::setprecision(6)
              << "[DynamicExactScan][Insert] InsertTimeMs=" << insert_ms
              << " InsertQPS=" << insert_qps
              << " InsertedCount=" << split.remaining_labels.size() << '\n';

    for (const auto &workload : workloads) {
        double recall_sum = 0.0;
        std::uint64_t scanned_sum = 0U;
        std::uint64_t returned_sum = 0U;
        std::uint32_t incomplete = 0U;
        std::chrono::steady_clock::duration elapsed{};
        for (std::size_t query_id = 0; query_id < config.query_num; ++query_id) {
            const auto started = std::chrono::steady_clock::now();
            std::vector<std::pair<float, unsigned>> scored;
            for (unsigned label = 0; label < config.data_size; ++label) {
                if (indexed[label] == 0U) {
                    continue;
                }
                ++scanned_sum;
                if (!attributes.satisfies(label, workload.ranges[query_id])) {
                    continue;
                }
                scored.emplace_back(
                    SquaredL2(points[label], queries[query_id], points.dim()), label);
            }
            std::sort(scored.begin(), scored.end());
            if (scored.size() > config.query_k) {
                scored.resize(config.query_k);
            }
            std::vector<int> labels;
            labels.reserve(scored.size());
            for (const auto &candidate : scored) {
                labels.push_back(static_cast<int>(candidate.second));
            }
            const auto stopped = std::chrono::steady_clock::now();
            elapsed += stopped - started;
            recall_sum += multi_attr::RecallAtK(
                workload.groundtruth[query_id], config.query_k, labels);
            returned_sum += labels.size();
            incomplete += labels.size() < config.query_k ? 1U : 0U;
        }
        const double query_count = static_cast<double>(config.query_num);
        const double total_ms =
            std::chrono::duration<double, std::milli>(elapsed).count();
        const double latency = total_ms / query_count;
        const double qps = total_ms > 0.0 ? query_count * 1000.0 / total_ms : 0.0;
        std::cout << std::fixed << std::setprecision(4)
                  << "[DynamicExactScan][Query] RangeRatio=" << workload.ratio * 100.0
                  << " QueryRecall=" << recall_sum / query_count
                  << std::setprecision(6) << " QueryQPS=" << qps
                  << " QueryLatencyMs=" << latency << std::setprecision(4)
                  << " AvgCandidateCount="
                  << static_cast<double>(scanned_sum) / query_count
                  << " AvgReturnedAfterFilter="
                  << static_cast<double>(returned_sum) / query_count
                  << " IncompleteQueryCount=" << incomplete << '\n';
    }
}

}  // namespace

int main(int argc, char **argv) {
    try {
        InsertAndEvaluate(ParseArguments(argc, argv));
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "Error: " << error.what() << '\n';
        PrintUsage(argv[0]);
        return 1;
    }
}
