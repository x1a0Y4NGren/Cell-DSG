#include "base_hnsw/hnswlib.h"
#include "data_wrapper.h"
#include "multi_attr/attribute_store.h"
#include "multi_attr/candidate_filter.h"
#include "multi_attr/dynamic_label_split.h"
#include "multi_attr/multi_attribute_workload.h"
#include "multi_attr/sha256.h"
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
#include <unordered_map>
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
    std::string split_sidecar_path;
    std::string index_path;
    std::string sidecar_path;
    std::string groundtruth_root;
    std::uint32_t query_num = 0;
    std::uint32_t query_k = 0;
    std::uint32_t search_ef = 0;
    std::uint32_t candidate_pool_size = 0;
    std::uint32_t seed = 0;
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

struct IndexManifest {
    std::uint32_t data_size = 0;
    std::uint32_t seed = 0;
    std::uint32_t M = 0;
    std::uint32_t ef_construction = 0;
    std::uint64_t initial_count = 0;
    std::uint64_t remaining_count = 0;
    std::string initial_sha256;
    std::string remaining_sha256;
    std::uintmax_t index_size_bytes = 0;
    std::string index_sha256;
};

void PrintUsage(const char *program) {
    std::cout << "Usage: " << program
              << " -dataset NAME -N DATA_SIZE -dataset_path DATA"
                 " -query_path QUERIES -attrs_path ATTRS -attr_dim DIM"
                 " -initial_labels_path INITIAL -remaining_labels_path REMAINING"
                 " -split_sidecar_path SPLIT_SIDECAR -index_path INDEX"
                 " -sidecar_path INDEX_SIDECAR -groundtruth_root DIR"
                 " -query_num NUM -query_k K -search_ef EF"
                 " -candidate_pool_size POOL -seed SEED\n";
}

std::string RequireValue(int &index, int argc, char **argv,
                         const std::string &flag) {
    if (index + 1 >= argc) {
        throw std::invalid_argument(flag + " requires a value");
    }
    return argv[++index];
}

std::uint32_t ParseUint32(const std::string &text, const std::string &flag,
                          bool positive) {
    if (text.empty()) {
        throw std::invalid_argument(flag + " requires an unsigned integer");
    }
    std::uint32_t value = 0;
    const auto parsed =
        std::from_chars(text.data(), text.data() + text.size(), value);
    if (parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size() ||
        (positive && value == 0U)) {
        throw std::invalid_argument(flag + " is out of range");
    }
    return value;
}

std::uint64_t ParseUint64(const std::string &text, const std::string &field) {
    if (text.empty()) {
        throw std::runtime_error("empty HNSW sidecar field: " + field);
    }
    std::uint64_t value = 0;
    const auto parsed =
        std::from_chars(text.data(), text.data() + text.size(), value);
    if (parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size()) {
        throw std::runtime_error("invalid HNSW sidecar field: " + field);
    }
    return value;
}

bool IsSafeDataset(const std::string &dataset) {
    const auto path = std::filesystem::path(dataset);
    return !dataset.empty() && dataset != "." && dataset != ".." &&
           !path.is_absolute() && dataset.find('/') == std::string::npos &&
           dataset.find('\\') == std::string::npos;
}

Config ParseArguments(int argc, char **argv) {
    Config config;
    std::unordered_set<std::string> supplied;
    const std::unordered_set<std::string> known{
        "-dataset", "-N", "-dataset_path", "-query_path", "-attrs_path",
        "-attr_dim", "-initial_labels_path", "-remaining_labels_path",
        "-split_sidecar_path", "-index_path", "-sidecar_path",
        "-groundtruth_root", "-query_num", "-query_k", "-search_ef",
        "-candidate_pool_size", "-seed"};
    for (int index = 1; index < argc; ++index) {
        const std::string flag = argv[index];
        if (flag == "-h" || flag == "--help") {
            PrintUsage(argv[0]);
            std::exit(0);
        }
        if (known.count(flag) == 0U) {
            throw std::invalid_argument("unknown flag: " + flag);
        }
        if (!supplied.insert(flag).second) {
            throw std::invalid_argument("duplicate flag: " + flag);
        }
        const auto value = RequireValue(index, argc, argv, flag);
        if (flag == "-dataset") {
            config.dataset = value;
        } else if (flag == "-N") {
            config.data_size = ParseUint32(value, flag, true);
        } else if (flag == "-dataset_path") {
            config.dataset_path = value;
        } else if (flag == "-query_path") {
            config.query_path = value;
        } else if (flag == "-attrs_path") {
            config.attrs_path = value;
        } else if (flag == "-attr_dim") {
            config.attr_dim = ParseUint32(value, flag, true);
        } else if (flag == "-initial_labels_path") {
            config.initial_labels_path = value;
        } else if (flag == "-remaining_labels_path") {
            config.remaining_labels_path = value;
        } else if (flag == "-split_sidecar_path") {
            config.split_sidecar_path = value;
        } else if (flag == "-index_path") {
            config.index_path = value;
        } else if (flag == "-sidecar_path") {
            config.sidecar_path = value;
        } else if (flag == "-groundtruth_root") {
            config.groundtruth_root = value;
        } else if (flag == "-query_num") {
            config.query_num = ParseUint32(value, flag, true);
        } else if (flag == "-query_k") {
            config.query_k = ParseUint32(value, flag, true);
        } else if (flag == "-search_ef") {
            config.search_ef = ParseUint32(value, flag, true);
        } else if (flag == "-candidate_pool_size") {
            config.candidate_pool_size = ParseUint32(value, flag, true);
        } else {
            config.seed = ParseUint32(value, flag, false);
        }
    }
    for (const auto &flag : known) {
        if (supplied.count(flag) == 0U) {
            throw std::invalid_argument("missing required flag: " + flag);
        }
    }
    if (!IsSafeDataset(config.dataset)) {
        throw std::invalid_argument("dataset must be one safe path component");
    }
    if (config.attr_dim < 2U || config.query_k > config.candidate_pool_size ||
        config.candidate_pool_size > config.data_size) {
        throw std::invalid_argument("invalid dimensions or candidate budget");
    }
    return config;
}

VectorShape InspectVectorFile(const std::string &path,
                              const std::string &description) {
    std::ifstream input(path, std::ios::binary);
    VectorShape shape;
    if (!input ||
        !input.read(reinterpret_cast<char *>(&shape.count), sizeof(shape.count)) ||
        !input.read(reinterpret_cast<char *>(&shape.dimension),
                    sizeof(shape.dimension))) {
        throw std::runtime_error("failed to read " + description +
                                 " vector header");
    }
    constexpr std::uintmax_t header = 2U * sizeof(std::uint32_t);
    if (shape.count == 0U || shape.dimension == 0U ||
        static_cast<std::uintmax_t>(shape.count) >
            (std::numeric_limits<std::uintmax_t>::max() - header) /
                shape.dimension / sizeof(float)) {
        throw std::runtime_error("invalid " + description + " vector shape");
    }
    const auto expected = header + static_cast<std::uintmax_t>(shape.count) *
                                       shape.dimension * sizeof(float);
    std::error_code error;
    if (std::filesystem::file_size(path, error) != expected || error) {
        throw std::runtime_error(description +
                                 " vector payload does not match shape");
    }
    return shape;
}

IndexManifest LoadIndexManifest(const std::string &path) {
    const std::vector<std::string> keys{
        "format_version", "method", "N", "seed", "M", "ef_construction",
        "initial_count", "remaining_count", "initial_sha256",
        "remaining_sha256", "index_size_bytes", "index_sha256"};
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        throw std::runtime_error("failed to open HNSW sidecar: " + path);
    }
    std::unordered_map<std::string, std::string> values;
    std::string line;
    std::size_t line_number = 0;
    while (std::getline(input, line)) {
        ++line_number;
        const auto separator = line.find('=');
        if (separator == std::string::npos || separator == 0U ||
            separator + 1U == line.size()) {
            throw std::runtime_error("malformed HNSW sidecar line");
        }
        const auto key = line.substr(0, separator);
        if (line_number > keys.size() || key != keys[line_number - 1U] ||
            !values.emplace(key, line.substr(separator + 1U)).second) {
            throw std::runtime_error("unexpected or duplicate HNSW sidecar field");
        }
    }
    if (line_number != keys.size() || input.bad()) {
        throw std::runtime_error("incomplete HNSW sidecar");
    }
    if (values.at("format_version") != "1" ||
        values.at("method") != "Dynamic-HNSW-PostFiltering") {
        throw std::runtime_error("unsupported HNSW sidecar format or method");
    }
    IndexManifest manifest;
    manifest.data_size = static_cast<std::uint32_t>(
        ParseUint64(values.at("N"), "N"));
    manifest.seed = static_cast<std::uint32_t>(
        ParseUint64(values.at("seed"), "seed"));
    manifest.M = static_cast<std::uint32_t>(ParseUint64(values.at("M"), "M"));
    manifest.ef_construction = static_cast<std::uint32_t>(
        ParseUint64(values.at("ef_construction"), "ef_construction"));
    manifest.initial_count =
        ParseUint64(values.at("initial_count"), "initial_count");
    manifest.remaining_count =
        ParseUint64(values.at("remaining_count"), "remaining_count");
    manifest.initial_sha256 = values.at("initial_sha256");
    manifest.remaining_sha256 = values.at("remaining_sha256");
    manifest.index_size_bytes = static_cast<std::uintmax_t>(
        ParseUint64(values.at("index_size_bytes"), "index_size_bytes"));
    manifest.index_sha256 = values.at("index_sha256");
    return manifest;
}

std::vector<LoadedWorkload> LoadWorkloads(const Config &config) {
    std::vector<LoadedWorkload> workloads;
    const auto directory = std::filesystem::path(config.groundtruth_root) /
                           config.dataset /
                           ("A" + std::to_string(config.attr_dim));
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

void ValidateInitialLabels(const hnswlib::HierarchicalNSW<float> &index,
                           const std::vector<unsigned> &initial,
                           std::uint32_t capacity) {
    if (index.max_elements_ != capacity ||
        index.cur_element_count != initial.size() ||
        index.label_lookup_.size() != initial.size()) {
        throw std::runtime_error("partial HNSW size or capacity mismatch");
    }
    for (const auto label : initial) {
        if (index.label_lookup_.count(static_cast<hnswlib::labeltype>(label)) ==
            0U) {
            throw std::runtime_error("partial HNSW initial labels mismatch");
        }
    }
}

void InsertAndEvaluate(const Config &config) {
    const auto point_shape = InspectVectorFile(config.dataset_path, "point");
    const auto query_shape = InspectVectorFile(config.query_path, "query");
    if (point_shape.count != config.data_size ||
        query_shape.count < config.query_num ||
        point_shape.dimension != query_shape.dimension) {
        throw std::runtime_error("point/query vector shape mismatch");
    }
    const auto attributes = multi_attr::AttributeStore::load(config.attrs_path);
    if (attributes.size() != config.data_size ||
        attributes.dim() != config.attr_dim) {
        throw std::runtime_error("attribute shape mismatch");
    }
    const auto split = multi_attr::LoadAndValidateDynamicSplitArtifact(
        config.split_sidecar_path, config.data_size, config.seed,
        config.initial_labels_path, config.remaining_labels_path);
    const auto manifest = LoadIndexManifest(config.sidecar_path);
    std::error_code file_error;
    const auto actual_size =
        std::filesystem::file_size(config.index_path, file_error);
    if (file_error || manifest.data_size != config.data_size ||
        manifest.seed != config.seed ||
        manifest.initial_count != split.initial_labels.size() ||
        manifest.remaining_count != split.remaining_labels.size() ||
        manifest.initial_sha256 !=
            multi_attr::Sha256File(config.initial_labels_path) ||
        manifest.remaining_sha256 !=
            multi_attr::Sha256File(config.remaining_labels_path) ||
        manifest.index_size_bytes != actual_size ||
        manifest.index_sha256 != multi_attr::Sha256File(config.index_path)) {
        throw std::runtime_error("HNSW index sidecar or split provenance mismatch");
    }

    FlatVectors<float> points;
    FlatVectors<float> queries;
    ReadBinaryVectors(config.dataset_path, points, config.data_size);
    ReadBinaryVectors(config.query_path, queries, config.query_num);
    const auto workloads = LoadWorkloads(config);

    hnswlib::L2Space space(points.dim());
    hnswlib::HierarchicalNSW<float> index(
        &space, config.index_path, false, config.data_size);
    ValidateInitialLabels(index, split.initial_labels, config.data_size);
    if (index.M_ != manifest.M ||
        index.ef_construction_ != manifest.ef_construction) {
        throw std::runtime_error("HNSW index parameters mismatch sidecar");
    }

    const auto insert_started = std::chrono::steady_clock::now();
    for (const auto label : split.remaining_labels) {
        index.addPoint(points[label], static_cast<hnswlib::labeltype>(label));
    }
    const auto insert_stopped = std::chrono::steady_clock::now();
    if (index.cur_element_count != config.data_size ||
        index.label_lookup_.size() != config.data_size) {
        throw std::runtime_error("post-insertion HNSW label set is incomplete");
    }
    for (std::uint32_t label = 0; label < config.data_size; ++label) {
        if (index.label_lookup_.count(static_cast<hnswlib::labeltype>(label)) ==
            0U) {
            throw std::runtime_error("post-insertion HNSW label set mismatch");
        }
    }
    const double insert_ms = std::chrono::duration<double, std::milli>(
                                 insert_stopped - insert_started)
                                 .count();
    const double insert_qps = insert_ms > 0.0
        ? static_cast<double>(split.remaining_labels.size()) * 1000.0 / insert_ms
        : 0.0;
    std::cout << std::fixed << std::setprecision(6)
              << "[DynamicHNSW][Insert] InsertTimeMs=" << insert_ms
              << " InsertQPS=" << insert_qps
              << " InsertedCount=" << split.remaining_labels.size() << '\n';

    index.setEf(std::max(config.search_ef, config.candidate_pool_size));
    for (const auto &workload : workloads) {
        double recall_sum = 0.0;
        std::uint64_t candidate_sum = 0U;
        std::uint64_t returned_sum = 0U;
        std::uint32_t incomplete = 0U;
        std::chrono::steady_clock::duration elapsed{};
        for (std::size_t query_id = 0; query_id < config.query_num; ++query_id) {
            const float *const query = queries[query_id];
            const auto started = std::chrono::steady_clock::now();
            auto heap = index.searchKnn(
                query, config.candidate_pool_size, nullptr);
            while (heap.size() > config.candidate_pool_size) {
                heap.pop();
            }
            candidate_sum += heap.size();
            std::vector<multi_attr::ScoredCandidate> scored;
            scored.reserve(heap.size());
            while (!heap.empty()) {
                const auto label = heap.top().second;
                heap.pop();
                if (label > std::numeric_limits<unsigned>::max()) {
                    throw std::runtime_error("HNSW returned invalid label");
                }
                const auto converted = static_cast<unsigned>(label);
                scored.emplace_back(
                    SquaredL2(points[converted], query, points.dim()), converted);
            }
            const auto filtered = multi_attr::FilterAndRankCandidates(
                attributes, workload.ranges[query_id], scored, config.query_k);
            const auto stopped = std::chrono::steady_clock::now();
            elapsed += stopped - started;
            recall_sum += multi_attr::RecallAtK(
                workload.groundtruth[query_id], config.query_k, filtered.labels);
            returned_sum += filtered.labels.size();
            incomplete += filtered.labels.size() < config.query_k ? 1U : 0U;
        }
        const double count = static_cast<double>(config.query_num);
        const double total_ms =
            std::chrono::duration<double, std::milli>(elapsed).count();
        const double latency = total_ms / count;
        const double qps = total_ms > 0.0 ? count * 1000.0 / total_ms : 0.0;
        std::cout << std::fixed << std::setprecision(4)
                  << "[DynamicHNSW][Query] RangeRatio=" << workload.ratio * 100.0
                  << " QueryRecall=" << recall_sum / count
                  << std::setprecision(6) << " QueryQPS=" << qps
                  << " QueryLatencyMs=" << latency
                  << " PartialIndexSizeBytes=" << actual_size
                  << std::setprecision(4) << " AvgCandidateCount="
                  << static_cast<double>(candidate_sum) / count
                  << " AvgReturnedAfterFilter="
                  << static_cast<double>(returned_sum) / count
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
