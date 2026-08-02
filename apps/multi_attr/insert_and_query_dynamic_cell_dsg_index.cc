#include "data_wrapper.h"
#include "multi_attr/attribute_store.h"
#include "multi_attr/cell_dsg.h"
#include "multi_attr/dynamic_label_split.h"
#include "multi_attr/multi_attribute_workload.h"
#include "multi_attr/remaining_labels.h"

#include <charconv>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <optional>
#include <streambuf>
#include <stdexcept>
#include <string>
#include <system_error>
#include <unordered_set>
#include <vector>

namespace {

struct Config {
    std::string dataset;
    std::uint32_t data_size = 0;
    std::string dataset_path;
    std::string query_path;
    std::string attrs_path;
    std::uint32_t attr_dim = 0;
    std::uint32_t segments_per_attr = 0;
    std::string index_dir;
    std::optional<std::string> initial_labels_path;
    std::string remaining_labels_path;
    std::string groundtruth_root;
    std::uint32_t query_num = 0;
    std::uint32_t query_k = 0;
    std::uint32_t search_ef = 0;
    std::uint32_t candidate_pool_size = 0;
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

class DiscardStreamBuffer final : public std::streambuf {
protected:
    int_type overflow(int_type character) override {
        return traits_type::not_eof(character);
    }
    std::streamsize xsputn(const char *, std::streamsize count) override {
        return count;
    }
};

class ScopedCoutSilencer {
public:
    ScopedCoutSilencer() : original_(std::cout.rdbuf(&discard_)) {}
    ~ScopedCoutSilencer() { std::cout.rdbuf(original_); }
    ScopedCoutSilencer(const ScopedCoutSilencer &) = delete;
    ScopedCoutSilencer &operator=(const ScopedCoutSilencer &) = delete;

private:
    DiscardStreamBuffer discard_;
    std::streambuf *original_;
};

void PrintUsage(const char *program) {
    std::cout
        << "Usage: " << program
        << " -dataset NAME -N DATA_SIZE -dataset_path DATA -query_path QUERIES"
           " -attrs_path ATTRS -attr_dim DIM -segments_per_attr SEGMENTS"
           " -index_dir DIR [-initial_labels_path FILE]"
           " -remaining_labels_path FILE"
           " -groundtruth_root DIR -query_num NUM -query_k TOPK"
           " -search_ef EF -candidate_pool_size POOL\n";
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
        "-dataset",          "-N",               "-dataset_path",
        "-query_path",       "-attrs_path",      "-attr_dim",
        "-segments_per_attr", "-index_dir",       "-initial_labels_path",
        "-remaining_labels_path",
        "-groundtruth_root", "-query_num",       "-query_k",
        "-search_ef",        "-candidate_pool_size"};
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
        } else if (flag == "-segments_per_attr") {
            config.segments_per_attr = ParsePositiveUint32(value, flag);
        } else if (flag == "-index_dir") {
            config.index_dir = value;
        } else if (flag == "-initial_labels_path") {
            config.initial_labels_path = value;
        } else if (flag == "-remaining_labels_path") {
            config.remaining_labels_path = value;
        } else if (flag == "-groundtruth_root") {
            config.groundtruth_root = value;
        } else if (flag == "-query_num") {
            config.query_num = ParsePositiveUint32(value, flag);
        } else if (flag == "-query_k") {
            config.query_k = ParsePositiveUint32(value, flag);
        } else if (flag == "-search_ef") {
            config.search_ef = ParsePositiveUint32(value, flag);
        } else {
            config.candidate_pool_size = ParsePositiveUint32(value, flag);
        }
    }
    for (const auto &flag : known_flags) {
        if (flag != "-initial_labels_path" && supplied.count(flag) == 0) {
            throw std::invalid_argument("missing required flag: " + flag);
        }
    }
    if (!IsSafeDatasetComponent(config.dataset)) {
        throw std::invalid_argument(
            "dataset must be one safe relative path component");
    }
    if (config.dataset_path.empty() || config.query_path.empty() ||
        config.attrs_path.empty() || config.index_dir.empty() ||
        config.remaining_labels_path.empty() ||
        (config.initial_labels_path.has_value() &&
         config.initial_labels_path->empty()) ||
        config.groundtruth_root.empty()) {
        throw std::invalid_argument("paths must not be empty");
    }
    if (config.data_size > static_cast<std::uint32_t>(
                               std::numeric_limits<int>::max()) ||
        config.query_num > static_cast<std::uint32_t>(
                               std::numeric_limits<int>::max()) ||
        config.query_k > static_cast<std::uint32_t>(
                             std::numeric_limits<int>::max())) {
        throw std::invalid_argument(
            "numeric configuration cannot be represented");
    }
    if (config.attr_dim < 2) {
        throw std::invalid_argument("-attr_dim must be at least 2");
    }
    if (config.query_k > config.candidate_pool_size) {
        throw std::invalid_argument(
            "-candidate_pool_size must be at least -query_k");
    }
    if (config.candidate_pool_size > config.data_size) {
        throw std::invalid_argument(
            "-candidate_pool_size must not exceed -N");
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
    if (shape.count == 0 || shape.dimension == 0) {
        throw std::runtime_error(description +
                                 " vector shape must be positive");
    }
    constexpr std::uintmax_t header_size = 2U * sizeof(std::uint32_t);
    const auto count = static_cast<std::uintmax_t>(shape.count);
    const auto dimension = static_cast<std::uintmax_t>(shape.dimension);
    if (count > (std::numeric_limits<std::uintmax_t>::max() - header_size) /
                    dimension / sizeof(float)) {
        throw std::runtime_error(description + " vector shape is too large");
    }
    std::error_code error;
    const auto actual = std::filesystem::file_size(path, error);
    const auto expected = header_size + count * dimension * sizeof(float);
    if (error || actual != expected) {
        throw std::runtime_error(description +
                                 " vector payload does not match its shape");
    }
    return shape;
}

void ValidateGroundtruth(const FlatVectors<int> &groundtruth,
                         const Config &config) {
    if (groundtruth.size() != config.query_num ||
        groundtruth.dim() != config.query_k) {
        throw std::runtime_error(
            "workload groundtruth shape does not match query configuration");
    }
    for (std::size_t query = 0; query < groundtruth.size(); ++query) {
        for (std::size_t neighbor = 0; neighbor < groundtruth.dim(); ++neighbor) {
            const int label = groundtruth(query, neighbor);
            if (label < 0 ||
                static_cast<std::uint32_t>(label) >= config.data_size) {
                throw std::runtime_error(
                    "workload neighbor label is outside the dataset");
            }
        }
    }
}

std::vector<LoadedWorkload> LoadAllWorkloads(const Config &config) {
    const auto directory = std::filesystem::path(config.groundtruth_root) /
                           config.dataset /
                           ("A" + std::to_string(config.attr_dim));
    std::vector<LoadedWorkload> workloads;
    workloads.reserve(DataWrapper::kRangeRatios.size());
    for (const double ratio : DataWrapper::kRangeRatios) {
        LoadedWorkload workload;
        workload.ratio = ratio;
        const auto ranges_path =
            directory / multi_attr::BuildWorkloadFileName(
                            ratio, config.query_k, config.query_num,
                            config.data_size, config.attr_dim,
                            multi_attr::WorkloadFileKind::Ranges);
        const auto neighbors_path =
            directory / multi_attr::BuildWorkloadFileName(
                            ratio, config.query_k, config.query_num,
                            config.data_size, config.attr_dim,
                            multi_attr::WorkloadFileKind::Neighbors);
        workload.ranges =
            multi_attr::LoadRanges(ranges_path.string(), config.attr_dim);
        workload.groundtruth = multi_attr::LoadNeighbors(
            neighbors_path.string(), config.query_k);
        if (workload.ranges.size() != config.query_num) {
            throw std::runtime_error(
                "workload range count does not match -query_num");
        }
        ValidateGroundtruth(workload.groundtruth, config);
        workloads.push_back(std::move(workload));
    }
    return workloads;
}

void InsertAndEvaluate(const Config &config) {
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

    DataWrapper data(static_cast<int>(config.query_num),
                     static_cast<int>(config.query_k), config.dataset,
                     static_cast<int>(config.data_size));
    auto dataset_path = config.dataset_path;
    auto query_path = config.query_path;
    {
        ScopedCoutSilencer silence_loading;
        data.readData(dataset_path, query_path);
    }
    if (data.nodes.size() != config.data_size ||
        data.nodes.dim() != point_shape.dimension ||
        data.querys.size() != config.query_num ||
        data.querys.dim() != query_shape.dimension) {
        throw std::runtime_error("loaded vector shape does not match header");
    }

    const auto workloads = LoadAllWorkloads(config);
    auto index = [&]() {
        ScopedCoutSilencer silence_index_loading;
        return multi_attr::CellDSGIndex::loadDynamic(
            &data, attributes, config.index_dir, config.segments_per_attr);
    }();
    if (index.indexedLabelCount() == 0 ||
        index.indexedLabelCount() >= config.data_size) {
        throw std::runtime_error(
            "dynamic workload requires a strict partial index");
    }
    std::vector<unsigned> remaining;
    if (config.initial_labels_path.has_value()) {
        const auto split = multi_attr::LoadAndValidateDynamicLabelSplit(
            *config.initial_labels_path, config.remaining_labels_path,
            config.data_size);
        if (split.initial_labels.size() != index.indexedLabelCount()) {
            throw std::runtime_error(
                "canonical initial labels do not match partial Cell-DSG index");
        }
        for (const auto label : split.initial_labels) {
            if (!index.containsLabel(label)) {
                throw std::runtime_error(
                    "canonical initial labels do not match partial Cell-DSG index");
            }
        }
        remaining = split.remaining_labels;
    } else {
        remaining = multi_attr::LoadRemainingLabels(
            config.remaining_labels_path);
    }
    if (remaining.empty()) {
        throw std::runtime_error(
            "dynamic workload requires a non-empty remaining set");
    }
    index.prepareRemainingLabels(remaining);

    std::chrono::steady_clock::time_point insert_started;
    std::chrono::steady_clock::time_point insert_stopped;
    {
        ScopedCoutSilencer silence_insertion;
        insert_started = std::chrono::steady_clock::now();
        for (const unsigned label : remaining) {
            index.insert(attributes, label);
        }
        insert_stopped = std::chrono::steady_clock::now();
    }
    if (index.indexedLabelCount() != config.data_size) {
        throw std::runtime_error(
            "inserted index does not cover the full dataset");
    }
    if (index.preparedRemainingCount() != 0) {
        throw std::runtime_error(
            "inserted index still has prepared remaining labels");
    }

    const double insert_ms =
        std::chrono::duration<double, std::milli>(insert_stopped -
                                                  insert_started)
            .count();
    const double insert_qps =
        insert_ms > 0.0
            ? static_cast<double>(remaining.size()) * 1000.0 / insert_ms
            : 0.0;
    std::cout << std::fixed << std::setprecision(6)
              << "[DynamicCellDSG][Insert] InsertTimeMs=" << insert_ms
              << " InsertQPS=" << insert_qps
              << " InsertedCount=" << remaining.size()
              << " BruteToDsgTransitionCount="
              << index.bruteToDsgTransitionCount() << '\n';

    for (const auto &workload : workloads) {
        double recall_sum = 0.0;
        std::uint64_t touched_sum = 0;
        std::uint64_t candidate_sum = 0;
        std::uint64_t returned_sum = 0;
        std::uint32_t incomplete = 0;
        std::chrono::steady_clock::duration elapsed{};
        for (std::size_t query_id = 0; query_id < config.query_num;
             ++query_id) {
            const auto started = std::chrono::steady_clock::now();
            const auto result = index.search(
                attributes, data.querys[query_id], workload.ranges[query_id],
                config.query_k, config.candidate_pool_size, config.search_ef);
            const auto stopped = std::chrono::steady_clock::now();
            elapsed += stopped - started;

            recall_sum += multi_attr::RecallAtK(
                workload.groundtruth[query_id], config.query_k, result.labels);
            touched_sum += result.touched_cells;
            candidate_sum += result.candidate_count;
            returned_sum += result.returned_after_filter;
            incomplete += result.labels.size() < config.query_k ? 1U : 0U;
        }

        const double query_count = static_cast<double>(config.query_num);
        const double total_ms =
            std::chrono::duration<double, std::milli>(elapsed).count();
        const double latency = total_ms / query_count;
        const double qps =
            total_ms > 0.0 ? query_count * 1000.0 / total_ms : 0.0;
        std::cout << std::fixed << std::setprecision(4)
                  << "[DynamicCellDSG][Query] RangeRatio="
                  << workload.ratio * 100.0
                  << " QueryRecall=" << recall_sum / query_count
                  << std::setprecision(6) << " QueryQPS=" << qps
                  << " QueryLatencyMs=" << latency
                  << " IndexSizeBytes=" << index.indexSizeBytes()
                  << std::setprecision(4) << " AvgTouchedCells="
                  << static_cast<double>(touched_sum) / query_count
                  << " AvgCandidateCount="
                  << static_cast<double>(candidate_sum) / query_count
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
