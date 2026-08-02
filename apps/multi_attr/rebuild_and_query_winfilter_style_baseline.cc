#include "data_wrapper.h"
#include "multi_attr/attribute_store.h"
#include "multi_attr/dynamic_label_split.h"
#include "multi_attr/multi_attribute_workload.h"
#include "multi_attr/sha256.h"
#include "multi_attr/winfilter_style_index.h"
#include "reader.h"

#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
namespace fs = std::filesystem;

struct Config {
    std::string dataset, data, query, attrs, initial, remaining, split, partial,
        sidecar, full, groundtruth;
    unsigned n = 0, attr_dim = 0, query_count = 0, query_k = 0, search_ef = 0,
             candidate_pool_size = 0, min_node_size = 0, m = 0,
             ef_construction = 0, seed = 0;
#if defined(REBUILD_WINFILTER_STYLE_ENABLE_TEST_SEAM)
    std::string publication_test_fault;
#endif
};

struct DirectoryManifest {
    std::uintmax_t size_bytes = 0;
    std::size_t file_count = 0;
    std::string signature;
};

struct Workload {
    double ratio = 0.0;
    std::vector<multi_attr::MultiAttributeBounds> ranges;
    FlatVectors<int> truth;
};

unsigned ParseUnsigned(const std::string &value, const char *name,
                       bool positive = true) {
    unsigned parsed = 0;
    const auto result = std::from_chars(value.data(), value.data() + value.size(),
                                        parsed);
    if (value.empty() || result.ec != std::errc{} ||
        result.ptr != value.data() + value.size() || (positive && parsed == 0)) {
        throw std::invalid_argument(std::string(name) + " is invalid");
    }
    return parsed;
}

void Usage(std::ostream &output, const char *program) {
    output << "Usage: " << program
              << " -dataset NAME -N N -dataset_path DATA -query_path QUERY"
                 " -attrs_path ATTR -attr_dim D -initial_labels_path INITIAL"
                 " -remaining_labels_path REMAINING -split_sidecar_path SPLIT"
                 " -partial_index_dir DIR -sidecar_path SIDECAR -full_index_dir DIR"
                 " -groundtruth_root GT -query_num Q -query_k K -search_ef EF"
                 " -candidate_pool_size P -min_node_size N -M M"
                 " -ef_construction EF -seed SEED\n";
}

Config Parse(int argc, char **argv) {
    Config config;
    std::unordered_set<std::string> known{
        "-dataset", "-N", "-dataset_path", "-query_path", "-attrs_path",
        "-attr_dim", "-initial_labels_path", "-remaining_labels_path",
        "-split_sidecar_path", "-partial_index_dir", "-sidecar_path",
        "-full_index_dir", "-groundtruth_root", "-query_num", "-query_k",
        "-search_ef", "-candidate_pool_size", "-min_node_size", "-M",
        "-ef_construction", "-seed"};
#if defined(REBUILD_WINFILTER_STYLE_ENABLE_TEST_SEAM)
    known.insert("-publication_test_fault");
#endif
    std::unordered_set<std::string> seen;
    for (int index = 1; index < argc; ++index) {
        const std::string flag = argv[index];
        if (flag == "-h" || flag == "--help") {
            Usage(std::cout, argv[0]);
            std::exit(0);
        }
        if (known.count(flag) == 0 || !seen.insert(flag).second || ++index == argc) {
            throw std::invalid_argument("unknown, duplicate, or valueless flag: " +
                                        flag);
        }
        const std::string value = argv[index];
        if (flag == "-dataset") config.dataset = value;
        else if (flag == "-N") config.n = ParseUnsigned(value, "-N");
        else if (flag == "-dataset_path") config.data = value;
        else if (flag == "-query_path") config.query = value;
        else if (flag == "-attrs_path") config.attrs = value;
        else if (flag == "-attr_dim") config.attr_dim = ParseUnsigned(value, "-attr_dim");
        else if (flag == "-initial_labels_path") config.initial = value;
        else if (flag == "-remaining_labels_path") config.remaining = value;
        else if (flag == "-split_sidecar_path") config.split = value;
        else if (flag == "-partial_index_dir") config.partial = value;
        else if (flag == "-sidecar_path") config.sidecar = value;
        else if (flag == "-full_index_dir") config.full = value;
        else if (flag == "-groundtruth_root") config.groundtruth = value;
        else if (flag == "-query_num") config.query_count = ParseUnsigned(value, "-query_num");
        else if (flag == "-query_k") config.query_k = ParseUnsigned(value, "-query_k");
        else if (flag == "-search_ef") config.search_ef = ParseUnsigned(value, "-search_ef");
        else if (flag == "-candidate_pool_size") config.candidate_pool_size = ParseUnsigned(value, "-candidate_pool_size");
        else if (flag == "-min_node_size") config.min_node_size = ParseUnsigned(value, "-min_node_size");
        else if (flag == "-M") config.m = ParseUnsigned(value, "-M");
        else if (flag == "-ef_construction") config.ef_construction = ParseUnsigned(value, "-ef_construction");
        else if (flag == "-seed") config.seed = ParseUnsigned(value, "-seed", false);
#if defined(REBUILD_WINFILTER_STYLE_ENABLE_TEST_SEAM)
        else config.publication_test_fault = value;
#endif
    }
    const auto safe_dataset = [](const std::string &name) {
        const fs::path path(name);
        return !name.empty() && !path.is_absolute() && name != "." && name != ".." &&
               name.find('/') == std::string::npos && name.find('\\') == std::string::npos;
    };
    constexpr std::size_t required = 21;
    if (seen.size() != required
#if defined(REBUILD_WINFILTER_STYLE_ENABLE_TEST_SEAM)
        + (!config.publication_test_fault.empty() ? 1U : 0U)
#endif
        || !safe_dataset(config.dataset) || config.attr_dim < 2 ||
        config.query_k > config.candidate_pool_size ||
        config.candidate_pool_size > config.n || config.m < 2 ||
        config.ef_construction < config.m || config.data.empty() || config.query.empty() ||
        config.attrs.empty() || config.initial.empty() || config.remaining.empty() ||
        config.split.empty() || config.partial.empty() || config.sidecar.empty() ||
        config.full.empty() || config.groundtruth.empty()) {
        throw std::invalid_argument("missing required flag or invalid configuration");
    }
#if defined(REBUILD_WINFILTER_STYLE_ENABLE_TEST_SEAM)
    if (!config.publication_test_fault.empty() && config.publication_test_fault != "install" &&
        config.publication_test_fault != "install_restore") {
        throw std::invalid_argument("invalid publication test fault");
    }
#endif
    return config;
}

fs::path Absolute(const std::string &path) {
    std::error_code error;
    const auto identity = fs::weakly_canonical(fs::absolute(fs::path(path)), error);
    if (error) throw std::runtime_error("failed to resolve artifact path identity: " + path);
    return identity.lexically_normal();
}
bool IsInside(const fs::path &parent, const fs::path &child) {
    auto left = parent.begin(); auto right = child.begin();
    for (; left != parent.end(); ++left, ++right) {
        if (right == child.end() || *left != *right) return false;
    }
    return true;
}
fs::path UniqueSibling(const fs::path &path, const std::string &kind) {
    static std::atomic<std::uint64_t> sequence{0};
    for (unsigned attempt = 0; attempt != 64; ++attempt) {
        const auto candidate = path.parent_path() /
            (path.filename().string() + "." + kind + "." +
             std::to_string(static_cast<std::uint64_t>(Clock::now().time_since_epoch().count())) +
             "." + std::to_string(sequence.fetch_add(1)));
        std::error_code error;
        if (!fs::exists(candidate, error) && !error) return candidate;
    }
    throw std::runtime_error("failed to reserve unique sibling path");
}
void RemoveTree(const fs::path &path) noexcept { std::error_code error; fs::remove_all(path, error); }
class RemoveOnExit {
public:
    explicit RemoveOnExit(fs::path path) : path_(std::move(path)) {}
    ~RemoveOnExit() { if (active_) RemoveTree(path_); }
    void release() noexcept { active_ = false; }
private:
    fs::path path_; bool active_ = true;
};

DirectoryManifest Manifest(const fs::path &directory) {
    std::error_code error;
    if (!fs::is_directory(directory, error) || error) throw std::runtime_error("index directory is not readable");
    std::vector<std::string> records;
    for (fs::recursive_directory_iterator it(directory, error), end; it != end; it.increment(error)) {
        if (error) throw std::runtime_error("failed to inspect index directory");
        const auto status = it->symlink_status(error);
        if (error || !fs::is_regular_file(status)) throw std::runtime_error("index directory contains a non-regular file");
        const auto size = it->file_size(error);
        if (error) throw std::runtime_error("failed to inspect index file size");
        const auto relative = it->path().lexically_relative(directory).generic_string();
        if (relative.empty() || relative.find("..") == 0) throw std::runtime_error("invalid index file path");
        records.push_back(relative + "\n" + std::to_string(size) + "\n" + multi_attr::Sha256File(it->path().string()) + "\n");
    }
    if (error || records.empty()) throw std::runtime_error("index directory is empty");
    std::sort(records.begin(), records.end());
    DirectoryManifest result; std::string bytes;
    for (const auto &record : records) {
        const auto first = record.find('\n'); const auto second = record.find('\n', first + 1);
        const auto size = std::stoull(record.substr(first + 1, second - first - 1));
        if (size > std::numeric_limits<std::uintmax_t>::max() - result.size_bytes) throw std::runtime_error("index directory size cannot be represented");
        result.size_bytes += size; bytes += record;
    }
    result.file_count = records.size(); result.signature = multi_attr::Sha256Bytes(bytes.data(), bytes.size()); return result;
}

std::unordered_map<std::string, std::string> ReadStrictSidecar(const fs::path &path) {
    static const std::vector<std::string> keys{
        "format_version", "method", "dataset_sha256", "attr_sha256", "initial_sha256",
        "remaining_sha256", "N", "attr_dim", "seed", "min_node_size", "M",
        "ef_construction", "initial_count", "remaining_count", "partial_size_bytes",
        "partial_file_count", "partial_manifest_sha256"};
    std::ifstream input(path);
    if (!input) throw std::runtime_error("missing partial sidecar");
    std::unordered_map<std::string, std::string> values;
    std::string line; std::size_t position = 0;
    while (std::getline(input, line)) {
        const auto separator = line.find('=');
        if (separator == std::string::npos || separator == 0 || separator + 1 == line.size() ||
            position == keys.size() || line.substr(0, separator) != keys[position] ||
            !values.emplace(line.substr(0, separator), line.substr(separator + 1)).second) {
            throw std::runtime_error("partial sidecar has missing, unknown, duplicate, or unordered fields");
        }
        ++position;
    }
    if (!input.eof() || position != keys.size()) throw std::runtime_error("partial sidecar is incomplete");
    return values;
}

void ValidatePartialSidecar(const Config &config, const multi_attr::DynamicLabelSplit &split,
                            const DirectoryManifest &manifest) {
    const auto values = ReadStrictSidecar(Absolute(config.sidecar));
    const auto equal = [&](const char *key, const std::string &value) {
        if (values.at(key) != value) throw std::runtime_error("partial provenance mismatch: " + std::string(key));
    };
    equal("format_version", "1"); equal("method", "Rebuild-WinFilter-style");
    equal("dataset_sha256", multi_attr::Sha256File(config.data));
    equal("attr_sha256", multi_attr::Sha256File(config.attrs));
    equal("initial_sha256", multi_attr::Sha256File(config.initial));
    equal("remaining_sha256", multi_attr::Sha256File(config.remaining));
    equal("N", std::to_string(config.n)); equal("attr_dim", std::to_string(config.attr_dim));
    equal("seed", std::to_string(config.seed)); equal("min_node_size", std::to_string(config.min_node_size));
    equal("M", std::to_string(config.m)); equal("ef_construction", std::to_string(config.ef_construction));
    equal("initial_count", std::to_string(split.initial_labels.size()));
    equal("remaining_count", std::to_string(split.remaining_labels.size()));
    equal("partial_size_bytes", std::to_string(manifest.size_bytes));
    equal("partial_file_count", std::to_string(manifest.file_count));
    equal("partial_manifest_sha256", manifest.signature);
}

std::vector<Workload> LoadAndValidateWorkloads(const Config &config) {
    std::vector<Workload> workloads;
    const auto root = fs::path(config.groundtruth) / config.dataset /
                      ("A" + std::to_string(config.attr_dim));
    for (const auto ratio : DataWrapper::kRangeRatios) {
        Workload workload;
        workload.ratio = ratio;
        workload.ranges = multi_attr::LoadRanges((root / multi_attr::BuildWorkloadFileName(
            ratio, config.query_k, config.query_count, config.n, config.attr_dim,
            multi_attr::WorkloadFileKind::Ranges)).string(), config.attr_dim);
        workload.truth = multi_attr::LoadNeighbors((root / multi_attr::BuildWorkloadFileName(
            ratio, config.query_k, config.query_count, config.n, config.attr_dim,
            multi_attr::WorkloadFileKind::Neighbors)).string(), config.query_k);
        if (workload.ranges.size() != config.query_count || workload.truth.size() != config.query_count ||
            workload.truth.dim() != config.query_k) throw std::runtime_error("invalid workload shape");
        for (std::size_t row = 0; row < workload.truth.size(); ++row) for (std::size_t rank = 0; rank < workload.truth.dim(); ++rank) {
            const int label = workload.truth(row, rank);
            if (label < 0 || static_cast<unsigned>(label) >= config.n) throw std::runtime_error("MANN label out of range");
        }
        workloads.push_back(std::move(workload));
    }
    return workloads;
}

void PublishFull(const Config &config, const fs::path &staged, const fs::path &final_path) {
    std::error_code error;
    if (!fs::exists(final_path, error)) {
        if (error) throw std::runtime_error("failed to inspect full index path");
#if defined(REBUILD_WINFILTER_STYLE_ENABLE_TEST_SEAM)
        if (!config.publication_test_fault.empty()) error = std::make_error_code(std::errc::io_error);
        else
#endif
        fs::rename(staged, final_path, error);
        if (error) throw std::runtime_error("failed to publish full index");
        return;
    }
    if (!fs::is_directory(final_path, error) || error) throw std::runtime_error("full index path is not a directory");
    const auto backup = UniqueSibling(final_path, "backup");
    RemoveOnExit backup_cleanup(backup);
    fs::rename(final_path, backup, error);
    if (error) throw std::runtime_error("failed to protect existing full index");
#if defined(REBUILD_WINFILTER_STYLE_ENABLE_TEST_SEAM)
    if (!config.publication_test_fault.empty()) error = std::make_error_code(std::errc::io_error);
    else
#endif
    fs::rename(staged, final_path, error);
    if (error) {
        std::error_code restore_error;
#if defined(REBUILD_WINFILTER_STYLE_ENABLE_TEST_SEAM)
        if (config.publication_test_fault == "install_restore") restore_error = std::make_error_code(std::errc::io_error);
        else
#endif
        fs::rename(backup, final_path, restore_error);
        if (restore_error) {
            backup_cleanup.release();
            throw std::runtime_error("failed to publish full index and restore existing full index; backup retained at " + backup.string());
        }
        backup_cleanup.release();
        throw std::runtime_error("failed to publish full index");
    }
    std::error_code removal_error;
    fs::remove_all(backup, removal_error);
    backup_cleanup.release();
}

void Run(const Config &config) {
    const auto partial_path = Absolute(config.partial); const auto sidecar_path = Absolute(config.sidecar); const auto full_path = Absolute(config.full);
    if (IsInside(partial_path, sidecar_path) || IsInside(sidecar_path, partial_path) ||
        IsInside(partial_path, full_path) || IsInside(full_path, partial_path) ||
        IsInside(sidecar_path, full_path) || IsInside(full_path, sidecar_path)) {
        throw std::invalid_argument("partial, full, and sidecar paths overlap");
    }
    const auto attributes = multi_attr::AttributeStore::load(config.attrs);
    if (attributes.size() != config.n || attributes.dim() != config.attr_dim) throw std::runtime_error("ATTR shape mismatch");
    const auto split = multi_attr::LoadAndValidateDynamicSplitArtifact(config.split, config.n, config.seed, config.initial, config.remaining);
    const auto partial_manifest = Manifest(partial_path);
    ValidatePartialSidecar(config, split, partial_manifest);
    const auto workloads = LoadAndValidateWorkloads(config);
    FlatVectors<float> points, queries;
    ReadBinaryVectors(config.data, points, config.n); ReadBinaryVectors(config.query, queries, config.query_count);
    if (points.size() != config.n || queries.size() != config.query_count || points.dim() != queries.dim()) throw std::runtime_error("vector shape mismatch");
    const auto partial = multi_attr::WinFilterStyleIndex::load(partial_path.string(), config.n, split.initial_labels.size(), points.dim(), config.attr_dim);
    auto actual = partial.metadata().sorted_labels; auto expected = split.initial_labels;
    std::sort(actual.begin(), actual.end()); std::sort(expected.begin(), expected.end());
    if (actual != expected || partial.metadata().min_node_size != config.min_node_size || partial.metadata().M != config.m ||
        partial.metadata().ef_construction != config.ef_construction || partial.metadata().seed != config.seed) throw std::runtime_error("partial index metadata does not match canonical provenance");
    std::vector<unsigned> all(config.n); for (unsigned label = 0; label < config.n; ++label) all[label] = label;
    std::error_code error; fs::create_directories(full_path.parent_path(), error); if (error) throw std::runtime_error("failed to create full index parent directory");
    const auto staged = UniqueSibling(full_path, "staging"); RemoveOnExit staged_cleanup(staged);
    const auto stats = multi_attr::WinFilterStyleIndex::buildAndSave(points, attributes, all, staged.string(), {config.min_node_size, config.m, config.ef_construction, config.seed});
    auto full = multi_attr::WinFilterStyleIndex::load(staged.string(), config.n, config.n, points.dim(), config.attr_dim);
    if (full.metadata().dataset_point_count != config.n || full.metadata().indexed_point_count != config.n) throw std::runtime_error("staged full index metadata mismatch");
    const auto full_manifest = Manifest(staged);
    PublishFull(config, staged, full_path); staged_cleanup.release();
    const double milliseconds = stats.build_time_ms > 0.0 ? stats.build_time_ms : 1e-6;
    std::cout << std::fixed << std::setprecision(std::numeric_limits<double>::max_digits10) << "[RebuildWinFilterStyle][Update] RebuildTimeMs=" << milliseconds << " UpdateQPS=" << split.remaining_labels.size() * 1000.0 / milliseconds << " UpdatedCount=" << split.remaining_labels.size() << " PartialIndexSizeBytes=" << partial_manifest.size_bytes << " IndexSizeBytes=" << full_manifest.size_bytes << '\n';
    for (const auto &workload : workloads) {
        double recall = 0.0; std::uint64_t touched = 0, candidates = 0, returned = 0; unsigned incomplete = 0; std::chrono::steady_clock::duration elapsed{};
        for (unsigned query = 0; query < config.query_count; ++query) {
            const auto started = Clock::now(); const auto result = full.search(points, attributes, queries[query], workload.ranges[query], config.query_k, config.candidate_pool_size, config.search_ef); const auto stopped = Clock::now();
            elapsed += stopped - started; recall += multi_attr::RecallAtK(workload.truth[query], config.query_k, result.labels); touched += result.touched_nodes; candidates += result.candidate_count; returned += result.returned_after_filter; incomplete += result.labels.size() < config.query_k;
        }
        double total = std::chrono::duration<double, std::milli>(elapsed).count(); if (total <= 0.0) total = 1e-6;
        std::cout << std::fixed << std::setprecision(4) << "[RebuildWinFilterStyle][Query] RangeRatio=" << workload.ratio * 100.0 << " QueryRecall=" << recall / config.query_count << std::setprecision(12) << " QueryQPS=" << config.query_count * 1000.0 / total << " QueryLatencyMs=" << total / config.query_count << " PartialIndexSizeBytes=" << partial_manifest.size_bytes << " IndexSizeBytes=" << full_manifest.size_bytes << std::setprecision(4) << " AvgTouchedNodes=" << static_cast<double>(touched) / config.query_count << " AvgCandidateCount=" << static_cast<double>(candidates) / config.query_count << " AvgReturnedAfterFilter=" << static_cast<double>(returned) / config.query_count << " IncompleteQueryCount=" << incomplete << '\n';
    }
}
}  // namespace

int main(int argc, char **argv) {
    try { Run(Parse(argc, argv)); return 0; }
    catch (const std::exception &error) { std::cerr << "Error: " << error.what() << '\n'; Usage(std::cerr, argv[0]); return 1; }
}
