#include "multi_attr/attribute_store.h"
#include "multi_attr/dynamic_label_split.h"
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
#include <system_error>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
namespace fs = std::filesystem;

struct Config {
    std::string dataset, data, attrs, initial, remaining, split, index, sidecar;
    unsigned n = 0, attr_dim = 0, min_node_size = 0, m = 0, ef_construction = 0,
             seed = 0;
#if defined(REBUILD_WINFILTER_STYLE_ENABLE_TEST_SEAM)
    std::string publication_test_fault;
#endif
};

struct DirectoryManifest {
    std::uintmax_t size_bytes = 0;
    std::size_t file_count = 0;
    std::string signature;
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
              << " -dataset NAME -N N -dataset_path DATA -attrs_path ATTR"
                 " -attr_dim D -initial_labels_path INITIAL"
                 " -remaining_labels_path REMAINING -split_sidecar_path SPLIT"
                 " -index_dir DIR -sidecar_path SIDECAR -min_node_size N -M M"
                 " -ef_construction EF -seed SEED\n";
}

Config Parse(int argc, char **argv) {
    Config config;
    const std::unordered_set<std::string> known{
        "-dataset", "-N", "-dataset_path", "-attrs_path", "-attr_dim",
        "-initial_labels_path", "-remaining_labels_path", "-split_sidecar_path",
        "-index_dir", "-sidecar_path", "-min_node_size", "-M",
        "-ef_construction", "-seed"
#if defined(REBUILD_WINFILTER_STYLE_ENABLE_TEST_SEAM)
        , "-publication_test_fault"
#endif
    };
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
        else if (flag == "-attrs_path") config.attrs = value;
        else if (flag == "-attr_dim") config.attr_dim = ParseUnsigned(value, "-attr_dim");
        else if (flag == "-initial_labels_path") config.initial = value;
        else if (flag == "-remaining_labels_path") config.remaining = value;
        else if (flag == "-split_sidecar_path") config.split = value;
        else if (flag == "-index_dir") config.index = value;
        else if (flag == "-sidecar_path") config.sidecar = value;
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
    constexpr std::size_t required_flag_count = 14;
    if (seen.size() != required_flag_count
#if defined(REBUILD_WINFILTER_STYLE_ENABLE_TEST_SEAM)
        + (!config.publication_test_fault.empty() ? 1U : 0U)
#endif
        || !safe_dataset(config.dataset) ||
        config.attr_dim < 2 || config.data.empty() || config.attrs.empty() ||
        config.initial.empty() || config.remaining.empty() || config.split.empty() ||
        config.index.empty() || config.sidecar.empty() || config.m < 2 ||
        config.ef_construction < config.m) {
        throw std::invalid_argument("missing required flag or invalid configuration");
    }
#if defined(REBUILD_WINFILTER_STYLE_ENABLE_TEST_SEAM)
    if (!config.publication_test_fault.empty() &&
        config.publication_test_fault != "sidecar") {
        throw std::invalid_argument("invalid publication test fault");
    }
#endif
    return config;
}

fs::path Absolute(const std::string &path) {
    std::error_code error;
    const auto identity = fs::weakly_canonical(fs::absolute(fs::path(path)), error);
    if (error) {
        throw std::runtime_error("failed to resolve artifact path identity: " +
                                 path);
    }
    return identity.lexically_normal();
}

bool IsInside(const fs::path &parent, const fs::path &child) {
    auto left = parent.begin();
    auto right = child.begin();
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

void RemoveTree(const fs::path &path) noexcept {
    std::error_code error;
    fs::remove_all(path, error);
}

class RemoveOnExit {
public:
    explicit RemoveOnExit(fs::path path) : path_(std::move(path)) {}
    ~RemoveOnExit() { if (active_) RemoveTree(path_); }
    void release() noexcept { active_ = false; }
private:
    fs::path path_;
    bool active_ = true;
};

DirectoryManifest Manifest(const fs::path &directory) {
    std::error_code error;
    if (!fs::is_directory(directory, error) || error) {
        throw std::runtime_error("index directory is not a readable directory: " +
                                 directory.string());
    }
    std::vector<std::string> records;
    for (fs::recursive_directory_iterator it(directory, error), end;
         it != end; it.increment(error)) {
        if (error) throw std::runtime_error("failed to inspect index directory");
        const auto status = it->symlink_status(error);
        if (error || !fs::is_regular_file(status)) {
            throw std::runtime_error("index directory contains a non-regular file");
        }
        const auto bytes = it->file_size(error);
        if (error || bytes > std::numeric_limits<std::uintmax_t>::max()) {
            throw std::runtime_error("failed to inspect index file size");
        }
        const auto relative = it->path().lexically_relative(directory).generic_string();
        if (relative.empty() || relative.find("..") == 0) {
            throw std::runtime_error("invalid index file path");
        }
        records.push_back(relative + "\n" + std::to_string(bytes) + "\n" +
                          multi_attr::Sha256File(it->path().string()) + "\n");
    }
    if (error || records.empty()) throw std::runtime_error("index directory is empty");
    std::sort(records.begin(), records.end());
    DirectoryManifest result;
    std::string bytes;
    for (const auto &record : records) {
        const auto first_break = record.find('\n');
        const auto second_break = record.find('\n', first_break + 1);
        const auto size = std::stoull(record.substr(first_break + 1,
                                                    second_break - first_break - 1));
        if (size > std::numeric_limits<std::uintmax_t>::max() - result.size_bytes) {
            throw std::runtime_error("index directory size cannot be represented");
        }
        result.size_bytes += size;
        bytes += record;
    }
    result.file_count = records.size();
    result.signature = multi_attr::Sha256Bytes(bytes.data(), bytes.size());
    return result;
}

std::string SidecarText(const Config &config,
                        const multi_attr::DynamicLabelSplit &split,
                        const DirectoryManifest &manifest,
                        const std::string &dataset_sha256,
                        const std::string &attr_sha256,
                        const std::string &initial_sha256,
                        const std::string &remaining_sha256) {
    return "format_version=1\nmethod=Rebuild-WinFilter-style\ndataset_sha256=" +
           dataset_sha256 + "\nattr_sha256=" + attr_sha256 +
           "\ninitial_sha256=" + initial_sha256 +
           "\nremaining_sha256=" + remaining_sha256 +
           "\nN=" + std::to_string(config.n) +
           "\nattr_dim=" + std::to_string(config.attr_dim) +
           "\nseed=" + std::to_string(config.seed) +
           "\nmin_node_size=" + std::to_string(config.min_node_size) +
           "\nM=" + std::to_string(config.m) +
           "\nef_construction=" + std::to_string(config.ef_construction) +
           "\ninitial_count=" + std::to_string(split.initial_labels.size()) +
           "\nremaining_count=" + std::to_string(split.remaining_labels.size()) +
           "\npartial_size_bytes=" + std::to_string(manifest.size_bytes) +
           "\npartial_file_count=" + std::to_string(manifest.file_count) +
           "\npartial_manifest_sha256=" + manifest.signature + "\n";
}

void WriteExclusiveFile(const fs::path &path, const std::string &contents) {
    std::error_code error;
    if (fs::exists(path, error) || error) {
        throw std::runtime_error("staged sidecar path already exists");
    }
    std::ofstream output(path, std::ios::binary);
    if (!output) throw std::runtime_error("failed to create staged sidecar");
    output << contents;
    output.close();
    if (!output) throw std::runtime_error("failed to write staged sidecar");
}

void Run(const Config &config) {
    const auto index_path = Absolute(config.index);
    const auto sidecar_path = Absolute(config.sidecar);
    if (IsInside(index_path, sidecar_path) || IsInside(sidecar_path, index_path)) {
        throw std::invalid_argument("index directory and sidecar paths overlap");
    }
    const auto split = multi_attr::LoadAndValidateDynamicSplitArtifact(
        config.split, config.n, config.seed, config.initial, config.remaining);
    const auto attributes = multi_attr::AttributeStore::load(config.attrs);
    if (attributes.size() != config.n || attributes.dim() != config.attr_dim) {
        throw std::runtime_error("ATTR shape mismatch");
    }
    FlatVectors<float> points;
    ReadBinaryVectors(config.data, points, config.n);
    if (points.size() != config.n) throw std::runtime_error("dataset shape mismatch");

    std::error_code error;
    if (fs::exists(index_path, error) || error || fs::exists(sidecar_path, error) || error) {
        throw std::runtime_error("partial output artifact already exists");
    }
    fs::create_directories(index_path.parent_path(), error);
    if (error) throw std::runtime_error("failed to create index parent directory");
    fs::create_directories(sidecar_path.parent_path(), error);
    if (error) throw std::runtime_error("failed to create sidecar parent directory");

    const auto staged_index = UniqueSibling(index_path, "staging");
    const auto staged_sidecar = UniqueSibling(sidecar_path, "staging");
    RemoveOnExit index_cleanup(staged_index);
    RemoveOnExit sidecar_cleanup(staged_sidecar);
    const auto stats = multi_attr::WinFilterStyleIndex::buildAndSave(
        points, attributes, split.initial_labels, staged_index.string(),
        {config.min_node_size, config.m, config.ef_construction, config.seed});
    const auto loaded = multi_attr::WinFilterStyleIndex::load(
        staged_index.string(), config.n, split.initial_labels.size(), points.dim(),
        config.attr_dim);
    auto labels = loaded.metadata().sorted_labels;
    auto expected = split.initial_labels;
    std::sort(labels.begin(), labels.end());
    std::sort(expected.begin(), expected.end());
    if (labels != expected) throw std::runtime_error("staged partial labels mismatch");
    const auto manifest = Manifest(staged_index);
    const auto dataset_sha256 = multi_attr::Sha256File(config.data);
    const auto attr_sha256 = multi_attr::Sha256File(config.attrs);
    const auto initial_sha256 = multi_attr::Sha256File(config.initial);
    const auto remaining_sha256 = multi_attr::Sha256File(config.remaining);
    WriteExclusiveFile(staged_sidecar,
                       SidecarText(config, split, manifest, dataset_sha256,
                                   attr_sha256, initial_sha256, remaining_sha256));
    fs::rename(staged_index, index_path, error);
    if (error) throw std::runtime_error("failed to publish partial index directory");
    RemoveOnExit published_index_cleanup(index_path);
#if defined(REBUILD_WINFILTER_STYLE_ENABLE_TEST_SEAM)
    if (config.publication_test_fault == "sidecar") {
        error = std::make_error_code(std::errc::io_error);
    } else
#endif
    fs::rename(staged_sidecar, sidecar_path, error);
    if (error) {
        std::error_code removal_error;
        fs::remove_all(index_path, removal_error);
        if (removal_error || fs::exists(index_path, removal_error)) {
            throw std::runtime_error("failed to publish partial sidecar and rollback partial index directory");
        }
        published_index_cleanup.release();
        throw std::runtime_error("failed to publish partial sidecar");
    }
    published_index_cleanup.release();
    index_cleanup.release();
    sidecar_cleanup.release();

    const double milliseconds = stats.build_time_ms > 0.0 ? stats.build_time_ms : 1e-6;
    std::cout << std::fixed << std::setprecision(6)
              << "[RebuildWinFilterStyle][Build] InitialBuildTimeMs=" << milliseconds
              << " PartialIndexSizeBytes=" << manifest.size_bytes
              << " InitialSize=" << split.initial_labels.size()
              << " RemainingSize=" << split.remaining_labels.size() << '\n';
}
}  // namespace

int main(int argc, char **argv) {
    try {
        Run(Parse(argc, argv));
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "Error: " << error.what() << '\n';
        Usage(std::cerr, argv[0]);
        return 1;
    }
}
