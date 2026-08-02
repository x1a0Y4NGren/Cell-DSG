#include "base_hnsw/hnswlib.h"
#include "multi_attr/dynamic_label_split.h"
#include "multi_attr/sha256.h"
#include "reader.h"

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

namespace {

struct Config {
    std::uint32_t data_size = 0;
    std::string dataset_path;
    std::string initial_labels_path;
    std::string remaining_labels_path;
    std::string split_sidecar_path;
    std::string index_path;
    std::string sidecar_path;
    std::uint32_t M = 0;
    std::uint32_t ef_construction = 0;
    std::uint32_t seed = 0;
};

struct VectorShape {
    std::uint32_t count = 0;
    std::uint32_t dimension = 0;
};

void PrintUsage(const char *program) {
    std::cout << "Usage: " << program
              << " -N DATA_SIZE -dataset_path DATA"
                 " -initial_labels_path INITIAL -remaining_labels_path REMAINING"
                 " -split_sidecar_path SPLIT_SIDECAR -index_path INDEX"
                 " -sidecar_path INDEX_SIDECAR -M M"
                 " -ef_construction EF -seed SEED\n";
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

Config ParseArguments(int argc, char **argv) {
    Config config;
    std::unordered_set<std::string> supplied;
    const std::unordered_set<std::string> known{
        "-N", "-dataset_path", "-initial_labels_path",
        "-remaining_labels_path", "-split_sidecar_path", "-index_path",
        "-sidecar_path", "-M", "-ef_construction", "-seed"};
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
        if (flag == "-N") {
            config.data_size = ParseUint32(value, flag, true);
        } else if (flag == "-dataset_path") {
            config.dataset_path = value;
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
        } else if (flag == "-M") {
            config.M = ParseUint32(value, flag, true);
        } else if (flag == "-ef_construction") {
            config.ef_construction = ParseUint32(value, flag, true);
        } else {
            config.seed = ParseUint32(value, flag, false);
        }
    }
    for (const auto &flag : known) {
        if (supplied.count(flag) == 0U) {
            throw std::invalid_argument("missing required flag: " + flag);
        }
    }
    if (config.dataset_path.empty() || config.initial_labels_path.empty() ||
        config.remaining_labels_path.empty() ||
        config.split_sidecar_path.empty() || config.index_path.empty() ||
        config.sidecar_path.empty()) {
        throw std::invalid_argument("paths must not be empty");
    }
    if (config.M < 2U || config.ef_construction < config.M) {
        throw std::invalid_argument(
            "-M must be at least 2 and -ef_construction must be at least -M");
    }
    if (std::filesystem::absolute(config.index_path).lexically_normal() ==
        std::filesystem::absolute(config.sidecar_path).lexically_normal()) {
        throw std::invalid_argument("index and sidecar paths must differ");
    }
    return config;
}

VectorShape InspectVectorFile(const std::string &path) {
    std::ifstream input(path, std::ios::binary);
    VectorShape shape;
    if (!input ||
        !input.read(reinterpret_cast<char *>(&shape.count), sizeof(shape.count)) ||
        !input.read(reinterpret_cast<char *>(&shape.dimension),
                    sizeof(shape.dimension))) {
        throw std::runtime_error("failed to read point vector header");
    }
    constexpr std::uintmax_t header = 2U * sizeof(std::uint32_t);
    if (shape.count == 0U || shape.dimension == 0U ||
        static_cast<std::uintmax_t>(shape.count) >
            (std::numeric_limits<std::uintmax_t>::max() - header) /
                shape.dimension / sizeof(float)) {
        throw std::runtime_error("invalid point vector shape");
    }
    const auto expected = header + static_cast<std::uintmax_t>(shape.count) *
                                       shape.dimension * sizeof(float);
    std::error_code error;
    if (std::filesystem::file_size(path, error) != expected || error) {
        throw std::runtime_error("point vector payload does not match shape");
    }
    return shape;
}

std::filesystem::path UniqueSibling(const std::filesystem::path &target,
                                    const std::string &role) {
    const auto parent = target.parent_path().empty()
                            ? std::filesystem::path(".")
                            : target.parent_path();
    const auto nonce = std::chrono::steady_clock::now().time_since_epoch().count();
    for (unsigned attempt = 0; attempt < 1024U; ++attempt) {
        const auto candidate = parent / (target.filename().string() + "." + role +
                                         "." + std::to_string(nonce) + "." +
                                         std::to_string(attempt));
        std::error_code error;
        if (!std::filesystem::exists(candidate, error) && !error) {
            return candidate;
        }
    }
    throw std::runtime_error("failed to choose temporary output path");
}

void RequireNewOutput(const std::filesystem::path &path) {
    std::error_code error;
    if (std::filesystem::exists(path, error)) {
        throw std::runtime_error("output already exists: " + path.string());
    }
    if (error) {
        throw std::runtime_error("failed to inspect output path: " +
                                 error.message());
    }
    const auto parent = path.parent_path();
    if (!parent.empty()) {
        std::filesystem::create_directories(parent, error);
        if (error) {
            throw std::runtime_error("failed to create output directory: " +
                                     error.message());
        }
    }
}

void ValidateInitialLabels(const hnswlib::HierarchicalNSW<float> &index,
                           const std::vector<unsigned> &initial,
                           std::uint32_t capacity) {
    if (index.max_elements_ != capacity ||
        index.cur_element_count != initial.size() ||
        index.label_lookup_.size() != initial.size()) {
        throw std::runtime_error("loaded HNSW size or capacity mismatch");
    }
    for (const auto label : initial) {
        if (index.label_lookup_.count(static_cast<hnswlib::labeltype>(label)) ==
            0U) {
            throw std::runtime_error("loaded HNSW initial labels mismatch");
        }
    }
}

void Build(const Config &config) {
    const auto shape = InspectVectorFile(config.dataset_path);
    if (shape.count != config.data_size) {
        throw std::runtime_error("point count does not match -N");
    }
    const auto split = multi_attr::LoadAndValidateDynamicSplitArtifact(
        config.split_sidecar_path, config.data_size, config.seed,
        config.initial_labels_path, config.remaining_labels_path);
    FlatVectors<float> points;
    ReadBinaryVectors(config.dataset_path, points, config.data_size);
    if (points.size() != config.data_size || points.dim() != shape.dimension) {
        throw std::runtime_error("loaded point shape mismatch");
    }

    const std::filesystem::path final_index(config.index_path);
    const std::filesystem::path final_sidecar(config.sidecar_path);
    RequireNewOutput(final_index);
    RequireNewOutput(final_sidecar);
    const auto staged_index = UniqueSibling(final_index, "staging");
    const auto staged_sidecar = UniqueSibling(final_sidecar, "staging");

    hnswlib::L2Space space(points.dim());
    hnswlib::HierarchicalNSW<float> index(
        &space, config.data_size, config.M, config.ef_construction, config.seed);
    const auto started = std::chrono::steady_clock::now();
    for (const auto label : split.initial_labels) {
        index.addPoint(points[label], static_cast<hnswlib::labeltype>(label));
    }
    const auto stopped = std::chrono::steady_clock::now();
    index.saveIndex(staged_index.string());

    hnswlib::HierarchicalNSW<float> loaded(
        &space, staged_index.string(), false, config.data_size);
    ValidateInitialLabels(loaded, split.initial_labels, config.data_size);
    if (loaded.M_ != config.M ||
        loaded.ef_construction_ != config.ef_construction) {
        throw std::runtime_error("loaded HNSW build parameters mismatch");
    }
    std::error_code error;
    const auto index_size = std::filesystem::file_size(staged_index, error);
    if (error || index_size == 0U) {
        throw std::runtime_error("staged HNSW index is missing or empty");
    }

    std::ofstream sidecar(staged_sidecar, std::ios::binary | std::ios::trunc);
    if (!sidecar) {
        throw std::runtime_error("failed to create HNSW sidecar");
    }
    sidecar << "format_version=1\n"
            << "method=Dynamic-HNSW-PostFiltering\n"
            << "N=" << config.data_size << '\n'
            << "seed=" << config.seed << '\n'
            << "M=" << config.M << '\n'
            << "ef_construction=" << config.ef_construction << '\n'
            << "initial_count=" << split.initial_labels.size() << '\n'
            << "remaining_count=" << split.remaining_labels.size() << '\n'
            << "initial_sha256="
            << multi_attr::Sha256File(config.initial_labels_path) << '\n'
            << "remaining_sha256="
            << multi_attr::Sha256File(config.remaining_labels_path) << '\n'
            << "index_size_bytes=" << index_size << '\n'
            << "index_sha256=" << multi_attr::Sha256File(staged_index.string())
            << '\n';
    sidecar.close();
    if (!sidecar) {
        throw std::runtime_error("failed to write HNSW sidecar");
    }

    std::filesystem::rename(staged_index, final_index, error);
    if (error) {
        std::filesystem::remove(staged_index);
        std::filesystem::remove(staged_sidecar);
        throw std::runtime_error("failed to publish HNSW index: " +
                                 error.message());
    }
    std::filesystem::rename(staged_sidecar, final_sidecar, error);
    if (error) {
        std::filesystem::remove(final_index);
        std::filesystem::remove(staged_sidecar);
        throw std::runtime_error("failed to publish HNSW sidecar: " +
                                 error.message());
    }

    const double build_ms =
        std::chrono::duration<double, std::milli>(stopped - started).count();
    std::cout << std::fixed << std::setprecision(6)
              << "[DynamicHNSW][Build] BuildTimeMs=" << build_ms
              << " PartialIndexSizeBytes=" << index_size
              << " InitialSize=" << split.initial_labels.size()
              << " RemainingSize=" << split.remaining_labels.size()
              << " Capacity=" << config.data_size << '\n';
}

}  // namespace

int main(int argc, char **argv) {
    try {
        Build(ParseArguments(argc, argv));
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "Error: " << error.what() << '\n';
        PrintUsage(argv[0]);
        return 1;
    }
}
