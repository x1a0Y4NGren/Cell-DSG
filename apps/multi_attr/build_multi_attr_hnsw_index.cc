#include "base_hnsw/hnswlib.h"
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
#include <utility>

namespace {

struct Config {
    std::string dataset_path;
    std::uint32_t data_size = 0;
    std::string index_path;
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
              << " -dataset_path DATA -N DATA_SIZE -index_path INDEX"
                 " -M NEIGHBORS -ef_construction EF -seed SEED\n";
}

std::string RequireValue(int &index, int argc, char **argv,
                         const std::string &flag) {
    if (index + 1 >= argc) {
        throw std::invalid_argument(flag + " requires a value");
    }
    return argv[++index];
}

std::uint32_t ParseUint32(const std::string &text, const std::string &flag,
                          bool require_positive) {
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
        (require_positive && value == 0)) {
        throw std::invalid_argument(flag + " is out of range");
    }
    return value;
}

Config ParseArguments(int argc, char **argv) {
    Config config;
    std::unordered_set<std::string> supplied;
    const std::unordered_set<std::string> known_flags{
        "-dataset_path", "-N", "-index_path",
        "-M",            "-ef_construction", "-seed"};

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
        if (flag == "-dataset_path") {
            config.dataset_path = value;
        } else if (flag == "-N") {
            config.data_size = ParseUint32(value, flag, true);
        } else if (flag == "-index_path") {
            config.index_path = value;
        } else if (flag == "-M") {
            config.M = ParseUint32(value, flag, true);
        } else if (flag == "-ef_construction") {
            config.ef_construction = ParseUint32(value, flag, true);
        } else {
            config.seed = ParseUint32(value, flag, false);
        }
    }

    for (const auto &flag : known_flags) {
        if (supplied.count(flag) == 0) {
            throw std::invalid_argument("missing required flag: " + flag);
        }
    }
    if (config.dataset_path.empty() || config.index_path.empty()) {
        throw std::invalid_argument("paths must not be empty");
    }
    if (config.M < 2 || config.M > 10000) {
        throw std::invalid_argument("-M must be between 2 and 10000");
    }
    if (config.ef_construction < config.M) {
        throw std::invalid_argument("-ef_construction must be at least -M");
    }
    return config;
}

VectorShape InspectVectorFile(const std::string &path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        throw std::runtime_error("failed to open point file: " + path);
    }

    VectorShape shape;
    if (!input.read(reinterpret_cast<char *>(&shape.count),
                    sizeof(shape.count)) ||
        !input.read(reinterpret_cast<char *>(&shape.dimension),
                    sizeof(shape.dimension))) {
        throw std::runtime_error("failed to read point vector header");
    }
    if (shape.count == 0 || shape.dimension == 0) {
        throw std::runtime_error("point vector shape must be positive");
    }

    constexpr std::uintmax_t header_size = 2U * sizeof(std::uint32_t);
    const auto count = static_cast<std::uintmax_t>(shape.count);
    const auto dimension = static_cast<std::uintmax_t>(shape.dimension);
    if (count > (std::numeric_limits<std::uintmax_t>::max() - header_size) /
                    dimension / sizeof(float)) {
        throw std::runtime_error("point vector shape is too large");
    }
    const auto expected_size = header_size + count * dimension * sizeof(float);
    std::error_code error;
    const auto actual_size = std::filesystem::file_size(path, error);
    if (error || actual_size != expected_size) {
        throw std::runtime_error(
            "point vector payload does not match its shape");
    }
    return shape;
}

std::filesystem::path AbsoluteNormalizedPath(const std::string &path,
                                             const std::string &role) {
    std::error_code error;
    auto normalized = std::filesystem::absolute(path, error);
    if (error) {
        throw std::runtime_error("failed to normalize " + role + " path " +
                                 path + ": " + error.message());
    }
    return normalized.lexically_normal();
}

void RejectDatasetIndexCollision(const Config &config) {
    const auto dataset_path =
        AbsoluteNormalizedPath(config.dataset_path, "dataset");
    const auto index_path = AbsoluteNormalizedPath(config.index_path, "index");
    bool collides = dataset_path == index_path;

    if (!collides) {
        std::error_code error;
        const bool dataset_exists = std::filesystem::exists(dataset_path, error);
        if (error) {
            throw std::runtime_error("failed to inspect dataset path " +
                                     dataset_path.string() + ": " +
                                     error.message());
        }
        const bool index_exists = std::filesystem::exists(index_path, error);
        if (error) {
            throw std::runtime_error("failed to inspect index path " +
                                     index_path.string() + ": " +
                                     error.message());
        }
        if (dataset_exists && index_exists) {
            collides =
                std::filesystem::equivalent(dataset_path, index_path, error);
            if (error) {
                throw std::runtime_error(
                    "failed to compare dataset path " + dataset_path.string() +
                    " and index path " + index_path.string() + ": " +
                    error.message());
            }
        }
    }

    if (collides) {
        throw std::runtime_error("index_path " + index_path.string() +
                                 " conflicts with dataset_path " +
                                 dataset_path.string());
    }
}

void CreateOutputDirectory(const std::string &index_path) {
    const auto parent = std::filesystem::path(index_path).parent_path();
    if (parent.empty()) {
        return;
    }

    std::error_code error;
    std::filesystem::create_directories(parent, error);
    if (error) {
        throw std::runtime_error("failed to create output directory: " +
                                 error.message());
    }
}

std::uintmax_t IndexFileSize(const std::filesystem::path &path,
                             const std::string &description) {
    std::error_code error;
    const auto size = std::filesystem::file_size(path, error);
    if (error || size == 0) {
        throw std::runtime_error(description +
                                 " must exist and be non-empty: " +
                                 path.string());
    }
    return size;
}

std::filesystem::path UniqueSibling(const std::filesystem::path &path,
                                    const std::string &role) {
    const auto parent = path.parent_path().empty()
                            ? std::filesystem::path(".")
                            : path.parent_path();
    const auto nonce = std::chrono::steady_clock::now()
                           .time_since_epoch()
                           .count();
    for (std::uint32_t attempt = 0; attempt < 1024; ++attempt) {
        const auto candidate =
            parent / (path.filename().string() + "." + role + "." +
                      std::to_string(nonce) + "." +
                      std::to_string(attempt));
        std::error_code error;
        const bool exists = std::filesystem::exists(candidate, error);
        if (error) {
            throw std::runtime_error("failed to inspect temporary index path: " +
                                     error.message());
        }
        if (!exists) {
            return candidate;
        }
    }
    throw std::runtime_error("failed to choose a unique temporary index path");
}

class RemoveOnExit {
public:
    explicit RemoveOnExit(std::filesystem::path path)
        : path_(std::move(path)) {}

    ~RemoveOnExit() {
        if (!path_.empty()) {
            std::error_code ignored;
            std::filesystem::remove(path_, ignored);
        }
    }

    void release() {
        path_.clear();
    }

private:
    std::filesystem::path path_;
};

void PublishIndex(const std::filesystem::path &temporary_path,
                  const std::filesystem::path &final_path) {
    std::error_code error;
    const auto status = std::filesystem::symlink_status(final_path, error);
    if (error && error != std::errc::no_such_file_or_directory) {
        throw std::runtime_error("failed to inspect output index path: " +
                                 error.message());
    }
    const bool target_exists = !error && std::filesystem::exists(status);
    if (!target_exists) {
        error.clear();
        std::filesystem::rename(temporary_path, final_path, error);
        if (error) {
            throw std::runtime_error("failed to publish temporary index: " +
                                     error.message());
        }
        return;
    }
    if (!std::filesystem::is_regular_file(status)) {
        throw std::runtime_error(
            "output index path must be a regular file: " +
            final_path.string());
    }

    const auto backup_path = UniqueSibling(final_path, "backup");
    std::filesystem::rename(final_path, backup_path, error);
    if (error) {
        throw std::runtime_error("failed to prepare output index replacement: " +
                                 error.message());
    }

    error.clear();
    std::filesystem::rename(temporary_path, final_path, error);
    if (error) {
        const auto publish_error = error.message();
        std::error_code restore_error;
        std::filesystem::rename(backup_path, final_path, restore_error);
        if (restore_error) {
            throw std::runtime_error(
                "failed to publish temporary index: " + publish_error +
                "; failed to restore previous index from " +
                backup_path.string() + ": " + restore_error.message());
        }
        throw std::runtime_error("failed to publish temporary index: " +
                                 publish_error);
    }

    error.clear();
    std::filesystem::remove(backup_path, error);
    if (error) {
        throw std::runtime_error("published index but failed to remove backup " +
                                 backup_path.string() + ": " +
                                 error.message());
    }
}

void Build(const Config &config) {
    RejectDatasetIndexCollision(config);
    const auto point_shape = InspectVectorFile(config.dataset_path);
    if (point_shape.count != config.data_size) {
        throw std::runtime_error("point count does not match -N");
    }

    FlatVectors<float> points;
    ReadBinaryVectors(config.dataset_path, points, config.data_size);
    if (points.size() != config.data_size ||
        points.dim() != point_shape.dimension) {
        throw std::runtime_error("loaded point shape does not match its header");
    }

    CreateOutputDirectory(config.index_path);

    hnswlib::L2Space space(points.dim());
    hnswlib::HierarchicalNSW<float> index(
        &space, points.size(), config.M, config.ef_construction, config.seed);

    const auto started = std::chrono::steady_clock::now();
    for (std::size_t label = 0; label < points.size(); ++label) {
        index.addPoint(points[label], static_cast<hnswlib::labeltype>(label));
    }
    const auto stopped = std::chrono::steady_clock::now();

    const auto final_path = std::filesystem::path(config.index_path);
    const auto temporary_path = UniqueSibling(final_path, "tmp");
    RemoveOnExit temporary_cleanup(temporary_path);
    index.saveIndex(temporary_path.string());
    IndexFileSize(temporary_path, "temporary index file");
    try {
        hnswlib::HierarchicalNSW<float> loaded(&space,
                                                temporary_path.string());
        if (loaded.cur_element_count != points.size() ||
            loaded.M_ != config.M ||
            loaded.ef_construction_ != config.ef_construction) {
            throw std::runtime_error(
                "loaded index parameters do not match the build request");
        }
    } catch (const std::exception &error) {
        throw std::runtime_error("failed to verify temporary index: " +
                                 std::string(error.what()));
    }
    PublishIndex(temporary_path, final_path);
    temporary_cleanup.release();

    const auto index_size =
        IndexFileSize(final_path, "published index file");
    const double build_time_ms =
        std::chrono::duration<double, std::milli>(stopped - started).count();
    std::cout << std::fixed << std::setprecision(6)
              << "[MA-Postfilter-HNSW][build] BuildTimeMs=" << build_time_ms
              << " IndexSizeBytes=" << index_size
              << " PointCount=" << points.size()
              << " Dimension=" << points.dim() << " M=" << config.M
              << " EfConstruction=" << config.ef_construction
              << " Seed=" << config.seed << '\n';
}

}  // namespace

int main(int argc, char **argv) {
    try {
        const auto config = ParseArguments(argc, argv);
        Build(config);
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "Error: " << error.what() << '\n';
        PrintUsage(argv[0]);
        return 1;
    }
}
