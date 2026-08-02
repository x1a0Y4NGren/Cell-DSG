#include "data_wrapper.h"
#include "multi_attr/attribute_store.h"
#include "multi_attr/multi_attribute_workload.h"
#include "reader.h"

#include <charconv>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <system_error>
#include <unordered_set>
#include <vector>

#include <unistd.h>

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
    std::uint32_t seed = 0;
};

struct VectorShape {
    std::uint32_t count;
    std::uint32_t dimension;
};

void PrintUsage(const char *program) {
    std::cout
        << "Usage: " << program
        << " -dataset NAME -N DATA_SIZE -dataset_path DATA -query_path QUERIES"
           " -attrs_path ATTRS -attr_dim DIM -query_num NUM -query_k TOPK"
           " -groundtruth_root DIR -seed SEED\n";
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
        throw std::invalid_argument(flag + " requires an ASCII unsigned integer");
    }
    for (const char character : text) {
        if (character < '0' || character > '9') {
            throw std::invalid_argument(flag +
                                        " requires an ASCII unsigned integer");
        }
    }
    std::uint32_t value = 0;
    const auto result = std::from_chars(text.data(), text.data() + text.size(), value);
    if (result.ec != std::errc{} || result.ptr != text.data() + text.size() ||
        (require_positive && value == 0)) {
        throw std::invalid_argument(flag + " is out of range");
    }
    return value;
}

Config ParseArguments(int argc, char **argv) {
    Config config;
    std::unordered_set<std::string> supplied;
    for (int index = 1; index < argc; ++index) {
        const std::string flag = argv[index];
        if (flag == "-h" || flag == "--help") {
            PrintUsage(argv[0]);
            std::exit(0);
        }
        const std::unordered_set<std::string> known_flags{
            "-dataset",          "-N",          "-dataset_path",
            "-query_path",       "-attrs_path", "-attr_dim",
            "-query_num",        "-query_k",    "-groundtruth_root",
            "-seed"};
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
            config.data_size = ParseUint32(value, flag, true);
        } else if (flag == "-dataset_path") {
            config.dataset_path = value;
        } else if (flag == "-query_path") {
            config.query_path = value;
        } else if (flag == "-attrs_path") {
            config.attrs_path = value;
        } else if (flag == "-attr_dim") {
            config.attr_dim = ParseUint32(value, flag, true);
        } else if (flag == "-query_num") {
            config.query_num = ParseUint32(value, flag, true);
        } else if (flag == "-query_k") {
            config.query_k = ParseUint32(value, flag, true);
        } else if (flag == "-groundtruth_root") {
            config.groundtruth_root = value;
        } else if (flag == "-seed") {
            config.seed = ParseUint32(value, flag, false);
        }
    }

    const std::unordered_set<std::string> required_flags{
        "-dataset",          "-N",          "-dataset_path",
        "-query_path",       "-attrs_path", "-attr_dim",
        "-query_num",        "-query_k",    "-groundtruth_root",
        "-seed"};
    for (const auto &flag : required_flags) {
        if (supplied.count(flag) == 0) {
            throw std::invalid_argument("missing required flag: " + flag);
        }
    }
    const auto dataset_path = std::filesystem::path(config.dataset);
    if (config.dataset.empty() || config.dataset == "." || config.dataset == ".." ||
        dataset_path.is_absolute() || config.dataset.find('/') != std::string::npos ||
        config.dataset.find('\\') != std::string::npos) {
        throw std::invalid_argument(
            "dataset must be one safe relative path component");
    }
    if (config.dataset_path.empty() || config.query_path.empty() ||
        config.attrs_path.empty() || config.groundtruth_root.empty()) {
        throw std::invalid_argument("paths must not be empty");
    }
    return config;
}

VectorShape InspectVectorFile(const std::string &path,
                              const std::string &description) {
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        throw std::runtime_error("failed to open " + description + " file: " + path);
    }
    VectorShape shape{};
    if (!input.read(reinterpret_cast<char *>(&shape.count), sizeof(shape.count)) ||
        !input.read(reinterpret_cast<char *>(&shape.dimension), sizeof(shape.dimension))) {
        throw std::runtime_error("failed to read " + description + " vector header");
    }
    if (shape.dimension == 0) {
        throw std::runtime_error(description + " vector dimension must be positive");
    }

    constexpr std::uintmax_t header_size = 2U * sizeof(std::uint32_t);
    const auto value_count = static_cast<std::uintmax_t>(shape.count) * shape.dimension;
    if (value_count > (std::numeric_limits<std::uintmax_t>::max() - header_size) /
                          sizeof(float)) {
        throw std::runtime_error(description + " vector shape is too large");
    }
    const auto expected_size = header_size + value_count * sizeof(float);
    std::error_code error;
    const auto actual_size = std::filesystem::file_size(path, error);
    if (error || actual_size != expected_size) {
        throw std::runtime_error(description +
                                 " vector payload does not match its shape");
    }
    return shape;
}

std::filesystem::path CreateTemporarySibling(
    const std::filesystem::path &final_path) {
    auto pattern =
        (final_path.parent_path() /
         (final_path.filename().string() + ".tmp.XXXXXX"))
            .string();
    std::vector<char> writable_pattern(pattern.begin(), pattern.end());
    writable_pattern.push_back('\0');
    const int descriptor = ::mkstemp(writable_pattern.data());
    if (descriptor == -1) {
        const int saved_errno = errno;
        throw std::runtime_error(
            "failed to create temporary workload file: " +
            std::string(std::strerror(saved_errno)));
    }
    if (::close(descriptor) != 0) {
        const int saved_errno = errno;
        ::unlink(writable_pattern.data());
        throw std::runtime_error(
            "failed to close temporary workload file: " +
            std::string(std::strerror(saved_errno)));
    }
    return std::filesystem::path(writable_pattern.data());
}

template <typename Writer, typename Verifier>
void PublishAtomically(const std::filesystem::path &final_path,
                       Writer writer,
                       Verifier verifier) {
    const auto temporary_path = CreateTemporarySibling(final_path);
    try {
        writer(temporary_path.string());
        verifier(temporary_path.string());
        std::error_code rename_error;
        std::filesystem::rename(temporary_path, final_path, rename_error);
        if (rename_error) {
            throw std::runtime_error("failed to publish workload file " +
                                     final_path.string() + ": " +
                                     rename_error.message());
        }
    } catch (...) {
        std::error_code cleanup_error;
        std::filesystem::remove(temporary_path, cleanup_error);
        throw;
    }
}

void Generate(const Config &config) {
    const auto point_shape = InspectVectorFile(config.dataset_path, "point");
    const auto query_shape = InspectVectorFile(config.query_path, "query");
    if (point_shape.count != config.data_size) {
        throw std::runtime_error("point count does not match -N");
    }
    if (query_shape.count < config.query_num) {
        throw std::runtime_error("query file contains fewer vectors than -query_num");
    }
    if (query_shape.dimension != point_shape.dimension) {
        throw std::runtime_error("point and query dimensions do not match");
    }

    const auto attributes = multi_attr::AttributeStore::load(config.attrs_path);
    if (attributes.size() != config.data_size) {
        throw std::runtime_error("attribute count does not match -N");
    }
    if (attributes.dim() != config.attr_dim) {
        throw std::runtime_error("attribute dimension does not match -attr_dim");
    }

    FlatVectors<float> points;
    FlatVectors<float> queries;
    ReadBinaryVectors(config.dataset_path, points, config.data_size);
    ReadBinaryVectors(config.query_path, queries, config.query_num);
    if (points.size() != config.data_size || points.dim() != point_shape.dimension) {
        throw std::runtime_error("loaded point shape does not match its header");
    }
    if (queries.size() != config.query_num || queries.dim() != query_shape.dimension) {
        throw std::runtime_error("loaded query shape does not match the requested shape");
    }

    const auto output_dir = std::filesystem::path(config.groundtruth_root) /
                            config.dataset /
                            ("A" + std::to_string(config.attr_dim));
    std::filesystem::create_directories(output_dir);
    for (std::size_t ratio_id = 0; ratio_id < DataWrapper::kRangeRatios.size();
         ++ratio_id) {
        const double ratio = DataWrapper::kRangeRatios[ratio_id];
        const auto workload = multi_attr::BuildExactWorkload(
            points, queries, attributes, config.query_k, ratio,
            config.seed + static_cast<std::uint32_t>(ratio_id));
        const auto ranges_name = multi_attr::BuildWorkloadFileName(
            ratio, config.query_k, config.query_num, config.data_size,
            config.attr_dim, multi_attr::WorkloadFileKind::Ranges);
        const auto neighbors_name = multi_attr::BuildWorkloadFileName(
            ratio, config.query_k, config.query_num, config.data_size,
            config.attr_dim, multi_attr::WorkloadFileKind::Neighbors);
        PublishAtomically(
            output_dir / ranges_name,
            [&](const std::string &temporary_path) {
                multi_attr::SaveRanges(temporary_path, workload.ranges,
                                       workload.attr_dim);
            },
            [&](const std::string &temporary_path) {
                const auto loaded =
                    multi_attr::LoadRanges(temporary_path, workload.attr_dim);
                if (loaded.size() != workload.ranges.size()) {
                    throw std::runtime_error(
                        "temporary ranges shape does not match workload");
                }
            });
        PublishAtomically(
            output_dir / neighbors_name,
            [&](const std::string &temporary_path) {
                multi_attr::SaveNeighbors(temporary_path, workload.groundtruth);
            },
            [&](const std::string &temporary_path) {
                const auto loaded =
                    multi_attr::LoadNeighbors(temporary_path, workload.topk);
                if (loaded.size() != workload.groundtruth.size() ||
                    loaded.dim() != workload.groundtruth.dim()) {
                    throw std::runtime_error(
                        "temporary neighbors shape does not match workload");
                }
            });
    }
}

}  // namespace

int main(int argc, char **argv) {
    try {
        const auto config = ParseArguments(argc, argv);
        Generate(config);
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "Error: " << error.what() << '\n';
        PrintUsage(argv[0]);
        return 1;
    }
}
