#include "multi_attr/attribute_store.h"
#include "multi_attr/winfilter_style_index.h"
#include "reader.h"

#include <charconv>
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
    std::string dataset_path;
    std::uint32_t data_size = 0;
    std::string attrs_path;
    std::uint32_t attr_dim = 0;
    std::string index_dir;
    std::uint32_t min_node_size = 0;
    std::uint32_t M = 0;
    std::uint32_t ef_construction = 0;
    std::uint32_t seed = 0;
};

struct VectorShape {
    std::uint32_t count = 0;
    std::uint32_t dimension = 0;
};

void PrintUsage(const char *program) {
    std::cout
        << "Usage: " << program
        << " -dataset_path DATA -N DATA_SIZE -attrs_path ATTRS"
           " -attr_dim DIM -index_dir DIR -min_node_size SIZE"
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
        "-dataset_path", "-N",           "-attrs_path",
        "-attr_dim",    "-index_dir",   "-min_node_size",
        "-M",           "-ef_construction", "-seed"};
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
        } else if (flag == "-attrs_path") {
            config.attrs_path = value;
        } else if (flag == "-attr_dim") {
            config.attr_dim = ParseUint32(value, flag, true);
        } else if (flag == "-index_dir") {
            config.index_dir = value;
        } else if (flag == "-min_node_size") {
            config.min_node_size = ParseUint32(value, flag, true);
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
    if (config.dataset_path.empty() || config.attrs_path.empty() ||
        config.index_dir.empty()) {
        throw std::invalid_argument("paths must not be empty");
    }
    if (config.M < 2 || config.M > 10000) {
        throw std::invalid_argument("-M must be between 2 and 10000");
    }
    if (config.ef_construction < config.M) {
        throw std::invalid_argument(
            "-ef_construction must be at least -M");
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
    std::error_code error;
    const auto size = std::filesystem::file_size(path, error);
    const auto expected = header_size + count * dimension * sizeof(float);
    if (error || size != expected) {
        throw std::runtime_error(
            "point vector payload does not match its shape");
    }
    return shape;
}

bool IsAncestorOrSame(const std::filesystem::path &ancestor,
                      const std::filesystem::path &path) {
    auto left = ancestor.begin();
    auto right = path.begin();
    for (; left != ancestor.end(); ++left, ++right) {
        if (right == path.end() || *left != *right) {
            return false;
        }
    }
    return true;
}

void RejectOverlap(const std::string &input, const std::string &index_dir) {
    const auto input_path =
        std::filesystem::absolute(std::filesystem::path(input))
            .lexically_normal();
    const auto output_path =
        std::filesystem::absolute(std::filesystem::path(index_dir))
            .lexically_normal();
    if (IsAncestorOrSame(output_path, input_path) ||
        IsAncestorOrSame(input_path, output_path)) {
        throw std::invalid_argument(
            "input/output path overlap: " + input_path.string() + " and " +
            output_path.string());
    }
}

void Build(const Config &config) {
    RejectOverlap(config.dataset_path, config.index_dir);
    RejectOverlap(config.attrs_path, config.index_dir);
    const auto shape = InspectVectorFile(config.dataset_path);
    if (shape.count != config.data_size) {
        throw std::runtime_error("point count does not match -N");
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
    ReadBinaryVectors(config.dataset_path, points, config.data_size);
    if (points.size() != config.data_size || points.dim() != shape.dimension) {
        throw std::runtime_error("loaded point shape does not match header");
    }

    const auto stats = multi_attr::WinFilterStyleIndex::buildAndSave(
        points, attributes, config.index_dir,
        {config.min_node_size, config.M, config.ef_construction, config.seed});
    std::cout << std::fixed << std::setprecision(6)
              << "[MA-WinFilter-style][build] BuildTimeMs="
              << stats.build_time_ms << " IndexSizeBytes="
              << stats.index_size_bytes << " PointCount=" << points.size()
              << " Dimension=" << points.dim()
              << " AttrDim=" << attributes.dim()
              << " MinNodeSize=" << config.min_node_size
              << " HnswNodeCount=" << stats.hnsw_node_count
              << " LogicalNodeCount=" << stats.logical_node_count
              << " M=" << config.M
              << " EfConstruction=" << config.ef_construction
              << " Seed=" << config.seed << '\n';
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
