#include "data_wrapper.h"
#include "multi_attr/attribute_store.h"
#include "multi_attr/cell_dsg.h"
#if defined(CELL_DSG_ENABLE_TEST_HOOKS)
#include "multi_attr/cell_dsg_test_hooks.h"
#endif

#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <streambuf>
#include <stdexcept>
#include <string>
#include <system_error>
#include <unordered_set>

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
    std::uint32_t dsg_k = 0;
    std::uint32_t ef_construction = 0;
    std::uint32_t ef_max = 0;
    float alpha = 0.0F;
    std::uint32_t min_cell_size = 64;
    std::uint32_t seed = 0;
};

struct VectorShape {
    std::uint32_t count = 0;
    std::uint32_t dimension = 0;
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
           " -index_dir DIR -k K -ef_construction EF -ef_max EF_MAX"
           " -alpha ALPHA [-min_cell_size 64] -seed SEED\n";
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

float ParsePositiveFloat(const std::string &text, const std::string &flag) {
    if (text.empty()) {
        throw std::invalid_argument(flag + " requires a finite number");
    }
    errno = 0;
    char *end = nullptr;
    const float value = std::strtof(text.c_str(), &end);
    if (errno == ERANGE || end != text.c_str() + text.size() ||
        !std::isfinite(value) || value <= 0.0F) {
        throw std::invalid_argument(flag + " must be finite and positive");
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
        "-segments_per_attr", "-index_dir",       "-k",
        "-ef_construction",  "-ef_max",          "-alpha",
        "-min_cell_size",    "-seed"};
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
            config.data_size = ParseUint32(value, flag, true);
        } else if (flag == "-dataset_path") {
            config.dataset_path = value;
        } else if (flag == "-query_path") {
            config.query_path = value;
        } else if (flag == "-attrs_path") {
            config.attrs_path = value;
        } else if (flag == "-attr_dim") {
            config.attr_dim = ParseUint32(value, flag, true);
        } else if (flag == "-segments_per_attr") {
            config.segments_per_attr = ParseUint32(value, flag, true);
        } else if (flag == "-index_dir") {
            config.index_dir = value;
        } else if (flag == "-k") {
            config.dsg_k = ParseUint32(value, flag, true);
        } else if (flag == "-ef_construction") {
            config.ef_construction = ParseUint32(value, flag, true);
        } else if (flag == "-ef_max") {
            config.ef_max = ParseUint32(value, flag, true);
        } else if (flag == "-alpha") {
            config.alpha = ParsePositiveFloat(value, flag);
        } else if (flag == "-min_cell_size") {
            config.min_cell_size = ParseUint32(value, flag, true);
        } else {
            config.seed = ParseUint32(value, flag, false);
        }
    }
    for (const auto &flag : known_flags) {
        if (flag != "-min_cell_size" && supplied.count(flag) == 0) {
            throw std::invalid_argument("missing required flag: " + flag);
        }
    }
    if (!IsSafeDatasetComponent(config.dataset)) {
        throw std::invalid_argument(
            "dataset must be one safe relative path component");
    }
    if (config.dataset_path.empty() || config.query_path.empty() ||
        config.attrs_path.empty() || config.index_dir.empty()) {
        throw std::invalid_argument("paths must not be empty");
    }
    if (config.data_size > static_cast<std::uint32_t>(
                               std::numeric_limits<int>::max())) {
        throw std::invalid_argument("-N cannot be represented");
    }
    if (config.attr_dim < 2) {
        throw std::invalid_argument("-attr_dim must be at least 2");
    }
    if (config.dsg_k < 2) {
        throw std::invalid_argument("-k must be at least 2");
    }
    if (config.ef_construction < config.dsg_k) {
        throw std::invalid_argument("-ef_construction must be at least -k");
    }
    if (config.ef_max < config.dsg_k) {
        throw std::invalid_argument("-ef_max must be at least -k");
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
    std::error_code input_error;
    std::error_code output_error;
    const auto input_path = std::filesystem::weakly_canonical(
        std::filesystem::absolute(std::filesystem::path(input)), input_error);
    const auto output_path = std::filesystem::weakly_canonical(
        std::filesystem::absolute(std::filesystem::path(index_dir)),
        output_error);
    if (input_error || output_error) {
        throw std::invalid_argument(
            "failed to resolve paths for input/output overlap validation");
    }
    if (IsAncestorOrSame(output_path, input_path) ||
        IsAncestorOrSame(input_path, output_path)) {
        throw std::invalid_argument("input/output path overlap: " +
                                    input_path.string() + " and " +
                                    output_path.string());
    }
}

void Build(const Config &config) {
    RejectOverlap(config.dataset_path, config.index_dir);
    RejectOverlap(config.query_path, config.index_dir);
    RejectOverlap(config.attrs_path, config.index_dir);

    const auto point_shape = InspectVectorFile(config.dataset_path, "point");
    const auto query_shape = InspectVectorFile(config.query_path, "query");
    if (point_shape.count != config.data_size) {
        throw std::runtime_error("point count does not match -N");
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

    DataWrapper data(1, 1, config.dataset, static_cast<int>(config.data_size));
    auto dataset_path = config.dataset_path;
    auto query_path = config.query_path;
    multi_attr::CellDsgBuildStats stats;
    {
        ScopedCoutSilencer silence_loading_and_construction;
        data.readData(dataset_path, query_path);
        if (data.nodes.size() != config.data_size ||
            data.nodes.dim() != point_shape.dimension ||
            data.querys.size() != 1 ||
            data.querys.dim() != query_shape.dimension) {
            throw std::runtime_error("loaded vector shape does not match header");
        }
#if defined(CELL_DSG_ENABLE_TEST_HOOKS)
        const char *publication_fault =
            std::getenv("CELL_DSG_TEST_PUBLICATION_FAULT");
        if (publication_fault != nullptr) {
            if (std::string(publication_fault) != "staging-install") {
                throw std::invalid_argument(
                    "unknown CELL_DSG_TEST_PUBLICATION_FAULT value");
            }
            multi_attr::cell_dsg_test::SetPublicationFaults(
                multi_attr::cell_dsg_test::kFailStagingInstall);
        }
#endif
        stats = multi_attr::CellDSGIndex::buildAndSave(
            data, attributes, config.index_dir,
            {config.segments_per_attr, config.min_cell_size, config.dsg_k,
             config.ef_construction, config.ef_max, config.alpha, config.seed});
    }
    std::cout << std::fixed << std::setprecision(6)
              << "[Cell-DSG][build] BuildTimeMs=" << stats.build_time_ms
              << " IndexSizeBytes=" << stats.index_size_bytes
              << " TotalCells=" << stats.total_cells
              << " NonEmptyCells=" << stats.non_empty_cells
              << " DsgCells=" << stats.dsg_cells
              << " BruteCells=" << stats.brute_cells
              << " AvgCellSize=" << stats.average_cell_size
              << " MinCellSize=" << stats.minimum_cell_size
              << " MaxCellSize=" << stats.maximum_cell_size
              << " SegmentsPerAttr=" << config.segments_per_attr
              << " AttrDim=" << config.attr_dim << '\n';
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
