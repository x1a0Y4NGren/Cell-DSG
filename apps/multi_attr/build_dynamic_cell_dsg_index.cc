#include "data_wrapper.h"
#include "dynamic_cell_dsg_cli_helpers.h"
#include "multi_attr/attribute_store.h"
#include "multi_attr/cell_dsg.h"
#include "multi_attr/dynamic_label_split.h"
#include "multi_attr/remaining_labels.h"
#include "reader.h"

#include <algorithm>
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
#include <numeric>
#include <optional>
#include <random>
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
    std::optional<double> initial_ratio;
    std::optional<std::size_t> initial_size;
    std::uint32_t dsg_k = 0;
    std::uint32_t ef_construction = 0;
    std::uint32_t ef_max = 0;
    float alpha = 0.0F;
    std::uint32_t min_cell_size = 64;
    std::uint32_t seed = 2025;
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
        << " -dataset NAME -N DATA_SIZE -dataset_path DATA"
           " [-query_path QUERIES]"
           " -attrs_path ATTRS -attr_dim DIM -segments_per_attr SEGMENTS"
           " -index_dir DIR [-initial_labels_path FILE]"
           " -remaining_labels_path FILE"
           " [-initial_ratio RATIO | -initial_size SIZE]"
           " -k K -ef_construction EF -ef_max EF_MAX -alpha ALPHA"
           " [-min_cell_size 64] [-seed 2025]\n";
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

std::size_t ParseSize(const std::string &text, const std::string &flag) {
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
    std::uint64_t value = 0;
    const auto parsed =
        std::from_chars(text.data(), text.data() + text.size(), value);
    if (parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size() ||
        value > std::numeric_limits<std::size_t>::max()) {
        throw std::invalid_argument(flag + " is out of range");
    }
    return static_cast<std::size_t>(value);
}

double ParseFiniteDouble(const std::string &text, const std::string &flag) {
    if (text.empty()) {
        throw std::invalid_argument(flag + " requires a finite number");
    }
    errno = 0;
    char *end = nullptr;
    const double value = std::strtod(text.c_str(), &end);
    if (errno == ERANGE || end != text.c_str() + text.size() ||
        !std::isfinite(value)) {
        throw std::invalid_argument(flag + " requires a finite number");
    }
    return value;
}

float ParsePositiveFloat(const std::string &text, const std::string &flag) {
    const double value = ParseFiniteDouble(text, flag);
    if (value <= 0.0 || value > std::numeric_limits<float>::max()) {
        throw std::invalid_argument(flag + " must be finite and positive");
    }
    const float converted = static_cast<float>(value);
    if (!std::isfinite(converted) || converted <= 0.0F) {
        throw std::invalid_argument(flag + " must be finite and positive");
    }
    return converted;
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
        "-initial_ratio",    "-initial_size",    "-k",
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
        } else if (flag == "-initial_labels_path") {
            config.initial_labels_path = value;
        } else if (flag == "-remaining_labels_path") {
            config.remaining_labels_path = value;
        } else if (flag == "-initial_ratio") {
            config.initial_ratio = ParseFiniteDouble(value, flag);
        } else if (flag == "-initial_size") {
            config.initial_size = ParseSize(value, flag);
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
    const std::unordered_set<std::string> optional_flags{
        "-query_path", "-initial_ratio", "-initial_size", "-min_cell_size",
        "-seed", "-initial_labels_path"};
    for (const auto &flag : known_flags) {
        if (optional_flags.count(flag) == 0 && supplied.count(flag) == 0) {
            throw std::invalid_argument("missing required flag: " + flag);
        }
    }
    if (config.initial_ratio.has_value() && config.initial_size.has_value()) {
        throw std::invalid_argument(
            "-initial_ratio and -initial_size are mutually exclusive");
    }
    if (config.initial_labels_path.has_value() &&
        (config.initial_ratio.has_value() || config.initial_size.has_value())) {
        throw std::invalid_argument(
            "canonical mode forbids -initial_ratio and -initial_size");
    }
    if (config.initial_ratio.has_value() &&
        (*config.initial_ratio <= 0.0 || *config.initial_ratio >= 1.0)) {
        throw std::invalid_argument(
            "initial subset ratio must be between 0 and 1");
    }
    if (!IsSafeDatasetComponent(config.dataset)) {
        throw std::invalid_argument(
            "dataset must be one safe relative path component");
    }
    if (config.dataset_path.empty() || config.attrs_path.empty() ||
        config.index_dir.empty() || config.remaining_labels_path.empty() ||
        (config.initial_labels_path.has_value() &&
         config.initial_labels_path->empty()) ||
        (supplied.count("-query_path") != 0 && config.query_path.empty())) {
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

std::filesystem::path ResolvePath(const std::string &path) {
    std::error_code error;
    const auto resolved = std::filesystem::weakly_canonical(
        std::filesystem::absolute(std::filesystem::path(path)), error);
    if (error) {
        throw std::invalid_argument("failed to resolve path: " + path);
    }
    return resolved;
}

void RejectOverlap(const std::string &left_text,
                   const std::string &right_text) {
    const auto left = ResolvePath(left_text);
    const auto right = ResolvePath(right_text);
    if (dynamic_cell_dsg_cli::PathsOverlap(
            left, right,
            dynamic_cell_dsg_cli::NativePathsAreCaseInsensitive())) {
        throw std::invalid_argument("input/output path overlap: " +
                                    left.string() + " and " + right.string());
    }
}

std::uintmax_t DirectorySize(const std::filesystem::path &directory) {
    std::error_code error;
    std::uintmax_t total = 0;
    std::filesystem::recursive_directory_iterator iterator(directory, error);
    const std::filesystem::recursive_directory_iterator end;
    if (error) {
        throw std::runtime_error("failed to inspect published index directory");
    }
    while (iterator != end) {
        if (iterator->is_regular_file(error)) {
            if (error) {
                throw std::runtime_error(
                    "failed to inspect published index entry");
            }
            const auto entry_size = iterator->file_size(error);
            if (error) {
                throw std::runtime_error(
                    "failed to inspect published index file size");
            }
            total = dynamic_cell_dsg_cli::CheckedAddIndexSize(
                total, entry_size);
        } else if (error) {
            throw std::runtime_error("failed to inspect published index entry");
        }
        iterator.increment(error);
        if (error) {
            throw std::runtime_error(
                "failed to traverse published index directory");
        }
    }
    return total;
}

void Build(const Config &config) {
    RejectOverlap(config.dataset_path, config.index_dir);
    RejectOverlap(config.attrs_path, config.index_dir);
    RejectOverlap(config.dataset_path, config.remaining_labels_path);
    RejectOverlap(config.attrs_path, config.remaining_labels_path);
    RejectOverlap(config.index_dir, config.remaining_labels_path);
    if (config.initial_labels_path.has_value()) {
        RejectOverlap(config.dataset_path, *config.initial_labels_path);
        RejectOverlap(config.attrs_path, *config.initial_labels_path);
        RejectOverlap(config.index_dir, *config.initial_labels_path);
        RejectOverlap(*config.initial_labels_path, config.remaining_labels_path);
    }

    const auto point_shape = InspectVectorFile(config.dataset_path, "point");
    if (point_shape.count != config.data_size) {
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

    DataWrapper data(1, 1, config.dataset, static_cast<int>(config.data_size));
    {
        ScopedCoutSilencer silence_loading;
        ReadBinaryVectors(config.dataset_path, data.nodes, config.data_size);
    }
    if (data.nodes.size() != config.data_size ||
        data.nodes.dim() != point_shape.dimension) {
        throw std::runtime_error("loaded vector shape does not match header");
    }
    data.data_dim = data.nodes.dim();

    std::vector<unsigned> initial;
    std::vector<unsigned> remaining;
    if (config.initial_labels_path.has_value()) {
        const auto split = multi_attr::LoadAndValidateDynamicLabelSplit(
            *config.initial_labels_path, config.remaining_labels_path,
            config.data_size);
        initial = split.initial_labels;
        remaining = split.remaining_labels;
    } else {
        const std::size_t initial_size = config.initial_size.has_value()
            ? *config.initial_size
            : static_cast<std::size_t>(std::floor(
                  config.initial_ratio.value_or(0.5) * config.data_size));
        if (initial_size == 0 || initial_size >= config.data_size) {
            throw std::invalid_argument(
                "initial subset must leave remaining labels");
        }
        std::vector<unsigned> shuffled(config.data_size);
        std::iota(shuffled.begin(), shuffled.end(), 0U);
        std::mt19937 generator(config.seed);
        std::shuffle(shuffled.begin(), shuffled.end(), generator);
        initial.assign(shuffled.begin(), shuffled.begin() + initial_size);
        remaining.assign(shuffled.begin() + initial_size, shuffled.end());
        std::sort(initial.begin(), initial.end());
        std::sort(remaining.begin(), remaining.end());
    }

    multi_attr::CellDsgBuildStats stats;
    {
        ScopedCoutSilencer silence_construction;
        stats = multi_attr::CellDSGIndex::buildSubsetAndSave(
            data, attributes, config.index_dir,
            {config.segments_per_attr, config.min_cell_size, config.dsg_k,
             config.ef_construction, config.ef_max, config.alpha, config.seed},
            initial);
    }
    if (!config.initial_labels_path.has_value()) {
        multi_attr::SaveRemainingLabels(config.remaining_labels_path, remaining);
    }
    const auto published_size = DirectorySize(config.index_dir);

    std::cout << std::fixed << std::setprecision(6)
              << "[DynamicCellDSG][Build] BuildTimeMs=" << stats.build_time_ms
              << " IndexSizeBytes=" << published_size
              << " InitialSize=" << initial.size()
              << " RemainingSize=" << remaining.size()
              << " TotalCells=" << stats.total_cells
              << " NonEmptyCells=" << stats.non_empty_cells
              << " DsgCells=" << stats.dsg_cells
              << " BruteCells=" << stats.brute_cells
              << " AvgCellSize=" << stats.average_cell_size
              << " MinCellSize=" << stats.minimum_cell_size
              << " MaxCellSize=" << stats.maximum_cell_size << '\n';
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
