#include "multi_attr/dynamic_label_split.h"

#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <system_error>
#include <unordered_set>

namespace {

struct Config {
    bool verify = false;
    std::uint64_t point_count = 0;
    std::uint32_t seed = 0;
    std::optional<std::string> initial_ratio_text;
    std::optional<double> initial_ratio;
    std::optional<std::uint64_t> initial_size;
    std::string initial_path;
    std::string remaining_path;
    std::string sidecar_path;
};

void PrintUsage(const char *program) {
    std::cout << "Usage: " << program
              << " [--verify] -N N -seed SEED"
                 " [-initial_ratio RATIO | -initial_size SIZE]"
                 " -initial_labels_path FILE -remaining_labels_path FILE"
                 " -sidecar_path FILE\n";
}

std::string RequireValue(int &index, int argc, char **argv,
                         const std::string &flag) {
    if (index + 1 >= argc) {
        throw std::invalid_argument(flag + " requires a value");
    }
    return argv[++index];
}

std::uint64_t ParseUint64(const std::string &text, const std::string &flag) {
    if (text.empty()) {
        throw std::invalid_argument(flag + " requires an unsigned integer");
    }
    std::uint64_t value = 0;
    const auto parsed = std::from_chars(text.data(), text.data() + text.size(), value);
    if (parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size()) {
        throw std::invalid_argument(flag + " requires an unsigned integer");
    }
    return value;
}

double ParseRatio(const std::string &text) {
    errno = 0;
    char *end = nullptr;
    const double value = std::strtod(text.c_str(), &end);
    if (text.empty() || errno == ERANGE || end != text.c_str() + text.size() ||
        !std::isfinite(value) || value <= 0.0 || value >= 1.0) {
        throw std::invalid_argument("-initial_ratio must be finite and in (0,1)");
    }
    return value;
}

Config ParseArguments(int argc, char **argv) {
    Config config;
    std::unordered_set<std::string> supplied;
    const std::unordered_set<std::string> value_flags{
        "-N", "-seed", "-initial_ratio", "-initial_size",
        "-initial_labels_path", "-remaining_labels_path", "-sidecar_path",
    };
    for (int index = 1; index < argc; ++index) {
        const std::string flag = argv[index];
        if (flag == "-h" || flag == "--help") {
            PrintUsage(argv[0]);
            std::exit(0);
        }
        if (flag == "--verify") {
            if (!supplied.insert(flag).second) {
                throw std::invalid_argument("duplicate flag: " + flag);
            }
            config.verify = true;
            continue;
        }
        if (value_flags.count(flag) == 0U) {
            throw std::invalid_argument("unknown flag: " + flag);
        }
        if (!supplied.insert(flag).second) {
            throw std::invalid_argument("duplicate flag: " + flag);
        }
        const auto value = RequireValue(index, argc, argv, flag);
        if (flag == "-N") {
            config.point_count = ParseUint64(value, flag);
        } else if (flag == "-seed") {
            const auto parsed = ParseUint64(value, flag);
            if (parsed > std::numeric_limits<std::uint32_t>::max()) {
                throw std::invalid_argument("-seed is out of range");
            }
            config.seed = static_cast<std::uint32_t>(parsed);
        } else if (flag == "-initial_ratio") {
            config.initial_ratio_text = value;
            config.initial_ratio = ParseRatio(value);
        } else if (flag == "-initial_size") {
            config.initial_size = ParseUint64(value, flag);
        } else if (flag == "-initial_labels_path") {
            config.initial_path = value;
        } else if (flag == "-remaining_labels_path") {
            config.remaining_path = value;
        } else {
            config.sidecar_path = value;
        }
    }

    for (const auto &required : {"-N", "-seed", "-initial_labels_path",
                                 "-remaining_labels_path", "-sidecar_path"}) {
        if (supplied.count(required) == 0U) {
            throw std::invalid_argument(std::string("missing required flag: ") + required);
        }
    }
    if (config.point_count == 0U ||
        config.point_count > std::numeric_limits<std::uint32_t>::max()) {
        throw std::invalid_argument("-N must be in [1, UINT32_MAX]");
    }
    if (config.initial_path.empty() || config.remaining_path.empty() ||
        config.sidecar_path.empty()) {
        throw std::invalid_argument("artifact paths must not be empty");
    }
    if (config.verify) {
        if (config.initial_ratio.has_value() || config.initial_size.has_value()) {
            throw std::invalid_argument(
                "--verify does not accept -initial_ratio or -initial_size");
        }
    } else if (config.initial_ratio.has_value() == config.initial_size.has_value()) {
        throw std::invalid_argument(
            "exactly one of -initial_ratio and -initial_size is required");
    }
    return config;
}

void Run(const Config &config) {
    if (config.verify) {
        (void)multi_attr::LoadAndValidateDynamicSplitArtifact(
            config.sidecar_path, config.point_count, config.seed,
            config.initial_path, config.remaining_path);
        return;
    }

    std::uint64_t initial_count = 0;
    if (config.initial_ratio.has_value()) {
        initial_count = static_cast<std::uint64_t>(std::floor(
            *config.initial_ratio * static_cast<double>(config.point_count)));
    } else {
        initial_count = *config.initial_size;
    }
    if (initial_count == 0U || initial_count >= config.point_count) {
        throw std::invalid_argument("initial count must be in [1,N-1]");
    }
    if (initial_count > std::numeric_limits<std::size_t>::max()) {
        throw std::invalid_argument("initial count cannot be represented by size_t");
    }

    const auto split = multi_attr::GenerateDynamicLabelSplit(
        config.point_count, config.seed, static_cast<std::size_t>(initial_count));
    const auto manifest = multi_attr::PublishDynamicLabelSplit(
        split, config.initial_path, config.remaining_path, config.sidecar_path,
        config.seed, config.initial_ratio_text, config.initial_size);
    std::cout << "[DynamicSplit][Generate]"
              << " N=" << manifest.point_count
              << " Seed=" << manifest.seed
              << " InitialCount=" << manifest.initial_count
              << " RemainingCount=" << manifest.remaining_count
              << " InitialSizeBytes=" << manifest.initial_size_bytes
              << " RemainingSizeBytes=" << manifest.remaining_size_bytes
              << " InitialSha256=" << manifest.initial_sha256
              << " RemainingSha256=" << manifest.remaining_sha256 << '\n';
}

}  // namespace

int main(int argc, char **argv) {
    try {
        Run(ParseArguments(argc, argv));
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "Error: " << error.what() << '\n';
        PrintUsage(argv[0]);
        return 1;
    }
}
