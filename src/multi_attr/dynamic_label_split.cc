#include "multi_attr/dynamic_label_split.h"
#include "multi_attr/sha256.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <unordered_set>
#include <utility>
#include <vector>

namespace multi_attr {
namespace {

constexpr std::uint32_t kMagic = 0x4C505344U;
constexpr std::uint32_t kVersion = 1U;
constexpr std::uint64_t kHeaderSize = 32U;
constexpr const char *kGeneratorVersion = "phase5.1";

bool IsValidRole(DynamicSplitRole role) {
    return role == DynamicSplitRole::Initial || role == DynamicSplitRole::Remaining;
}

void WriteUint32(std::ostream &output, std::uint32_t value) {
    const std::array<char, 4> bytes{
        static_cast<char>(value & 0xffU),
        static_cast<char>((value >> 8U) & 0xffU),
        static_cast<char>((value >> 16U) & 0xffU),
        static_cast<char>((value >> 24U) & 0xffU),
    };
    output.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
}

void WriteUint64(std::ostream &output, std::uint64_t value) {
    std::array<char, 8> bytes{};
    for (unsigned i = 0; i < bytes.size(); ++i) {
        bytes[i] = static_cast<char>((value >> (8U * i)) & 0xffU);
    }
    output.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
}

std::uint32_t ReadUint32(std::istream &input, const std::string &path) {
    std::array<unsigned char, 4> bytes{};
    input.read(reinterpret_cast<char *>(bytes.data()),
               static_cast<std::streamsize>(bytes.size()));
    if (!input) {
        throw std::runtime_error("truncated dynamic split file: " + path);
    }
    return static_cast<std::uint32_t>(bytes[0]) |
           (static_cast<std::uint32_t>(bytes[1]) << 8U) |
           (static_cast<std::uint32_t>(bytes[2]) << 16U) |
           (static_cast<std::uint32_t>(bytes[3]) << 24U);
}

std::uint64_t ReadUint64(std::istream &input, const std::string &path) {
    std::array<unsigned char, 8> bytes{};
    input.read(reinterpret_cast<char *>(bytes.data()),
               static_cast<std::streamsize>(bytes.size()));
    if (!input) {
        throw std::runtime_error("truncated dynamic split file: " + path);
    }
    std::uint64_t value = 0;
    for (unsigned i = 0; i < bytes.size(); ++i) {
        value |= static_cast<std::uint64_t>(bytes[i]) << (8U * i);
    }
    return value;
}

void ValidateSingleLabelSet(const std::vector<unsigned> &labels,
                            std::uint64_t point_count,
                            const std::string &context) {
    if (point_count == 0U || point_count > std::numeric_limits<std::uint32_t>::max()) {
        throw std::invalid_argument(context + ": invalid point_count");
    }
    if (labels.empty()) {
        throw std::invalid_argument(context + ": label set is empty");
    }
    std::unordered_set<unsigned> seen;
    seen.reserve(labels.size());
    for (const auto label : labels) {
        if (label >= point_count) {
            throw std::invalid_argument(context + ": label is out of range");
        }
        if (!seen.insert(label).second) {
            throw std::invalid_argument(context + ": duplicate label");
        }
    }
}

std::uint64_t ParseUint64(const std::string &text, const std::string &key) {
    if (text.empty()) {
        throw std::runtime_error("empty dynamic split sidecar value: " + key);
    }
    std::uint64_t value = 0;
    const auto parsed = std::from_chars(text.data(), text.data() + text.size(), value);
    if (parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size()) {
        throw std::runtime_error("malformed dynamic split sidecar value: " + key);
    }
    return value;
}

double ParseRatio(const std::string &text) {
    if (text.empty()) {
        throw std::runtime_error("initial_ratio is empty");
    }
    char *end = nullptr;
    const double ratio = std::strtod(text.c_str(), &end);
    if (end != text.c_str() + text.size() || !std::isfinite(ratio) ||
        ratio <= 0.0 || ratio >= 1.0) {
        throw std::runtime_error("initial_ratio must be finite and in (0,1)");
    }
    return ratio;
}

bool IsLowerHexSha256(const std::string &value) {
    if (value.size() != 64U) {
        return false;
    }
    return std::all_of(value.begin(), value.end(), [](char character) {
        return (character >= '0' && character <= '9') ||
               (character >= 'a' && character <= 'f');
    });
}

void RejectLineBreak(const std::string &value, const std::string &key) {
    if (value.find('\n') != std::string::npos || value.find('\r') != std::string::npos) {
        throw std::invalid_argument(key + " must not contain a line break");
    }
}

std::filesystem::path UniqueSibling(const std::filesystem::path &path,
                                    const std::string &kind) {
    static std::atomic<std::uint64_t> counter{0};
    const auto tick = std::chrono::steady_clock::now().time_since_epoch().count();
    return path.parent_path() /
           (path.filename().string() + "." + kind + "." + std::to_string(tick) + "." +
            std::to_string(counter.fetch_add(1, std::memory_order_relaxed)));
}

std::filesystem::path NormalizedAbsolute(const std::string &path) {
    std::error_code error;
    const auto absolute = std::filesystem::absolute(path, error);
    if (error) {
        throw std::invalid_argument("failed to resolve artifact path: " + path);
    }
    return absolute.lexically_normal();
}

void ValidateDistinctPaths(const std::string &initial_path,
                           const std::string &remaining_path,
                           const std::string &sidecar_path) {
    const auto initial = NormalizedAbsolute(initial_path);
    const auto remaining = NormalizedAbsolute(remaining_path);
    const auto sidecar = NormalizedAbsolute(sidecar_path);
    if (initial == remaining || initial == sidecar || remaining == sidecar) {
        throw std::invalid_argument("dynamic split artifact paths must be distinct");
    }
}

std::vector<std::pair<std::string, std::string>> ReadSidecarLines(
    const std::string &sidecar_path) {
    std::ifstream input(sidecar_path);
    if (!input) {
        throw std::runtime_error("failed to open dynamic split sidecar: " + sidecar_path);
    }
    std::vector<std::pair<std::string, std::string>> fields;
    std::unordered_set<std::string> keys;
    std::string line;
    while (std::getline(input, line)) {
        const auto equals = line.find('=');
        if (equals == std::string::npos || equals == 0U) {
            throw std::runtime_error("malformed dynamic split sidecar line");
        }
        const std::string key = line.substr(0, equals);
        const std::string value = line.substr(equals + 1U);
        if (!keys.insert(key).second) {
            throw std::runtime_error("duplicate dynamic split sidecar key: " + key);
        }
        fields.emplace_back(key, value);
    }
    if (!input.eof()) {
        throw std::runtime_error("failed to read dynamic split sidecar: " + sidecar_path);
    }
    return fields;
}

DynamicSplitManifest ParseManifest(const std::string &sidecar_path) {
    const auto fields = ReadSidecarLines(sidecar_path);
    if (fields.size() != 13U) {
        throw std::runtime_error("dynamic split sidecar has missing or unknown keys");
    }
    const bool ratio_mode = fields[4].first == "initial_ratio";
    const bool size_mode = fields[4].first == "initial_size";
    if (!ratio_mode && !size_mode) {
        throw std::runtime_error("dynamic split sidecar is missing split size selector");
    }
    const std::array<const char *, 13> expected{
        "format_version",       "generator_version", "N",
        "seed",                 ratio_mode ? "initial_ratio" : "initial_size",
        "initial_count",        "remaining_count",   "initial_path",
        "remaining_path",       "initial_size_bytes", "remaining_size_bytes",
        "initial_sha256",       "remaining_sha256",
    };
    for (std::size_t i = 0; i < expected.size(); ++i) {
        if (fields[i].first != expected[i]) {
            throw std::runtime_error("unexpected dynamic split sidecar key or order: " +
                                     fields[i].first);
        }
    }

    DynamicSplitManifest manifest;
    const auto format_version = ParseUint64(fields[0].second, fields[0].first);
    if (format_version != 1U) {
        throw std::runtime_error("unsupported dynamic split sidecar version");
    }
    manifest.format_version = 1U;
    manifest.generator_version = fields[1].second;
    if (manifest.generator_version != kGeneratorVersion) {
        throw std::runtime_error("unsupported dynamic split generator version");
    }
    manifest.point_count = ParseUint64(fields[2].second, fields[2].first);
    const auto seed = ParseUint64(fields[3].second, fields[3].first);
    if (seed > std::numeric_limits<std::uint32_t>::max()) {
        throw std::runtime_error("dynamic split seed is out of range");
    }
    manifest.seed = static_cast<std::uint32_t>(seed);
    if (ratio_mode) {
        (void)ParseRatio(fields[4].second);
        manifest.initial_ratio = fields[4].second;
    } else {
        manifest.initial_size = ParseUint64(fields[4].second, fields[4].first);
    }
    manifest.initial_count = ParseUint64(fields[5].second, fields[5].first);
    manifest.remaining_count = ParseUint64(fields[6].second, fields[6].first);
    manifest.initial_path = fields[7].second;
    manifest.remaining_path = fields[8].second;
    manifest.initial_size_bytes = ParseUint64(fields[9].second, fields[9].first);
    manifest.remaining_size_bytes = ParseUint64(fields[10].second, fields[10].first);
    manifest.initial_sha256 = fields[11].second;
    manifest.remaining_sha256 = fields[12].second;
    if (!IsLowerHexSha256(manifest.initial_sha256) ||
        !IsLowerHexSha256(manifest.remaining_sha256)) {
        throw std::runtime_error("malformed dynamic split SHA-256");
    }
    return manifest;
}

void ValidateManifestCounts(const DynamicSplitManifest &manifest) {
    if (manifest.point_count == 0U ||
        manifest.point_count > std::numeric_limits<std::uint32_t>::max()) {
        throw std::runtime_error("dynamic split manifest N is invalid");
    }
    if (manifest.initial_count == 0U || manifest.remaining_count == 0U ||
        manifest.initial_count > manifest.point_count ||
        manifest.remaining_count != manifest.point_count - manifest.initial_count) {
        throw std::runtime_error("dynamic split manifest counts are inconsistent");
    }
    if (manifest.initial_ratio.has_value()) {
        const auto expected = static_cast<std::uint64_t>(
            std::floor(ParseRatio(*manifest.initial_ratio) *
                       static_cast<double>(manifest.point_count)));
        if (expected != manifest.initial_count) {
            throw std::runtime_error("dynamic split initial_ratio count mismatch");
        }
    } else if (!manifest.initial_size.has_value() ||
               *manifest.initial_size != manifest.initial_count) {
        throw std::runtime_error("dynamic split initial_size count mismatch");
    }
}

std::string SerializeManifest(const DynamicSplitManifest &manifest) {
    RejectLineBreak(manifest.generator_version, "generator_version");
    RejectLineBreak(manifest.initial_path, "initial_path");
    RejectLineBreak(manifest.remaining_path, "remaining_path");
    ValidateManifestCounts(manifest);
    std::ostringstream output;
    output << "format_version=" << manifest.format_version << '\n'
           << "generator_version=" << manifest.generator_version << '\n'
           << "N=" << manifest.point_count << '\n'
           << "seed=" << manifest.seed << '\n';
    if (manifest.initial_ratio.has_value()) {
        output << "initial_ratio=" << *manifest.initial_ratio << '\n';
    } else {
        output << "initial_size=" << *manifest.initial_size << '\n';
    }
    output << "initial_count=" << manifest.initial_count << '\n'
           << "remaining_count=" << manifest.remaining_count << '\n'
           << "initial_path=" << manifest.initial_path << '\n'
           << "remaining_path=" << manifest.remaining_path << '\n'
           << "initial_size_bytes=" << manifest.initial_size_bytes << '\n'
           << "remaining_size_bytes=" << manifest.remaining_size_bytes << '\n'
           << "initial_sha256=" << manifest.initial_sha256 << '\n'
           << "remaining_sha256=" << manifest.remaining_sha256 << '\n';
    return output.str();
}

void WriteTextFile(const std::filesystem::path &path, const std::string &text) {
    std::ofstream output(path, std::ios::trunc);
    if (!output) {
        throw std::runtime_error("failed to open dynamic split sidecar for writing: " +
                                 path.string());
    }
    output << text;
    output.flush();
    if (!output) {
        throw std::runtime_error("failed to write dynamic split sidecar: " + path.string());
    }
}

void RemoveIfExists(const std::filesystem::path &path) noexcept {
    std::error_code error;
    std::filesystem::remove_all(path, error);
}

void RenameOrThrow(const std::filesystem::path &from,
                   const std::filesystem::path &to,
                   const std::string &description) {
    std::error_code error;
    std::filesystem::rename(from, to, error);
    if (error) {
        throw std::runtime_error(description + ": " + error.message());
    }
}

}  // namespace

void ValidateDynamicLabelSplit(const DynamicLabelSplit &split,
                               std::uint64_t expected_point_count) {
    if (expected_point_count == 0U ||
        expected_point_count > std::numeric_limits<std::uint32_t>::max()) {
        throw std::invalid_argument("point_count exceeds uint32 label space or is zero");
    }
    if (split.point_count != expected_point_count) {
        throw std::invalid_argument("split point_count does not match expected point_count");
    }
    if (split.initial_labels.empty() || split.remaining_labels.empty()) {
        throw std::invalid_argument("initial and remaining label sets must be non-empty");
    }

    std::vector<std::uint8_t> membership(
        static_cast<std::size_t>(expected_point_count), 0U);
    for (const auto label : split.initial_labels) {
        if (label >= expected_point_count) {
            throw std::invalid_argument("initial label is out of range");
        }
        if (membership[label] != 0U) {
            throw std::invalid_argument("duplicate label in initial set");
        }
        membership[label] = 1U;
    }
    for (const auto label : split.remaining_labels) {
        if (label >= expected_point_count) {
            throw std::invalid_argument("remaining label is out of range");
        }
        if (membership[label] == 1U) {
            throw std::invalid_argument("initial and remaining label sets overlap");
        }
        if (membership[label] == 2U) {
            throw std::invalid_argument("duplicate label in remaining set");
        }
        membership[label] = 2U;
    }
    if (std::find(membership.begin(), membership.end(), 0U) != membership.end()) {
        throw std::invalid_argument("initial and remaining labels do not cover all points");
    }
}

DynamicLabelSplit GenerateDynamicLabelSplit(std::uint64_t point_count,
                                            std::uint32_t seed,
                                            std::size_t initial_count) {
    if (point_count > std::numeric_limits<std::uint32_t>::max()) {
        throw std::invalid_argument("point_count exceeds uint32 label space");
    }
    if (point_count == 0U || initial_count == 0U || initial_count >= point_count) {
        throw std::invalid_argument("initial_count must be in [1, N-1]");
    }
    std::vector<unsigned> shuffled(static_cast<std::size_t>(point_count));
    std::iota(shuffled.begin(), shuffled.end(), 0U);
    std::mt19937 generator(seed);
    std::shuffle(shuffled.begin(), shuffled.end(), generator);

    DynamicLabelSplit result;
    result.point_count = point_count;
    result.initial_labels.assign(shuffled.begin(), shuffled.begin() + initial_count);
    result.remaining_labels.assign(shuffled.begin() + initial_count, shuffled.end());
    std::sort(result.initial_labels.begin(), result.initial_labels.end());
    std::sort(result.remaining_labels.begin(), result.remaining_labels.end());
    ValidateDynamicLabelSplit(result, point_count);
    return result;
}

void SaveDynamicLabelFile(const std::string &path,
                          DynamicSplitRole role,
                          std::uint64_t point_count,
                          const std::vector<unsigned> &labels) {
    if (!IsValidRole(role)) {
        throw std::invalid_argument("invalid dynamic split role");
    }
    ValidateSingleLabelSet(labels, point_count, path);
    std::ofstream output(path, std::ios::binary | std::ios::trunc);
    if (!output) {
        throw std::runtime_error("failed to open dynamic split file for writing: " + path);
    }
    WriteUint32(output, kMagic);
    WriteUint32(output, kVersion);
    WriteUint32(output, static_cast<std::uint32_t>(role));
    WriteUint32(output, 0U);
    WriteUint64(output, point_count);
    WriteUint64(output, static_cast<std::uint64_t>(labels.size()));
    for (const auto label : labels) {
        WriteUint32(output, static_cast<std::uint32_t>(label));
    }
    output.flush();
    if (!output) {
        throw std::runtime_error("failed to write dynamic split file: " + path);
    }
}

std::vector<unsigned> LoadDynamicLabelFile(const std::string &path,
                                           DynamicSplitRole expected_role,
                                           std::uint64_t expected_point_count) {
    if (!IsValidRole(expected_role)) {
        throw std::invalid_argument("invalid expected dynamic split role");
    }
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        throw std::runtime_error("failed to open dynamic split file: " + path);
    }
    const std::uint32_t magic = ReadUint32(input, path);
    const std::uint32_t version = ReadUint32(input, path);
    const std::uint32_t role = ReadUint32(input, path);
    const std::uint32_t reserved = ReadUint32(input, path);
    const std::uint64_t point_count = ReadUint64(input, path);
    const std::uint64_t label_count = ReadUint64(input, path);
    if (magic != kMagic) {
        throw std::runtime_error("invalid dynamic split magic: " + path);
    }
    if (version != kVersion) {
        throw std::runtime_error("unsupported dynamic split version: " + path);
    }
    if (role != static_cast<std::uint32_t>(expected_role)) {
        throw std::runtime_error("dynamic split role mismatch: " + path);
    }
    if (reserved != 0U) {
        throw std::runtime_error("dynamic split reserved field is nonzero: " + path);
    }
    if (point_count != expected_point_count || point_count == 0U ||
        point_count > std::numeric_limits<std::uint32_t>::max()) {
        throw std::runtime_error("dynamic split point_count mismatch: " + path);
    }
    if (label_count == 0U || label_count > point_count) {
        throw std::runtime_error("invalid dynamic split label_count: " + path);
    }
    if (label_count > (std::numeric_limits<std::uint64_t>::max() - kHeaderSize) / 4U) {
        throw std::runtime_error("dynamic split file size overflow: " + path);
    }
    const std::uint64_t expected_size = kHeaderSize + label_count * 4U;
    std::error_code size_error;
    const auto actual_size = std::filesystem::file_size(path, size_error);
    if (size_error || actual_size != expected_size) {
        throw std::runtime_error("dynamic split payload size mismatch: " + path);
    }

    std::vector<unsigned> labels;
    labels.reserve(static_cast<std::size_t>(label_count));
    for (std::uint64_t i = 0; i < label_count; ++i) {
        labels.push_back(ReadUint32(input, path));
    }
    if (input.peek() != std::char_traits<char>::eof()) {
        throw std::runtime_error("dynamic split file has trailing bytes: " + path);
    }
    ValidateSingleLabelSet(labels, point_count, path);
    return labels;
}

DynamicLabelSplit LoadAndValidateDynamicLabelSplit(
    const std::string &initial_path,
    const std::string &remaining_path,
    std::uint64_t expected_point_count) {
    DynamicLabelSplit split;
    split.point_count = expected_point_count;
    split.initial_labels = LoadDynamicLabelFile(
        initial_path, DynamicSplitRole::Initial, expected_point_count);
    split.remaining_labels = LoadDynamicLabelFile(
        remaining_path, DynamicSplitRole::Remaining, expected_point_count);
    ValidateDynamicLabelSplit(split, expected_point_count);
    return split;
}

DynamicLabelSplit LoadAndValidateDynamicSplitArtifact(
    const std::string &sidecar_path,
    std::uint64_t expected_point_count,
    std::uint32_t expected_seed,
    const std::string &expected_initial_path,
    const std::string &expected_remaining_path) {
    const auto manifest = ParseManifest(sidecar_path);
    ValidateManifestCounts(manifest);
    if (manifest.point_count != expected_point_count) {
        throw std::runtime_error("dynamic split sidecar N mismatch");
    }
    if (manifest.seed != expected_seed) {
        throw std::runtime_error("dynamic split sidecar seed mismatch");
    }
    if (manifest.initial_path != expected_initial_path ||
        manifest.remaining_path != expected_remaining_path) {
        throw std::runtime_error("dynamic split sidecar path mismatch");
    }
    std::error_code error;
    const auto initial_bytes = std::filesystem::file_size(expected_initial_path, error);
    if (error || initial_bytes != manifest.initial_size_bytes) {
        throw std::runtime_error("dynamic split initial file size mismatch");
    }
    error.clear();
    const auto remaining_bytes = std::filesystem::file_size(expected_remaining_path, error);
    if (error || remaining_bytes != manifest.remaining_size_bytes) {
        throw std::runtime_error("dynamic split remaining file size mismatch");
    }
    if (Sha256File(expected_initial_path) != manifest.initial_sha256 ||
        Sha256File(expected_remaining_path) != manifest.remaining_sha256) {
        throw std::runtime_error("dynamic split file SHA-256 mismatch");
    }
    const auto split = LoadAndValidateDynamicLabelSplit(
        expected_initial_path, expected_remaining_path, expected_point_count);
    if (split.initial_labels.size() != manifest.initial_count ||
        split.remaining_labels.size() != manifest.remaining_count) {
        throw std::runtime_error("dynamic split manifest label counts mismatch payload");
    }
    return split;
}

DynamicSplitManifest PublishDynamicLabelSplit(
    const DynamicLabelSplit &split,
    const std::string &initial_path,
    const std::string &remaining_path,
    const std::string &sidecar_path,
    std::uint32_t seed,
    std::optional<std::string> initial_ratio,
    std::optional<std::uint64_t> initial_size) {
    ValidateDynamicLabelSplit(split, split.point_count);
    ValidateDistinctPaths(initial_path, remaining_path, sidecar_path);
    if (initial_ratio.has_value() == initial_size.has_value()) {
        throw std::invalid_argument(
            "exactly one of initial_ratio and initial_size is required");
    }
    if (initial_ratio.has_value()) {
        RejectLineBreak(*initial_ratio, "initial_ratio");
        const auto expected = static_cast<std::uint64_t>(
            std::floor(ParseRatio(*initial_ratio) * static_cast<double>(split.point_count)));
        if (expected != split.initial_labels.size()) {
            throw std::invalid_argument("initial_ratio does not match split size");
        }
    } else if (*initial_size != split.initial_labels.size()) {
        throw std::invalid_argument("initial_size does not match split size");
    }
    RejectLineBreak(initial_path, "initial_path");
    RejectLineBreak(remaining_path, "remaining_path");

    const std::array<std::filesystem::path, 3> finals{
        std::filesystem::path(initial_path), std::filesystem::path(remaining_path),
        std::filesystem::path(sidecar_path),
    };
    std::array<std::filesystem::path, 3> staged{
        UniqueSibling(finals[0], "tmp"), UniqueSibling(finals[1], "tmp"),
        UniqueSibling(finals[2], "tmp"),
    };
    std::array<std::filesystem::path, 3> backups{
        UniqueSibling(finals[0], "bak"), UniqueSibling(finals[1], "bak"),
        UniqueSibling(finals[2], "bak"),
    };
    std::array<bool, 3> backed_up{false, false, false};
    std::array<bool, 3> published{false, false, false};

    try {
        for (const auto &path : finals) {
            if (!path.has_parent_path() || !std::filesystem::exists(path.parent_path())) {
                throw std::runtime_error("dynamic split artifact parent does not exist: " +
                                         path.string());
            }
            if (std::filesystem::exists(path) && !std::filesystem::is_regular_file(path)) {
                throw std::runtime_error("dynamic split destination is not a regular file: " +
                                         path.string());
            }
        }
        SaveDynamicLabelFile(staged[0].string(), DynamicSplitRole::Initial,
                             split.point_count, split.initial_labels);
        SaveDynamicLabelFile(staged[1].string(), DynamicSplitRole::Remaining,
                             split.point_count, split.remaining_labels);
        (void)LoadAndValidateDynamicLabelSplit(staged[0].string(), staged[1].string(),
                                               split.point_count);

        DynamicSplitManifest manifest;
        manifest.generator_version = kGeneratorVersion;
        manifest.point_count = split.point_count;
        manifest.seed = seed;
        manifest.initial_ratio = std::move(initial_ratio);
        manifest.initial_size = initial_size;
        manifest.initial_count = split.initial_labels.size();
        manifest.remaining_count = split.remaining_labels.size();
        manifest.initial_path = initial_path;
        manifest.remaining_path = remaining_path;
        manifest.initial_size_bytes = std::filesystem::file_size(staged[0]);
        manifest.remaining_size_bytes = std::filesystem::file_size(staged[1]);
        manifest.initial_sha256 = Sha256File(staged[0].string());
        manifest.remaining_sha256 = Sha256File(staged[1].string());
        WriteTextFile(staged[2], SerializeManifest(manifest));

        for (std::size_t i = 0; i < finals.size(); ++i) {
            if (std::filesystem::exists(finals[i])) {
                RenameOrThrow(finals[i], backups[i],
                              "failed to back up dynamic split artifact");
                backed_up[i] = true;
            }
        }
        for (std::size_t i = 0; i < finals.size(); ++i) {
            RenameOrThrow(staged[i], finals[i],
                          "failed to publish dynamic split artifact");
            published[i] = true;
        }
        (void)LoadAndValidateDynamicSplitArtifact(
            sidecar_path, split.point_count, seed, initial_path, remaining_path);
        for (std::size_t i = 0; i < backups.size(); ++i) {
            if (backed_up[i]) {
                RemoveIfExists(backups[i]);
            }
        }
        return manifest;
    } catch (...) {
        for (std::size_t i = 0; i < finals.size(); ++i) {
            if (published[i]) {
                RemoveIfExists(finals[i]);
            }
        }
        for (std::size_t i = 0; i < finals.size(); ++i) {
            if (backed_up[i] && std::filesystem::exists(backups[i])) {
                std::error_code error;
                std::filesystem::rename(backups[i], finals[i], error);
            }
        }
        for (const auto &path : staged) {
            RemoveIfExists(path);
        }
        for (const auto &path : backups) {
            RemoveIfExists(path);
        }
        throw;
    }
}

}  // namespace multi_attr
