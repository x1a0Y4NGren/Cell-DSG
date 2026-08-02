#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace multi_attr {

enum class DynamicSplitRole : std::uint32_t {
    Initial = 1,
    Remaining = 2,
};

struct DynamicLabelSplit {
    std::uint64_t point_count = 0;
    std::vector<unsigned> initial_labels;
    std::vector<unsigned> remaining_labels;
};

struct DynamicSplitManifest {
    std::uint32_t format_version = 1;
    std::string generator_version;
    std::uint64_t point_count = 0;
    std::uint32_t seed = 0;
    std::optional<std::string> initial_ratio;
    std::optional<std::uint64_t> initial_size;
    std::uint64_t initial_count = 0;
    std::uint64_t remaining_count = 0;
    std::string initial_path;
    std::string remaining_path;
    std::uintmax_t initial_size_bytes = 0;
    std::uintmax_t remaining_size_bytes = 0;
    std::string initial_sha256;
    std::string remaining_sha256;
};

DynamicLabelSplit GenerateDynamicLabelSplit(std::uint64_t point_count,
                                            std::uint32_t seed,
                                            std::size_t initial_count);
void ValidateDynamicLabelSplit(const DynamicLabelSplit &split,
                               std::uint64_t expected_point_count);
void SaveDynamicLabelFile(const std::string &path,
                          DynamicSplitRole role,
                          std::uint64_t point_count,
                          const std::vector<unsigned> &labels);
std::vector<unsigned> LoadDynamicLabelFile(const std::string &path,
                                           DynamicSplitRole expected_role,
                                           std::uint64_t expected_point_count);
DynamicLabelSplit LoadAndValidateDynamicLabelSplit(
    const std::string &initial_path,
    const std::string &remaining_path,
    std::uint64_t expected_point_count);
DynamicSplitManifest PublishDynamicLabelSplit(
    const DynamicLabelSplit &split,
    const std::string &initial_path,
    const std::string &remaining_path,
    const std::string &sidecar_path,
    std::uint32_t seed,
    std::optional<std::string> initial_ratio,
    std::optional<std::uint64_t> initial_size);
DynamicLabelSplit LoadAndValidateDynamicSplitArtifact(
    const std::string &sidecar_path,
    std::uint64_t expected_point_count,
    std::uint32_t expected_seed,
    const std::string &expected_initial_path,
    const std::string &expected_remaining_path);

}  // namespace multi_attr
