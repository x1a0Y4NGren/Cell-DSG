#pragma once

#include "multi_attr/attribute_store.h"
#include "utils/flat_vectors.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace multi_attr {

enum class OnlineQueryPartition : std::uint32_t {
    Test = 1U,
    Validation = 2U,
};

struct OnlineQuerySplit {
    std::uint32_t test_begin = 0U;
    std::uint32_t test_end = 0U;
    std::uint32_t validation_begin = 0U;
    std::uint32_t validation_end = 0U;

    OnlineQueryPartition partitionOf(std::uint32_t query_id) const;
};

OnlineQuerySplit BuildOnlineQuerySplit(std::uint32_t available_queries,
                                       std::uint32_t test_count,
                                       std::uint32_t validation_count);

std::vector<std::uint32_t> OnlineQueryIds(
    const OnlineQuerySplit &split,
    OnlineQueryPartition partition);

struct OnlineExactSearchResult {
    std::vector<int> labels;
    std::vector<float> distances;
    std::size_t eligible_count = 0U;
};

OnlineExactSearchResult ExactTopKForLabelsChecked(
    const FlatVectors<float> &points,
    const float *query,
    const AttributeStore &attributes,
    const MultiAttributeBounds &bounds,
    std::uint32_t topk,
    const std::vector<unsigned> &active_labels);

struct OnlineGroundTruthRecord {
    std::uint32_t query_id = 0U;
    OnlineQueryPartition partition = OnlineQueryPartition::Test;
    double range_ratio = 0.0;
    std::uint64_t data_size = 0U;
    std::vector<int> labels;
    std::vector<float> distances;
    std::uint64_t eligible_count = 0U;
};

struct OnlineGroundTruthArtifact {
    static constexpr std::uint32_t kMagic = 0x5447444FU;
    static constexpr std::uint32_t kVersion = 1U;

    std::uint64_t point_count = 0U;
    std::uint32_t vector_dim = 0U;
    std::uint32_t attr_dim = 0U;
    std::uint32_t query_count = 0U;
    std::uint32_t test_query_count = 0U;
    std::uint32_t validation_query_count = 0U;
    std::uint32_t topk = 0U;
    std::vector<double> ratios;
    std::vector<std::uint64_t> prefix_sizes;
    std::vector<OnlineGroundTruthRecord> records;
};

void SaveOnlineGroundTruth(const std::string &path,
                           const OnlineGroundTruthArtifact &artifact);

OnlineGroundTruthArtifact LoadOnlineGroundTruth(const std::string &path);

OnlineGroundTruthArtifact BuildOnlineGroundTruthArtifact(
    const FlatVectors<float> &points,
    const FlatVectors<float> &queries,
    const AttributeStore &attributes,
    const std::vector<double> &ratios,
    const std::vector<std::vector<MultiAttributeBounds>> &ranges_by_ratio,
    std::uint32_t topk,
    const std::vector<unsigned> &initial_labels,
    const std::vector<std::vector<unsigned>> &insertion_batches,
    const OnlineQuerySplit &query_split,
    bool allow_partial_prefix = false);

void ValidateOnlineGroundTruth(
    const OnlineGroundTruthArtifact &artifact,
    const FlatVectors<float> &points,
    const AttributeStore &attributes,
    const std::vector<std::vector<unsigned>> &active_labels_by_prefix,
    const std::vector<MultiAttributeBounds> &record_bounds);

}  // namespace multi_attr
