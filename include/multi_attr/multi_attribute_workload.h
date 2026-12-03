#pragma once

#include "multi_attr/attribute_store.h"
#include "utils/flat_vectors.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace multi_attr {

enum class WorkloadFileKind { Ranges, Neighbors };

struct MultiAttributeWorkload {
    std::vector<MultiAttributeBounds> ranges;
    FlatVectors<int> groundtruth;
    std::uint32_t attr_dim = 0;
    std::uint32_t topk = 0;
};

struct ExactSearchResult {
    std::vector<int> labels;
    std::size_t eligible_count = 0;
};

ExactSearchResult ExactTopKChecked(const FlatVectors<float> &points,
                                   const float *query,
                                   const AttributeStore &attributes,
                                   const MultiAttributeBounds &bounds,
                                   std::uint32_t topk);

std::vector<int> ExactTopK(const FlatVectors<float> &points,
                           const float *query,
                           const AttributeStore &attributes,
                           const MultiAttributeBounds &bounds,
                           std::uint32_t topk);
std::size_t CountEligible(const AttributeStore &attributes,
                          const MultiAttributeBounds &bounds);
std::vector<MultiAttributeBounds> GenerateRanges(
    const AttributeStore &attributes,
    std::uint32_t query_count,
    std::uint32_t topk,
    double target_joint_ratio,
    std::uint32_t seed);
std::vector<MultiAttributeBounds> GenerateMatchedSelectivityRanges(
    const AttributeStore &attributes,
    std::uint32_t query_count,
    double target_joint_ratio,
    std::uint32_t seed);
std::vector<MultiAttributeBounds> GenerateDistributionMatchedRanges(
    const AttributeStore &attributes,
    const std::vector<MultiAttributeBounds> &frozen_primary_ranges,
    double target_joint_ratio,
    std::uint32_t seed);
MultiAttributeWorkload BuildExactWorkload(
    const FlatVectors<float> &points,
    const FlatVectors<float> &queries,
    const AttributeStore &attributes,
    std::uint32_t topk,
    double target_joint_ratio,
    std::uint32_t seed);
double RecallAtK(const int *truth,
                 std::uint32_t topk,
                 const std::vector<int> &predictions);

std::string BuildWorkloadFileName(double ratio,
                                  std::uint32_t topk,
                                  std::uint32_t query_count,
                                  std::uint64_t point_count,
                                  std::uint32_t attr_dim,
                                  WorkloadFileKind kind);
void SaveRanges(const std::string &path,
                const std::vector<MultiAttributeBounds> &ranges,
                std::uint32_t attr_dim);
std::vector<MultiAttributeBounds> LoadRanges(const std::string &path,
                                             std::uint32_t expected_attr_dim);
void SaveNeighbors(const std::string &path, const FlatVectors<int> &neighbors);
FlatVectors<int> LoadNeighbors(const std::string &path,
                               std::uint32_t expected_topk);

}  // namespace multi_attr
