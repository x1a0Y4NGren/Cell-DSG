#pragma once

#include "multi_attr/attribute_store.h"
#include "multi_attr/winfilter_style_metadata.h"
#include "utils/flat_vectors.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace multi_attr {

struct WinFilterStyleBuildOptions {
    std::size_t min_node_size = 0;
    std::size_t M = 0;
    std::size_t ef_construction = 0;
    std::uint32_t seed = 0;
};

struct WinFilterStyleBuildStats {
    double build_time_ms = 0.0;
    std::uintmax_t index_size_bytes = 0;
    std::size_t hnsw_node_count = 0;
    std::size_t logical_node_count = 0;
};

struct WinFilterStyleSearchResult {
    std::vector<int> labels;
    std::size_t touched_nodes = 0;
    std::size_t candidate_count = 0;
    std::size_t returned_after_filter = 0;
};

class WinFilterStyleIndex {
public:
    ~WinFilterStyleIndex();
    WinFilterStyleIndex(WinFilterStyleIndex &&) noexcept;
    WinFilterStyleIndex &operator=(WinFilterStyleIndex &&) noexcept;
    WinFilterStyleIndex(const WinFilterStyleIndex &) = delete;
    WinFilterStyleIndex &operator=(const WinFilterStyleIndex &) = delete;

    static WinFilterStyleBuildStats buildAndSave(
        const FlatVectors<float> &points,
        const AttributeStore &attributes,
        const std::string &index_dir,
        const WinFilterStyleBuildOptions &options);

    static WinFilterStyleBuildStats buildAndSave(
        const FlatVectors<float> &points,
        const AttributeStore &attributes,
        const std::vector<unsigned> &labels,
        const std::string &index_dir,
        const WinFilterStyleBuildOptions &options);

    static WinFilterStyleIndex load(const std::string &index_dir,
                                    std::size_t expected_point_count,
                                    std::size_t expected_vector_dim,
                                    std::uint32_t expected_attr_dim);

    static WinFilterStyleIndex load(
        const std::string &index_dir,
        std::size_t expected_dataset_point_count,
        std::size_t expected_indexed_point_count,
        std::size_t expected_vector_dim,
        std::uint32_t expected_attr_dim);

    WinFilterStyleSearchResult search(
        const FlatVectors<float> &points,
        const AttributeStore &attributes,
        const float *query,
        const MultiAttributeBounds &bounds,
        std::size_t query_k,
        std::size_t candidate_pool_size,
        std::size_t search_ef);

    const WinFilterStyleMetadata &metadata() const noexcept;
    std::uintmax_t indexSizeBytes() const noexcept;

private:
    struct Impl;
    WinFilterStyleIndex();
    std::unique_ptr<Impl> impl_;
};

}  // namespace multi_attr
