#include "multi_attr/winfilter_style_index.h"

#include "base_hnsw/hnswlib.h"
#include "multi_attr/segment_tree_layout.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <string>
#include <system_error>
#include <unordered_map>
#include <utility>
#include <vector>

namespace multi_attr {
namespace {

using Clock = std::chrono::steady_clock;
using SortedEntry = std::pair<std::int32_t, std::uint32_t>;

std::filesystem::path NodePath(const std::filesystem::path &directory,
                               std::uint64_t node_id) {
    return directory / ("node_" + std::to_string(node_id) + ".hnsw");
}

std::filesystem::path UniqueSibling(const std::filesystem::path &path,
                                    const std::string &kind) {
    static std::atomic<std::uint64_t> sequence{0};
    const auto tick = static_cast<std::uint64_t>(
        Clock::now().time_since_epoch().count());
    return path.parent_path() /
           (path.filename().string() + "." + kind + "." +
            std::to_string(tick) + "." +
            std::to_string(sequence.fetch_add(1)));
}

void RemoveTree(const std::filesystem::path &path) noexcept {
    std::error_code error;
    std::filesystem::remove_all(path, error);
}

class RemoveOnExit {
public:
    explicit RemoveOnExit(std::filesystem::path path)
        : path_(std::move(path)) {}
    ~RemoveOnExit() {
        if (active_) {
            RemoveTree(path_);
        }
    }
    void release() noexcept { active_ = false; }

private:
    std::filesystem::path path_;
    bool active_ = true;
};

std::uintmax_t DirectorySize(const std::filesystem::path &directory) {
    std::uintmax_t total = 0;
    std::error_code error;
    for (std::filesystem::recursive_directory_iterator iterator(directory, error),
         end;
         iterator != end; iterator.increment(error)) {
        if (error) {
            throw std::runtime_error("failed to inspect index directory: " +
                                     directory.string());
        }
        if (!iterator->is_regular_file(error)) {
            if (error) {
                throw std::runtime_error(
                    "failed to inspect index directory entry: " +
                    iterator->path().string());
            }
            continue;
        }
        const auto size = iterator->file_size(error);
        if (error || size > std::numeric_limits<std::uintmax_t>::max() - total) {
            throw std::runtime_error("index size cannot be represented");
        }
        total += size;
    }
    return total;
}

void ValidateHnsw(const hnswlib::HierarchicalNSW<float> &index,
                  hnswlib::L2Space &space,
                  const WinFilterStyleMetadata &metadata,
                  const WinFilterHnswNode &node,
                  const std::filesystem::path &path) {
    const auto node_size = static_cast<std::size_t>(node.end - node.begin);
    if (index.cur_element_count != node_size ||
        index.label_lookup_.size() != node_size || index.num_deleted_ != 0) {
        throw std::runtime_error("HNSW label count mismatch: " + path.string());
    }
    if (index.M_ != metadata.M ||
        index.ef_construction_ != metadata.ef_construction) {
        throw std::runtime_error("HNSW parameters mismatch: " + path.string());
    }
    if (index.label_offset_ < index.offsetData_ ||
        index.label_offset_ - index.offsetData_ != space.get_data_size()) {
        throw std::runtime_error("HNSW vector_dim mismatch: " + path.string());
    }
    for (std::uint64_t offset = node.begin; offset < node.end; ++offset) {
        const auto label = metadata.sorted_labels[static_cast<std::size_t>(offset)];
        if (index.label_lookup_.count(
                static_cast<hnswlib::labeltype>(label)) == 0) {
            throw std::runtime_error("HNSW label set mismatch: " + path.string());
        }
    }
}

void PublishDirectory(const std::filesystem::path &staging,
                      const std::filesystem::path &final_path) {
    std::error_code error;
    if (!std::filesystem::exists(final_path, error)) {
        if (error) {
            throw std::runtime_error("failed to inspect output index directory: " +
                                     final_path.string());
        }
        std::filesystem::rename(staging, final_path, error);
        if (error) {
            throw std::runtime_error("failed to publish index directory: " +
                                     final_path.string());
        }
        return;
    }
    if (!std::filesystem::is_directory(final_path, error) || error) {
        throw std::runtime_error("output index path is not a directory: " +
                                 final_path.string());
    }

    const auto backup = UniqueSibling(final_path, "backup");
    RemoveOnExit backup_cleanup(backup);
    std::filesystem::rename(final_path, backup, error);
    if (error) {
        throw std::runtime_error("failed to protect existing index directory: " +
                                 final_path.string());
    }
    std::filesystem::rename(staging, final_path, error);
    if (error) {
        std::error_code restore_error;
        std::filesystem::rename(backup, final_path, restore_error);
        if (restore_error) {
            throw std::runtime_error(
                "failed to publish index and restore existing directory: " +
                final_path.string());
        }
        backup_cleanup.release();
        throw std::runtime_error("failed to publish index directory: " +
                                 final_path.string());
    }
    RemoveTree(backup);
    backup_cleanup.release();
}

float SquaredL2(const FlatVectors<float> &points, std::size_t label,
                const float *query) {
    float distance = 0.0F;
    for (std::size_t dimension = 0; dimension < points.dim(); ++dimension) {
        const float delta = points[label][dimension] - query[dimension];
        distance += delta * delta;
    }
    return distance;
}

}  // namespace

struct WinFilterStyleIndex::Impl {
    WinFilterStyleMetadata metadata;
    std::filesystem::path directory;
    std::uintmax_t index_size_bytes = 0;
    std::vector<SortedEntry> sorted_entries;
    std::unique_ptr<hnswlib::L2Space> space;
    std::unordered_map<
        std::uint64_t,
        std::unique_ptr<hnswlib::HierarchicalNSW<float>>>
        hnsw_indexes;
};

WinFilterStyleIndex::WinFilterStyleIndex() : impl_(std::make_unique<Impl>()) {}
WinFilterStyleIndex::~WinFilterStyleIndex() = default;
WinFilterStyleIndex::WinFilterStyleIndex(WinFilterStyleIndex &&) noexcept =
    default;
WinFilterStyleIndex &WinFilterStyleIndex::operator=(
    WinFilterStyleIndex &&) noexcept = default;

WinFilterStyleBuildStats WinFilterStyleIndex::buildAndSave(
    const FlatVectors<float> &points, const AttributeStore &attributes,
    const std::string &index_dir,
    const WinFilterStyleBuildOptions &options) {
    std::vector<unsigned> labels;
    labels.reserve(points.size());
    for (std::size_t label = 0; label < points.size(); ++label) {
        labels.push_back(static_cast<unsigned>(label));
    }
    return buildAndSave(points, attributes, labels, index_dir, options);
}

WinFilterStyleBuildStats WinFilterStyleIndex::buildAndSave(
    const FlatVectors<float> &points, const AttributeStore &attributes,
    const std::vector<unsigned> &labels, const std::string &index_dir,
    const WinFilterStyleBuildOptions &options) {
    if (points.empty() || points.dim() == 0) {
        throw std::invalid_argument("points must be nonempty");
    }
    if (attributes.size() != points.size()) {
        throw std::invalid_argument(
            "attribute point_count does not match points");
    }
    if (labels.empty()) {
        throw std::invalid_argument("labels must be nonempty");
    }
    if (options.min_node_size == 0) {
        throw std::invalid_argument("min_node_size must be positive");
    }
    if (options.M < 2 || options.M > 10000) {
        throw std::invalid_argument("M must be between 2 and 10000");
    }
    if (options.ef_construction < options.M) {
        throw std::invalid_argument(
            "ef_construction must be at least M");
    }
    if (points.size() > std::numeric_limits<std::uint32_t>::max() ||
        points.dim() > std::numeric_limits<std::uint32_t>::max() ||
        options.min_node_size > std::numeric_limits<std::uint64_t>::max() ||
        options.M > std::numeric_limits<std::uint32_t>::max() ||
        options.ef_construction >
            std::numeric_limits<std::uint32_t>::max()) {
        throw std::invalid_argument("index configuration cannot be represented");
    }
    std::vector<unsigned char> selected(points.size(), 0);
    for (const auto label : labels) {
        if (label >= points.size()) {
            throw std::invalid_argument("label is outside point_count");
        }
        if (selected[label] != 0) {
            throw std::invalid_argument("labels contain a duplicate");
        }
        selected[label] = 1;
    }
    if (index_dir.empty()) {
        throw std::invalid_argument("index_dir must not be empty");
    }

    const auto final_path =
        std::filesystem::absolute(std::filesystem::path(index_dir))
            .lexically_normal();
    if (final_path.filename().empty()) {
        throw std::invalid_argument("index_dir must name a directory");
    }
    std::error_code error;
    std::filesystem::create_directories(final_path.parent_path(), error);
    if (error) {
        throw std::runtime_error("failed to create index parent directory: " +
                                 final_path.parent_path().string());
    }
    const auto staging = UniqueSibling(final_path, "tmp");
    std::filesystem::create_directory(staging, error);
    if (error) {
        throw std::runtime_error("failed to create staging index directory: " +
                                 staging.string());
    }
    RemoveOnExit staging_cleanup(staging);

    WinFilterStyleMetadata metadata;
    metadata.dataset_point_count = points.size();
    metadata.indexed_point_count = labels.size();
    metadata.vector_dim = static_cast<std::uint32_t>(points.dim());
    metadata.attr_dim = attributes.dim();
    metadata.min_node_size = options.min_node_size;
    metadata.M = static_cast<std::uint32_t>(options.M);
    metadata.ef_construction =
        static_cast<std::uint32_t>(options.ef_construction);
    metadata.seed = options.seed;

    std::chrono::steady_clock::duration construction_time{};
    const auto metadata_started = Clock::now();
    std::vector<SortedEntry> sorted;
    sorted.reserve(labels.size());
    for (const auto label : labels) {
        sorted.emplace_back(attributes.get(label, 0),
                            static_cast<std::uint32_t>(label));
    }
    std::sort(sorted.begin(), sorted.end());
    metadata.sorted_attr0.reserve(sorted.size());
    metadata.sorted_labels.reserve(sorted.size());
    for (const auto &[value, label] : sorted) {
        metadata.sorted_attr0.push_back(value);
        metadata.sorted_labels.push_back(label);
    }
    const SegmentTreeLayout layout(labels.size());
    const auto large_nodes = layout.nodesAtLeast(options.min_node_size);
    metadata.hnsw_nodes.reserve(large_nodes.size());
    for (const auto &node : large_nodes) {
        metadata.hnsw_nodes.push_back(
            {node.id, static_cast<std::uint64_t>(node.begin),
             static_cast<std::uint64_t>(node.end)});
    }
    construction_time += Clock::now() - metadata_started;
    metadata.validate();

    hnswlib::L2Space space(points.dim());
    for (const auto &node : metadata.hnsw_nodes) {
        const auto node_size = static_cast<std::size_t>(node.end - node.begin);
        const auto node_started = Clock::now();
        hnswlib::HierarchicalNSW<float> index(
            &space, node_size, options.M, options.ef_construction,
            options.seed);
        for (std::uint64_t offset = node.begin; offset < node.end; ++offset) {
            const auto label =
                metadata.sorted_labels[static_cast<std::size_t>(offset)];
            index.addPoint(points[label],
                           static_cast<hnswlib::labeltype>(label));
        }
        construction_time += Clock::now() - node_started;

        const auto node_path = NodePath(staging, node.id);
        index.saveIndex(node_path.string());
        try {
            hnswlib::HierarchicalNSW<float> loaded(&space,
                                                    node_path.string());
            ValidateHnsw(loaded, space, metadata, node, node_path);
        } catch (const std::exception &exception) {
            throw std::runtime_error("failed to validate " +
                                     node_path.string() + ": " +
                                     exception.what());
        }
    }

    const auto metadata_path = staging / "meta.bin";
    metadata.save(metadata_path.string());
    (void)WinFilterStyleMetadata::load(metadata_path.string());
    const auto staging_size = DirectorySize(staging);
    if (staging_size == 0) {
        throw std::runtime_error("staged index directory is empty");
    }
    PublishDirectory(staging, final_path);
    staging_cleanup.release();

    WinFilterStyleBuildStats stats;
    stats.build_time_ms =
        std::chrono::duration<double, std::milli>(construction_time).count();
    stats.index_size_bytes = DirectorySize(final_path);
    stats.hnsw_node_count = metadata.hnsw_nodes.size();
    stats.logical_node_count = labels.size() * 2U - 1U;
    return stats;
}

WinFilterStyleIndex WinFilterStyleIndex::load(
    const std::string &index_dir, std::size_t expected_point_count,
    std::size_t expected_vector_dim, std::uint32_t expected_attr_dim) {
    return load(index_dir, expected_point_count, expected_point_count,
                expected_vector_dim, expected_attr_dim);
}

WinFilterStyleIndex WinFilterStyleIndex::load(
    const std::string &index_dir, std::size_t expected_dataset_point_count,
    std::size_t expected_indexed_point_count,
    std::size_t expected_vector_dim, std::uint32_t expected_attr_dim) {
    WinFilterStyleIndex result;
    result.impl_->directory =
        std::filesystem::absolute(std::filesystem::path(index_dir))
            .lexically_normal();
    result.impl_->metadata = WinFilterStyleMetadata::load(
        (result.impl_->directory / "meta.bin").string());
    const auto &metadata = result.impl_->metadata;
    if (metadata.dataset_point_count != expected_dataset_point_count) {
        throw std::runtime_error(
            "index dataset_point_count does not match dataset");
    }
    if (metadata.indexed_point_count != expected_indexed_point_count) {
        throw std::runtime_error(
            "index indexed_point_count does not match expected index");
    }
    if (metadata.vector_dim != expected_vector_dim) {
        throw std::runtime_error("index vector_dim does not match dataset");
    }
    if (metadata.attr_dim != expected_attr_dim) {
        throw std::runtime_error("index attr_dim does not match attributes");
    }

    result.impl_->sorted_entries.reserve(metadata.sorted_labels.size());
    for (std::size_t index = 0; index < metadata.sorted_labels.size(); ++index) {
        result.impl_->sorted_entries.emplace_back(metadata.sorted_attr0[index],
                                                  metadata.sorted_labels[index]);
    }
    result.impl_->space =
        std::make_unique<hnswlib::L2Space>(metadata.vector_dim);
    for (const auto &node : metadata.hnsw_nodes) {
        const auto path = NodePath(result.impl_->directory, node.id);
        try {
            auto index = std::make_unique<hnswlib::HierarchicalNSW<float>>(
                result.impl_->space.get(), path.string());
            ValidateHnsw(*index, *result.impl_->space, metadata, node, path);
            result.impl_->hnsw_indexes.emplace(node.id, std::move(index));
        } catch (const std::exception &exception) {
            throw std::runtime_error("failed to load " + path.string() +
                                     ": " + exception.what());
        }
    }
    result.impl_->index_size_bytes = DirectorySize(result.impl_->directory);
    return result;
}

WinFilterStyleSearchResult WinFilterStyleIndex::search(
    const FlatVectors<float> &points, const AttributeStore &attributes,
    const float *query, const MultiAttributeBounds &bounds,
    std::size_t query_k, std::size_t candidate_pool_size,
    std::size_t search_ef) {
    if (query == nullptr) {
        throw std::invalid_argument("query must not be null");
    }
    if (points.size() != impl_->metadata.dataset_point_count) {
        throw std::invalid_argument("points point_count does not match index");
    }
    if (points.dim() != impl_->metadata.vector_dim) {
        throw std::invalid_argument("points vector_dim does not match index");
    }
    if (attributes.size() != impl_->metadata.dataset_point_count ||
        attributes.dim() != impl_->metadata.attr_dim ||
        bounds.size() != impl_->metadata.attr_dim) {
        throw std::invalid_argument(
            "attribute or bounds dimension does not match index");
    }
    if (query_k == 0 || query_k > points.size()) {
        throw std::invalid_argument("query_k is outside point_count");
    }
    if (candidate_pool_size < query_k) {
        throw std::invalid_argument(
            "candidate_pool_size must be at least query_k");
    }
    if (search_ef == 0) {
        throw std::invalid_argument("search_ef must be positive");
    }
    for (const auto &bound : bounds) {
        if (bound.first > bound.second) {
            throw std::invalid_argument(
                "attribute bound lower endpoint exceeds upper endpoint");
        }
    }

    const SortedEntry lower_key{bounds[0].first, 0U};
    const SortedEntry upper_key{
        bounds[0].second, std::numeric_limits<std::uint32_t>::max()};
    const auto first = std::lower_bound(impl_->sorted_entries.begin(),
                                        impl_->sorted_entries.end(), lower_key);
    const auto last = std::upper_bound(impl_->sorted_entries.begin(),
                                       impl_->sorted_entries.end(), upper_key);
    const auto begin_rank = static_cast<std::size_t>(
        first - impl_->sorted_entries.begin());
    const auto end_rank = static_cast<std::size_t>(
        last - impl_->sorted_entries.begin());

    WinFilterStyleSearchResult result;
    if (begin_rank == end_rank) {
        return result;
    }
    const SegmentTreeLayout layout(
        static_cast<std::size_t>(impl_->metadata.indexed_point_count));
    const auto nodes = layout.canonicalCover(begin_rank, end_rank);
    result.touched_nodes = nodes.size();
    const auto per_node_pool = ComputePerNodePool(
        candidate_pool_size, query_k, result.touched_nodes);

    std::vector<std::uint32_t> collected;
    for (const auto &node : nodes) {
        const auto requested = std::min(per_node_pool, node.size());
        const auto hnsw = impl_->hnsw_indexes.find(node.id);
        if (hnsw != impl_->hnsw_indexes.end()) {
            hnsw->second->setEf(std::max(search_ef, requested));
            auto heap = hnsw->second->searchKnn(query, requested, nullptr);
            while (!heap.empty()) {
                const auto label = heap.top().second;
                heap.pop();
                if (label > std::numeric_limits<std::uint32_t>::max()) {
                    throw std::runtime_error(
                        "HNSW returned an unrepresentable label");
                }
                collected.push_back(static_cast<std::uint32_t>(label));
            }
        } else {
            std::vector<std::pair<float, std::uint32_t>> scored;
            scored.reserve(node.size());
            for (std::size_t offset = node.begin; offset < node.end; ++offset) {
                const auto label = impl_->metadata.sorted_labels[offset];
                scored.emplace_back(SquaredL2(points, label, query), label);
            }
            std::sort(scored.begin(), scored.end());
            if (scored.size() > requested) {
                scored.resize(requested);
            }
            for (const auto &[distance, label] : scored) {
                static_cast<void>(distance);
                collected.push_back(label);
            }
        }
    }

    std::vector<unsigned char> seen(points.size(), 0);
    std::vector<std::uint32_t> unique;
    unique.reserve(collected.size());
    for (const auto label : collected) {
        if (label >= points.size()) {
            throw std::runtime_error("candidate label is outside point_count");
        }
        if (seen[label] == 0) {
            seen[label] = 1;
            unique.push_back(label);
        }
    }
    result.candidate_count = unique.size();

    std::vector<std::pair<float, int>> filtered;
    filtered.reserve(unique.size());
    for (const auto label : unique) {
        if (attributes.satisfies(label, bounds)) {
            filtered.emplace_back(SquaredL2(points, label, query),
                                  static_cast<int>(label));
        }
    }
    std::sort(filtered.begin(), filtered.end());
    if (filtered.size() > query_k) {
        filtered.resize(query_k);
    }
    result.labels.reserve(filtered.size());
    for (const auto &[distance, label] : filtered) {
        static_cast<void>(distance);
        result.labels.push_back(label);
    }
    result.returned_after_filter = result.labels.size();
    return result;
}

const WinFilterStyleMetadata &WinFilterStyleIndex::metadata() const noexcept {
    return impl_->metadata;
}

std::uintmax_t WinFilterStyleIndex::indexSizeBytes() const noexcept {
    return impl_->index_size_bytes;
}

}  // namespace multi_attr
