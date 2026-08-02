#include "multi_attr/online_winfilter_backend.h"

#include "multi_attr/online_dynamic.h"
#include "multi_attr/winfilter_style_index.h"
#include "utils.h"

#include <chrono>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace multi_attr {
namespace {

using Clock = std::chrono::steady_clock;

double Milliseconds(Clock::time_point begin, Clock::time_point end) {
    const auto value =
        std::chrono::duration<double, std::milli>(end - begin).count();
    return value > 0.0 ? value : std::numeric_limits<double>::min();
}

void ValidateOptions(DataWrapper *data, const AttributeStore &attributes,
                     const std::vector<unsigned> &initial,
                     const OnlineWinFilterOptions &options) {
    if (data == nullptr || data->nodes.empty() || data->nodes.dim() == 0U ||
        data->nodes.size() != attributes.size() || initial.empty() ||
        initial.size() > data->nodes.size() || options.rebuild_period == 0U ||
        options.min_node_size == 0U || options.hnsw_m < 2U ||
        options.hnsw_ef_construction < options.hnsw_m ||
        options.scratch_directory.empty()) {
        throw std::invalid_argument("online WinFilter options are invalid");
    }
    std::vector<unsigned char> seen(data->nodes.size(), 0U);
    for (const auto label : initial) {
        if (label >= seen.size() || seen[label] != 0U) {
            throw std::invalid_argument(
                "initial WinFilter labels are invalid");
        }
        seen[label] = 1U;
    }
}

void ValidateSearchParameters(const OnlineSearchParameters &parameters) {
    if (parameters.query_k == 0U ||
        parameters.candidate_pool_size < parameters.query_k ||
        parameters.search_ef == 0U) {
        throw std::invalid_argument(
            "online WinFilter search parameters are invalid");
    }
}

}  // namespace

struct OnlineWinFilterBackend::Impl {
    DataWrapper *data = nullptr;
    const AttributeStore *attributes = nullptr;
    OnlineWinFilterOptions options;
    std::filesystem::path index_directory;
    std::unique_ptr<WinFilterStyleIndex> snapshot;
    std::vector<unsigned> active_labels;
    std::vector<unsigned> snapshot_labels;
    std::vector<unsigned> delta_labels;
    std::vector<unsigned char> active_bitmap;
    std::size_t rebuild_count = 0U;
    double initial_build_time_ms = 0.0;
    std::uintmax_t initial_index_size_bytes = 0U;
    std::uintmax_t current_index_size_bytes = 0U;

    WinFilterStyleBuildOptions buildOptions() const {
        WinFilterStyleBuildOptions build;
        build.min_node_size = options.min_node_size;
        build.M = options.hnsw_m;
        build.ef_construction = options.hnsw_ef_construction;
        build.seed = options.seed;
        return build;
    }

    WinFilterStyleBuildStats rebuild() {
        const auto stats = WinFilterStyleIndex::buildAndSave(
            data->nodes, *attributes, active_labels, index_directory.string(),
            buildOptions());
        auto loaded = WinFilterStyleIndex::load(
            index_directory.string(), data->nodes.size(), active_labels.size(),
            data->nodes.dim(), attributes->dim());
        snapshot =
            std::make_unique<WinFilterStyleIndex>(std::move(loaded));
        snapshot_labels = active_labels;
        delta_labels.clear();
        current_index_size_bytes = stats.index_size_bytes;
        ++rebuild_count;
        return stats;
    }
};

OnlineWinFilterBackend::OnlineWinFilterBackend()
    : impl_(std::make_unique<Impl>()) {}
OnlineWinFilterBackend::~OnlineWinFilterBackend() = default;
OnlineWinFilterBackend::OnlineWinFilterBackend(
    OnlineWinFilterBackend &&) noexcept = default;
OnlineWinFilterBackend &OnlineWinFilterBackend::operator=(
    OnlineWinFilterBackend &&) noexcept = default;

OnlineWinFilterBackend OnlineWinFilterBackend::Build(
    DataWrapper *data, const AttributeStore &attributes,
    const std::vector<unsigned> &initial_labels,
    const OnlineWinFilterOptions &options) {
    ValidateOptions(data, attributes, initial_labels, options);
    OnlineWinFilterBackend result;
    result.impl_->data = data;
    result.impl_->attributes = &attributes;
    result.impl_->options = options;
    result.impl_->index_directory =
        std::filesystem::path(options.scratch_directory) / "current";
    std::filesystem::create_directories(
        result.impl_->index_directory.parent_path());
    result.impl_->active_labels = initial_labels;
    result.impl_->active_bitmap.assign(data->nodes.size(), 0U);
    for (const auto label : initial_labels) {
        result.impl_->active_bitmap[label] = 1U;
    }
    const auto stats = result.impl_->rebuild();
    result.impl_->initial_build_time_ms = stats.build_time_ms;
    result.impl_->initial_index_size_bytes = stats.index_size_bytes;
    return result;
}

OnlineWinFilterMaintenanceResult OnlineWinFilterBackend::appendBatch(
    const std::vector<unsigned> &labels, std::size_t batch_index) {
    if (labels.empty() || batch_index == 0U) {
        throw std::invalid_argument("WinFilter batch is invalid");
    }
    std::vector<unsigned char> batch_seen(impl_->active_bitmap.size(), 0U);
    for (const auto label : labels) {
        if (label >= impl_->active_bitmap.size() ||
            impl_->active_bitmap[label] != 0U || batch_seen[label] != 0U) {
            throw std::invalid_argument(
                "WinFilter batch contains an invalid label");
        }
        batch_seen[label] = 1U;
    }

    OnlineWinFilterMaintenanceResult result;
    result.inserted_count = labels.size();
    const auto total_begin = Clock::now();
    const auto append_begin = Clock::now();
    impl_->active_labels.insert(impl_->active_labels.end(), labels.begin(),
                                labels.end());
    impl_->delta_labels.insert(impl_->delta_labels.end(), labels.begin(),
                               labels.end());
    for (const auto label : labels) impl_->active_bitmap[label] = 1U;
    const auto append_end = Clock::now();
    result.delta_appended_count = labels.size();
    result.delta_append_time_ms = Milliseconds(append_begin, append_end);

    if (ShouldRebuildAfterBatch(batch_index,
                                impl_->options.rebuild_period)) {
        const auto rebuild_begin = Clock::now();
        const auto stats = impl_->rebuild();
        const auto rebuild_end = Clock::now();
        result.rebuilt = true;
        result.rebuild_time_ms = Milliseconds(rebuild_begin, rebuild_end);
        result.rebuilt_index_size_bytes = stats.index_size_bytes;
    }
    result.total_maintenance_time_ms =
        Milliseconds(total_begin, Clock::now());
    return result;
}

OnlineWinFilterSearchPair OnlineWinFilterBackend::search(
    const float *query, const MultiAttributeBounds &bounds,
    const OnlineSearchParameters &parameters) {
    ValidateSearchParameters(parameters);
    if (query == nullptr || bounds.size() != impl_->attributes->dim()) {
        throw std::invalid_argument(
            "online WinFilter query shape is invalid");
    }

    OnlineWinFilterSearchPair pair;
    const auto stale_begin = Clock::now();
    const auto snapshot = impl_->snapshot->search(
        impl_->data->nodes, *impl_->attributes, query, bounds,
        parameters.query_k, parameters.candidate_pool_size,
        parameters.search_ef);
    const auto stale_end = Clock::now();
    pair.stale.labels = snapshot.labels;
    pair.stale.candidate_count = snapshot.candidate_count;
    pair.stale.returned_after_filter = snapshot.returned_after_filter;
    pair.stale.touched_nodes = snapshot.touched_nodes;
    pair.stale_query_time_ms = Milliseconds(stale_begin, stale_end);

    std::vector<OnlineScoredCandidate> snapshot_candidates;
    snapshot_candidates.reserve(snapshot.labels.size());
    for (const auto label : snapshot.labels) {
        if (label < 0) {
            throw std::runtime_error(
                "WinFilter snapshot returned a negative label");
        }
        const auto converted = static_cast<unsigned>(label);
        snapshot_candidates.push_back(
            {EuclideanDistance(impl_->data->nodes[converted], query,
                               impl_->data->nodes.dim()),
             converted});
    }

    const auto delta_begin = Clock::now();
    std::vector<OnlineScoredCandidate> delta_candidates;
    delta_candidates.reserve(impl_->delta_labels.size());
    for (const auto label : impl_->delta_labels) {
        if (impl_->attributes->satisfies(label, bounds)) {
            delta_candidates.push_back(
                {EuclideanDistance(impl_->data->nodes[label], query,
                                   impl_->data->nodes.dim()),
                 label});
        }
    }
    const auto scan_end = Clock::now();
    const auto merged = MergeDeduplicateAndRerank(
        snapshot_candidates, delta_candidates, parameters.query_k);
    const auto delta_end = Clock::now();
    pair.delta.labels = merged.labels;
    pair.delta.candidate_count =
        snapshot.candidate_count + impl_->delta_labels.size();
    pair.delta.returned_after_filter = merged.labels.size();
    pair.delta.touched_nodes = snapshot.touched_nodes;
    pair.delta_scanned_labels = impl_->delta_labels.size();
    pair.delta_scan_time_ms = Milliseconds(delta_begin, scan_end);
    pair.delta_query_time_ms =
        pair.stale_query_time_ms + Milliseconds(delta_begin, delta_end);
    return pair;
}

std::size_t OnlineWinFilterBackend::snapshotLabelCount() const noexcept {
    return impl_->snapshot_labels.size();
}
std::size_t OnlineWinFilterBackend::deltaLabelCount() const noexcept {
    return impl_->delta_labels.size();
}
std::size_t OnlineWinFilterBackend::activeLabelCount() const noexcept {
    return impl_->active_labels.size();
}
std::size_t OnlineWinFilterBackend::rebuildCount() const noexcept {
    return impl_->rebuild_count;
}
double OnlineWinFilterBackend::initialBuildTimeMs() const noexcept {
    return impl_->initial_build_time_ms;
}
std::uintmax_t OnlineWinFilterBackend::initialIndexSizeBytes() const noexcept {
    return impl_->initial_index_size_bytes;
}
std::uintmax_t OnlineWinFilterBackend::currentIndexSizeBytes() const noexcept {
    return impl_->current_index_size_bytes;
}
const std::vector<unsigned> &
OnlineWinFilterBackend::snapshotLabels() const noexcept {
    return impl_->snapshot_labels;
}

}  // namespace multi_attr
