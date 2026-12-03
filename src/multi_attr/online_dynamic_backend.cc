#include "multi_attr/online_dynamic_backend.h"

#include "base_hnsw/hnswlib.h"
#include "dsg.h"
#include "multi_attr/candidate_filter.h"
#include "multi_attr/cell_dsg.h"
#include "utils.h"

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <streambuf>
#include <unordered_set>
#include <utility>
#include <vector>

namespace multi_attr {
namespace {
namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

class NullBuffer final : public std::streambuf {
public:
    int overflow(int value) override { return value; }
};

class CoutSilencer {
public:
    CoutSilencer() : previous_(std::cout.rdbuf(&null_)) {}
    ~CoutSilencer() { std::cout.rdbuf(previous_); }
private:
    NullBuffer null_;
    std::streambuf *previous_;
};

double Milliseconds(Clock::time_point begin, Clock::time_point end) {
    auto value = std::chrono::duration<double, std::milli>(end - begin).count();
    return value > 0.0 ? value : std::numeric_limits<double>::min();
}

void ValidateInputs(DataWrapper *data,
                    const AttributeStore &attributes,
                    const std::vector<unsigned> &initial,
                    const std::vector<unsigned> &remaining,
                    const OnlineBackendOptions &options) {
    if (data == nullptr || data->nodes.size() != attributes.size() ||
        data->nodes.size() != options.final_capacity ||
        data->data_dim != data->nodes.dim() || initial.empty() ||
        initial.size() + remaining.size() !=
                                 options.final_capacity ||
        options.scratch_directory.empty()) {
        throw std::invalid_argument("online backend input shape is invalid");
    }
    std::vector<unsigned char> seen(options.final_capacity, 0U);
    for (const auto *labels : {&initial, &remaining}) {
        for (const auto label : *labels) {
            if (label >= options.final_capacity || seen[label] != 0U) {
                throw std::invalid_argument(
                    "online backend labels are not a full partition");
            }
            seen[label] = 1U;
        }
    }
}

void ValidateSearch(const OnlineSearchParameters &parameters) {
    if (parameters.query_k == 0U ||
        parameters.candidate_pool_size < parameters.query_k ||
        parameters.search_ef == 0U) {
        throw std::invalid_argument("online search parameters are invalid");
    }
}

class OnlineCellDsgBackend final : public OnlineDynamicBackend {
public:
    OnlineCellDsgBackend(DataWrapper *data,
                         const AttributeStore &attributes,
                         const std::vector<unsigned> &initial,
                         const std::vector<unsigned> &remaining,
                         const OnlineBackendOptions &options)
        : attributes_(attributes) {
        const auto path = fs::path(options.scratch_directory) / "cell_initial";
        fs::create_directories(path.parent_path());
        CellDsgBuildOptions build;
        build.segments_per_attr = options.segments_per_attr;
        build.min_cell_size = options.min_cell_size;
        build.dsg_k = options.dsg_k;
        build.ef_construction = options.dsg_ef_construction;
        build.ef_max = options.dsg_ef_max;
        build.alpha = options.dsg_alpha;
        build.seed = options.seed;
        CellDsgBuildStats stats;
        {
            CoutSilencer silence;
            stats = CellDSGIndex::buildSubsetAndSave(
                *data, attributes, path.string(), build, initial);
            index_ = std::make_unique<CellDSGIndex>(
                CellDSGIndex::loadDynamic(data, attributes, path.string(),
                                          options.segments_per_attr));
        }
        index_->prepareRemainingLabels(remaining);
        build_ms_ = stats.build_time_ms;
        initial_size_bytes_ = stats.index_size_bytes;
    }

    OnlineMaintenanceResult insertBatch(
        const std::vector<unsigned> &labels) override {
        if (labels.empty()) throw std::invalid_argument("empty insertion batch");
        const auto before = index_->bruteToDsgTransitionCount();
        const auto begin = Clock::now();
        {
            CoutSilencer silence;
            for (const auto label : labels) index_->insert(attributes_, label);
        }
        const auto end = Clock::now();
        return {labels.size(), Milliseconds(begin, end),
                index_->bruteToDsgTransitionCount() - before};
    }

    OnlineBackendSearchResult search(
        const float *query, const MultiAttributeBounds &bounds,
        const OnlineSearchParameters &parameters) override {
        ValidateSearch(parameters);
        const auto result = index_->search(
            attributes_, query, bounds, parameters.query_k,
            parameters.candidate_pool_size, parameters.search_ef);
        return {result.labels, result.candidate_count,
                result.returned_after_filter, result.touched_cells, 0U};
    }

    std::size_t indexedLabelCount() const noexcept override {
        return index_->indexedLabelCount();
    }
    double initialBuildTimeMs() const noexcept override { return build_ms_; }
    std::uintmax_t initialIndexSizeBytes() const noexcept override {
        return initial_size_bytes_;
    }
    std::optional<OnlineBackendDiagnostics> diagnostics() const override {
        return index_->diagnostics();
    }

private:
    const AttributeStore &attributes_;
    std::unique_ptr<CellDSGIndex> index_;
    double build_ms_ = 0.0;
    std::uintmax_t initial_size_bytes_ = 0U;
};

class HnswBackend final : public OnlineDynamicBackend {
public:
    HnswBackend(DataWrapper *data, const AttributeStore &attributes,
                const std::vector<unsigned> &initial,
                const OnlineBackendOptions &options)
        : data_(data), attributes_(attributes),
          space_(std::make_unique<hnswlib::L2Space>(data->data_dim)),
          index_(std::make_unique<hnswlib::HierarchicalNSW<float>>(
              space_.get(), options.final_capacity, options.hnsw_m,
              options.hnsw_ef_construction, options.seed)),
          indexed_(options.final_capacity, 0U) {
        const auto begin = Clock::now();
        for (const auto label : initial) {
            index_->addPoint(data_->nodes[label],
                             static_cast<hnswlib::labeltype>(label));
            indexed_[label] = 1U;
        }
        const auto end = Clock::now();
        build_ms_ = Milliseconds(begin, end);
        const auto path = fs::path(options.scratch_directory) / "initial.hnsw";
        fs::create_directories(path.parent_path());
        index_->saveIndex(path.string());
        initial_size_bytes_ = fs::file_size(path);
    }

    OnlineMaintenanceResult insertBatch(
        const std::vector<unsigned> &labels) override {
        if (labels.empty()) throw std::invalid_argument("empty insertion batch");
        const auto begin = Clock::now();
        for (const auto label : labels) {
            if (label >= indexed_.size() || indexed_[label] != 0U) {
                throw std::invalid_argument("invalid HNSW insertion label");
            }
            index_->addPoint(data_->nodes[label],
                             static_cast<hnswlib::labeltype>(label));
            indexed_[label] = 1U;
        }
        const auto end = Clock::now();
        return {labels.size(), Milliseconds(begin, end), 0U};
    }

    OnlineBackendSearchResult search(
        const float *query, const MultiAttributeBounds &bounds,
        const OnlineSearchParameters &parameters) override {
        ValidateSearch(parameters);
        index_->setEf(std::max(parameters.search_ef,
                               parameters.candidate_pool_size));
        auto heap = index_->searchKnn(
            query, parameters.candidate_pool_size, nullptr);
        std::vector<ScoredCandidate> candidates;
        candidates.reserve(heap.size());
        while (!heap.empty()) {
            const auto label = heap.top().second;
            heap.pop();
            if (label > std::numeric_limits<unsigned>::max()) {
                throw std::runtime_error("HNSW returned an invalid label");
            }
            const auto converted = static_cast<unsigned>(label);
            candidates.emplace_back(
                EuclideanDistance(data_->nodes[converted], query,
                                  data_->data_dim),
                converted);
        }
        const auto candidate_count = candidates.size();
        const auto filtered = FilterAndRankCandidates(
            attributes_, bounds, candidates, parameters.query_k);
        return {filtered.labels, candidate_count,
                filtered.labels.size(), 0U, 0U};
    }

    std::size_t indexedLabelCount() const noexcept override {
        return index_->cur_element_count;
    }
    double initialBuildTimeMs() const noexcept override { return build_ms_; }
    std::uintmax_t initialIndexSizeBytes() const noexcept override {
        return initial_size_bytes_;
    }
    std::optional<OnlineBackendDiagnostics> diagnostics() const override {
        return std::nullopt;
    }

private:
    DataWrapper *data_;
    const AttributeStore &attributes_;
    std::unique_ptr<hnswlib::L2Space> space_;
    std::unique_ptr<hnswlib::HierarchicalNSW<float>> index_;
    std::vector<unsigned char> indexed_;
    double build_ms_ = 0.0;
    std::uintmax_t initial_size_bytes_ = 0U;
};

class PrimaryDsgBackend final : public OnlineDynamicBackend {
public:
    PrimaryDsgBackend(DataWrapper *data, const AttributeStore &attributes,
                      const std::vector<unsigned> &initial,
                      const OnlineBackendOptions &options)
        : data_(data), attributes_(attributes),
          space_(std::make_unique<hnswlib::L2Space>(data->data_dim)) {
        auto built = std::make_unique<dsg::DynamicSegmentGraph>(
            space_.get(), data_);
        built->M = options.dsg_k;
        built->ef_construction = options.dsg_ef_construction;
        built->ef_max = options.dsg_ef_max;
        built->alpha = options.dsg_alpha;
        built->random_seed = options.seed;
        Clock::time_point begin, end;
        {
            CoutSilencer silence;
            begin = Clock::now();
            built->build(initial);
            end = Clock::now();
        }
        build_ms_ = Milliseconds(begin, end);
        const auto path = fs::path(options.scratch_directory) / "initial.dsg";
        fs::create_directories(path.parent_path());
        {
            CoutSilencer silence;
            built->save(path.string());
        }
        initial_size_bytes_ = fs::file_size(path);
        index_ = std::make_unique<dsg::DynamicSegmentGraph>(
            space_.get(), data_);
        index_->setLoadSlackFraction(0.10);
        {
            CoutSilencer silence;
            index_->load(path.string());
        }
    }

    OnlineMaintenanceResult insertBatch(
        const std::vector<unsigned> &labels) override {
        if (labels.empty()) throw std::invalid_argument("empty insertion batch");
        const auto begin = Clock::now();
        {
            CoutSilencer silence;
            for (const auto label : labels) index_->insert(label);
        }
        const auto end = Clock::now();
        return {labels.size(), Milliseconds(begin, end), 0U};
    }

    OnlineBackendSearchResult search(
        const float *query, const MultiAttributeBounds &bounds,
        const OnlineSearchParameters &parameters) override {
        ValidateSearch(parameters);
        if (bounds.empty()) {
            throw std::invalid_argument("Primary-DSG requires attr0 bounds");
        }
        index_->setQueryTopK(
            static_cast<unsigned>(parameters.candidate_pool_size));
        index_->setSearchEf(static_cast<unsigned>(
            std::max(parameters.search_ef,
                     parameters.candidate_pool_size)));
        {
            CoutSilencer silence;
            index_->rangeSearch(query, bounds[0]);
        }
        std::vector<ScoredCandidate> candidates;
        candidates.reserve(index_->returned_nns.size());
        for (const auto label : index_->returned_nns) {
            candidates.emplace_back(
                EuclideanDistance(data_->nodes[label], query, data_->data_dim),
                label);
        }
        const auto count = candidates.size();
        const auto filtered = FilterAndRankCandidates(
            attributes_, bounds, candidates, parameters.query_k);
        return {filtered.labels, count, filtered.labels.size(), 0U, 0U};
    }

    std::size_t indexedLabelCount() const noexcept override {
        return index_->indexedLabels().size();
    }
    double initialBuildTimeMs() const noexcept override { return build_ms_; }
    std::uintmax_t initialIndexSizeBytes() const noexcept override {
        return initial_size_bytes_;
    }
    std::optional<OnlineBackendDiagnostics> diagnostics() const override {
        return std::nullopt;
    }

private:
    DataWrapper *data_;
    const AttributeStore &attributes_;
    std::unique_ptr<hnswlib::L2Space> space_;
    std::unique_ptr<dsg::DynamicSegmentGraph> index_;
    double build_ms_ = 0.0;
    std::uintmax_t initial_size_bytes_ = 0U;
};

}  // namespace

std::unique_ptr<OnlineDynamicBackend> BuildOnlineDynamicBackend(
    DataWrapper *data, const AttributeStore &attributes,
    const std::vector<unsigned> &initial_labels,
    const std::vector<unsigned> &remaining_labels,
    const OnlineBackendOptions &options) {
    ValidateInputs(data, attributes, initial_labels, remaining_labels, options);
    switch (options.kind) {
        case OnlineBackendKind::CellDsg:
            return std::make_unique<OnlineCellDsgBackend>(
                data, attributes, initial_labels, remaining_labels, options);
        case OnlineBackendKind::HnswPostFilter:
            return std::make_unique<HnswBackend>(
                data, attributes, initial_labels, options);
        case OnlineBackendKind::PrimaryDsg:
            return std::make_unique<PrimaryDsgBackend>(
                data, attributes, initial_labels, options);
    }
    throw std::invalid_argument("unknown online backend kind");
}

}  // namespace multi_attr
