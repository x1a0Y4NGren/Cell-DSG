#include "multi_attr/cell_dsg.h"

#include "multi_attr/online_dynamic.h"

#if defined(CELL_DSG_ENABLE_TEST_HOOKS)
#include "cell_dsg_test_hooks.h"
#endif

#include "base_hnsw/hnswlib.h"
#include "dsg.h"
#include "multi_attr/cell_partition_layout.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

namespace multi_attr {

CellDSGIndex LoadIndex(
    const DataWrapper *data,
    const AttributeStore &attributes,
    const std::string &index_dir,
    std::uint32_t expected_segments_per_attr,
    bool dynamic_mode);

#if defined(CELL_DSG_ENABLE_TEST_HOOKS)
namespace {

thread_local std::uint32_t publication_faults =
    cell_dsg_test::kNoPublicationFault;

}  // namespace

namespace cell_dsg_test {

void SetPublicationFaults(std::uint32_t faults) noexcept {
    publication_faults = faults;
}

}  // namespace cell_dsg_test
#endif

namespace {

using Clock = std::chrono::steady_clock;

#if defined(CELL_DSG_ENABLE_TEST_HOOKS)
bool HasPublicationFault(cell_dsg_test::PublicationFault fault) noexcept {
    return (publication_faults & static_cast<std::uint32_t>(fault)) != 0;
}
#endif

enum class RenamePurpose { Ordinary, InstallStaging, RestoreBackup };

void RenameForPublication(const std::filesystem::path &source,
                          const std::filesystem::path &destination,
                          RenamePurpose purpose,
                          std::error_code &error) {
#if defined(CELL_DSG_ENABLE_TEST_HOOKS)
    if ((purpose == RenamePurpose::InstallStaging &&
         HasPublicationFault(cell_dsg_test::kFailStagingInstall)) ||
        (purpose == RenamePurpose::RestoreBackup &&
         HasPublicationFault(cell_dsg_test::kFailBackupRestore))) {
        error = std::make_error_code(std::errc::permission_denied);
        return;
    }
#else
    (void)purpose;
#endif
    std::filesystem::rename(source, destination, error);
}

bool CreateStagingDirectory(const std::filesystem::path &path,
                            std::error_code &error) {
#if defined(CELL_DSG_ENABLE_TEST_HOOKS)
    if (HasPublicationFault(cell_dsg_test::kStagingPathCollision)) {
        error.clear();
        return false;
    }
#endif
    return std::filesystem::create_directory(path, error);
}

bool CreateTransitionWorkspace(const std::filesystem::path &path,
                               std::error_code &error) {
#if defined(CELL_DSG_ENABLE_TEST_HOOKS)
    if (HasPublicationFault(
            cell_dsg_test::kTransitionWorkspaceCollision)) {
        error.clear();
        return false;
    }
#endif
    return std::filesystem::create_directory(path, error);
}

std::uintmax_t RemoveTransitionWorkspace(
    const std::filesystem::path &path, std::error_code &error) {
#if defined(CELL_DSG_ENABLE_TEST_HOOKS)
    if (HasPublicationFault(
            cell_dsg_test::kFailTransitionWorkspaceCleanup)) {
        error = std::make_error_code(std::errc::permission_denied);
        return 0;
    }
#endif
    return std::filesystem::remove_all(path, error);
}

enum class SizeScanPurpose { Staging, Final };

std::filesystem::path CellPath(const std::filesystem::path &directory,
                               std::uint64_t cell_id) {
    return directory / ("cell_" + std::to_string(cell_id) + ".dsg");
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

std::filesystem::path UniqueTransitionPath(
    const std::filesystem::path &directory) {
    static std::atomic<std::uint64_t> sequence{0};
    const auto tick = static_cast<std::uint64_t>(
        Clock::now().time_since_epoch().count());
    return directory /
           ("cell-dsg-transition-" + std::to_string(tick) + "-" +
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

class TransitionWorkspace {
public:
    explicit TransitionWorkspace(const std::filesystem::path &directory) {
        constexpr std::size_t kMaximumAttempts = 64;
        for (std::size_t attempt = 0; attempt < kMaximumAttempts; ++attempt) {
            path_ = UniqueTransitionPath(directory);
            std::error_code error;
            if (CreateTransitionWorkspace(path_, error)) {
                active_ = true;
                return;
            }
            if (error &&
                error != std::make_error_code(std::errc::file_exists)) {
                throw std::runtime_error(
                    "failed to create transition workspace: " +
                    path_.string() + ": " + error.message());
            }
        }
        throw std::runtime_error(
            "failed to acquire unique transition workspace");
    }

    TransitionWorkspace(const TransitionWorkspace &) = delete;
    TransitionWorkspace &operator=(const TransitionWorkspace &) = delete;

    ~TransitionWorkspace() {
        if (active_) {
            RemoveTree(path_);
        }
    }

    std::filesystem::path filePath() const {
        return path_ / "transition.dsg";
    }

    void removeChecked() {
        std::error_code error;
        const auto removed = RemoveTransitionWorkspace(path_, error);
        if (error || removed == 0) {
            throw std::runtime_error(
                "failed to remove transition workspace: " +
                path_.string() +
                (error ? ": " + error.message() : std::string{}));
        }
        active_ = false;
    }

private:
    std::filesystem::path path_;
    bool active_ = false;
};

std::filesystem::path ResolveIndexDirectory(const std::string &index_dir) {
    if (index_dir.empty()) {
        throw std::invalid_argument("index_dir must not be empty");
    }
    const auto path =
        std::filesystem::absolute(std::filesystem::path(index_dir))
            .lexically_normal();
    if (path.empty() || path == path.root_path() || path.filename().empty()) {
        throw std::invalid_argument("index_dir must name a non-root directory");
    }
    return path;
}

std::uintmax_t DirectorySize(const std::filesystem::path &directory,
                             SizeScanPurpose purpose) {
#if defined(CELL_DSG_ENABLE_TEST_HOOKS)
    if (purpose == SizeScanPurpose::Final &&
        HasPublicationFault(cell_dsg_test::kFailFinalSizeScan)) {
        throw std::runtime_error("injected final index size scan failure");
    }
#else
    (void)purpose;
#endif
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
    if (error) {
        throw std::runtime_error("failed to inspect index directory: " +
                                 directory.string());
    }
    return total;
}

void RemovePublicationBackup(const std::filesystem::path &backup,
                             std::error_code &error) {
#if defined(CELL_DSG_ENABLE_TEST_HOOKS)
    if (HasPublicationFault(cell_dsg_test::kFailBackupRemoval)) {
        error = std::make_error_code(std::errc::permission_denied);
        return;
    }
#endif
    std::filesystem::remove_all(backup, error);
}

void PublishDirectory(const std::filesystem::path &staging,
                      const std::filesystem::path &final_path) {
    std::error_code error;
    if (!std::filesystem::exists(final_path, error)) {
        if (error) {
            throw std::runtime_error("failed to inspect output index directory: " +
                                     final_path.string());
        }
        RenameForPublication(staging, final_path,
                             RenamePurpose::InstallStaging, error);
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
    RenameForPublication(final_path, backup, RenamePurpose::Ordinary, error);
    if (error) {
        throw std::runtime_error("failed to protect existing index directory: " +
                                 final_path.string());
    }
    RenameForPublication(staging, final_path,
                         RenamePurpose::InstallStaging, error);
    if (error) {
        std::error_code restore_error;
        RenameForPublication(backup, final_path,
                             RenamePurpose::RestoreBackup, restore_error);
        if (restore_error) {
            backup_cleanup.release();
            throw std::runtime_error(
                "failed to publish index and restore existing directory: " +
                final_path.string());
        }
        backup_cleanup.release();
        throw std::runtime_error("failed to publish index directory: " +
                                 final_path.string());
    }
    backup_cleanup.release();
    std::error_code removal_error;
    RemovePublicationBackup(backup, removal_error);
    if (removal_error) {
        std::cerr
            << "Warning: committed Cell-DSG publication, but backup removal "
               "failed; recoverable backup path: "
            << backup.string() << '\n';
    }
}

void ValidateDataShape(const DataWrapper &data) {
    if (data.data_size <= 0 || data.nodes.empty() || data.nodes.dim() == 0) {
        throw std::invalid_argument("data vectors must be nonempty");
    }
    if (data.nodes.size() != static_cast<std::size_t>(data.data_size)) {
        throw std::invalid_argument(
            "DataWrapper data_size does not match node count");
    }
    if (data.data_dim != data.nodes.dim()) {
        throw std::invalid_argument(
            "DataWrapper data_dim does not match node dimension");
    }
    if (data.nodes.dim() > std::numeric_limits<std::uint32_t>::max()) {
        throw std::invalid_argument("vector dimension cannot be represented");
    }
}

void ValidateBuildOptions(const CellDsgBuildOptions &options) {
    if (options.segments_per_attr == 0) {
        throw std::invalid_argument("segments_per_attr must be positive");
    }
    if (options.min_cell_size == 0) {
        throw std::invalid_argument("min_cell_size must be positive");
    }
    if (options.dsg_k == 0) {
        throw std::invalid_argument("dsg_k must be positive");
    }
    if (options.ef_construction == 0) {
        throw std::invalid_argument("ef_construction must be positive");
    }
    if (options.ef_max == 0) {
        throw std::invalid_argument("ef_max must be positive");
    }
    if (!std::isfinite(options.alpha) || options.alpha <= 0.0F) {
        throw std::invalid_argument("alpha must be finite and positive");
    }
    if (options.min_cell_size > std::numeric_limits<std::uint64_t>::max()) {
        throw std::invalid_argument("min_cell_size cannot be represented");
    }
}

void ValidateBuildLabels(const std::vector<unsigned> &labels,
                         std::size_t point_count) {
    if (labels.empty()) {
        throw std::invalid_argument("build labels must not be empty");
    }
    for (std::size_t index = 0; index < labels.size(); ++index) {
        if (labels[index] >= point_count) {
            throw std::invalid_argument("build label is out of range");
        }
        if (index != 0 && labels[index - 1U] >= labels[index]) {
            throw std::invalid_argument(
                "build labels must be strictly increasing");
        }
    }
}

void ValidateIndexedCellAssignments(
    const CellDsgMetadata &metadata,
    const std::vector<std::uint32_t> &labels,
    const AttributeStore &attributes) {
    metadata.validate();
    if (attributes.size() != metadata.point_count) {
        throw std::invalid_argument(
            "attribute point_count does not match Cell-DSG metadata");
    }
    if (attributes.dim() != metadata.attr_dim) {
        throw std::invalid_argument(
            "attribute attr_dim does not match Cell-DSG metadata");
    }
    if (labels.size() != metadata.indexed_label_count) {
        throw std::invalid_argument(
            "cell assignment label count does not match indexed_label_count");
    }
    if (ComputeAttributeFingerprint(attributes) != metadata.attr_fingerprint) {
        throw std::invalid_argument("Cell-DSG ATTR fingerprint does not match");
    }

    std::vector<bool> seen(static_cast<std::size_t>(metadata.point_count), false);
    const auto layout = metadata.partition();
    for (const auto &cell : metadata.cells) {
        const auto end = cell.label_offset + cell.label_count;
        for (auto offset = cell.label_offset; offset < end; ++offset) {
            const auto label = labels[static_cast<std::size_t>(offset)];
            if (label >= metadata.point_count) {
                throw std::invalid_argument("global label is out of range");
            }
            if (seen[label]) {
                throw std::invalid_argument(
                    "cell assignments contain a duplicate label");
            }
            seen[label] = true;
            if (layout.cellId(attributes, label) != cell.cell_id) {
                throw std::invalid_argument(
                    "global label is routed to a different cell");
            }
        }
    }
}

void ValidateCompleteAttributeRouting(
    const CellPartitionLayout &partition,
    const AttributeStore &attributes) {
    for (std::size_t label = 0; label < attributes.size(); ++label) {
        try {
            (void)partition.cellId(attributes, label);
        } catch (const std::exception &exception) {
            throw std::invalid_argument(
                "complete ATTR row is outside the persisted fixed partition: " +
                std::string(exception.what()));
        }
    }
}

void ConfigureDsg(dsg::DynamicSegmentGraph &index,
                  const CellDsgMetadata &metadata) {
    index.M = metadata.dsg_k;
    index.ef_construction = metadata.ef_construction;
    index.ef_max = metadata.ef_max;
    index.alpha = metadata.alpha;
    index.random_seed = metadata.seed;
}

template <typename Iterator>
void ValidateDsgCellLabels(const dsg::DynamicSegmentGraph &index,
                           Iterator expected_begin, Iterator expected_end,
                           std::uint64_t cell_id,
                           const std::filesystem::path &path) {
    const auto &actual = index.indexedLabels();
    const auto expected_size =
        static_cast<std::size_t>(std::distance(expected_begin, expected_end));
    if (actual.size() != expected_size ||
        !std::equal(actual.begin(), actual.end(), expected_begin,
                    expected_end)) {
        throw std::runtime_error(
            "Cell-DSG labels do not match cell_labels for cell " +
            std::to_string(cell_id) + ": " + path.string());
    }
}

std::unique_ptr<dsg::DynamicSegmentGraph> BuildDynamicDsg(
    const std::vector<std::uint32_t> &labels,
    const CellDsgMetadata &metadata, hnswlib::L2Space *space,
    const DataWrapper *data) {
    dsg::DynamicSegmentGraph built(space, data);
    ConfigureDsg(built, metadata);
    built.build(std::vector<unsigned>(labels.begin(), labels.end()));

    TransitionWorkspace workspace(std::filesystem::temp_directory_path());
    const auto path = workspace.filePath();
    built.save(path.string());

    auto dynamic = std::make_unique<dsg::DynamicSegmentGraph>(space, data);
    ConfigureDsg(*dynamic, metadata);
    dynamic->setLoadSlackFraction(0.10);
    dynamic->load(path.string());
    ValidateDsgCellLabels(*dynamic, labels.begin(), labels.end(), 0, path);
    workspace.removeChecked();
    return dynamic;
}

float SquaredL2(const DataWrapper &data, std::size_t label,
                const float *query) {
    float distance = 0.0F;
    for (std::size_t dimension = 0; dimension < data.nodes.dim(); ++dimension) {
        const float delta = data.nodes[label][dimension] - query[dimension];
        distance += delta * delta;
    }
    return distance;
}

}  // namespace

struct CellDSGIndex::Impl {
    struct RuntimeCell {
        CellBackend backend = CellBackend::BruteForce;
        std::vector<std::uint32_t> labels;
        std::unique_ptr<dsg::DynamicSegmentGraph> dsg;
    };

    CellDsgMetadata metadata;
    const DataWrapper *data = nullptr;
    const AttributeStore *attributes = nullptr;
    std::filesystem::path directory;
    std::uintmax_t index_size_bytes = 0;
    std::unique_ptr<CellPartitionLayout> partition;
    std::unique_ptr<hnswlib::L2Space> space;
    std::map<std::uint64_t, RuntimeCell> cells;
    std::vector<std::uint8_t> indexed_bitmap;
    std::vector<std::uint8_t> allowed_remaining_bitmap;
    bool dynamic_mode = false;
    std::size_t indexed_label_count = 0;
    std::size_t prepared_remaining_count = 0;
    std::size_t brute_to_dsg_transition_count = 0;
    bool poisoned = false;
    std::vector<int> results;
    std::size_t last_touched_cells = 0;
    std::size_t last_candidate_count = 0;
};

CellDSGIndex::CellDSGIndex() : impl_(std::make_unique<Impl>()) {}
CellDSGIndex::~CellDSGIndex() = default;
CellDSGIndex::CellDSGIndex(CellDSGIndex &&) noexcept = default;
CellDSGIndex &CellDSGIndex::operator=(CellDSGIndex &&) noexcept = default;

namespace {

CellDsgBuildStats BuildAndSaveLabels(
    const DataWrapper &data, const AttributeStore &attributes,
    const std::string &index_dir, const CellDsgBuildOptions &options,
    const std::vector<unsigned> &build_labels) {
    ValidateDataShape(data);
    if (attributes.size() != data.nodes.size()) {
        throw std::invalid_argument(
            "attribute point_count does not match data vectors");
    }
    ValidateBuildOptions(options);
    ValidateBuildLabels(build_labels, data.nodes.size());
    const auto final_path = ResolveIndexDirectory(index_dir);

    std::error_code error;
    std::filesystem::create_directories(final_path.parent_path(), error);
    if (error) {
        throw std::runtime_error("failed to create index parent directory: " +
                                 final_path.parent_path().string());
    }
    const auto staging = UniqueSibling(final_path, "tmp");
    const bool staging_created = CreateStagingDirectory(staging, error);
    if (error) {
        throw std::runtime_error("failed to create staging index directory: " +
                                 staging.string());
    }
    if (!staging_created) {
        throw std::runtime_error(
            "staging index directory already exists: " + staging.string());
    }
    RemoveOnExit staging_cleanup(staging);

    CellDsgMetadata metadata;
    metadata.point_count = data.nodes.size();
    metadata.indexed_label_count = build_labels.size();
    metadata.vector_dim = static_cast<std::uint32_t>(data.nodes.dim());
    metadata.attr_dim = attributes.dim();
    metadata.segments_per_attr = options.segments_per_attr;
    metadata.min_cell_size = options.min_cell_size;
    metadata.dsg_k = options.dsg_k;
    metadata.ef_construction = options.ef_construction;
    metadata.ef_max = options.ef_max;
    metadata.alpha = options.alpha;
    metadata.seed = options.seed;
    metadata.attr_fingerprint = ComputeAttributeFingerprint(attributes);

    std::chrono::steady_clock::duration build_time{};
    const auto grouping_started = Clock::now();
    const auto partition =
        CellPartitionLayout::build(attributes, options.segments_per_attr);
    metadata.total_cells = partition.totalCells();
    metadata.dimensions = partition.dimensions();

    std::map<std::uint64_t, std::vector<unsigned>> grouped;
    for (const unsigned label : build_labels) {
        grouped[partition.cellId(attributes, label)].push_back(
            label);
    }

    std::vector<std::uint32_t> labels;
    labels.reserve(build_labels.size());
    metadata.cells.reserve(grouped.size());
    std::size_t dsg_cells = 0;
    std::size_t brute_cells = 0;
    std::size_t minimum_cell_size = std::numeric_limits<std::size_t>::max();
    std::size_t maximum_cell_size = 0;
    for (const auto &[cell_id, cell_labels] : grouped) {
        const auto backend = cell_labels.size() >= options.min_cell_size
                                 ? CellBackend::Dsg
                                 : CellBackend::BruteForce;
        metadata.cells.push_back(CellRecord{
            cell_id, static_cast<std::uint64_t>(labels.size()),
            static_cast<std::uint64_t>(cell_labels.size()), backend});
        labels.insert(labels.end(), cell_labels.begin(), cell_labels.end());
        minimum_cell_size = std::min(minimum_cell_size, cell_labels.size());
        maximum_cell_size = std::max(maximum_cell_size, cell_labels.size());
        if (backend == CellBackend::Dsg) {
            ++dsg_cells;
        } else {
            ++brute_cells;
        }
    }
    build_time += Clock::now() - grouping_started;
    metadata.validate();

    for (const auto &cell : metadata.cells) {
        if (cell.backend != CellBackend::Dsg) {
            continue;
        }
        const auto &cell_labels = grouped.at(cell.cell_id);
        hnswlib::L2Space space(data.nodes.dim());
        dsg::DynamicSegmentGraph index(&space, &data);
        ConfigureDsg(index, metadata);
        const auto cell_started = Clock::now();
        index.build(cell_labels);
        build_time += Clock::now() - cell_started;

        const auto path = CellPath(staging, cell.cell_id);
        index.save(path.string());
        try {
            dsg::DynamicSegmentGraph loaded(&space, &data);
            loaded.load(path.string());
            ValidateDsgCellLabels(loaded, cell_labels.begin(),
                                  cell_labels.end(), cell.cell_id, path);
        } catch (const std::exception &exception) {
            throw std::runtime_error("failed to validate " + path.string() +
                                     ": " + exception.what());
        }
    }

    const auto metadata_path = staging / "meta.bin";
    const auto labels_path = staging / "cell_labels.bin";
    metadata.save(metadata_path.string());
    SaveCellLabels(labels_path.string(), labels);
    const auto restored_metadata =
        CellDsgMetadata::load(metadata_path.string());
    const auto restored_labels =
        LoadCellLabels(labels_path.string(), static_cast<std::size_t>(
                                                  restored_metadata
                                                      .indexed_label_count));
    ValidateIndexedCellAssignments(restored_metadata, restored_labels,
                                   attributes);

    const auto staging_size = DirectorySize(staging, SizeScanPurpose::Staging);
    if (staging_size == 0) {
        throw std::runtime_error("staged index directory is empty");
    }
    PublishDirectory(staging, final_path);
    staging_cleanup.release();

    CellDsgBuildStats stats;
    stats.build_time_ms =
        std::chrono::duration<double, std::milli>(build_time).count();
    stats.index_size_bytes = staging_size;
    stats.total_cells = metadata.total_cells;
    stats.non_empty_cells = metadata.cells.size();
    stats.dsg_cells = dsg_cells;
    stats.brute_cells = brute_cells;
    stats.average_cell_size =
        static_cast<double>(build_labels.size()) /
        static_cast<double>(metadata.cells.size());
    stats.minimum_cell_size = minimum_cell_size;
    stats.maximum_cell_size = maximum_cell_size;
    return stats;
}

}  // namespace

CellDsgBuildStats CellDSGIndex::buildAndSave(
    const DataWrapper &data, const AttributeStore &attributes,
    const std::string &index_dir, const CellDsgBuildOptions &options) {
    std::vector<unsigned> labels(data.nodes.size());
    std::iota(labels.begin(), labels.end(), 0U);
    return BuildAndSaveLabels(data, attributes, index_dir, options, labels);
}

CellDsgBuildStats CellDSGIndex::buildSubsetAndSave(
    const DataWrapper &data, const AttributeStore &attributes,
    const std::string &index_dir, const CellDsgBuildOptions &options,
    const std::vector<unsigned> &initial_labels) {
    return BuildAndSaveLabels(data, attributes, index_dir, options,
                              initial_labels);
}

CellDSGIndex CellDSGIndex::load(
    const DataWrapper *data, const AttributeStore &attributes,
    const std::string &index_dir,
    std::uint32_t expected_segments_per_attr) {
    return LoadIndex(data, attributes, index_dir,
                     expected_segments_per_attr, false);
}

CellDSGIndex CellDSGIndex::loadDynamic(
    const DataWrapper *data, const AttributeStore &attributes,
    const std::string &index_dir,
    std::uint32_t expected_segments_per_attr) {
    return LoadIndex(data, attributes, index_dir,
                     expected_segments_per_attr, true);
}

CellDSGIndex LoadIndex(
    const DataWrapper *data,
    const AttributeStore &attributes,
    const std::string &index_dir,
    std::uint32_t expected_segments_per_attr,
    bool dynamic_mode) {
    if (data == nullptr) {
        throw std::invalid_argument("data must not be null");
    }
    ValidateDataShape(*data);
    CellDSGIndex result;
    result.impl_->data = data;
    result.impl_->attributes = &attributes;
    result.impl_->dynamic_mode = dynamic_mode;
    result.impl_->directory = ResolveIndexDirectory(index_dir);
    result.impl_->metadata = CellDsgMetadata::load(
        (result.impl_->directory / "meta.bin").string());
    const auto &metadata = result.impl_->metadata;
    if (metadata.segments_per_attr != expected_segments_per_attr) {
        throw std::runtime_error(
            "index segments_per_attr does not match expected value");
    }
    if (metadata.point_count != static_cast<std::size_t>(data->data_size) ||
        metadata.point_count != data->nodes.size()) {
        throw std::runtime_error("index point_count does not match data");
    }
    if (metadata.vector_dim != data->nodes.dim() ||
        metadata.vector_dim != data->data_dim) {
        throw std::runtime_error("index vector_dim does not match data");
    }
    if (metadata.attr_dim != attributes.dim() ||
        metadata.point_count != attributes.size()) {
        throw std::runtime_error("index attributes shape does not match ATTR");
    }

    const auto labels = LoadCellLabels(
        (result.impl_->directory / "cell_labels.bin").string(),
        static_cast<std::size_t>(metadata.indexed_label_count));
    ValidateIndexedCellAssignments(metadata, labels, attributes);
    result.impl_->partition =
        std::make_unique<CellPartitionLayout>(metadata.partition());
    ValidateCompleteAttributeRouting(*result.impl_->partition, attributes);
    result.impl_->space =
        std::make_unique<hnswlib::L2Space>(metadata.vector_dim);
    result.impl_->indexed_bitmap.assign(
        static_cast<std::size_t>(metadata.point_count), 0);
    for (const auto label : labels) {
        result.impl_->indexed_bitmap[label] = 1;
    }
    result.impl_->indexed_label_count =
        static_cast<std::size_t>(metadata.indexed_label_count);

    for (const auto &cell : metadata.cells) {
        CellDSGIndex::Impl::RuntimeCell runtime_cell;
        runtime_cell.backend = cell.backend;
        const auto begin = labels.begin() +
                           static_cast<std::ptrdiff_t>(cell.label_offset);
        const auto end = begin +
                         static_cast<std::ptrdiff_t>(cell.label_count);
        runtime_cell.labels.assign(begin, end);

        if (cell.backend == CellBackend::Dsg) {
            const auto path = CellPath(result.impl_->directory, cell.cell_id);
            try {
                auto index = std::make_unique<dsg::DynamicSegmentGraph>(
                    result.impl_->space.get(), data);
                ConfigureDsg(*index, metadata);
                if (dynamic_mode) {
                    index->setLoadSlackFraction(0.10);
                }
                index->load(path.string());
                ValidateDsgCellLabels(*index, runtime_cell.labels.begin(),
                                      runtime_cell.labels.end(), cell.cell_id,
                                      path);
                runtime_cell.dsg = std::move(index);
            } catch (const std::exception &exception) {
                throw std::runtime_error("failed to load " + path.string() +
                                         ": " + exception.what());
            }
        }
        result.impl_->cells.emplace(cell.cell_id, std::move(runtime_cell));
    }
    result.impl_->index_size_bytes = DirectorySize(
        result.impl_->directory, SizeScanPurpose::Final);
    return result;
}

void CellDSGIndex::prepareRemainingLabels(
    const std::vector<unsigned> &remaining_labels) {
    if (impl_->poisoned) {
        throw std::runtime_error(
            "Cell-DSG index is poisoned after failed DSG insertion");
    }
    if (!impl_->dynamic_mode) {
        throw std::runtime_error("remaining labels require dynamic load");
    }
    if (remaining_labels.size() !=
        impl_->metadata.point_count - impl_->indexed_label_count) {
        throw std::invalid_argument(
            "remaining labels do not cover the unindexed dataset");
    }
    std::vector<std::uint8_t> allowed(
        static_cast<std::size_t>(impl_->metadata.point_count), 0);
    for (const unsigned label : remaining_labels) {
        if (label >= impl_->metadata.point_count) {
            throw std::invalid_argument("remaining label is out of range");
        }
        if (impl_->indexed_bitmap[label] != 0) {
            throw std::invalid_argument(
                "remaining label is already indexed");
        }
        if (allowed[label] != 0) {
            throw std::invalid_argument("remaining label is duplicate");
        }
        allowed[label] = 1;
    }
    impl_->allowed_remaining_bitmap = std::move(allowed);
    impl_->prepared_remaining_count = remaining_labels.size();
}

CellDsgInsertResult CellDSGIndex::insert(
    const AttributeStore &attributes, unsigned label) {
    if (impl_->poisoned) {
        throw std::runtime_error(
            "Cell-DSG index is poisoned after failed DSG insertion");
    }
    if (!impl_->dynamic_mode) {
        throw std::runtime_error(
            "Cell-DSG index is not loaded for insertion");
    }
    if (&attributes != impl_->attributes) {
        throw std::invalid_argument(
            "insert ATTR does not match loaded ATTR");
    }
    if (label >= impl_->indexed_bitmap.size()) {
        throw std::out_of_range("insert label is out of range");
    }
    if (impl_->indexed_bitmap[label] != 0) {
        throw std::invalid_argument(
            "insert label is already indexed and not in remaining set");
    }
    if (impl_->allowed_remaining_bitmap.empty() ||
        impl_->allowed_remaining_bitmap[label] == 0) {
        throw std::invalid_argument(
            "insert label is not in remaining set");
    }

    CellDsgInsertResult result;
    bool clear_poison_after_commit = false;
    result.cell_id = impl_->partition->cellId(attributes, label);
    auto existing = impl_->cells.find(result.cell_id);
    if (existing == impl_->cells.end()) {
        Impl::RuntimeCell cell;
        cell.labels.push_back(static_cast<std::uint32_t>(label));
        impl_->cells.emplace(result.cell_id, std::move(cell));
        result.created_cell = true;
    } else {
        auto &cell = existing->second;
        auto updated_labels = cell.labels;
        updated_labels.insert(
            std::lower_bound(updated_labels.begin(), updated_labels.end(),
                             static_cast<std::uint32_t>(label)),
            static_cast<std::uint32_t>(label));

        if (cell.backend == CellBackend::Dsg) {
            if (cell.dsg == nullptr) {
                throw std::runtime_error("loaded DSG backend is missing");
            }
            impl_->poisoned = true;
#if defined(CELL_DSG_ENABLE_TEST_HOOKS)
            if (HasPublicationFault(
                    cell_dsg_test::kFailExistingDsgInsert)) {
                throw std::runtime_error(
                    "injected existing DSG insertion failure");
            }
#endif
            cell.dsg->insert(label);
            clear_poison_after_commit = true;
            cell.labels = std::move(updated_labels);
        } else if (updated_labels.size() >= impl_->metadata.min_cell_size) {
            auto dynamic = BuildDynamicDsg(
                updated_labels, impl_->metadata, impl_->space.get(),
                impl_->data);
            cell.dsg = std::move(dynamic);
            cell.labels = std::move(updated_labels);
            cell.backend = CellBackend::Dsg;
            ++impl_->brute_to_dsg_transition_count;
            result.brute_to_dsg_transition = true;
        } else {
            cell.labels = std::move(updated_labels);
        }
    }

    impl_->indexed_bitmap[label] = 1;
    impl_->allowed_remaining_bitmap[label] = 0;
    --impl_->prepared_remaining_count;
    ++impl_->indexed_label_count;
    if (clear_poison_after_commit) {
        impl_->poisoned = false;
    }
    return result;
}

CellDsgSearchResult CellDSGIndex::search(
    const AttributeStore &attributes, const float *query,
    const MultiAttributeBounds &bounds, std::size_t query_k,
    std::size_t candidate_pool_size, std::size_t search_ef) {
    if (impl_->poisoned) {
        throw std::runtime_error(
            "Cell-DSG index is poisoned after failed DSG insertion");
    }
    if (query == nullptr) {
        throw std::invalid_argument("query must not be null");
    }
    if (attributes.size() != impl_->metadata.point_count ||
        attributes.dim() != impl_->metadata.attr_dim ||
        bounds.size() != impl_->metadata.attr_dim) {
        throw std::invalid_argument(
            "attribute or bounds shape does not match index");
    }
    if (query_k == 0 || query_k > impl_->metadata.point_count) {
        throw std::invalid_argument("query_k is outside point_count");
    }
    if (candidate_pool_size < query_k) {
        throw std::invalid_argument(
            "candidate_pool_size must be at least query_k");
    }
    if (search_ef == 0) {
        throw std::invalid_argument("search_ef must be positive");
    }
    if (search_ef > std::numeric_limits<unsigned>::max()) {
        throw std::invalid_argument("search_ef cannot be represented");
    }
    for (const auto &bound : bounds) {
        if (bound.first > bound.second) {
            throw std::invalid_argument(
                "attribute bound lower endpoint exceeds upper endpoint");
        }
    }

    CellDsgSearchResult result;
    std::vector<std::uint64_t> touched;
    touched.reserve(impl_->cells.size());
    for (const auto &[cell_id, cell] : impl_->cells) {
        (void)cell;
        if (impl_->partition->intersects(cell_id, bounds)) {
            touched.push_back(cell_id);
        }
    }
    result.touched_cells = touched.size();
    if (touched.empty()) {
        impl_->results.clear();
        impl_->last_touched_cells = 0;
        impl_->last_candidate_count = 0;
        return result;
    }

    const auto per_cell_pool = ComputePerCellPool(
        candidate_pool_size, query_k, result.touched_cells);
    std::vector<std::uint32_t> candidates;
    for (const auto cell_id : touched) {
        auto &cell = impl_->cells.at(cell_id);
        const auto requested = std::min(
            per_cell_pool, cell.labels.size());
        if (cell.backend == CellBackend::Dsg) {
            if (cell.dsg == nullptr) {
                throw std::runtime_error("loaded DSG backend is missing");
            }
            auto &index = *cell.dsg;
            index.setQueryTopK(static_cast<unsigned>(requested));
            index.setSearchEf(static_cast<unsigned>(
                std::max(search_ef, requested)));
            index.rangeSearch(query, bounds[0]);
            candidates.insert(candidates.end(), index.returned_nns.begin(),
                              index.returned_nns.end());
            continue;
        }

        std::vector<std::pair<float, std::uint32_t>> ranked;
        ranked.reserve(cell.labels.size());
        for (const auto label : cell.labels) {
            const auto primary = attributes.get(label, 0);
            if (primary >= bounds[0].first && primary <= bounds[0].second) {
                ranked.emplace_back(SquaredL2(*impl_->data, label, query),
                                    label);
            }
        }
        std::sort(ranked.begin(), ranked.end());
        if (ranked.size() > requested) {
            ranked.resize(requested);
        }
        for (const auto &[distance, label] : ranked) {
            (void)distance;
            candidates.push_back(label);
        }
    }

    std::sort(candidates.begin(), candidates.end());
    candidates.erase(std::unique(candidates.begin(), candidates.end()),
                     candidates.end());
    result.candidate_count = candidates.size();

    std::vector<std::pair<float, int>> reranked;
    reranked.reserve(candidates.size());
    for (const auto label : candidates) {
        if (attributes.satisfies(label, bounds)) {
            reranked.emplace_back(SquaredL2(*impl_->data, label, query),
                                  static_cast<int>(label));
        }
    }
    std::sort(reranked.begin(), reranked.end());
    if (reranked.size() > query_k) {
        reranked.resize(query_k);
    }
    result.labels.reserve(reranked.size());
    for (const auto &[distance, label] : reranked) {
        (void)distance;
        result.labels.push_back(label);
    }
    result.returned_after_filter = result.labels.size();
    impl_->results = result.labels;
    impl_->last_touched_cells = result.touched_cells;
    impl_->last_candidate_count = result.candidate_count;
    return result;
}

CellDsgDiagnostics CellDSGIndex::diagnostics() const {
    CellDsgDiagnostics diagnostics;
    diagnostics.total_cells = impl_->metadata.total_cells;
    diagnostics.brute_to_dsg_transition_count =
        impl_->brute_to_dsg_transition_count;
    diagnostics.index_size_bytes = impl_->index_size_bytes;
    diagnostics.indexed_label_count = impl_->indexed_label_count;
    diagnostics.cell_occupancy.reserve(
        static_cast<std::size_t>(impl_->metadata.total_cells));
    std::vector<std::size_t> sizes;
    sizes.reserve(static_cast<std::size_t>(impl_->metadata.total_cells));
    for (std::uint64_t cell_id = 0U;
         cell_id < impl_->metadata.total_cells; ++cell_id) {
        const auto found = impl_->cells.find(cell_id);
        if (found == impl_->cells.end()) {
            diagnostics.cell_occupancy.push_back(
                {cell_id, 0U, "empty"});
            sizes.push_back(0U);
            continue;
        }
        const auto cell_size = found->second.labels.size();
        if (cell_size == 0U) {
            throw std::runtime_error("runtime Cell-DSG cell is empty");
        }
        ++diagnostics.non_empty_cells;
        const bool is_dsg = found->second.backend == CellBackend::Dsg;
        diagnostics.dsg_cells += is_dsg ? 1U : 0U;
        diagnostics.exact_list_cells += is_dsg ? 0U : 1U;
        diagnostics.cell_occupancy.push_back(
            {cell_id, cell_size, is_dsg ? "dsg" : "exact_list"});
        sizes.push_back(cell_size);
    }
    if (sizes.empty()) {
        throw std::runtime_error("Cell-DSG has no logical cells");
    }
    const auto summarized = SummarizeCounts(sizes);
    diagnostics.average_cell_size = summarized.mean;
    diagnostics.minimum_cell_size =
        *std::min_element(sizes.begin(), sizes.end());
    diagnostics.maximum_cell_size =
        *std::max_element(sizes.begin(), sizes.end());
    diagnostics.cell_size_p50 = summarized.p50;
    diagnostics.cell_size_p90 = summarized.p90;
    diagnostics.cell_size_p99 = summarized.p99;
    return diagnostics;
}

const CellDsgMetadata &CellDSGIndex::metadata() const noexcept {
    return impl_->metadata;
}

const std::vector<int> &CellDSGIndex::results() const noexcept {
    return impl_->results;
}

std::uint64_t CellDSGIndex::totalCells() const noexcept {
    return impl_->metadata.total_cells;
}

std::size_t CellDSGIndex::nonEmptyCells() const noexcept {
    return impl_->metadata.cells.size();
}

std::size_t CellDSGIndex::lastTouchedCells() const noexcept {
    return impl_->last_touched_cells;
}

std::size_t CellDSGIndex::lastCandidateCount() const noexcept {
    return impl_->last_candidate_count;
}

std::uintmax_t CellDSGIndex::indexSizeBytes() const noexcept {
    return impl_->index_size_bytes;
}

std::size_t CellDSGIndex::indexedLabelCount() const noexcept {
    return impl_->indexed_label_count;
}

std::size_t CellDSGIndex::preparedRemainingCount() const noexcept {
    return impl_->prepared_remaining_count;
}

std::size_t CellDSGIndex::bruteToDsgTransitionCount() const noexcept {
    return impl_->brute_to_dsg_transition_count;
}

bool CellDSGIndex::containsLabel(unsigned label) const noexcept {
    return label < impl_->indexed_bitmap.size() &&
           impl_->indexed_bitmap[label] != 0;
}

}  // namespace multi_attr
