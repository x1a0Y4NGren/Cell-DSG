#include "multi_attr/cell_dsg.h"
#include "multi_attr/cell_dsg_test_hooks.h"
#include "dsg.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

bool Near(double left, double right) {
    return std::fabs(left - right) <= 1e-12;
}

class TemporaryDirectory {
public:
    TemporaryDirectory() {
        const auto nonce = std::chrono::steady_clock::now()
                               .time_since_epoch()
                               .count();
        path_ = std::filesystem::temp_directory_path() /
                ("cell_dsg_test_" + std::to_string(nonce));
        std::filesystem::create_directories(path_);
    }

    ~TemporaryDirectory() {
        std::error_code ignored;
        std::filesystem::remove_all(path_, ignored);
    }

    const std::filesystem::path &path() const noexcept { return path_; }

private:
    std::filesystem::path path_;
};

void WriteUint32(std::ofstream &stream, std::uint32_t value) {
    const std::array<char, 4> bytes{
        static_cast<char>(value & 0xffU),
        static_cast<char>((value >> 8U) & 0xffU),
        static_cast<char>((value >> 16U) & 0xffU),
        static_cast<char>((value >> 24U) & 0xffU),
    };
    stream.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
}

void WriteUint64(std::ofstream &stream, std::uint64_t value) {
    for (std::uint32_t byte = 0; byte < 8; ++byte) {
        stream.put(static_cast<char>((value >> (byte * 8U)) & 0xffU));
    }
}

void WriteAttributes(const std::filesystem::path &path,
                     bool change_one_secondary = false) {
    constexpr std::size_t kPointCount = 24;
    constexpr std::uint32_t kAttrDim = 3;
    std::ofstream stream(path, std::ios::binary | std::ios::trunc);
    assert(stream);
    WriteUint32(stream, multi_attr::AttributeStore::kMagic);
    WriteUint32(stream, multi_attr::AttributeStore::kVersion);
    WriteUint64(stream, kPointCount);
    WriteUint32(stream, kAttrDim);
    for (std::size_t label = 0; label < kPointCount; ++label) {
        WriteUint32(stream, static_cast<std::uint32_t>(label));
        const std::uint32_t second = label < 16 ? 0U : 10U;
        std::uint32_t third = (label >= 10 && label < 16) ? 10U : 0U;
        if (change_one_secondary && label == 5) {
            third = 1U;
        }
        WriteUint32(stream, second);
        WriteUint32(stream, third);
    }
    assert(stream);
}

DataWrapper MakeData(std::size_t point_count = 24,
                     std::size_t dimension = 2) {
    DataWrapper data(0, 3, "cell_dsg_test", static_cast<int>(point_count));
    data.data_dim = dimension;
    data.nodes.resize(point_count, dimension);
    for (std::size_t label = 0; label < point_count; ++label) {
        for (std::size_t coordinate = 0; coordinate < dimension; ++coordinate) {
            data.nodes(label, coordinate) =
                coordinate == 0 ? static_cast<float>(label)
                                : static_cast<float>((label * 7U) % 11U) / 10.0F;
        }
    }
    return data;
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

std::vector<int> ExactTopK(const DataWrapper &data,
                           const multi_attr::AttributeStore &attributes,
                           const float *query,
                           const multi_attr::MultiAttributeBounds &bounds,
                           std::size_t query_k) {
    std::vector<std::pair<float, int>> ranked;
    for (std::size_t label = 0; label < data.nodes.size(); ++label) {
        if (attributes.satisfies(label, bounds)) {
            ranked.emplace_back(SquaredL2(data, label, query),
                                static_cast<int>(label));
        }
    }
    std::sort(ranked.begin(), ranked.end());
    if (ranked.size() > query_k) {
        ranked.resize(query_k);
    }
    std::vector<int> labels;
    labels.reserve(ranked.size());
    for (const auto &[distance, label] : ranked) {
        (void)distance;
        labels.push_back(label);
    }
    return labels;
}

struct FileSnapshot {
    std::vector<std::uint8_t> bytes;
    std::filesystem::file_time_type modified;

    bool operator==(const FileSnapshot &other) const {
        return bytes == other.bytes && modified == other.modified;
    }
};

using DirectorySnapshot = std::map<std::filesystem::path, FileSnapshot>;

DirectorySnapshot Snapshot(const std::filesystem::path &directory) {
    DirectorySnapshot snapshot;
    for (const auto &entry :
         std::filesystem::recursive_directory_iterator(directory)) {
        if (!entry.is_regular_file()) {
            continue;
        }
        std::ifstream stream(entry.path(), std::ios::binary);
        assert(stream);
        FileSnapshot file;
        file.bytes.assign(std::istreambuf_iterator<char>(stream),
                          std::istreambuf_iterator<char>());
        file.modified = entry.last_write_time();
        snapshot.emplace(std::filesystem::relative(entry.path(), directory),
                         std::move(file));
    }
    return snapshot;
}

template <typename Function>
void ExpectThrows(Function &&function, const std::string &needle = {}) {
    try {
        function();
    } catch (const std::exception &error) {
        if (!needle.empty() &&
            std::string(error.what()).find(needle) == std::string::npos) {
            std::cerr << "expected message containing '" << needle
                      << "', got '" << error.what() << "'\n";
            assert(false);
        }
        return;
    }
    assert(false && "expected exception");
}

std::filesystem::path FirstDsgFile(const std::filesystem::path &directory) {
    for (const auto &entry :
         std::filesystem::recursive_directory_iterator(directory)) {
        if (entry.is_regular_file() && entry.path().extension() == ".dsg") {
            return entry.path();
        }
    }
    throw std::runtime_error("test index has no DSG file");
}

void CopyDirectory(const std::filesystem::path &source,
                   const std::filesystem::path &destination);

std::vector<std::filesystem::path> DsgFiles(
    const std::filesystem::path &directory) {
    std::vector<std::filesystem::path> paths;
    for (const auto &entry : std::filesystem::directory_iterator(directory)) {
        if (entry.is_regular_file() && entry.path().extension() == ".dsg") {
            paths.push_back(entry.path());
        }
    }
    std::sort(paths.begin(), paths.end());
    return paths;
}

template <typename Value>
Value ReadAt(const std::filesystem::path &path, std::uintmax_t offset) {
    Value value{};
    std::ifstream stream(path, std::ios::binary);
    assert(stream);
    stream.seekg(static_cast<std::streamoff>(offset));
    stream.read(reinterpret_cast<char *>(&value), sizeof(value));
    assert(stream);
    return value;
}

template <typename Value>
void WriteAt(const std::filesystem::path &path, std::uintmax_t offset,
             Value value) {
    std::fstream stream(path,
                        std::ios::binary | std::ios::in | std::ios::out);
    assert(stream);
    stream.seekp(static_cast<std::streamoff>(offset));
    stream.write(reinterpret_cast<const char *>(&value), sizeof(value));
    assert(stream);
}

struct DsgFileLayout {
    std::uint64_t rows = 0;
    std::uint64_t edges = 0;
    std::uintmax_t labels = 28;
    std::uintmax_t degrees = 0;
    std::uintmax_t offsets = 0;
    std::uintmax_t edge_count = 0;
    std::array<std::uintmax_t, 5> edge_arrays{};
};

DsgFileLayout ParseDsgLayout(const std::filesystem::path &path) {
    constexpr std::uintmax_t serialized_degree_size =
        2U * sizeof(std::uint16_t);
    DsgFileLayout layout;
    layout.rows = ReadAt<std::uint64_t>(path, 20);
    layout.degrees = layout.labels + layout.rows * sizeof(std::uint32_t);
    layout.offsets = layout.degrees + layout.rows * serialized_degree_size;
    layout.edge_count =
        layout.offsets + (layout.rows + 1U) * sizeof(std::size_t);
    layout.edges = ReadAt<std::uint64_t>(path, layout.edge_count);
    layout.edge_arrays[0] = layout.edge_count + sizeof(std::uint64_t);
    for (std::size_t array = 1; array < layout.edge_arrays.size(); ++array) {
        layout.edge_arrays[array] =
            layout.edge_arrays[array - 1] +
            layout.edges * sizeof(std::uint32_t);
    }
    return layout;
}

template <typename Mutator>
void ExpectCorruptDsgRejected(
    const std::filesystem::path &source_index,
    const std::string &case_name,
    const DataWrapper &data,
    const multi_attr::AttributeStore &attributes,
    Mutator &&mutator,
    const std::string &message = {}) {
    const auto directory = source_index.parent_path() / case_name;
    CopyDirectory(source_index, directory);
    const auto path = FirstDsgFile(directory);
    mutator(path, ParseDsgLayout(path));
    ExpectThrows(
        [&] {
            (void)multi_attr::CellDSGIndex::load(
                &data, attributes, directory.string(), 2);
        },
        message);
}

void TestDsgLoadValidation(
    const std::filesystem::path &source_index,
    const DataWrapper &data,
    const multi_attr::AttributeStore &attributes) {
    const auto swapped = source_index.parent_path() / "swapped_cell_dsgs";
    CopyDirectory(source_index, swapped);
    const auto dsg_paths = DsgFiles(swapped);
    assert(dsg_paths.size() >= 2);
    const auto temporary = swapped / "swap.tmp";
    std::filesystem::rename(dsg_paths[0], temporary);
    std::filesystem::rename(dsg_paths[1], dsg_paths[0]);
    std::filesystem::rename(temporary, dsg_paths[1]);
    ExpectThrows(
        [&] {
            (void)multi_attr::CellDSGIndex::load(
                &data, attributes, swapped.string(), 2);
        },
        "cell");

    const auto reference_path = FirstDsgFile(source_index);
    const auto reference = ParseDsgLayout(reference_path);
    assert(reference.rows >= 2);
    assert(reference.edges > 0);

    std::vector<std::uintmax_t> truncation_points{
        reference.labels,
        reference.labels + reference.rows * sizeof(std::uint32_t) / 2U,
        reference.degrees + reference.rows * 2U,
        reference.offsets + (reference.rows + 1U) * sizeof(std::size_t) / 2U,
    };
    for (const auto array : reference.edge_arrays) {
        truncation_points.push_back(
            array + reference.edges * sizeof(std::uint32_t) / 2U);
    }
    for (std::size_t test = 0; test < truncation_points.size(); ++test) {
        ExpectCorruptDsgRejected(
            source_index, "truncated_dsg_" + std::to_string(test), data,
            attributes,
            [point = truncation_points[test]](const auto &path, const auto &) {
                std::filesystem::resize_file(path, point);
            },
            "load");
    }

    ExpectCorruptDsgRejected(
        source_index, "duplicate_row_label", data, attributes,
        [](const auto &path, const auto &layout) {
            WriteAt(path, layout.labels + sizeof(std::uint32_t),
                    ReadAt<std::uint32_t>(path, layout.labels));
        },
        "label");
    ExpectCorruptDsgRejected(
        source_index, "out_of_range_row_label", data, attributes,
        [&data](const auto &path, const auto &layout) {
            WriteAt(path, layout.labels,
                    static_cast<std::uint32_t>(data.data_size));
        },
        "label");
    ExpectCorruptDsgRejected(
        source_index, "degree_capacity_mismatch", data, attributes,
        [](const auto &path, const auto &layout) {
            const auto first = ReadAt<std::size_t>(path, layout.offsets);
            const auto second = ReadAt<std::size_t>(
                path, layout.offsets + sizeof(std::size_t));
            assert(second >= first);
            const auto invalid = static_cast<std::uint16_t>(second - first + 1U);
            WriteAt(path, layout.degrees, invalid);
        },
        "degree");
    ExpectCorruptDsgRejected(
        source_index, "intermediate_offset_mismatch", data, attributes,
        [](const auto &path, const auto &layout) {
            const auto offset = ReadAt<std::size_t>(
                path, layout.offsets + sizeof(std::size_t));
            WriteAt(path, layout.offsets + sizeof(std::size_t), offset + 1U);
        },
        "offset");
    ExpectCorruptDsgRejected(
        source_index, "invalid_neighbor", data, attributes,
        [&data](const auto &path, const auto &layout) {
            WriteAt(path, layout.edge_arrays[0],
                    static_cast<std::uint32_t>(data.data_size));
        },
        "neighbor");
    ExpectCorruptDsgRejected(
        source_index, "invalid_edge_range", data, attributes,
        [](const auto &path, const auto &layout) {
            WriteAt(path, layout.edge_arrays[1], std::uint32_t{2});
            WriteAt(path, layout.edge_arrays[2], std::uint32_t{1});
        },
        "range");
    ExpectCorruptDsgRejected(
        source_index, "trailing_dsg_bytes", data, attributes,
        [](const auto &path, const auto &) {
            std::ofstream stream(path, std::ios::binary | std::ios::app);
            stream.put('x');
            assert(stream);
        },
        "trailing");
}

void CopyDirectory(const std::filesystem::path &source,
                   const std::filesystem::path &destination) {
    std::filesystem::copy(
        source, destination,
        std::filesystem::copy_options::recursive |
            std::filesystem::copy_options::overwrite_existing);
}

class PublicationFaultGuard {
public:
    explicit PublicationFaultGuard(std::uint32_t faults) {
        multi_attr::cell_dsg_test::SetPublicationFaults(faults);
    }
    ~PublicationFaultGuard() {
        multi_attr::cell_dsg_test::SetPublicationFaults(
            multi_attr::cell_dsg_test::kNoPublicationFault);
    }

    PublicationFaultGuard(const PublicationFaultGuard &) = delete;
    PublicationFaultGuard &operator=(const PublicationFaultGuard &) = delete;
};

void WriteSentinel(const std::filesystem::path &directory) {
    std::ofstream stream(directory / "prior-index-sentinel.txt",
                         std::ios::binary | std::ios::trunc);
    assert(stream);
    stream << "prior index";
    assert(stream);
}

std::vector<std::filesystem::path> FindSiblingDirectories(
    const std::filesystem::path &index_directory,
    const std::string &kind) {
    const auto prefix = index_directory.filename().string() + "." + kind + ".";
    std::vector<std::filesystem::path> found;
    for (const auto &entry :
         std::filesystem::directory_iterator(index_directory.parent_path())) {
        if (entry.is_directory() &&
            entry.path().filename().string().rfind(prefix, 0) == 0) {
            found.push_back(entry.path());
        }
    }
    std::sort(found.begin(), found.end());
    return found;
}

void TestTransactionalPublication(
    const std::filesystem::path &source_index,
    const DataWrapper &data,
    const multi_attr::AttributeStore &attributes,
    const multi_attr::CellDsgBuildOptions &options) {
    const auto successful = source_index.parent_path() / "replace_success";
    CopyDirectory(source_index, successful);
    WriteSentinel(successful);
    const auto replacement_stats = multi_attr::CellDSGIndex::buildAndSave(
        data, attributes, successful.string(), options);
    assert(replacement_stats.index_size_bytes > 0);
    assert(!std::filesystem::exists(successful / "prior-index-sentinel.txt"));
    (void)multi_attr::CellDSGIndex::load(
        &data, attributes, successful.string(), options.segments_per_attr);

    const auto install_failure =
        source_index.parent_path() / "replace_install_failure";
    CopyDirectory(source_index, install_failure);
    WriteSentinel(install_failure);
    const auto install_snapshot = Snapshot(install_failure);
    {
        PublicationFaultGuard guard(
            multi_attr::cell_dsg_test::kFailStagingInstall);
        ExpectThrows(
            [&] {
                (void)multi_attr::CellDSGIndex::buildAndSave(
                    data, attributes, install_failure.string(), options);
            },
            "publish");
    }
    assert(Snapshot(install_failure) == install_snapshot);
    assert(FindSiblingDirectories(install_failure, "backup").empty());
    assert(FindSiblingDirectories(install_failure, "tmp").empty());

    const auto restore_failure =
        source_index.parent_path() / "replace_restore_failure";
    CopyDirectory(source_index, restore_failure);
    WriteSentinel(restore_failure);
    const auto restore_snapshot = Snapshot(restore_failure);
    {
        PublicationFaultGuard guard(
            multi_attr::cell_dsg_test::kFailStagingInstall |
            multi_attr::cell_dsg_test::kFailBackupRestore);
        ExpectThrows(
            [&] {
                (void)multi_attr::CellDSGIndex::buildAndSave(
                    data, attributes, restore_failure.string(), options);
            },
            "restore");
    }
    assert(!std::filesystem::exists(restore_failure));
    const auto preserved_backups =
        FindSiblingDirectories(restore_failure, "backup");
    assert(preserved_backups.size() == 1);
    assert(Snapshot(preserved_backups.front()) == restore_snapshot);
    assert(FindSiblingDirectories(restore_failure, "tmp").empty());

    const auto no_final_scan =
        source_index.parent_path() / "replace_without_final_scan";
    CopyDirectory(source_index, no_final_scan);
    WriteSentinel(no_final_scan);
    {
        PublicationFaultGuard guard(
            multi_attr::cell_dsg_test::kFailFinalSizeScan);
        const auto stats = multi_attr::CellDSGIndex::buildAndSave(
            data, attributes, no_final_scan.string(), options);
        assert(stats.index_size_bytes > 0);
    }
    assert(!std::filesystem::exists(
        no_final_scan / "prior-index-sentinel.txt"));

    const auto backup_removal_warning =
        source_index.parent_path() / "replace_backup_removal_warning";
    CopyDirectory(source_index, backup_removal_warning);
    WriteSentinel(backup_removal_warning);
    std::ostringstream warnings;
    auto *const original_stderr = std::cerr.rdbuf(warnings.rdbuf());
    {
        PublicationFaultGuard guard(
            multi_attr::cell_dsg_test::kFailBackupRemoval);
        const auto stats = multi_attr::CellDSGIndex::buildAndSave(
            data, attributes, backup_removal_warning.string(), options);
        assert(stats.index_size_bytes > 0);
    }
    std::cerr.rdbuf(original_stderr);
    assert(warnings.str().find("recoverable backup path") != std::string::npos);
    const auto retained_backups =
        FindSiblingDirectories(backup_removal_warning, "backup");
    assert(retained_backups.size() == 1);
    (void)multi_attr::CellDSGIndex::load(
        &data, attributes, backup_removal_warning.string(),
        options.segments_per_attr);
    std::filesystem::remove_all(retained_backups.front());

    const auto staging_collision =
        source_index.parent_path() / "replace_staging_collision";
    CopyDirectory(source_index, staging_collision);
    const auto collision_snapshot = Snapshot(staging_collision);
    {
        PublicationFaultGuard guard(
            multi_attr::cell_dsg_test::kStagingPathCollision);
        ExpectThrows(
            [&] {
                (void)multi_attr::CellDSGIndex::buildAndSave(
                    data, attributes, staging_collision.string(), options);
            },
            "staging index directory already exists");
    }
    assert(Snapshot(staging_collision) == collision_snapshot);
}

void TestDynamicLabelOrderRoundTrip(
    const std::filesystem::path &directory) {
    auto data = MakeData(8, 2);
    hnswlib::L2Space space(data.nodes.dim());
    const auto seed_path = directory / "dynamic_seed.dsg";
    const auto inserted_path = directory / "dynamic_unsorted.dsg";

    dsg::DynamicSegmentGraph seed(&space, &data);
    seed.M = 4;
    seed.ef_construction = 8;
    seed.ef_max = 8;
    seed.build({0, 2, 4, 6});
    seed.save(seed_path.string());

    dsg::DynamicSegmentGraph dynamic(&space, &data);
    dynamic.M = 4;
    dynamic.ef_construction = 8;
    dynamic.ef_max = 8;
    dynamic.setLoadSlackFraction(4.0);
    dynamic.load(seed_path.string());
    const std::vector<unsigned> insertion_order{7, 1, 5, 3};
    for (const auto label : insertion_order) {
        dynamic.insert(label);
    }
    const std::vector<unsigned> expected_labels{0, 2, 4, 6, 7, 1, 5, 3};
    assert(dynamic.indexedLabels() == expected_labels);
    assert(!std::is_sorted(expected_labels.begin(), expected_labels.end()));
    dynamic.save(inserted_path.string());

    dsg::DynamicSegmentGraph restored(&space, &data);
    restored.load(inserted_path.string());
    assert(restored.indexedLabels() == expected_labels);
    restored.setQueryTopK(2);
    restored.setSearchEf(8);
    restored.rangeSearch(data.nodes[7], {0, 7});
    for (const auto label : restored.returned_nns) {
        assert(label < static_cast<unsigned>(data.data_size));
    }
}

}  // namespace

int main() {
    TemporaryDirectory temporary;
    TestDynamicLabelOrderRoundTrip(temporary.path());
    const auto attribute_path = temporary.path() / "attributes.bin";
    const auto changed_attribute_path =
        temporary.path() / "changed_attributes.bin";
    const auto index_directory = temporary.path() / "cell_index";
    WriteAttributes(attribute_path);
    WriteAttributes(changed_attribute_path, true);

    auto data = MakeData();
    const auto attributes =
        multi_attr::AttributeStore::load(attribute_path.string());
    const auto changed_attributes =
        multi_attr::AttributeStore::load(changed_attribute_path.string());

    const multi_attr::CellDsgBuildOptions build_options{
        2, 8, 4, 16, 16, 1.0F, 2025};
    const auto stats = multi_attr::CellDSGIndex::buildAndSave(
        data, attributes, index_directory.string(), build_options);
    const auto full_metadata = multi_attr::CellDsgMetadata::load(
        (index_directory / "meta.bin").string());
    assert(full_metadata.indexed_label_count == full_metadata.point_count);
    assert(stats.total_cells == 4);
    assert(stats.non_empty_cells == 3);
    assert(stats.dsg_cells == 2);
    assert(stats.brute_cells == 1);
    assert(stats.minimum_cell_size == 6);
    assert(stats.maximum_cell_size == 10);
    assert(stats.index_size_bytes > 0);

    const auto original_snapshot = Snapshot(index_directory);
    assert(!original_snapshot.empty());

    auto index = multi_attr::CellDSGIndex::load(
        &data, attributes, index_directory.string(), 2);
    assert(index.totalCells() == 4);
    assert(index.nonEmptyCells() == 3);
    assert(index.indexSizeBytes() == stats.index_size_bytes);
    const auto diagnostics = index.diagnostics();
    assert(diagnostics.total_cells == 4U);
    assert(diagnostics.non_empty_cells == 3U);
    assert(diagnostics.dsg_cells == 2U);
    assert(diagnostics.exact_list_cells == 1U);
    assert(diagnostics.indexed_label_count == 24U);
    assert(diagnostics.brute_to_dsg_transition_count == 0U);
    assert(Near(diagnostics.average_cell_size, 6.0));
    assert(diagnostics.minimum_cell_size == 0U);
    assert(diagnostics.maximum_cell_size == 10U);
    assert(Near(diagnostics.cell_size_p50, 7.0));
    assert(Near(diagnostics.cell_size_p90, 9.4));
    assert(Near(diagnostics.cell_size_p99, 9.94));
    assert(diagnostics.cell_occupancy.size() == 4U);
    assert(diagnostics.cell_occupancy[0].cell_id == 0U);
    assert(diagnostics.cell_occupancy[0].cell_size == 10U);
    assert(diagnostics.cell_occupancy[0].representation == "dsg");
    assert(diagnostics.cell_occupancy[1].cell_size == 6U);
    assert(diagnostics.cell_occupancy[1].representation == "exact_list");
    assert(diagnostics.cell_occupancy[2].cell_size == 8U);
    assert(diagnostics.cell_occupancy[2].representation == "dsg");
    assert(diagnostics.cell_occupancy[3].cell_size == 0U);
    assert(diagnostics.cell_occupancy[3].representation == "empty");

    const auto dynamic_directory = temporary.path() / "dynamic_diagnostics";
    std::vector<unsigned> dynamic_initial;
    for (unsigned label = 0U; label <= 6U; ++label) dynamic_initial.push_back(label);
    for (unsigned label = 10U; label < 24U; ++label) dynamic_initial.push_back(label);
    (void)multi_attr::CellDSGIndex::buildSubsetAndSave(
        data, attributes, dynamic_directory.string(), build_options,
        dynamic_initial);
    auto dynamic = multi_attr::CellDSGIndex::loadDynamic(
        &data, attributes, dynamic_directory.string(), 2U);
    dynamic.prepareRemainingLabels({7U, 8U, 9U});
    const auto before_transition = dynamic.diagnostics();
    assert(before_transition.dsg_cells == 1U);
    assert(before_transition.exact_list_cells == 2U);
    assert(before_transition.brute_to_dsg_transition_count == 0U);
    const auto inserted = dynamic.insert(attributes, 7U);
    assert(inserted.brute_to_dsg_transition);
    const auto after_transition = dynamic.diagnostics();
    assert(after_transition.dsg_cells == 2U);
    assert(after_transition.exact_list_cells == 1U);
    assert(after_transition.indexed_label_count == 22U);
    assert(after_transition.brute_to_dsg_transition_count == 1U);
    std::size_t occupied = 0U;
    for (const auto &cell : after_transition.cell_occupancy) {
        occupied += cell.cell_size;
    }
    assert(occupied == after_transition.indexed_label_count);

    TestDsgLoadValidation(index_directory, data, attributes);

    const float brute_query[2]{12.4F, 0.3F};
    const multi_attr::MultiAttributeBounds brute_bounds{
        {0, 23}, {0, 4}, {5, 10}};
    const auto brute_expected =
        ExactTopK(data, attributes, brute_query, brute_bounds, 3);
    const auto brute_result = index.search(
        attributes, brute_query, brute_bounds, 3, 8, 8);
    assert(brute_result.labels == brute_expected);
    assert(brute_result.touched_cells == 1);
    assert(brute_result.candidate_count == 6);
    assert(brute_result.returned_after_filter == brute_result.labels.size());
    assert(index.results() == brute_result.labels);
    assert(index.lastTouchedCells() == brute_result.touched_cells);
    assert(index.lastCandidateCount() == brute_result.candidate_count);

    const float high_dsg_query[2]{19.2F, 0.4F};
    const multi_attr::MultiAttributeBounds high_dsg_bounds{
        {0, 23}, {5, 10}, {0, 4}};
    const auto high_dsg_result = index.search(
        attributes, high_dsg_query, high_dsg_bounds, 3, 8, 8);
    assert(high_dsg_result.touched_cells == 1);
    assert(high_dsg_result.candidate_count > 1);
    for (const int label : high_dsg_result.labels) {
        assert(label >= 0);
        assert(attributes.satisfies(static_cast<std::size_t>(label),
                                    high_dsg_bounds));
    }

    const float broad_query[2]{12.0F, 0.2F};
    const multi_attr::MultiAttributeBounds broad_bounds{
        {0, 23}, {0, 10}, {0, 10}};
    const auto broad_result = index.search(
        attributes, broad_query, broad_bounds, 3, 8, 8);
    assert(broad_result.touched_cells == 3);
    assert(broad_result.candidate_count <=
           broad_result.touched_cells * multi_attr::ComputePerCellPool(
                                             8, 3,
                                             broad_result.touched_cells));
    assert(broad_result.returned_after_filter == broad_result.labels.size());
    for (const int label : broad_result.labels) {
        assert(label >= 0);
        assert(attributes.satisfies(static_cast<std::size_t>(label),
                                    broad_bounds));
    }

    auto reloaded = multi_attr::CellDSGIndex::load(
        &data, attributes, index_directory.string(), 2);
    const auto repeated_result = reloaded.search(
        attributes, broad_query, broad_bounds, 3, 8, 8);
    assert(repeated_result.labels == broad_result.labels);
    assert(Snapshot(index_directory) == original_snapshot);

    ExpectThrows(
        [&] {
            (void)reloaded.search(attributes, broad_query, broad_bounds,
                                  3, 2, 8);
        },
        "candidate_pool_size");
    ExpectThrows(
        [&] {
            (void)reloaded.search(attributes, broad_query, broad_bounds,
                                  3, 8, 0);
        },
        "search_ef");
    auto reversed_bounds = broad_bounds;
    reversed_bounds[1] = {10, 0};
    ExpectThrows(
        [&] {
            (void)reloaded.search(attributes, broad_query, reversed_bounds,
                                  3, 8, 8);
        },
        "bound");

    ExpectThrows(
        [&] {
            (void)multi_attr::CellDSGIndex::load(
                &data, attributes, index_directory.string(), 4);
        },
        "segments_per_attr");
    auto wrong_count_data = MakeData(23, 2);
    ExpectThrows([&] {
        (void)multi_attr::CellDSGIndex::load(
            &wrong_count_data, attributes, index_directory.string(), 2);
    });
    auto wrong_dim_data = MakeData(24, 3);
    ExpectThrows([&] {
        (void)multi_attr::CellDSGIndex::load(
            &wrong_dim_data, attributes, index_directory.string(), 2);
    });
    ExpectThrows(
        [&] {
            (void)multi_attr::CellDSGIndex::load(
                &data, changed_attributes, index_directory.string(), 2);
        },
        "fingerprint");

    const auto missing_directory = temporary.path() / "missing_dsg";
    CopyDirectory(index_directory, missing_directory);
    std::filesystem::remove(FirstDsgFile(missing_directory));
    ExpectThrows([&] {
        (void)multi_attr::CellDSGIndex::load(
            &data, attributes, missing_directory.string(), 2);
    });

    const auto corrupt_directory = temporary.path() / "corrupt_dsg";
    CopyDirectory(index_directory, corrupt_directory);
    const auto corrupt_path = FirstDsgFile(corrupt_directory);
    {
        std::fstream stream(corrupt_path,
                            std::ios::binary | std::ios::in | std::ios::out);
        assert(stream);
        stream.put('\0');
        assert(stream);
    }
    ExpectThrows([&] {
        (void)multi_attr::CellDSGIndex::load(
            &data, attributes, corrupt_directory.string(), 2);
    });

    TestTransactionalPublication(index_directory, data, attributes,
                                 build_options);

    assert(Snapshot(index_directory) == original_snapshot);
    std::cout << "Cell-DSG core tests passed\n";
    return 0;
}
