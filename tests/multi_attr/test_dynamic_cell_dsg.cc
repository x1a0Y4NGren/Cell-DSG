#include "multi_attr/cell_dsg.h"
#include "multi_attr/cell_partition_layout.h"
#include "multi_attr/remaining_labels.h"
#include "cell_dsg_test_hooks.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void WriteUint32(std::ofstream& stream, std::uint32_t value) {
    const std::array<char, 4> bytes{
        static_cast<char>(value & 0xffU),
        static_cast<char>((value >> 8U) & 0xffU),
        static_cast<char>((value >> 16U) & 0xffU),
        static_cast<char>((value >> 24U) & 0xffU),
    };
    stream.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
}

void WriteUint64(std::ofstream& stream, std::uint64_t value) {
    for (std::uint32_t byte = 0; byte < 8; ++byte) {
        stream.put(static_cast<char>((value >> (byte * 8U)) & 0xffU));
    }
}

void WriteAttributes(
    const std::filesystem::path& path,
    const std::array<std::uint32_t, 8>& secondary =
        std::array<std::uint32_t, 8>{10, 15, 11, 0, 12, 14, 13, 30}) {
    std::ofstream stream(path, std::ios::binary | std::ios::trunc);
    assert(stream);
    WriteUint32(stream, multi_attr::AttributeStore::kMagic);
    WriteUint32(stream, multi_attr::AttributeStore::kVersion);
    WriteUint64(stream, secondary.size());
    WriteUint32(stream, 2);
    for (std::size_t label = 0; label < secondary.size(); ++label) {
        WriteUint32(stream, static_cast<std::uint32_t>(label));
        WriteUint32(stream, secondary[label]);
    }
    assert(stream);
}

void WriteThreeDimensionalAttributes(
    const std::filesystem::path& path,
    const std::vector<std::array<std::uint32_t, 2>>& secondary) {
    std::ofstream stream(path, std::ios::binary | std::ios::trunc);
    assert(stream);
    WriteUint32(stream, multi_attr::AttributeStore::kMagic);
    WriteUint32(stream, multi_attr::AttributeStore::kVersion);
    WriteUint64(stream, secondary.size());
    WriteUint32(stream, 3);
    for (std::size_t label = 0; label < secondary.size(); ++label) {
        WriteUint32(stream, static_cast<std::uint32_t>(label));
        WriteUint32(stream, secondary[label][0]);
        WriteUint32(stream, secondary[label][1]);
    }
    assert(stream);
}

DataWrapper MakeData() {
    DataWrapper data(0, 3, "dynamic_cell_dsg_test", 8);
    data.data_dim = 2;
    data.nodes.resize(8, 2);
    for (std::size_t label = 0; label < data.nodes.size(); ++label) {
        data.nodes(label, 0) = static_cast<float>(label);
        data.nodes(label, 1) = static_cast<float>((label * 3U) % 5U);
    }
    return data;
}

DataWrapper MakeData(std::size_t point_count, const std::string& name) {
    DataWrapper data(0, 3, name, static_cast<int>(point_count));
    data.data_dim = 2;
    data.nodes.resize(point_count, 2);
    for (std::size_t label = 0; label < data.nodes.size(); ++label) {
        data.nodes(label, 0) = static_cast<float>(label);
        data.nodes(label, 1) = static_cast<float>((label * 3U) % 5U);
    }
    return data;
}

std::set<std::filesystem::path> TransitionTemporaryEntries() {
    std::set<std::filesystem::path> result;
    const auto directory = std::filesystem::temp_directory_path();
    for (const auto& entry : std::filesystem::directory_iterator(directory)) {
        const auto filename = entry.path().filename().string();
        if (filename.rfind("cell-dsg-transition-", 0) == 0) {
            result.insert(entry.path());
        }
    }
    return result;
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

    PublicationFaultGuard(const PublicationFaultGuard&) = delete;
    PublicationFaultGuard& operator=(const PublicationFaultGuard&) = delete;
};

template <typename Function>
void ExpectThrows(Function&& function, const std::string& expected = {}) {
    bool rejected = false;
    try {
        function();
    } catch (const std::exception& exception) {
        rejected = true;
        assert(expected.empty() ||
               std::string(exception.what()).find(expected) !=
                   std::string::npos);
    }
    assert(rejected);
}

}  // namespace

int main() {
    const auto root = std::filesystem::temp_directory_path() /
                      "phase4-remaining-label-test";
    std::filesystem::remove_all(root);
    std::filesystem::create_directories(root);
    const auto path = root / "remaining.bin";
    const std::vector<unsigned> expected{1, 4, 7, 9};
    multi_attr::SaveRemainingLabels(path.string(), expected);
    assert(multi_attr::LoadRemainingLabels(path.string()) == expected);

    {
        std::ofstream output(path, std::ios::binary | std::ios::app);
        output.put('\0');
    }
    bool rejected = false;
    try {
        (void)multi_attr::LoadRemainingLabels(path.string());
    } catch (const std::exception&) {
        rejected = true;
    }
    assert(rejected);

    const std::filesystem::path full_device{"/dev/full"};
    if (std::filesystem::exists(full_device)) {
        bool late_write_rejected = false;
        try {
            multi_attr::SaveRemainingLabels(full_device.string(), {});
        } catch (const std::exception&) {
            late_write_rejected = true;
        }
        assert(late_write_rejected);
    }

    const auto attribute_path = root / "attributes.bin";
    const auto index_dir = root / "cell_index";
    WriteAttributes(attribute_path);
    auto data = MakeData();
    const auto attributes =
        multi_attr::AttributeStore::load(attribute_path.string());
    const multi_attr::CellDsgBuildOptions options{
        2, 2, 2, 8, 8, 1.0F, 2025};
    const std::vector<unsigned> initial{0, 2, 4, 6};
    const auto stats = multi_attr::CellDSGIndex::buildSubsetAndSave(
        data, attributes, index_dir.string(), options, initial);
    const auto metadata = multi_attr::CellDsgMetadata::load(
        (index_dir / "meta.bin").string());
    assert(metadata.point_count == 8);
    assert(metadata.indexed_label_count == initial.size());
    assert(stats.non_empty_cells == metadata.cells.size());
    auto persisted = multi_attr::LoadCellLabels(
        (index_dir / "cell_labels.bin").string(), initial.size());
    std::sort(persisted.begin(), persisted.end());
    assert(persisted ==
           std::vector<std::uint32_t>(initial.begin(), initial.end()));
    const auto full_layout =
        multi_attr::CellPartitionLayout::build(attributes, 2);
    assert(metadata.dimensions.size() == full_layout.dimensions().size());
    for (std::size_t dim = 0; dim < metadata.dimensions.size(); ++dim) {
        assert(metadata.dimensions[dim].minimum ==
               full_layout.dimensions()[dim].minimum);
        assert(metadata.dimensions[dim].maximum ==
               full_layout.dimensions()[dim].maximum);
        assert(metadata.dimensions[dim].buckets ==
               full_layout.dimensions()[dim].buckets);
    }

    auto static_index = multi_attr::CellDSGIndex::load(
        &data, attributes, index_dir.string(), 2);
    auto dynamic = multi_attr::CellDSGIndex::loadDynamic(
        &data, attributes, index_dir.string(), 2);
    assert(static_index.indexedLabelCount() == initial.size());
    assert(dynamic.indexedLabelCount() == initial.size());
    for (const unsigned label : initial) {
        assert(static_index.containsLabel(label));
        assert(dynamic.containsLabel(label));
    }
    assert(!dynamic.containsLabel(1));
    assert(!dynamic.containsLabel(8));

    const multi_attr::MultiAttributeBounds query_bounds{
        {0, 7}, {0, 30}};
    const auto static_result = static_index.search(
        attributes, data.nodes[4], query_bounds, 2, 4, 8);
    const auto dynamic_result = dynamic.search(
        attributes, data.nodes[4], query_bounds, 2, 4, 8);
    assert(dynamic_result.labels == static_result.labels);
    assert(dynamic_result.touched_cells == static_result.touched_cells);
    assert(dynamic_result.candidate_count == static_result.candidate_count);
    assert(dynamic_result.returned_after_filter ==
           static_result.returned_after_filter);

    const std::vector<unsigned> remaining{1, 3, 5, 7};
    dynamic.prepareRemainingLabels(remaining);
    assert(dynamic.preparedRemainingCount() == remaining.size());

    ExpectThrows(
        [&] { dynamic.prepareRemainingLabels({1, 1, 3, 5}); },
        "duplicate");
    ExpectThrows(
        [&] { dynamic.prepareRemainingLabels({0, 3, 5, 7}); },
        "already indexed");
    ExpectThrows(
        [&] { dynamic.prepareRemainingLabels({1, 3, 5}); }, "cover");
    ExpectThrows(
        [&] { dynamic.prepareRemainingLabels({1, 3, 5, 8}); }, "range");
    assert(dynamic.preparedRemainingCount() == remaining.size());
    ExpectThrows(
        [&] { static_index.prepareRemainingLabels(remaining); }, "dynamic");

    ExpectThrows([&] {
        (void)multi_attr::CellDSGIndex::buildSubsetAndSave(
            data, attributes, index_dir.string(), options, {2, 0});
    });
    ExpectThrows([&] {
        (void)multi_attr::CellDSGIndex::buildSubsetAndSave(
            data, attributes, index_dir.string(), options, {0, 0});
    });
    ExpectThrows([&] {
        (void)multi_attr::CellDSGIndex::buildSubsetAndSave(
            data, attributes, index_dir.string(), options, {});
    });
    ExpectThrows([&] {
        (void)multi_attr::CellDSGIndex::buildSubsetAndSave(
            data, attributes, index_dir.string(), options, {0, 8});
    });

    const auto outside_attribute_path = root / "outside-attributes.bin";
    auto outside_secondary =
        std::array<std::uint32_t, 8>{10, 15, 11, 0, 12, 14, 13, 30};
    outside_secondary[1] = 31;
    WriteAttributes(outside_attribute_path, outside_secondary);
    const auto outside_attributes =
        multi_attr::AttributeStore::load(outside_attribute_path.string());
    auto outside_metadata = metadata;
    outside_metadata.attr_fingerprint =
        multi_attr::ComputeAttributeFingerprint(outside_attributes);
    outside_metadata.save((index_dir / "meta.bin").string());
    ExpectThrows(
        [&] {
            (void)multi_attr::CellDSGIndex::loadDynamic(
                &data, outside_attributes, index_dir.string(), 2);
        },
        "persisted fixed partition");

    const auto insertion_attribute_path = root / "insertion-attributes.bin";
    const auto insertion_index_dir = root / "insertion-cell-index";
    const std::vector<std::array<std::uint32_t, 2>> insertion_secondary{
        {10, 10}, {10, 10}, {10, 10}, {10, 90}, {10, 90}, {10, 90},
        {90, 10}, {90, 10}, {90, 10}, {90, 90}, {10, 10}};
    WriteThreeDimensionalAttributes(insertion_attribute_path,
                                    insertion_secondary);
    auto insertion_data = MakeData(11, "dynamic_cell_dsg_insert_test");
    const auto insertion_attributes = multi_attr::AttributeStore::load(
        insertion_attribute_path.string());
    const multi_attr::CellDsgBuildOptions insertion_options{
        2, 3, 2, 8, 8, 1.0F, 2025};
    const std::vector<unsigned> insertion_initial{0, 1, 3, 4, 5, 6};
    const std::vector<unsigned> insertion_remaining{2, 7, 8, 9, 10};
    (void)multi_attr::CellDSGIndex::buildSubsetAndSave(
        insertion_data, insertion_attributes, insertion_index_dir.string(),
        insertion_options, insertion_initial);
    auto insertion_static = multi_attr::CellDSGIndex::load(
        &insertion_data, insertion_attributes, insertion_index_dir.string(), 2);
    auto insertion_dynamic = multi_attr::CellDSGIndex::loadDynamic(
        &insertion_data, insertion_attributes, insertion_index_dir.string(), 2);
    insertion_dynamic.prepareRemainingLabels(insertion_remaining);
    const auto insertion_layout =
        multi_attr::CellPartitionLayout::build(insertion_attributes, 2);

    auto poisoned_dynamic = multi_attr::CellDSGIndex::loadDynamic(
        &insertion_data, insertion_attributes, insertion_index_dir.string(), 2);
    poisoned_dynamic.prepareRemainingLabels(insertion_remaining);
    assert(poisoned_dynamic.insert(insertion_attributes, 2)
               .brute_to_dsg_transition);
    {
        PublicationFaultGuard guard(
            multi_attr::cell_dsg_test::kFailExistingDsgInsert);
        ExpectThrows(
            [&] { poisoned_dynamic.insert(insertion_attributes, 10); },
            "injected existing DSG insertion failure");
    }
    assert(!poisoned_dynamic.containsLabel(10));
    assert(poisoned_dynamic.indexedLabelCount() ==
           insertion_initial.size() + 1);
    assert(poisoned_dynamic.preparedRemainingCount() ==
           insertion_remaining.size() - 1);
    ExpectThrows(
        [&] { poisoned_dynamic.insert(insertion_attributes, 7); },
        "poisoned");
    ExpectThrows(
        [&] { poisoned_dynamic.prepareRemainingLabels({7, 8, 9, 10}); },
        "poisoned");
    const multi_attr::MultiAttributeBounds broad_bounds{
        {0, 10}, {10, 90}, {10, 90}};
    ExpectThrows(
        [&] {
            (void)poisoned_dynamic.search(
                insertion_attributes, insertion_data.nodes[5], broad_bounds,
                1, 1, 8);
        },
        "poisoned");

    auto collision_dynamic = multi_attr::CellDSGIndex::loadDynamic(
        &insertion_data, insertion_attributes, insertion_index_dir.string(), 2);
    collision_dynamic.prepareRemainingLabels(insertion_remaining);
    (void)collision_dynamic.insert(insertion_attributes, 7);
    const auto transition_entries_before = TransitionTemporaryEntries();
    {
        PublicationFaultGuard guard(
            multi_attr::cell_dsg_test::kTransitionWorkspaceCollision);
        ExpectThrows(
            [&] { collision_dynamic.insert(insertion_attributes, 8); },
            "acquire unique transition workspace");
    }
    assert(!collision_dynamic.containsLabel(8));
    assert(collision_dynamic.bruteToDsgTransitionCount() == 0);
    assert(TransitionTemporaryEntries() == transition_entries_before);
    assert(collision_dynamic.insert(insertion_attributes, 8)
               .brute_to_dsg_transition);
    assert(TransitionTemporaryEntries() == transition_entries_before);

    auto cleanup_dynamic = multi_attr::CellDSGIndex::loadDynamic(
        &insertion_data, insertion_attributes, insertion_index_dir.string(), 2);
    cleanup_dynamic.prepareRemainingLabels(insertion_remaining);
    (void)cleanup_dynamic.insert(insertion_attributes, 7);
    {
        PublicationFaultGuard guard(
            multi_attr::cell_dsg_test::kFailTransitionWorkspaceCleanup);
        ExpectThrows(
            [&] { cleanup_dynamic.insert(insertion_attributes, 8); },
            "remove transition workspace");
    }
    assert(!cleanup_dynamic.containsLabel(8));
    assert(cleanup_dynamic.bruteToDsgTransitionCount() == 0);
    assert(TransitionTemporaryEntries() == transition_entries_before);
    assert(cleanup_dynamic.insert(insertion_attributes, 8)
               .brute_to_dsg_transition);
    assert(TransitionTemporaryEntries() == transition_entries_before);

    ExpectThrows(
        [&] { insertion_static.insert(insertion_attributes, 2); },
        "not loaded for insertion");
    const auto equivalent_attributes = multi_attr::AttributeStore::load(
        insertion_attribute_path.string());
    ExpectThrows(
        [&] { insertion_dynamic.insert(equivalent_attributes, 2); },
        "does not match loaded ATTR");

    const auto empty_result = insertion_dynamic.insert(insertion_attributes, 9);
    assert(empty_result.cell_id ==
           insertion_layout.cellId(insertion_attributes, 9));
    assert(empty_result.created_cell);
    assert(!empty_result.brute_to_dsg_transition);
    assert(insertion_dynamic.containsLabel(9));

    const auto below_threshold =
        insertion_dynamic.insert(insertion_attributes, 7);
    assert(!below_threshold.brute_to_dsg_transition);

    const auto transition_entries_before_insert =
        TransitionTemporaryEntries();
    const auto transition = insertion_dynamic.insert(insertion_attributes, 8);
    assert(transition.cell_id ==
           insertion_layout.cellId(insertion_attributes, 8));
    assert(!transition.created_cell);
    assert(transition.brute_to_dsg_transition);
    assert(insertion_dynamic.bruteToDsgTransitionCount() == 1);
    assert(TransitionTemporaryEntries() ==
           transition_entries_before_insert);

    const auto second_transition =
        insertion_dynamic.insert(insertion_attributes, 2);
    assert(second_transition.brute_to_dsg_transition);
    assert(insertion_dynamic.bruteToDsgTransitionCount() == 2);
    assert(TransitionTemporaryEntries() ==
           transition_entries_before_insert);

    const auto later = insertion_dynamic.insert(insertion_attributes, 10);
    assert(!later.brute_to_dsg_transition);
    assert(insertion_dynamic.bruteToDsgTransitionCount() == 2);

    ExpectThrows(
        [&] { insertion_dynamic.insert(insertion_attributes, 8); },
        "already indexed");
    ExpectThrows(
        [&] {
            insertion_dynamic.insert(insertion_attributes,
                                     insertion_initial.front());
        },
        "remaining");
    ExpectThrows(
        [&] {
            insertion_dynamic.insert(
                insertion_attributes,
                static_cast<unsigned>(insertion_data.nodes.size()));
        },
        "range");

    const multi_attr::MultiAttributeBounds insertion_bounds{
        {0, 10}, {10, 90}, {10, 90}};
    const auto insertion_result = insertion_dynamic.search(
        insertion_attributes, insertion_data.nodes[5], insertion_bounds,
        insertion_data.nodes.size(), insertion_data.nodes.size(), 16);
    for (const int label : insertion_result.labels) {
        assert(label >= 0);
        assert(insertion_attributes.satisfies(
            static_cast<std::size_t>(label), insertion_bounds));
    }
    assert(insertion_dynamic.indexedLabelCount() ==
           insertion_data.nodes.size());
    const auto visibility_attribute_path = root / "visibility-attributes.bin";
    const auto visibility_index_dir = root / "visibility-cell-index";
    constexpr std::size_t visibility_point_count = 128;
    WriteThreeDimensionalAttributes(
        visibility_attribute_path,
        std::vector<std::array<std::uint32_t, 2>>(
            visibility_point_count, {10, 10}));
    auto visibility_data =
        MakeData(visibility_point_count, "dynamic_cell_dsg_visibility_test");
    const auto visibility_attributes = multi_attr::AttributeStore::load(
        visibility_attribute_path.string());
    std::vector<unsigned> visibility_initial;
    std::vector<unsigned> visibility_remaining;
    for (unsigned label = 0; label < visibility_point_count; ++label) {
        if (label <= 64 && label != 2) {
            visibility_initial.push_back(label);
        } else {
            visibility_remaining.push_back(label);
        }
    }
    (void)multi_attr::CellDSGIndex::buildSubsetAndSave(
        visibility_data, visibility_attributes, visibility_index_dir.string(),
        insertion_options, visibility_initial);
    auto visibility_dynamic = multi_attr::CellDSGIndex::loadDynamic(
        &visibility_data, visibility_attributes, visibility_index_dir.string(),
        2);
    visibility_dynamic.prepareRemainingLabels(visibility_remaining);
    const auto visibility_insert =
        visibility_dynamic.insert(visibility_attributes, 2);
    assert(!visibility_insert.created_cell);
    assert(!visibility_insert.brute_to_dsg_transition);
    const multi_attr::MultiAttributeBounds budget_bounds{
        {0, 127}, {10, 10}, {10, 10}};
    const auto budget_result = visibility_dynamic.search(
        visibility_attributes, visibility_data.nodes[2], budget_bounds,
        64, 64, 128);
    assert(budget_result.touched_cells == 1);
    assert(budget_result.candidate_count <= 64);
    assert(std::find(budget_result.labels.begin(), budget_result.labels.end(),
                     2) != budget_result.labels.end());

    const auto fixed_attribute_path = root / "fixed-boundary-attributes.bin";
    const auto fixed_index_dir = root / "fixed-boundary-cell-index";
    WriteThreeDimensionalAttributes(
        fixed_attribute_path, {{50, 10}, {10, 10}, {90, 10}});
    auto fixed_data = MakeData(3, "dynamic_cell_dsg_fixed_boundary_test");
    const auto fixed_attributes =
        multi_attr::AttributeStore::load(fixed_attribute_path.string());
    (void)multi_attr::CellDSGIndex::buildSubsetAndSave(
        fixed_data, fixed_attributes, fixed_index_dir.string(),
        insertion_options, {0});
    auto fixed_metadata = multi_attr::CellDsgMetadata::load(
        (fixed_index_dir / "meta.bin").string());
    fixed_metadata.dimensions[0].minimum = 50;
    fixed_metadata.dimensions[0].maximum = 50;
    fixed_metadata.dimensions[0].buckets = {
        multi_attr::BucketInterval{1, 0, true},
        multi_attr::BucketInterval{50, 50, false}};
    fixed_metadata.save((fixed_index_dir / "meta.bin").string());
    ExpectThrows(
        [&] {
            (void)multi_attr::CellDSGIndex::loadDynamic(
                &fixed_data, fixed_attributes, fixed_index_dir.string(), 2);
        },
        "persisted fixed partition");
    std::filesystem::remove_all(root);
}
