#include "multi_attr/cell_dsg_metadata.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

class TemporaryDirectory {
public:
    TemporaryDirectory() {
        const auto nonce = std::chrono::steady_clock::now()
                               .time_since_epoch()
                               .count();
        path_ = std::filesystem::temp_directory_path() /
                ("cell_dsg_metadata_test_" + std::to_string(nonce));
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

void WriteFloat(std::ofstream &stream, float value) {
    std::uint32_t bits = 0;
    static_assert(sizeof(value) == sizeof(bits), "float width mismatch");
    std::memcpy(&bits, &value, sizeof(bits));
    WriteUint32(stream, bits);
}

void WriteAttributes(const std::filesystem::path &path,
                     std::uint32_t attr_dim,
                     std::size_t point_count) {
    std::ofstream stream(path, std::ios::binary | std::ios::trunc);
    assert(stream);
    WriteUint32(stream, multi_attr::AttributeStore::kMagic);
    WriteUint32(stream, multi_attr::AttributeStore::kVersion);
    WriteUint64(stream, point_count);
    WriteUint32(stream, attr_dim);
    for (std::size_t label = 0; label < point_count; ++label) {
        WriteUint32(stream, static_cast<std::uint32_t>(label));
        for (std::uint32_t dimension = 1; dimension < attr_dim; ++dimension) {
            WriteUint32(stream, label < 5 ? 0U : 10U);
        }
    }
    assert(stream);
}

std::vector<std::uint8_t> ReadBytes(const std::filesystem::path &path) {
    std::ifstream stream(path, std::ios::binary);
    assert(stream);
    return std::vector<std::uint8_t>(std::istreambuf_iterator<char>(stream),
                                     std::istreambuf_iterator<char>());
}

void WriteBytes(const std::filesystem::path &path,
                const std::vector<std::uint8_t> &bytes) {
    std::ofstream stream(path, std::ios::binary | std::ios::trunc);
    assert(stream);
    stream.write(reinterpret_cast<const char *>(bytes.data()),
                 static_cast<std::streamsize>(bytes.size()));
    assert(stream);
}

void PatchUint32(std::vector<std::uint8_t> &bytes,
                 std::size_t offset,
                 std::uint32_t value) {
    assert(offset + 4 <= bytes.size());
    for (std::uint32_t byte = 0; byte < 4; ++byte) {
        bytes[offset + byte] =
            static_cast<std::uint8_t>((value >> (byte * 8U)) & 0xffU);
    }
}

void PatchUint64(std::vector<std::uint8_t> &bytes,
                 std::size_t offset,
                 std::uint64_t value) {
    assert(offset + 8 <= bytes.size());
    for (std::uint32_t byte = 0; byte < 8; ++byte) {
        bytes[offset + byte] =
            static_cast<std::uint8_t>((value >> (byte * 8U)) & 0xffU);
    }
}

template <typename Function>
void ExpectThrowsContaining(Function &&function, const std::string &needle) {
    try {
        function();
    } catch (const std::exception &error) {
        if (std::string(error.what()).find(needle) == std::string::npos) {
            std::cerr << "expected message containing '" << needle
                      << "', got '" << error.what() << "'\n";
        }
        assert(std::string(error.what()).find(needle) != std::string::npos);
        return;
    }
    assert(false && "expected exception");
}

multi_attr::CellDsgMetadata MakeMetadata(
    const multi_attr::AttributeStore &attributes) {
    multi_attr::CellDsgMetadata metadata;
    metadata.point_count = 8;
    metadata.indexed_label_count = metadata.point_count;
    metadata.vector_dim = 4;
    metadata.attr_dim = 3;
    metadata.segments_per_attr = 2;
    metadata.total_cells = 4;
    metadata.min_cell_size = 4;
    metadata.dsg_k = 2;
    metadata.ef_construction = 16;
    metadata.ef_max = 32;
    metadata.alpha = 1.2F;
    metadata.seed = 2025;
    metadata.attr_fingerprint =
        multi_attr::ComputeAttributeFingerprint(attributes);
    const std::vector<multi_attr::BucketInterval> buckets{
        multi_attr::BucketInterval{0, 4, false},
        multi_attr::BucketInterval{5, 10, false},
    };
    metadata.dimensions = {
        multi_attr::SecondaryDimensionPartition{0, 10, buckets},
        multi_attr::SecondaryDimensionPartition{0, 10, buckets},
    };
    metadata.cells = {
        multi_attr::CellRecord{0, 0, 5, multi_attr::CellBackend::Dsg},
        multi_attr::CellRecord{3, 5, 3,
                               multi_attr::CellBackend::BruteForce},
    };
    return metadata;
}

void WriteVersionOneMetadata(
    const std::filesystem::path &path,
    const multi_attr::CellDsgMetadata &metadata) {
    std::ofstream stream(path, std::ios::binary | std::ios::trunc);
    assert(stream);
    WriteUint32(stream, multi_attr::CellDsgMetadata::kMagic);
    WriteUint32(stream, 1U);
    WriteUint64(stream, metadata.point_count);
    WriteUint32(stream, metadata.vector_dim);
    WriteUint32(stream, metadata.attr_dim);
    WriteUint32(stream, metadata.segments_per_attr);
    WriteUint64(stream, metadata.total_cells);
    WriteUint64(stream, metadata.min_cell_size);
    WriteUint32(stream, metadata.dsg_k);
    WriteUint32(stream, metadata.ef_construction);
    WriteUint32(stream, metadata.ef_max);
    WriteFloat(stream, metadata.alpha);
    WriteUint32(stream, metadata.seed);
    WriteUint64(stream, metadata.attr_fingerprint);
    for (const auto &dimension : metadata.dimensions) {
        WriteUint32(stream, static_cast<std::uint32_t>(dimension.minimum));
        WriteUint32(stream, static_cast<std::uint32_t>(dimension.maximum));
        for (const auto &bucket : dimension.buckets) {
            WriteUint32(stream, static_cast<std::uint32_t>(bucket.lower));
            WriteUint32(stream, static_cast<std::uint32_t>(bucket.upper));
            stream.put(static_cast<char>(bucket.empty ? 1U : 0U));
        }
    }
    WriteUint64(stream, metadata.cells.size());
    for (const auto &cell : metadata.cells) {
        WriteUint64(stream, cell.cell_id);
        WriteUint64(stream, cell.label_offset);
        WriteUint64(stream, cell.label_count);
        stream.put(static_cast<char>(cell.backend));
    }
    assert(stream);
}

void AssertMetadataEqual(const multi_attr::CellDsgMetadata &left,
                         const multi_attr::CellDsgMetadata &right) {
    assert(left.point_count == right.point_count);
    assert(left.indexed_label_count == right.indexed_label_count);
    assert(left.vector_dim == right.vector_dim);
    assert(left.attr_dim == right.attr_dim);
    assert(left.segments_per_attr == right.segments_per_attr);
    assert(left.total_cells == right.total_cells);
    assert(left.min_cell_size == right.min_cell_size);
    assert(left.dsg_k == right.dsg_k);
    assert(left.ef_construction == right.ef_construction);
    assert(left.ef_max == right.ef_max);
    assert(left.alpha == right.alpha);
    assert(left.seed == right.seed);
    assert(left.attr_fingerprint == right.attr_fingerprint);
    assert(left.dimensions.size() == right.dimensions.size());
    for (std::size_t dimension = 0; dimension < left.dimensions.size();
         ++dimension) {
        const auto &left_dimension = left.dimensions[dimension];
        const auto &right_dimension = right.dimensions[dimension];
        assert(left_dimension.minimum == right_dimension.minimum);
        assert(left_dimension.maximum == right_dimension.maximum);
        assert(left_dimension.buckets == right_dimension.buckets);
    }
    assert(left.cells.size() == right.cells.size());
    for (std::size_t cell = 0; cell < left.cells.size(); ++cell) {
        assert(left.cells[cell].cell_id == right.cells[cell].cell_id);
        assert(left.cells[cell].label_offset == right.cells[cell].label_offset);
        assert(left.cells[cell].label_count == right.cells[cell].label_count);
        assert(left.cells[cell].backend == right.cells[cell].backend);
    }
}

void TestPartialMetadataRoundTrip(
    const std::filesystem::path &directory,
    const multi_attr::CellDsgMetadata &valid) {
    auto metadata = valid;
    metadata.point_count = 8;
    metadata.indexed_label_count = 5;
    metadata.cells = {
        multi_attr::CellRecord{0, 0, 3,
                               multi_attr::CellBackend::BruteForce},
        multi_attr::CellRecord{3, 3, 2,
                               multi_attr::CellBackend::BruteForce},
    };
    const auto path = directory / "partial-meta.bin";
    metadata.save(path.string());
    const auto loaded = multi_attr::CellDsgMetadata::load(path.string());
    assert(loaded.point_count == 8);
    assert(loaded.indexed_label_count == 5);
    assert(loaded.cells.back().label_offset +
               loaded.cells.back().label_count ==
           5);
}

void TestVersionOneDefaultsToFullCount(
    const std::filesystem::path &directory,
    const multi_attr::CellDsgMetadata &valid) {
    const auto path = directory / "legacy-v1-meta.bin";
    WriteVersionOneMetadata(path, valid);
    const auto loaded = multi_attr::CellDsgMetadata::load(path.string());
    assert(loaded.point_count == 8);
    assert(loaded.indexed_label_count == loaded.point_count);
}

void TestInvalidIndexedCounts(const multi_attr::CellDsgMetadata &valid) {
    auto zero = valid;
    zero.indexed_label_count = 0;
    ExpectThrowsContaining([&] { zero.validate(); }, "indexed_label_count");

    auto too_many = valid;
    too_many.indexed_label_count = too_many.point_count + 1;
    ExpectThrowsContaining([&] { too_many.validate(); },
                           "indexed_label_count");
}

void TestRoundTripAndAssignments(const std::filesystem::path &directory) {
    const auto attribute_path = directory / "attributes.bin";
    const auto metadata_path = directory / "meta.bin";
    const auto labels_path = directory / "cell_labels.bin";
    WriteAttributes(attribute_path, 3, 8);
    const auto attributes = multi_attr::AttributeStore::load(attribute_path.string());
    const auto metadata = MakeMetadata(attributes);
    const std::vector<std::uint32_t> labels{0, 1, 2, 3, 4, 5, 6, 7};

    metadata.save(metadata_path.string());
    multi_attr::SaveCellLabels(labels_path.string(), labels);
    const auto restored =
        multi_attr::CellDsgMetadata::load(metadata_path.string());
    const auto restored_labels =
        multi_attr::LoadCellLabels(labels_path.string(), labels.size());

    AssertMetadataEqual(metadata, restored);
    assert(restored_labels == labels);
    const auto partition = restored.partition();
    assert(partition.totalCells() == 4);
    assert(partition.dimensions()[0].buckets == metadata.dimensions[0].buckets);
    multi_attr::ValidateCellAssignments(restored, restored_labels, attributes);

    const auto metadata_bytes = ReadBytes(metadata_path);
    assert((metadata_bytes[0] == 0x47U && metadata_bytes[1] == 0x53U &&
            metadata_bytes[2] == 0x44U && metadata_bytes[3] == 0x43U));
    assert(metadata_bytes[8] == 8U);
    const auto label_bytes = ReadBytes(labels_path);
    assert((label_bytes[0] == 0x4cU && label_bytes[1] == 0x42U &&
            label_bytes[2] == 0x4cU && label_bytes[3] == 0x43U));
    assert(label_bytes[16] == 0U && label_bytes[20] == 1U);
}

void TestFileCorruption(const std::filesystem::path &directory,
                        const multi_attr::CellDsgMetadata &metadata) {
    const auto metadata_path = directory / "valid_meta.bin";
    const auto labels_path = directory / "valid_labels.bin";
    metadata.save(metadata_path.string());
    multi_attr::SaveCellLabels(labels_path.string(), {0, 1, 2, 3, 4, 5, 6, 7});
    const auto valid_metadata = ReadBytes(metadata_path);
    const auto valid_labels = ReadBytes(labels_path);

    const auto expect_bad_metadata = [&](std::vector<std::uint8_t> bytes,
                                         const std::string &name,
                                         const std::string &message) {
        const auto path = directory / name;
        WriteBytes(path, bytes);
        ExpectThrowsContaining(
            [&] { (void)multi_attr::CellDsgMetadata::load(path.string()); },
            message);
    };
    const auto expect_bad_labels = [&](std::vector<std::uint8_t> bytes,
                                       const std::string &name,
                                       const std::string &message) {
        const auto path = directory / name;
        WriteBytes(path, bytes);
        ExpectThrowsContaining(
            [&] { (void)multi_attr::LoadCellLabels(path.string(), 8); }, message);
    };

    auto bytes = valid_metadata;
    PatchUint32(bytes, 0, 0);
    expect_bad_metadata(bytes, "bad_meta_magic.bin", "magic");
    bytes = valid_metadata;
    PatchUint32(bytes, 4, 3);
    expect_bad_metadata(bytes, "bad_meta_version.bin", "version");
    bytes = valid_metadata;
    bytes.pop_back();
    expect_bad_metadata(bytes, "truncated_meta.bin", "truncated");
    bytes = valid_metadata;
    bytes.push_back(0);
    expect_bad_metadata(bytes, "trailing_meta.bin", "trailing");
    bytes = valid_metadata;
    PatchUint32(bytes, 28, 0xffffffffU);
    expect_bad_metadata(bytes, "huge_dimensions.bin", "attr_dim");
    bytes = valid_metadata;
    PatchUint64(bytes, 132, 0xffffffffffffffffULL);
    expect_bad_metadata(bytes, "huge_cells.bin", "cell count");
    bytes = valid_metadata;
    bytes[96] = 2;
    expect_bad_metadata(bytes, "invalid_empty_flag.bin", "empty flag");

    bytes = valid_labels;
    PatchUint32(bytes, 0, 0);
    expect_bad_labels(bytes, "bad_label_magic.bin", "magic");
    bytes = valid_labels;
    PatchUint32(bytes, 4, 2);
    expect_bad_labels(bytes, "bad_label_version.bin", "version");
    bytes = valid_labels;
    bytes.pop_back();
    expect_bad_labels(bytes, "truncated_labels.bin", "truncated");
    bytes = valid_labels;
    bytes.push_back(0);
    expect_bad_labels(bytes, "trailing_labels.bin", "trailing");
    bytes = valid_labels;
    PatchUint64(bytes, 8, 0xffffffffffffffffULL);
    expect_bad_labels(bytes, "huge_label_count.bin", "label_count");
    ExpectThrowsContaining(
        [&] { (void)multi_attr::LoadCellLabels(labels_path.string(), 7); },
        "expected_count");
}

void TestMetadataValidation(const multi_attr::CellDsgMetadata &valid) {
    const auto expect_invalid = [&](const std::string &field,
                                    const std::function<void(
                                        multi_attr::CellDsgMetadata &)> &mutate) {
        auto invalid = valid;
        mutate(invalid);
        ExpectThrowsContaining([&] { invalid.validate(); }, field);
    };

    expect_invalid("point_count", [](auto &value) { value.point_count = 0; });
    expect_invalid("vector_dim", [](auto &value) { value.vector_dim = 0; });
    expect_invalid("attr_dim", [](auto &value) { value.attr_dim = 0; });
    expect_invalid("attr_dim", [](auto &value) { value.attr_dim = 1; });
    expect_invalid("segments_per_attr",
                   [](auto &value) { value.segments_per_attr = 0; });
    expect_invalid("min_cell_size",
                   [](auto &value) { value.min_cell_size = 0; });
    expect_invalid("dsg_k", [](auto &value) { value.dsg_k = 0; });
    expect_invalid("ef_construction",
                   [](auto &value) { value.ef_construction = 0; });
    expect_invalid("ef_max", [](auto &value) { value.ef_max = 0; });
    expect_invalid("alpha", [](auto &value) { value.alpha = 0.0F; });
    expect_invalid("total_cells", [](auto &value) { value.total_cells = 3; });
    expect_invalid("overflow", [](auto &value) {
        value.attr_dim = 66;
        value.segments_per_attr = 2;
    });
    expect_invalid("interval", [](auto &value) {
        value.dimensions[0].buckets[0].upper = 5;
    });
    expect_invalid("empty", [](auto &value) {
        value.dimensions[0].buckets[0].empty = true;
    });
    expect_invalid("sorted", [](auto &value) {
        std::swap(value.cells[0], value.cells[1]);
    });
    expect_invalid("duplicate", [](auto &value) {
        value.cells[1].cell_id = value.cells[0].cell_id;
    });
    expect_invalid("cell_id", [](auto &value) { value.cells[1].cell_id = 4; });
    expect_invalid("label_count",
                   [](auto &value) { value.cells[0].label_count = 0; });
    expect_invalid("overlap",
                   [](auto &value) { value.cells[1].label_offset = 4; });
    expect_invalid("gap",
                   [](auto &value) { value.cells[1].label_offset = 6; });
    expect_invalid("indexed_label_count", [](auto &value) {
        value.cells[1].label_offset = 5;
        value.cells[1].label_count = 4;
    });
    expect_invalid("Dsg", [](auto &value) {
        value.cells[0].label_count = 3;
        value.cells[1].label_offset = 3;
        value.cells[1].label_count = 5;
    });
    expect_invalid("BruteForce", [](auto &value) {
        value.min_cell_size = 3;
    });
}

void TestAssignmentValidation(const std::filesystem::path &directory,
                              const multi_attr::CellDsgMetadata &valid,
                              const multi_attr::AttributeStore &attributes) {
    const std::vector<std::uint32_t> labels{0, 1, 2, 3, 4, 5, 6, 7};
    auto invalid_labels = labels;
    invalid_labels[7] = 6;
    ExpectThrowsContaining(
        [&] {
            multi_attr::ValidateCellAssignments(valid, invalid_labels, attributes);
        },
        "duplicate");
    invalid_labels = {0, 1, 2, 3, 4, 5, 6};
    ExpectThrowsContaining(
        [&] {
            multi_attr::ValidateCellAssignments(valid, invalid_labels, attributes);
        },
        "missing");
    invalid_labels = labels;
    invalid_labels[7] = 8;
    ExpectThrowsContaining(
        [&] {
            multi_attr::ValidateCellAssignments(valid, invalid_labels, attributes);
        },
        "out of range");
    invalid_labels = labels;
    std::swap(invalid_labels[4], invalid_labels[5]);
    ExpectThrowsContaining(
        [&] {
            multi_attr::ValidateCellAssignments(valid, invalid_labels, attributes);
        },
        "routed");

    const auto short_attributes_path = directory / "short_attributes.bin";
    WriteAttributes(short_attributes_path, 3, 7);
    const auto short_attributes =
        multi_attr::AttributeStore::load(short_attributes_path.string());
    ExpectThrowsContaining(
        [&] {
            multi_attr::ValidateCellAssignments(valid, labels, short_attributes);
        },
        "point_count");

    const auto wide_attributes_path = directory / "wide_attributes.bin";
    WriteAttributes(wide_attributes_path, 4, 8);
    const auto wide_attributes =
        multi_attr::AttributeStore::load(wide_attributes_path.string());
    ExpectThrowsContaining(
        [&] {
            multi_attr::ValidateCellAssignments(valid, labels, wide_attributes);
        },
        "attr_dim");

    auto wrong_fingerprint = valid;
    ++wrong_fingerprint.attr_fingerprint;
    ExpectThrowsContaining(
        [&] {
            multi_attr::ValidateCellAssignments(wrong_fingerprint, labels,
                                                attributes);
        },
        "fingerprint");
}

}  // namespace

int main() {
    TemporaryDirectory directory;
    const auto attributes_path = directory.path() / "fixture_attributes.bin";
    WriteAttributes(attributes_path, 3, 8);
    const auto attributes =
        multi_attr::AttributeStore::load(attributes_path.string());
    const auto metadata = MakeMetadata(attributes);

    TestRoundTripAndAssignments(directory.path());
    TestPartialMetadataRoundTrip(directory.path(), metadata);
    TestVersionOneDefaultsToFullCount(directory.path(), metadata);
    TestInvalidIndexedCounts(metadata);
    TestFileCorruption(directory.path(), metadata);
    TestMetadataValidation(metadata);
    TestAssignmentValidation(directory.path(), metadata, attributes);
    return 0;
}
