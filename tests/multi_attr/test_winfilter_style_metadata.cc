#include "multi_attr/winfilter_style_metadata.h"

#include <cassert>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

template <typename Exception, typename Callable>
void ExpectContaining(Callable &&callable, const std::string &needle) {
    bool threw = false;
    try {
        callable();
    } catch (const Exception &error) {
        threw = true;
        assert(std::string(error.what()).find(needle) != std::string::npos);
    }
    assert(threw);
}

void WriteUint32(std::ostream &stream, std::uint32_t value) {
    for (unsigned shift = 0; shift < 32; shift += 8) {
        stream.put(static_cast<char>((value >> shift) & 0xffU));
    }
}

void WriteUint64(std::ostream &stream, std::uint64_t value) {
    for (unsigned shift = 0; shift < 64; shift += 8) {
        stream.put(static_cast<char>((value >> shift) & 0xffU));
    }
}

multi_attr::WinFilterStyleMetadata ValidMetadata() {
    multi_attr::WinFilterStyleMetadata metadata;
    metadata.dataset_point_count = 16;
    metadata.indexed_point_count = 4;
    metadata.vector_dim = 2;
    metadata.attr_dim = 3;
    metadata.min_node_size = 4;
    metadata.M = 8;
    metadata.ef_construction = 32;
    metadata.seed = 2025;
    metadata.sorted_attr0 = {10, 20, 30, 40};
    metadata.sorted_labels = {1, 5, 9, 13};
    metadata.hnsw_nodes = {{1, 0, 4}};
    return metadata;
}

void OverwriteUint32(const std::filesystem::path &path,
                     std::streamoff offset, std::uint32_t value) {
    std::fstream stream(path, std::ios::binary | std::ios::in | std::ios::out);
    assert(stream);
    stream.seekp(offset);
    WriteUint32(stream, value);
    assert(stream);
}

void WriteVersion1Fixture(const std::filesystem::path &path) {
    std::ofstream stream(path, std::ios::binary | std::ios::trunc);
    assert(stream);
    constexpr std::uint64_t old_point_count = 4;
    WriteUint32(stream, multi_attr::WinFilterStyleMetadata::kMagic);
    WriteUint32(stream, 1U);
    WriteUint64(stream, old_point_count);
    WriteUint32(stream, 2U);
    WriteUint32(stream, 3U);
    WriteUint64(stream, 4U);
    WriteUint32(stream, 8U);
    WriteUint32(stream, 32U);
    WriteUint32(stream, 2025U);
    for (const auto value : {10, 20, 30, 40}) {
        WriteUint32(stream, static_cast<std::uint32_t>(value));
    }
    for (const auto label : {0U, 1U, 2U, 3U}) {
        WriteUint32(stream, label);
    }
    WriteUint64(stream, 1U);
    WriteUint64(stream, 1U);
    WriteUint64(stream, 0U);
    WriteUint64(stream, old_point_count);
    assert(stream);
}

void WriteVersion2Header(const std::filesystem::path &path,
                         std::uint64_t dataset_point_count,
                         std::uint64_t indexed_point_count) {
    std::ofstream stream(path, std::ios::binary | std::ios::trunc);
    assert(stream);
    WriteUint32(stream, multi_attr::WinFilterStyleMetadata::kMagic);
    WriteUint32(stream, multi_attr::WinFilterStyleMetadata::kVersion);
    WriteUint64(stream, dataset_point_count);
    WriteUint64(stream, indexed_point_count);
    WriteUint32(stream, 2U);
    WriteUint32(stream, 3U);
    WriteUint64(stream, 1U);
    WriteUint32(stream, 8U);
    WriteUint32(stream, 32U);
    WriteUint32(stream, 2025U);
    assert(stream);
}

}  // namespace

int main() {
    const auto directory = std::filesystem::temp_directory_path() /
                           "dynamic_segment_graph_winfilter_metadata_test";
    std::filesystem::remove_all(directory);
    std::filesystem::create_directories(directory);
    const auto path = directory / "meta.bin";

    const auto expected = ValidMetadata();
    expected.validate();
    expected.save(path.string());
    const auto loaded = multi_attr::WinFilterStyleMetadata::load(path.string());
    assert(loaded.dataset_point_count == expected.dataset_point_count);
    assert(loaded.indexed_point_count == expected.indexed_point_count);
    assert(loaded.vector_dim == expected.vector_dim);
    assert(loaded.attr_dim == expected.attr_dim);
    assert(loaded.min_node_size == expected.min_node_size);
    assert(loaded.M == expected.M);
    assert(loaded.ef_construction == expected.ef_construction);
    assert(loaded.seed == expected.seed);
    assert(loaded.sorted_attr0 == expected.sorted_attr0);
    assert(loaded.sorted_labels == expected.sorted_labels);
    assert(loaded.hnsw_nodes == expected.hnsw_nodes);

    auto huge_dataset = expected;
    huge_dataset.dataset_point_count =
        std::numeric_limits<std::uint32_t>::max();
    huge_dataset.indexed_point_count = 1;
    huge_dataset.min_node_size = 1;
    huge_dataset.sorted_attr0 = {42};
    huge_dataset.sorted_labels = {
        std::numeric_limits<std::uint32_t>::max() - 1U};
    huge_dataset.hnsw_nodes = {{1, 0, 1}};
    const auto huge_dataset_path = directory / "huge_dataset.bin";
    huge_dataset.save(huge_dataset_path.string());
    const auto huge_dataset_loaded =
        multi_attr::WinFilterStyleMetadata::load(huge_dataset_path.string());
    assert(huge_dataset_loaded.dataset_point_count ==
           huge_dataset.dataset_point_count);
    assert(huge_dataset_loaded.indexed_point_count == 1U);
    assert(huge_dataset_loaded.sorted_labels == huge_dataset.sorted_labels);

    auto invalid = expected;
    invalid.dataset_point_count = 0;
    ExpectContaining<std::invalid_argument>([&] { invalid.validate(); },
                                            "dataset_point_count");
    invalid = expected;
    invalid.indexed_point_count = 0;
    ExpectContaining<std::invalid_argument>([&] { invalid.validate(); },
                                            "indexed_point_count");
    invalid = expected;
    invalid.indexed_point_count = 17;
    ExpectContaining<std::invalid_argument>([&] { invalid.validate(); },
                                            "indexed_point_count");
    invalid = expected;
    invalid.vector_dim = 0;
    ExpectContaining<std::invalid_argument>([&] { invalid.validate(); },
                                            "vector_dim");
    invalid = expected;
    invalid.attr_dim = 0;
    ExpectContaining<std::invalid_argument>([&] { invalid.validate(); },
                                            "attr_dim");
    invalid = expected;
    invalid.min_node_size = 0;
    ExpectContaining<std::invalid_argument>([&] { invalid.validate(); },
                                            "min_node_size");
    invalid = expected;
    invalid.M = 1;
    ExpectContaining<std::invalid_argument>([&] { invalid.validate(); }, "M");
    invalid = expected;
    invalid.ef_construction = 7;
    ExpectContaining<std::invalid_argument>([&] { invalid.validate(); },
                                            "ef_construction");
    invalid = expected;
    invalid.sorted_attr0.pop_back();
    ExpectContaining<std::invalid_argument>([&] { invalid.validate(); },
                                            "sorted_attr0");
    invalid = expected;
    invalid.sorted_labels.pop_back();
    ExpectContaining<std::invalid_argument>([&] { invalid.validate(); },
                                            "sorted_labels");
    invalid = expected;
    invalid.sorted_attr0[3] = 20;
    ExpectContaining<std::invalid_argument>([&] { invalid.validate(); },
                                            "order");
    invalid = expected;
    invalid.sorted_labels[3] = 9;
    ExpectContaining<std::invalid_argument>([&] { invalid.validate(); },
                                            "duplicate");
    invalid = expected;
    invalid.sorted_labels[3] = 16;
    ExpectContaining<std::invalid_argument>([&] { invalid.validate(); },
                                            "range");
    invalid = expected;
    invalid.hnsw_nodes[0].end = 5;
    ExpectContaining<std::invalid_argument>([&] { invalid.validate(); },
                                            "tree");

    const auto v1_path = directory / "version1.bin";
    WriteVersion1Fixture(v1_path);
    const auto v1_loaded =
        multi_attr::WinFilterStyleMetadata::load(v1_path.string());
    assert(v1_loaded.dataset_point_count == 4U);
    assert(v1_loaded.indexed_point_count == 4U);
    assert((v1_loaded.sorted_labels == std::vector<std::uint32_t>{0, 1, 2, 3}));

    const auto bad_magic = directory / "bad_magic.bin";
    std::filesystem::copy_file(path, bad_magic);
    OverwriteUint32(bad_magic, 0,
                    multi_attr::WinFilterStyleMetadata::kMagic + 1U);
    ExpectContaining<std::runtime_error>(
        [&] { (void)multi_attr::WinFilterStyleMetadata::load(bad_magic.string()); },
        "magic");

    const auto bad_version = directory / "bad_version.bin";
    std::filesystem::copy_file(path, bad_version);
    OverwriteUint32(bad_version, sizeof(std::uint32_t),
                    multi_attr::WinFilterStyleMetadata::kVersion + 1U);
    ExpectContaining<std::runtime_error>(
        [&] { (void)multi_attr::WinFilterStyleMetadata::load(bad_version.string()); },
        "version");

    const auto indexed_exceeds_dataset = directory / "indexed_exceeds_dataset.bin";
    WriteVersion2Header(indexed_exceeds_dataset, 1U,
                        std::numeric_limits<std::uint32_t>::max());
    ExpectContaining<std::runtime_error>(
        [&] {
            (void)multi_attr::WinFilterStyleMetadata::load(
                indexed_exceeds_dataset.string());
        },
        "indexed_point_count");

    const auto truncated = directory / "truncated.bin";
    std::filesystem::copy_file(path, truncated);
    std::filesystem::resize_file(
        truncated, std::filesystem::file_size(truncated) - 1U);
    ExpectContaining<std::runtime_error>(
        [&] { (void)multi_attr::WinFilterStyleMetadata::load(truncated.string()); },
        "payload");

    const auto trailing = directory / "trailing.bin";
    std::filesystem::copy_file(path, trailing);
    {
        std::ofstream stream(trailing, std::ios::binary | std::ios::app);
        stream.put('\0');
        assert(stream);
    }
    ExpectContaining<std::runtime_error>(
        [&] { (void)multi_attr::WinFilterStyleMetadata::load(trailing.string()); },
        "trailing");

    std::filesystem::remove_all(directory);
    return 0;
}
