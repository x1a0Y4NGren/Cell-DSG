#include "multi_attr/attribute_store.h"
#include "multi_attr/dynamic_attribute_range_index.h"

#include "dynamic_attribute_range_index_test_hooks.h"

#include <cassert>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void WriteUint32(std::ofstream &stream, std::uint32_t value) {
    for (unsigned shift = 0; shift < 32; shift += 8) {
        stream.put(static_cast<char>((value >> shift) & 0xffU));
    }
}

void WriteUint64(std::ofstream &stream, std::uint64_t value) {
    for (unsigned shift = 0; shift < 64; shift += 8) {
        stream.put(static_cast<char>((value >> shift) & 0xffU));
    }
}

void WriteInt32(std::ofstream &stream, std::int32_t value) {
    WriteUint32(stream, static_cast<std::uint32_t>(value));
}

std::vector<char> ReadBytes(const std::filesystem::path &path) {
    std::ifstream stream(path, std::ios::binary);
    assert(stream);
    return {std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>()};
}

void WriteBytes(const std::filesystem::path &path,
                const std::vector<char> &bytes) {
    std::ofstream stream(path, std::ios::binary | std::ios::trunc);
    assert(stream);
    stream.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    assert(stream);
}

void SetUint32(std::vector<char> &bytes, std::size_t offset, std::uint32_t value) {
    assert(offset + 4U <= bytes.size());
    for (unsigned shift = 0; shift < 32; shift += 8) {
        bytes[offset + shift / 8U] = static_cast<char>((value >> shift) & 0xffU);
    }
}

std::vector<std::filesystem::path> FindBackupDirectories(
    const std::filesystem::path &index_dir) {
    std::vector<std::filesystem::path> backups;
    const auto prefix = index_dir.filename().string() + ".backup.";
    for (const auto &entry : std::filesystem::directory_iterator(index_dir.parent_path())) {
        if (entry.is_directory() &&
            entry.path().filename().string().rfind(prefix, 0U) == 0U) {
            backups.push_back(entry.path());
        }
    }
    return backups;
}

void ExpectLoadFailure(const std::filesystem::path &index_dir,
                       const multi_attr::AttributeStore &attributes,
                       const multi_attr::DynamicAttributeRangeIndexPersistence &identity) {
    bool threw = false;
    try {
        (void)multi_attr::DynamicAttributeRangeIndex::load(
            index_dir.string(), attributes, identity);
    } catch (const std::invalid_argument &) {
        threw = true;
    }
    assert(threw);
}

void WriteAttributes(const std::filesystem::path &path) {
    const std::vector<std::int32_t> values{
        0, 40, 5,
        1, 10, 7,
        2, 30, 7,
        3, 20, 9,
        4, 20, 7,
    };
    std::ofstream stream(path, std::ios::binary | std::ios::trunc);
    assert(stream);
    WriteUint32(stream, multi_attr::AttributeStore::kMagic);
    WriteUint32(stream, multi_attr::AttributeStore::kVersion);
    WriteUint64(stream, 5);
    WriteUint32(stream, 3);
    for (const auto value : values) {
        WriteInt32(stream, value);
    }
    assert(stream);
}

template <typename Callable>
void ExpectInvalidArgumentContaining(Callable &&callable,
                                     const std::string &needle) {
    bool threw = false;
    try {
        callable();
    } catch (const std::invalid_argument &error) {
        threw = true;
        assert(std::string(error.what()).find(needle) != std::string::npos);
    }
    assert(threw);
}

}  // namespace

int main() {
    const auto directory = std::filesystem::temp_directory_path() /
                           "dynamic_segment_graph_dynamic_attribute_range_index_test";
    std::filesystem::remove_all(directory);
    std::filesystem::create_directories(directory);
    const auto path = directory / "attributes.bin";
    WriteAttributes(path);

    const auto attributes = multi_attr::AttributeStore::load(path.string());
    multi_attr::DynamicAttributeRangeIndex index;
    index.build(attributes, {0U, 2U, 4U});
    assert(index.pointCount() == 5U);
    assert(index.indexedCount() == 3U);
    assert(index.dim() == 3U);
    assert(index.rangeCount(1U, 20, 30) == 2U);
    assert((index.rangeLabels(1U, 20, 30) ==
            std::vector<unsigned>{4U, 2U}));

    index.insert(attributes, 3U);
    assert(index.rangeCount(1U, 20, 30) == 3U);
    assert((index.rangeLabels(1U, 20, 30) ==
            std::vector<unsigned>{3U, 4U, 2U}));

    ExpectInvalidArgumentContaining(
        [&] { index.build(attributes, {0U, 0U}); }, "duplicate");
    ExpectInvalidArgumentContaining(
        [&] { index.insert(attributes, 3U); }, "already");
    ExpectInvalidArgumentContaining(
        [&] { index.insert(attributes, 5U); }, "label");
    ExpectInvalidArgumentContaining(
        [&] { (void)index.rangeCount(3U, 20, 30); }, "dimension");
    ExpectInvalidArgumentContaining(
        [&] { (void)index.rangeLabels(1U, 30, 20); }, "lower");

    multi_attr::DynamicAttributeRangeIndex identical;
    identical.build(attributes, {0U, 2U, 4U});
    identical.insert(attributes, 3U);
    for (std::size_t dimension = 0; dimension < attributes.dim(); ++dimension) {
        assert(index.rangeLabels(dimension, -100, 100) ==
               identical.rangeLabels(dimension, -100, 100));
    }
    assert((index.indexedLabels() == std::vector<unsigned>{0U, 2U, 3U, 4U}));

    const auto index_dir = directory / "snapshot";
    const multi_attr::DynamicAttributeRangeIndexPersistence identity{
        5U, 3U, std::string(64, 'a'), std::string(64, 'b'),
        std::string(64, 'c')};
    index.save(index_dir.string(), identity);
    auto loaded = multi_attr::DynamicAttributeRangeIndex::load(
        index_dir.string(), attributes, identity);
    assert(loaded.indexedLabels() == index.indexedLabels());
    assert(loaded.rangeLabels(1U, 20, 30) == index.rangeLabels(1U, 20, 30));

    auto short_hash = identity;
    short_hash.attr_sha256.pop_back();
    ExpectInvalidArgumentContaining(
        [&] { index.save(index_dir.string(), short_hash); }, "SHA-256");
    auto uppercase_hash = identity;
    uppercase_hash.initial_sha256[0] = 'A';
    ExpectInvalidArgumentContaining(
        [&] { index.save(index_dir.string(), uppercase_hash); }, "SHA-256");
    auto non_hex_hash = identity;
    non_hex_hash.remaining_sha256[0] = 'g';
    ExpectInvalidArgumentContaining(
        [&] { index.save(index_dir.string(), non_hex_hash); }, "SHA-256");

    const auto meta_path = index_dir / "meta.bin";
    const auto entries_path = index_dir / "entries.bin";
    const auto valid_meta = ReadBytes(meta_path);
    const auto valid_entries = ReadBytes(entries_path);
    const auto check_bad_meta = [&](auto mutate) {
        auto bytes = valid_meta;
        mutate(bytes);
        WriteBytes(meta_path, bytes);
        ExpectLoadFailure(index_dir, attributes, identity);
        WriteBytes(meta_path, valid_meta);
    };
    const auto check_bad_entries = [&](auto mutate) {
        auto bytes = valid_entries;
        mutate(bytes);
        WriteBytes(entries_path, bytes);
        ExpectLoadFailure(index_dir, attributes, identity);
        WriteBytes(entries_path, valid_entries);
    };
    check_bad_meta([](auto &bytes) { SetUint32(bytes, 0U, 0U); });
    check_bad_meta([](auto &bytes) { SetUint32(bytes, 4U, 2U); });
    check_bad_meta([](auto &bytes) { bytes.pop_back(); });
    check_bad_meta([](auto &bytes) { bytes.push_back('\0'); });
    check_bad_entries([](auto &bytes) { SetUint32(bytes, 0U, 0U); });
    check_bad_entries([](auto &bytes) { SetUint32(bytes, 4U, 2U); });
    check_bad_entries([](auto &bytes) { bytes.pop_back(); });
    check_bad_entries([](auto &bytes) { bytes.push_back('\0'); });
    check_bad_entries([](auto &bytes) {
        for (std::size_t offset = 0; offset < 8U; ++offset) {
            std::swap(bytes[28U + offset], bytes[36U + offset]);
        }
    });
    check_bad_entries([](auto &bytes) {
        SetUint32(bytes, 36U, 0U);
        SetUint32(bytes, 40U, 0U);
    });
    {
        auto bytes = valid_entries;
        SetUint32(bytes, 68U, 10U);
        SetUint32(bytes, 72U, 1U);
        WriteBytes(entries_path, bytes);
        ExpectInvalidArgumentContaining(
            [&] {
                (void)multi_attr::DynamicAttributeRangeIndex::load(
                    index_dir.string(), attributes, identity);
            },
            "membership");
        WriteBytes(entries_path, valid_entries);
    }
    auto wrong_attr = identity;
    wrong_attr.attr_sha256 = std::string(64, 'd');
    ExpectInvalidArgumentContaining(
        [&] {
            (void)multi_attr::DynamicAttributeRangeIndex::load(
                index_dir.string(), attributes, wrong_attr);
        },
        "identity mismatch");
    auto wrong_initial = identity;
    wrong_initial.initial_sha256 = std::string(64, 'e');
    ExpectInvalidArgumentContaining(
        [&] {
            (void)multi_attr::DynamicAttributeRangeIndex::load(
                index_dir.string(), attributes, wrong_initial);
        },
        "identity mismatch");
    auto wrong_remaining = identity;
    wrong_remaining.remaining_sha256 = std::string(64, 'f');
    ExpectInvalidArgumentContaining(
        [&] {
            (void)multi_attr::DynamicAttributeRangeIndex::load(
                index_dir.string(), attributes, wrong_remaining);
        },
        "identity mismatch");

    multi_attr::dynamic_attribute_range_index_test::SetPublicationFaults(
        multi_attr::dynamic_attribute_range_index_test::kFailStagingInstall |
        multi_attr::dynamic_attribute_range_index_test::kFailBackupRestore);
    bool publication_threw = false;
    try {
        index.save(index_dir.string(), identity);
    } catch (const std::runtime_error &error) {
        publication_threw = true;
        assert(std::string(error.what()).find("restore") != std::string::npos);
    }
    multi_attr::dynamic_attribute_range_index_test::SetPublicationFaults(
        multi_attr::dynamic_attribute_range_index_test::kNoPublicationFault);
    assert(publication_threw);
    const auto retained_backups = FindBackupDirectories(index_dir);
    assert(retained_backups.size() == 1U);
    assert(std::filesystem::is_regular_file(retained_backups.front() / "meta.bin"));
    std::filesystem::remove_all(retained_backups.front());

    std::filesystem::remove_all(directory);
    return 0;
}
