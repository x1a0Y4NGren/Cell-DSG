#include "multi_attr/attribute_store.h"

#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Byte = unsigned char;

template <typename Callable>
void ExpectRuntimeError(Callable &&callable) {
    bool threw = false;
    try {
        callable();
    } catch (const std::runtime_error &) {
        threw = true;
    }
    assert(threw);
}

template <typename Callable>
void ExpectRuntimeErrorContaining(Callable &&callable, const std::string &needle) {
    bool threw = false;
    try {
        callable();
    } catch (const std::runtime_error &error) {
        threw = true;
        assert(std::string(error.what()).find(needle) != std::string::npos);
    }
    assert(threw);
}

template <typename Callable>
void ExpectRuntimeErrorContainingBoth(Callable &&callable,
                                      const std::string &first,
                                      const std::string &second) {
    bool threw = false;
    try {
        callable();
    } catch (const std::runtime_error &error) {
        threw = true;
        const std::string message(error.what());
        assert(message.find(first) != std::string::npos);
        assert(message.find(second) != std::string::npos);
    }
    assert(threw);
}

template <typename Callable>
void ExpectOutOfRange(Callable &&callable) {
    bool threw = false;
    try {
        callable();
    } catch (const std::out_of_range &) {
        threw = true;
    }
    assert(threw);
}

template <typename Callable>
void ExpectInvalidArgument(Callable &&callable) {
    bool threw = false;
    try {
        callable();
    } catch (const std::invalid_argument &) {
        threw = true;
    }
    assert(threw);
}

void OverwriteUint32(const std::filesystem::path &path,
                     std::streamoff offset,
                     std::uint32_t value) {
    std::fstream stream(path, std::ios::binary | std::ios::in | std::ios::out);
    assert(stream);
    stream.seekp(offset);
    const std::array<char, 4> bytes{
        static_cast<char>(value & 0xffU),
        static_cast<char>((value >> 8U) & 0xffU),
        static_cast<char>((value >> 16U) & 0xffU),
        static_cast<char>((value >> 24U) & 0xffU),
    };
    stream.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    assert(stream);
}

void WriteBytes(const std::filesystem::path &path, const std::vector<Byte> &bytes) {
    std::ofstream stream(path, std::ios::binary | std::ios::trunc);
    assert(stream);
    stream.write(reinterpret_cast<const char *>(bytes.data()),
                 static_cast<std::streamsize>(bytes.size()));
    assert(stream);
}

std::vector<Byte> ReadBytes(const std::filesystem::path &path) {
    std::ifstream stream(path, std::ios::binary);
    assert(stream);
    return std::vector<Byte>(std::istreambuf_iterator<char>(stream),
                             std::istreambuf_iterator<char>());
}

bool HasTemporarySibling(const std::filesystem::path &final_path) {
    const auto prefix = final_path.filename().string() + ".tmp.";
    for (const auto &entry : std::filesystem::directory_iterator(final_path.parent_path())) {
        if (entry.path().filename().string().rfind(prefix, 0) == 0) {
            return true;
        }
    }
    return false;
}

}  // namespace

int main(int argc, char **argv) {
    if (argc == 3 && std::string(argv[1]) == "--external") {
        const auto external = multi_attr::AttributeStore::load(argv[2]);
        assert(external.size() == 8);
        assert(external.dim() == 3);
        for (std::size_t label = 0; label < external.size(); ++label) {
            assert(external.get(label, 0) == static_cast<std::int32_t>(label));
        }
        return 0;
    }
    assert(argc == 1);

    auto attrs = multi_attr::AttributeStore::GenerateSynthetic(4, 3, 2025, 9);
    assert(attrs.size() == 4);
    assert(attrs.dim() == 3);
    for (std::size_t label = 0; label < 4; ++label) {
        assert(attrs.get(label, 0) == static_cast<std::int32_t>(label));
    }

    const std::vector<multi_attr::AttributeBound> inclusive{{1, 1}, {0, 9}, {0, 9}};
    assert(attrs.satisfies(1, inclusive));
    assert(!attrs.satisfies(0, inclusive));

    auto same = multi_attr::AttributeStore::GenerateSynthetic(4, 3, 2025, 9);
    auto other = multi_attr::AttributeStore::GenerateSynthetic(4, 3, 2026, 9);
    for (std::size_t label = 0; label < 4; ++label) {
        for (std::uint32_t dim = 0; dim < 3; ++dim) {
            assert(attrs.get(label, dim) == same.get(label, dim));
        }
    }
    bool secondary_changed = false;
    for (std::size_t label = 0; label < 4; ++label) {
        secondary_changed |= attrs.get(label, 1) != other.get(label, 1);
        secondary_changed |= attrs.get(label, 2) != other.get(label, 2);
    }
    assert(secondary_changed);

    ExpectInvalidArgument([&] {
        (void)multi_attr::AttributeStore::GenerateSynthetic(0, 1, 2025, 9);
    });
    ExpectInvalidArgument([&] {
        (void)multi_attr::AttributeStore::GenerateSynthetic(4, 0, 2025, 9);
    });

    const auto test_directory =
        std::filesystem::temp_directory_path() / "dynamic_segment_graph_attribute_store_test";
    std::filesystem::remove_all(test_directory);
    std::filesystem::create_directories(test_directory);

    const auto valid = test_directory / "valid.bin";
    attrs.save(valid.string());
    const auto loaded = multi_attr::AttributeStore::load(valid.string());
    assert(loaded.size() == attrs.size());
    assert(loaded.dim() == attrs.dim());
    for (std::size_t label = 0; label < attrs.size(); ++label) {
        for (std::uint32_t dimension = 0; dimension < attrs.dim(); ++dimension) {
            assert(loaded.get(label, dimension) == attrs.get(label, dimension));
        }
    }
    assert(!HasTemporarySibling(valid));

    const auto one_dimensional =
        multi_attr::AttributeStore::GenerateSynthetic(4, 1, 2025, 9);
    const auto one_dimensional_path = test_directory / "one_dimensional.bin";
    one_dimensional.save(one_dimensional_path.string());
    const auto loaded_one_dimensional =
        multi_attr::AttributeStore::load(one_dimensional_path.string());
    assert(loaded_one_dimensional.size() == 4);
    assert(loaded_one_dimensional.dim() == 1);
    for (std::size_t label = 0; label < 4; ++label) {
        assert(loaded_one_dimensional.get(label, 0) ==
               static_cast<std::int32_t>(label));
    }

    const auto protected_directory = test_directory / "protected";
    std::filesystem::create_directory(protected_directory);
    const auto protected_final = protected_directory / "attrs.bin";
    const std::vector<Byte> sentinel{0x73, 0x61, 0x66, 0x65};
    WriteBytes(protected_final, sentinel);
    std::filesystem::permissions(
        protected_directory,
        std::filesystem::perms::owner_read | std::filesystem::perms::owner_exec,
        std::filesystem::perm_options::replace);
    ExpectRuntimeError([&] { attrs.save(protected_final.string()); });
    assert(ReadBytes(protected_final) == sentinel);
    assert(!HasTemporarySibling(protected_final));
    std::filesystem::permissions(protected_directory,
                                 std::filesystem::perms::owner_all,
                                 std::filesystem::perm_options::replace);

    const std::vector<Byte> little_endian_bytes{
        0x52, 0x54, 0x54, 0x41,                          // magic: 0x41545452
        0x01, 0x00, 0x00, 0x00,                          // version: 1
        0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,  // point_count: 2
        0x02, 0x00, 0x00, 0x00,                          // attr_dim: 2
        0x00, 0x00, 0x00, 0x00,                          // row 0 attr0: 0
        0xff, 0xff, 0xff, 0xff,                          // row 0 attr1: -1
        0x01, 0x00, 0x00, 0x00,                          // row 1 attr0: 1
        0x2a, 0x00, 0x00, 0x00,                          // row 1 attr1: 42
    };
    const auto little_endian = test_directory / "little_endian.bin";
    WriteBytes(little_endian, little_endian_bytes);
    const auto decoded = multi_attr::AttributeStore::load(little_endian.string());
    assert(decoded.size() == 2);
    assert(decoded.dim() == 2);
    assert(decoded.get(0, 0) == 0);
    assert(decoded.get(0, 1) == -1);
    assert(decoded.get(1, 0) == 1);
    assert(decoded.get(1, 1) == 42);
    const auto little_endian_resaved = test_directory / "little_endian_resaved.bin";
    decoded.save(little_endian_resaved.string());
    assert(ReadBytes(little_endian_resaved) == little_endian_bytes);

    const std::vector<Byte> invalid_attr0_bytes{
        0x52, 0x54, 0x54, 0x41,                          // magic: 0x41545452
        0x01, 0x00, 0x00, 0x00,                          // version: 1
        0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,  // point_count: 2
        0x02, 0x00, 0x00, 0x00,                          // attr_dim: 2
        0x00, 0x00, 0x00, 0x00,                          // row 0 attr0: 0
        0x07, 0x00, 0x00, 0x00,                          // row 0 attr1: 7
        0x63, 0x00, 0x00, 0x00,                          // row 1 attr0: 99 (invalid)
        0x08, 0x00, 0x00, 0x00,                          // row 1 attr1: 8
    };
    const auto invalid_attr0 = test_directory / "invalid_attr0.bin";
    WriteBytes(invalid_attr0, invalid_attr0_bytes);
    ExpectRuntimeErrorContaining(
        [&] { (void)multi_attr::AttributeStore::load(invalid_attr0.string()); },
        invalid_attr0.string());

    const std::vector<Byte> excessive_point_count_bytes{
        0x52, 0x54, 0x54, 0x41,                          // magic: 0x41545452
        0x01, 0x00, 0x00, 0x00,                          // version: 1
        0x01, 0x00, 0x00, 0x80, 0x00, 0x00, 0x00, 0x00,  // point_count: INT32_MAX + 2
        0x01, 0x00, 0x00, 0x00,                          // attr_dim: 1
    };
    const auto excessive_point_count = test_directory / "excessive_point_count.bin";
    WriteBytes(excessive_point_count, excessive_point_count_bytes);
    ExpectRuntimeErrorContainingBoth(
        [&] { (void)multi_attr::AttributeStore::load(excessive_point_count.string()); },
        "point count", excessive_point_count.string());

    const std::vector<Byte> zero_points_bytes{
        0x52, 0x54, 0x54, 0x41, 0x01, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x01, 0x00, 0x00, 0x00,
    };
    const auto zero_points = test_directory / "zero_points.bin";
    WriteBytes(zero_points, zero_points_bytes);
    ExpectRuntimeErrorContaining(
        [&] { (void)multi_attr::AttributeStore::load(zero_points.string()); },
        zero_points.string());

    const std::vector<Byte> zero_dimensions_bytes{
        0x52, 0x54, 0x54, 0x41, 0x01, 0x00, 0x00, 0x00,
        0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00,
    };
    const auto zero_dimensions = test_directory / "zero_dimensions.bin";
    WriteBytes(zero_dimensions, zero_dimensions_bytes);
    ExpectRuntimeErrorContaining(
        [&] { (void)multi_attr::AttributeStore::load(zero_dimensions.string()); },
        zero_dimensions.string());

    const auto bad_magic = test_directory / "bad_magic.bin";
    std::filesystem::copy_file(valid, bad_magic);
    OverwriteUint32(bad_magic, 0, multi_attr::AttributeStore::kMagic + 1U);
    ExpectRuntimeError([&] { multi_attr::AttributeStore::load(bad_magic.string()); });

    const auto bad_version = test_directory / "bad_version.bin";
    std::filesystem::copy_file(valid, bad_version);
    OverwriteUint32(bad_version, sizeof(std::uint32_t),
                    multi_attr::AttributeStore::kVersion + 1U);
    ExpectRuntimeError([&] { multi_attr::AttributeStore::load(bad_version.string()); });

    const auto truncated = test_directory / "truncated.bin";
    std::filesystem::copy_file(valid, truncated);
    std::filesystem::resize_file(truncated, std::filesystem::file_size(truncated) - 1U);
    ExpectRuntimeError([&] { multi_attr::AttributeStore::load(truncated.string()); });

    const auto trailing_bytes = test_directory / "trailing_bytes.bin";
    std::filesystem::copy_file(valid, trailing_bytes);
    {
        std::ofstream stream(trailing_bytes, std::ios::binary | std::ios::app);
        const char trailing = '\0';
        stream.write(&trailing, 1);
        assert(stream);
    }
    ExpectRuntimeError([&] { multi_attr::AttributeStore::load(trailing_bytes.string()); });

    ExpectOutOfRange([&] { (void)attrs.get(4, 0); });
    ExpectOutOfRange([&] { (void)attrs.get(0, 3); });
    ExpectInvalidArgument([&] { (void)attrs.satisfies(0, {{0, 1}}); });
    ExpectInvalidArgument([&] {
        (void)attrs.satisfies(0, {{1, 0}, {0, 9}, {0, 9}});
    });
    ExpectInvalidArgument([&] {
        (void)attrs.satisfies(0, {{1, 1}, {1, 0}, {0, 9}});
    });

    std::filesystem::remove_all(test_directory);
    return 0;
}
