#include "multi_attr/dynamic_label_split.h"
#include "multi_attr/sha256.h"

#include <cassert>
#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

template <typename Callable>
void ExpectThrowsContaining(Callable &&callable, const std::string &needle) {
    bool threw = false;
    try {
        callable();
    } catch (const std::exception &error) {
        threw = true;
        assert(std::string(error.what()).find(needle) != std::string::npos);
    }
    assert(threw);
}

template <typename Callable>
void ExpectThrows(Callable &&callable) {
    bool threw = false;
    try {
        callable();
    } catch (const std::exception &) {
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

void OverwriteUint64(const std::filesystem::path &path,
                     std::streamoff offset,
                     std::uint64_t value) {
    std::fstream stream(path, std::ios::binary | std::ios::in | std::ios::out);
    assert(stream);
    stream.seekp(offset);
    std::array<char, 8> bytes{};
    for (unsigned i = 0; i < bytes.size(); ++i) {
        bytes[i] = static_cast<char>((value >> (8U * i)) & 0xffU);
    }
    stream.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    assert(stream);
}

std::vector<unsigned char> ReadBytes(const std::filesystem::path &path) {
    std::ifstream input(path, std::ios::binary);
    assert(input);
    return std::vector<unsigned char>(std::istreambuf_iterator<char>(input),
                                      std::istreambuf_iterator<char>());
}

void WriteBytes(const std::filesystem::path &path,
                const std::vector<unsigned char> &bytes) {
    std::ofstream output(path, std::ios::binary | std::ios::trunc);
    assert(output);
    output.write(reinterpret_cast<const char *>(bytes.data()),
                 static_cast<std::streamsize>(bytes.size()));
    assert(output);
}

std::string ReadText(const std::filesystem::path &path) {
    std::ifstream input(path);
    assert(input);
    return std::string(std::istreambuf_iterator<char>(input),
                       std::istreambuf_iterator<char>());
}

void WriteText(const std::filesystem::path &path, const std::string &text) {
    std::ofstream output(path, std::ios::trunc);
    assert(output);
    output << text;
    assert(output);
}

std::string ReplaceLineValue(std::string text,
                             const std::string &key,
                             const std::string &value) {
    const std::string prefix = key + "=";
    const auto begin = text.find(prefix);
    assert(begin != std::string::npos);
    const auto end = text.find('\n', begin);
    text.replace(begin + prefix.size(), end - begin - prefix.size(), value);
    return text;
}

std::string RemoveLine(std::string text, const std::string &key) {
    const std::string prefix = key + "=";
    const auto begin = text.find(prefix);
    assert(begin != std::string::npos);
    const auto end = text.find('\n', begin);
    text.erase(begin, end == std::string::npos ? text.size() - begin
                                               : end - begin + 1U);
    return text;
}

}  // namespace

int main() {
    assert(multi_attr::Sha256Bytes("", 0) ==
           "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    assert(multi_attr::Sha256Bytes("abc", 3) ==
           "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");

    const auto first = multi_attr::GenerateDynamicLabelSplit(64, 2025, 16);
    const auto second = multi_attr::GenerateDynamicLabelSplit(64, 2025, 16);
    assert(first.initial_labels == second.initial_labels);
    assert(first.remaining_labels == second.remaining_labels);
    assert(first.initial_labels.size() == 16);
    assert(first.remaining_labels.size() == 48);
    multi_attr::ValidateDynamicLabelSplit(first, 64);

    ExpectThrowsContaining(
        [] {
            (void)multi_attr::GenerateDynamicLabelSplit(
                static_cast<std::uint64_t>(std::numeric_limits<std::uint32_t>::max()) +
                    1U,
                2025, 1);
        },
        "uint32");
    ExpectThrowsContaining(
        [] { (void)multi_attr::GenerateDynamicLabelSplit(4, 2025, 0); },
        "initial_count");
    ExpectThrowsContaining(
        [] { (void)multi_attr::GenerateDynamicLabelSplit(4, 2025, 4); },
        "initial_count");

    multi_attr::DynamicLabelSplit duplicate{4, {0, 0}, {1, 2}};
    ExpectThrowsContaining(
        [&] { multi_attr::ValidateDynamicLabelSplit(duplicate, 4); }, "duplicate");

    multi_attr::DynamicLabelSplit overlap{4, {0, 1}, {1, 2, 3}};
    ExpectThrowsContaining(
        [&] { multi_attr::ValidateDynamicLabelSplit(overlap, 4); }, "overlap");

    multi_attr::DynamicLabelSplit out_of_range{4, {0, 4}, {1, 2, 3}};
    ExpectThrowsContaining(
        [&] { multi_attr::ValidateDynamicLabelSplit(out_of_range, 4); }, "out of range");

    multi_attr::DynamicLabelSplit empty_initial{4, {}, {0, 1, 2, 3}};
    ExpectThrowsContaining(
        [&] { multi_attr::ValidateDynamicLabelSplit(empty_initial, 4); }, "empty");

    multi_attr::DynamicLabelSplit empty_remaining{4, {0, 1, 2, 3}, {}};
    ExpectThrowsContaining(
        [&] { multi_attr::ValidateDynamicLabelSplit(empty_remaining, 4); }, "empty");

    multi_attr::DynamicLabelSplit incomplete{4, {0}, {1, 2}};
    ExpectThrowsContaining(
        [&] { multi_attr::ValidateDynamicLabelSplit(incomplete, 4); }, "cover");

    auto wrong_count = first;
    ExpectThrowsContaining(
        [&] { multi_attr::ValidateDynamicLabelSplit(wrong_count, 63); }, "point_count");

    const auto directory = std::filesystem::temp_directory_path() /
                           "dynamic_segment_graph_dynamic_label_split_test";
    std::filesystem::remove_all(directory);
    std::filesystem::create_directories(directory);
    const auto initial_path = directory / "initial_labels.bin";
    const auto remaining_path = directory / "remaining_labels.bin";
    multi_attr::SaveDynamicLabelFile(initial_path.string(),
                                     multi_attr::DynamicSplitRole::Initial,
                                     first.point_count, first.initial_labels);
    multi_attr::SaveDynamicLabelFile(remaining_path.string(),
                                     multi_attr::DynamicSplitRole::Remaining,
                                     first.point_count, first.remaining_labels);
    const auto loaded = multi_attr::LoadAndValidateDynamicLabelSplit(
        initial_path.string(), remaining_path.string(), first.point_count);
    assert(loaded.initial_labels == first.initial_labels);
    assert(loaded.remaining_labels == first.remaining_labels);
    assert(multi_attr::Sha256File(initial_path.string()) ==
           multi_attr::Sha256File(initial_path.string()));

    const auto CorruptCopy = [&](const std::string &name) {
        const auto path = directory / name;
        std::filesystem::copy_file(initial_path, path,
                                   std::filesystem::copy_options::overwrite_existing);
        return path;
    };

    const auto bad_magic = CorruptCopy("bad_magic.bin");
    OverwriteUint32(bad_magic, 0, 0U);
    ExpectThrows([&] {
        (void)multi_attr::LoadDynamicLabelFile(
            bad_magic.string(), multi_attr::DynamicSplitRole::Initial, 64);
    });

    const auto bad_version = CorruptCopy("bad_version.bin");
    OverwriteUint32(bad_version, 4, 2U);
    ExpectThrows([&] {
        (void)multi_attr::LoadDynamicLabelFile(
            bad_version.string(), multi_attr::DynamicSplitRole::Initial, 64);
    });

    const auto bad_role = CorruptCopy("bad_role.bin");
    OverwriteUint32(bad_role, 8, 2U);
    ExpectThrows([&] {
        (void)multi_attr::LoadDynamicLabelFile(
            bad_role.string(), multi_attr::DynamicSplitRole::Initial, 64);
    });

    const auto bad_reserved = CorruptCopy("bad_reserved.bin");
    OverwriteUint32(bad_reserved, 12, 1U);
    ExpectThrows([&] {
        (void)multi_attr::LoadDynamicLabelFile(
            bad_reserved.string(), multi_attr::DynamicSplitRole::Initial, 64);
    });

    const auto bad_point_count = CorruptCopy("bad_point_count.bin");
    OverwriteUint64(bad_point_count, 16, 63U);
    ExpectThrows([&] {
        (void)multi_attr::LoadDynamicLabelFile(
            bad_point_count.string(), multi_attr::DynamicSplitRole::Initial, 64);
    });

    const auto header_count_mismatch = CorruptCopy("header_count_mismatch.bin");
    OverwriteUint64(header_count_mismatch, 24, 17U);
    ExpectThrows([&] {
        (void)multi_attr::LoadDynamicLabelFile(
            header_count_mismatch.string(), multi_attr::DynamicSplitRole::Initial, 64);
    });

    const auto truncated_header = CorruptCopy("truncated_header.bin");
    std::filesystem::resize_file(truncated_header, 12U);
    ExpectThrows([&] {
        (void)multi_attr::LoadDynamicLabelFile(
            truncated_header.string(), multi_attr::DynamicSplitRole::Initial, 64);
    });

    const auto truncated_payload = CorruptCopy("truncated_payload.bin");
    std::filesystem::resize_file(
        truncated_payload, std::filesystem::file_size(truncated_payload) - 1U);
    ExpectThrows([&] {
        (void)multi_attr::LoadDynamicLabelFile(
            truncated_payload.string(), multi_attr::DynamicSplitRole::Initial, 64);
    });

    const auto trailing = CorruptCopy("trailing.bin");
    {
        std::ofstream stream(trailing, std::ios::binary | std::ios::app);
        stream.put('\0');
        assert(stream);
    }
    ExpectThrows([&] {
        (void)multi_attr::LoadDynamicLabelFile(
            trailing.string(), multi_attr::DynamicSplitRole::Initial, 64);
    });

    const auto duplicate_payload = CorruptCopy("duplicate_payload.bin");
    OverwriteUint32(duplicate_payload, 36, first.initial_labels.front());
    ExpectThrows([&] {
        (void)multi_attr::LoadDynamicLabelFile(
            duplicate_payload.string(), multi_attr::DynamicSplitRole::Initial, 64);
    });

    const auto out_of_range_payload = CorruptCopy("out_of_range_payload.bin");
    OverwriteUint32(out_of_range_payload, 32, 64U);
    ExpectThrows([&] {
        (void)multi_attr::LoadDynamicLabelFile(
            out_of_range_payload.string(), multi_attr::DynamicSplitRole::Initial, 64);
    });

    ExpectThrows([&] {
        (void)multi_attr::LoadAndValidateDynamicLabelSplit(
            remaining_path.string(), initial_path.string(), 64);
    });

    const auto published_initial = directory / "published_initial.bin";
    const auto published_remaining = directory / "published_remaining.bin";
    const auto sidecar = directory / "split.phase51.config";
    const auto manifest = multi_attr::PublishDynamicLabelSplit(
        first, published_initial.string(), published_remaining.string(),
        sidecar.string(), 2025, std::string("0.25"), std::nullopt);
    assert(manifest.initial_count == 16U);
    assert(manifest.remaining_count == 48U);
    assert(manifest.initial_size_bytes ==
           std::filesystem::file_size(published_initial));
    assert(manifest.remaining_size_bytes ==
           std::filesystem::file_size(published_remaining));
    const auto artifact = multi_attr::LoadAndValidateDynamicSplitArtifact(
        sidecar.string(), 64, 2025, published_initial.string(),
        published_remaining.string());
    assert(artifact.initial_labels == first.initial_labels);
    assert(artifact.remaining_labels == first.remaining_labels);

    const std::string valid_sidecar = ReadText(sidecar);
    const std::vector<std::string> stable_keys{
        "format_version", "generator_version", "N", "seed", "initial_ratio",
        "initial_count", "remaining_count", "initial_path", "remaining_path",
        "initial_size_bytes", "remaining_size_bytes", "initial_sha256",
        "remaining_sha256",
    };
    std::size_t previous = 0;
    for (const auto &key : stable_keys) {
        const auto position = valid_sidecar.find(key + "=");
        assert(position != std::string::npos);
        assert(position >= previous);
        previous = position;
    }

    const auto ExpectSidecarFailure = [&](const std::string &content) {
        WriteText(sidecar, content);
        ExpectThrows([&] {
            (void)multi_attr::LoadAndValidateDynamicSplitArtifact(
                sidecar.string(), 64, 2025, published_initial.string(),
                published_remaining.string());
        });
        WriteText(sidecar, valid_sidecar);
    };
    ExpectSidecarFailure(valid_sidecar + "unknown_key=value\n");
    ExpectSidecarFailure(valid_sidecar + "seed=2025\n");
    ExpectSidecarFailure(RemoveLine(valid_sidecar, "remaining_sha256"));
    ExpectSidecarFailure(ReplaceLineValue(valid_sidecar, "initial_count", "bad"));
    ExpectSidecarFailure(ReplaceLineValue(valid_sidecar, "initial_path", "wrong.bin"));
    ExpectSidecarFailure(
        ReplaceLineValue(valid_sidecar, "initial_size_bytes", "1"));
    ExpectSidecarFailure(
        ReplaceLineValue(valid_sidecar, "initial_sha256", std::string(64, '0')));

    const auto initial_bytes = ReadBytes(published_initial);
    auto altered = initial_bytes;
    altered.back() ^= 0x01U;
    WriteBytes(published_initial, altered);
    ExpectThrows([&] {
        (void)multi_attr::LoadAndValidateDynamicSplitArtifact(
            sidecar.string(), 64, 2025, published_initial.string(),
            published_remaining.string());
    });
    WriteBytes(published_initial, initial_bytes);

    const auto protected_directory = directory / "protected";
    std::filesystem::create_directory(protected_directory);
    const auto protected_initial = protected_directory / "initial.bin";
    const auto protected_remaining = protected_directory / "remaining.bin";
    const auto protected_sidecar = protected_directory / "split.config";
    (void)multi_attr::PublishDynamicLabelSplit(
        first, protected_initial.string(), protected_remaining.string(),
        protected_sidecar.string(), 2025, std::nullopt, 16U);
    const auto protected_initial_before = ReadBytes(protected_initial);
    const auto protected_remaining_before = ReadBytes(protected_remaining);
    const auto protected_sidecar_before = ReadBytes(protected_sidecar);
    std::filesystem::permissions(
        protected_directory,
        std::filesystem::perms::owner_read | std::filesystem::perms::owner_exec,
        std::filesystem::perm_options::replace);
    ExpectThrows([&] {
        (void)multi_attr::PublishDynamicLabelSplit(
            first, protected_initial.string(), protected_remaining.string(),
            protected_sidecar.string(), 2025, std::nullopt, 16U);
    });
    assert(ReadBytes(protected_initial) == protected_initial_before);
    assert(ReadBytes(protected_remaining) == protected_remaining_before);
    assert(ReadBytes(protected_sidecar) == protected_sidecar_before);
    std::filesystem::permissions(protected_directory,
                                 std::filesystem::perms::owner_all,
                                 std::filesystem::perm_options::replace);

    std::filesystem::remove_all(directory);
    return 0;
}
