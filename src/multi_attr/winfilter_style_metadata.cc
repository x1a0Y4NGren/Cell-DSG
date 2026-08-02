#include "multi_attr/winfilter_style_metadata.h"

#include "multi_attr/segment_tree_layout.h"

#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace multi_attr {
namespace {

constexpr std::uintmax_t kVersion1FixedHeaderSize = 44;
constexpr std::uintmax_t kVersion2FixedHeaderSize = 52;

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

std::uint32_t ReadUint32(std::istream &stream, const std::string &path) {
    std::uint32_t value = 0;
    for (unsigned shift = 0; shift < 32; shift += 8) {
        const int byte = stream.get();
        if (byte == std::char_traits<char>::eof()) {
            throw std::runtime_error("metadata payload is truncated: " + path);
        }
        value |= static_cast<std::uint32_t>(
                     static_cast<unsigned char>(byte))
                 << shift;
    }
    return value;
}

std::uint64_t ReadUint64(std::istream &stream, const std::string &path) {
    std::uint64_t value = 0;
    for (unsigned shift = 0; shift < 64; shift += 8) {
        const int byte = stream.get();
        if (byte == std::char_traits<char>::eof()) {
            throw std::runtime_error("metadata payload is truncated: " + path);
        }
        value |= static_cast<std::uint64_t>(
                     static_cast<unsigned char>(byte))
                 << shift;
    }
    return value;
}

std::uintmax_t CheckedPayloadSize(std::uintmax_t fixed_header_size,
                                  std::uint64_t indexed_point_count,
                                  std::uint64_t node_count) {
    constexpr std::uintmax_t max =
        std::numeric_limits<std::uintmax_t>::max();
    if (indexed_point_count > (max - fixed_header_size - 8U) / 8U) {
        throw std::runtime_error("metadata indexed_point_count size overflow");
    }
    const auto after_points =
        fixed_header_size +
        static_cast<std::uintmax_t>(indexed_point_count) * 8U + 8U;
    if (node_count > (max - after_points) / 24U) {
        throw std::runtime_error("metadata HNSW node count size overflow");
    }
    return after_points + static_cast<std::uintmax_t>(node_count) * 24U;
}

void ValidatePointCounts(std::uint64_t dataset_point_count,
                         std::uint64_t indexed_point_count) {
    if (dataset_point_count == 0) {
        throw std::invalid_argument("dataset_point_count must be positive");
    }
    if (dataset_point_count > std::numeric_limits<std::uint32_t>::max()) {
        throw std::invalid_argument("dataset_point_count exceeds label range");
    }
    if (indexed_point_count == 0 ||
        indexed_point_count > dataset_point_count) {
        throw std::invalid_argument(
            "indexed_point_count must be positive and no greater than dataset_point_count");
    }
    if (indexed_point_count > std::numeric_limits<std::size_t>::max()) {
        throw std::invalid_argument(
            "indexed_point_count cannot fit in memory");
    }
}

}  // namespace

void WinFilterStyleMetadata::validate() const {
    ValidatePointCounts(dataset_point_count, indexed_point_count);
    if (vector_dim == 0) {
        throw std::invalid_argument("vector_dim must be positive");
    }
    if (attr_dim == 0) {
        throw std::invalid_argument("attr_dim must be positive");
    }
    if (min_node_size == 0) {
        throw std::invalid_argument("min_node_size must be positive");
    }
    if (M < 2 || M > 10000) {
        throw std::invalid_argument("M must be between 2 and 10000");
    }
    if (ef_construction < M) {
        throw std::invalid_argument(
            "ef_construction must be at least M");
    }
    if (sorted_attr0.size() != indexed_point_count) {
        throw std::invalid_argument(
            "sorted_attr0 size must equal indexed_point_count");
    }
    if (sorted_labels.size() != indexed_point_count) {
        throw std::invalid_argument(
            "sorted_labels size must equal indexed_point_count");
    }

    std::unordered_set<std::uint32_t> seen;
    seen.reserve(sorted_labels.size());
    for (std::size_t index = 0; index < sorted_labels.size(); ++index) {
        const auto label = sorted_labels[index];
        if (label >= dataset_point_count) {
            throw std::invalid_argument("sorted label is outside range");
        }
        if (!seen.insert(label).second) {
            throw std::invalid_argument("sorted labels contain a duplicate");
        }
        if (index > 0) {
            const auto previous =
                std::make_pair(sorted_attr0[index - 1],
                               sorted_labels[index - 1]);
            const auto current =
                std::make_pair(sorted_attr0[index], sorted_labels[index]);
            if (current < previous) {
                throw std::invalid_argument(
                    "sorted attr0/label order is decreasing");
            }
        }
    }

    const SegmentTreeLayout layout(
        static_cast<std::size_t>(indexed_point_count));
    const auto expected =
        layout.nodesAtLeast(static_cast<std::size_t>(min_node_size));
    if (hnsw_nodes.size() != expected.size()) {
        throw std::invalid_argument(
            "HNSW node records do not match implicit tree");
    }
    std::unordered_set<std::uint64_t> node_ids;
    for (std::size_t index = 0; index < hnsw_nodes.size(); ++index) {
        const auto &record = hnsw_nodes[index];
        if (!node_ids.insert(record.id).second) {
            throw std::invalid_argument(
                "HNSW node records contain a duplicate id");
        }
        if (record.begin >= record.end || record.end > indexed_point_count ||
            record.end - record.begin < min_node_size ||
            record.id != expected[index].id ||
            record.begin != expected[index].begin ||
            record.end != expected[index].end) {
            throw std::invalid_argument(
                "HNSW node record does not match implicit tree");
        }
    }
}

void WinFilterStyleMetadata::save(const std::string &path) const {
    validate();
    std::ofstream stream(path, std::ios::binary | std::ios::trunc);
    if (!stream) {
        throw std::runtime_error("failed to open metadata for writing: " + path);
    }
    WriteUint32(stream, kMagic);
    WriteUint32(stream, kVersion);
    WriteUint64(stream, dataset_point_count);
    WriteUint64(stream, indexed_point_count);
    WriteUint32(stream, vector_dim);
    WriteUint32(stream, attr_dim);
    WriteUint64(stream, min_node_size);
    WriteUint32(stream, M);
    WriteUint32(stream, ef_construction);
    WriteUint32(stream, seed);
    for (const auto value : sorted_attr0) {
        WriteUint32(stream, static_cast<std::uint32_t>(value));
    }
    for (const auto label : sorted_labels) {
        WriteUint32(stream, label);
    }
    WriteUint64(stream, static_cast<std::uint64_t>(hnsw_nodes.size()));
    for (const auto &node : hnsw_nodes) {
        WriteUint64(stream, node.id);
        WriteUint64(stream, node.begin);
        WriteUint64(stream, node.end);
    }
    stream.flush();
    if (!stream) {
        throw std::runtime_error("failed to write metadata payload: " + path);
    }
}

WinFilterStyleMetadata WinFilterStyleMetadata::load(const std::string &path) {
    std::error_code size_error;
    const auto file_size = std::filesystem::file_size(path, size_error);
    if (size_error) {
        throw std::runtime_error("failed to inspect metadata file: " + path);
    }
    if (file_size < 8U) {
        throw std::runtime_error("metadata payload is truncated: " + path);
    }
    std::ifstream stream(path, std::ios::binary);
    if (!stream) {
        throw std::runtime_error("failed to open metadata file: " + path);
    }

    const auto magic = ReadUint32(stream, path);
    if (magic != kMagic) {
        throw std::runtime_error("metadata magic does not match: " + path);
    }
    const auto version = ReadUint32(stream, path);
    WinFilterStyleMetadata metadata;
    std::uintmax_t fixed_header_size = 0;
    if (version == kVersion1) {
        const auto old_count = ReadUint64(stream, path);
        metadata.dataset_point_count = old_count;
        metadata.indexed_point_count = old_count;
        fixed_header_size = kVersion1FixedHeaderSize;
    } else if (version == kVersion) {
        metadata.dataset_point_count = ReadUint64(stream, path);
        metadata.indexed_point_count = ReadUint64(stream, path);
        fixed_header_size = kVersion2FixedHeaderSize;
    } else {
        throw std::runtime_error("unsupported WinFilter metadata version: " + path);
    }
    metadata.vector_dim = ReadUint32(stream, path);
    metadata.attr_dim = ReadUint32(stream, path);
    metadata.min_node_size = ReadUint64(stream, path);
    metadata.M = ReadUint32(stream, path);
    metadata.ef_construction = ReadUint32(stream, path);
    metadata.seed = ReadUint32(stream, path);

    try {
        ValidatePointCounts(metadata.dataset_point_count,
                            metadata.indexed_point_count);
    } catch (const std::invalid_argument &error) {
        throw std::runtime_error(error.what() + std::string(": ") + path);
    }
    const auto minimum_size =
        CheckedPayloadSize(fixed_header_size, metadata.indexed_point_count, 0);
    if (file_size < minimum_size) {
        throw std::runtime_error("metadata payload is truncated: " + path);
    }
    const auto count = static_cast<std::size_t>(metadata.indexed_point_count);
    metadata.sorted_attr0.reserve(count);
    metadata.sorted_labels.reserve(count);
    for (std::size_t index = 0; index < count; ++index) {
        metadata.sorted_attr0.push_back(
            static_cast<std::int32_t>(ReadUint32(stream, path)));
    }
    for (std::size_t index = 0; index < count; ++index) {
        metadata.sorted_labels.push_back(ReadUint32(stream, path));
    }

    const auto node_count = ReadUint64(stream, path);
    if (node_count > std::numeric_limits<std::size_t>::max()) {
        throw std::runtime_error(
            "metadata HNSW node count cannot fit in memory");
    }
    const auto expected_size =
        CheckedPayloadSize(fixed_header_size, metadata.indexed_point_count,
                           node_count);
    if (file_size < expected_size) {
        throw std::runtime_error("metadata payload is truncated: " + path);
    }
    if (file_size > expected_size) {
        throw std::runtime_error("metadata contains trailing bytes: " + path);
    }
    metadata.hnsw_nodes.reserve(static_cast<std::size_t>(node_count));
    for (std::uint64_t index = 0; index < node_count; ++index) {
        metadata.hnsw_nodes.push_back(
            {ReadUint64(stream, path), ReadUint64(stream, path),
             ReadUint64(stream, path)});
    }
    metadata.validate();
    return metadata;
}

}  // namespace multi_attr
