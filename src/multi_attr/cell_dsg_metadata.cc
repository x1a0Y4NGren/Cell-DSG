#include "multi_attr/cell_dsg_metadata.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace multi_attr {
namespace {

constexpr std::uint32_t kLabelMagic = 0x434c424cU;
constexpr std::uint32_t kLabelVersion = 1U;
constexpr std::size_t kMetadataPrefixSize = 8U;
constexpr std::size_t kLegacyMetadataHeaderSize = 72U;
constexpr std::size_t kMetadataHeaderSize = 80U;
constexpr std::size_t kDimensionHeaderSize = 8U;
constexpr std::size_t kBucketSize = 9U;
constexpr std::size_t kCellRecordSize = 25U;
constexpr std::size_t kLabelHeaderSize = 16U;

class ByteReader {
public:
    ByteReader(const std::vector<std::uint8_t> &bytes, std::string path)
        : bytes_(bytes), path_(std::move(path)) {}

    std::size_t remaining() const noexcept { return bytes_.size() - offset_; }

    std::uint8_t readUint8(const std::string &field) {
        require(1, field);
        return bytes_[offset_++];
    }

    std::uint32_t readUint32(const std::string &field) {
        require(4, field);
        std::uint32_t value = 0;
        for (std::uint32_t byte = 0; byte < 4; ++byte) {
            value |= static_cast<std::uint32_t>(bytes_[offset_ + byte])
                     << (byte * 8U);
        }
        offset_ += 4;
        return value;
    }

    std::uint64_t readUint64(const std::string &field) {
        require(8, field);
        std::uint64_t value = 0;
        for (std::uint32_t byte = 0; byte < 8; ++byte) {
            value |= static_cast<std::uint64_t>(bytes_[offset_ + byte])
                     << (byte * 8U);
        }
        offset_ += 8;
        return value;
    }

    std::int32_t readInt32(const std::string &field) {
        const auto bits = readUint32(field);
        std::int32_t value = 0;
        static_assert(sizeof(value) == sizeof(bits), "int32 width mismatch");
        std::memcpy(&value, &bits, sizeof(value));
        return value;
    }

    float readFloat(const std::string &field) {
        const auto bits = readUint32(field);
        float value = 0.0F;
        static_assert(sizeof(value) == sizeof(bits), "float width mismatch");
        std::memcpy(&value, &bits, sizeof(value));
        return value;
    }

private:
    void require(std::size_t count, const std::string &field) const {
        if (count > remaining()) {
            throw std::runtime_error("truncated " + field + " in file: " + path_);
        }
    }

    const std::vector<std::uint8_t> &bytes_;
    std::string path_;
    std::size_t offset_ = 0;
};

std::vector<std::uint8_t> ReadFile(const std::string &path) {
    std::error_code error;
    const auto file_size = std::filesystem::file_size(path, error);
    if (error) {
        throw std::runtime_error("failed to inspect file: " + path);
    }
    if (file_size > std::numeric_limits<std::size_t>::max() ||
        file_size > std::vector<std::uint8_t>().max_size()) {
        throw std::runtime_error("file exceeds addressable storage: " + path);
    }
    std::ifstream stream(path, std::ios::binary);
    if (!stream) {
        throw std::runtime_error("failed to open file for reading: " + path);
    }
    std::vector<std::uint8_t> bytes(static_cast<std::size_t>(file_size));
    if (!bytes.empty()) {
        stream.read(reinterpret_cast<char *>(bytes.data()),
                    static_cast<std::streamsize>(bytes.size()));
        if (!stream) {
            throw std::runtime_error("failed to read file: " + path);
        }
    }
    return bytes;
}

class ByteWriter {
public:
    explicit ByteWriter(const std::string &path)
        : path_(path), stream_(path, std::ios::binary | std::ios::trunc) {
        if (!stream_) {
            throw std::runtime_error("failed to open file for writing: " + path_);
        }
    }

    void writeUint8(std::uint8_t value) {
        stream_.put(static_cast<char>(value));
        check();
    }

    void writeUint32(std::uint32_t value) {
        for (std::uint32_t byte = 0; byte < 4; ++byte) {
            writeUint8(static_cast<std::uint8_t>((value >> (byte * 8U)) & 0xffU));
        }
    }

    void writeUint64(std::uint64_t value) {
        for (std::uint32_t byte = 0; byte < 8; ++byte) {
            writeUint8(static_cast<std::uint8_t>((value >> (byte * 8U)) & 0xffU));
        }
    }

    void writeInt32(std::int32_t value) {
        std::uint32_t bits = 0;
        static_assert(sizeof(value) == sizeof(bits), "int32 width mismatch");
        std::memcpy(&bits, &value, sizeof(bits));
        writeUint32(bits);
    }

    void writeFloat(float value) {
        std::uint32_t bits = 0;
        static_assert(sizeof(value) == sizeof(bits), "float width mismatch");
        std::memcpy(&bits, &value, sizeof(bits));
        writeUint32(bits);
    }

    void finish() {
        stream_.flush();
        check();
        stream_.close();
        if (!stream_) {
            throw std::runtime_error("failed to close file: " + path_);
        }
    }

private:
    void check() const {
        if (!stream_) {
            throw std::runtime_error("failed to write file: " + path_);
        }
    }

    std::string path_;
    std::ofstream stream_;
};

void RequireProductFits(std::uint64_t count,
                        std::size_t width,
                        std::size_t remaining,
                        const std::string &field) {
    if (count > std::numeric_limits<std::size_t>::max()) {
        throw std::runtime_error(field + " exceeds addressable storage");
    }
    const auto addressable_count = static_cast<std::size_t>(count);
    if (addressable_count > remaining / width) {
        throw std::runtime_error("truncated file: " + field +
                                 " exceeds remaining file bytes");
    }
}

void ValidateHeaderScalars(const CellDsgMetadata &metadata) {
    if (metadata.point_count == 0) {
        throw std::invalid_argument("Cell-DSG point_count must be positive");
    }
    constexpr auto kMaximumPointCount =
        static_cast<std::uint64_t>(std::numeric_limits<std::uint32_t>::max()) + 1U;
    if (metadata.point_count > kMaximumPointCount ||
        metadata.point_count > std::numeric_limits<std::size_t>::max()) {
        throw std::invalid_argument(
            "Cell-DSG point_count exceeds the global-label range");
    }
    if (metadata.vector_dim == 0) {
        throw std::invalid_argument("Cell-DSG vector_dim must be positive");
    }
    if (metadata.attr_dim < 2) {
        throw std::invalid_argument("Cell-DSG attr_dim must be at least 2");
    }
    if (metadata.segments_per_attr == 0) {
        throw std::invalid_argument(
            "Cell-DSG segments_per_attr must be positive");
    }
    if (metadata.min_cell_size == 0) {
        throw std::invalid_argument("Cell-DSG min_cell_size must be positive");
    }
    if (metadata.dsg_k == 0) {
        throw std::invalid_argument("Cell-DSG dsg_k must be positive");
    }
    if (metadata.ef_construction == 0) {
        throw std::invalid_argument(
            "Cell-DSG ef_construction must be positive");
    }
    if (metadata.ef_max == 0) {
        throw std::invalid_argument("Cell-DSG ef_max must be positive");
    }
    if (!std::isfinite(metadata.alpha) || metadata.alpha <= 0.0F) {
        throw std::invalid_argument("Cell-DSG alpha must be finite and positive");
    }
}

}  // namespace

CellPartitionLayout CellDsgMetadata::partition() const {
    return CellPartitionLayout::fromPersisted(attr_dim, segments_per_attr,
                                              dimensions);
}

void CellDsgMetadata::validate() const {
    ValidateHeaderScalars(*this);
    if (indexed_label_count == 0 || indexed_label_count > point_count) {
        throw std::invalid_argument(
            "Cell-DSG indexed_label_count is outside point_count");
    }
    const auto layout = partition();
    if (total_cells != layout.totalCells()) {
        throw std::invalid_argument(
            "Cell-DSG total_cells does not match the persisted partition");
    }

    for (std::size_t index = 0; index < cells.size(); ++index) {
        const auto &cell = cells[index];
        if (cell.cell_id >= total_cells) {
            throw std::invalid_argument("Cell-DSG cell_id is out of range");
        }
        if (index != 0) {
            const auto previous = cells[index - 1U].cell_id;
            if (cell.cell_id == previous) {
                throw std::invalid_argument("Cell-DSG cell_id is duplicate");
            }
            if (cell.cell_id < previous) {
                throw std::invalid_argument("Cell-DSG cell records are not sorted");
            }
        }
    }

    std::uint64_t expected_offset = 0;
    for (const auto &cell : cells) {
        if (cell.label_count == 0) {
            throw std::invalid_argument("Cell-DSG label_count must be positive");
        }
        if (cell.label_offset < expected_offset) {
            throw std::invalid_argument("Cell-DSG label slices overlap");
        }
        if (cell.label_offset > expected_offset) {
            throw std::invalid_argument("Cell-DSG label slices contain a gap");
        }
        if (cell.label_count > indexed_label_count - expected_offset) {
            throw std::invalid_argument(
                "Cell-DSG label slice exceeds indexed_label_count");
        }
        expected_offset += cell.label_count;
        switch (cell.backend) {
            case CellBackend::Dsg:
                if (cell.label_count < min_cell_size) {
                    throw std::invalid_argument(
                        "Cell-DSG Dsg backend is below min_cell_size");
                }
                break;
            case CellBackend::BruteForce:
                if (cell.label_count >= min_cell_size) {
                    throw std::invalid_argument(
                        "Cell-DSG BruteForce backend is at or above min_cell_size");
                }
                break;
            default:
                throw std::invalid_argument("Cell-DSG backend value is invalid");
        }
    }
    if (expected_offset != indexed_label_count) {
        throw std::invalid_argument(
            "Cell-DSG label slices do not cover indexed_label_count");
    }
}

void CellDsgMetadata::save(const std::string &path) const {
    validate();
    ByteWriter writer(path);
    writer.writeUint32(kMagic);
    writer.writeUint32(kVersion);
    writer.writeUint64(point_count);
    writer.writeUint64(indexed_label_count);
    writer.writeUint32(vector_dim);
    writer.writeUint32(attr_dim);
    writer.writeUint32(segments_per_attr);
    writer.writeUint64(total_cells);
    writer.writeUint64(min_cell_size);
    writer.writeUint32(dsg_k);
    writer.writeUint32(ef_construction);
    writer.writeUint32(ef_max);
    writer.writeFloat(alpha);
    writer.writeUint32(seed);
    writer.writeUint64(attr_fingerprint);
    for (const auto &dimension : dimensions) {
        writer.writeInt32(dimension.minimum);
        writer.writeInt32(dimension.maximum);
        for (const auto &bucket : dimension.buckets) {
            writer.writeInt32(bucket.lower);
            writer.writeInt32(bucket.upper);
            writer.writeUint8(bucket.empty ? 1U : 0U);
        }
    }
    writer.writeUint64(static_cast<std::uint64_t>(cells.size()));
    for (const auto &cell : cells) {
        writer.writeUint64(cell.cell_id);
        writer.writeUint64(cell.label_offset);
        writer.writeUint64(cell.label_count);
        writer.writeUint8(static_cast<std::uint8_t>(cell.backend));
    }
    writer.finish();
}

CellDsgMetadata CellDsgMetadata::load(const std::string &path) {
    const auto bytes = ReadFile(path);
    ByteReader reader(bytes, path);
    if (reader.remaining() < kMetadataPrefixSize) {
        throw std::runtime_error("truncated Cell-DSG metadata header: " + path);
    }
    const auto magic = reader.readUint32("Cell-DSG metadata magic");
    const auto version = reader.readUint32("Cell-DSG metadata version");
    if (magic != kMagic) {
        throw std::runtime_error("invalid Cell-DSG metadata magic: " + path);
    }
    if (version != kLegacyVersion && version != kVersion) {
        throw std::runtime_error("unsupported Cell-DSG metadata version: " + path);
    }
    const auto header_size = version == kLegacyVersion
                                 ? kLegacyMetadataHeaderSize
                                 : kMetadataHeaderSize;
    if (bytes.size() < header_size) {
        throw std::runtime_error("truncated Cell-DSG metadata header: " + path);
    }

    CellDsgMetadata metadata;
    metadata.point_count = reader.readUint64("Cell-DSG point_count");
    metadata.indexed_label_count =
        version == kLegacyVersion
            ? metadata.point_count
            : reader.readUint64("Cell-DSG indexed_label_count");
    metadata.vector_dim = reader.readUint32("Cell-DSG vector_dim");
    metadata.attr_dim = reader.readUint32("Cell-DSG attr_dim");
    metadata.segments_per_attr =
        reader.readUint32("Cell-DSG segments_per_attr");
    metadata.total_cells = reader.readUint64("Cell-DSG total_cells");
    metadata.min_cell_size = reader.readUint64("Cell-DSG min_cell_size");
    metadata.dsg_k = reader.readUint32("Cell-DSG dsg_k");
    metadata.ef_construction = reader.readUint32("Cell-DSG ef_construction");
    metadata.ef_max = reader.readUint32("Cell-DSG ef_max");
    metadata.alpha = reader.readFloat("Cell-DSG alpha");
    metadata.seed = reader.readUint32("Cell-DSG seed");
    metadata.attr_fingerprint = reader.readUint64("Cell-DSG attr_fingerprint");
    ValidateHeaderScalars(metadata);

    const auto dimension_count =
        static_cast<std::uint64_t>(metadata.attr_dim - 1U);
    const auto dimension_width =
        static_cast<std::uint64_t>(kDimensionHeaderSize) +
        static_cast<std::uint64_t>(metadata.segments_per_attr) * kBucketSize;
    if (dimension_width > std::numeric_limits<std::size_t>::max()) {
        throw std::runtime_error(
            "metadata attr_dim/segments_per_attr exceed addressable storage");
    }
    if (reader.remaining() < 8U) {
        throw std::runtime_error("truncated Cell-DSG metadata dimensions: " + path);
    }
    RequireProductFits(dimension_count, static_cast<std::size_t>(dimension_width),
                       reader.remaining() - 8U,
                       "metadata attr_dim/segments_per_attr counts");
    if (dimension_count > metadata.dimensions.max_size()) {
        throw std::runtime_error("metadata attr_dim exceeds vector capacity");
    }
    metadata.dimensions.reserve(static_cast<std::size_t>(dimension_count));
    for (std::uint64_t dimension_index = 0; dimension_index < dimension_count;
         ++dimension_index) {
        SecondaryDimensionPartition dimension;
        dimension.minimum = reader.readInt32("Cell-DSG dimension minimum");
        dimension.maximum = reader.readInt32("Cell-DSG dimension maximum");
        if (metadata.segments_per_attr > dimension.buckets.max_size()) {
            throw std::runtime_error(
                "metadata segments_per_attr exceeds bucket vector capacity");
        }
        dimension.buckets.reserve(metadata.segments_per_attr);
        for (std::uint32_t bucket = 0; bucket < metadata.segments_per_attr;
             ++bucket) {
            BucketInterval interval;
            interval.lower = reader.readInt32("Cell-DSG bucket lower");
            interval.upper = reader.readInt32("Cell-DSG bucket upper");
            const auto empty = reader.readUint8("Cell-DSG bucket empty flag");
            if (empty > 1U) {
                throw std::runtime_error(
                    "invalid Cell-DSG bucket empty flag: " + path);
            }
            interval.empty = empty != 0;
            dimension.buckets.push_back(interval);
        }
        metadata.dimensions.push_back(std::move(dimension));
    }

    const auto cell_count = reader.readUint64("Cell-DSG cell count");
    RequireProductFits(cell_count, kCellRecordSize, reader.remaining(),
                       "metadata cell count");
    const auto expected_cell_bytes =
        static_cast<std::size_t>(cell_count) * kCellRecordSize;
    if (expected_cell_bytes < reader.remaining()) {
        throw std::runtime_error("trailing Cell-DSG metadata bytes: " + path);
    }
    if (cell_count > metadata.cells.max_size()) {
        throw std::runtime_error("metadata cell count exceeds vector capacity");
    }
    metadata.cells.reserve(static_cast<std::size_t>(cell_count));
    for (std::uint64_t cell = 0; cell < cell_count; ++cell) {
        CellRecord record;
        record.cell_id = reader.readUint64("Cell-DSG cell_id");
        record.label_offset = reader.readUint64("Cell-DSG label_offset");
        record.label_count = reader.readUint64("Cell-DSG label_count");
        record.backend =
            static_cast<CellBackend>(reader.readUint8("Cell-DSG backend"));
        metadata.cells.push_back(record);
    }
    metadata.validate();
    return metadata;
}

void SaveCellLabels(const std::string &path,
                    const std::vector<std::uint32_t> &labels) {
    ByteWriter writer(path);
    writer.writeUint32(kLabelMagic);
    writer.writeUint32(kLabelVersion);
    writer.writeUint64(static_cast<std::uint64_t>(labels.size()));
    for (const auto label : labels) {
        writer.writeUint32(label);
    }
    writer.finish();
}

std::vector<std::uint32_t> LoadCellLabels(const std::string &path,
                                          std::size_t expected_count) {
    const auto bytes = ReadFile(path);
    ByteReader reader(bytes, path);
    if (reader.remaining() < kLabelHeaderSize) {
        throw std::runtime_error("truncated cell label header: " + path);
    }
    const auto magic = reader.readUint32("cell label magic");
    const auto version = reader.readUint32("cell label version");
    if (magic != kLabelMagic) {
        throw std::runtime_error("invalid cell label magic: " + path);
    }
    if (version != kLabelVersion) {
        throw std::runtime_error("unsupported cell label version: " + path);
    }
    const auto label_count = reader.readUint64("cell label_count");
    RequireProductFits(label_count, sizeof(std::uint32_t), reader.remaining(),
                       "cell label_count");
    const auto label_bytes =
        static_cast<std::size_t>(label_count) * sizeof(std::uint32_t);
    if (label_bytes < reader.remaining()) {
        throw std::runtime_error("trailing cell label bytes: " + path);
    }
    if (label_count != expected_count) {
        throw std::runtime_error(
            "cell label_count does not match expected_count: " + path);
    }
    std::vector<std::uint32_t> labels;
    if (label_count > labels.max_size()) {
        throw std::runtime_error("cell label_count exceeds vector capacity");
    }
    labels.reserve(static_cast<std::size_t>(label_count));
    for (std::uint64_t index = 0; index < label_count; ++index) {
        labels.push_back(reader.readUint32("cell label"));
    }
    return labels;
}

void ValidateCellAssignments(const CellDsgMetadata &metadata,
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
    if (labels.size() < metadata.point_count) {
        throw std::invalid_argument("cell assignments have missing global labels");
    }
    if (labels.size() > metadata.point_count) {
        throw std::invalid_argument(
            "cell assignment label count exceeds point_count");
    }

    std::vector<bool> seen(static_cast<std::size_t>(metadata.point_count), false);
    for (const auto label : labels) {
        if (label >= metadata.point_count) {
            throw std::invalid_argument("global label is out of range");
        }
        if (seen[label]) {
            throw std::invalid_argument("cell assignments contain a duplicate label");
        }
        seen[label] = true;
    }
    for (const auto present : seen) {
        if (!present) {
            throw std::invalid_argument("cell assignments have a missing global label");
        }
    }
    if (ComputeAttributeFingerprint(attributes) != metadata.attr_fingerprint) {
        throw std::invalid_argument("Cell-DSG ATTR fingerprint does not match");
    }

    const auto layout = metadata.partition();
    for (const auto &cell : metadata.cells) {
        const auto end = cell.label_offset + cell.label_count;
        for (auto offset = cell.label_offset; offset < end; ++offset) {
            const auto label = labels[static_cast<std::size_t>(offset)];
            if (layout.cellId(attributes, label) != cell.cell_id) {
                throw std::invalid_argument(
                    "global label is routed to a different cell");
            }
        }
    }
}

}  // namespace multi_attr
