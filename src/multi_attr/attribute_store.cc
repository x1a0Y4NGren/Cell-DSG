#include "multi_attr/attribute_store.h"

#include <array>
#include <cerrno>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <unistd.h>

namespace multi_attr {
namespace {

struct AttributeHeader {
    std::uint32_t magic;
    std::uint32_t version;
    std::uint64_t point_count;
    std::uint32_t attr_dim;
};

constexpr std::uintmax_t kHeaderSize = 4U + 4U + 8U + 4U;

void WriteUint32LittleEndian(std::ofstream &stream,
                             std::uint32_t value,
                             const std::string &path) {
    const std::array<char, 4> bytes{
        static_cast<char>(value & 0xffU),
        static_cast<char>((value >> 8U) & 0xffU),
        static_cast<char>((value >> 16U) & 0xffU),
        static_cast<char>((value >> 24U) & 0xffU),
    };
    stream.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    if (!stream) {
        throw std::runtime_error("failed to write attribute file: " + path);
    }
}

void WriteUint64LittleEndian(std::ofstream &stream,
                             std::uint64_t value,
                             const std::string &path) {
    std::array<char, 8> bytes{};
    for (std::uint32_t byte = 0; byte < bytes.size(); ++byte) {
        bytes[byte] = static_cast<char>((value >> (byte * 8U)) & 0xffU);
    }
    stream.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    if (!stream) {
        throw std::runtime_error("failed to write attribute file: " + path);
    }
}

void WriteInt32LittleEndian(std::ofstream &stream,
                            std::int32_t value,
                            const std::string &path) {
    WriteUint32LittleEndian(stream, static_cast<std::uint32_t>(value), path);
}

std::uint32_t ReadUint32LittleEndian(std::ifstream &stream, const std::string &path) {
    std::array<char, 4> bytes{};
    stream.read(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    if (!stream) {
        throw std::runtime_error("truncated attribute file: " + path);
    }
    return static_cast<std::uint32_t>(static_cast<unsigned char>(bytes[0])) |
           (static_cast<std::uint32_t>(static_cast<unsigned char>(bytes[1])) << 8U) |
           (static_cast<std::uint32_t>(static_cast<unsigned char>(bytes[2])) << 16U) |
           (static_cast<std::uint32_t>(static_cast<unsigned char>(bytes[3])) << 24U);
}

std::uint64_t ReadUint64LittleEndian(std::ifstream &stream, const std::string &path) {
    std::array<char, 8> bytes{};
    stream.read(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    if (!stream) {
        throw std::runtime_error("truncated attribute file: " + path);
    }
    std::uint64_t value = 0;
    for (std::size_t byte = 0; byte < bytes.size(); ++byte) {
        value |= static_cast<std::uint64_t>(static_cast<unsigned char>(bytes[byte]))
                 << (byte * 8U);
    }
    return value;
}

std::int32_t ReadInt32LittleEndian(std::ifstream &stream, const std::string &path) {
    const auto value = ReadUint32LittleEndian(stream, path);
    if (value <= static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max())) {
        return static_cast<std::int32_t>(value);
    }
    constexpr std::int64_t kUint32Modulus = std::int64_t{1} << 32U;
    return static_cast<std::int32_t>(static_cast<std::int64_t>(value) - kUint32Modulus);
}

std::uintmax_t ExpectedFileSize(std::size_t value_count) {
    constexpr std::uintmax_t kValueSize = 4U;
    if (value_count > (std::numeric_limits<std::uintmax_t>::max() - kHeaderSize) /
                          kValueSize) {
        throw std::runtime_error("attribute file size overflow");
    }
    return kHeaderSize + static_cast<std::uintmax_t>(value_count) * kValueSize;
}

class TemporaryFileGuard {
public:
    explicit TemporaryFileGuard(std::filesystem::path path)
        : path_(std::move(path)) {}

    TemporaryFileGuard(const TemporaryFileGuard &) = delete;
    TemporaryFileGuard &operator=(const TemporaryFileGuard &) = delete;

    ~TemporaryFileGuard() {
        if (!released_) {
            std::error_code ignored;
            std::filesystem::remove(path_, ignored);
        }
    }

    void release() noexcept { released_ = true; }

private:
    std::filesystem::path path_;
    bool released_ = false;
};

std::filesystem::path CreateUniqueTemporarySibling(
    const std::filesystem::path &final_path) {
    const auto parent = final_path.parent_path().empty()
                            ? std::filesystem::path(".")
                            : final_path.parent_path();
    auto pattern =
        (parent / (final_path.filename().string() + ".tmp.XXXXXX")).string();
    std::vector<char> writable_pattern(pattern.begin(), pattern.end());
    writable_pattern.push_back('\0');
    const int descriptor = ::mkstemp(writable_pattern.data());
    if (descriptor == -1) {
        throw std::runtime_error("failed to create temporary attribute file for: " +
                                 final_path.string() + ": " +
                                 std::strerror(errno));
    }
    if (::close(descriptor) != 0) {
        const auto close_error = errno;
        std::error_code ignored;
        std::filesystem::remove(writable_pattern.data(), ignored);
        throw std::runtime_error("failed to close temporary attribute file for: " +
                                 final_path.string() + ": " +
                                 std::strerror(close_error));
    }
    return std::filesystem::path(writable_pattern.data());
}

}  // namespace

AttributeStore::AttributeStore(std::size_t point_count,
                               std::uint32_t attr_dim,
                               std::vector<std::int32_t> values)
    : point_count_(point_count), attr_dim_(attr_dim), values_(std::move(values)) {}

void AttributeStore::ValidateShape(std::size_t point_count, std::uint32_t attr_dim) {
    if (attr_dim != 0 && point_count > std::numeric_limits<std::size_t>::max() / attr_dim) {
        throw std::runtime_error("attribute shape overflows addressable storage");
    }
    const auto value_count = point_count * static_cast<std::size_t>(attr_dim);
    if (value_count > std::vector<std::int32_t>().max_size()) {
        throw std::runtime_error("attribute shape exceeds vector capacity");
    }
}

AttributeStore AttributeStore::GenerateSynthetic(std::size_t point_count,
                                                 std::uint32_t attr_dim,
                                                 std::uint32_t seed,
                                                 std::int32_t value_max) {
    if (point_count == 0 || attr_dim == 0) {
        throw std::invalid_argument(
            "synthetic attribute shape requires positive point_count and attr_dim");
    }
    ValidateShape(point_count, attr_dim);
    if (value_max < 0) {
        throw std::invalid_argument("synthetic attribute maximum must be non-negative");
    }
    if (point_count > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()) + 1U) {
        throw std::invalid_argument("point labels exceed int32 attribute range");
    }
    std::vector<std::int32_t> values(point_count * static_cast<std::size_t>(attr_dim));
    std::mt19937 generator(seed);
    std::uniform_int_distribution<std::int32_t> distribution(0, value_max);
    for (std::size_t label = 0; label < point_count; ++label) {
        for (std::uint32_t dimension = 1; dimension < attr_dim; ++dimension) {
            values[label * attr_dim + dimension] = distribution(generator);
        }
        values[label * attr_dim] = static_cast<std::int32_t>(label);
    }
    return AttributeStore(point_count, attr_dim, std::move(values));
}

void AttributeStore::save(const std::string &path) const {
    ValidateShape(point_count_, attr_dim_);
    const auto value_count = point_count_ * static_cast<std::size_t>(attr_dim_);
    if (values_.size() != value_count) {
        throw std::runtime_error("attribute store has inconsistent shape");
    }
    if (point_count_ > std::numeric_limits<std::uint64_t>::max()) {
        throw std::runtime_error("point count cannot be represented in the file format");
    }

    const std::filesystem::path file_path(path);
    const auto parent = file_path.parent_path();
    if (!parent.empty()) {
        std::error_code error;
        std::filesystem::create_directories(parent, error);
        if (error) {
            throw std::runtime_error("failed to create attribute directory: " +
                                     parent.string());
        }
    }

    const auto temporary_path = CreateUniqueTemporarySibling(file_path);
    TemporaryFileGuard temporary_guard(temporary_path);
    std::ofstream stream(temporary_path, std::ios::binary | std::ios::trunc);
    if (!stream) {
        throw std::runtime_error("failed to open temporary attribute file for: " + path);
    }

    const AttributeHeader header{kMagic, kVersion, static_cast<std::uint64_t>(point_count_),
                                 attr_dim_};
    WriteUint32LittleEndian(stream, header.magic, path);
    WriteUint32LittleEndian(stream, header.version, path);
    WriteUint64LittleEndian(stream, header.point_count, path);
    WriteUint32LittleEndian(stream, header.attr_dim, path);
    for (const auto value : values_) {
        WriteInt32LittleEndian(stream, value, path);
    }
    stream.flush();
    if (!stream) {
        throw std::runtime_error("failed to flush attribute file: " + path);
    }
    stream.close();
    if (!stream) {
        throw std::runtime_error("failed to close attribute file: " + path);
    }

    std::error_code size_error;
    const auto actual_size = std::filesystem::file_size(temporary_path, size_error);
    if (size_error || actual_size != ExpectedFileSize(value_count)) {
        throw std::runtime_error("temporary attribute file size mismatch for: " + path);
    }
    const auto verified = AttributeStore::load(temporary_path.string());
    if (verified.size() != point_count_ || verified.dim() != attr_dim_) {
        throw std::runtime_error("temporary attribute file verification failed for: " +
                                 path);
    }

    std::error_code rename_error;
    std::filesystem::rename(temporary_path, file_path, rename_error);
    if (rename_error) {
        throw std::runtime_error("failed to publish attribute file: " + path + ": " +
                                 rename_error.message());
    }
    temporary_guard.release();
}

AttributeStore AttributeStore::load(const std::string &path) {
    std::error_code error;
    const auto file_size = std::filesystem::file_size(path, error);
    if (error) {
        throw std::runtime_error("failed to inspect attribute file: " + path);
    }

    std::ifstream stream(path, std::ios::binary);
    if (!stream) {
        throw std::runtime_error("failed to open attribute file for reading: " + path);
    }

    AttributeHeader header{};
    header.magic = ReadUint32LittleEndian(stream, path);
    header.version = ReadUint32LittleEndian(stream, path);
    header.point_count = ReadUint64LittleEndian(stream, path);
    header.attr_dim = ReadUint32LittleEndian(stream, path);
    if (header.magic != kMagic) {
        throw std::runtime_error("invalid attribute file magic: " + path);
    }
    if (header.version != kVersion) {
        throw std::runtime_error("unsupported attribute file version: " + path);
    }
    if (header.point_count == 0 || header.attr_dim == 0) {
        throw std::runtime_error(
            "attribute shape requires positive point_count and attr_dim: " + path);
    }
    constexpr auto kMaximumPointCount =
        static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max()) + 1U;
    if (header.point_count > kMaximumPointCount) {
        throw std::runtime_error(
            "attribute point count exceeds the attr0 label range: " + path);
    }
    if (header.point_count > std::numeric_limits<std::size_t>::max()) {
        throw std::runtime_error("attribute point count exceeds addressable storage: " +
                                 path);
    }

    const auto point_count = static_cast<std::size_t>(header.point_count);
    ValidateShape(point_count, header.attr_dim);
    const auto value_count = point_count * static_cast<std::size_t>(header.attr_dim);
    if (file_size != ExpectedFileSize(value_count)) {
        throw std::runtime_error("attribute file size does not match its header: " + path);
    }

    std::vector<std::int32_t> values(value_count);
    for (auto &value : values) {
        value = ReadInt32LittleEndian(stream, path);
    }
    for (std::size_t label = 0; label < point_count; ++label) {
        if (values[label * header.attr_dim] != static_cast<std::int32_t>(label)) {
            throw std::runtime_error("attribute attr0 must equal its row label: " + path);
        }
    }
    return AttributeStore(point_count, header.attr_dim, std::move(values));
}

std::int32_t AttributeStore::get(std::size_t label, std::uint32_t dimension) const {
    if (label >= point_count_ || dimension >= attr_dim_) {
        throw std::out_of_range("attribute label or dimension is out of range");
    }
    return values_[label * attr_dim_ + dimension];
}

bool AttributeStore::satisfies(std::size_t label,
                               const MultiAttributeBounds &bounds) const {
    if (label >= point_count_) {
        throw std::out_of_range("attribute label is out of range");
    }
    if (bounds.size() != attr_dim_) {
        throw std::invalid_argument("attribute bound dimension does not match the store");
    }
    bool matched = true;
    for (std::uint32_t dimension = 0; dimension < attr_dim_; ++dimension) {
        const auto &bound = bounds[dimension];
        if (bound.first > bound.second) {
            throw std::invalid_argument("attribute lower bound exceeds upper bound");
        }
        const auto value = get(label, dimension);
        matched &= value >= bound.first && value <= bound.second;
    }
    return matched;
}

}  // namespace multi_attr
