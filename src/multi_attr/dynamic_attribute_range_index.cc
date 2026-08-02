#include "multi_attr/dynamic_attribute_range_index.h"

#if defined(DYNAMIC_ATTRIBUTE_RANGE_INDEX_ENABLE_TEST_HOOKS)
#include "dynamic_attribute_range_index_test_hooks.h"
#endif

#include <ext/pb_ds/assoc_container.hpp>
#include <ext/pb_ds/tree_policy.hpp>

#include <algorithm>
#include <functional>
#include <atomic>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>

namespace multi_attr {
#if defined(DYNAMIC_ATTRIBUTE_RANGE_INDEX_ENABLE_TEST_HOOKS)
namespace {

thread_local std::uint32_t publication_faults =
    dynamic_attribute_range_index_test::kNoPublicationFault;

}  // namespace

namespace dynamic_attribute_range_index_test {

void SetPublicationFaults(std::uint32_t faults) noexcept {
    publication_faults = faults;
}

}  // namespace dynamic_attribute_range_index_test
#endif

namespace {

using Entry = std::pair<std::int32_t, unsigned>;
using OrderedEntries = __gnu_pbds::tree<
    Entry, __gnu_pbds::null_type, std::less<Entry>, __gnu_pbds::rb_tree_tag,
    __gnu_pbds::tree_order_statistics_node_update>;

constexpr std::uint32_t kMetaMagic = 0x5241444dU;
constexpr std::uint32_t kEntriesMagic = 0x544e4544U;
constexpr std::uint32_t kPersistenceVersion = 1U;
constexpr std::size_t kSha256Length = 64U;
constexpr std::uint64_t kMetaSize = 220U;
constexpr std::uint64_t kEntriesHeaderSize = 20U;
constexpr std::uint64_t kEntrySize = 8U;

using Clock = std::chrono::steady_clock;

#if defined(DYNAMIC_ATTRIBUTE_RANGE_INDEX_ENABLE_TEST_HOOKS)
bool HasPublicationFault(
    dynamic_attribute_range_index_test::PublicationFault fault) noexcept {
    return (publication_faults & static_cast<std::uint32_t>(fault)) != 0;
}
#endif

void ValidateIdentity(const DynamicAttributeRangeIndexPersistence &identity) {
    const auto is_canonical_sha256 = [](const std::string &hash) {
        return hash.size() == kSha256Length &&
               std::all_of(hash.begin(), hash.end(), [](char character) {
                   return (character >= '0' && character <= '9') ||
                          (character >= 'a' && character <= 'f');
               });
    };
    if (!is_canonical_sha256(identity.attr_sha256) ||
        !is_canonical_sha256(identity.initial_sha256) ||
        !is_canonical_sha256(identity.remaining_sha256)) {
        throw std::invalid_argument(
            "dynamic attribute persistence SHA-256 must be 64 lowercase hexadecimal characters");
    }
}

std::uint64_t CheckedToUint64(std::size_t value, const char *description) {
    if (value > std::numeric_limits<std::uint64_t>::max()) {
        throw std::invalid_argument(std::string(description) + " cannot be represented");
    }
    return static_cast<std::uint64_t>(value);
}

std::size_t CheckedToSize(std::uint64_t value, const char *description) {
    if (value > std::numeric_limits<std::size_t>::max()) {
        throw std::invalid_argument(std::string(description) + " cannot be represented");
    }
    return static_cast<std::size_t>(value);
}

std::uint64_t CheckedAdd(std::uint64_t left, std::uint64_t right) {
    if (left > std::numeric_limits<std::uint64_t>::max() - right) {
        throw std::invalid_argument("snapshot size overflows");
    }
    return left + right;
}

std::uint64_t CheckedMultiply(std::uint64_t left, std::uint64_t right) {
    if (left != 0U && right > std::numeric_limits<std::uint64_t>::max() / left) {
        throw std::invalid_argument("snapshot size overflows");
    }
    return left * right;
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

void WriteInt32(std::ostream &stream, std::int32_t value) {
    WriteUint32(stream, static_cast<std::uint32_t>(value));
}

std::uint32_t ReadUint32(std::istream &stream) {
    std::uint32_t value = 0;
    for (unsigned shift = 0; shift < 32; shift += 8) {
        const auto byte = stream.get();
        if (byte == std::char_traits<char>::eof()) {
            throw std::invalid_argument("snapshot is truncated");
        }
        value |= static_cast<std::uint32_t>(static_cast<unsigned char>(byte)) << shift;
    }
    return value;
}

std::uint64_t ReadUint64(std::istream &stream) {
    std::uint64_t value = 0;
    for (unsigned shift = 0; shift < 64; shift += 8) {
        const auto byte = stream.get();
        if (byte == std::char_traits<char>::eof()) {
            throw std::invalid_argument("snapshot is truncated");
        }
        value |= static_cast<std::uint64_t>(static_cast<unsigned char>(byte)) << shift;
    }
    return value;
}

std::int32_t ReadInt32(std::istream &stream) {
    return static_cast<std::int32_t>(ReadUint32(stream));
}

std::string ReadHash(std::istream &stream) {
    std::string hash(kSha256Length, '\0');
    stream.read(hash.data(), static_cast<std::streamsize>(hash.size()));
    if (stream.gcount() != static_cast<std::streamsize>(hash.size())) {
        throw std::invalid_argument("snapshot is truncated");
    }
    return hash;
}

void CheckFileSize(const std::filesystem::path &path, std::uint64_t expected) {
    std::error_code error;
    const auto actual = std::filesystem::file_size(path, error);
    if (error) {
        throw std::invalid_argument("cannot inspect snapshot file: " + path.string());
    }
    if (actual < expected) {
        throw std::invalid_argument("snapshot file is truncated: " + path.string());
    }
    if (actual > expected) {
        throw std::invalid_argument("snapshot file has trailing data: " + path.string());
    }
}

std::filesystem::path UniqueSibling(const std::filesystem::path &path,
                                    const std::string &kind) {
    static std::atomic<std::uint64_t> sequence{0};
    const auto tick = static_cast<std::uint64_t>(
        Clock::now().time_since_epoch().count());
    return path.parent_path() /
           (path.filename().string() + "." + kind + "." +
            std::to_string(tick) + "." +
            std::to_string(sequence.fetch_add(1)));
}

void RemoveTree(const std::filesystem::path &path) noexcept {
    std::error_code error;
    std::filesystem::remove_all(path, error);
}

class RemoveOnExit {
public:
    explicit RemoveOnExit(std::filesystem::path path) : path_(std::move(path)) {}
    ~RemoveOnExit() { if (active_) RemoveTree(path_); }
    void release() noexcept { active_ = false; }
private:
    std::filesystem::path path_;
    bool active_ = true;
};

void PublishDirectory(const std::filesystem::path &staging,
                      const std::filesystem::path &final_path) {
    std::error_code error;
    if (!std::filesystem::exists(final_path, error)) {
        if (error) throw std::runtime_error("failed to inspect output index directory: " + final_path.string());
        std::filesystem::rename(staging, final_path, error);
        if (error) throw std::runtime_error("failed to publish index directory: " + final_path.string() + ": " + error.message());
        return;
    }
    if (!std::filesystem::is_directory(final_path, error) || error) {
        throw std::runtime_error("output index path is not a directory: " + final_path.string());
    }
    const auto backup = UniqueSibling(final_path, "backup");
    if (std::filesystem::exists(backup, error) || error) {
        throw std::runtime_error("failed to reserve backup index directory: " +
                                 backup.string());
    }
    RemoveOnExit backup_cleanup(backup);
    std::filesystem::rename(final_path, backup, error);
    if (error) throw std::runtime_error("failed to protect existing index directory: " + final_path.string());
#if defined(DYNAMIC_ATTRIBUTE_RANGE_INDEX_ENABLE_TEST_HOOKS)
    if (HasPublicationFault(
            dynamic_attribute_range_index_test::kFailStagingInstall)) {
        error = std::make_error_code(std::errc::io_error);
    } else {
        std::filesystem::rename(staging, final_path, error);
    }
#else
    std::filesystem::rename(staging, final_path, error);
#endif
    if (error) {
        std::error_code restore_error;
#if defined(DYNAMIC_ATTRIBUTE_RANGE_INDEX_ENABLE_TEST_HOOKS)
        if (HasPublicationFault(
                dynamic_attribute_range_index_test::kFailBackupRestore)) {
            restore_error = std::make_error_code(std::errc::io_error);
        } else {
            std::filesystem::rename(backup, final_path, restore_error);
        }
#else
        std::filesystem::rename(backup, final_path, restore_error);
#endif
        if (restore_error) {
            backup_cleanup.release();
            throw std::runtime_error("failed to publish index and restore existing directory: " + final_path.string());
        }
        backup_cleanup.release();
        throw std::runtime_error("failed to publish index directory: " + final_path.string() + ": " + error.message());
    }
    RemoveTree(backup);
    backup_cleanup.release();
}

void ValidateShape(const AttributeStore &attributes) {
    if (attributes.size() > std::numeric_limits<unsigned>::max()) {
        throw std::invalid_argument("attribute count exceeds unsigned labels");
    }
}

void ValidateDimensionAndBounds(std::size_t dimension,
                                std::int32_t lower,
                                std::int32_t upper,
                                std::uint32_t attr_dim) {
    if (dimension >= attr_dim) {
        throw std::invalid_argument("attribute dimension is out of range");
    }
    if (lower > upper) {
        throw std::invalid_argument(
            "attribute bound lower endpoint exceeds upper endpoint");
    }
}

void ValidateInsertLabel(const AttributeStore &attributes,
                         std::size_t point_count,
                         std::uint32_t attr_dim,
                         unsigned label,
                         const std::vector<bool> &indexed) {
    ValidateShape(attributes);
    if (attributes.size() != point_count || attributes.dim() != attr_dim) {
        throw std::invalid_argument(
            "attributes shape does not match dynamic range index");
    }
    if (label >= point_count) {
        throw std::invalid_argument("attribute label is out of range");
    }
    if (indexed[label]) {
        throw std::invalid_argument(
            "duplicate attribute label is already indexed");
    }
}

}  // namespace

struct DynamicAttributeRangeIndex::Impl {
    std::size_t point_count = 0;
    std::uint32_t attr_dim = 0;
    std::vector<OrderedEntries> entries;
    std::vector<bool> indexed;
    std::size_t indexed_count = 0;
};

DynamicAttributeRangeIndex::DynamicAttributeRangeIndex()
    : impl_(std::make_unique<Impl>()) {}

DynamicAttributeRangeIndex::~DynamicAttributeRangeIndex() = default;
DynamicAttributeRangeIndex::DynamicAttributeRangeIndex(
    DynamicAttributeRangeIndex &&) noexcept = default;
DynamicAttributeRangeIndex &DynamicAttributeRangeIndex::operator=(
    DynamicAttributeRangeIndex &&) noexcept = default;

void DynamicAttributeRangeIndex::build(
    const AttributeStore &attributes, const std::vector<unsigned> &initial_labels) {
    ValidateShape(attributes);

    auto replacement = std::make_unique<Impl>();
    replacement->point_count = attributes.size();
    replacement->attr_dim = attributes.dim();
    replacement->entries.resize(replacement->attr_dim);
    replacement->indexed.assign(replacement->point_count, false);

    for (const unsigned label : initial_labels) {
        ValidateInsertLabel(attributes, replacement->point_count,
                            replacement->attr_dim, label, replacement->indexed);
        for (std::uint32_t dimension = 0; dimension < replacement->attr_dim;
             ++dimension) {
            replacement->entries[dimension].insert(
                {attributes.get(label, dimension), label});
        }
        replacement->indexed[label] = true;
        ++replacement->indexed_count;
    }

    impl_ = std::move(replacement);
}

void DynamicAttributeRangeIndex::save(
    const std::string &directory,
    const DynamicAttributeRangeIndexPersistence &identity) const {
    ValidateIdentity(identity);
    if (identity.dataset_point_count != impl_->point_count ||
        identity.attr_dim != impl_->attr_dim) {
        throw std::invalid_argument("persistence identity does not match dynamic range index shape");
    }
    if (impl_->attr_dim == 0U && impl_->indexed_count != 0U) {
        throw std::invalid_argument("cannot persist indexed labels without attribute dimensions");
    }

    const std::filesystem::path final_path(directory);
    const auto staging = UniqueSibling(final_path, "tmp");
    std::error_code error;
    if (!std::filesystem::create_directory(staging, error) || error) {
        throw std::runtime_error("failed to create staging index directory: " + staging.string());
    }
    RemoveOnExit staging_cleanup(staging);
    const auto indexed_count = CheckedToUint64(impl_->indexed_count, "indexed count");
    const auto entries_size = CheckedAdd(
        kEntriesHeaderSize,
        CheckedMultiply(impl_->attr_dim,
                        CheckedAdd(8U, CheckedMultiply(indexed_count, kEntrySize))));

    const auto meta_path = staging / "meta.bin";
    std::ofstream meta(meta_path, std::ios::binary | std::ios::trunc);
    if (!meta) throw std::runtime_error("failed to write snapshot metadata: " + meta_path.string());
    WriteUint32(meta, kMetaMagic);
    WriteUint32(meta, kPersistenceVersion);
    WriteUint64(meta, CheckedToUint64(impl_->point_count, "point count"));
    WriteUint32(meta, impl_->attr_dim);
    WriteUint64(meta, indexed_count);
    meta.write(identity.attr_sha256.data(), static_cast<std::streamsize>(kSha256Length));
    meta.write(identity.initial_sha256.data(), static_cast<std::streamsize>(kSha256Length));
    meta.write(identity.remaining_sha256.data(), static_cast<std::streamsize>(kSha256Length));
    meta.close();
    if (!meta) throw std::runtime_error("failed to finish snapshot metadata: " + meta_path.string());

    const auto entries_path = staging / "entries.bin";
    std::ofstream entries(entries_path, std::ios::binary | std::ios::trunc);
    if (!entries) throw std::runtime_error("failed to write snapshot entries: " + entries_path.string());
    WriteUint32(entries, kEntriesMagic);
    WriteUint32(entries, kPersistenceVersion);
    WriteUint32(entries, impl_->attr_dim);
    WriteUint64(entries, indexed_count);
    for (const auto &dimension : impl_->entries) {
        WriteUint64(entries, indexed_count);
        for (const auto &entry : dimension) {
            WriteInt32(entries, entry.first);
            WriteUint32(entries, entry.second);
        }
    }
    entries.close();
    if (!entries) throw std::runtime_error("failed to finish snapshot entries: " + entries_path.string());

    CheckFileSize(meta_path, kMetaSize);
    CheckFileSize(entries_path, entries_size);
    std::ifstream saved_meta(meta_path, std::ios::binary);
    std::ifstream saved_entries(entries_path, std::ios::binary);
    if (!saved_meta || !saved_entries ||
        ReadUint32(saved_meta) != kMetaMagic ||
        ReadUint32(saved_meta) != kPersistenceVersion ||
        ReadUint64(saved_meta) != CheckedToUint64(impl_->point_count, "point count") ||
        ReadUint32(saved_meta) != impl_->attr_dim ||
        ReadUint64(saved_meta) != indexed_count ||
        ReadHash(saved_meta) != identity.attr_sha256 ||
        ReadHash(saved_meta) != identity.initial_sha256 ||
        ReadHash(saved_meta) != identity.remaining_sha256 ||
        ReadUint32(saved_entries) != kEntriesMagic ||
        ReadUint32(saved_entries) != kPersistenceVersion ||
        ReadUint32(saved_entries) != impl_->attr_dim ||
        ReadUint64(saved_entries) != indexed_count) {
        throw std::runtime_error("staged dynamic attribute snapshot validation failed");
    }
    for (const auto &dimension : impl_->entries) {
        if (ReadUint64(saved_entries) != indexed_count) {
            throw std::runtime_error("staged dynamic attribute snapshot validation failed");
        }
        for (const auto &entry : dimension) {
            if (ReadInt32(saved_entries) != entry.first ||
                ReadUint32(saved_entries) != entry.second) {
                throw std::runtime_error("staged dynamic attribute snapshot validation failed");
            }
        }
    }
    // DrvFS observes Windows directory-rename semantics: all snapshot file
    // handles must be closed before atomically installing the staged folder.
    saved_meta.close();
    saved_entries.close();
    if (!saved_meta || !saved_entries) {
        throw std::runtime_error("failed to finish staged dynamic attribute snapshot validation");
    }
    PublishDirectory(staging, final_path);
    staging_cleanup.release();
}

DynamicAttributeRangeIndex DynamicAttributeRangeIndex::load(
    const std::string &directory, const AttributeStore &attributes,
    const DynamicAttributeRangeIndexPersistence &expected_identity) {
    ValidateIdentity(expected_identity);
    ValidateShape(attributes);
    const std::filesystem::path snapshot(directory);
    const auto meta_path = snapshot / "meta.bin";
    CheckFileSize(meta_path, kMetaSize);
    std::ifstream meta(meta_path, std::ios::binary);
    if (!meta) throw std::invalid_argument("cannot open snapshot metadata: " + meta_path.string());
    if (ReadUint32(meta) != kMetaMagic) throw std::invalid_argument("snapshot metadata magic mismatch");
    if (ReadUint32(meta) != kPersistenceVersion) throw std::invalid_argument("snapshot metadata version mismatch");
    const auto point_count = ReadUint64(meta);
    const auto attr_dim = ReadUint32(meta);
    const auto indexed_count = ReadUint64(meta);
    const auto attr_hash = ReadHash(meta);
    const auto initial_hash = ReadHash(meta);
    const auto remaining_hash = ReadHash(meta);
    if (point_count != CheckedToUint64(expected_identity.dataset_point_count, "expected point count") ||
        attr_dim != expected_identity.attr_dim ||
        point_count != CheckedToUint64(attributes.size(), "attribute point count") ||
        attr_dim != attributes.dim()) {
        throw std::invalid_argument("snapshot shape does not match expected attributes");
    }
    if (attr_hash != expected_identity.attr_sha256 ||
        initial_hash != expected_identity.initial_sha256 ||
        remaining_hash != expected_identity.remaining_sha256) {
        throw std::invalid_argument("snapshot hash identity mismatch");
    }
    const auto point_count_size = CheckedToSize(point_count, "snapshot point count");
    const auto indexed_count_size = CheckedToSize(indexed_count, "snapshot indexed count");
    if (indexed_count > point_count ||
        (attr_dim == 0U && indexed_count != 0U)) {
        throw std::invalid_argument("snapshot indexed count is invalid");
    }

    const auto entries_path = snapshot / "entries.bin";
    const auto expected_entries_size = CheckedAdd(
        kEntriesHeaderSize,
        CheckedMultiply(attr_dim,
                        CheckedAdd(8U, CheckedMultiply(indexed_count, kEntrySize))));
    CheckFileSize(entries_path, expected_entries_size);
    std::ifstream entries(entries_path, std::ios::binary);
    if (!entries) throw std::invalid_argument("cannot open snapshot entries: " + entries_path.string());
    if (ReadUint32(entries) != kEntriesMagic) throw std::invalid_argument("snapshot entries magic mismatch");
    if (ReadUint32(entries) != kPersistenceVersion) throw std::invalid_argument("snapshot entries version mismatch");
    if (ReadUint32(entries) != attr_dim || ReadUint64(entries) != indexed_count) {
        throw std::invalid_argument("snapshot entries header mismatch");
    }

    std::vector<std::vector<Entry>> decoded(attr_dim);
    std::vector<bool> canonical_membership(point_count_size, false);
    for (std::uint32_t dimension = 0; dimension < attr_dim; ++dimension) {
        if (ReadUint64(entries) != indexed_count) {
            throw std::invalid_argument("snapshot dimension entry count mismatch");
        }
        auto &dimension_entries = decoded[dimension];
        dimension_entries.reserve(indexed_count_size);
        std::vector<bool> membership(point_count_size, false);
        Entry previous{};
        bool has_previous = false;
        for (std::size_t entry_index = 0; entry_index < indexed_count_size; ++entry_index) {
            const Entry entry{ReadInt32(entries), ReadUint32(entries)};
            if (entry.second >= point_count || membership[entry.second]) {
                throw std::invalid_argument("snapshot dimension has duplicate or invalid label");
            }
            if (has_previous && !(previous < entry)) {
                throw std::invalid_argument("snapshot entries are not strictly sorted");
            }
            if (entry.first != attributes.get(entry.second, dimension)) {
                throw std::invalid_argument("snapshot entry value does not match attributes");
            }
            membership[entry.second] = true;
            dimension_entries.push_back(entry);
            previous = entry;
            has_previous = true;
        }
        if (dimension == 0U) {
            canonical_membership = std::move(membership);
        } else if (membership != canonical_membership) {
            throw std::invalid_argument("snapshot dimension label membership mismatch");
        }
    }

    auto replacement = std::make_unique<Impl>();
    replacement->point_count = point_count_size;
    replacement->attr_dim = attr_dim;
    replacement->entries.resize(attr_dim);
    replacement->indexed = std::move(canonical_membership);
    replacement->indexed_count = indexed_count_size;
    for (std::uint32_t dimension = 0; dimension < attr_dim; ++dimension) {
        for (const auto &entry : decoded[dimension]) {
            replacement->entries[dimension].insert(entry);
        }
    }
    DynamicAttributeRangeIndex result;
    result.impl_ = std::move(replacement);
    return result;
}

void DynamicAttributeRangeIndex::insert(const AttributeStore &attributes,
                                        unsigned label) {
    ValidateInsertLabel(attributes, impl_->point_count, impl_->attr_dim, label,
                        impl_->indexed);
    for (std::uint32_t dimension = 0; dimension < impl_->attr_dim; ++dimension) {
        impl_->entries[dimension].insert({attributes.get(label, dimension), label});
    }
    impl_->indexed[label] = true;
    ++impl_->indexed_count;
}

std::size_t DynamicAttributeRangeIndex::rangeCount(std::size_t dimension,
                                                   std::int32_t lower,
                                                   std::int32_t upper) const {
    ValidateDimensionAndBounds(dimension, lower, upper, impl_->attr_dim);
    const auto &entries = impl_->entries[dimension];
    return entries.order_of_key({upper, std::numeric_limits<unsigned>::max()}) -
           entries.order_of_key({lower, 0U});
}

std::vector<unsigned> DynamicAttributeRangeIndex::rangeLabels(
    std::size_t dimension, std::int32_t lower, std::int32_t upper) const {
    ValidateDimensionAndBounds(dimension, lower, upper, impl_->attr_dim);
    const auto &entries = impl_->entries[dimension];
    std::vector<unsigned> labels;
    for (auto iterator = entries.lower_bound({lower, 0U});
         iterator != entries.end() && iterator->first <= upper; ++iterator) {
        labels.push_back(iterator->second);
    }
    return labels;
}

std::vector<unsigned> DynamicAttributeRangeIndex::indexedLabels() const {
    std::vector<unsigned> labels;
    labels.reserve(impl_->indexed_count);
    for (std::size_t label = 0; label < impl_->indexed.size(); ++label) {
        if (impl_->indexed[label]) {
            labels.push_back(static_cast<unsigned>(label));
        }
    }
    return labels;
}

std::size_t DynamicAttributeRangeIndex::indexedCount() const noexcept {
    return impl_->indexed_count;
}

std::size_t DynamicAttributeRangeIndex::pointCount() const noexcept {
    return impl_->point_count;
}

std::uint32_t DynamicAttributeRangeIndex::dim() const noexcept {
    return impl_->attr_dim;
}

}  // namespace multi_attr
