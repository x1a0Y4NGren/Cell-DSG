#include "multi_attr/cell_partition_layout.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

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
    std::array<char, 8> bytes{};
    for (std::size_t byte = 0; byte < bytes.size(); ++byte) {
        bytes[byte] =
            static_cast<char>((value >> static_cast<unsigned>(byte * 8U)) & 0xffU);
    }
    stream.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
}

multi_attr::AttributeStore WriteAndLoad(
    const std::filesystem::path &path,
    std::uint32_t attr_dim,
    const std::vector<std::int32_t> &values) {
    assert(attr_dim != 0);
    assert(values.size() % attr_dim == 0);
    const auto point_count = values.size() / attr_dim;

    std::ofstream stream(path, std::ios::binary | std::ios::trunc);
    assert(stream);
    WriteUint32(stream, multi_attr::AttributeStore::kMagic);
    WriteUint32(stream, multi_attr::AttributeStore::kVersion);
    WriteUint64(stream, static_cast<std::uint64_t>(point_count));
    WriteUint32(stream, attr_dim);
    for (const auto value : values) {
        WriteUint32(stream, static_cast<std::uint32_t>(value));
    }
    stream.close();
    assert(stream);
    return multi_attr::AttributeStore::load(path.string());
}

template <typename Callable>
void ExpectInvalid(Callable &&callable, const std::string &fragment) {
    bool threw = false;
    try {
        callable();
    } catch (const std::invalid_argument &error) {
        threw = true;
        assert(std::string(error.what()).find(fragment) != std::string::npos);
    }
    assert(threw);
}

void AssertSameDimensions(
    const std::vector<multi_attr::SecondaryDimensionPartition> &left,
    const std::vector<multi_attr::SecondaryDimensionPartition> &right) {
    assert(left.size() == right.size());
    for (std::size_t dimension = 0; dimension < left.size(); ++dimension) {
        assert(left[dimension].minimum == right[dimension].minimum);
        assert(left[dimension].maximum == right[dimension].maximum);
        assert(left[dimension].buckets == right[dimension].buckets);
    }
}

}  // namespace

int main() {
    const auto test_directory = std::filesystem::temp_directory_path() /
                                "dynamic_segment_graph_cell_partition_layout_test";
    std::filesystem::remove_all(test_directory);
    std::filesystem::create_directories(test_directory);

    const auto attrs = WriteAndLoad(test_directory / "attrs.bin", 3,
                                    {0, -10, 7,
                                     1, -1, 7,
                                     2, 0, 7,
                                     3, 10, 7});
    const auto layout = multi_attr::CellPartitionLayout::build(attrs, 2);
    assert(layout.attrDim() == 3);
    assert(layout.segmentsPerAttr() == 2);
    assert(layout.totalCells() == 4);
    assert(layout.bucketFor(1, -10) == 0);
    assert(layout.bucketFor(1, 10) == 1);
    assert(layout.bucketFor(2, 7) == 1);
    assert(layout.cellId(attrs, 0) == 1);
    assert(layout.cellId(attrs, attrs.size() - 1) == 3);
    assert((layout.decodeCellId(3) == std::vector<std::uint32_t>{1, 1}));

    const multi_attr::MultiAttributeBounds low_query{
        {0, static_cast<std::int32_t>(attrs.size() - 1)}, {-10, -1}, {7, 7}};
    assert(layout.intersects(1, low_query));
    assert(!layout.intersects(3, low_query));

    const auto sparse = WriteAndLoad(test_directory / "sparse.bin", 2,
                                     {0, -1,
                                      1, 0,
                                      2, 1});
    const auto sparse_layout = multi_attr::CellPartitionLayout::build(sparse, 8);
    const auto &partition = sparse_layout.dimensions().at(0);
    assert(partition.buckets.size() == 8);
    assert(sparse_layout.bucketFor(1, partition.maximum) == 7);
    for (std::size_t label = 0; label < sparse.size(); ++label) {
        const auto value = sparse.get(label, 1);
        const auto bucket = sparse_layout.bucketFor(1, value);
        const auto &interval = partition.buckets.at(bucket);
        assert(!interval.empty);
        assert(interval.lower <= value && value <= interval.upper);
    }
    for (std::uint32_t bucket = 0; bucket < partition.buckets.size(); ++bucket) {
        const bool contains_input =
            (bucket == sparse_layout.bucketFor(1, -1)) ||
            (bucket == sparse_layout.bucketFor(1, 0)) ||
            (bucket == sparse_layout.bucketFor(1, 1));
        assert(partition.buckets[bucket].empty == !contains_input);
    }

    const auto restored = multi_attr::CellPartitionLayout::fromPersisted(
        sparse_layout.attrDim(), sparse_layout.segmentsPerAttr(),
        sparse_layout.dimensions());
    AssertSameDimensions(restored.dimensions(), sparse_layout.dimensions());
    assert(restored.totalCells() == sparse_layout.totalCells());
    for (std::int32_t value = -1; value <= 1; ++value) {
        assert(restored.bucketFor(1, value) == sparse_layout.bucketFor(1, value));
    }
    for (std::size_t label = 0; label < sparse.size(); ++label) {
        assert(restored.cellId(sparse, label) == sparse_layout.cellId(sparse, label));
    }
    for (std::uint64_t cell_id = 0; cell_id < sparse_layout.totalCells(); ++cell_id) {
        assert(restored.decodeCellId(cell_id) == sparse_layout.decodeCellId(cell_id));
    }

    auto noncanonical_empty_dimensions = sparse_layout.dimensions();
    auto empty_bucket = std::find_if(
        noncanonical_empty_dimensions.front().buckets.begin(),
        noncanonical_empty_dimensions.front().buckets.end(),
        [](const multi_attr::BucketInterval &interval) { return interval.empty; });
    assert(empty_bucket !=
           noncanonical_empty_dimensions.front().buckets.end());
    empty_bucket->lower = 42;
    empty_bucket->upper = 41;
    ExpectInvalid(
        [&] {
            (void)multi_attr::CellPartitionLayout::fromPersisted(
                sparse_layout.attrDim(), sparse_layout.segmentsPerAttr(),
                noncanonical_empty_dimensions);
        },
        "canonical");

    const auto one_dimensional = WriteAndLoad(test_directory / "one_dimensional.bin", 1,
                                              {0, 1, 2});
    ExpectInvalid(
        [&] { (void)multi_attr::CellPartitionLayout::build(one_dimensional, 2); },
        "attr_dim");
    ExpectInvalid([&] { (void)multi_attr::CellPartitionLayout::build(attrs, 0); },
                  "segments");
    ExpectInvalid(
        [&] {
            (void)multi_attr::CellPartitionLayout::fromPersisted(
                65, std::numeric_limits<std::uint32_t>::max(), {});
        },
        "total_cells");
    ExpectInvalid([&] { (void)layout.decodeCellId(4); }, "cell_id");
    ExpectInvalid([&] { (void)layout.intersects(0, {{0, 1}}); }, "dimension");

    const auto changed = WriteAndLoad(test_directory / "changed.bin", 3,
                                      {0, -10, 7,
                                       1, -1, 7,
                                       2, 1, 7,
                                       3, 10, 7});
    assert(multi_attr::ComputeAttributeFingerprint(attrs) !=
           multi_attr::ComputeAttributeFingerprint(changed));
    attrs.save((test_directory / "resaved.bin").string());
    const auto reloaded = multi_attr::AttributeStore::load(
        (test_directory / "resaved.bin").string());
    assert(multi_attr::ComputeAttributeFingerprint(attrs) ==
           multi_attr::ComputeAttributeFingerprint(reloaded));

    assert(multi_attr::ComputePerCellPool(16, 3, 2) == 8);
    assert(multi_attr::ComputePerCellPool(17, 3, 2) == 9);
    assert(multi_attr::ComputePerCellPool(3, 3, 8) == 3);
    ExpectInvalid([] { (void)multi_attr::ComputePerCellPool(2, 3, 1); },
                  "candidate_pool_size");
    ExpectInvalid([] { (void)multi_attr::ComputePerCellPool(3, 3, 0); },
                  "touched_cells");

    std::filesystem::remove_all(test_directory);
    return 0;
}
