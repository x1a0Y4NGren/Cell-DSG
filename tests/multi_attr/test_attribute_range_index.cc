#include "multi_attr/attribute_range_index.h"
#include "multi_attr/attribute_store.h"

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
                           "dynamic_segment_graph_attribute_range_index_test";
    std::filesystem::remove_all(directory);
    std::filesystem::create_directories(directory);
    const auto path = directory / "attributes.bin";
    WriteAttributes(path);

    const auto attributes = multi_attr::AttributeStore::load(path.string());
    const multi_attr::AttributeRangeIndex index(attributes);
    assert(index.pointCount() == 5);
    assert(index.dim() == 3);

    const multi_attr::MultiAttributeBounds selective{
        {0, 4}, {15, 25}, {7, 9}};
    const auto selected = index.filter(attributes, selective);
    assert(selected.primary_dimension == 1);
    assert(selected.primary_candidate_count == 2);
    assert(selected.final_candidate_count == 2);
    assert((selected.labels == std::vector<unsigned>{3, 4}));

    const multi_attr::MultiAttributeBounds tie{
        {1, 3}, {20, 30}, {7, 9}};
    const auto tied = index.filter(attributes, tie);
    assert(tied.primary_dimension == 0);
    assert(tied.primary_candidate_count == 3);
    assert(tied.final_candidate_count == 2);
    assert((tied.labels == std::vector<unsigned>{2, 3}));

    const multi_attr::MultiAttributeBounds empty{
        {0, 4}, {100, 200}, {0, 20}};
    const auto none = index.filter(attributes, empty);
    assert(none.primary_dimension == 1);
    assert(none.primary_candidate_count == 0);
    assert(none.final_candidate_count == 0);
    assert(none.labels.empty());

    ExpectInvalidArgumentContaining(
        [&] { (void)index.filter(attributes, {{0, 4}, {0, 40}}); },
        "dimension");
    ExpectInvalidArgumentContaining(
        [&] {
            (void)index.filter(attributes,
                               {{0, 4}, {25, 15}, {0, 20}});
        },
        "lower");

    std::filesystem::remove_all(directory);
    return 0;
}
