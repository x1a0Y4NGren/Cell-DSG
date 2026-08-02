#include "multi_attr/candidate_filter.h"

#include <cassert>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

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

void WriteBytes(const std::filesystem::path &path,
                const std::vector<unsigned char> &bytes) {
    std::ofstream stream(path, std::ios::binary | std::ios::trunc);
    assert(stream);
    stream.write(reinterpret_cast<const char *>(bytes.data()),
                 static_cast<std::streamsize>(bytes.size()));
    assert(stream);
}

}  // namespace

int main() {
    const auto test_directory = std::filesystem::temp_directory_path() /
                                "dynamic_segment_graph_candidate_filter_test";
    std::filesystem::remove_all(test_directory);
    std::filesystem::create_directories(test_directory);
    const auto attribute_path = test_directory / "attrs.bin";

    const std::vector<unsigned char> attribute_bytes{
        0x52, 0x54, 0x54, 0x41,  // magic: 0x41545452
        0x01, 0x00, 0x00, 0x00,  // version: 1
        0x04, 0x00, 0x00, 0x00,  // point_count: 4
        0x00, 0x00, 0x00, 0x00,
        0x03, 0x00, 0x00, 0x00,  // attr_dim: 3
        0x00, 0x00, 0x00, 0x00,  // row 0: 0, 10, 50
        0x0a, 0x00, 0x00, 0x00,
        0x32, 0x00, 0x00, 0x00,
        0x01, 0x00, 0x00, 0x00,  // row 1: 1, 20, 50
        0x14, 0x00, 0x00, 0x00,
        0x32, 0x00, 0x00, 0x00,
        0x02, 0x00, 0x00, 0x00,  // row 2: 2, 20, 60
        0x14, 0x00, 0x00, 0x00,
        0x3c, 0x00, 0x00, 0x00,
        0x03, 0x00, 0x00, 0x00,  // row 3: 3, 30, 70
        0x1e, 0x00, 0x00, 0x00,
        0x46, 0x00, 0x00, 0x00,
    };
    WriteBytes(attribute_path, attribute_bytes);

    const auto attrs = multi_attr::AttributeStore::load(attribute_path.string());
    const multi_attr::MultiAttributeBounds bounds{{0, 3}, {15, 30}, {50, 60}};
    const std::vector<multi_attr::ScoredCandidate> candidates{
        {9.0F, 3U}, {4.0F, 2U}, {4.0F, 1U}, {7.0F, 1U}, {1.0F, 0U},
    };

    const auto result =
        multi_attr::FilterAndRankCandidates(attrs, bounds, candidates, 3U);
    assert((result.labels == std::vector<int>{1, 2}));
    assert(result.matched_candidate_count == 2U);
    assert(result.labels.size() == 2U);

    const std::vector<multi_attr::ScoredCandidate> duplicates{
        {8.0F, 2U}, {2.0F, 2U}, {3.0F, 1U},
    };
    assert((multi_attr::FilterAndRankCandidates(attrs, bounds, duplicates, 2U)
                .labels == std::vector<int>{2, 1}));

    ExpectInvalidArgument([&] {
        (void)multi_attr::FilterAndRankCandidates(attrs, bounds, candidates, 0U);
    });
    ExpectInvalidArgument([&] {
        (void)multi_attr::FilterAndRankCandidates(
            attrs, multi_attr::MultiAttributeBounds{{0, 3}}, candidates, 2U);
    });
    ExpectInvalidArgument([&] {
        (void)multi_attr::FilterAndRankCandidates(
            attrs,
            multi_attr::MultiAttributeBounds{{0, 3}, {30, 15}, {50, 60}},
            candidates, 2U);
    });
    ExpectOutOfRange([&] {
        (void)multi_attr::FilterAndRankCandidates(
            attrs, bounds, {{1.0F, 4U}}, 2U);
    });
    ExpectInvalidArgument([&] {
        (void)multi_attr::FilterAndRankCandidates(
            attrs, bounds,
            {{std::numeric_limits<float>::quiet_NaN(), 1U}}, 2U);
    });
    ExpectInvalidArgument([&] {
        (void)multi_attr::FilterAndRankCandidates(
            attrs, bounds,
            {{std::numeric_limits<float>::infinity(), 1U}}, 2U);
    });

    std::filesystem::remove_all(test_directory);
    return 0;
}
