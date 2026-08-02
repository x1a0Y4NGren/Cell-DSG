#include "multi_attr/attribute_store.h"
#include "multi_attr/segment_tree_layout.h"
#include "multi_attr/winfilter_style_index.h"

#include <array>
#include <cassert>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Snapshot = std::map<std::string,
                          std::pair<std::vector<unsigned char>,
                                    std::filesystem::file_time_type>>;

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

void WriteAttributes(const std::filesystem::path &path) {
    std::ofstream stream(path, std::ios::binary | std::ios::trunc);
    assert(stream);
    WriteUint32(stream, multi_attr::AttributeStore::kMagic);
    WriteUint32(stream, multi_attr::AttributeStore::kVersion);
    WriteUint64(stream, 16);
    WriteUint32(stream, 3);
    for (std::uint32_t label = 0; label < 16; ++label) {
        WriteUint32(stream, label);
        WriteUint32(stream, label);
        WriteUint32(stream, label);
    }
    assert(stream);
}

std::vector<unsigned> Sorted(std::vector<unsigned> labels) {
    std::sort(labels.begin(), labels.end());
    return labels;
}

std::vector<int> BruteForceSubset(
    const FlatVectors<float> &points,
    const multi_attr::AttributeStore &attributes,
    const std::vector<unsigned> &labels, const float *query,
    const multi_attr::MultiAttributeBounds &bounds, std::size_t query_k) {
    std::vector<std::pair<float, int>> scored;
    for (const auto label : labels) {
        if (!attributes.satisfies(label, bounds)) {
            continue;
        }
        float distance = 0.0F;
        for (std::size_t dimension = 0; dimension < points.dim(); ++dimension) {
            const float delta = points[label][dimension] - query[dimension];
            distance += delta * delta;
        }
        scored.emplace_back(distance, static_cast<int>(label));
    }
    std::sort(scored.begin(), scored.end());
    if (scored.size() > query_k) {
        scored.resize(query_k);
    }
    std::vector<int> result;
    result.reserve(scored.size());
    for (const auto &[distance, label] : scored) {
        static_cast<void>(distance);
        result.push_back(label);
    }
    return result;
}

FlatVectors<float> MakePoints() {
    FlatVectors<float> points(16, 2);
    for (std::size_t label = 0; label < points.size(); ++label) {
        points(label, 0) = static_cast<float>(label);
        points(label, 1) = static_cast<float>(label % 3);
    }
    return points;
}

Snapshot SnapshotDirectory(const std::filesystem::path &directory) {
    Snapshot snapshot;
    for (const auto &entry :
         std::filesystem::recursive_directory_iterator(directory)) {
        if (!entry.is_regular_file()) {
            continue;
        }
        std::ifstream stream(entry.path(), std::ios::binary);
        assert(stream);
        std::vector<unsigned char> bytes{
            std::istreambuf_iterator<char>(stream),
            std::istreambuf_iterator<char>()};
        snapshot.emplace(
            entry.path().lexically_relative(directory).generic_string(),
            std::make_pair(std::move(bytes), entry.last_write_time()));
    }
    return snapshot;
}

template <typename Exception, typename Callable>
void ExpectContaining(Callable &&callable, const std::string &needle) {
    bool threw = false;
    try {
        callable();
    } catch (const Exception &error) {
        threw = true;
        assert(std::string(error.what()).find(needle) != std::string::npos);
    }
    assert(threw);
}

}  // namespace

int main() {
    const auto root = std::filesystem::temp_directory_path() /
                      "dynamic_segment_graph_winfilter_index_test";
    std::filesystem::remove_all(root);
    std::filesystem::create_directories(root);
    const auto attrs_path = root / "attrs.bin";
    const auto index_dir = root / "index";
    const auto partial_dir = root / "partial";
    WriteAttributes(attrs_path);

    const auto points = MakePoints();
    const auto attributes =
        multi_attr::AttributeStore::load(attrs_path.string());
    const std::vector<unsigned> subset{1U, 4U, 7U, 10U, 13U, 15U};
    const auto partial_stats = multi_attr::WinFilterStyleIndex::buildAndSave(
        points, attributes, subset, partial_dir.string(), {4, 4, 16, 2025});
    assert(partial_stats.index_size_bytes > 0);
    auto partial = multi_attr::WinFilterStyleIndex::load(
        partial_dir.string(), 16, subset.size(), 2, 3);
    assert(partial.metadata().dataset_point_count == 16U);
    assert(partial.metadata().indexed_point_count == subset.size());
    assert(Sorted(partial.metadata().sorted_labels) == subset);
    const std::array<float, 2> partial_query{8.8F, 1.0F};
    const multi_attr::MultiAttributeBounds partial_bounds{
        {1, 13}, {1, 13}, {1, 13}};
    const auto partial_result = partial.search(
        points, attributes, partial_query.data(), partial_bounds, 3, 6, 16);
    assert(partial_result.labels == BruteForceSubset(
                                        points, attributes, subset,
                                        partial_query.data(), partial_bounds,
                                        3));
    ExpectContaining<std::invalid_argument>(
        [&] {
            (void)multi_attr::WinFilterStyleIndex::buildAndSave(
                points, attributes, {}, (root / "empty").string(),
                {4, 4, 16, 2025});
        },
        "labels");
    ExpectContaining<std::invalid_argument>(
        [&] {
            (void)multi_attr::WinFilterStyleIndex::buildAndSave(
                points, attributes, {1U, 1U}, (root / "duplicate").string(),
                {4, 4, 16, 2025});
        },
        "duplicate");
    ExpectContaining<std::invalid_argument>(
        [&] {
            (void)multi_attr::WinFilterStyleIndex::buildAndSave(
                points, attributes, {16U}, (root / "outside").string(),
                {4, 4, 16, 2025});
        },
        "outside");
    const auto stats = multi_attr::WinFilterStyleIndex::buildAndSave(
        points, attributes, index_dir.string(), {4, 4, 16, 2025});
    assert(stats.build_time_ms >= 0.0);
    assert(stats.index_size_bytes > 0);
    assert(stats.hnsw_node_count == 7);
    assert(stats.logical_node_count == 31);
    assert(std::filesystem::is_regular_file(index_dir / "meta.bin"));

    auto index = multi_attr::WinFilterStyleIndex::load(
        index_dir.string(), 16, 2, 3);
    assert(index.indexSizeBytes() == stats.index_size_bytes);
    assert(index.metadata().min_node_size == 4);

    const std::array<float, 2> query{7.25F, 1.0F};
    const multi_attr::MultiAttributeBounds bounds{
        {3, 12}, {5, 10}, {0, 15}};
    const auto result = index.search(points, attributes, query.data(), bounds,
                                     3, 8, 16);
    assert(result.touched_nodes > 0);
    assert(result.candidate_count <=
           result.touched_nodes * multi_attr::ComputePerNodePool(
                                      8, 3, result.touched_nodes));
    assert(result.returned_after_filter == result.labels.size());
    for (const int label : result.labels) {
        assert(attributes.satisfies(label, bounds));
    }

    const std::array<float, 2> brute_query{1.4F, 1.0F};
    const multi_attr::MultiAttributeBounds brute_bounds{
        {1, 2}, {0, 15}, {0, 15}};
    const auto brute = index.search(points, attributes, brute_query.data(),
                                    brute_bounds, 2, 4, 8);
    assert(brute.touched_nodes == 2);
    assert((brute.labels == std::vector<int>{1, 2}));

    const multi_attr::MultiAttributeBounds empty_bounds{
        {-10, -1}, {0, 15}, {0, 15}};
    const auto empty = index.search(points, attributes, query.data(),
                                    empty_bounds, 2, 4, 8);
    assert(empty.touched_nodes == 0);
    assert(empty.candidate_count == 0);
    assert(empty.labels.empty());

    ExpectContaining<std::invalid_argument>(
        [&] {
            (void)index.search(points, attributes, query.data(), bounds,
                               4, 3, 8);
        },
        "candidate_pool_size");
    ExpectContaining<std::runtime_error>(
        [&] {
            (void)multi_attr::WinFilterStyleIndex::load(
                index_dir.string(), 15, 2, 3);
        },
        "point_count");
    ExpectContaining<std::runtime_error>(
        [&] {
            (void)multi_attr::WinFilterStyleIndex::load(
                index_dir.string(), 16, 3, 3);
        },
        "vector_dim");
    ExpectContaining<std::runtime_error>(
        [&] {
            (void)multi_attr::WinFilterStyleIndex::load(
                index_dir.string(), 16, 2, 2);
        },
        "attr_dim");

    const auto before = SnapshotDirectory(index_dir);
    auto reloaded = multi_attr::WinFilterStyleIndex::load(
        index_dir.string(), 16, 2, 3);
    (void)reloaded.search(points, attributes, query.data(), bounds,
                          3, 8, 16);
    assert(SnapshotDirectory(index_dir) == before);

    const auto missing_node = index_dir / "node_1.hnsw";
    assert(std::filesystem::remove(missing_node));
    ExpectContaining<std::runtime_error>(
        [&] {
            (void)multi_attr::WinFilterStyleIndex::load(
                index_dir.string(), 16, 2, 3);
        },
        "node_1.hnsw");

    std::filesystem::remove_all(root);
    return 0;
}
