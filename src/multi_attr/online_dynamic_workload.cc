#include "multi_attr/online_dynamic_workload.h"

#include "utils.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <fstream>
#include <limits>
#include <queue>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_set>
#include <utility>

namespace multi_attr {
namespace {

template <typename T>
void WriteRaw(std::ostream &stream, const T &value, const std::string &path) {
    stream.write(reinterpret_cast<const char *>(&value), sizeof(T));
    if (!stream) {
        throw std::runtime_error("failed to write online ground truth: " + path);
    }
}

template <typename T>
T ReadRaw(std::istream &stream, const std::string &path) {
    T value{};
    if (!stream.read(reinterpret_cast<char *>(&value), sizeof(T))) {
        throw std::runtime_error("truncated online ground truth: " + path);
    }
    return value;
}

bool IsFiniteFloat(float value) {
    std::uint32_t bits = 0U;
    std::memcpy(&bits, &value, sizeof(bits));
    return (bits & 0x7F800000U) != 0x7F800000U;
}

bool IsFiniteDouble(double value) {
    std::uint64_t bits = 0U;
    std::memcpy(&bits, &value, sizeof(bits));
    return (bits & 0x7FF0000000000000ULL) != 0x7FF0000000000000ULL;
}

void ValidateBounds(const AttributeStore &attributes,
                    const MultiAttributeBounds &bounds) {
    if (bounds.size() != attributes.dim()) {
        throw std::invalid_argument(
            "online workload attribute dimension mismatch");
    }
    for (const auto &bound : bounds) {
        if (bound.first > bound.second) {
            throw std::invalid_argument(
                "online workload lower bound exceeds upper bound");
        }
    }
}

void ValidateArtifactShape(const OnlineGroundTruthArtifact &artifact) {
    if (artifact.point_count == 0U || artifact.vector_dim == 0U ||
        artifact.attr_dim < 2U || artifact.query_count == 0U ||
        artifact.test_query_count == 0U ||
        artifact.validation_query_count == 0U ||
        artifact.test_query_count + artifact.validation_query_count !=
            artifact.query_count ||
        artifact.topk == 0U || artifact.ratios.empty() ||
        artifact.prefix_sizes.empty()) {
        throw std::invalid_argument("online ground-truth header is invalid");
    }
    std::set<double> ratios;
    for (const auto ratio : artifact.ratios) {
        if (!IsFiniteDouble(ratio) || ratio <= 0.0 || ratio > 1.0 ||
            !ratios.insert(ratio).second) {
            throw std::invalid_argument(
                "online ground-truth ratios are invalid");
        }
    }
    std::uint64_t previous = 0U;
    for (const auto prefix : artifact.prefix_sizes) {
        if (prefix == 0U || prefix > artifact.point_count ||
            prefix <= previous) {
            throw std::invalid_argument(
                "online ground-truth prefixes are invalid");
        }
        previous = prefix;
    }
}

using RecordKey =
    std::tuple<std::uint32_t, std::uint32_t, double, std::uint64_t>;

void ValidateRecords(const OnlineGroundTruthArtifact &artifact) {
    std::set<RecordKey> keys;
    for (const auto &record : artifact.records) {
        const auto partition = static_cast<std::uint32_t>(record.partition);
        if (record.query_id >= artifact.query_count ||
            (record.partition != OnlineQueryPartition::Test &&
             record.partition != OnlineQueryPartition::Validation) ||
            !std::binary_search(artifact.ratios.begin(), artifact.ratios.end(),
                                record.range_ratio) ||
            !std::binary_search(artifact.prefix_sizes.begin(),
                                artifact.prefix_sizes.end(), record.data_size) ||
            record.labels.size() != record.distances.size() ||
            record.labels.size() > artifact.topk ||
            record.eligible_count < record.labels.size() ||
            !keys.emplace(record.query_id, partition, record.range_ratio,
                          record.data_size)
                 .second) {
            throw std::invalid_argument(
                "online ground-truth record is inconsistent");
        }
        if ((record.query_id < artifact.test_query_count &&
             record.partition != OnlineQueryPartition::Test) ||
            (record.query_id >= artifact.test_query_count &&
             record.partition != OnlineQueryPartition::Validation)) {
            throw std::invalid_argument(
                "online ground-truth query partition is inconsistent");
        }
        float previous = -1.0F;
        std::unordered_set<int> labels;
        for (std::size_t index = 0; index < record.labels.size(); ++index) {
            if (record.labels[index] < 0 ||
                !labels.insert(record.labels[index]).second ||
                !IsFiniteFloat(record.distances[index]) ||
                record.distances[index] < 0.0F ||
                (index != 0U &&
                 (record.distances[index] < previous ||
                  (record.distances[index] == previous &&
                   record.labels[index] < record.labels[index - 1U])))) {
                throw std::invalid_argument(
                    "online ground-truth result ordering is invalid");
            }
            previous = record.distances[index];
        }
    }
}

}  // namespace

OnlineQueryPartition OnlineQuerySplit::partitionOf(
    std::uint32_t query_id) const {
    if (query_id >= test_begin && query_id < test_end) {
        return OnlineQueryPartition::Test;
    }
    if (query_id >= validation_begin && query_id < validation_end) {
        return OnlineQueryPartition::Validation;
    }
    throw std::out_of_range("query id is outside the online query split");
}

OnlineQuerySplit BuildOnlineQuerySplit(std::uint32_t available_queries,
                                       std::uint32_t test_count,
                                       std::uint32_t validation_count) {
    if (test_count == 0U || validation_count == 0U ||
        test_count > std::numeric_limits<std::uint32_t>::max() -
                         validation_count ||
        available_queries < test_count + validation_count) {
        throw std::invalid_argument(
            "official query file does not cover the requested disjoint split");
    }
    return {0U, test_count, test_count, test_count + validation_count};
}

std::vector<std::uint32_t> OnlineQueryIds(
    const OnlineQuerySplit &split,
    OnlineQueryPartition partition) {
    std::uint32_t begin = 0U;
    std::uint32_t end = 0U;
    if (partition == OnlineQueryPartition::Test) {
        begin = split.test_begin;
        end = split.test_end;
    } else if (partition == OnlineQueryPartition::Validation) {
        begin = split.validation_begin;
        end = split.validation_end;
    } else {
        throw std::invalid_argument("unknown online query partition");
    }
    if (begin >= end || split.test_end > split.validation_begin) {
        throw std::invalid_argument("online query split is invalid");
    }
    std::vector<std::uint32_t> ids;
    ids.reserve(static_cast<std::size_t>(end - begin));
    for (auto query_id = begin; query_id < end; ++query_id) {
        ids.push_back(query_id);
    }
    return ids;
}

OnlineExactSearchResult ExactTopKForLabelsChecked(
    const FlatVectors<float> &points,
    const float *query,
    const AttributeStore &attributes,
    const MultiAttributeBounds &bounds,
    std::uint32_t topk,
    const std::vector<unsigned> &active_labels) {
    if (query == nullptr || topk == 0U || points.size() != attributes.size()) {
        throw std::invalid_argument("invalid online exact-search input");
    }
    ValidateBounds(attributes, bounds);
    std::unordered_set<unsigned> membership;
    membership.reserve(active_labels.size());
    using Candidate = std::pair<float, int>;
    std::priority_queue<Candidate> top;
    std::size_t eligible = 0U;
    for (const auto label : active_labels) {
        if (label >= points.size() || !membership.insert(label).second) {
            throw std::invalid_argument(
                "active label set contains an invalid or duplicate label");
        }
        if (!attributes.satisfies(label, bounds)) {
            continue;
        }
        ++eligible;
        const auto distance =
            EuclideanDistance(points[label], query, points.dim());
        if (!IsFiniteFloat(distance) || distance < 0.0F) {
            throw std::runtime_error(
                "online exact-search distance is invalid");
        }
        const Candidate candidate{distance, static_cast<int>(label)};
        if (top.size() < topk) {
            top.push(candidate);
        } else if (candidate < top.top()) {
            top.pop();
            top.push(candidate);
        }
    }

    std::vector<Candidate> ranked;
    ranked.reserve(top.size());
    while (!top.empty()) {
        ranked.push_back(top.top());
        top.pop();
    }
    std::sort(ranked.begin(), ranked.end());
    OnlineExactSearchResult result;
    result.eligible_count = eligible;
    result.labels.reserve(ranked.size());
    result.distances.reserve(ranked.size());
    for (const auto &candidate : ranked) {
        result.distances.push_back(candidate.first);
        result.labels.push_back(candidate.second);
    }
    return result;
}

void SaveOnlineGroundTruth(const std::string &path,
                           const OnlineGroundTruthArtifact &artifact) {
    ValidateArtifactShape(artifact);
    ValidateRecords(artifact);
    std::ofstream output(path, std::ios::binary | std::ios::trunc);
    if (!output) {
        throw std::runtime_error(
            "failed to open online ground truth for writing: " + path);
    }
    WriteRaw(output, OnlineGroundTruthArtifact::kMagic, path);
    WriteRaw(output, OnlineGroundTruthArtifact::kVersion, path);
    WriteRaw(output, artifact.point_count, path);
    WriteRaw(output, artifact.vector_dim, path);
    WriteRaw(output, artifact.attr_dim, path);
    WriteRaw(output, artifact.query_count, path);
    WriteRaw(output, artifact.test_query_count, path);
    WriteRaw(output, artifact.validation_query_count, path);
    WriteRaw(output, artifact.topk, path);
    WriteRaw(output, static_cast<std::uint32_t>(artifact.ratios.size()), path);
    WriteRaw(output,
             static_cast<std::uint32_t>(artifact.prefix_sizes.size()), path);
    WriteRaw(output, static_cast<std::uint64_t>(artifact.records.size()), path);
    for (const auto ratio : artifact.ratios) {
        WriteRaw(output, ratio, path);
    }
    for (const auto prefix : artifact.prefix_sizes) {
        WriteRaw(output, prefix, path);
    }
    for (const auto &record : artifact.records) {
        WriteRaw(output, record.query_id, path);
        WriteRaw(output, static_cast<std::uint32_t>(record.partition), path);
        WriteRaw(output, record.range_ratio, path);
        WriteRaw(output, record.data_size, path);
        WriteRaw(output, record.eligible_count, path);
        WriteRaw(output, static_cast<std::uint32_t>(record.labels.size()), path);
        for (std::size_t index = 0; index < record.labels.size(); ++index) {
            WriteRaw(output, static_cast<std::int32_t>(record.labels[index]), path);
            WriteRaw(output, record.distances[index], path);
        }
    }
}

OnlineGroundTruthArtifact LoadOnlineGroundTruth(const std::string &path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        throw std::runtime_error(
            "failed to open online ground truth for reading: " + path);
    }
    if (ReadRaw<std::uint32_t>(input, path) !=
            OnlineGroundTruthArtifact::kMagic ||
        ReadRaw<std::uint32_t>(input, path) !=
            OnlineGroundTruthArtifact::kVersion) {
        throw std::runtime_error(
            "online ground-truth magic or version mismatch: " + path);
    }
    OnlineGroundTruthArtifact artifact;
    artifact.point_count = ReadRaw<std::uint64_t>(input, path);
    artifact.vector_dim = ReadRaw<std::uint32_t>(input, path);
    artifact.attr_dim = ReadRaw<std::uint32_t>(input, path);
    artifact.query_count = ReadRaw<std::uint32_t>(input, path);
    artifact.test_query_count = ReadRaw<std::uint32_t>(input, path);
    artifact.validation_query_count = ReadRaw<std::uint32_t>(input, path);
    artifact.topk = ReadRaw<std::uint32_t>(input, path);
    const auto ratio_count = ReadRaw<std::uint32_t>(input, path);
    const auto prefix_count = ReadRaw<std::uint32_t>(input, path);
    const auto record_count = ReadRaw<std::uint64_t>(input, path);
    if (ratio_count == 0U || prefix_count == 0U ||
        record_count > std::vector<OnlineGroundTruthRecord>().max_size()) {
        throw std::runtime_error("online ground-truth counts are invalid");
    }
    artifact.ratios.reserve(ratio_count);
    for (std::uint32_t index = 0U; index < ratio_count; ++index) {
        artifact.ratios.push_back(ReadRaw<double>(input, path));
    }
    artifact.prefix_sizes.reserve(prefix_count);
    for (std::uint32_t index = 0U; index < prefix_count; ++index) {
        artifact.prefix_sizes.push_back(ReadRaw<std::uint64_t>(input, path));
    }
    artifact.records.reserve(static_cast<std::size_t>(record_count));
    for (std::uint64_t record_index = 0U; record_index < record_count;
         ++record_index) {
        OnlineGroundTruthRecord record;
        record.query_id = ReadRaw<std::uint32_t>(input, path);
        const auto partition = ReadRaw<std::uint32_t>(input, path);
        record.partition = static_cast<OnlineQueryPartition>(partition);
        record.range_ratio = ReadRaw<double>(input, path);
        record.data_size = ReadRaw<std::uint64_t>(input, path);
        record.eligible_count = ReadRaw<std::uint64_t>(input, path);
        const auto result_count = ReadRaw<std::uint32_t>(input, path);
        if (result_count > artifact.topk) {
            throw std::runtime_error(
                "online ground-truth result count exceeds topk");
        }
        record.labels.reserve(result_count);
        record.distances.reserve(result_count);
        for (std::uint32_t index = 0U; index < result_count; ++index) {
            record.labels.push_back(
                ReadRaw<std::int32_t>(input, path));
            record.distances.push_back(ReadRaw<float>(input, path));
        }
        artifact.records.push_back(std::move(record));
    }
    char trailing = '\0';
    if (input.read(&trailing, 1)) {
        throw std::runtime_error(
            "online ground truth contains trailing data: " + path);
    }
    if (!input.eof()) {
        throw std::runtime_error(
            "failed while checking online ground-truth terminator: " + path);
    }
    ValidateArtifactShape(artifact);
    ValidateRecords(artifact);
    return artifact;
}

OnlineGroundTruthArtifact BuildOnlineGroundTruthArtifact(
    const FlatVectors<float> &points,
    const FlatVectors<float> &queries,
    const AttributeStore &attributes,
    const std::vector<double> &ratios,
    const std::vector<std::vector<MultiAttributeBounds>> &ranges_by_ratio,
    std::uint32_t topk,
    const std::vector<unsigned> &initial_labels,
    const std::vector<std::vector<unsigned>> &insertion_batches,
    const OnlineQuerySplit &query_split,
    bool allow_partial_prefix) {
    if (points.empty() || queries.empty() || points.dim() != queries.dim() ||
        points.size() != attributes.size() || topk == 0U ||
        ratios.empty() || ratios.size() != ranges_by_ratio.size() ||
        initial_labels.empty() || insertion_batches.empty() ||
        query_split.validation_end != queries.size()) {
        throw std::invalid_argument(
            "online ground-truth construction shape is invalid");
    }
    for (const auto &ranges : ranges_by_ratio) {
        if (ranges.size() != queries.size()) {
            throw std::invalid_argument(
                "online range count does not match query count");
        }
        for (const auto &bounds : ranges) {
            ValidateBounds(attributes, bounds);
        }
    }

    std::vector<unsigned char> seen(points.size(), 0U);
    const auto consume_labels = [&seen, &points](
                                    const std::vector<unsigned> &labels) {
        if (labels.empty()) {
            throw std::invalid_argument("online label batch cannot be empty");
        }
        for (const auto label : labels) {
            if (label >= points.size() || seen[label] != 0U) {
                throw std::invalid_argument(
                    "online label batches are not a unique partition");
            }
            seen[label] = 1U;
        }
    };
    consume_labels(initial_labels);
    for (const auto &batch : insertion_batches) {
        consume_labels(batch);
    }
    if (!allow_partial_prefix &&
        std::find(seen.begin(), seen.end(), 0U) != seen.end()) {
        throw std::invalid_argument(
            "online label batches do not cover the dataset");
    }

    OnlineGroundTruthArtifact artifact;
    artifact.point_count = points.size();
    artifact.vector_dim = static_cast<std::uint32_t>(points.dim());
    artifact.attr_dim = attributes.dim();
    artifact.query_count = static_cast<std::uint32_t>(queries.size());
    artifact.test_query_count =
        query_split.test_end - query_split.test_begin;
    artifact.validation_query_count =
        query_split.validation_end - query_split.validation_begin;
    artifact.topk = topk;
    artifact.ratios = ratios;
    artifact.prefix_sizes.reserve(insertion_batches.size() + 1U);
    artifact.prefix_sizes.push_back(initial_labels.size());
    for (const auto &batch : insertion_batches) {
        artifact.prefix_sizes.push_back(
            artifact.prefix_sizes.back() + batch.size());
    }

    const auto prefix_count = artifact.prefix_sizes.size();
    const auto ratio_count = ratios.size();
    const auto query_count = queries.size();
    if (prefix_count >
        std::numeric_limits<std::size_t>::max() / ratio_count ||
        prefix_count * ratio_count >
            std::numeric_limits<std::size_t>::max() / query_count) {
        throw std::overflow_error(
            "online ground-truth record count overflows");
    }
    artifact.records.resize(prefix_count * ratio_count * query_count);

    std::exception_ptr failure;
#pragma omp parallel for schedule(dynamic)
    for (std::int64_t task = 0;
         task < static_cast<std::int64_t>(ratio_count * query_count); ++task) {
        try {
            const auto ratio_index =
                static_cast<std::size_t>(task) / query_count;
            const auto query_index =
                static_cast<std::size_t>(task) % query_count;
            const auto &bounds =
                ranges_by_ratio[ratio_index][query_index];
            using Candidate = std::pair<float, int>;
            std::priority_queue<Candidate> top;
            std::uint64_t eligible = 0U;
            const auto process = [&](const std::vector<unsigned> &labels) {
                for (const auto label : labels) {
                    if (!attributes.satisfies(label, bounds)) {
                        continue;
                    }
                    ++eligible;
                    const auto distance = EuclideanDistance(
                        points[label], queries[query_index], points.dim());
                    if (!IsFiniteFloat(distance) || distance < 0.0F) {
                        throw std::runtime_error(
                            "online exact-search distance is invalid");
                    }
                    const Candidate candidate{distance,
                                              static_cast<int>(label)};
                    if (top.size() < topk) {
                        top.push(candidate);
                    } else if (candidate < top.top()) {
                        top.pop();
                        top.push(candidate);
                    }
                }
            };
            const auto emit = [&](std::size_t prefix_index) {
                auto copy = top;
                std::vector<Candidate> ranked;
                ranked.reserve(copy.size());
                while (!copy.empty()) {
                    ranked.push_back(copy.top());
                    copy.pop();
                }
                std::sort(ranked.begin(), ranked.end());
                const auto record_index =
                    (prefix_index * ratio_count + ratio_index) * query_count +
                    query_index;
                auto &record = artifact.records[record_index];
                record.query_id =
                    static_cast<std::uint32_t>(query_index);
                record.partition = query_split.partitionOf(record.query_id);
                record.range_ratio = ratios[ratio_index];
                record.data_size = artifact.prefix_sizes[prefix_index];
                record.eligible_count = eligible;
                record.labels.reserve(ranked.size());
                record.distances.reserve(ranked.size());
                for (const auto &candidate : ranked) {
                    record.distances.push_back(candidate.first);
                    record.labels.push_back(candidate.second);
                }
            };

            process(initial_labels);
            emit(0U);
            for (std::size_t batch = 0U;
                 batch < insertion_batches.size(); ++batch) {
                process(insertion_batches[batch]);
                emit(batch + 1U);
            }
        } catch (...) {
#pragma omp critical(online_groundtruth_failure)
            {
                if (!failure) {
                    failure = std::current_exception();
                }
            }
        }
    }
    if (failure) {
        std::rethrow_exception(failure);
    }
    ValidateArtifactShape(artifact);
    ValidateRecords(artifact);
    return artifact;
}

void ValidateOnlineGroundTruth(
    const OnlineGroundTruthArtifact &artifact,
    const FlatVectors<float> &points,
    const AttributeStore &attributes,
    const std::vector<std::vector<unsigned>> &active_labels_by_prefix,
    const std::vector<MultiAttributeBounds> &record_bounds) {
    ValidateArtifactShape(artifact);
    ValidateRecords(artifact);
    if (points.size() != artifact.point_count ||
        points.dim() != artifact.vector_dim ||
        attributes.size() != artifact.point_count ||
        attributes.dim() != artifact.attr_dim ||
        active_labels_by_prefix.size() != artifact.prefix_sizes.size() ||
        record_bounds.size() != artifact.records.size()) {
        throw std::runtime_error(
            "online ground-truth validation shape mismatch");
    }
    for (std::size_t prefix_index = 0U;
         prefix_index < active_labels_by_prefix.size(); ++prefix_index) {
        if (active_labels_by_prefix[prefix_index].size() !=
            artifact.prefix_sizes[prefix_index]) {
            throw std::runtime_error(
                "active label count does not match prefix metadata");
        }
    }

    for (std::size_t record_index = 0U;
         record_index < artifact.records.size(); ++record_index) {
        const auto &record = artifact.records[record_index];
        const auto prefix = std::lower_bound(
            artifact.prefix_sizes.begin(), artifact.prefix_sizes.end(),
            record.data_size);
        if (prefix == artifact.prefix_sizes.end() ||
            *prefix != record.data_size) {
            throw std::runtime_error(
                "record references an unknown active prefix");
        }
        const auto prefix_index =
            static_cast<std::size_t>(prefix - artifact.prefix_sizes.begin());
        const auto &active = active_labels_by_prefix[prefix_index];
        std::unordered_set<unsigned> membership(active.begin(), active.end());
        if (membership.size() != active.size()) {
            throw std::runtime_error(
                "active label prefix contains duplicates");
        }
        ValidateBounds(attributes, record_bounds[record_index]);
        for (std::size_t index = 0U; index < record.labels.size(); ++index) {
            const auto label = static_cast<unsigned>(record.labels[index]);
            if (membership.count(label) == 0U ||
                !attributes.satisfies(label, record_bounds[record_index])) {
                throw std::runtime_error(
                    "ground-truth label is not eligible in its active prefix");
            }
        }
        if (record.eligible_count < record.labels.size()) {
            throw std::runtime_error(
                "ground-truth eligible count is too small");
        }
    }
}

}  // namespace multi_attr
