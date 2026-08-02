#include "multi_attr/multi_attribute_workload.h"

#include "utils/utils.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <random>
#include <queue>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace multi_attr {
namespace {

constexpr std::uint32_t kRangesMagic = 0x4D415247U;
constexpr std::uint32_t kNeighborsMagic = 0x4D414E4EU;
constexpr std::uint32_t kVersion = 1U;
constexpr std::uintmax_t kHeaderSize = 4U + 4U + 4U + 4U;
constexpr std::uintmax_t kInt32Size = 4U;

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
        throw std::runtime_error("failed to write workload file: " + path);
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
        throw std::runtime_error("truncated workload file: " + path);
    }
    return static_cast<std::uint32_t>(static_cast<unsigned char>(bytes[0])) |
           (static_cast<std::uint32_t>(static_cast<unsigned char>(bytes[1])) << 8U) |
           (static_cast<std::uint32_t>(static_cast<unsigned char>(bytes[2])) << 16U) |
           (static_cast<std::uint32_t>(static_cast<unsigned char>(bytes[3])) << 24U);
}

std::int32_t ReadInt32LittleEndian(std::ifstream &stream, const std::string &path) {
    const auto value = ReadUint32LittleEndian(stream, path);
    if (value <= static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max())) {
        return static_cast<std::int32_t>(value);
    }
    constexpr std::int64_t kUint32Modulus = std::int64_t{1} << 32U;
    return static_cast<std::int32_t>(static_cast<std::int64_t>(value) - kUint32Modulus);
}

void CreateParentDirectory(const std::string &path) {
    const auto parent = std::filesystem::path(path).parent_path();
    if (parent.empty()) {
        return;
    }
    std::error_code error;
    std::filesystem::create_directories(parent, error);
    if (error) {
        throw std::runtime_error("failed to create workload directory: " + parent.string());
    }
}

std::ofstream OpenForWriting(const std::string &path) {
    CreateParentDirectory(path);
    std::ofstream stream(path, std::ios::binary | std::ios::trunc);
    if (!stream) {
        throw std::runtime_error("failed to open workload file for writing: " + path);
    }
    return stream;
}

std::uintmax_t FileSize(const std::string &path) {
    std::error_code error;
    const auto size = std::filesystem::file_size(path, error);
    if (error) {
        throw std::runtime_error("failed to inspect workload file: " + path);
    }
    return size;
}

std::uintmax_t ExpectedFileSize(std::size_t value_count) {
    if (value_count > (std::numeric_limits<std::uintmax_t>::max() - kHeaderSize) /
                          kInt32Size) {
        throw std::runtime_error("workload file size overflow");
    }
    return kHeaderSize + static_cast<std::uintmax_t>(value_count) * kInt32Size;
}

std::size_t CheckedValueCount(std::uint32_t query_count,
                              std::uint32_t dimension,
                              std::size_t values_per_dimension,
                              std::size_t max_size) {
    if (query_count > std::numeric_limits<std::size_t>::max()) {
        throw std::runtime_error("workload query count exceeds addressable storage");
    }
    const auto count = static_cast<std::size_t>(query_count);
    if (dimension != 0 && count > std::numeric_limits<std::size_t>::max() / dimension) {
        throw std::runtime_error("workload shape overflows addressable storage");
    }
    const auto dimension_values = count * static_cast<std::size_t>(dimension);
    if (values_per_dimension != 0 &&
        dimension_values > std::numeric_limits<std::size_t>::max() / values_per_dimension) {
        throw std::runtime_error("workload shape overflows addressable storage");
    }
    const auto value_count = dimension_values * values_per_dimension;
    if (value_count > max_size) {
        throw std::runtime_error("workload shape exceeds container capacity");
    }
    return value_count;
}

void WriteHeader(std::ofstream &stream,
                 std::uint32_t magic,
                 std::uint32_t query_count,
                 std::uint32_t dimension,
                 const std::string &path) {
    WriteUint32LittleEndian(stream, magic, path);
    WriteUint32LittleEndian(stream, kVersion, path);
    WriteUint32LittleEndian(stream, query_count, path);
    WriteUint32LittleEndian(stream, dimension, path);
}

std::pair<std::uint32_t, std::uint32_t> ReadHeader(std::ifstream &stream,
                                                   std::uint32_t expected_magic,
                                                   const std::string &path) {
    const auto magic = ReadUint32LittleEndian(stream, path);
    const auto version = ReadUint32LittleEndian(stream, path);
    const auto query_count = ReadUint32LittleEndian(stream, path);
    const auto dimension = ReadUint32LittleEndian(stream, path);
    if (magic != expected_magic) {
        throw std::runtime_error("invalid workload file magic: " + path);
    }
    if (version != kVersion) {
        throw std::runtime_error("unsupported workload file version: " + path);
    }
    return {query_count, dimension};
}

void FinishWriting(std::ofstream &stream, const std::string &path) {
    stream.flush();
    if (!stream) {
        throw std::runtime_error("failed to flush workload file: " + path);
    }
    stream.close();
    if (!stream) {
        throw std::runtime_error("failed to close workload file: " + path);
    }
}

bool IsFiniteDistance(float value) {
    static_assert(sizeof(float) == sizeof(std::uint32_t));
    static_assert(std::numeric_limits<float>::is_iec559);
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    constexpr std::uint32_t kExponentMask = 0x7f800000U;
    return (bits & kExponentMask) != kExponentMask;
}

bool IsFiniteRatio(double value) {
    static_assert(sizeof(double) == sizeof(std::uint64_t));
    static_assert(std::numeric_limits<double>::is_iec559);
    std::uint64_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    constexpr std::uint64_t kExponentMask = 0x7ff0000000000000ULL;
    return (bits & kExponentMask) != kExponentMask;
}

bool CoversFullDomains(const MultiAttributeBounds &bounds,
                       const MultiAttributeBounds &domains) {
    return bounds == domains;
}

void ExpandRanges(MultiAttributeBounds &bounds,
                  const MultiAttributeBounds &domains) {
    for (std::size_t dimension = 0; dimension < bounds.size(); ++dimension) {
        const auto lower = static_cast<std::int64_t>(bounds[dimension].first);
        const auto upper = static_cast<std::int64_t>(bounds[dimension].second);
        const auto width = upper - lower + 1;
        const auto growth = std::max<std::int64_t>(1, (width + 1) / 2);
        bounds[dimension].first = static_cast<std::int32_t>(
            std::max<std::int64_t>(domains[dimension].first, lower - growth));
        bounds[dimension].second = static_cast<std::int32_t>(
            std::min<std::int64_t>(domains[dimension].second, upper + growth));
    }
}

bool HasAtLeastEligible(const AttributeStore &attributes,
                        const MultiAttributeBounds &bounds,
                        std::size_t required_count) {
    std::size_t eligible_count = 0;
    for (std::size_t label = 0; label < attributes.size(); ++label) {
        if (attributes.satisfies(label, bounds) &&
            ++eligible_count == required_count) {
            return true;
        }
    }
    return false;
}

}  // namespace

std::size_t CountEligible(const AttributeStore &attributes,
                          const MultiAttributeBounds &bounds) {
    if (bounds.size() != attributes.dim()) {
        throw std::invalid_argument(
            "attribute bound dimension does not match the store");
    }
    for (const auto &bound : bounds) {
        if (bound.first > bound.second) {
            throw std::invalid_argument(
                "attribute lower bound exceeds upper bound");
        }
    }

    std::size_t eligible_count = 0;
    for (std::size_t label = 0; label < attributes.size(); ++label) {
        if (attributes.satisfies(label, bounds)) {
            ++eligible_count;
        }
    }
    return eligible_count;
}

std::vector<MultiAttributeBounds> GenerateRanges(
    const AttributeStore &attributes,
    std::uint32_t query_count,
    std::uint32_t topk,
    double target_joint_ratio,
    std::uint32_t seed) {
    if (attributes.dim() == 0) {
        throw std::runtime_error("range generation requires attributes");
    }
    if (topk == 0) {
        throw std::runtime_error("range generation requires a positive topk");
    }
    if (topk > attributes.size()) {
        throw std::runtime_error("full attribute domains contain fewer than topk labels");
    }
    if (!IsFiniteRatio(target_joint_ratio) || target_joint_ratio <= 0.0 ||
        target_joint_ratio > 1.0) {
        throw std::runtime_error("target joint ratio must be in (0, 1]");
    }

    MultiAttributeBounds domains(
        attributes.dim(),
        {std::numeric_limits<std::int32_t>::max(),
         std::numeric_limits<std::int32_t>::min()});
    for (std::size_t label = 0; label < attributes.size(); ++label) {
        for (std::uint32_t dimension = 0; dimension < attributes.dim(); ++dimension) {
            const auto value = attributes.get(label, dimension);
            domains[dimension].first = std::min(domains[dimension].first, value);
            domains[dimension].second = std::max(domains[dimension].second, value);
        }
    }

    const double per_dim_ratio =
        std::pow(target_joint_ratio, 1.0 / attributes.dim());
    std::vector<std::int64_t> widths(attributes.dim());
    for (std::uint32_t dimension = 0; dimension < attributes.dim(); ++dimension) {
        const auto domain_size =
            static_cast<std::int64_t>(domains[dimension].second) -
            static_cast<std::int64_t>(domains[dimension].first) + 1;
        widths[dimension] = std::clamp<std::int64_t>(
            static_cast<std::int64_t>(std::llround(domain_size * per_dim_ratio)),
            1, domain_size);
    }

    std::mt19937 generator(seed);
    std::vector<MultiAttributeBounds> ranges;
    ranges.reserve(query_count);
    for (std::uint32_t query_index = 0; query_index < query_count; ++query_index) {
        MultiAttributeBounds candidate(attributes.dim());
        bool found = false;
        for (std::uint32_t attempt = 0; attempt < 100; ++attempt) {
            for (std::uint32_t dimension = 0; dimension < attributes.dim();
                 ++dimension) {
                const auto last_start =
                    static_cast<std::int64_t>(domains[dimension].second) -
                    widths[dimension] + 1;
                std::uniform_int_distribution<std::int64_t> distribution(
                    domains[dimension].first, last_start);
                const auto lower = distribution(generator);
                candidate[dimension] = {
                    static_cast<std::int32_t>(lower),
                    static_cast<std::int32_t>(lower + widths[dimension] - 1)};
            }
            if (HasAtLeastEligible(attributes, candidate, topk)) {
                found = true;
                break;
            }
        }

        while (!found && !CoversFullDomains(candidate, domains)) {
            ExpandRanges(candidate, domains);
            found = HasAtLeastEligible(attributes, candidate, topk);
        }
        if (!found) {
            throw std::runtime_error(
                "full attribute domains contain fewer than topk labels");
        }
        ranges.push_back(std::move(candidate));
    }
    return ranges;
}

ExactSearchResult ExactTopKChecked(const FlatVectors<float> &points,
                                   const float *query,
                                   const AttributeStore &attributes,
                                   const MultiAttributeBounds &bounds,
                                   std::uint32_t topk) {
    if (topk == 0) {
        throw std::runtime_error("exact top-k requires a positive topk");
    }
    if (points.size() != attributes.size()) {
        throw std::runtime_error("point and attribute counts do not match");
    }
    if (bounds.size() != attributes.dim()) {
        throw std::invalid_argument(
            "attribute bound dimension does not match the store");
    }
    for (const auto &bound : bounds) {
        if (bound.first > bound.second) {
            throw std::invalid_argument(
                "attribute lower bound exceeds upper bound");
        }
    }
    const auto max_label_count =
        static_cast<std::size_t>(std::numeric_limits<int>::max()) + 1U;
    if (points.size() > max_label_count) {
        throw std::runtime_error("point labels cannot be represented as int");
    }

    using Candidate = std::pair<float, int>;
    std::priority_queue<Candidate> top_candidates;
    std::size_t eligible_count = 0;
    for (std::size_t label = 0; label < points.size(); ++label) {
        if (attributes.satisfies(label, bounds)) {
            ++eligible_count;
            const auto distance =
                EuclideanDistance(points[label], query, points.dim());
            if (!IsFiniteDistance(distance)) {
                throw std::runtime_error("exact top-k distance must be finite");
            }
            const Candidate candidate{distance, static_cast<int>(label)};
            if (top_candidates.size() < topk) {
                top_candidates.push(candidate);
            } else if (candidate < top_candidates.top()) {
                top_candidates.pop();
                top_candidates.push(candidate);
            }
        }
    }

    std::vector<Candidate> candidates;
    candidates.reserve(top_candidates.size());
    while (!top_candidates.empty()) {
        candidates.push_back(top_candidates.top());
        top_candidates.pop();
    }
    std::sort(candidates.begin(), candidates.end());

    ExactSearchResult result;
    result.eligible_count = eligible_count;
    result.labels.reserve(candidates.size());
    for (const auto &candidate : candidates) {
        result.labels.push_back(candidate.second);
    }
    return result;
}

std::vector<int> ExactTopK(const FlatVectors<float> &points,
                           const float *query,
                           const AttributeStore &attributes,
                           const MultiAttributeBounds &bounds,
                           std::uint32_t topk) {
    return ExactTopKChecked(points, query, attributes, bounds, topk).labels;
}

MultiAttributeWorkload BuildExactWorkload(
    const FlatVectors<float> &points,
    const FlatVectors<float> &queries,
    const AttributeStore &attributes,
    std::uint32_t topk,
    double target_joint_ratio,
    std::uint32_t seed) {
    if (points.size() != attributes.size()) {
        throw std::runtime_error("point and attribute counts do not match");
    }
    if (queries.dim() != points.dim()) {
        throw std::runtime_error("point and query dimensions do not match");
    }
    if (queries.size() > std::numeric_limits<std::uint32_t>::max()) {
        throw std::runtime_error("query count cannot be represented by the workload");
    }

    MultiAttributeWorkload workload;
    workload.ranges = GenerateRanges(
        attributes, static_cast<std::uint32_t>(queries.size()), topk,
        target_joint_ratio, seed);
    workload.attr_dim = attributes.dim();
    workload.topk = topk;

    std::vector<std::vector<int>> exact_results(queries.size());
    std::exception_ptr first_exception;
    const auto query_count = static_cast<std::int64_t>(queries.size());
#pragma omp parallel for schedule(static)
    for (std::int64_t query_index = 0; query_index < query_count; ++query_index) {
        try {
            auto exact = ExactTopKChecked(
                points, queries[static_cast<std::size_t>(query_index)], attributes,
                workload.ranges[static_cast<std::size_t>(query_index)], topk);
            if (exact.labels.size() != topk) {
                throw std::runtime_error(
                    "exact top-k returned fewer labels than the workload requires");
            }
            exact_results[static_cast<std::size_t>(query_index)] =
                std::move(exact.labels);
        } catch (...) {
#pragma omp critical(multi_attr_exact_workload_exception)
            {
                if (!first_exception) {
                    first_exception = std::current_exception();
                }
            }
        }
    }
    if (first_exception) {
        std::rethrow_exception(first_exception);
    }

    workload.groundtruth = FlatVectors<int>(queries.size(), topk);
    for (std::size_t query_index = 0; query_index < queries.size(); ++query_index) {
        workload.groundtruth.assign_row(query_index,
                                        exact_results[query_index].data());
    }
    return workload;
}

double RecallAtK(const int *truth,
                 std::uint32_t topk,
                 const std::vector<int> &predictions) {
    if (topk == 0) {
        return 0.0;
    }
    const auto prediction_count =
        std::min<std::size_t>(topk, predictions.size());
    const auto prediction_end = predictions.begin() + prediction_count;
    std::size_t matches = 0;
    for (std::uint32_t index = 0; index < topk; ++index) {
        matches += std::find(predictions.begin(), prediction_end, truth[index]) !=
                   prediction_end;
    }
    return static_cast<double>(matches) / topk;
}

std::string BuildWorkloadFileName(double ratio,
                                  std::uint32_t topk,
                                  std::uint32_t query_count,
                                  std::uint64_t point_count,
                                  std::uint32_t attr_dim,
                                  WorkloadFileKind kind) {
    const auto percent = std::lround(ratio * 100.0);
    std::ostringstream name;
    name << "range_" << std::setfill('0') << std::setw(2) << percent << "pct_top"
         << topk << "_q" << query_count << "_N" << point_count << "_A" << attr_dim
         << (kind == WorkloadFileKind::Ranges ? "_ranges.bin" : "_neighbors.bin");
    return name.str();
}

void SaveRanges(const std::string &path,
                const std::vector<MultiAttributeBounds> &ranges,
                std::uint32_t attr_dim) {
    if (attr_dim == 0) {
        throw std::runtime_error("range attribute dimension must be positive");
    }
    if (ranges.size() > std::numeric_limits<std::uint32_t>::max()) {
        throw std::runtime_error("range query count cannot be represented in the file format");
    }
    (void)CheckedValueCount(ranges.size(), attr_dim, 2U,
                            std::vector<std::int32_t>().max_size());
    for (const auto &range : ranges) {
        if (range.size() != attr_dim) {
            throw std::runtime_error("range dimension does not match attr_dim");
        }
        for (const auto &bound : range) {
            if (bound.first > bound.second) {
                throw std::invalid_argument(
                    "range lower bound exceeds upper bound");
            }
        }
    }

    auto stream = OpenForWriting(path);
    WriteHeader(stream, kRangesMagic, static_cast<std::uint32_t>(ranges.size()), attr_dim,
                path);
    for (const auto &range : ranges) {
        for (const auto &bound : range) {
            WriteInt32LittleEndian(stream, bound.first, path);
            WriteInt32LittleEndian(stream, bound.second, path);
        }
    }
    FinishWriting(stream, path);
}

std::vector<MultiAttributeBounds> LoadRanges(const std::string &path,
                                             std::uint32_t expected_attr_dim) {
    const auto file_size = FileSize(path);
    std::ifstream stream(path, std::ios::binary);
    if (!stream) {
        throw std::runtime_error("failed to open workload file for reading: " + path);
    }
    const auto [query_count_u32, attr_dim] = ReadHeader(stream, kRangesMagic, path);
    if (attr_dim == 0) {
        throw std::runtime_error("range attribute dimension must be positive");
    }
    if (attr_dim != expected_attr_dim) {
        throw std::runtime_error("range attribute dimension does not match expectation");
    }
    const auto value_count = CheckedValueCount(query_count_u32, attr_dim, 2U,
                                               std::vector<std::int32_t>().max_size());
    if (query_count_u32 > std::vector<MultiAttributeBounds>().max_size()) {
        throw std::runtime_error("range query count exceeds container capacity");
    }
    if (attr_dim > MultiAttributeBounds().max_size()) {
        throw std::runtime_error("range attribute dimension exceeds container capacity");
    }
    if (file_size != ExpectedFileSize(value_count)) {
        throw std::runtime_error("range file size does not match its header: " + path);
    }

    const auto query_count = static_cast<std::size_t>(query_count_u32);
    std::vector<MultiAttributeBounds> ranges(query_count);
    for (auto &range : ranges) {
        range.resize(attr_dim);
        for (auto &bound : range) {
            bound.first = ReadInt32LittleEndian(stream, path);
            bound.second = ReadInt32LittleEndian(stream, path);
            if (bound.first > bound.second) {
                throw std::runtime_error(
                    "malformed range file has lower bound above upper bound: " +
                    path);
            }
        }
    }
    return ranges;
}

void SaveNeighbors(const std::string &path, const FlatVectors<int> &neighbors) {
    static_assert(sizeof(int) >= sizeof(std::int32_t), "int must hold int32 values");
    if (neighbors.size() > std::numeric_limits<std::uint32_t>::max() ||
        neighbors.dim() > std::numeric_limits<std::uint32_t>::max()) {
        throw std::runtime_error("neighbor shape cannot be represented in the file format");
    }
    if (neighbors.dim() == 0) {
        throw std::runtime_error("neighbor topk must be positive");
    }
    (void)CheckedValueCount(neighbors.size(), static_cast<std::uint32_t>(neighbors.dim()),
                            1U, std::vector<int>().max_size());
    for (std::size_t query = 0; query < neighbors.size(); ++query) {
        for (std::size_t neighbor = 0; neighbor < neighbors.dim(); ++neighbor) {
            const auto value = neighbors(query, neighbor);
            if (value < 0 || value > std::numeric_limits<std::int32_t>::max()) {
                throw std::runtime_error(
                    "neighbor label cannot be represented as non-negative int32");
            }
        }
    }

    auto stream = OpenForWriting(path);
    WriteHeader(stream, kNeighborsMagic, static_cast<std::uint32_t>(neighbors.size()),
                static_cast<std::uint32_t>(neighbors.dim()), path);
    for (std::size_t query = 0; query < neighbors.size(); ++query) {
        for (std::size_t neighbor = 0; neighbor < neighbors.dim(); ++neighbor) {
            const auto value = neighbors(query, neighbor);
            WriteInt32LittleEndian(stream, static_cast<std::int32_t>(value), path);
        }
    }
    FinishWriting(stream, path);
}

FlatVectors<int> LoadNeighbors(const std::string &path,
                               std::uint32_t expected_topk) {
    const auto file_size = FileSize(path);
    std::ifstream stream(path, std::ios::binary);
    if (!stream) {
        throw std::runtime_error("failed to open workload file for reading: " + path);
    }
    const auto [query_count_u32, topk] = ReadHeader(stream, kNeighborsMagic, path);
    if (topk != expected_topk) {
        throw std::runtime_error("neighbor topk does not match expectation");
    }
    if (topk == 0) {
        throw std::runtime_error("neighbor topk must be positive");
    }
    const auto value_count = CheckedValueCount(query_count_u32, topk, 1U,
                                               std::vector<int>().max_size());
    if (file_size != ExpectedFileSize(value_count)) {
        throw std::runtime_error("neighbor file size does not match its header: " + path);
    }

    const auto query_count = static_cast<std::size_t>(query_count_u32);
    FlatVectors<int> neighbors(query_count, topk);
    for (std::size_t query = 0; query < query_count; ++query) {
        for (std::uint32_t neighbor = 0; neighbor < topk; ++neighbor) {
            const auto label = ReadInt32LittleEndian(stream, path);
            if (label < 0) {
                throw std::runtime_error("neighbor file contains a negative label: " + path);
            }
            neighbors(query, neighbor) = label;
        }
    }
    return neighbors;
}

}  // namespace multi_attr
