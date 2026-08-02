#include "multi_attr/remaining_labels.h"

#include <cstdint>
#include <fstream>
#include <limits>
#include <stdexcept>

namespace multi_attr {
namespace {

constexpr std::uint32_t kMagic = 0x4C424753U;
constexpr std::uint32_t kVersion = 1U;

}  // namespace

void SaveRemainingLabels(const std::string& path,
                         const std::vector<unsigned>& labels) {
    std::ofstream output(path, std::ios::binary | std::ios::trunc);
    if (!output) {
        throw std::runtime_error("cannot write remaining labels: " + path);
    }
    const auto count = static_cast<std::uint64_t>(labels.size());
    output.write(reinterpret_cast<const char*>(&kMagic), sizeof(kMagic));
    output.write(reinterpret_cast<const char*>(&kVersion), sizeof(kVersion));
    output.write(reinterpret_cast<const char*>(&count), sizeof(count));
    for (const unsigned label : labels) {
        const auto value = static_cast<std::uint32_t>(label);
        output.write(reinterpret_cast<const char*>(&value), sizeof(value));
    }
    output.flush();
    const bool flush_failed = !output;
    output.close();
    if (flush_failed || !output) {
        throw std::runtime_error("failed to write remaining labels: " + path);
    }
}

std::vector<unsigned> LoadRemainingLabels(const std::string& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        throw std::runtime_error("cannot read remaining labels: " + path);
    }

    std::uint32_t magic = 0;
    std::uint32_t version = 0;
    std::uint64_t count = 0;
    input.read(reinterpret_cast<char*>(&magic), sizeof(magic));
    input.read(reinterpret_cast<char*>(&version), sizeof(version));
    input.read(reinterpret_cast<char*>(&count), sizeof(count));
    if (!input) {
        throw std::runtime_error("truncated remaining labels header: " + path);
    }
    if (magic != kMagic) {
        throw std::runtime_error("invalid remaining labels magic: " + path);
    }
    if (version != kVersion) {
        throw std::runtime_error("unsupported remaining labels version: " + path);
    }
    if (count > std::numeric_limits<std::uint64_t>::max() /
                    sizeof(std::uint32_t)) {
        throw std::runtime_error("remaining labels payload size overflow: " +
                                 path);
    }

    const std::uint64_t payload_size = count * sizeof(std::uint32_t);
    const std::streampos payload_begin = input.tellg();
    input.seekg(0, std::ios::end);
    const std::streampos file_end = input.tellg();
    if (!input || payload_begin < 0 || file_end < payload_begin) {
        throw std::runtime_error("cannot inspect remaining labels size: " +
                                 path);
    }
    const auto actual_payload_size =
        static_cast<std::uint64_t>(file_end - payload_begin);
    if (actual_payload_size < payload_size) {
        throw std::runtime_error("truncated remaining labels payload: " + path);
    }
    if (actual_payload_size > payload_size) {
        throw std::runtime_error("trailing bytes in remaining labels: " + path);
    }
    input.seekg(payload_begin);
    if (!input) {
        throw std::runtime_error("cannot read remaining labels payload: " +
                                 path);
    }

    std::vector<unsigned> labels;
    if (count > labels.max_size()) {
        throw std::runtime_error("remaining labels count is too large: " + path);
    }
    labels.reserve(static_cast<std::size_t>(count));
    for (std::uint64_t i = 0; i < count; ++i) {
        std::uint32_t value = 0;
        input.read(reinterpret_cast<char*>(&value), sizeof(value));
        if (!input) {
            throw std::runtime_error("truncated remaining labels payload: " +
                                     path);
        }
        labels.push_back(static_cast<unsigned>(value));
    }
    return labels;
}

}  // namespace multi_attr
