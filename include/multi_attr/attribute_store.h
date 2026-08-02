#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace multi_attr {

using AttributeBound = std::pair<std::int32_t, std::int32_t>;
using MultiAttributeBounds = std::vector<AttributeBound>;

class AttributeStore {
public:
    static constexpr std::uint32_t kMagic = 0x41545452U;
    static constexpr std::uint32_t kVersion = 1U;

    static AttributeStore GenerateSynthetic(std::size_t point_count,
                                            std::uint32_t attr_dim,
                                            std::uint32_t seed,
                                            std::int32_t value_max);
    void save(const std::string &path) const;
    static AttributeStore load(const std::string &path);

    std::size_t size() const noexcept { return point_count_; }
    std::uint32_t dim() const noexcept { return attr_dim_; }
    std::int32_t get(std::size_t label, std::uint32_t dimension) const;
    bool satisfies(std::size_t label, const MultiAttributeBounds &bounds) const;

private:
    AttributeStore(std::size_t point_count,
                   std::uint32_t attr_dim,
                   std::vector<std::int32_t> values);
    static void ValidateShape(std::size_t point_count, std::uint32_t attr_dim);

    std::size_t point_count_ = 0;
    std::uint32_t attr_dim_ = 0;
    std::vector<std::int32_t> values_;
};

}  // namespace multi_attr
