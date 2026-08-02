#pragma once

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <string>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace dynamic_cell_dsg_cli {
namespace detail {

inline bool CaseInsensitiveComponentEqual(
    const std::filesystem::path& left,
    const std::filesystem::path& right) {
#if defined(_WIN32)
    const auto& left_native = left.native();
    const auto& right_native = right.native();
    if (left_native.size() > static_cast<std::size_t>(
                                 std::numeric_limits<int>::max()) ||
        right_native.size() > static_cast<std::size_t>(
                                  std::numeric_limits<int>::max())) {
        return false;
    }
    return CompareStringOrdinal(
               left_native.data(), static_cast<int>(left_native.size()),
               right_native.data(), static_cast<int>(right_native.size()),
               TRUE) == CSTR_EQUAL;
#else
    auto left_text = left.generic_string();
    auto right_text = right.generic_string();
    const auto fold_ascii = [](std::string& text) {
        std::transform(
            text.begin(), text.end(), text.begin(), [](unsigned char value) {
                return static_cast<char>(std::tolower(value));
            });
    };
    fold_ascii(left_text);
    fold_ascii(right_text);
    return left_text == right_text;
#endif
}

inline bool IsAncestorOrSame(const std::filesystem::path& ancestor,
                             const std::filesystem::path& path,
                             bool case_insensitive) {
    auto left = ancestor.begin();
    auto right = path.begin();
    for (; left != ancestor.end(); ++left, ++right) {
        if (right == path.end()) {
            return false;
        }
        const bool equal = case_insensitive
                               ? CaseInsensitiveComponentEqual(*left, *right)
                               : *left == *right;
        if (!equal) {
            return false;
        }
    }
    return true;
}

}  // namespace detail

inline bool NativePathsAreCaseInsensitive() noexcept {
#if defined(_WIN32)
    return true;
#else
    return false;
#endif
}

inline bool PathsOverlap(const std::filesystem::path& left,
                         const std::filesystem::path& right,
                         bool case_insensitive) {
    return detail::IsAncestorOrSame(left, right, case_insensitive) ||
           detail::IsAncestorOrSame(right, left, case_insensitive);
}

inline std::uintmax_t CheckedAddIndexSize(std::uintmax_t total,
                                          std::uintmax_t entry_size) {
    if (entry_size > std::numeric_limits<std::uintmax_t>::max() - total) {
        throw std::runtime_error("published index size overflow");
    }
    return total + entry_size;
}

}  // namespace dynamic_cell_dsg_cli
