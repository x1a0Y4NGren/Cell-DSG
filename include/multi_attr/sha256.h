#pragma once

#include <cstddef>
#include <string>

namespace multi_attr {

std::string Sha256Bytes(const void *data, std::size_t size);
std::string Sha256File(const std::string &path);

}  // namespace multi_attr
