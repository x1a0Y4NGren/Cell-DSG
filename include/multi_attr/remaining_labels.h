#pragma once

#include <string>
#include <vector>

namespace multi_attr {

void SaveRemainingLabels(const std::string& path,
                         const std::vector<unsigned>& labels);
std::vector<unsigned> LoadRemainingLabels(const std::string& path);

}  // namespace multi_attr
