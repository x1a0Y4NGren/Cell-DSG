#pragma once

#if defined(DYNAMIC_ATTRIBUTE_RANGE_INDEX_ENABLE_TEST_HOOKS)

#include <cstdint>

namespace multi_attr::dynamic_attribute_range_index_test {

enum PublicationFault : std::uint32_t {
    kNoPublicationFault = 0,
    kFailStagingInstall = 1U << 0U,
    kFailBackupRestore = 1U << 1U,
};

void SetPublicationFaults(std::uint32_t faults) noexcept;

}  // namespace multi_attr::dynamic_attribute_range_index_test

#endif
