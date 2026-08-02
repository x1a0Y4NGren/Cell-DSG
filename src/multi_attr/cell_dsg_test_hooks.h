#pragma once

#if defined(CELL_DSG_ENABLE_TEST_HOOKS)

#include <cstdint>

namespace multi_attr::cell_dsg_test {

enum PublicationFault : std::uint32_t {
    kNoPublicationFault = 0,
    kFailStagingInstall = 1U << 0U,
    kFailBackupRestore = 1U << 1U,
    kFailFinalSizeScan = 1U << 2U,
    kStagingPathCollision = 1U << 3U,
    kFailBackupRemoval = 1U << 4U,
    kFailExistingDsgInsert = 1U << 5U,
    kTransitionWorkspaceCollision = 1U << 6U,
    kFailTransitionWorkspaceCleanup = 1U << 7U,
};

void SetPublicationFaults(std::uint32_t faults) noexcept;

}  // namespace multi_attr::cell_dsg_test

#endif
