#include "dynamic_cell_dsg_cli_helpers.h"

#include <cassert>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <string>

namespace {

template <typename Function>
void ExpectThrows(Function&& function, const std::string& expected) {
    bool rejected = false;
    try {
        function();
    } catch (const std::exception& exception) {
        rejected = true;
        assert(std::string(exception.what()).find(expected) !=
               std::string::npos);
    }
    assert(rejected);
}

}  // namespace

int main() {
    const std::filesystem::path mixed_case_index =
        std::filesystem::path("root") / "Existing" / "FutureIndex";
    const std::filesystem::path folded_descendant =
        std::filesystem::path("ROOT") / "existing" / "futureindex" /
        "remaining.bin";

    assert(dynamic_cell_dsg_cli::PathsOverlap(
        mixed_case_index, folded_descendant, true));
    assert(!dynamic_cell_dsg_cli::PathsOverlap(
        mixed_case_index, folded_descendant, false));
    assert(dynamic_cell_dsg_cli::PathsOverlap(
        folded_descendant, mixed_case_index, true));
    assert(!dynamic_cell_dsg_cli::PathsOverlap(
        std::filesystem::path("root") / "index-a",
        std::filesystem::path("root") / "index-b" / "remaining.bin",
        true));

    assert(dynamic_cell_dsg_cli::CheckedAddIndexSize(10, 20) == 30);
    const auto maximum = std::numeric_limits<std::uintmax_t>::max();
    assert(dynamic_cell_dsg_cli::CheckedAddIndexSize(maximum, 0) == maximum);
    ExpectThrows(
        [&] {
            (void)dynamic_cell_dsg_cli::CheckedAddIndexSize(maximum, 1);
        },
        "size overflow");
}
