#!/usr/bin/env python3
"""Pure metric helpers shared by Phase 6.1 plotting and tests."""


def delta_buffer_size(row: dict[str, str]) -> int:
    """Return labels inserted since the last WinFilter rebuild."""
    current = int(row["current_size"])
    rebuilt = int(row["last_rebuilt_size"])
    if rebuilt > current:
        raise ValueError("last_rebuilt_size exceeds current_size")
    return current - rebuilt
