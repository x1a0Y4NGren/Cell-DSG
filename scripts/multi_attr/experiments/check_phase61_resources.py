#!/usr/bin/env python3
"""Check the Phase 6.1 formal-run memory and disk safety gates."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def meminfo(path: Path) -> dict[str, int]:
    values = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if ":" not in line:
            continue
        key, raw = line.split(":", 1)
        fields = raw.strip().split()
        if not fields:
            continue
        value = int(fields[0])
        if len(fields) > 1 and fields[1] == "kB":
            value *= 1024
        values[key] = value
    return values


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--known-peak-rss-kib", type=int, required=True)
    parser.add_argument("--safety-factor", type=float, default=1.5)
    parser.add_argument("--disk-path", type=Path, required=True)
    parser.add_argument("--min-disk-free-gib", type=float, default=30.0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--meminfo", type=Path, default=Path("/proc/meminfo"))
    parser.add_argument("--available-bytes", type=int)
    parser.add_argument("--disk-free-bytes", type=int)
    args = parser.parse_args()
    if (
        args.known_peak_rss_kib <= 0
        or args.safety_factor < 1
        or args.min_disk_free_gib < 0
    ):
        parser.error("invalid resource threshold")
    info = meminfo(args.meminfo)
    available = (
        args.available_bytes
        if args.available_bytes is not None
        else info.get("MemAvailable", 0)
    )
    disk_free = (
        args.disk_free_bytes
        if args.disk_free_bytes is not None
        else shutil.disk_usage(args.disk_path).free
    )
    required_memory = int(
        args.known_peak_rss_kib * 1024 * args.safety_factor
    )
    required_disk = int(args.min_disk_free_gib * (1024**3))
    memory_ok = available >= required_memory
    disk_ok = disk_free >= required_disk
    report = {
        "known_peak_rss_kib": args.known_peak_rss_kib,
        "safety_factor": args.safety_factor,
        "required_available_memory_bytes": required_memory,
        "available_memory_bytes": available,
        "mem_total_bytes": info.get("MemTotal"),
        "swap_total_bytes": info.get("SwapTotal"),
        "required_disk_free_bytes": required_disk,
        "disk_free_bytes": disk_free,
        "memory_gate_passed": memory_ok,
        "disk_gate_passed": disk_ok,
        "formal_run_allowed": memory_ok and disk_ok,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0 if report["formal_run_allowed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
