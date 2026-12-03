#!/usr/bin/env python3
"""Pilot-derived per-method resource gates for Phase 7 formal runs."""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import tempfile
from pathlib import Path


DATASETS = ("sift100k", "gist100k")
METHODS = ("cell", "hnsw", "primary", "winfilter-p1")
GIB = 1024**3
SAFETY_NUMERATOR = 120
SAFETY_DENOMINATOR = 100
TABLE_FIELDS = (
    "Dataset", "Method", "PilotPeakRSSBytes", "SafetyFactor",
    "RequiredMemoryBytes", "CurrentAvailableMemoryBytes", "Pass",
)
FORMAL_PATTERNS = (
    "run_phase7_multidataset_formal.sh",
    "run_phase61_online_dynamic.sh",
    "run_online_dynamic_method",
    "tune_online_dynamic_method",
)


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


def pilot_resource_path(root: Path, dataset: str, method: str) -> Path:
    return root / dataset / "logs" / "repeat_01" / f"{method}.resource.txt"


def pilot_peak_bytes(path: Path, dataset: str, method: str) -> int:
    text = path.read_text(encoding="utf-8")
    status = re.search(r"(?m)^\s*Exit status:\s*(\d+)\s*$", text)
    if status is None or int(status.group(1)) != 0:
        raise ValueError(f"Pilot time-v exit status is not zero: {path}")
    swaps = re.search(r"(?m)^\s*Swaps:\s*(\d+)\s*$", text)
    if swaps is None or int(swaps.group(1)) != 0:
        raise ValueError(f"Pilot time-v swap count is not zero: {path}")
    command = re.search(r'(?m)^\s*Command being timed:\s*"(.*)"\s*$', text)
    if command is None or f"-dataset {dataset}" not in command.group(1):
        raise ValueError(f"Pilot time-v dataset command mismatch: {path}")
    if f"-method {method}" not in command.group(1):
        raise ValueError(f"Pilot time-v method command mismatch: {path}")
    peaks = re.findall(
        r"(?m)^\s*Maximum resident set size \(kbytes\):\s*(\d+)\s*$", text
    )
    if len(peaks) != 1 or int(peaks[0]) <= 0:
        raise ValueError(f"Pilot time-v peak RSS is not unique and positive: {path}")
    return int(peaks[0]) * 1024


def required_memory(peak_bytes: int) -> int:
    scaled = (
        peak_bytes * SAFETY_NUMERATOR + SAFETY_DENOMINATOR - 1
    ) // SAFETY_DENOMINATOR
    return max(scaled, peak_bytes + 2 * GIB)


def row(dataset: str, method: str, peak: int, available: int) -> dict[str, object]:
    required = required_memory(peak)
    return {
        "Dataset": dataset,
        "Method": method,
        "PilotPeakRSSBytes": peak,
        "SafetyFactor": "1.20",
        "RequiredMemoryBytes": required,
        "CurrentAvailableMemoryBytes": available,
        "Pass": str(available >= required).lower(),
    }


def atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, delete=False
    ) as handle:
        handle.write(text)
        temporary = Path(handle.name)
    os.replace(temporary, path)


def write_table(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", newline="", encoding="utf-8", dir=path.parent, delete=False
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=TABLE_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
        temporary = Path(handle.name)
    os.replace(temporary, path)


def ancestor_pids(pid: int) -> set[int]:
    output = {pid}
    current = pid
    while current > 1:
        try:
            fields = Path(f"/proc/{current}/stat").read_text().split()
            current = int(fields[3])
        except (OSError, IndexError, ValueError):
            break
        output.add(current)
    return output


def formal_process_count() -> int:
    ignored = ancestor_pids(os.getpid())
    count = 0
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit() or int(entry.name) in ignored:
            continue
        try:
            command = (entry / "cmdline").read_bytes().replace(b"\0", b" ").decode(
                errors="replace"
            )
        except OSError:
            continue
        if any(pattern in command for pattern in FORMAL_PATTERNS):
            count += 1
    return count


def current_values(args: argparse.Namespace) -> tuple[dict[str, int], int, int, int, int]:
    info = meminfo(args.meminfo)
    available = (
        args.available_bytes
        if args.available_bytes is not None else info.get("MemAvailable", 0)
    )
    swap_used = (
        args.swap_used_bytes
        if getattr(args, "swap_used_bytes", None) is not None
        else info.get("SwapTotal", 0) - info.get("SwapFree", 0)
    )
    disk_free = (
        args.disk_free_bytes
        if getattr(args, "disk_free_bytes", None) is not None
        else shutil.disk_usage(args.disk_path).free
    )
    processes = (
        args.formal_process_count
        if getattr(args, "formal_process_count", None) is not None
        else formal_process_count()
    )
    return info, available, swap_used, disk_free, processes


def table_command(args: argparse.Namespace) -> int:
    info = meminfo(args.meminfo)
    available = (
        args.available_bytes
        if args.available_bytes is not None else info.get("MemAvailable", 0)
    )
    rows = []
    for dataset in DATASETS:
        for method in METHODS:
            peak = pilot_peak_bytes(
                pilot_resource_path(args.pilot_result_root, dataset, method),
                dataset, method,
            )
            rows.append(row(dataset, method, peak, available))
    write_table(args.output, rows)
    return 0 if all(value["Pass"] == "true" for value in rows) else 2


def gate_command(args: argparse.Namespace) -> int:
    info, available, swap_used, disk_free, processes = current_values(args)
    peak = pilot_peak_bytes(
        pilot_resource_path(args.pilot_result_root, args.dataset, args.method),
        args.dataset, args.method,
    )
    required = required_memory(peak)
    required_disk = int(args.min_disk_free_gib * GIB)
    report = {
        **row(args.dataset, args.method, peak, available),
        "PilotResourcePath": str(
            pilot_resource_path(args.pilot_result_root, args.dataset, args.method)
        ),
        "SwapUsedBytes": swap_used,
        "DiskFreeBytes": disk_free,
        "RequiredDiskFreeBytes": required_disk,
        "FormalProcessCount": processes,
        "MemTotalBytes": info.get("MemTotal"),
        "memory_gate_passed": available >= required,
        "disk_gate_passed": disk_free >= required_disk,
        "swap_gate_passed": swap_used == 0,
        "process_gate_passed": processes == 0,
    }
    report["formal_run_allowed"] = all(
        report[key] for key in (
            "memory_gate_passed", "disk_gate_passed", "swap_gate_passed",
            "process_gate_passed",
        )
    )
    atomic_text(args.output, json.dumps(report, indent=2) + "\n")
    return 0 if report["formal_run_allowed"] else 2


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser()
    subparsers = result.add_subparsers(dest="command", required=True)
    table = subparsers.add_parser("table")
    table.add_argument("--pilot-result-root", type=Path, required=True)
    table.add_argument("--output", type=Path, required=True)
    table.add_argument("--meminfo", type=Path, default=Path("/proc/meminfo"))
    table.add_argument("--available-bytes", type=int)
    table.set_defaults(function=table_command)

    gate = subparsers.add_parser("gate")
    gate.add_argument("--pilot-result-root", type=Path, required=True)
    gate.add_argument("--dataset", choices=DATASETS, required=True)
    gate.add_argument("--method", choices=METHODS, required=True)
    gate.add_argument("--disk-path", type=Path, required=True)
    gate.add_argument("--min-disk-free-gib", type=float, default=30.0)
    gate.add_argument("--output", type=Path, required=True)
    gate.add_argument("--meminfo", type=Path, default=Path("/proc/meminfo"))
    gate.add_argument("--available-bytes", type=int)
    gate.add_argument("--swap-used-bytes", type=int)
    gate.add_argument("--disk-free-bytes", type=int)
    gate.add_argument("--formal-process-count", type=int)
    gate.set_defaults(function=gate_command)
    return result


def main() -> int:
    args = parser().parse_args()
    try:
        return args.function(args)
    except (OSError, ValueError) as error:
        parser().error(str(error))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
