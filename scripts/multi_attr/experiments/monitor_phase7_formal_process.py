#!/usr/bin/env python3
"""Run one formal child under vmstat, swap, memory, and process-group guards."""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import tempfile
import time
from pathlib import Path


GIB = 1024**3


def key_values(path: Path) -> dict[str, int]:
    values = {}
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return values
    for line in lines:
        fields = line.replace(":", " ").split()
        if len(fields) < 2:
            continue
        try:
            value = int(fields[1])
        except ValueError:
            continue
        if len(fields) > 2 and fields[2] == "kB":
            value *= 1024
        values[fields[0]] = value
    return values


def swap_counters(path: Path, fallback: tuple[int, int]) -> tuple[int, int]:
    values = key_values(path)
    if "pswpin" not in values or "pswpout" not in values:
        return fallback
    return values["pswpin"], values["pswpout"]


def group_exists(process_group: int) -> bool:
    try:
        os.killpg(process_group, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def process_group_rss_bytes(process_group: int) -> int:
    total_pages = 0
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            stat = (entry / "stat").read_text(encoding="utf-8")
            fields = stat[stat.rfind(")") + 2:].split()
            if int(fields[2]) == process_group:
                total_pages += int(fields[21])
        except (OSError, IndexError, ValueError):
            continue
    return total_pages * os.sysconf("SC_PAGE_SIZE")


def stop_group(process_group: int) -> None:
    if not group_exists(process_group):
        return
    os.killpg(process_group, signal.SIGTERM)
    deadline = time.monotonic() + 2.0
    while group_exists(process_group) and time.monotonic() < deadline:
        time.sleep(0.02)
    if group_exists(process_group):
        os.killpg(process_group, signal.SIGKILL)


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, delete=False
    ) as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")
        temporary = Path(handle.name)
    os.replace(temporary, path)


def run(args: argparse.Namespace) -> int:
    if not args.command:
        raise ValueError("command is required after --")
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.vmstat_log.parent.mkdir(parents=True, exist_ok=True)
    initial_swap = swap_counters(args.vmstat_counters, (0, 0))
    memory = key_values(args.meminfo)
    mem_total = memory.get("MemTotal", 0)
    critical_available = (
        args.critical_available_bytes
        if args.critical_available_bytes is not None
        else max(GIB, (mem_total + 19) // 20)
    )
    rss_limit = (
        args.rss_limit_bytes
        if args.rss_limit_bytes is not None
        else (mem_total * 90 + 99) // 100
    )
    recovery_floor = max(
        args.required_memory_bytes, max(0, args.pre_available_bytes - GIB)
    )
    vmstat_handle = args.vmstat_log.open("w", encoding="utf-8")
    vmstat = subprocess.Popen(
        [str(args.vmstat_binary), "1"], stdout=vmstat_handle,
        stderr=subprocess.STDOUT, text=True,
    )
    child = subprocess.Popen(args.command, start_new_session=True)
    process_group = child.pid
    stop_reason = None
    swap_activity_samples = 0
    pressure_samples = 0
    rss_pressure_samples = 0
    previous_swap = initial_swap
    minimum_available = memory.get("MemAvailable", args.pre_available_bytes)
    maximum_group_rss = 0
    try:
        while child.poll() is None:
            memory = key_values(args.meminfo)
            available = memory.get("MemAvailable", 0)
            minimum_available = min(minimum_available, available)
            current_swap = swap_counters(args.vmstat_counters, previous_swap)
            group_rss = process_group_rss_bytes(process_group)
            maximum_group_rss = max(maximum_group_rss, group_rss)
            if current_swap[0] > previous_swap[0] or current_swap[1] > previous_swap[1]:
                swap_activity_samples += 1
            previous_swap = current_swap
            if available < critical_available:
                pressure_samples += 1
            else:
                pressure_samples = 0
            if group_rss >= rss_limit:
                rss_pressure_samples += 1
            else:
                rss_pressure_samples = 0
            if swap_activity_samples >= args.sustained_swap_samples:
                stop_reason = "sustained_swap_io"
                stop_group(process_group)
                break
            if pressure_samples >= args.sustained_pressure_samples:
                stop_reason = "critical_memory_pressure"
                stop_group(process_group)
                break
            if rss_pressure_samples >= args.sustained_pressure_samples:
                stop_reason = "process_rss_near_memory_limit"
                stop_group(process_group)
                break
            time.sleep(args.sample_interval)
        child_status = child.wait()
    finally:
        vmstat.terminate()
        try:
            vmstat.wait(timeout=2)
        except subprocess.TimeoutExpired:
            vmstat.kill()
            vmstat.wait()
        vmstat_handle.close()

    surviving_descendants = group_exists(process_group)
    if surviving_descendants:
        stop_group(process_group)
    process_group_exited = not group_exists(process_group)
    final_swap = swap_counters(args.vmstat_counters, previous_swap)
    swap_in_delta = max(0, final_swap[0] - initial_swap[0])
    swap_out_delta = max(0, final_swap[1] - initial_swap[1])

    recovery_deadline = time.monotonic() + args.recovery_timeout
    recovered_available = 0
    while time.monotonic() <= recovery_deadline:
        recovered_available = key_values(args.meminfo).get("MemAvailable", 0)
        if recovered_available >= recovery_floor:
            break
        time.sleep(args.sample_interval)
    memory_recovered = recovered_available >= recovery_floor
    outputs_landed = all(path.is_file() and path.stat().st_size > 0
                         for path in args.required_output)
    oom_detected = child_status in (-signal.SIGKILL, 137)
    vmstat_landed = args.vmstat_log.is_file() and args.vmstat_log.stat().st_size > 0
    resource_violation = any((
        stop_reason is not None,
        oom_detected,
        swap_in_delta > 0,
        swap_out_delta > 0,
        surviving_descendants,
        not process_group_exited,
        not memory_recovered,
        not vmstat_landed,
    ))
    paper_result_valid = all((
        child_status == 0,
        stop_reason is None,
        not oom_detected,
        swap_in_delta == 0,
        swap_out_delta == 0,
        not surviving_descendants,
        process_group_exited,
        memory_recovered,
        outputs_landed,
        vmstat_landed,
    ))
    report = {
        "command": args.command,
        "child_exit_status": child_status,
        "stop_reason": stop_reason,
        "oom_detected": oom_detected,
        "swap_in_delta_pages": swap_in_delta,
        "swap_out_delta_pages": swap_out_delta,
        "swap_activity_samples": swap_activity_samples,
        "critical_available_memory_bytes": critical_available,
        "minimum_available_memory_bytes": minimum_available,
        "process_group_rss_limit_bytes": rss_limit,
        "maximum_process_group_rss_bytes": maximum_group_rss,
        "pre_available_memory_bytes": args.pre_available_bytes,
        "required_memory_bytes": args.required_memory_bytes,
        "recovery_floor_bytes": recovery_floor,
        "recovered_available_memory_bytes": recovered_available,
        "memory_recovered": memory_recovered,
        "surviving_descendants_detected": surviving_descendants,
        "process_group_exited": process_group_exited,
        "required_outputs": [str(path) for path in args.required_output],
        "outputs_landed": outputs_landed,
        "vmstat_log": str(args.vmstat_log),
        "resource_violation": resource_violation,
        "paper_result_valid": paper_result_valid,
    }
    atomic_json(args.report, report)
    return 0 if paper_result_valid else 2


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser()
    result.add_argument("--report", type=Path, required=True)
    result.add_argument("--vmstat-log", type=Path, required=True)
    result.add_argument("--required-memory-bytes", type=int, required=True)
    result.add_argument("--pre-available-bytes", type=int, required=True)
    result.add_argument("--required-output", type=Path, action="append", default=[])
    result.add_argument("--meminfo", type=Path, default=Path("/proc/meminfo"))
    result.add_argument(
        "--vmstat-counters", type=Path, default=Path("/proc/vmstat")
    )
    result.add_argument("--vmstat-binary", type=Path, default=Path("/usr/bin/vmstat"))
    result.add_argument("--sample-interval", type=float, default=1.0)
    result.add_argument("--sustained-swap-samples", type=int, default=3)
    result.add_argument("--sustained-pressure-samples", type=int, default=3)
    result.add_argument("--critical-available-bytes", type=int)
    result.add_argument("--rss-limit-bytes", type=int)
    result.add_argument("--recovery-timeout", type=float, default=60.0)
    result.add_argument("command", nargs=argparse.REMAINDER)
    return result


def main() -> int:
    args = parser().parse_args()
    if args.command and args.command[0] == "--":
        args.command = args.command[1:]
    if (
        args.required_memory_bytes <= 0
        or args.pre_available_bytes <= 0
        or args.sample_interval <= 0
        or args.sustained_swap_samples <= 0
        or args.sustained_pressure_samples <= 0
        or args.recovery_timeout < 0
    ):
        parser().error("invalid monitor threshold")
    try:
        return run(args)
    except (OSError, ValueError) as error:
        parser().error(str(error))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
