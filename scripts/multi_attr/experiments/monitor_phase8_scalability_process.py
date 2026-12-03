#!/usr/bin/env python3
"""Supervise one Phase 8 scalability child with fail-closed resource evidence."""

from __future__ import annotations

import argparse
import ctypes
import errno
import json
import os
import signal
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any


GIB = 1024**3
EXIT_UNEXPECTED = 2
EXIT_INVALID_SWAP = 3
DEFAULT_CHILD_TIMEOUT_SECONDS = 24 * 60 * 60
PR_SET_CHILD_SUBREAPER = 36

EVENT_PRIORITY = {
    "process_swap": 0,
    "global_swap": 0,
    "cgroup_swap": 0,
    "global_swap_evidence_unavailable": 0,
    "cgroup_swap_evidence_unavailable": 0,
    "rss_limit": 1,
    "child_crash": 2,
    "sampling_failure": 2,
    "cleanup_failure": 2,
    "child_timeout": 3,
}
EVENT_STATUS = {
    "process_swap": "RESOURCE_INVALID_SWAP",
    "global_swap": "RESOURCE_INVALID_SWAP",
    "cgroup_swap": "RESOURCE_INVALID_SWAP",
    "global_swap_evidence_unavailable": "RESOURCE_INVALID_SWAP",
    "cgroup_swap_evidence_unavailable": "RESOURCE_INVALID_SWAP",
    "rss_limit": "RESOURCE_LIMIT_RSS",
    "child_crash": "FAILED_UNEXPECTED",
    "sampling_failure": "FAILED_UNEXPECTED",
    "cleanup_failure": "FAILED_UNEXPECTED",
    "child_timeout": "FAILED_UNEXPECTED",
}
INVALID_SWAP_KINDS = {
    "process_swap",
    "global_swap",
    "cgroup_swap",
    "global_swap_evidence_unavailable",
    "cgroup_swap_evidence_unavailable",
}


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
        temporary = Path(handle.name)
    os.replace(temporary, path)


def error_record(error: Any) -> dict[str, Any]:
    return {"monotonic_ns": time.monotonic_ns(), "error": str(error)}


def read_mem_available(path: Path) -> int:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as error:
        raise ValueError(f"MemAvailable evidence unavailable: {error}") from error
    for line in lines:
        fields = line.replace(":", " ").split()
        if len(fields) >= 3 and fields[0] == "MemAvailable" and fields[2] == "kB":
            try:
                value = int(fields[1]) * 1024
            except ValueError as error:
                raise ValueError("MemAvailable evidence malformed") from error
            if value <= 0:
                raise ValueError("MemAvailable evidence is not positive")
            return value
    raise ValueError("MemAvailable evidence unavailable")


def read_vmstat(path: Path) -> dict[str, Any]:
    result: dict[str, Any] = {
        "available": False,
        "pswpin_pages": None,
        "pswpout_pages": None,
        "error": None,
    }
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as error:
        result["error"] = str(error)
        return result
    values: dict[str, int] = {}
    malformed = False
    for line in lines:
        fields = line.split()
        if not fields or fields[0] not in ("pswpin", "pswpout"):
            continue
        if len(fields) != 2:
            malformed = True
            continue
        try:
            value = int(fields[1])
        except ValueError:
            malformed = True
            continue
        if value < 0:
            malformed = True
            continue
        values[fields[0]] = value
    if malformed or "pswpin" not in values or "pswpout" not in values:
        result["error"] = "missing or malformed pswpin/pswpout"
        return result
    result.update({
        "available": True,
        "pswpin_pages": values["pswpin"],
        "pswpout_pages": values["pswpout"],
    })
    return result


def read_cgroup_swap(path: Path | None) -> dict[str, Any]:
    if path is None:
        return {"configured": False, "available": False,
                "swap_bytes": None, "error": None}
    try:
        raw = path.read_text(encoding="utf-8").strip()
        value = int(raw)
        if value < 0:
            raise ValueError("negative counter")
    except (OSError, ValueError) as error:
        return {"configured": True, "available": False,
                "swap_bytes": None, "error": str(error)}
    return {"configured": True, "available": True,
            "swap_bytes": value, "error": None}


def _read_proc_process(pid: int,
                       proc_root: Path = Path("/proc")) -> dict[str, Any]:
    entry = proc_root / str(pid)
    raw_stat = (entry / "stat").read_text(encoding="utf-8")
    close = raw_stat.rfind(")")
    if close < 0:
        raise ValueError("process stat is missing closing command delimiter")
    command_fallback = raw_stat[raw_stat.find("(") + 1:close]
    fields = raw_stat[close + 2:].split()
    status_lines = (entry / "status").read_text(encoding="utf-8").splitlines()
    vm_swap = 0
    for line in status_lines:
        parts = line.replace(":", " ").split()
        if len(parts) >= 3 and parts[0] == "VmSwap" and parts[2] == "kB":
            vm_swap = int(parts[1]) * 1024
            break
    try:
        raw_command = (entry / "cmdline").read_bytes()
        command = raw_command.replace(b"\0", b" ").decode(
            "utf-8", errors="replace").strip()
    except OSError:
        command = ""
    return {
        "pid": pid,
        "ppid": int(fields[1]),
        "pgid": int(fields[2]),
        "starttime_ticks": int(fields[19]),
        "state": fields[0],
        "status": fields[0],
        "command": command or command_fallback,
        "rss_bytes": max(0, int(fields[21])) * os.sysconf("SC_PAGE_SIZE"),
        "vm_swap_bytes": max(0, vm_swap),
    }


def proc_process(pid: int, proc_root: Path = Path("/proc")) -> dict[str, Any] | None:
    try:
        return _read_proc_process(pid, proc_root)
    except (OSError, IndexError, ValueError):
        return None


def proc_processes(proc_root: Path = Path("/proc")) -> list[dict[str, Any]]:
    try:
        pids = [int(entry.name) for entry in proc_root.iterdir()
                if entry.name.isdigit()]
    except OSError:
        return []
    processes = [process for pid in pids
                 if (process := proc_process(pid, proc_root)) is not None]
    return sorted(processes, key=lambda process: process["pid"])


class ProcSnapshotError(RuntimeError):
    pass


def strict_proc_process(pid: int,
                        proc_root: Path = Path("/proc")) -> dict[str, Any] | None:
    try:
        return _read_proc_process(pid, proc_root)
    except (FileNotFoundError, ProcessLookupError) as error:
        if error.errno in (None, errno.ENOENT, errno.ESRCH):
            return None
        raise ProcSnapshotError(
            f"process evidence error for pid {pid}: {type(error).__name__}: "
            f"{error}") from error
    except OSError as error:
        if error.errno in (errno.ENOENT, errno.ESRCH):
            return None
        raise ProcSnapshotError(
            f"process evidence error for pid {pid}: {type(error).__name__}: "
            f"{error}") from error
    except (IndexError, ValueError) as error:
        raise ProcSnapshotError(
            f"malformed process evidence for pid {pid}: {error}") from error


def strict_proc_processes(
        proc_root: Path = Path("/proc")) -> list[dict[str, Any]]:
    try:
        entries = list(proc_root.iterdir())
    except OSError as error:
        raise ProcSnapshotError(
            f"cannot enumerate process evidence at {proc_root}: {error}") from error
    numeric = [entry for entry in entries if entry.name.isdigit()]
    if not numeric:
        raise ProcSnapshotError(f"no numeric process entries under {proc_root}")
    processes: list[dict[str, Any]] = []
    for entry in numeric:
        process = strict_proc_process(int(entry.name), proc_root)
        if process is not None:
            processes.append(process)
    if not processes:
        raise ProcSnapshotError(f"no readable process evidence under {proc_root}")
    return sorted(processes, key=lambda process: process["pid"])


def identity(process: dict[str, Any]) -> tuple[int, int]:
    return int(process["pid"]), int(process["starttime_ticks"])


def enable_child_subreaper() -> None:
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0) != 0:
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code))


class ProcessTracker:
    """Track child identities with start times and pidfds when available."""

    def __init__(self, monitor_pid: int, baseline_direct_children: set[tuple[int, int]]):
        self.monitor_pid = monitor_pid
        self.baseline_direct_children = baseline_direct_children
        self.root_identity: tuple[int, int] | None = None
        self.process_group: int | None = None
        self.helper_identities: set[tuple[int, int]] = set()
        self.tracked: dict[tuple[int, int], int | None] = {}
        self.adopted_pids: set[int] = set()

    def add(self, process: dict[str, Any], *, adopted: bool = False) -> None:
        process_identity = identity(process)
        if process_identity in self.tracked:
            if adopted:
                self.adopted_pids.add(process_identity[0])
            return
        pidfd: int | None = None
        if hasattr(os, "pidfd_open"):
            try:
                candidate = os.pidfd_open(process_identity[0], 0)
                current = proc_process(process_identity[0])
                if current is not None and identity(current) == process_identity:
                    pidfd = candidate
                else:
                    os.close(candidate)
                    return
            except OSError:
                pidfd = None
        self.tracked[process_identity] = pidfd
        if adopted:
            self.adopted_pids.add(process_identity[0])

    def set_root(self, process: dict[str, Any]) -> None:
        self.root_identity = identity(process)
        self.process_group = int(process["pgid"])
        self.add(process)

    def add_helper(self, process: dict[str, Any]) -> None:
        self.helper_identities.add(identity(process))

    def discover(self, processes: list[dict[str, Any]]) -> list[dict[str, Any]]:
        by_pid = {int(process["pid"]): process for process in processes}
        changed = True
        while changed:
            changed = False
            tracked_pids = {pid for pid, _ in self.tracked}
            for process in processes:
                process_identity = identity(process)
                if process_identity in self.tracked:
                    continue
                direct_adopted = (
                    int(process["ppid"]) == self.monitor_pid and
                    process_identity not in self.baseline_direct_children and
                    process_identity not in self.helper_identities and
                    process_identity != self.root_identity
                )
                in_group = (self.process_group is not None and
                            int(process["pgid"]) == self.process_group)
                descendant = int(process["ppid"]) in tracked_pids
                if direct_adopted or in_group or descendant:
                    self.add(process, adopted=direct_adopted)
                    changed = True
        live: list[dict[str, Any]] = []
        for process_identity in list(self.tracked):
            process = by_pid.get(process_identity[0])
            if process is not None and identity(process) == process_identity:
                live.append(process)
        return sorted(live, key=lambda process: process["pid"])

    def signal_identity(self, process_identity: tuple[int, int], sig: int) -> bool:
        pidfd = self.tracked.get(process_identity)
        if pidfd is not None and hasattr(signal, "pidfd_send_signal"):
            signal.pidfd_send_signal(pidfd, sig, None, 0)
        else:
            current = strict_proc_process(process_identity[0])
            if current is None or identity(current) != process_identity:
                return False
            os.kill(process_identity[0], sig)
        return True

    def signal_all(self, sig: int) -> tuple[list[int], list[dict[str, Any]]]:
        signaled: list[int] = []
        errors: list[dict[str, Any]] = []
        for process_identity in list(self.tracked):
            try:
                if self.signal_identity(process_identity, sig):
                    signaled.append(process_identity[0])
            except (OSError, ProcSnapshotError) as error:
                if not isinstance(error, OSError) or error.errno != errno.ESRCH:
                    errors.append(error_record(
                        f"signal {sig} pid {process_identity[0]}: {error}"))
        return sorted(set(signaled)), errors

    def reap_adopted(self, direct_child_pid: int | None,
                     helper_pid: int | None) -> list[int]:
        reaped: list[int] = []
        for process_identity in list(self.tracked):
            pid = process_identity[0]
            if pid in (direct_child_pid, helper_pid):
                continue
            current = proc_process(pid)
            if current is None or identity(current) != process_identity:
                continue
            if current["ppid"] != self.monitor_pid or current["state"] != "Z":
                continue
            try:
                waited, _ = os.waitpid(pid, os.WNOHANG)
                if waited == pid:
                    reaped.append(pid)
            except ChildProcessError:
                pass
        return reaped

    def close(self) -> None:
        for pidfd in self.tracked.values():
            if pidfd is not None:
                try:
                    os.close(pidfd)
                except OSError:
                    pass
        self.tracked.clear()


class Evidence:
    def __init__(self, rss_cap_bytes: int, baseline: dict[str, Any]):
        self.rss_cap_bytes = rss_cap_bytes
        self.initial_global = (
            baseline.get("global_pswpin_pages"),
            baseline.get("global_pswpout_pages"),
        )
        self.initial_global_available = bool(
            baseline.get("global_vmstat_available", True))
        self.initial_cgroup = baseline.get("cgroup_swap_bytes")
        self.initial_cgroup_available = self.initial_cgroup is not None
        self.events: list[dict[str, Any]] = []
        self.snapshots: list[dict[str, Any]] = []
        self.maximum_rss = 0
        self.last_rss = 0
        self.maximum_original_group_rss = 0
        self.last_original_group_rss = 0
        self.maximum_process_swap = 0
        self.last_process_swap = 0
        self.maximum_original_group_swap = 0
        self.last_original_group_swap = 0
        self.last_global = self.initial_global
        self.last_global_available = self.initial_global_available
        self.maximum_cgroup = self.initial_cgroup
        self.last_cgroup = self.initial_cgroup
        self.last_cgroup_available = self.initial_cgroup_available
        self.child_exit_status: int | None = None

    def add_event(self, kind: str, timestamp: int, **details: Any) -> None:
        self.events.append({
            "kind": kind,
            "classification": EVENT_STATUS[kind],
            "monotonic_ns": int(timestamp),
            "tie_priority": EVENT_PRIORITY[kind],
            **details,
        })

    def observe(self, sample: dict[str, Any], *, phase: str = "child") -> None:
        timestamp = int(sample["monotonic_ns"])
        rss = int(sample.get("group_rss_bytes", 0))
        process_swap = int(sample.get("process_swap_bytes", 0))
        original_group_rss = int(sample.get(
            "original_process_group_rss_bytes", rss))
        original_group_swap = int(sample.get(
            "original_process_group_swap_bytes", process_swap))
        global_available = bool(sample.get(
            "global_vmstat_available",
            sample.get("global_pswpin_pages") is not None and
            sample.get("global_pswpout_pages") is not None,
        ))
        if global_available:
            current_global = (int(sample["global_pswpin_pages"]),
                              int(sample["global_pswpout_pages"]))
        else:
            current_global = self.last_global
        cgroup_available = sample.get("cgroup_swap_bytes") is not None
        current_cgroup = (int(sample["cgroup_swap_bytes"])
                          if cgroup_available else self.last_cgroup)
        child_exit = sample.get("child_exit_status")

        if phase == "child":
            self.last_rss = rss
            self.maximum_rss = max(self.maximum_rss, rss)
            self.last_original_group_rss = original_group_rss
            self.maximum_original_group_rss = max(
                self.maximum_original_group_rss, original_group_rss)
            self.last_process_swap = process_swap
            self.maximum_process_swap = max(self.maximum_process_swap,
                                            process_swap)
            self.last_original_group_swap = original_group_swap
            self.maximum_original_group_swap = max(
                self.maximum_original_group_swap, original_group_swap)
        if child_exit is not None:
            self.child_exit_status = int(child_exit)
        if phase == "child":
            self.snapshots.append({
                "monotonic_ns": timestamp,
                "phase": phase,
                "processes": sample.get("processes", []),
            })

        if not global_available:
            self.add_event("global_swap_evidence_unavailable", timestamp,
                           phase=phase,
                           error=sample.get("global_vmstat_error"))
        elif (self.last_global_available and self.last_global[0] is not None and
              (current_global[0] > self.last_global[0] or
               current_global[1] > self.last_global[1])):
            self.add_event(
                "global_swap", timestamp, phase=phase,
                pswpin_delta_pages=max(0, current_global[0] - self.last_global[0]),
                pswpout_delta_pages=max(0, current_global[1] - self.last_global[1]),
            )
        if self.initial_cgroup_available and not cgroup_available:
            self.add_event("cgroup_swap_evidence_unavailable", timestamp,
                           phase=phase,
                           error=sample.get("cgroup_swap_error"))
        elif (cgroup_available and self.last_cgroup_available and
              self.last_cgroup is not None and current_cgroup > self.last_cgroup):
            self.add_event("cgroup_swap", timestamp, phase=phase,
                           cgroup_swap_delta_bytes=current_cgroup - self.last_cgroup)
        if phase == "child" and process_swap > 0:
            self.add_event("process_swap", timestamp, phase=phase,
                           process_group_swap_bytes=process_swap)
        if phase == "child" and rss > self.rss_cap_bytes:
            self.add_event("rss_limit", timestamp, phase=phase,
                           rss_bytes=rss, rss_cap_bytes=self.rss_cap_bytes)
        if sample.get("child_timeout"):
            self.add_event("child_timeout", timestamp, phase=phase)
        if sample.get("sampling_fatal_error"):
            self.add_event("sampling_failure", timestamp, phase=phase,
                           error=sample["sampling_fatal_error"])
        if child_exit not in (None, 0):
            self.add_event("child_crash", timestamp, phase=phase,
                           child_exit_status=int(child_exit))

        if global_available:
            self.last_global = current_global
        self.last_global_available = global_available
        if cgroup_available:
            self.last_cgroup = current_cgroup
            self.maximum_cgroup = (current_cgroup if self.maximum_cgroup is None
                                   else max(self.maximum_cgroup, current_cgroup))
        self.last_cgroup_available = cgroup_available

    def ordered_events(self) -> list[dict[str, Any]]:
        return sorted(self.events,
                      key=lambda event: (event["monotonic_ns"],
                                         event["tie_priority"], event["kind"]))


def sample_from_processes(*, timestamp: int, processes: list[dict[str, Any]],
                          process_group: int | None, vmstat: dict[str, Any],
                          cgroup: dict[str, Any], child_exit_status: int | None,
                          child_timeout: bool = False) -> dict[str, Any]:
    group = ([process for process in processes
              if process_group is not None and process["pgid"] == process_group])
    tree_rss = sum(process["rss_bytes"] for process in processes)
    tree_swap = sum(process["vm_swap_bytes"] for process in processes)
    return {
        "monotonic_ns": timestamp,
        "group_rss_bytes": tree_rss,
        "process_swap_bytes": tree_swap,
        "process_tree_rss_bytes": tree_rss,
        "process_tree_swap_bytes": tree_swap,
        "original_process_group_rss_bytes": sum(
            process["rss_bytes"] for process in group),
        "original_process_group_swap_bytes": sum(
            process["vm_swap_bytes"] for process in group),
        "global_vmstat_available": vmstat["available"],
        "global_pswpin_pages": vmstat["pswpin_pages"],
        "global_pswpout_pages": vmstat["pswpout_pages"],
        "global_vmstat_error": vmstat["error"],
        "cgroup_swap_bytes": cgroup["swap_bytes"] if cgroup["available"] else None,
        "cgroup_swap_error": cgroup["error"],
        "child_exit_status": child_exit_status,
        "child_timeout": child_timeout,
        "processes": processes,
    }


def recovery_gate(samples: list[dict[str, Any]], *, rss_cap_bytes: int,
                  pre_available_bytes: int, initial_swap: tuple[int | None, int | None],
                  initial_cgroup: int | None, cgroup_required: bool,
                  helpers: dict[str, bool]) -> dict[str, Any]:
    floor = max(rss_cap_bytes, pre_available_bytes - GIB)
    previous_swap = initial_swap
    previous_cgroup = initial_cgroup
    safe_streak = 0
    used = 0
    final_group: list[int] = []
    final_descendants: list[int] = []
    observations: list[dict[str, Any]] = []
    helpers_stopped = (helpers.get("vmstat_stopped", False) and
                       helpers.get("monitor_helpers_stopped", False))
    for sample in samples:
        used += 1
        global_available = bool(sample.get(
            "global_vmstat_available",
            sample.get("global_pswpin_pages") is not None and
            sample.get("global_pswpout_pages") is not None,
        ))
        current_swap = (
            sample.get("global_pswpin_pages"),
            sample.get("global_pswpout_pages"),
        ) if global_available else previous_swap
        cgroup_available = sample.get("cgroup_swap_bytes") is not None
        current_cgroup = (sample.get("cgroup_swap_bytes")
                          if cgroup_available else previous_cgroup)
        final_group = [int(pid) for pid in sample.get("group_pids", [])]
        final_descendants = [int(pid) for pid in sample.get("descendant_pids", [])]
        swap_unchanged = (global_available and current_swap == previous_swap and
                          (not cgroup_required or
                           (cgroup_available and current_cgroup == previous_cgroup)))
        available_safe = int(sample.get("mem_available_bytes", 0)) >= floor
        processes_gone = not final_group and not final_descendants
        process_sampling_safe = not sample.get("sampling_fatal_error")
        sample_safe = (swap_unchanged and available_safe and processes_gone and
                       helpers_stopped and process_sampling_safe)
        safe_streak = safe_streak + 1 if sample_safe else 0
        observations.append({
            "monotonic_ns": int(sample["monotonic_ns"]),
            "mem_available_bytes": int(sample.get("mem_available_bytes", 0)),
            "global_vmstat_available": global_available,
            "cgroup_swap_available": cgroup_available,
            "swap_unchanged": swap_unchanged,
            "available_memory_safe": available_safe,
            "process_sampling_safe": process_sampling_safe,
            "group_pids": final_group,
            "descendant_pids": final_descendants,
            "safe_streak": safe_streak,
        })
        if global_available:
            previous_swap = current_swap
        if cgroup_available:
            previous_cgroup = current_cgroup
        if safe_streak >= 2:
            break
    return {
        "recovery_floor_bytes": floor,
        "recovery_safe_sample_count": safe_streak,
        "recovery_samples_used": used,
        "recovery_samples": observations,
        "process_group_exited": not final_group,
        "descendants_exited": not final_descendants,
        "remaining_group_pids": final_group,
        "remaining_descendant_pids": final_descendants,
        "recovery_gate_passed": safe_streak >= 2,
    }


def build_report(args: argparse.Namespace, context: dict[str, Any],
                 samples: list[dict[str, Any]], signals: list[dict[str, Any]],
                 survivors: list[int], helpers: dict[str, bool],
                 unexpected_reasons: list[str] | None = None) -> tuple[dict[str, Any], int]:
    if not samples:
        raise ValueError("at least one monitor sample is required")
    evidence = Evidence(args.rss_cap_bytes, samples[0])
    for sample in samples:
        evidence.observe(sample)
    pre_available = int(context.get(
        "pre_child_mem_available_bytes",
        samples[0].get("mem_available_bytes", 0),
    ))
    recovery_samples = context.get("recovery_samples", [])
    recovery = recovery_gate(
        recovery_samples,
        rss_cap_bytes=args.rss_cap_bytes,
        pre_available_bytes=pre_available,
        initial_swap=evidence.last_global,
        initial_cgroup=evidence.last_cgroup,
        cgroup_required=evidence.initial_cgroup_available,
        helpers=helpers,
    )
    for sample in recovery_samples[:recovery["recovery_samples_used"]]:
        evidence.observe({
            **sample,
            "group_rss_bytes": 0,
            "process_swap_bytes": 0,
            "child_exit_status": None,
            "processes": [],
        }, phase="recovery")

    cleanup_errors = list(context.get("cleanup_errors", []))
    for cleanup_error in cleanup_errors:
        if isinstance(cleanup_error, dict):
            timestamp = int(cleanup_error.get("monotonic_ns", time.monotonic_ns()))
            message = str(cleanup_error.get("error", cleanup_error))
        else:
            timestamp = time.monotonic_ns()
            message = str(cleanup_error)
        evidence.add_event("cleanup_failure", timestamp, error=message)

    ordered = evidence.ordered_events()
    earliest = ordered[0] if ordered else None
    invalid_events = [event for event in ordered
                      if event["kind"] in INVALID_SWAP_KINDS]
    timeout_events = [event for event in ordered
                      if event["kind"] == "child_timeout"]
    sampling_events = [event for event in ordered
                       if event["kind"] == "sampling_failure"]
    rss_events = [event for event in ordered if event["kind"] == "rss_limit"]
    crash_events = [event for event in ordered if event["kind"] == "child_crash"]
    reasons = list(unexpected_reasons or [])
    if sampling_events:
        reasons.append("proc_sampling_failure")
    if cleanup_errors:
        reasons.append("cleanup_or_signal_failure")
    outputs_landed = all(path.is_file() and path.stat().st_size > 0
                         for path in args.required_output)
    if (not outputs_landed and not invalid_events and not timeout_events and
            not rss_events and not crash_events):
        reasons.append("required_output_missing_or_empty")

    if invalid_events:
        primary_status = "RESOURCE_INVALID_SWAP"
        primary_event = invalid_events[0]
    elif timeout_events:
        primary_status = "FAILED_UNEXPECTED"
        primary_event = timeout_events[0]
    elif not recovery["recovery_gate_passed"]:
        primary_status = "FAILED_UNEXPECTED"
        primary_event = earliest
        reasons.append("recovery_gate_failed")
    elif reasons:
        primary_status = "FAILED_UNEXPECTED"
        primary_event = earliest
    elif earliest is not None and earliest["kind"] == "rss_limit":
        primary_status = "RESOURCE_LIMIT_RSS"
        primary_event = rss_events[0]
    elif crash_events:
        primary_status = "FAILED_UNEXPECTED"
        primary_event = crash_events[0]
    elif evidence.child_exit_status == 0:
        primary_status = "SUCCESS"
        primary_event = None
    else:
        primary_status = "FAILED_UNEXPECTED"
        primary_event = earliest
        reasons.append("child_exit_unobserved")

    secondary = [event for event in ordered if event is not primary_event]
    initial_global = evidence.initial_global
    last_global = evidence.last_global
    report: dict[str, Any] = {
        "command": args.command,
        "rss_cap_bytes": args.rss_cap_bytes,
        "child_timeout_seconds": args.child_timeout_seconds,
        "primary_status": primary_status,
        "primary_event": primary_event,
        "earliest_observed_event": earliest,
        "chronological_primary_status": (
            earliest["classification"] if earliest else "SUCCESS"),
        "events": ordered,
        "secondary_evidence": secondary,
        "child_exit_status": evidence.child_exit_status,
        "maximum_process_group_rss_bytes": evidence.maximum_rss,
        "last_process_group_rss_bytes": evidence.last_rss,
        "maximum_process_tree_rss_bytes": evidence.maximum_rss,
        "last_process_tree_rss_bytes": evidence.last_rss,
        "maximum_original_process_group_rss_bytes": (
            evidence.maximum_original_group_rss),
        "last_original_process_group_rss_bytes": evidence.last_original_group_rss,
        "rss_limit_scope": "start_time_qualified_tracked_child_tree",
        "swap_evidence": {
            "process_group": {
                "maximum_vm_swap_bytes": evidence.maximum_process_swap,
                "last_vm_swap_bytes": evidence.last_process_swap,
            },
            "process_tree": {
                "maximum_vm_swap_bytes": evidence.maximum_process_swap,
                "last_vm_swap_bytes": evidence.last_process_swap,
                "authoritative": True,
            },
            "original_process_group": {
                "maximum_vm_swap_bytes": evidence.maximum_original_group_swap,
                "last_vm_swap_bytes": evidence.last_original_group_swap,
                "authoritative": False,
            },
            "global_vmstat": {
                "initial_available": evidence.initial_global_available,
                "last_available": evidence.last_global_available,
                "initial_pswpin_pages": initial_global[0],
                "initial_pswpout_pages": initial_global[1],
                "last_pswpin_pages": last_global[0],
                "last_pswpout_pages": last_global[1],
                "pswpin_delta_pages": (
                    None if initial_global[0] is None or last_global[0] is None
                    else max(0, last_global[0] - initial_global[0])),
                "pswpout_delta_pages": (
                    None if initial_global[1] is None or last_global[1] is None
                    else max(0, last_global[1] - initial_global[1])),
            },
            "cgroup": {
                "initially_available": evidence.initial_cgroup_available,
                "last_available": evidence.last_cgroup_available,
                "initial_swap_bytes": evidence.initial_cgroup,
                "maximum_swap_bytes": evidence.maximum_cgroup,
                "last_swap_bytes": evidence.last_cgroup,
            },
        },
        "signals": signals,
        "sigterm_sent": any(item["signal"] == "SIGTERM" for item in signals),
        "sigkill_sent": any(item["signal"] == "SIGKILL" for item in signals),
        "surviving_descendant_pids_detected": sorted(set(survivors)),
        "adopted_descendant_pids_detected": sorted(set(
            context.get("adopted_descendant_pids_detected", []))),
        "process_snapshots": evidence.snapshots,
        "environment_process_snapshots": context.get(
            "environment_process_snapshots", {"before": [], "after": []}),
        "subreaper_enabled": bool(context.get("subreaper_enabled", False)),
        "required_outputs": [str(path) for path in args.required_output],
        "required_outputs_landed": outputs_landed,
        "vmstat_log": str(args.vmstat_log),
        "vmstat_stopped": helpers.get("vmstat_stopped", False),
        "monitor_helpers_stopped": helpers.get("monitor_helpers_stopped", False),
        "unexpected_reasons": sorted(set(reasons)),
        "cleanup_errors": cleanup_errors,
        "child_launch_attempted": bool(context.get("child_launch_attempted", False)),
        **recovery,
    }
    if primary_status == "RESOURCE_INVALID_SWAP":
        return report, EXIT_INVALID_SWAP
    if primary_status in ("SUCCESS", "RESOURCE_LIMIT_RSS"):
        return report, 0
    return report, EXIT_UNEXPECTED


def normalize_fixture_samples(fixture: dict[str, Any]) -> list[dict[str, Any]]:
    samples = fixture.get("samples", [])
    if not samples:
        raise ValueError("fixture samples are required")
    process_group = fixture.get("process_group")
    if process_group is not None:
        process_group = int(process_group)
        tracked_pids = {process_group}
        for sample in samples:
            processes = sample.get("processes", [])
            changed = True
            while changed:
                changed = False
                for process in processes:
                    if (process["pgid"] == process_group or
                            process["ppid"] in tracked_pids):
                        if process["pid"] not in tracked_pids:
                            tracked_pids.add(process["pid"])
                            changed = True
            relevant = [process for process in processes
                        if process["pgid"] == process_group or
                        process["pid"] in tracked_pids]
            group = [process for process in relevant
                     if process["pgid"] == process_group]
            sample["group_rss_bytes"] = sum(
                int(process.get("rss_bytes", 0)) for process in relevant)
            sample["process_swap_bytes"] = sum(
                int(process.get("vm_swap_bytes", 0)) for process in relevant)
            sample["process_tree_rss_bytes"] = sample["group_rss_bytes"]
            sample["process_tree_swap_bytes"] = sample["process_swap_bytes"]
            sample["original_process_group_rss_bytes"] = sum(
                int(process.get("rss_bytes", 0)) for process in group)
            sample["original_process_group_swap_bytes"] = sum(
                int(process.get("vm_swap_bytes", 0)) for process in group)
            sample["processes"] = relevant
    for sample in samples:
        if "global_vmstat_available" not in sample:
            sample["global_vmstat_available"] = (
                sample.get("global_pswpin_pages") is not None and
                sample.get("global_pswpout_pages") is not None)
    return samples


def fixture_run(args: argparse.Namespace) -> int:
    fixture = json.loads(args.fixture_samples.read_text(encoding="utf-8"))
    samples = normalize_fixture_samples(fixture)
    termination = fixture.get("termination", {})
    survivors = [int(pid) for pid in
                 termination.get("survivors_after_sigterm", [])]
    probe = Evidence(args.rss_cap_bytes, samples[0])
    for sample in samples:
        probe.observe(sample)
    trigger_events = [event for event in probe.ordered_events()
                      if event["kind"] != "child_crash"]
    signals: list[dict[str, Any]] = []
    if trigger_events:
        start = int(trigger_events[0]["monotonic_ns"])
        signals.append({"signal": "SIGTERM", "scope": "tracked_tree",
                        "monotonic_ns": start})
        if survivors:
            grace = int(termination.get("grace_elapsed_ns", 2_000_000_000))
            signals.append({"signal": "SIGKILL", "scope": "survivors",
                            "pids": survivors, "monotonic_ns": start + grace})
    args.vmstat_log.parent.mkdir(parents=True, exist_ok=True)
    args.vmstat_log.write_text(
        "fixture vmstat evidence\n" +
        "\n".join(json.dumps(sample, sort_keys=True) for sample in samples) + "\n",
        encoding="utf-8",
    )
    helpers = fixture.get(
        "helpers", {"vmstat_stopped": True, "monitor_helpers_stopped": True})
    report, exit_code = build_report(
        args, fixture, samples, signals, survivors, helpers)
    atomic_json(args.report, report)
    return exit_code


def stop_process(process: subprocess.Popen[Any] | None,
                 *, timeout: float = 2.0) -> bool:
    if process is None:
        return True
    if process.poll() is None:
        try:
            process.terminate()
        except OSError:
            pass
        try:
            process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            try:
                process.kill()
            except OSError:
                pass
            try:
                process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                return False
    return process.poll() is not None


def terminate_tracked_tree(tracker: ProcessTracker, *, direct_child_pid: int | None,
                           helper_pid: int | None,
                           signals: list[dict[str, Any]],
                           cleanup_errors: list[dict[str, Any]],
                           sample_interval: float) -> list[int]:
    term_pids, errors = tracker.signal_all(signal.SIGTERM)
    cleanup_errors.extend(errors)
    if term_pids:
        signals.append({"signal": "SIGTERM", "scope": "tracked_tree",
                        "pids": term_pids, "monotonic_ns": time.monotonic_ns()})
    deadline = time.monotonic() + 2.0
    live: list[dict[str, Any]] = []
    while time.monotonic() < deadline:
        live = tracker.discover(proc_processes())
        tracker.reap_adopted(direct_child_pid, helper_pid)
        live = [process for process in tracker.discover(proc_processes())
                if process["state"] != "Z"]
        if not live:
            break
        time.sleep(min(sample_interval, 0.02))
    survivors = [process["pid"] for process in live]
    if survivors:
        kill_pids, errors = tracker.signal_all(signal.SIGKILL)
        cleanup_errors.extend(errors)
        if kill_pids:
            signals.append({"signal": "SIGKILL", "scope": "survivors",
                            "pids": kill_pids,
                            "monotonic_ns": time.monotonic_ns()})
    reap_deadline = time.monotonic() + 2.0
    while time.monotonic() < reap_deadline:
        tracker.reap_adopted(direct_child_pid, helper_pid)
        live = tracker.discover(proc_processes())
        if not live:
            break
        time.sleep(min(sample_interval, 0.02))
    return sorted(set(survivors))


def real_recovery_samples(args: argparse.Namespace, tracker: ProcessTracker,
                          pre_available: int, helpers: dict[str, bool],
                          initial_swap: tuple[int | None, int | None],
                          initial_cgroup: int | None,
                          cgroup_required: bool,
                          direct_child_pid: int | None,
                          helper_pid: int | None) -> list[dict[str, Any]]:
    samples: list[dict[str, Any]] = []
    deadline = time.monotonic() + args.recovery_timeout
    while time.monotonic() <= deadline:
        sampling_error: str | None = None
        try:
            recovery_proc_root = args.recovery_proc_root or args.proc_root
            processes = strict_proc_processes(recovery_proc_root)
            live = tracker.discover(processes)
        except ProcSnapshotError as error:
            sampling_error = str(error)
            live = tracker.discover(proc_processes())
        tracker.reap_adopted(direct_child_pid, helper_pid)
        live = tracker.discover(proc_processes())
        vmstat = read_vmstat(args.vmstat_counters)
        cgroup = read_cgroup_swap(args.cgroup_swap_current)
        try:
            available = read_mem_available(args.meminfo)
        except ValueError:
            available = 0
        group_pids = [process["pid"] for process in live
                      if tracker.process_group is not None and
                      process["pgid"] == tracker.process_group]
        descendant_pids = [process["pid"] for process in live
                           if tracker.root_identity is None or
                           identity(process) != tracker.root_identity]
        samples.append({
            "monotonic_ns": time.monotonic_ns(),
            "mem_available_bytes": available,
            "global_vmstat_available": vmstat["available"],
            "global_pswpin_pages": vmstat["pswpin_pages"],
            "global_pswpout_pages": vmstat["pswpout_pages"],
            "global_vmstat_error": vmstat["error"],
            "cgroup_swap_bytes": (cgroup["swap_bytes"]
                                  if cgroup["available"] else None),
            "cgroup_swap_error": cgroup["error"],
            "sampling_fatal_error": sampling_error,
            "group_pids": group_pids,
            "descendant_pids": descendant_pids,
        })
        partial = recovery_gate(
            samples, rss_cap_bytes=args.rss_cap_bytes,
            pre_available_bytes=pre_available,
            initial_swap=initial_swap,
            initial_cgroup=initial_cgroup,
            cgroup_required=cgroup_required,
            helpers=helpers,
        )
        if partial["recovery_gate_passed"]:
            break
        time.sleep(args.sample_interval)
    return samples


def real_run(args: argparse.Namespace) -> int:
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.vmstat_log.parent.mkdir(parents=True, exist_ok=True)
    baseline_proc_error: str | None = None
    try:
        before_environment = strict_proc_processes(args.proc_root)
    except ProcSnapshotError as error:
        before_environment = []
        baseline_proc_error = str(error)
    monitor_pid = os.getpid()
    baseline_direct = {identity(process) for process in before_environment
                       if process["ppid"] == monitor_pid}
    tracker = ProcessTracker(monitor_pid, baseline_direct)
    vmstat_handle: Any = None
    vmstat_helper: subprocess.Popen[Any] | None = None
    child: subprocess.Popen[Any] | None = None
    samples: list[dict[str, Any]] = []
    signals: list[dict[str, Any]] = []
    survivors: list[int] = []
    unexpected_reasons: list[str] = []
    cleanup_errors: list[dict[str, Any]] = []
    child_launch_attempted = False
    subreaper_enabled = False
    pre_available = 0
    initial_cgroup_available = False
    initial_cgroup_value: int | None = None
    vmstat_stopped = True
    child_start = time.monotonic()
    resource_triggered = False
    timed_out = False

    baseline_vmstat = read_vmstat(args.vmstat_counters)
    baseline_cgroup = read_cgroup_swap(args.cgroup_swap_current)
    try:
        pre_available = read_mem_available(args.meminfo)
    except ValueError as error:
        unexpected_reasons.append(str(error))
    initial_cgroup_available = baseline_cgroup["available"]
    initial_cgroup_value = baseline_cgroup["swap_bytes"]
    baseline_sample = sample_from_processes(
        timestamp=time.monotonic_ns(), processes=[], process_group=None,
        vmstat=baseline_vmstat, cgroup=baseline_cgroup,
        child_exit_status=None)
    if baseline_proc_error is not None:
        baseline_sample["sampling_fatal_error"] = baseline_proc_error
        unexpected_reasons.append("proc_sampling_failure")
    samples.append(baseline_sample)

    try:
        enable_child_subreaper()
        subreaper_enabled = True
        if not baseline_vmstat["available"]:
            args.vmstat_log.write_text(
                f"vmstat evidence unavailable: {baseline_vmstat['error']}\n",
                encoding="utf-8")
        elif unexpected_reasons:
            args.vmstat_log.write_text("monitor preflight failed\n", encoding="utf-8")
        else:
            vmstat_handle = args.vmstat_log.open("w", encoding="utf-8")
            vmstat_helper = subprocess.Popen(
                [str(args.vmstat_binary), "1"], stdout=vmstat_handle,
                stderr=subprocess.STDOUT, text=True)
            helper_process = proc_process(vmstat_helper.pid, args.proc_root)
            if helper_process is not None:
                tracker.add_helper(helper_process)
            child_launch_attempted = True
            child = subprocess.Popen(args.command, start_new_session=True)
            root_process = None
            capture_deadline = time.monotonic() + 0.5
            while root_process is None and time.monotonic() < capture_deadline:
                root_process = proc_process(child.pid, args.proc_root)
                if root_process is None and child.poll() is not None:
                    break
            if root_process is not None:
                tracker.set_root(root_process)
            else:
                unexpected_reasons.append("child_identity_unavailable")
            child_start = time.monotonic()

            while True:
                child_status = child.poll()
                try:
                    processes = strict_proc_processes(args.proc_root)
                except ProcSnapshotError as error:
                    unexpected_reasons.append("proc_sampling_failure")
                    vmstat = read_vmstat(args.vmstat_counters)
                    cgroup = read_cgroup_swap(args.cgroup_swap_current)
                    samples.append({
                        **sample_from_processes(
                            timestamp=time.monotonic_ns(), processes=[],
                            process_group=tracker.process_group, vmstat=vmstat,
                            cgroup=cgroup, child_exit_status=child_status),
                        "sampling_fatal_error": str(error),
                    })
                    survivors = terminate_tracked_tree(
                        tracker, direct_child_pid=child.pid,
                        helper_pid=vmstat_helper.pid, signals=signals,
                        cleanup_errors=cleanup_errors,
                        sample_interval=args.sample_interval)
                    break
                live = tracker.discover(processes)
                tracker.reap_adopted(child.pid, vmstat_helper.pid)
                deadline_hit = (time.monotonic() - child_start >=
                                args.child_timeout_seconds)
                vmstat = read_vmstat(args.vmstat_counters)
                cgroup = read_cgroup_swap(args.cgroup_swap_current)
                sample = sample_from_processes(
                    timestamp=time.monotonic_ns(), processes=live,
                    process_group=tracker.process_group, vmstat=vmstat,
                    cgroup=cgroup, child_exit_status=child_status,
                    child_timeout=deadline_hit)
                samples.append(sample)

                if vmstat_helper.poll() is not None:
                    unexpected_reasons.append("vmstat_helper_exited")
                    cleanup_errors.append(error_record(
                        f"vmstat helper exit status {vmstat_helper.returncode}"))
                    survivors = terminate_tracked_tree(
                        tracker, direct_child_pid=child.pid,
                        helper_pid=vmstat_helper.pid, signals=signals,
                        cleanup_errors=cleanup_errors,
                        sample_interval=args.sample_interval)
                    break

                new_probe = Evidence(args.rss_cap_bytes, samples[0])
                for observed in samples:
                    new_probe.observe(observed)
                has_resource = any(event["kind"] in INVALID_SWAP_KINDS or
                                   event["kind"] == "rss_limit"
                                   for event in new_probe.events)
                if deadline_hit:
                    timed_out = True
                    unexpected_reasons.append("child_timeout")
                    survivors = terminate_tracked_tree(
                        tracker, direct_child_pid=child.pid,
                        helper_pid=vmstat_helper.pid, signals=signals,
                        cleanup_errors=cleanup_errors,
                        sample_interval=args.sample_interval)
                    break
                if has_resource and not resource_triggered:
                    resource_triggered = True
                    survivors = terminate_tracked_tree(
                        tracker, direct_child_pid=child.pid,
                        helper_pid=vmstat_helper.pid, signals=signals,
                        cleanup_errors=cleanup_errors,
                        sample_interval=args.sample_interval)
                    break
                live_non_zombie = [process for process in live
                                   if process["state"] != "Z"]
                root_live = (tracker.root_identity is not None and any(
                    identity(process) == tracker.root_identity
                    for process in live_non_zombie))
                descendants_live = [process for process in live_non_zombie
                                    if tracker.root_identity is None or
                                    identity(process) != tracker.root_identity]
                if child_status is not None and not root_live and not descendants_live:
                    break
                time.sleep(args.sample_interval)
    except OSError as error:
        if child is None:
            unexpected_reasons.append("child_launch_failed" if child_launch_attempted
                                      else "helper_launch_failed")
        else:
            unexpected_reasons.append("monitor_runtime_exception")
        cleanup_errors.append(error_record(error))
    except Exception as error:  # best-effort evidence must survive unexpected faults
        unexpected_reasons.append("monitor_runtime_exception")
        cleanup_errors.append(error_record(f"{type(error).__name__}: {error}"))
    finally:
        if child is not None:
            try:
                live = tracker.discover(proc_processes())
                if any(process["state"] != "Z" for process in live):
                    extra_survivors = terminate_tracked_tree(
                        tracker, direct_child_pid=child.pid,
                        helper_pid=(vmstat_helper.pid if vmstat_helper else None),
                        signals=signals, cleanup_errors=cleanup_errors,
                        sample_interval=args.sample_interval)
                    survivors = sorted(set(survivors + extra_survivors))
                if child.poll() is None:
                    child.wait(timeout=2)
            except (OSError, subprocess.TimeoutExpired) as error:
                cleanup_errors.append(error_record(f"child cleanup: {error}"))
        vmstat_stopped = stop_process(vmstat_helper)
        if vmstat_handle is not None:
            try:
                vmstat_handle.close()
            except OSError as error:
                cleanup_errors.append(error_record(f"vmstat log close: {error}"))

    helpers = {"vmstat_stopped": vmstat_stopped,
               "monitor_helpers_stopped": vmstat_stopped}
    recovery_samples = real_recovery_samples(
        args, tracker, pre_available, helpers,
        initial_swap=(baseline_vmstat["pswpin_pages"],
                      baseline_vmstat["pswpout_pages"]),
        initial_cgroup=initial_cgroup_value,
        cgroup_required=initial_cgroup_available,
        direct_child_pid=(child.pid if child else None),
        helper_pid=(vmstat_helper.pid if vmstat_helper else None),
    )
    if child is not None and child.poll() is not None:
        final_status = child.returncode
        samples.append(sample_from_processes(
            timestamp=time.monotonic_ns(), processes=tracker.discover(proc_processes()),
            process_group=tracker.process_group,
            vmstat=read_vmstat(args.vmstat_counters),
            cgroup=read_cgroup_swap(args.cgroup_swap_current),
            child_exit_status=final_status, child_timeout=timed_out))
    try:
        after_environment = strict_proc_processes(args.proc_root)
    except ProcSnapshotError as error:
        after_environment = []
        unexpected_reasons.append("proc_sampling_failure")
        samples.append({
            **sample_from_processes(
                timestamp=time.monotonic_ns(), processes=[],
                process_group=tracker.process_group,
                vmstat=read_vmstat(args.vmstat_counters),
                cgroup=read_cgroup_swap(args.cgroup_swap_current),
                child_exit_status=(child.returncode if child else None)),
            "sampling_fatal_error": str(error),
        })
    context = {
        "pre_child_mem_available_bytes": pre_available,
        "recovery_samples": recovery_samples,
        "environment_process_snapshots": {
            "before": before_environment,
            "after": after_environment,
        },
        "subreaper_enabled": subreaper_enabled,
        "adopted_descendant_pids_detected": sorted(tracker.adopted_pids),
        "cleanup_errors": cleanup_errors,
        "child_launch_attempted": child_launch_attempted,
    }
    try:
        report, exit_code = build_report(
            args, context, samples, signals, survivors, helpers,
            unexpected_reasons)
    except Exception as error:
        report = {
            "command": args.command,
            "primary_status": "FAILED_UNEXPECTED",
            "events": [],
            "secondary_evidence": [],
            "unexpected_reasons": ["report_construction_failed"],
            "cleanup_errors": cleanup_errors + [f"{type(error).__name__}: {error}"],
            "vmstat_stopped": vmstat_stopped,
            "monitor_helpers_stopped": vmstat_stopped,
            "recovery_gate_passed": False,
            "environment_process_snapshots": {
                "before": before_environment,
                "after": after_environment,
            },
        }
        exit_code = EXIT_UNEXPECTED
    atomic_json(args.report, report)
    tracker.close()
    return exit_code


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser()
    result.add_argument("--rss-cap-bytes", type=int, required=True)
    result.add_argument("--report", type=Path, required=True)
    result.add_argument("--vmstat-log", type=Path, required=True)
    result.add_argument("--required-output", type=Path, action="append", default=[])
    result.add_argument("--meminfo", type=Path, default=Path("/proc/meminfo"))
    result.add_argument("--vmstat-counters", type=Path,
                        default=Path("/proc/vmstat"))
    result.add_argument("--cgroup-swap-current", type=Path)
    result.add_argument("--vmstat-binary", type=Path,
                        default=Path("/usr/bin/vmstat"))
    result.add_argument("--proc-root", type=Path, default=Path("/proc"))
    result.add_argument("--recovery-proc-root", type=Path)
    result.add_argument("--fixture-samples", type=Path)
    result.add_argument("--sample-interval", type=float, default=0.25)
    result.add_argument("--recovery-timeout", type=float, default=60.0)
    result.add_argument(
        "--child-timeout-seconds", type=float,
        default=DEFAULT_CHILD_TIMEOUT_SECONDS,
        help="hard child/tree supervision deadline (default: 86400 seconds)")
    result.add_argument("command", nargs=argparse.REMAINDER)
    return result


def main() -> int:
    argument_parser = parser()
    args = argument_parser.parse_args()
    if args.command and args.command[0] == "--":
        args.command = args.command[1:]
    if not args.command:
        argument_parser.error("command is required after --")
    if (args.rss_cap_bytes <= 0 or args.sample_interval <= 0 or
            args.recovery_timeout < 0 or args.child_timeout_seconds <= 0):
        argument_parser.error("invalid monitor threshold")
    try:
        return fixture_run(args) if args.fixture_samples else real_run(args)
    except (OSError, ValueError, json.JSONDecodeError) as error:
        fallback = {
            "command": args.command,
            "primary_status": "FAILED_UNEXPECTED",
            "events": [],
            "secondary_evidence": [],
            "unexpected_reasons": ["monitor_top_level_exception"],
            "cleanup_errors": [f"{type(error).__name__}: {error}"],
            "recovery_gate_passed": False,
            "vmstat_stopped": True,
            "monitor_helpers_stopped": True,
        }
        atomic_json(args.report, fallback)
        return EXIT_UNEXPECTED


if __name__ == "__main__":
    raise SystemExit(main())
