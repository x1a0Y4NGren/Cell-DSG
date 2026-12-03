#!/usr/bin/env python3
"""Resource-guarded runner for the two Phase 8 Step 4 reviewer experiments."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Mapping, Sequence


SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from phase8_scalability_common import (  # noqa: E402
    atomic_json,
    checksum_tree,
    safe_child_rss_cap,
    sha256_file,
    validate_checksum_tree,
)


SEGMENTS = (2, 4, 8)
MIN_CELL_SIZES = (32, 64, 128)
SEEDS = (2025, 2026, 2027)
COORDINATES = tuple(
    (segments, minimum, seed)
    for segments in SEGMENTS for minimum in MIN_CELL_SIZES for seed in SEEDS
)
STATUS_FIELDS = (
    "SegmentsPerAttr", "MinCellSize", "Seed", "Status", "Attempted",
    "AttemptNumber", "ResultSource", "EvidencePath", "BlockedBy",
)
TERMINAL = {"SUCCESS", "RESOURCE_LIMIT_RSS"}
FAILURE = {"RESOURCE_INVALID_SWAP", "FAILED_UNEXPECTED"}
MONITOR_EXIT_CODES = {
    "SUCCESS": 0,
    "RESOURCE_LIMIT_RSS": 0,
    "RESOURCE_INVALID_SWAP": 3,
    "FAILED_UNEXPECTED": 2,
}
EXPECTED_STEP2_CATALOG = "cf52ac0df0a90f965e39d32abd4685abef9a607d3de121af34dc892fd0ee00c0"
EXPECTED_STEP2_COMMIT = "b34a251ede8354fb2aba7d3e5c491c3146888fe7"
PROMOTION_DECISION = "MICROBENCH_REQUIRED"
FAILED_RUNNER_COMMIT = "9c8a1d0e69413690d0749574f8ace212957b1d67"
INVOCATION_FAILED_COMMIT = "095491d6e4182adc411e81649e0e2bac78f71089"
DIAGNOSTIC_FAILED_COMMIT = "0308d318b0ff2f00822eb159d437b0f07cb85911"


def _load_json(path: Path) -> dict:
    with Path(path).open(encoding="utf-8") as source:
        value = json.load(source)
    if not isinstance(value, dict):
        raise ValueError(f"JSON object required: {path}")
    return value


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ValueError(f"cannot load Python module: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _atomic_csv(path: Path, fields: Sequence[str], rows: Sequence[Mapping]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", newline="", encoding="utf-8", dir=path.parent,
            prefix=f".{path.name}.", suffix=".tmp", delete=False,
        ) as handle:
            temporary = Path(handle.name)
            writer = csv.DictWriter(handle, fieldnames=list(fields), lineterminator="\n")
            writer.writeheader()
            for row in rows:
                writer.writerow({field: row.get(field, "") for field in fields})
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _atomic_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent,
            prefix=f".{path.name}.", suffix=".tmp", delete=False,
        ) as handle:
            temporary = Path(handle.name)
            handle.write(value)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _atomic_copy(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=destination.parent, prefix=f".{destination.name}.",
            suffix=".tmp", delete=False,
        ) as output, Path(source).open("rb") as input_handle:
            temporary = Path(output.name)
            shutil.copyfileobj(input_handle, output)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, destination)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _meminfo(path: Path = Path("/proc/meminfo")) -> dict[str, int]:
    values: dict[str, int] = {}
    with path.open(encoding="utf-8") as source:
        for line in source:
            parts = line.split()
            if len(parts) >= 2 and parts[0].endswith(":"):
                values[parts[0][:-1]] = int(parts[1]) * 1024
    if "MemTotal" not in values or "MemAvailable" not in values:
        raise ValueError("/proc/meminfo is incomplete")
    return values


def _load_step3(args: argparse.Namespace):
    return _load_module(
        args.repo / "scripts/multi_attr/experiments/run_phase8_scalability_formal.py",
        "phase8_step3_runner",
    )


def _relative_or_absolute(root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def finalize_monitor_report(
    raw_report: Mapping, monitor_exit_code: int, coordinate: Mapping,
    monitor_command: Sequence[str],
) -> dict:
    """Bind the wrapper process exit to the monitor's semantic report."""
    status = raw_report.get("primary_status")
    if status not in MONITOR_EXIT_CODES:
        raise ValueError(f"resource monitor primary status is invalid: {status}")
    expected = MONITOR_EXIT_CODES[str(status)]
    if isinstance(monitor_exit_code, bool) or monitor_exit_code != expected:
        raise ValueError(
            "resource monitor process/report exit semantics mismatch: "
            f"status={status}, expected={expected}, actual={monitor_exit_code}"
        )
    existing = raw_report.get("monitor_exit_code")
    if existing is not None and existing != monitor_exit_code:
        raise ValueError("resource monitor raw report carries a contradictory exit code")
    report = dict(raw_report)
    report["monitor_exit_code"] = monitor_exit_code
    report["step4_coordinate"] = dict(coordinate)
    report["orchestrator_command"] = list(monitor_command)
    return report


def infer_historical_success_monitor_exit(report: Mapping) -> int:
    """Infer only the one known pre-fix SUCCESS omission, fail closed otherwise."""
    required_true = (
        "required_outputs_landed", "process_group_exited", "descendants_exited",
        "vmstat_stopped", "monitor_helpers_stopped", "recovery_gate_passed",
    )
    if (
        report.get("monitor_exit_code") is not None
        or report.get("primary_status") != "SUCCESS"
        or report.get("chronological_primary_status") != "SUCCESS"
        or report.get("child_exit_status") != 0
        or any(report.get(field) is not True for field in required_true)
        or int(report.get("recovery_safe_sample_count", 0)) < 2
        or report.get("cleanup_errors") not in ([], None)
        or report.get("unexpected_reasons") not in ([], None)
        or report.get("events") not in ([], None)
        or report.get("signals") not in ([], None)
        or report.get("secondary_evidence") not in ([], None)
    ):
        raise ValueError("historical monitor report is not an unambiguous clean SUCCESS")
    swap = report.get("swap_evidence")
    if not isinstance(swap, Mapping):
        raise ValueError("historical monitor report lacks swap evidence")
    process_tree = swap.get("process_tree")
    global_vmstat = swap.get("global_vmstat")
    if (
        not isinstance(process_tree, Mapping)
        or process_tree.get("maximum_vm_swap_bytes") != 0
        or process_tree.get("last_vm_swap_bytes") != 0
        or not isinstance(global_vmstat, Mapping)
        or global_vmstat.get("pswpin_delta_pages") != 0
        or global_vmstat.get("pswpout_delta_pages") != 0
    ):
        raise ValueError("historical monitor report has nonzero or incomplete swap evidence")
    return 0


def validate_promotion_microbench(path: Path) -> dict:
    fields = (
        "Repetition", "EventIndex", "Label", "CellId", "CellSizeBefore",
        "CellSizeAfter", "RepresentationBefore", "RepresentationAfter",
        "PromotionEvent", "InsertionLatencyNs", "MinCellSize",
        "SegmentsPerAttr", "DsgK", "DsgEfConstruction", "DsgEfMax",
        "DsgAlpha", "TargetCellInitialSize",
    )
    with Path(path).open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        if tuple(reader.fieldnames or ()) != fields:
            raise ValueError("promotion microbenchmark schema mismatch")
        rows = list(reader)
    if len(rows) != 600:
        raise ValueError("promotion microbenchmark must contain exactly 600 rows")
    by_repeat: dict[int, list[dict]] = {}
    for row in rows:
        try:
            repetition = int(row["Repetition"])
            event = int(row["EventIndex"])
            before = int(row["CellSizeBefore"])
            after = int(row["CellSizeAfter"])
            latency = int(row["InsertionLatencyNs"])
            valid_config = (
                int(row["MinCellSize"]) == 64
                and int(row["SegmentsPerAttr"]) == 4
                and int(row["DsgK"]) == 16
                and int(row["DsgEfConstruction"]) == 200
                and int(row["DsgEfMax"]) == 500
                and abs(float(row["DsgAlpha"]) - 1.2) < 1e-6
                and int(row["TargetCellInitialSize"]) == 60
            )
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("promotion microbenchmark contains invalid values") from error
        if latency <= 0 or not valid_config:
            raise ValueError("promotion microbenchmark protocol identity mismatch")
        if event != before - 59 or after != before + 1 or not 60 <= before <= 71:
            raise ValueError("promotion microbenchmark event sequence mismatch")
        expected_transition = before == 63
        expected_before = "exact_list" if before < 64 else "dsg"
        expected_after = "exact_list" if after < 64 else "dsg"
        if (
            row["PromotionEvent"] != str(expected_transition).lower()
            or row["RepresentationBefore"] != expected_before
            or row["RepresentationAfter"] != expected_after
        ):
            raise ValueError("promotion microbenchmark transition semantics mismatch")
        by_repeat.setdefault(repetition, []).append(row)
    if set(by_repeat) != set(range(1, 51)) or any(len(group) != 12 for group in by_repeat.values()):
        raise ValueError("promotion microbenchmark repetition grid mismatch")
    labels_by_event = {
        event: {row["Label"] for row in rows if int(row["EventIndex"]) == event}
        for event in range(1, 13)
    }
    if any(len(labels) != 1 for labels in labels_by_event.values()) \
            or len({row["CellId"] for row in rows}) != 1:
        raise ValueError("promotion microbenchmark target identity is not deterministic")
    return {
        "row_count": len(rows), "timed_repetitions": len(by_repeat),
        "promotion_count": sum(row["PromotionEvent"] == "true" for row in rows),
        "threshold": "63_to_64", "sha256": sha256_file(Path(path)),
    }


def validate_repair_lineage_identity(
    old_identity: Mapping, current_identity: Mapping, current_parent_commit: str,
) -> dict[str, dict[str, str]]:
    old_commit = old_identity.get("frozen_commit")
    current_commit = current_identity.get("frozen_commit")
    if (
        not isinstance(old_commit, str) or len(old_commit) != 40
        or current_parent_commit != old_commit
        or not isinstance(current_commit, str) or len(current_commit) != 40
        or current_commit == old_commit
    ):
        raise ValueError("repair lineage is not an immediate child of the failed runner")
    volatile = {"frozen_commit", "git_tool", "implementation_catalog", "implementation_digest"}
    for key in set(old_identity) | set(current_identity):
        if key not in volatile and old_identity.get(key) != current_identity.get(key):
            raise ValueError(f"repair lineage protected input identity changed: {key}")
    old_catalog = old_identity.get("implementation_catalog")
    current_catalog = current_identity.get("implementation_catalog")
    if not isinstance(old_catalog, Mapping) or not isinstance(current_catalog, Mapping) \
            or set(old_catalog) != set(current_catalog):
        raise ValueError("repair lineage implementation catalog shape changed")
    allowed = {
        "scripts/multi_attr/experiments/run_phase8_step4_reviewer_experiments.py",
        "tests/multi_attr/test_phase8_step4_reviewer_experiments.py",
    }
    changed = {
        path: {"old_sha256": str(old_catalog[path]), "new_sha256": str(current_catalog[path])}
        for path in old_catalog if old_catalog[path] != current_catalog[path]
    }
    if set(changed) != allowed:
        disallowed = sorted(set(changed) - allowed)
        missing = sorted(allowed - set(changed))
        raise ValueError(
            "repair lineage has disallowed implementation change or missing fix evidence: "
            f"disallowed={disallowed}, missing={missing}"
        )
    return dict(sorted(changed.items()))


def _tree_inventory(root: Path) -> dict[str, dict[str, object]]:
    """Record immutable evidence identity without following aliases."""
    root = Path(root)
    if not root.is_dir() or root.is_symlink():
        raise ValueError(f"evidence root is unavailable or aliased: {root}")
    inventory: dict[str, dict[str, object]] = {}
    for path in sorted(root.rglob("*"), key=lambda item: item.relative_to(root).as_posix()):
        relative = path.relative_to(root).as_posix()
        if path.is_symlink():
            raise ValueError(f"evidence tree contains an alias: {relative}")
        if path.is_dir():
            continue
        if not path.is_file():
            raise ValueError(f"evidence tree contains a non-file: {relative}")
        metadata = path.stat()
        inventory[relative] = {
            "size": metadata.st_size,
            "mode": format(stat.S_IMODE(metadata.st_mode), "04o"),
            "sha256": sha256_file(path),
        }
    return inventory


def validate_historical_max_batches_failure(attempt: Path) -> dict:
    """Recognize only the observed parse-time `-max_batches 0` failure."""
    attempt = Path(attempt)
    launch = _load_json(attempt / "launch.json")
    command = launch.get("command")
    if not isinstance(command, list) or not all(isinstance(item, str) for item in command):
        raise ValueError("historical sensitivity command is invalid")
    if command.count("-max_batches") != 1:
        raise ValueError("historical sensitivity failure is not the max-batches invocation")
    position = command.index("-max_batches")
    if position + 1 >= len(command) or command[position + 1] != "0":
        raise ValueError("historical sensitivity max-batches value is not zero")
    report = _load_json(attempt / "monitor_report.json")
    if (
        report.get("primary_status") != "FAILED_UNEXPECTED"
        or report.get("chronological_primary_status") != "FAILED_UNEXPECTED"
        or report.get("monitor_exit_code") != 2
        or report.get("child_exit_status") != 1
        or report.get("required_outputs_landed") is not False
        or report.get("process_group_exited") is not True
        or report.get("descendants_exited") is not True
        or report.get("recovery_gate_passed") is not True
        or report.get("signals") != []
        or report.get("cleanup_errors") != []
        or not isinstance(report.get("events"), list)
        or not report["events"]
        or any(event.get("kind") != "child_crash" for event in report["events"])
    ):
        raise ValueError("historical sensitivity monitor evidence is not the parse failure")
    swap = report.get("swap_evidence")
    process_tree = swap.get("process_tree") if isinstance(swap, Mapping) else None
    global_vmstat = swap.get("global_vmstat") if isinstance(swap, Mapping) else None
    if (
        not isinstance(process_tree, Mapping)
        or process_tree.get("maximum_vm_swap_bytes") != 0
        or process_tree.get("last_vm_swap_bytes") != 0
        or not isinstance(global_vmstat, Mapping)
        or global_vmstat.get("pswpin_delta_pages") != 0
        or global_vmstat.get("pswpout_delta_pages") != 0
    ):
        raise ValueError("historical sensitivity parse failure has swap evidence")
    raw = attempt / "payload/raw/checkpoint_metrics.jsonl"
    raw_manifest = Path(str(raw) + ".manifest.json")
    if raw.exists() or raw_manifest.exists() or (attempt / "completion_status.json").exists():
        raise ValueError("historical sensitivity parse failure has result evidence")
    return {
        "actual_max_batches_argument": "0",
        "child_exit_status": 1,
        "monitor_exit_code": 2,
        "maximum_process_tree_rss_bytes": report.get("maximum_process_tree_rss_bytes"),
        "benchmark_body_executed": False,
    }


def _reject_alias_components(path: Path, label: str) -> None:
    absolute = Path(os.path.abspath(path))
    parts = absolute.parts
    current = Path(parts[0])
    for part in parts[1:]:
        current /= part
        if not current.exists():
            break
        if current.is_symlink():
            raise ValueError(f"{label} contains a symlink component: {current}")
        try:
            attributes = current.stat().st_file_attributes
        except AttributeError:
            attributes = 0
        if attributes & 0x400:  # FILE_ATTRIBUTE_REPARSE_POINT
            raise ValueError(f"{label} contains a reparse component: {current}")


def _source_catalog(args: argparse.Namespace) -> dict[str, str]:
    paths = (
        args.repo / "apps/multi_attr/benchmark_cell_dsg_promotion.cc",
        args.repo / "apps/multi_attr/run_online_dynamic_method.cc",
        args.repo / "apps/CMakeLists.txt",
        args.repo / "analysis/phase8/step4_promotion_evidence_audit.md",
        args.repo / "analysis/phase8/aggregate_step4_reviewer_experiments.py",
        args.repo / "analysis/phase8/plot_step4_reviewer_experiments.py",
        args.repo / "scripts/multi_attr/experiments/run_phase8_step4_reviewer_experiments.py",
        args.repo / "scripts/multi_attr/experiments/run_phase8_step4_reviewer_experiments.sh",
        args.repo / "scripts/multi_attr/experiments/monitor_phase8_scalability_process.py",
        args.repo / "tests/multi_attr/test_phase8_step4_reviewer_experiments.py",
        args.repo / "tests/multi_attr/CMakeLists.txt",
    )
    result: dict[str, str] = {}
    for path in paths:
        if not path.is_file() or path.is_symlink():
            raise ValueError(f"Step 4 implementation file is unavailable: {path}")
        result[path.relative_to(args.repo).as_posix()] = sha256_file(path)
    for label, path in (
        ("promotion_executable", args.build_dir / "apps/benchmark_cell_dsg_promotion"),
        ("sensitivity_executable", args.build_dir / "apps/run_online_dynamic_method"),
    ):
        if not path.is_file() or not os.access(path, os.X_OK):
            raise ValueError(f"Step 4 executable is unavailable: {path}")
        result[f"binary:{label}"] = sha256_file(path)
    return dict(sorted(result.items()))


def _digest(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def validate_inputs(args: argparse.Namespace) -> dict:
    _reject_alias_components(args.repo, "repo")
    _reject_alias_components(args.result_root, "result_root")
    _reject_alias_components(args.shared_workload_root, "shared_workload_root")
    _reject_alias_components(args.step2_root, "step2_root")
    _reject_alias_components(args.scale_root, "scale_root")
    result_root = args.result_root.resolve(strict=False)
    designated = (args.repo / "results/phase8-step4-reviewer-experiments-001").resolve(
        strict=False
    )
    if result_root != designated:
        raise ValueError(f"Step 4 result root must be the designated root: {designated}")
    shared_root = args.shared_workload_root.resolve()
    step2_root = args.step2_root.resolve()
    scale_root = args.scale_root.resolve()
    for label, protected in (
        ("immutable shared workload", shared_root),
        ("canonical Step 2 results", step2_root),
        ("canonical scale artifacts", scale_root),
    ):
        if result_root == protected or result_root in protected.parents \
                or protected in result_root.parents:
            raise ValueError(f"result root overlaps {label}")
    step3 = _load_step3(args)
    git_tool = step3.resolve_git_tool(args.repo, args.git_tool)
    observed_commit = step3.git_output(git_tool, "rev-parse", "HEAD")
    if observed_commit != args.frozen_commit:
        raise ValueError("Step 4 frozen commit does not equal HEAD")
    if step3.git_output(git_tool, "status", "--porcelain"):
        raise ValueError("Step 4 runner requires a clean worktree")
    scale = step3.validate_scale_manifest(args.scale_root, 100_000)
    shared = step3.validate_shared_workload(args.shared_workload_root, 100_000)
    step3.validate_scale_shared_identity(scale, shared)
    authenticated = step3.authenticate_step2_uniform(
        args.step2_root, args.step2_catalog_sha256, args.step2_frozen_commit
    )
    rows = authenticated.get("rows")
    if not isinstance(rows, list) or len(rows) != 60:
        raise ValueError("Step 2 authenticated Uniform rows are incomplete")
    if {row.get("AttrsSha256") for row in rows} != {shared["attrs_sha256"]}:
        raise ValueError("Step 2/shared Uniform attribute identity mismatch")
    if {row.get("GroundTruthSha256") for row in rows} != {shared["groundtruth_sha256"]}:
        raise ValueError("Step 2/shared Uniform ground-truth identity mismatch")
    reuse_checks = step3.authenticated_step2_reuse_checks(authenticated)
    reuse_audit = step3.audit_100k_reuse(reuse_checks)
    if reuse_audit.get("pass_count") != 10 or reuse_audit.get("reuse_allowed") is not True:
        raise ValueError("Step 4 canonical Uniform reuse audit is not 10/10")
    implementation = _source_catalog(args)
    return {
        "format_version": 1,
        "frozen_commit": observed_commit,
        "git_tool": git_tool,
        "scale_identity": scale,
        "shared_workload_identity": shared,
        "step2_identity": {
            "catalog_sha256": authenticated["catalog_sha256"],
            "coordinates": [list(item) for item in authenticated["coordinates"]],
            "canonical_source_paths": authenticated["canonical_source_paths"],
            "frozen_commit": args.step2_frozen_commit,
        },
        "reuse_audit": reuse_audit,
        "implementation_catalog": implementation,
        "implementation_digest": _digest(implementation),
        "paths": {
            "repo": str(args.repo.resolve()), "result_root": str(result_root),
            "step2_root": str(step2_root), "shared_workload_root": str(shared_root),
            "scale_root": str(args.scale_root.resolve()),
            "build_dir": str(args.build_dir.resolve()),
        },
    }


def _initial_status_rows() -> list[dict]:
    return [{
        "SegmentsPerAttr": segments, "MinCellSize": minimum, "Seed": seed,
        "Status": "NOT_YET_ATTEMPTED", "Attempted": "false", "AttemptNumber": 0,
        "ResultSource": "", "EvidencePath": "", "BlockedBy": "",
    } for segments, minimum, seed in COORDINATES]


def _read_status(path: Path) -> dict[tuple[int, int, int], dict]:
    with path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        if tuple(reader.fieldnames or ()) != STATUS_FIELDS:
            raise ValueError("Step 4 run_status schema mismatch")
        rows = list(reader)
    result: dict[tuple[int, int, int], dict] = {}
    for row in rows:
        key = (int(row["SegmentsPerAttr"]), int(row["MinCellSize"]), int(row["Seed"]))
        if key in result or key not in COORDINATES:
            raise ValueError("Step 4 status coordinate mismatch")
        result[key] = row
    if set(result) != set(COORDINATES):
        raise ValueError("Step 4 status matrix is not exact")
    return result


def _write_status(root: Path, matrix: Mapping[tuple[int, int, int], Mapping]) -> None:
    _atomic_csv(root / "run_status.csv", STATUS_FIELDS, [matrix[key] for key in COORDINATES])
    progress_fields = ("SegmentsPerAttr", "MinCellSize", "Seed", "ScheduleState")
    _atomic_csv(root / "scheduling_status.csv", progress_fields, [{
        "SegmentsPerAttr": key[0], "MinCellSize": key[1], "Seed": key[2],
        "ScheduleState": "TERMINAL" if matrix[key]["Status"] in TERMINAL else
        "FAILED" if matrix[key]["Status"] in FAILURE else "NOT_YET_ATTEMPTED",
    } for key in COORDINATES])


def preflight(args: argparse.Namespace, dry_run: bool = False) -> None:
    identity = validate_inputs(args)
    root = args.result_root
    if root.exists():
        manifest = _load_json(root / "manifest.json")
        if manifest.get("input_identity") != identity:
            raise ValueError("strict preflight resume identity mismatch")
        cap = _load_json(root / "cap_identity_manifest.json")
        if cap.get("safe_child_rss_cap_bytes") != manifest.get("safe_child_rss_cap_bytes"):
            raise ValueError("strict preflight cap identity mismatch")
        _read_status(root / "run_status.csv")
    else:
        root.parent.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix=f".{root.name}.preflight.", dir=root.parent))
        try:
            memory = _meminfo()
            cap_bytes = safe_child_rss_cap(memory["MemTotal"])
            manifest = {
                "format_version": 1, "phase": "phase8_step4_reviewer_experiments",
                "preflight_status": "SUCCESS", "promotion_decision": PROMOTION_DECISION,
                "sensitivity_expected_runs": 27, "promotion_expected_runs": 1,
                "fixed_budget": {"search_ef": 200, "candidate_pool_size": 100},
                "range_ratio": 0.01, "dataset": "SIFT-100K", "distribution": "Uniform",
                "segments_per_attr": list(SEGMENTS), "min_cell_sizes": list(MIN_CELL_SIZES),
                "seeds": list(SEEDS), "safe_child_rss_cap_bytes": cap_bytes,
                "input_identity": identity,
            }
            atomic_json(staging / "manifest.json", manifest)
            atomic_json(staging / "cap_identity_manifest.json", {
                "format_version": 1, "safe_child_rss_cap_bytes": cap_bytes,
                "mem_total_bytes_at_preflight": memory["MemTotal"],
                "mem_available_bytes_at_preflight": memory["MemAvailable"],
                "read_once_unix_ns": time.time_ns(),
            })
            atomic_json(staging / "scale_100k_reuse_audit.json", identity["reuse_audit"])
            shutil.copy2(
                args.repo / "analysis/phase8/step4_promotion_evidence_audit.md",
                staging / "promotion_evidence_audit.md",
            )
            matrix = {key: row for key, row in zip(COORDINATES, _initial_status_rows())}
            _write_status(staging, matrix)
            _atomic_text(staging / "README.md",
                "# Phase 8 Step 4 reviewer experiments\n\n"
                "Preflight passed. No benchmark child has been launched.\n")
            os.replace(staging, root)
        finally:
            if staging.exists():
                shutil.rmtree(staging)
    if dry_run:
        plan = {
            "format_version": 1, "promotion_decision": PROMOTION_DECISION,
            "benchmark_children_launched": 0,
            "order": ["promotion_microbenchmark", *[
                f"S={s},m={m},seed={seed}" for s, m, seed in COORDINATES
            ]],
            "sensitivity_expected_runs": 27,
            "resource_monitor": "monitor_phase8_scalability_process.py",
            "strict_resume": True,
        }
        atomic_json(root / "dry_run_plan.json", plan)
    print(json.dumps({
        "preflight_status": "SUCCESS", "dry_run": dry_run,
        "children_launched": 0,
        "safe_child_rss_cap_bytes": _load_json(root / "cap_identity_manifest.json")[
            "safe_child_rss_cap_bytes"
        ],
    }, sort_keys=True))


def _validate_preflight(args: argparse.Namespace) -> tuple[dict, dict]:
    if not args.result_root.is_dir():
        raise ValueError("Step 4 result root has not passed preflight")
    manifest = _load_json(args.result_root / "manifest.json")
    identity = validate_inputs(args)
    if manifest.get("input_identity") != identity or manifest.get("preflight_status") != "SUCCESS":
        raise ValueError("Step 4 preflight identity changed")
    cap = _load_json(args.result_root / "cap_identity_manifest.json")
    if cap.get("safe_child_rss_cap_bytes") != manifest.get("safe_child_rss_cap_bytes"):
        raise ValueError("Step 4 cap identity changed")
    return manifest, cap


def _next_attempt(parent: Path) -> tuple[Path, int]:
    parent.mkdir(parents=True, exist_ok=True)
    observed = []
    for child in parent.iterdir():
        if child.is_dir() and child.name.startswith("attempt-"):
            try:
                observed.append(int(child.name.removeprefix("attempt-")))
            except ValueError as error:
                raise ValueError(f"invalid Step 4 attempt directory: {child}") from error
    number = max(observed, default=0) + 1
    path = parent / f"attempt-{number:04d}"
    path.mkdir()
    return path, number


def _run_monitor(
    args: argparse.Namespace, cap: int, attempt: Path, command: Sequence[str],
    required_outputs: Sequence[Path], coordinate: Mapping,
) -> tuple[dict, str]:
    raw_report_path = attempt / "monitor_raw.json"
    report_path = attempt / "monitor_report.json"
    monitor_command = [
        sys.executable,
        str(args.repo / "scripts/multi_attr/experiments/monitor_phase8_scalability_process.py"),
        "--rss-cap-bytes", str(cap), "--report", str(raw_report_path),
        "--vmstat-log", str(attempt / "vmstat.log"),
        "--child-timeout-seconds", str(args.child_timeout_seconds),
    ]
    for output in required_outputs:
        monitor_command.extend(("--required-output", str(output)))
    monitor_command.extend(("--", *command))
    atomic_json(attempt / "launch.json", {"command": list(command), "monitor": monitor_command})
    environment = dict(os.environ)
    environment.update({"OMP_NUM_THREADS": "8", "OMP_DYNAMIC": "FALSE"})
    completed = subprocess.run(monitor_command, cwd=args.repo, env=environment, check=False)
    if not raw_report_path.is_file():
        raise ValueError("resource monitor did not publish a report")
    report = finalize_monitor_report(
        _load_json(raw_report_path), completed.returncode, coordinate, monitor_command
    )
    atomic_json(report_path, report)
    step3 = _load_step3(args)
    status = step3.validate_monitor_report(report, cap)
    if completed.returncode != MONITOR_EXIT_CODES[status]:
        raise ValueError("resource monitor validated status/exit semantics mismatch")
    return report, status


def _copy_payload_and_seal(source: Path, destination: Path, config: Mapping) -> None:
    if destination.exists():
        raise ValueError(f"canonical Step 4 child exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{destination.name}.", dir=destination.parent))
    try:
        for path in source.rglob("*"):
            relative = path.relative_to(source)
            if path.is_symlink():
                raise ValueError("refusing symlink in Step 4 child")
            if path.is_dir():
                (staging / relative).mkdir(parents=True, exist_ok=True)
            elif path.is_file():
                (staging / relative).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, staging / relative)
        atomic_json(staging / "run_config.json", dict(config))
        catalog = checksum_tree(staging)
        atomic_json(staging / "checksums.json", catalog)
        atomic_json(staging / "completion_status.json", {
            "format_version": 1, "completion_status": "SUCCESS",
            "checksum_catalog_sha256": sha256_file(staging / "checksums.json"),
        })
        os.replace(staging, destination)
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def _validate_adopted_promotion(
    args: argparse.Namespace, canonical: Path, cap: int, current_commit: str,
) -> dict:
    if not canonical.is_dir() or canonical.is_symlink():
        raise ValueError("adopted promotion child is unavailable")
    catalog = _load_json(canonical / "checksums.json")
    validate_checksum_tree(canonical, catalog)
    completion = _load_json(canonical / "completion_status.json")
    if completion.get("completion_status") != "SUCCESS" \
            or completion.get("checksum_catalog_sha256") != sha256_file(
                canonical / "checksums.json"
            ):
        raise ValueError("adopted promotion completion evidence mismatch")
    config = _load_json(canonical / "run_config.json")
    if (
        config.get("experiment") != "promotion_microbenchmark"
        or config.get("frozen_commit") != current_commit
        or config.get("benchmark_frozen_commit") != FAILED_RUNNER_COMMIT
        or config.get("adopted_without_benchmark_rerun") is not True
        or config.get("threshold") != "63_to_64"
        or config.get("warmup_repetitions") != 5
        or config.get("timed_repetitions") != 50
    ):
        raise ValueError("adopted promotion configuration identity mismatch")
    evidence = validate_promotion_microbench(canonical / "promotion_microbench.csv")
    step3 = _load_step3(args)
    if step3.validate_monitor_report(
        _load_json(canonical / "monitor_report.json"), cap
    ) != "SUCCESS":
        raise ValueError("adopted promotion monitor evidence mismatch")
    return evidence


def repair_resume(args: argparse.Namespace) -> None:
    """Authenticate the completed pre-fix promotion child without rerunning it."""
    root = args.result_root
    if not root.is_dir() or (root / "completion_status.json").exists():
        raise ValueError("repair-resume requires the incomplete historical result root")
    if (root / "attempts/sensitivity").exists():
        raise ValueError("repair-resume refuses a root with sensitivity attempts")
    matrix = _read_status(root / "run_status.csv")
    if any(row["Status"] != "NOT_YET_ATTEMPTED" for row in matrix.values()):
        raise ValueError("repair-resume requires an untouched sensitivity matrix")
    attempt_parent = root / "attempts/promotion"
    attempts = sorted(path for path in attempt_parent.glob("attempt-*") if path.is_dir())
    if attempts != [attempt_parent / "attempt-0001"]:
        raise ValueError("repair-resume requires exactly the historical promotion attempt-0001")
    attempt = attempts[0]
    original_inventory = _tree_inventory(attempt)
    canonical = root / "child_runs/promotion"
    transition_path = root / "lineage_history" / FAILED_RUNNER_COMMIT / "transition.json"
    manifest_path = root / "manifest.json"
    manifest = _load_json(manifest_path)
    current_identity = validate_inputs(args)
    current_commit = current_identity["frozen_commit"]

    # An interrupted or repeated repair is accepted only after re-authenticating
    # both the immutable attempt and the already-published canonical child.
    if manifest.get("input_identity") == current_identity:
        transition = _load_json(transition_path)
        if transition.get("attempt_inventory") != original_inventory:
            raise ValueError("repair-resume historical attempt identity changed")
        evidence = _validate_adopted_promotion(args, canonical, int(
            manifest["safe_child_rss_cap_bytes"]
        ), current_commit)
        if sha256_file(root / "promotion_microbench.csv") != evidence["sha256"]:
            raise ValueError("repair-resume top promotion output identity changed")
        print(json.dumps({
            "repair_resume": "REUSED", "benchmark_children_launched": 0,
            "promotion_status": "SUCCESS", "frozen_commit": current_commit,
        }, sort_keys=True))
        return

    old_identity = manifest.get("input_identity")
    if not isinstance(old_identity, Mapping) \
            or old_identity.get("frozen_commit") != FAILED_RUNNER_COMMIT:
        raise ValueError("repair-resume source is not the frozen failed-run lineage")
    step3 = _load_step3(args)
    current_parent = step3.git_output(current_identity["git_tool"], "rev-parse", "HEAD^")
    changed_files = validate_repair_lineage_identity(
        old_identity, current_identity, current_parent
    )
    report_path = attempt / "monitor_report.json"
    output_path = attempt / "payload/promotion_microbench.csv"
    launch_path = attempt / "launch.json"
    if not report_path.is_file() or not output_path.is_file() or not launch_path.is_file():
        raise ValueError("repair-resume historical promotion evidence is incomplete")
    raw_report = _load_json(report_path)
    monitor_exit = infer_historical_success_monitor_exit(raw_report)
    launch = _load_json(launch_path)
    monitor_command = launch.get("monitor")
    if not isinstance(monitor_command, list) or not all(
        isinstance(item, str) for item in monitor_command
    ):
        raise ValueError("repair-resume historical monitor command is invalid")
    adapted = finalize_monitor_report(
        raw_report, monitor_exit,
        {"experiment": "promotion", "attempt": 1, "historical_adoption": True},
        monitor_command,
    )
    if step3.validate_monitor_report(
        adapted, int(manifest["safe_child_rss_cap_bytes"])
    ) != "SUCCESS":
        raise ValueError("repair-resume historical monitor report is not SUCCESS")
    promotion_identity = validate_promotion_microbench(output_path)

    if canonical.exists():
        _validate_adopted_promotion(
            args, canonical, int(manifest["safe_child_rss_cap_bytes"]), current_commit
        )
    else:
        staging = Path(tempfile.mkdtemp(prefix=".step4-promotion-adoption.", dir=root))
        try:
            _atomic_copy(output_path, staging / "promotion_microbench.csv")
            _atomic_copy(report_path, staging / "monitor_raw.json")
            _atomic_copy(launch_path, staging / "launch.json")
            atomic_json(staging / "monitor_report.json", adapted)
            _copy_payload_and_seal(staging, canonical, {
                "experiment": "promotion_microbenchmark", "attempt": 1,
                "frozen_commit": current_commit,
                "benchmark_frozen_commit": FAILED_RUNNER_COMMIT,
                "adopted_without_benchmark_rerun": True,
                "adapter_fixed_commit": current_commit,
                "production_promotion_condition": "updated_labels.size() >= min_cell_size",
                "threshold": "63_to_64", "warmup_repetitions": 5,
                "timed_repetitions": 50,
                "historical_attempt": "attempts/promotion/attempt-0001",
                "historical_monitor_report_sha256": sha256_file(report_path),
                "promotion_output_sha256": promotion_identity["sha256"],
            })
        finally:
            if staging.exists():
                shutil.rmtree(staging)
    canonical_identity = _validate_adopted_promotion(
        args, canonical, int(manifest["safe_child_rss_cap_bytes"]), current_commit
    )
    if canonical_identity != promotion_identity:
        raise ValueError("repair-resume canonical promotion output changed during adoption")
    _atomic_copy(canonical / "promotion_microbench.csv", root / "promotion_microbench.csv")
    if _tree_inventory(attempt) != original_inventory:
        raise ValueError("repair-resume modified the historical attempt")

    history = transition_path.parent
    history.mkdir(parents=True, exist_ok=True)
    archived_manifest = history / "manifest.json"
    if archived_manifest.exists():
        if sha256_file(archived_manifest) != sha256_file(manifest_path):
            raise ValueError("repair-resume archived manifest identity mismatch")
    else:
        _atomic_copy(manifest_path, archived_manifest)
    transition = {
        "format_version": 1,
        "transition": "STEP4_MONITOR_EXIT_SEMANTICS_REPAIR",
        "failed_runner_commit": FAILED_RUNNER_COMMIT,
        "fixed_runner_commit": current_commit,
        "old_implementation_digest": old_identity.get("implementation_digest"),
        "new_implementation_digest": current_identity["implementation_digest"],
        "changed_files": changed_files,
        "benchmark_children_launched": 0,
        "historical_attempt": "attempts/promotion/attempt-0001",
        "attempt_inventory": original_inventory,
        "promotion_identity": promotion_identity,
        "monitor_exit_code_inferred": monitor_exit,
        "inference_rule": "clean SUCCESS child_exit=0 and complete recovery/swap evidence",
        "canonical_child": "child_runs/promotion",
    }
    atomic_json(transition_path, transition)
    repaired_manifest = dict(manifest)
    repaired_manifest["input_identity"] = current_identity
    repaired_manifest["repair_lineage"] = {
        "failed_runner_commit": FAILED_RUNNER_COMMIT,
        "fixed_runner_commit": current_commit,
        "transition_path": transition_path.relative_to(root).as_posix(),
        "benchmark_children_launched": 0,
        "promotion_adopted_without_rerun": True,
    }
    atomic_json(manifest_path, repaired_manifest)
    if _tree_inventory(attempt) != original_inventory:
        raise ValueError("repair-resume modified the historical attempt after publication")
    print(json.dumps({
        "repair_resume": "SUCCESS", "benchmark_children_launched": 0,
        "promotion_status": "SUCCESS", "frozen_commit": current_commit,
        "implementation_digest": current_identity["implementation_digest"],
    }, sort_keys=True))


def repair_invocation_resume(args: argparse.Namespace) -> None:
    """Preserve the parse-failed child and prepare an authenticated retry."""
    root = args.result_root
    if not root.is_dir():
        raise ValueError("repair-invocation requires the existing Step 4 result root")
    manifest_path = root / "manifest.json"
    manifest = _load_json(manifest_path)
    current_identity = validate_inputs(args)
    current_commit = current_identity["frozen_commit"]
    cap = int(_load_json(root / "cap_identity_manifest.json")["safe_child_rss_cap_bytes"])
    attempt = root / "attempts/sensitivity/S2_m32/seed_2025/attempt-0001"
    canonical_promotion = root / "child_runs/promotion"
    transition_path = (
        root / "lineage_history" / INVOCATION_FAILED_COMMIT / "transition.json"
    )
    historical_attempt = _tree_inventory(attempt)
    promotion_inventory = _tree_inventory(canonical_promotion)

    # Validate the canonical promotion against its own sealed 095 lineage. The
    # invocation-only repair must never rewrite or rerun this child.
    _validate_adopted_promotion(
        args, canonical_promotion, cap, INVOCATION_FAILED_COMMIT
    )
    if sha256_file(root / "promotion_microbench.csv") != sha256_file(
        canonical_promotion / "promotion_microbench.csv"
    ):
        raise ValueError("promotion top-level and canonical outputs differ")

    if manifest.get("input_identity") == current_identity:
        transition = _load_json(transition_path)
        if transition.get("failed_attempt_inventory") != historical_attempt \
                or transition.get("promotion_canonical_inventory") != promotion_inventory:
            raise ValueError("invocation repair evidence changed after publication")
        matrix = _read_status(root / "run_status.csv")
        if any(row["Status"] != "NOT_YET_ATTEMPTED" for row in matrix.values()):
            raise ValueError("invocation repair status matrix is not retry-ready")
        completion_path = root / "completion_status.json"
        if completion_path.exists():
            archived = transition_path.parent / "completion_status.json"
            if sha256_file(completion_path) != sha256_file(archived):
                raise ValueError("invocation repair completion history mismatch")
            completion_path.unlink()
        audit = audit_sensitivity_commands(args, current_commit)
        print(json.dumps({
            "repair_invocation": "REUSED", "benchmark_children_launched": 0,
            "promotion_status": "SUCCESS", "sensitivity_valid_results": 0,
            "argv_coordinates_audited": len(audit), "frozen_commit": current_commit,
        }, sort_keys=True))
        return

    old_identity = manifest.get("input_identity")
    if not isinstance(old_identity, Mapping) \
            or old_identity.get("frozen_commit") != INVOCATION_FAILED_COMMIT:
        raise ValueError("repair-invocation source is not the failed invocation lineage")
    step3 = _load_step3(args)
    parent = step3.git_output(current_identity["git_tool"], "rev-parse", "HEAD^")
    changed_files = validate_repair_lineage_identity(old_identity, current_identity, parent)
    completion_path = root / "completion_status.json"
    completion = _load_json(completion_path)
    if completion != {
        "completion_status": "BLOCKED", "failed_coordinate": [2, 32, 2025],
        "format_version": 1, "mode": "run", "status": "FAILED_UNEXPECTED",
    }:
        raise ValueError("repair-invocation top completion evidence mismatch")
    matrix = _read_status(root / "run_status.csv")
    failed_key = (2, 32, 2025)
    if (
        matrix[failed_key]["Status"] != "FAILED_UNEXPECTED"
        or matrix[failed_key]["Attempted"] != "true"
        or matrix[failed_key]["AttemptNumber"] != "1"
        or any(matrix[key]["Status"] != "NOT_YET_ATTEMPTED"
               for key in COORDINATES if key != failed_key)
    ):
        raise ValueError("repair-invocation sensitivity status history mismatch")
    attempts = sorted(path for path in (root / "attempts/sensitivity").rglob("attempt-*")
                      if path.is_dir())
    if attempts != [attempt] or (root / "child_runs/sensitivity").exists():
        raise ValueError("repair-invocation found unexpected sensitivity evidence")
    failure_identity = validate_historical_max_batches_failure(attempt)
    if step3.validate_monitor_report(
        _load_json(attempt / "monitor_report.json"), cap
    ) != "FAILED_UNEXPECTED":
        raise ValueError("repair-invocation monitor evidence status mismatch")
    argv_audit = audit_sensitivity_commands(args, current_commit)

    history = transition_path.parent
    history.mkdir(parents=True, exist_ok=True)
    for source, name in (
        (manifest_path, "manifest.json"),
        (completion_path, "completion_status.json"),
        (root / "run_status.csv", "run_status.csv"),
        (root / "scheduling_status.csv", "scheduling_status.csv"),
    ):
        destination = history / name
        if destination.exists():
            if sha256_file(destination) != sha256_file(source):
                raise ValueError(f"repair-invocation archived {name} mismatch")
        else:
            _atomic_copy(source, destination)
    transition = {
        "format_version": 1,
        "transition": "STEP4_SENSITIVITY_MAX_BATCHES_INVOCATION_REPAIR",
        "failed_invocation_commit": INVOCATION_FAILED_COMMIT,
        "fixed_invocation_commit": current_commit,
        "old_implementation_digest": old_identity.get("implementation_digest"),
        "new_implementation_digest": current_identity["implementation_digest"],
        "changed_files": changed_files,
        "benchmark_children_launched": 0,
        "failed_coordinate": [2, 32, 2025],
        "failed_attempt": "attempts/sensitivity/S2_m32/seed_2025/attempt-0001",
        "failed_attempt_inventory": historical_attempt,
        "failure_identity": failure_identity,
        "promotion_canonical": "child_runs/promotion",
        "promotion_canonical_inventory": promotion_inventory,
        "promotion_rerun": False,
        "valid_sensitivity_results": 0,
        "argv_coordinates_audited": len(argv_audit),
        "max_batches_semantics": "argument omitted; executable default runs all 15 batches",
    }
    atomic_json(transition_path, transition)
    matrix[failed_key] = {
        "SegmentsPerAttr": 2, "MinCellSize": 32, "Seed": 2025,
        "Status": "NOT_YET_ATTEMPTED", "Attempted": "false", "AttemptNumber": 0,
        "ResultSource": "", "EvidencePath": "", "BlockedBy": "",
    }
    _write_status(root, matrix)
    repaired_manifest = dict(manifest)
    repaired_manifest["input_identity"] = current_identity
    repaired_manifest["invocation_repair_lineage"] = {
        "failed_invocation_commit": INVOCATION_FAILED_COMMIT,
        "fixed_invocation_commit": current_commit,
        "transition_path": transition_path.relative_to(root).as_posix(),
        "benchmark_children_launched": 0,
        "promotion_canonical_unchanged": True,
        "failed_attempt_preserved": True,
        "retry_attempt_number": 2,
    }
    atomic_json(manifest_path, repaired_manifest)
    completion_path.unlink()
    if _tree_inventory(attempt) != historical_attempt \
            or _tree_inventory(canonical_promotion) != promotion_inventory:
        raise ValueError("invocation repair modified preserved experiment evidence")
    print(json.dumps({
        "repair_invocation": "SUCCESS", "benchmark_children_launched": 0,
        "promotion_status": "SUCCESS", "sensitivity_valid_results": 0,
        "argv_coordinates_audited": len(argv_audit), "frozen_commit": current_commit,
        "implementation_digest": current_identity["implementation_digest"],
    }, sort_keys=True))


def _validate_sensitivity_raw(
    path: Path, coordinate: tuple[int, int, int], commit: str,
) -> dict[str, object]:
    rows = []
    with path.open(encoding="utf-8") as source:
        for line in source:
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError("Step 4 raw JSONL row is not an object")
            rows.append(value)
    segments, minimum, seed = coordinate
    if len(rows) != 48:
        raise ValueError("Step 4 fixed-only raw result must contain exactly 48 rows")
    by_type = {kind: [row for row in rows if row.get("record_type") == kind]
               for kind in ("build", "maintenance", "cell_diagnostics", "query")}
    if len(by_type["build"]) != 1 or len(by_type["maintenance"]) != 15 \
            or len(by_type["cell_diagnostics"]) != 16 or len(by_type["query"]) != 16:
        raise ValueError("Step 4 fixed-only raw record-type grid mismatch")
    for row in rows:
        if row.get("method") != "cell" or int(row.get("repeat_seed", -1)) != seed \
                or row.get("git_commit") != commit:
            raise ValueError("Step 4 fixed-only raw identity mismatch")
    if {int(row["batch_index"]) for row in by_type["maintenance"]} != set(range(1, 16)):
        raise ValueError("Step 4 maintenance grid mismatch")
    for kind in ("cell_diagnostics", "query"):
        if {int(row["batch_index"]) for row in by_type[kind]} != set(range(16)):
            raise ValueError(f"Step 4 {kind} grid mismatch")
    for row in by_type["query"]:
        if float(row.get("range_ratio", -1)) != 0.01 or row.get("budget_mode") != "fixed" \
                or row.get("query_mode") != "current" or row.get("search_ef") != 200 \
                or row.get("candidate_pool_size") != 100 or row.get("query_count") != 1000:
            raise ValueError("Step 4 fixed query protocol mismatch")
    final = next(row for row in by_type["cell_diagnostics"] if row["batch_index"] == 15)
    # Attribute zero is the label. CellPartitionLayout partitions only the two
    # secondary filter dimensions (attributes 1 and 2), so the logical grid is
    # S^(attr_dim-1), not S^attr_dim.
    partitioned_attribute_dimensions = 2
    expected_total_cells = segments ** partitioned_attribute_dimensions
    if final.get("current_size") != 100_000 or final.get("total_cells") != expected_total_cells:
        raise ValueError("Step 4 final diagnostic identity mismatch")
    if any(row.get("total_cells") != expected_total_cells
           for row in by_type["cell_diagnostics"]):
        raise ValueError("Step 4 diagnostic logical-cell grid mismatch")
    if minimum not in MIN_CELL_SIZES:
        raise ValueError("Step 4 minimum cell size is outside the frozen grid")
    return {
        "coordinate": list(coordinate), "record_count": len(rows),
        "attribute_dimensions": 3,
        "partitioned_attribute_dimensions": partitioned_attribute_dimensions,
        "expected_total_cells": expected_total_cells,
        "actual_total_cells": final["total_cells"],
        "final_current_size": final["current_size"],
        "benchmark_frozen_commit": commit,
        "raw_sha256": sha256_file(path),
    }


def _sensitivity_benchmark_commit(
    config: Mapping, manifest: Mapping, coordinate: tuple[int, int, int],
) -> str:
    """Authenticate either a current child or the one diagnostic-only adoption."""
    current_commit = manifest.get("input_identity", {}).get("frozen_commit")
    expected_coordinate = {
        "segments_per_attr": coordinate[0], "min_cell_size": coordinate[1],
        "seed": coordinate[2],
    }
    if (
        config.get("experiment") != "sensitivity"
        or config.get("coordinate") != expected_coordinate
        or config.get("frozen_commit") != current_commit
    ):
        raise ValueError("strict resume child configuration lineage mismatch")
    if config.get("adopted_without_benchmark_rerun") is not True:
        benchmark_commit = config.get("benchmark_frozen_commit", current_commit)
        if benchmark_commit != current_commit:
            raise ValueError("strict resume child configuration lineage mismatch")
        return str(current_commit)
    repair = manifest.get("diagnostic_repair_lineage")
    coordinate_list = list(coordinate)
    if (
        not isinstance(repair, Mapping)
        or repair.get("failed_diagnostic_commit") != DIAGNOSTIC_FAILED_COMMIT
        or repair.get("fixed_diagnostic_commit") != current_commit
        or coordinate_list not in repair.get("adopted_sensitivity_coordinates", [])
        or config.get("benchmark_frozen_commit") != DIAGNOSTIC_FAILED_COMMIT
        or config.get("diagnostic_fixed_commit") != current_commit
    ):
        raise ValueError("strict resume child configuration lineage mismatch")
    return DIAGNOSTIC_FAILED_COMMIT


def _sensitivity_command(
    args: argparse.Namespace, attempt: Path, coordinate: tuple[int, int, int], commit: str,
) -> tuple[list[str], Path, Path]:
    segments, minimum, seed = coordinate
    raw = attempt / "payload" / "raw" / "checkpoint_metrics.jsonl"
    raw.parent.mkdir(parents=True)
    matched = attempt / "payload" / "fixed_only_params.csv"
    _atomic_text(matched, "method,range_ratio,search_ef,candidate_pool_size,target_reached\n")
    scale = args.scale_root / "100k"
    command = [
        str(args.build_dir / "apps/run_online_dynamic_method"),
        "-method", "cell", "-dataset", "sift100k", "-N", "100000",
        "-dataset_path", str(scale / "data.bin"), "-query_path", str(args.scale_root / "query.bin"),
        "-attrs_path", str(scale / "attributes.bin"), "-attr_dim", "3",
        "-initial_labels_path", str(scale / "initial_labels.bin"),
        "-remaining_labels_path", str(scale / "remaining_labels.bin"),
        "-split_sidecar_path", str(scale / "dynamic_split.txt"),
        "-workload_dir", str(args.shared_workload_root), "-matched_params_path", str(matched),
        "-output_jsonl", str(raw), "-query_num", "1200", "-test_query_count", "1000",
        "-validation_query_count", "200", "-query_k", "10", "-seed", str(seed),
        "-initial_size", "25000", "-batch_size", "5000",
        "-repeat", str(SEEDS.index(seed) + 1), "-repeat_seed", str(seed),
        "-git_commit", commit, "-fixed_search_ef", "200",
        "-fixed_candidate_pool_size", "100", "-warmup_query_count", "50",
        "-segments_per_attr", str(segments), "-min_cell_size", str(minimum),
        "-dsg_k", "16", "-dsg_ef_construction", "200", "-dsg_ef_max", "500",
        "-dsg_alpha", "1.2", "-hnsw_M", "16", "-hnsw_ef_construction", "200",
        "-winfilter_min_node_size", "64",
        "-range_ratio_filter", "0.01", "-fixed_only", "1",
    ]
    return command, raw, Path(str(raw) + ".manifest.json")


def audit_sensitivity_commands(args: argparse.Namespace, commit: str) -> list[dict]:
    """Construct and validate all 27 commands without launching an executable."""
    expected_common = {
        "-method": "cell", "-dataset": "sift100k", "-N": "100000",
        "-query_num": "1200", "-test_query_count": "1000",
        "-validation_query_count": "200", "-query_k": "10",
        "-initial_size": "25000", "-batch_size": "5000",
        "-git_commit": commit, "-fixed_search_ef": "200",
        "-fixed_candidate_pool_size": "100", "-warmup_query_count": "50",
        "-range_ratio_filter": "0.01", "-fixed_only": "1",
    }
    expected_paths = {
        "-dataset_path": str(args.scale_root / "100k/data.bin"),
        "-query_path": str(args.scale_root / "query.bin"),
        "-attrs_path": str(args.scale_root / "100k/attributes.bin"),
        "-initial_labels_path": str(args.scale_root / "100k/initial_labels.bin"),
        "-remaining_labels_path": str(args.scale_root / "100k/remaining_labels.bin"),
        "-split_sidecar_path": str(args.scale_root / "100k/dynamic_split.txt"),
        "-workload_dir": str(args.shared_workload_root),
    }
    audit: list[dict] = []
    with tempfile.TemporaryDirectory(prefix="phase8-step4-argv-audit-") as temporary:
        temporary_root = Path(temporary)
        for coordinate in COORDINATES:
            segments, minimum, seed = coordinate
            command, _, _ = _sensitivity_command(
                args, temporary_root / f"S{segments}_m{minimum}_seed{seed}",
                coordinate, commit,
            )
            if len(command) % 2 != 1:
                raise ValueError("sensitivity command is not flag/value paired")
            flags = command[1::2]
            if len(flags) != len(set(flags)):
                raise ValueError("sensitivity command has duplicate flags")
            values = dict(zip(flags, command[2::2]))
            if "-max_batches" in values:
                raise ValueError("full sensitivity schedule must omit -max_batches")
            for flag, expected in {**expected_common, **expected_paths}.items():
                if values.get(flag) != expected:
                    raise ValueError(f"sensitivity command mismatch for {flag}: {coordinate}")
            expected_coordinate = {
                "-segments_per_attr": str(segments), "-min_cell_size": str(minimum),
                "-seed": str(seed), "-repeat_seed": str(seed),
                "-repeat": str(SEEDS.index(seed) + 1),
            }
            if any(values.get(flag) != expected for flag, expected in expected_coordinate.items()):
                raise ValueError(f"sensitivity coordinate mismatch: {coordinate}")
            audit.append({
                "segments_per_attr": segments, "min_cell_size": minimum, "seed": seed,
                "effective_batch_count": 15, "max_batches_argument": "OMITTED",
                "fixed_search_ef": 200, "fixed_candidate_pool_size": 100,
                "range_ratio": "0.01", "fixed_only": True,
                "dataset_path": values["-dataset_path"],
                "workload_dir": values["-workload_dir"],
            })
    if len(audit) != 27:
        raise ValueError("sensitivity argv audit did not cover all 27 coordinates")
    return audit


def _promotion_config_matches_lineage(config: Mapping, manifest: Mapping) -> bool:
    current_commit = manifest.get("input_identity", {}).get("frozen_commit")
    if config.get("frozen_commit") == current_commit:
        return True
    comparison_commit = current_commit
    diagnostic_repair = manifest.get("diagnostic_repair_lineage")
    if isinstance(diagnostic_repair, Mapping):
        if not (
            diagnostic_repair.get("failed_diagnostic_commit") == DIAGNOSTIC_FAILED_COMMIT
            and diagnostic_repair.get("fixed_diagnostic_commit") == current_commit
            and diagnostic_repair.get("promotion_canonical_unchanged") is True
        ):
            return False
        comparison_commit = DIAGNOSTIC_FAILED_COMMIT
    repair = manifest.get("invocation_repair_lineage")
    return bool(
        isinstance(repair, Mapping)
        and repair.get("failed_invocation_commit") == config.get("frozen_commit")
        and repair.get("fixed_invocation_commit") == comparison_commit
        and repair.get("promotion_canonical_unchanged") is True
        and config.get("frozen_commit") == INVOCATION_FAILED_COMMIT
        and config.get("benchmark_frozen_commit") == FAILED_RUNNER_COMMIT
        and config.get("adopted_without_benchmark_rerun") is True
    )


def _validate_completed_sensitivity_attempt(
    args: argparse.Namespace, attempt: Path, manifest: Mapping, cap: int,
    coordinate: tuple[int, int, int], benchmark_commit: str,
) -> dict[str, object]:
    """Authenticate a fully completed child whose diagnostic post-process failed."""
    raw = attempt / "payload/raw/checkpoint_metrics.jsonl"
    raw_manifest_path = Path(str(raw) + ".manifest.json")
    report_path = attempt / "monitor_report.json"
    launch_path = attempt / "launch.json"
    required = (raw, raw_manifest_path, report_path, attempt / "monitor_raw.json",
                attempt / "vmstat.log", launch_path)
    if any(not path.is_file() or path.is_symlink() for path in required):
        raise ValueError("diagnostic-repair sensitivity attempt is incomplete")
    if (attempt / "completion_status.json").exists():
        raise ValueError("diagnostic-repair attempt unexpectedly has an orchestrator seal")

    launch = _load_json(launch_path)
    command = launch.get("command")
    if not isinstance(command, list) or not command or not all(
        isinstance(value, str) for value in command
    ) or len(command) % 2 != 1:
        raise ValueError("diagnostic-repair sensitivity command is malformed")
    flags = command[1::2]
    if len(flags) != len(set(flags)):
        raise ValueError("diagnostic-repair sensitivity command has duplicate flags")
    values = dict(zip(flags, command[2::2]))
    segments, minimum, seed = coordinate
    expected = {
        "-method": "cell", "-dataset": "sift100k", "-N": "100000",
        "-attr_dim": "3", "-query_num": "1200", "-test_query_count": "1000",
        "-validation_query_count": "200", "-query_k": "10", "-seed": str(seed),
        "-initial_size": "25000", "-batch_size": "5000", "-repeat": "1",
        "-repeat_seed": str(seed), "-git_commit": benchmark_commit,
        "-fixed_search_ef": "200", "-fixed_candidate_pool_size": "100",
        "-warmup_query_count": "50", "-segments_per_attr": str(segments),
        "-min_cell_size": str(minimum), "-range_ratio_filter": "0.01",
        "-fixed_only": "1",
    }
    if "-max_batches" in values or any(values.get(key) != value for key, value in expected.items()):
        raise ValueError("diagnostic-repair sensitivity command protocol mismatch")
    expected_paths = {
        "-dataset_path": args.scale_root / "100k/data.bin",
        "-query_path": args.scale_root / "query.bin",
        "-attrs_path": args.scale_root / "100k/attributes.bin",
        "-initial_labels_path": args.scale_root / "100k/initial_labels.bin",
        "-remaining_labels_path": args.scale_root / "100k/remaining_labels.bin",
        "-split_sidecar_path": args.scale_root / "100k/dynamic_split.txt",
        "-workload_dir": args.shared_workload_root,
        "-matched_params_path": attempt / "payload/fixed_only_params.csv",
        "-output_jsonl": raw,
    }
    for flag, expected_path in expected_paths.items():
        actual = Path(values.get(flag, ""))
        if actual.resolve() != Path(expected_path).resolve():
            raise ValueError(f"diagnostic-repair sensitivity path mismatch: {flag}")

    raw_manifest = _load_json(raw_manifest_path)
    shared = manifest.get("input_identity", {}).get("shared_workload_identity")
    if not isinstance(shared, Mapping):
        raise ValueError("diagnostic-repair shared workload identity is absent")
    manifest_expected = {
        "method": "cell", "repeat": 1, "repeat_seed": seed,
        "git_commit": benchmark_commit,
        "dataset_sha256": shared.get("dataset_sha256"),
        "query_sha256": shared.get("query_sha256"),
        "attrs_sha256": shared.get("attrs_sha256"),
        "initial_sha256": shared.get("initial_sha256"),
        "remaining_sha256": shared.get("remaining_sha256"),
        "groundtruth_sha256": shared.get("groundtruth_sha256"),
    }
    if any(raw_manifest.get(key) != value for key, value in manifest_expected.items()) \
            or raw_manifest.get("output_sha256") != sha256_file(raw):
        raise ValueError("diagnostic-repair raw output manifest identity mismatch")
    diagnostic = _validate_sensitivity_raw(raw, coordinate, benchmark_commit)
    step3 = _load_step3(args)
    report = _load_json(report_path)
    if step3.validate_monitor_report(report, cap) != "SUCCESS" \
            or report.get("monitor_exit_code") != 0 \
            or report.get("child_exit_status") != 0:
        raise ValueError("diagnostic-repair monitor/child evidence is not SUCCESS")
    return {
        "coordinate": list(coordinate), "benchmark_status": "SUCCESS",
        "benchmark_frozen_commit": benchmark_commit,
        "raw_manifest_sha256": sha256_file(raw_manifest_path),
        "raw_output_sha256": sha256_file(raw),
        "monitor_report_sha256": sha256_file(report_path),
        "monitor_raw_sha256": sha256_file(attempt / "monitor_raw.json"),
        "diagnostic_identity": diagnostic,
    }


def _run_promotion(args: argparse.Namespace, cap: int, manifest: Mapping) -> None:
    canonical = args.result_root / "child_runs" / "promotion"
    if canonical.is_dir():
        validate_checksum_tree(canonical, _load_json(canonical / "checksums.json"))
        if _load_json(canonical / "completion_status.json").get("completion_status") != "SUCCESS":
            raise ValueError("canonical promotion child is not successful")
        config = _load_json(canonical / "run_config.json")
        if (
            config.get("experiment") != "promotion_microbenchmark"
            or not _promotion_config_matches_lineage(config, manifest)
            or config.get("threshold") != "63_to_64"
        ):
            raise ValueError("canonical promotion configuration identity mismatch")
        validate_promotion_microbench(canonical / "promotion_microbench.csv")
        step3 = _load_step3(args)
        if step3.validate_monitor_report(
            _load_json(canonical / "monitor_report.json"), cap
        ) != "SUCCESS":
            raise ValueError("canonical promotion monitor evidence mismatch")
        return
    attempt, number = _next_attempt(args.result_root / "attempts" / "promotion")
    payload = attempt / "payload"
    payload.mkdir()
    output = payload / "promotion_microbench.csv"
    scale = args.scale_root / "100k"
    command = [
        str(args.build_dir / "apps/benchmark_cell_dsg_promotion"),
        "--dataset", "sift100k", "--data", str(scale / "data.bin"),
        "--attrs", str(scale / "attributes.bin"), "--point-count", "100000",
        "--output-csv", str(output), "--scratch-root", str(attempt / "promotion_scratch"),
        "--segments-per-attr", "4", "--min-cell-size", "64", "--dsg-k", "16",
        "--dsg-ef-construction", "200", "--dsg-ef-max", "500", "--dsg-alpha", "1.2",
        "--seed", "2025", "--warmup-repetitions", "5", "--timed-repetitions", "50",
    ]
    report, status = _run_monitor(
        args, cap, attempt, command, (output,), {"experiment": "promotion", "attempt": number}
    )
    if status != "SUCCESS":
        raise ValueError(f"promotion microbenchmark terminal status: {status}")
    validate_promotion_microbench(output)
    shutil.copy2(attempt / "monitor_report.json", payload / "monitor_report.json")
    _copy_payload_and_seal(payload, canonical, {
        "experiment": "promotion_microbenchmark", "attempt": number,
        "frozen_commit": manifest["input_identity"]["frozen_commit"],
        "production_promotion_condition": "updated_labels.size() >= min_cell_size",
        "threshold": "63_to_64", "warmup_repetitions": 5, "timed_repetitions": 50,
    })
    _atomic_copy(
        canonical / "promotion_microbench.csv", args.result_root / "promotion_microbench.csv"
    )


def _run_coordinate(
    args: argparse.Namespace, cap: int, manifest: Mapping,
    matrix: dict[tuple[int, int, int], dict], coordinate: tuple[int, int, int],
) -> str:
    segments, minimum, seed = coordinate
    canonical = args.result_root / "child_runs" / "sensitivity" / f"S{segments}_m{minimum}" / f"seed_{seed}"
    if matrix[coordinate]["Status"] == "SUCCESS":
        validate_checksum_tree(canonical, _load_json(canonical / "checksums.json"))
        if _load_json(canonical / "completion_status.json").get("completion_status") != "SUCCESS":
            raise ValueError("strict resume child completion mismatch")
        config = _load_json(canonical / "run_config.json")
        benchmark_commit = _sensitivity_benchmark_commit(config, manifest, coordinate)
        _validate_sensitivity_raw(
            canonical / "raw/checkpoint_metrics.jsonl", coordinate, benchmark_commit,
        )
        step3 = _load_step3(args)
        if step3.validate_monitor_report(
            _load_json(canonical / "monitor_report.json"), cap
        ) != "SUCCESS":
            raise ValueError("strict resume child monitor mismatch")
        return "SUCCESS"
    if matrix[coordinate]["Status"] == "RESOURCE_LIMIT_RSS":
        evidence = _relative_or_absolute(args.result_root, matrix[coordinate]["EvidencePath"])
        step3 = _load_step3(args)
        if step3.validate_monitor_report(_load_json(evidence), cap) != "RESOURCE_LIMIT_RSS":
            raise ValueError("strict resume resource evidence mismatch")
        return "RESOURCE_LIMIT_RSS"
    attempt, number = _next_attempt(
        args.result_root / "attempts" / "sensitivity" / f"S{segments}_m{minimum}" / f"seed_{seed}"
    )
    command, raw, raw_manifest = _sensitivity_command(
        args, attempt, coordinate, manifest["input_identity"]["frozen_commit"]
    )
    report, status = _run_monitor(
        args, cap, attempt, command, (raw, raw_manifest),
        {"experiment": "sensitivity", "segments_per_attr": segments,
         "min_cell_size": minimum, "seed": seed, "attempt": number},
    )
    evidence = str((attempt / "monitor_report.json").relative_to(args.result_root).as_posix())
    matrix[coordinate].update({
        "Status": status, "Attempted": "true", "AttemptNumber": number,
        "ResultSource": "step4_child", "EvidencePath": evidence, "BlockedBy": "",
    })
    if status == "SUCCESS":
        _validate_sensitivity_raw(raw, coordinate, manifest["input_identity"]["frozen_commit"])
        child_payload = attempt / "canonical_payload"
        (child_payload / "raw").mkdir(parents=True)
        shutil.copy2(raw, child_payload / "raw" / "checkpoint_metrics.jsonl")
        shutil.copy2(raw_manifest, child_payload / "raw" / "checkpoint_metrics.jsonl.manifest.json")
        shutil.copy2(attempt / "monitor_report.json", child_payload / "monitor_report.json")
        _copy_payload_and_seal(child_payload, canonical, {
            "experiment": "sensitivity", "coordinate": {
                "segments_per_attr": segments, "min_cell_size": minimum, "seed": seed,
            },
            "attempt": number, "frozen_commit": manifest["input_identity"]["frozen_commit"],
            "fixed_search_ef": 200, "fixed_candidate_pool_size": 100,
            "range_ratio": 0.01, "workload_identity": manifest["input_identity"][
                "shared_workload_identity"
            ],
        })
        matrix[coordinate]["EvidencePath"] = str(
            (canonical / "monitor_report.json").relative_to(args.result_root).as_posix()
        )
    _write_status(args.result_root, matrix)
    return status


def _validate_canonical_sensitivity(
    args: argparse.Namespace, canonical: Path, manifest: Mapping, cap: int,
    coordinate: tuple[int, int, int],
) -> dict[str, object]:
    validate_checksum_tree(canonical, _load_json(canonical / "checksums.json"))
    completion = _load_json(canonical / "completion_status.json")
    if completion.get("completion_status") != "SUCCESS" or completion.get(
        "checksum_catalog_sha256"
    ) != sha256_file(canonical / "checksums.json"):
        raise ValueError("canonical sensitivity completion identity mismatch")
    config = _load_json(canonical / "run_config.json")
    benchmark_commit = _sensitivity_benchmark_commit(config, manifest, coordinate)
    diagnostic = _validate_sensitivity_raw(
        canonical / "raw/checkpoint_metrics.jsonl", coordinate, benchmark_commit
    )
    step3 = _load_step3(args)
    if step3.validate_monitor_report(
        _load_json(canonical / "monitor_report.json"), cap
    ) != "SUCCESS":
        raise ValueError("canonical sensitivity monitor identity mismatch")
    return diagnostic


def repair_diagnostic_resume(args: argparse.Namespace) -> None:
    """Adopt the completed 0308 child after correcting only its diagnostic semantics."""
    root = args.result_root
    manifest_path = root / "manifest.json"
    if not root.is_dir() or not manifest_path.is_file():
        raise ValueError("repair-diagnostic requires the existing Step 4 result root")
    if (root / "completion_status.json").exists():
        raise ValueError("repair-diagnostic refuses a top-level completion marker")
    manifest = _load_json(manifest_path)
    current_identity = validate_inputs(args)
    current_commit = current_identity["frozen_commit"]
    cap = int(_load_json(root / "cap_identity_manifest.json")["safe_child_rss_cap_bytes"])
    coordinate = (2, 32, 2025)
    attempt_parent = root / "attempts/sensitivity/S2_m32/seed_2025"
    parse_attempt = attempt_parent / "attempt-0001"
    completed_attempt = attempt_parent / "attempt-0002"
    canonical = root / "child_runs/sensitivity/S2_m32/seed_2025"
    promotion = root / "child_runs/promotion"
    transition_path = root / "lineage_history" / DIAGNOSTIC_FAILED_COMMIT / "transition.json"
    parse_inventory = _tree_inventory(parse_attempt)
    completed_inventory = _tree_inventory(completed_attempt)
    promotion_inventory = _tree_inventory(promotion)
    all_attempts = sorted(
        path for path in (root / "attempts/sensitivity").rglob("attempt-*") if path.is_dir()
    )
    if all_attempts != [parse_attempt, completed_attempt]:
        raise ValueError("repair-diagnostic found unexpected sensitivity attempts")
    validate_historical_max_batches_failure(parse_attempt)

    # Idempotent zero-child certification of an already-published repair.
    if manifest.get("input_identity") == current_identity:
        transition = _load_json(transition_path)
        if (
            transition.get("parse_failed_attempt_inventory") != parse_inventory
            or transition.get("completed_attempt_inventory") != completed_inventory
            or transition.get("promotion_canonical_inventory") != promotion_inventory
        ):
            raise ValueError("diagnostic-repair preserved evidence changed")
        matrix = _read_status(root / "run_status.csv")
        if matrix[coordinate]["Status"] != "SUCCESS" or any(
            matrix[key]["Status"] != "NOT_YET_ATTEMPTED"
            for key in COORDINATES if key != coordinate
        ):
            raise ValueError("diagnostic-repair status matrix is not resume-ready")
        _run_promotion(args, cap, manifest)
        diagnostic = _validate_canonical_sensitivity(
            args, canonical, manifest, cap, coordinate
        )
        print(json.dumps({
            "repair_diagnostic": "REUSED", "benchmark_children_launched": 0,
            "promotion_status": "SUCCESS", "sensitivity_success_count": 1,
            "sensitivity_not_yet_attempted_count": 26,
            "adopted_coordinate": list(coordinate),
            "diagnostic_identity": diagnostic,
            "frozen_commit": current_commit,
        }, sort_keys=True))
        return

    old_identity = manifest.get("input_identity")
    if not isinstance(old_identity, Mapping) or old_identity.get(
        "frozen_commit"
    ) != DIAGNOSTIC_FAILED_COMMIT:
        raise ValueError("repair-diagnostic source is not the failed diagnostic lineage")
    invocation = manifest.get("invocation_repair_lineage")
    if not isinstance(invocation, Mapping) or invocation.get(
        "failed_invocation_commit"
    ) != INVOCATION_FAILED_COMMIT or invocation.get(
        "fixed_invocation_commit"
    ) != DIAGNOSTIC_FAILED_COMMIT or invocation.get(
        "promotion_canonical_unchanged"
    ) is not True:
        raise ValueError("repair-diagnostic invocation lineage is incomplete")
    step3 = _load_step3(args)
    parent = step3.git_output(current_identity["git_tool"], "rev-parse", "HEAD^")
    changed_files = validate_repair_lineage_identity(old_identity, current_identity, parent)
    matrix = _read_status(root / "run_status.csv")
    if any(matrix[key]["Status"] != "NOT_YET_ATTEMPTED" for key in COORDINATES):
        raise ValueError("repair-diagnostic source status matrix is not the observed failure")
    if (root / "child_runs/sensitivity").exists():
        raise ValueError("repair-diagnostic refuses pre-existing canonical sensitivity output")

    completed_identity = _validate_completed_sensitivity_attempt(
        args, completed_attempt, manifest, cap, coordinate, DIAGNOSTIC_FAILED_COMMIT
    )
    repaired_manifest = dict(manifest)
    repaired_manifest["input_identity"] = current_identity
    repaired_manifest["diagnostic_repair_lineage"] = {
        "failed_diagnostic_commit": DIAGNOSTIC_FAILED_COMMIT,
        "fixed_diagnostic_commit": current_commit,
        "transition_path": transition_path.relative_to(root).as_posix(),
        "benchmark_children_launched": 0,
        "promotion_canonical_unchanged": True,
        "adopted_sensitivity_coordinates": [list(coordinate)],
        "completed_attempt_preserved": True,
        "next_coordinate": [2, 32, 2026],
    }
    _run_promotion(args, cap, repaired_manifest)

    history = transition_path.parent
    history.mkdir(parents=True, exist_ok=True)
    for source, name in (
        (manifest_path, "manifest.json"),
        (root / "run_status.csv", "run_status.csv"),
        (root / "scheduling_status.csv", "scheduling_status.csv"),
    ):
        destination = history / name
        if destination.exists():
            if sha256_file(destination) != sha256_file(source):
                raise ValueError(f"repair-diagnostic archived {name} mismatch")
        else:
            _atomic_copy(source, destination)

    child_payload = Path(tempfile.mkdtemp(prefix=".step4-diagnostic-adoption.", dir=root))
    try:
        (child_payload / "raw").mkdir()
        _atomic_copy(
            completed_attempt / "payload/raw/checkpoint_metrics.jsonl",
            child_payload / "raw/checkpoint_metrics.jsonl",
        )
        _atomic_copy(
            completed_attempt / "payload/raw/checkpoint_metrics.jsonl.manifest.json",
            child_payload / "raw/checkpoint_metrics.jsonl.manifest.json",
        )
        _atomic_copy(completed_attempt / "monitor_report.json", child_payload / "monitor_report.json")
        _copy_payload_and_seal(child_payload, canonical, {
            "experiment": "sensitivity",
            "coordinate": {
                "segments_per_attr": 2, "min_cell_size": 32, "seed": 2025,
            },
            "attempt": 2, "frozen_commit": current_commit,
            "benchmark_frozen_commit": DIAGNOSTIC_FAILED_COMMIT,
            "adopted_without_benchmark_rerun": True,
            "diagnostic_failed_commit": DIAGNOSTIC_FAILED_COMMIT,
            "diagnostic_fixed_commit": current_commit,
            "historical_attempt": (
                "attempts/sensitivity/S2_m32/seed_2025/attempt-0002"
            ),
            "historical_attempt_inventory_digest": _digest(completed_inventory),
            "fixed_search_ef": 200, "fixed_candidate_pool_size": 100,
            "range_ratio": 0.01,
            "workload_identity": manifest["input_identity"]["shared_workload_identity"],
            "diagnostic_identity": completed_identity["diagnostic_identity"],
        })
    finally:
        if child_payload.exists():
            shutil.rmtree(child_payload)
    canonical_identity = _validate_canonical_sensitivity(
        args, canonical, repaired_manifest, cap, coordinate
    )
    if canonical_identity != completed_identity["diagnostic_identity"]:
        raise ValueError("diagnostic-repair canonical result changed during adoption")
    if _tree_inventory(completed_attempt) != completed_inventory \
            or _tree_inventory(parse_attempt) != parse_inventory \
            or _tree_inventory(promotion) != promotion_inventory:
        raise ValueError("diagnostic-repair modified preserved experiment evidence")

    transition = {
        "format_version": 1,
        "transition": "STEP4_FINAL_DIAGNOSTIC_IDENTITY_REPAIR",
        "failed_diagnostic_commit": DIAGNOSTIC_FAILED_COMMIT,
        "fixed_diagnostic_commit": current_commit,
        "old_implementation_digest": old_identity.get("implementation_digest"),
        "new_implementation_digest": current_identity["implementation_digest"],
        "changed_files": changed_files,
        "benchmark_children_launched": 0,
        "classification": "FINAL_DIAGNOSTIC_ONLY_BUG",
        "mismatch": {
            "artifact": (
                "attempts/sensitivity/S2_m32/seed_2025/attempt-0002/"
                "payload/raw/checkpoint_metrics.jsonl"
            ),
            "field": "final cell_diagnostics.total_cells",
            "runner_expected_before_fix": 8,
            "actual": 4,
            "correct_expected": 4,
            "reason": "attr0 is label; only attr1 and attr2 are partitioned",
        },
        "parse_failed_attempt": (
            "attempts/sensitivity/S2_m32/seed_2025/attempt-0001"
        ),
        "parse_failed_attempt_inventory": parse_inventory,
        "completed_attempt": (
            "attempts/sensitivity/S2_m32/seed_2025/attempt-0002"
        ),
        "completed_attempt_inventory": completed_inventory,
        "completed_attempt_identity": completed_identity,
        "canonical_child": "child_runs/sensitivity/S2_m32/seed_2025",
        "promotion_canonical_inventory": promotion_inventory,
        "promotion_rerun": False,
        "sensitivity_rerun": False,
        "stale_dry_run_plan_used_for_final_identity": False,
    }
    atomic_json(transition_path, transition)
    matrix[coordinate] = {
        "SegmentsPerAttr": 2, "MinCellSize": 32, "Seed": 2025,
        "Status": "SUCCESS", "Attempted": "true", "AttemptNumber": 2,
        "ResultSource": "step4_child_adopted_after_diagnostic_fix",
        "EvidencePath": "child_runs/sensitivity/S2_m32/seed_2025/monitor_report.json",
        "BlockedBy": "",
    }
    _write_status(root, matrix)
    atomic_json(manifest_path, repaired_manifest)
    if _tree_inventory(completed_attempt) != completed_inventory \
            or _tree_inventory(parse_attempt) != parse_inventory \
            or _tree_inventory(promotion) != promotion_inventory:
        raise ValueError("diagnostic-repair changed history during publication")
    print(json.dumps({
        "repair_diagnostic": "SUCCESS", "benchmark_children_launched": 0,
        "promotion_status": "SUCCESS", "sensitivity_success_count": 1,
        "sensitivity_not_yet_attempted_count": 26,
        "adopted_coordinate": list(coordinate),
        "frozen_commit": current_commit,
        "implementation_digest": current_identity["implementation_digest"],
    }, sort_keys=True))


def _top_catalog(root: Path) -> dict[str, dict[str, object]]:
    include = (
        "README.md", "manifest.json", "cap_identity_manifest.json",
        "scale_100k_reuse_audit.json", "promotion_evidence_audit.md",
        "promotion_microbench.csv", "promotion_summary.csv", "run_status.csv",
        "scheduling_status.csv", "sensitivity_results.csv", "sensitivity_summary.csv",
    )
    paths = [root / name for name in include]
    paths.extend(sorted((root / "plots").glob("*.svg")))
    paths.extend(sorted((root / "child_runs").rglob("*")))
    catalog = {}
    for path in paths:
        if path.is_file() and path.name != "checksums.json":
            relative = path.relative_to(root).as_posix()
            catalog[relative] = {"size": path.stat().st_size, "sha256": sha256_file(path)}
    return dict(sorted(catalog.items()))


def run(args: argparse.Namespace) -> None:
    manifest, cap_identity = _validate_preflight(args)
    completion_path = args.result_root / "completion_status.json"
    if completion_path.is_file():
        if _load_json(completion_path).get("completion_status") == "SUCCESS":
            certify(args, validate_sources=True)
            print("Step 4 already complete; strict resume launched zero children")
            return
        raise ValueError("non-success Step 4 completion marker requires investigation")
    cap = int(cap_identity["safe_child_rss_cap_bytes"])
    matrix = _read_status(args.result_root / "run_status.csv")
    _run_promotion(args, cap, manifest)
    for coordinate in COORDINATES:
        # Validate the immutable shared input before every child. Step 2 authentication
        # remains a startup gate; the full shared payload is the per-child gate.
        step3 = _load_step3(args)
        shared = step3.validate_shared_workload(args.shared_workload_root, 100_000)
        if shared != manifest["input_identity"]["shared_workload_identity"]:
            raise ValueError("immutable shared workload changed before child launch")
        status = _run_coordinate(args, cap, manifest, matrix, coordinate)
        shared_after = step3.validate_shared_workload(args.shared_workload_root, 100_000)
        if shared_after != shared:
            raise ValueError("immutable shared workload changed during child execution")
        if status in FAILURE:
            atomic_json(args.result_root / "completion_status.json", {
                "format_version": 1, "completion_status": "BLOCKED", "mode": "run",
                "failed_coordinate": coordinate, "status": status,
            })
            raise ValueError(f"Step 4 stopped after {status}: {coordinate}")
    if any(matrix[key]["Status"] not in TERMINAL for key in COORDINATES):
        raise ValueError("Step 4 did not reach a complete terminal matrix")
    aggregator = args.repo / "analysis/phase8/aggregate_step4_reviewer_experiments.py"
    plotter = args.repo / "analysis/phase8/plot_step4_reviewer_experiments.py"
    for command in (
        [sys.executable, str(aggregator), "--result-root", str(args.result_root),
         "--runner", str(args.repo / "scripts/multi_attr/experiments/run_phase8_scalability_formal.py")],
        [sys.executable, str(plotter), "--result-root", str(args.result_root)],
    ):
        completed = subprocess.run(command, cwd=args.repo, check=False)
        if completed.returncode:
            raise ValueError(f"Step 4 analysis pipeline failed: {command[1]}")
    _atomic_text(args.result_root / "README.md",
        "# Phase 8 Step 4 reviewer experiments\n\n"
        "Promotion microbenchmark and the exact 3×3×3 sensitivity matrix completed.\n")
    catalog = _top_catalog(args.result_root)
    atomic_json(args.result_root / "checksums.json", catalog)
    counts = {status: sum(matrix[key]["Status"] == status for key in COORDINATES)
              for status in TERMINAL}
    atomic_json(completion_path, {
        "format_version": 1, "mode": "run", "completion_status": "SUCCESS",
        "promotion_status": "SUCCESS", "expected_sensitivity_runs": 27,
        "terminal_sensitivity_runs": 27, "success_count": counts["SUCCESS"],
        "resource_limit_count": counts["RESOURCE_LIMIT_RSS"],
        "unexpected_failure_count": 0, "resource_invalid_swap_count": 0,
        "analysis_pipeline": "SUCCESS", "frozen_commit": manifest["input_identity"]["frozen_commit"],
        "checksum_catalog_sha256": sha256_file(args.result_root / "checksums.json"),
    })
    certify(args, validate_sources=True)


def status(root: Path, require_complete: bool = False) -> int:
    matrix = _read_status(root / "run_status.csv")
    counts: dict[str, int] = {}
    for row in matrix.values():
        counts[row["Status"]] = counts.get(row["Status"], 0) + 1
    completion = _load_json(root / "completion_status.json") if (
        root / "completion_status.json"
    ).is_file() else {"completion_status": "INCOMPLETE"}
    output = {
        "completion_status": completion.get("completion_status"),
        "analysis_pipeline": completion.get("analysis_pipeline", "NOT_STARTED"),
        "promotion_complete": (root / "child_runs/promotion/completion_status.json").is_file(),
        "sensitivity_counts": counts,
    }
    print(json.dumps(output, indent=2, sort_keys=True))
    complete = completion.get("completion_status") == "SUCCESS"
    return 0 if complete or not require_complete else 1


def certify(args: argparse.Namespace, validate_sources: bool) -> None:
    root = args.result_root
    completion = _load_json(root / "completion_status.json")
    if (
        completion.get("completion_status") != "SUCCESS"
        or completion.get("analysis_pipeline") != "SUCCESS"
        or completion.get("expected_sensitivity_runs") != 27
        or completion.get("terminal_sensitivity_runs") != 27
        or completion.get("unexpected_failure_count") != 0
        or completion.get("resource_invalid_swap_count") != 0
    ):
        raise ValueError("Step 4 completion contract mismatch")
    catalog_path = root / "checksums.json"
    if completion.get("checksum_catalog_sha256") != sha256_file(catalog_path):
        raise ValueError("Step 4 top checksum catalog identity mismatch")
    validate_checksum_tree(root, _load_json(catalog_path))
    if validate_sources:
        manifest, _ = _validate_preflight(args)
        if completion.get("frozen_commit") != manifest["input_identity"]["frozen_commit"]:
            raise ValueError("Step 4 completion/source identity mismatch")
    print(json.dumps({"certification": "PASS", "completion_status": "SUCCESS"}))


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=(
            "preflight", "dry-run", "argv-audit", "repair-resume",
            "repair-invocation", "repair-diagnostic", "run", "status", "certify",
        ),
        required=True,
    )
    parser.add_argument("--result-root", type=Path, required=True)
    parser.add_argument("--require-complete", action="store_true")
    parser.add_argument("--repo", type=Path)
    parser.add_argument("--build-dir", type=Path)
    parser.add_argument("--step2-root", type=Path)
    parser.add_argument("--shared-workload-root", type=Path)
    parser.add_argument("--scale-root", type=Path)
    parser.add_argument("--frozen-commit")
    parser.add_argument("--step2-frozen-commit", default=EXPECTED_STEP2_COMMIT)
    parser.add_argument("--step2-catalog-sha256", default=EXPECTED_STEP2_CATALOG)
    parser.add_argument("--git-tool", type=Path)
    parser.add_argument("--child-timeout-seconds", type=int, default=21_600)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.mode == "status":
            return status(args.result_root, args.require_complete)
        required = ("repo", "build_dir", "step2_root", "shared_workload_root",
                    "scale_root", "frozen_commit")
        missing = [name for name in required if getattr(args, name) in (None, "")]
        if missing:
            raise ValueError("missing required runner arguments: " + ", ".join(missing))
        for name in ("repo", "build_dir", "step2_root", "shared_workload_root", "scale_root"):
            setattr(args, name, Path(getattr(args, name)))
        if args.mode == "preflight":
            preflight(args)
        elif args.mode == "dry-run":
            preflight(args, dry_run=True)
        elif args.mode == "argv-audit":
            identity = validate_inputs(args)
            audit = audit_sensitivity_commands(args, identity["frozen_commit"])
            print(json.dumps({
                "argv_audit": "PASS", "benchmark_children_launched": 0,
                "coordinates": len(audit), "effective_batch_count": 15,
                "max_batches_argument": "OMITTED",
            }, sort_keys=True))
        elif args.mode == "repair-resume":
            repair_resume(args)
        elif args.mode == "repair-invocation":
            repair_invocation_resume(args)
        elif args.mode == "repair-diagnostic":
            repair_diagnostic_resume(args)
        elif args.mode == "run":
            run(args)
        else:
            certify(args, validate_sources=True)
        return 0
    except (OSError, ValueError, json.JSONDecodeError) as error:
        print(f"Step 4 runner error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
