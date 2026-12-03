#!/usr/bin/env python3
"""Resource-guarded Phase 8 SIFT scalability preflight/pilot/formal runner."""

from __future__ import annotations

import argparse
import csv
import errno
import hashlib
import importlib.util
import json
import math
import os
import re
import shlex
import shutil
import stat
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Callable, Iterable, Mapping, Sequence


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


METHODS = ("cell", "hnsw", "primary", "winfilter-p1")
SCALES = (250_000, 500_000, 1_000_000)
ALL_SCALES = (100_000, *SCALES)
SEEDS = (2025, 2026, 2027, 2028, 2029)
RATIOS = ("0.01", "0.08", "0.64")
SCALE_SLUGS = {
    100_000: "100k", 250_000: "250k", 500_000: "500k", 1_000_000: "1m"
}
SCHEDULES = {
    100_000: (25_000, 5_000),
    250_000: (62_500, 12_500),
    500_000: (125_000, 25_000),
    1_000_000: (250_000, 50_000),
}
FROZEN_CONSTANTS = {
    "QUERY_NUM": 1200,
    "TEST_QUERY_COUNT": 1000,
    "VALIDATION_QUERY_COUNT": 200,
    "QUERY_K": 10,
    "WORKLOAD_SEED": 2025,
    "FIXED_SEARCH_EF": 200,
    "FIXED_CANDIDATE_POOL_SIZE": 100,
    "SEGMENTS_PER_ATTR": 4,
    "MIN_CELL_SIZE": 64,
    "OMP_NUM_THREADS": 8,
}
CHILD_PROTOCOL_CONSTANTS = {
    "ATTR_DIM": 3,
    "REFERENCE_QUERY_COUNT": 1000,
    "WARMUP_QUERY_COUNT": 50,
    "DSG_K": 16,
    "DSG_EF_CONSTRUCTION": 200,
    "DSG_EF_MAX": 500,
    "DSG_ALPHA": "1.2",
    "HNSW_M": 16,
    "HNSW_EF_CONSTRUCTION": 200,
    "WINFILTER_MIN_NODE_SIZE": 64,
    # Task 4 uses zero as the sentinel for its complete 15-batch schedule.
    "MAX_BATCHES": 0,
    "SKIP_TUNING": 0,
    "SKIP_PLOTS": 1,
    "MIN_DISK_FREE_GIB": 30,
}
CONFIG_PATH_KEYS = ("BUILD_DIR",)
CONFIG_METADATA_KEYS = ("STEP2_FROZEN_COMMIT", "STEP2_CHECKSUMS_SHA256")
REUSE_CHECK_NAMES = (
    "vector_identity",
    "attribute_identity",
    "dynamic_split_identity",
    "query_and_split_identity",
    "range_identity",
    "ground_truth_identity",
    "fixed_protocol_identity",
    "recall_matched_grid_identity",
    "execution_and_aggregation_semantics",
    "core_algorithm_semantics",
)
TERMINAL_STATUSES = {
    "SUCCESS",
    "RESOURCE_LIMIT_RSS",
    "RESOURCE_INVALID_SWAP",
    "NOT_ATTEMPTED_AFTER_RESOURCE_LIMIT",
    "FAILED_UNEXPECTED",
}
MONITOR_STATUSES = {
    "SUCCESS", "RESOURCE_LIMIT_RSS", "RESOURCE_INVALID_SWAP", "FAILED_UNEXPECTED"
}
MINIMUM_CAP_BYTES = 20 * 1024**3
CAP_FORMULA = "min(28*1024**3, floor(0.85*MemTotalBytes))"
CONTROL_FILES = {"checksums.json", "completion_status.json"}
SCALABILITY_ANALYSIS_TOP_LEVEL = (
    "README.md", "manifest.json", "per_run_results.csv",
    "recall_matched_results.csv", "fixed_budget_results.csv",
    "qualification_summary.csv", "resource_summary.csv",
    "scalability_summary.csv", "analysis_audit.json", "checksums.json",
)
SCALABILITY_PLOT_STEMS = (
    "diagnostic_scalability_qps", "diagnostic_scalability_rss",
    "diagnostic_scalability_index", "diagnostic_scalability_maintenance",
)
RUN_STATUS_FIELDS = (
    "Scale", "ScaleSlug", "Method", "Seed", "Status", "Attempted",
    "ResultSource", "BlockedBy", "EvidencePath",
)
METHOD_DISPLAY_TO_SLUG = {
    "Cell-DSG": "cell",
    "HNSW-PF": "hnsw",
    "Primary-DSG": "primary",
    "WinFilter-P1": "winfilter-p1",
    "cell": "cell",
    "hnsw": "hnsw",
    "primary": "primary",
    "winfilter-p1": "winfilter-p1",
}


def _load_json(path: Path) -> dict:
    try:
        with Path(path).open(encoding="utf-8") as source:
            value = json.load(source)
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read JSON object {path}: {error}") from error
    if not isinstance(value, dict):
        raise ValueError(f"JSON root is not an object: {path}")
    return value


def _atomic_csv(path: Path, fields: Sequence[str], rows: Iterable[Mapping]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", newline="", encoding="utf-8", dir=path.parent,
            prefix=f".{path.name}.", suffix=".tmp", delete=False,
        ) as output:
            temporary = Path(output.name)
            writer = csv.DictWriter(output, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def scale_slug(scale: int) -> str:
    try:
        return SCALE_SLUGS[scale]
    except KeyError as error:
        raise ValueError(f"unsupported scalability scale: {scale}") from error


def formal_allowed(
    pilot_status: Mapping[tuple[str, int], str], method: str, scale: int
) -> bool:
    return pilot_status.get((method, scale)) == "SUCCESS"


def pilot_coordinates(
    pilot_status: Mapping[tuple[str, int], str],
) -> list[tuple[str, int, int]]:
    coordinates: list[tuple[str, int, int]] = []
    for scale_index, scale in enumerate(SCALES):
        for method in METHODS:
            if scale_index == 0 or pilot_status.get(
                (method, SCALES[scale_index - 1])
            ) == "SUCCESS":
                coordinates.append((method, scale, 2025))
    return coordinates


def next_pilot_coordinate(
    pilot_status: Mapping[tuple[str, int], str],
) -> tuple[str, int, int] | None:
    """Return the next newly-unlocked seed-2025 coordinate in pilot order."""
    for scale_index, scale in enumerate(SCALES):
        for method in METHODS:
            if (method, scale) in pilot_status:
                continue
            if scale_index == 0 or pilot_status.get(
                (method, SCALES[scale_index - 1])
            ) == "SUCCESS":
                return method, scale, 2025
    return None


def formal_coordinates(
    pilot_status: Mapping[tuple[str, int], str],
) -> list[tuple[str, int, int]]:
    return [
        (method, scale, seed)
        for method in METHODS
        for scale in SCALES
        if formal_allowed(pilot_status, method, scale)
        for seed in SEEDS[1:]
    ]


def _empty_row(method: str, scale: int, seed: int) -> dict:
    return {
        "Scale": scale,
        "ScaleSlug": scale_slug(scale),
        "Method": method,
        "Seed": seed,
        "Status": "PENDING",
        "Attempted": False,
        "ResultSource": "pending",
        "BlockedBy": "",
        "EvidencePath": "",
    }


def initial_state_matrix() -> dict[tuple[str, int, int], dict]:
    return {
        (method, scale, seed): _empty_row(method, scale, seed)
        for method in METHODS
        for scale in ALL_SCALES
        for seed in SEEDS
    }


def validate_status_row(row: Mapping[str, object]) -> None:
    status = row.get("Status")
    attempted = row.get("Attempted")
    source = row.get("ResultSource")
    blocked = str(row.get("BlockedBy", ""))
    evidence = str(row.get("EvidencePath", ""))
    valid = False
    if status == "SUCCESS" and source == "phase8_step2_uniform_reuse":
        valid = attempted is False and not blocked and bool(evidence)
    elif status in {
        "SUCCESS", "RESOURCE_LIMIT_RSS", "RESOURCE_INVALID_SWAP", "FAILED_UNEXPECTED"
    } and source == "child_run":
        valid = attempted is True and not blocked and bool(evidence)
    elif status == "NOT_ATTEMPTED_AFTER_RESOURCE_LIMIT":
        valid = (
            attempted is False and source == "resource_cutoff"
            and bool(blocked) and bool(evidence)
        )
    if not valid:
        raise ValueError(f"status row cross-field semantics mismatch: {dict(row)}")


def _blocked_coordinate(method: str, scale: int, seed: int) -> str:
    return f"{method}/{scale_slug(scale)}/seed{seed}"


def apply_resource_cutoff(
    method: str, scale: int, seed: int
) -> dict[tuple[int, int], dict]:
    if method not in METHODS or scale not in SCALES or seed not in SEEDS:
        raise ValueError("invalid RSS cutoff coordinate")
    blocked_by = _blocked_coordinate(method, scale, seed)
    result: dict[tuple[int, int], dict] = {}
    start = SCALES.index(scale)
    for affected_scale in SCALES[start:]:
        for affected_seed in SEEDS:
            if affected_scale == scale and affected_seed <= seed:
                continue
            row = _empty_row(method, affected_scale, affected_seed)
            row.update({
                "Status": "NOT_ATTEMPTED_AFTER_RESOURCE_LIMIT",
                "Attempted": False,
                "ResultSource": "resource_cutoff",
                "BlockedBy": blocked_by,
                "EvidencePath": "",
            })
            result[(affected_scale, affected_seed)] = row
    return result


def record_attempt_result(
    matrix: dict[tuple[str, int, int], dict],
    coordinate: tuple[str, int, int],
    status: str,
    evidence_path: str,
) -> None:
    if status not in MONITOR_STATUSES:
        raise ValueError(f"invalid attempted status: {status}")
    row = matrix[coordinate]
    row.update({
        "Status": status,
        "Attempted": True,
        "ResultSource": "child_run",
        "BlockedBy": "",
        "EvidencePath": str(evidence_path),
    })
    if status == "RESOURCE_LIMIT_RSS":
        method, scale, seed = coordinate
        for (affected_scale, affected_seed), inherited in apply_resource_cutoff(
            method, scale, seed
        ).items():
            existing = matrix[(method, affected_scale, affected_seed)]
            if existing.get("Attempted") or existing.get("Status") in TERMINAL_STATUSES:
                continue
            inherited["EvidencePath"] = str(evidence_path)
            matrix[(method, affected_scale, affected_seed)] = inherited
    validate_status_row(matrix[coordinate])


def globally_paused(matrix: Mapping[tuple[str, int, int], Mapping]) -> bool:
    return any(
        row.get("Status") == "RESOURCE_INVALID_SWAP" for row in matrix.values()
    )


def select_next_coordinate(
    mode: str, matrix: Mapping[tuple[str, int, int], Mapping]
) -> tuple[str, int, int] | None:
    if globally_paused(matrix) or any(
        row.get("Status") == "FAILED_UNEXPECTED" for row in matrix.values()
    ):
        return None
    pilot_status = {
        (method, scale): matrix[(method, scale, 2025)]["Status"]
        for method in METHODS for scale in SCALES
        if matrix[(method, scale, 2025)]["Status"] != "PENDING"
    }
    if mode == "pilot":
        return next_pilot_coordinate(pilot_status)
    if mode == "formal":
        return next((
            coordinate for coordinate in formal_coordinates(pilot_status)
            if matrix[coordinate]["Status"] == "PENDING"
        ), None)
    raise ValueError(f"mode does not launch children: {mode}")


def _read_meminfo(path: Path = Path("/proc/meminfo")) -> dict[str, int]:
    values: dict[str, int] = {}
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
    except OSError as error:
        raise ValueError(f"cannot read meminfo {path}: {error}") from error
    for line in lines:
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        parts = value.split()
        if not parts:
            continue
        number = int(parts[0])
        multiplier = 1024 if len(parts) > 1 and parts[1].lower() == "kb" else 1
        values[key] = number * multiplier
    for key in ("MemTotal", "MemAvailable", "SwapTotal", "SwapFree"):
        if key not in values:
            raise ValueError(f"meminfo lacks {key}")
    return values


def freeze_safe_child_cap(
    path: Path, mem_total_reader: Callable[[], int], frozen_commit: str
) -> int:
    path = Path(path)
    if path.exists():
        manifest = _load_json(path)
        mem_total = manifest.get("mem_total_bytes")
        cap = manifest.get("safe_child_rss_cap_bytes")
        if (
            isinstance(mem_total, bool) or not isinstance(mem_total, int)
            or isinstance(cap, bool) or not isinstance(cap, int)
            or manifest.get("formula") != CAP_FORMULA
            or cap != safe_child_rss_cap(mem_total)
        ):
            raise ValueError("existing cap identity is corrupt")
        if manifest.get("frozen_experiment_commit") != frozen_commit:
            raise ValueError("existing cap frozen commit mismatch")
        if cap < MINIMUM_CAP_BYTES:
            raise ValueError("SafeChildRSSCap is below 20 GiB")
        return cap

    mem_total = mem_total_reader()
    if isinstance(mem_total, bool) or not isinstance(mem_total, int):
        raise ValueError("MemTotal reader must return integer bytes")
    cap = safe_child_rss_cap(mem_total)
    if cap < MINIMUM_CAP_BYTES:
        raise ValueError("SafeChildRSSCap is below 20 GiB")
    atomic_json(path, {
        "format_version": 1,
        "frozen_experiment_commit": frozen_commit,
        "mem_total_bytes": mem_total,
        "formula": CAP_FORMULA,
        "safe_child_rss_cap_bytes": cap,
    })
    return cap


def validate_config_values(values: Mapping[str, object]) -> dict[str, str]:
    normalized = {str(key): str(value) for key, value in values.items()}
    for key, expected in FROZEN_CONSTANTS.items():
        if normalized.get(key) != str(expected):
            raise ValueError(
                f"formal scalability config {key} must be {expected}, "
                f"observed {normalized.get(key)}"
            )
    for key, expected in CHILD_PROTOCOL_CONSTANTS.items():
        if normalized.get(key) != str(expected):
            raise ValueError(
                f"formal scalability child config {key} must be {expected}, "
                f"observed {normalized.get(key)}"
            )
    for key in CONFIG_PATH_KEYS:
        if not normalized.get(key):
            raise ValueError(f"formal scalability config requires {key}")
    for key in CONFIG_METADATA_KEYS:
        value = normalized.get(key, "")
        expected_length = 64 if key.endswith("SHA256") else 40
        if len(value) != expected_length:
            raise ValueError(f"formal scalability config has invalid {key}")
        if any(character not in "0123456789abcdef" for character in value):
            raise ValueError(f"formal scalability config has invalid {key}")
    allowed = {
        *FROZEN_CONSTANTS, *CHILD_PROTOCOL_CONSTANTS,
        *CONFIG_PATH_KEYS, *CONFIG_METADATA_KEYS,
    }
    return {key: normalized[key] for key in sorted(allowed)}


def build_child_environment(
    values: Mapping[str, str], ambient: Mapping[str, str] | None = None
) -> dict[str, str]:
    """Build an explicit allowlisted environment for the Task 4 child."""
    inherited = os.environ if ambient is None else ambient
    environment = {
        key: inherited[key] for key in (
            "PATH", "SYSTEMROOT", "WINDIR", "TEMP", "TMP", "TMPDIR",
            "LANG", "LC_ALL",
        ) if key in inherited
    }
    for key in (*FROZEN_CONSTANTS, *CHILD_PROTOCOL_CONSTANTS, *CONFIG_PATH_KEYS):
        environment[key] = str(values[key])
    environment["PYTHONNOUSERSITE"] = "1"
    return environment


def effective_task4_batch_count(values: Mapping[str, object]) -> int:
    """Translate Task 4's zero sentinel into the frozen complete schedule."""
    raw = int(str(values["MAX_BATCHES"]))
    effective = 15 if raw == 0 else raw
    if effective != 15:
        raise ValueError("formal scalability requires the exact 15-batch schedule")
    return effective


def legacy_gate_neutralizers() -> dict[str, str]:
    """Disable nested Task 4 heuristics; Task 5 owns the real resource gate."""
    return {"KNOWN_MAX_RSS_KIB": "1", "MIN_DISK_FREE_GIB": "0"}


def monitor_command(
    monitor: Path, cap: int, report: Path, vmstat_log: Path,
    required_output: Path, timeout_seconds: float, child_runner: Path,
) -> list[str]:
    return [
        sys.executable, str(monitor), "--rss-cap-bytes", str(cap),
        "--report", str(report), "--vmstat-log", str(vmstat_log),
        "--required-output", str(required_output),
        "--child-timeout-seconds", str(timeout_seconds),
        "--", "bash", str(child_runner),
    ]


def source_config(path: Path) -> dict[str, str]:
    allowed = {
        *FROZEN_CONSTANTS, *CHILD_PROTOCOL_CONSTANTS,
        *CONFIG_PATH_KEYS, *CONFIG_METADATA_KEYS,
    }
    seen: set[str] = set()
    for number, raw in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = re.fullmatch(
            r"(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)=(.*)", stripped
        )
        if match is None:
            raise ValueError(f"config line {number} is not a simple assignment")
        if match.group(1) not in allowed:
            raise ValueError(f"config contains unused/unsupported key {match.group(1)}")
        key, literal = match.groups()
        if key in seen:
            raise ValueError(f"config contains duplicate key {key}")
        seen.add(key)
        if (
            not literal
            or re.search(r"[`$;&|<>(){}\[\]!*?]", literal)
            or not re.fullmatch(r"[A-Za-z0-9_./:\\+-]+", literal)
        ):
            raise ValueError(f"config {key} has unsafe non-literal value")
    missing = allowed - seen
    if missing:
        raise ValueError(f"config is missing required keys: {sorted(missing)}")
    bash_path = str(Path(path).resolve())
    if os.name == "nt":
        converted = subprocess.run(
            ["wsl", "wslpath", "-a", "-u", bash_path.replace("\\", "/")],
            capture_output=True, check=False,
        )
        if converted.returncode:
            raise ValueError("cannot convert config path for WSL Bash")
        bash_path = converted.stdout.decode("utf-8", errors="replace").replace(
            "\r", ""
        ).strip()
    inner = (
        f"set -a; source {shlex.quote(bash_path)}; set +a; /usr/bin/env -0"
    )
    command = [
        "bash", "--noprofile", "--norc", "-c",
        "exec /usr/bin/env -i "
        "PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin "
        f"/bin/bash --noprofile --norc -c {shlex.quote(inner)}",
    ]
    completed = subprocess.run(command, capture_output=True, check=False)
    if completed.returncode:
        raise ValueError(
            f"could not source config {path}: "
            + completed.stderr.decode(errors="replace")
        )
    values: dict[str, str] = {}
    for item in completed.stdout.split(b"\0"):
        if b"=" in item:
            key, value = item.split(b"=", 1)
            normalized_key = key.decode(errors="replace").replace("\r", "")
            normalized_value = value.decode(errors="replace").replace("\r", "")
            values[normalized_key] = normalized_value
    return validate_config_values(values)


def _artifact_matches(path: Path, metadata: object, label: str) -> None:
    if not isinstance(metadata, dict) or set(metadata) != {"bytes", "sha256"}:
        raise ValueError(f"scale manifest has invalid {label} metadata")
    if not path.is_file():
        raise ValueError(f"scale artifact is missing: {path}")
    if metadata["bytes"] != path.stat().st_size or metadata["sha256"] != sha256_file(path):
        raise ValueError(f"scale manifest checksum mismatch for {label}")


def validate_scale_manifest(scale_root: Path, scale: int) -> dict:
    slug = scale_slug(scale)
    directory = Path(scale_root) / slug
    path = directory / "scale_manifest.json"
    manifest = _load_json(path)
    initial, batch = SCHEDULES[scale]
    schedule = manifest.get("schedule")
    if (
        manifest.get("format_version") != 1
        or manifest.get("count") != scale
        or manifest.get("dimension") != 128
        or not isinstance(schedule, dict)
        or schedule.get("initial_size") != initial
        or schedule.get("batch_size") != batch
        or schedule.get("split_seed") != 2025
    ):
        raise ValueError(f"scale manifest identity mismatch: {slug}")
    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, dict):
        raise ValueError(f"scale manifest lacks artifacts: {slug}")
    names = {
        "data": "data.bin",
        "attributes": "attributes.bin",
        "initial_labels": "initial_labels.bin",
        "remaining_labels": "remaining_labels.bin",
        "dynamic_split": "dynamic_split.txt",
    }
    if set(artifacts) != set(names):
        raise ValueError(f"scale manifest artifact set mismatch: {slug}")
    for name, filename in names.items():
        _artifact_matches(directory / filename, artifacts[name], name)
    _artifact_matches(Path(scale_root) / "query.bin", manifest.get("common_query"), "query")
    return {
        "scale": scale,
        "scale_slug": slug,
        "manifest_path": str(path.resolve()),
        "manifest_sha256": sha256_file(path),
        "artifacts": manifest["artifacts"],
        "common_query": manifest["common_query"],
    }


def validate_shared_workload(root: Path, scale: int | None = None) -> dict:
    root = Path(root)
    if root.is_symlink() or not root.is_dir():
        raise ValueError(f"shared workload is not a regular directory: {root}")
    completion_path = root / "completion_status.json"
    catalog_path = root / "checksums.json"
    completion = _load_json(completion_path)
    if completion.get("completion_status") != "SUCCESS":
        raise ValueError("shared workload completion status is not SUCCESS")
    actual_catalog_sha = sha256_file(catalog_path)
    if completion.get("checksum_catalog_sha256") != actual_catalog_sha:
        raise ValueError("shared workload checksum catalog mismatch")
    catalog = _load_json(catalog_path)
    if any(name in catalog for name in CONTROL_FILES):
        raise ValueError("shared workload payload catalog includes control files")
    validate_checksum_tree(root, catalog)
    actual = checksum_tree(root)
    for name in CONTROL_FILES:
        actual.pop(name, None)
    if actual != catalog:
        raise ValueError("shared workload complete checksum-tree mismatch")
    result = {
        "path": str(root.resolve()),
        "checksum_catalog_sha256": actual_catalog_sha,
        "completion_sha256": sha256_file(completion_path),
    }
    if scale is not None:
        required = {
            "workload_manifest.json", "groundtruth_manifest.json",
            "query_split.json", "online_groundtruth.odgt",
        }
        if not required.issubset(catalog):
            raise ValueError("shared workload payload is incomplete")
        workload = _load_json(root / "workload_manifest.json")
        groundtruth = _load_json(root / "groundtruth_manifest.json")
        if (
            workload.get("format_version") != 2
            or workload.get("point_count") != scale
            or workload.get("active_final_size") != scale
            or workload.get("used_query_count") != 1200
            or workload.get("batch_count") != 15
            or workload.get("seed") != 2025
            or workload.get("test_query_ids") != list(range(1000))
            or workload.get("validation_query_ids") != list(range(1000, 1200))
            or groundtruth.get("scale_n") != scale
            or groundtruth.get("prefix_count") != 16
            or groundtruth.get("record_count") != 57_600
        ):
            raise ValueError("shared workload frozen protocol identity mismatch")
        result.update({
            "workload_manifest_sha256": sha256_file(root / "workload_manifest.json"),
            "groundtruth_manifest_sha256": sha256_file(root / "groundtruth_manifest.json"),
            "groundtruth_sha256": sha256_file(root / "online_groundtruth.odgt"),
            "range_sha256": workload.get("range_sha256"),
            "dataset_sha256": workload.get("dataset_sha256"),
            "query_sha256": workload.get("query_sha256"),
            "attrs_sha256": workload.get("attrs_sha256"),
            "initial_sha256": workload.get("initial_sha256"),
            "remaining_sha256": workload.get("remaining_sha256"),
        })
    return result


def validate_scale_shared_identity(scale_identity: Mapping, shared_identity: Mapping) -> None:
    artifacts = scale_identity.get("artifacts")
    query = scale_identity.get("common_query")
    if not isinstance(artifacts, Mapping) or not isinstance(query, Mapping):
        raise ValueError("scale identity is incomplete")
    comparisons = {
        "data": (artifacts.get("data", {}).get("sha256"), shared_identity.get("dataset_sha256")),
        "attributes": (
            artifacts.get("attributes", {}).get("sha256"), shared_identity.get("attrs_sha256")
        ),
        "initial labels": (
            artifacts.get("initial_labels", {}).get("sha256"),
            shared_identity.get("initial_sha256"),
        ),
        "remaining labels": (
            artifacts.get("remaining_labels", {}).get("sha256"),
            shared_identity.get("remaining_sha256"),
        ),
        "query": (query.get("sha256"), shared_identity.get("query_sha256")),
    }
    for label, (scale_digest, shared_digest) in comparisons.items():
        if not isinstance(scale_digest, str) or scale_digest != shared_digest:
            raise ValueError(f"scale/shared {label} identity mismatch")


def audit_100k_reuse(checks: Sequence[Mapping]) -> dict:
    if len(checks) != len(REUSE_CHECK_NAMES):
        raise ValueError("100K reuse audit requires exactly 10 checks")
    by_name = {str(check.get("name")): check for check in checks}
    if set(by_name) != set(REUSE_CHECK_NAMES):
        raise ValueError("100K reuse audit check names differ from frozen contract")
    normalized = []
    canonical_paths: set[str] = set()
    for name in REUSE_CHECK_NAMES:
        item = by_name[name]
        paths = item.get("canonical_source_paths", [])
        if not isinstance(paths, list) or not all(isinstance(path, str) for path in paths):
            raise ValueError(f"invalid canonical source paths for {name}")
        canonical_paths.update(paths)
        normalized.append({
            "name": name,
            "status": "PASS" if item.get("passed") is True else "FAIL",
            "canonical_source_paths": paths,
            "details": item.get("details", ""),
        })
    pass_count = sum(item["status"] == "PASS" for item in normalized)
    return {
        "format_version": 1,
        "required_check_count": 10,
        "pass_count": pass_count,
        "reuse_allowed": pass_count == 10,
        "checks": normalized,
        "canonical_source_paths": sorted(canonical_paths),
    }


def _canonical_uniform_rows(path: Path) -> tuple[list[dict], set[tuple[str, int]]]:
    with Path(path).open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        required = {"Distribution", "RepeatSeed", "Method"}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError("canonical Step 2 per-run schema is incomplete")
        fields = list(reader.fieldnames)
        rows = [row for row in reader if row.get("Distribution") == "Uniform"]
    coordinates: set[tuple[str, int]] = set()
    for row in rows:
        try:
            seed = int(row["RepeatSeed"])
            method = METHOD_DISPLAY_TO_SLUG[row["Method"]]
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("canonical Step 2 Uniform row identity is invalid") from error
        if seed in SEEDS:
            coordinates.add((method, seed))
    expected = {(method, seed) for method in METHODS for seed in SEEDS}
    if coordinates != expected:
        raise ValueError("canonical Step 2 Uniform per-seed coordinate set is incomplete")
    return rows, set(fields)


def _validate_step2_catalog(
    root: Path, expected_catalog_sha256: str
) -> dict[str, str]:
    catalog_path = Path(root) / "checksums.json"
    if sha256_file(catalog_path) != expected_catalog_sha256:
        raise ValueError("Step 2 checksum catalog identity mismatch")
    catalog = _load_json(catalog_path)
    root_resolved = Path(root).resolve()
    for relative, digest in catalog.items():
        if (
            not isinstance(relative, str) or not relative
            or "\\" in relative or Path(relative).is_absolute()
            or ".." in Path(relative).parts
            or not isinstance(digest, str) or len(digest) != 64
        ):
            raise ValueError("Step 2 checksum catalog schema is invalid")
        path = Path(root) / relative
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Step 2 cataloged artifact is missing: {relative}")
        try:
            path.resolve().relative_to(root_resolved)
        except ValueError as error:
            raise ValueError(f"Step 2 catalog path escapes root: {relative}") from error
        if sha256_file(path) != digest:
            raise ValueError(f"Step 2 cataloged artifact checksum mismatch: {relative}")
    actual = {
        path.relative_to(root).as_posix(): sha256_file(path)
        for path in sorted(Path(root).rglob("*"))
        if path.is_file() and path.name not in {"checksums.json", "completion_status.json"}
    }
    if actual != catalog:
        raise ValueError("Step 2 checksum catalog does not match exclusion-semantics tree")
    return {str(key): str(value) for key, value in catalog.items()}


def _float_equal(left: object, right: object) -> bool:
    try:
        return math.isclose(float(left), float(right), rel_tol=0.0, abs_tol=1e-12)
    except (TypeError, ValueError):
        return False


def _validate_task4_metrics(
    path: Path, *, method: str, seed: int, scale: int, frozen_commit: str
) -> None:
    """Validate the complete Task 4 checkpoint record grid, not just final rows."""
    try:
        with Path(path).open(newline="", encoding="utf-8") as source:
            reader = csv.DictReader(source)
            required = {
                "record_type", "method", "repeat_seed", "git_commit", "batch_index",
                "current_size", "range_ratio", "budget_mode", "query_mode",
                "query_count", "query_qps", "current_state_recall", "initial_size",
                "build_time_ms", "inserted_count", "total_maintenance_time_ms",
            }
            if reader.fieldnames is None or not required.issubset(reader.fieldnames):
                raise ValueError("Task 4 performance CSV schema mismatch")
            rows = list(reader)
    except OSError as error:
        raise ValueError(f"Task 4 performance CSV is unreadable: {path}") from error

    initial, batch = SCHEDULES[scale]
    for row in rows:
        if (
            row.get("method") != method
            or row.get("repeat_seed") != str(seed)
            or row.get("git_commit") != frozen_commit
        ):
            raise ValueError("Task 4 performance row provenance mismatch")

    builds = [row for row in rows if row.get("record_type") == "build"]
    if len(builds) != 1 or builds[0].get("initial_size") != str(initial):
        raise ValueError("Task 4 build record is incomplete or duplicate")
    try:
        if not math.isfinite(float(builds[0]["build_time_ms"])) or float(
            builds[0]["build_time_ms"]
        ) < 0:
            raise ValueError
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("Task 4 build timing is invalid") from error

    maintenance = [row for row in rows if row.get("record_type") == "maintenance"]
    maintenance_batches: set[int] = set()
    for row in maintenance:
        try:
            index = int(row["batch_index"])
            valid = (
                index not in maintenance_batches
                and 1 <= index <= 15
                and int(row["current_size"]) == initial + batch * index
                and int(row["inserted_count"]) == batch
                and math.isfinite(float(row["total_maintenance_time_ms"]))
                and float(row["total_maintenance_time_ms"]) >= 0
            )
        except (KeyError, TypeError, ValueError):
            valid = False
            index = -1
        if not valid:
            raise ValueError("Task 4 maintenance record grid is invalid")
        maintenance_batches.add(index)
    if maintenance_batches != set(range(1, 16)):
        raise ValueError("Task 4 maintenance record grid is incomplete")

    queries = [row for row in rows if row.get("record_type") == "query"]
    observed_queries: set[tuple[int, str, str]] = set()
    expected_query_mode = "fresh" if method == "winfilter-p1" else "current"
    for row in queries:
        try:
            index = int(row["batch_index"])
            ratio = f"{float(row['range_ratio']):.2f}"
            coordinate = (index, ratio, row["budget_mode"])
            valid = (
                coordinate not in observed_queries
                and 0 <= index <= 15
                and ratio in RATIOS
                and row["budget_mode"] in {"fixed", "recall_matched"}
                and int(row["current_size"]) == initial + batch * index
                and row["query_mode"] == expected_query_mode
                and int(row["query_count"]) == 1000
                and math.isfinite(float(row["query_qps"]))
                and float(row["query_qps"]) > 0
                and math.isfinite(float(row["current_state_recall"]))
                and 0 <= float(row["current_state_recall"]) <= 1
            )
        except (KeyError, TypeError, ValueError):
            valid = False
            coordinate = (-1, "", "")
        if not valid:
            raise ValueError("Task 4 query checkpoint record grid is invalid")
        observed_queries.add(coordinate)
    expected_queries = {
        (index, ratio, budget)
        for index in range(16)
        for ratio in RATIOS
        for budget in ("fixed", "recall_matched")
    }
    if observed_queries != expected_queries:
        raise ValueError("Task 4 query checkpoint record grid is incomplete")

    diagnostics = [row for row in rows if row.get("record_type") == "cell_diagnostics"]
    observed_diagnostics: set[int] = set()
    for row in diagnostics:
        try:
            index = int(row["batch_index"])
            valid = (
                index not in observed_diagnostics
                and 0 <= index <= 15
                and int(row["current_size"]) == initial + batch * index
            )
        except (KeyError, TypeError, ValueError):
            valid = False
            index = -1
        if not valid:
            raise ValueError("Task 4 cell diagnostic grid is invalid")
        observed_diagnostics.add(index)
    expected_diagnostics = set(range(16)) if method == "cell" else set()
    if observed_diagnostics != expected_diagnostics:
        raise ValueError("Task 4 cell diagnostic grid is incomplete or unexpected")
    expected_count = 128 if method == "cell" else 112
    if len(rows) != expected_count:
        raise ValueError("Task 4 checkpoint record count is not exact")


def authenticate_step2_uniform(
    root: Path, expected_catalog_sha256: str, expected_commit: str
) -> dict:
    root = Path(root)
    catalog = _validate_step2_catalog(root, expected_catalog_sha256)
    top_completion = _load_json(root / "completion_status.json")
    manifest = _load_json(root / "manifest.json")
    if (
        top_completion.get("completion_status") != "SUCCESS"
        or top_completion.get("failure_count") != 0
        or manifest.get("aggregate_status") != "SUCCESS"
    ):
        raise ValueError("canonical Step 2 top-level completion/provenance mismatch")
    manifest_children = {
        (child.get("method"), child.get("seed")): child
        for child in manifest.get("children", [])
        if child.get("distribution") == "Uniform"
    }
    if set(manifest_children) != {
        (method, seed) for method in METHODS for seed in SEEDS
    } or any(child.get("status") != "SUCCESS" for child in manifest_children.values()):
        raise ValueError("canonical Step 2 manifest Uniform child grid mismatch")
    per_run_relative = "per_run_results.csv"
    if per_run_relative not in catalog:
        raise ValueError("Step 2 catalog does not authenticate per_run_results.csv")
    path = root / per_run_relative
    with path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        required = {
            "Distribution", "RepeatSeed", "Method", "RangeRatio",
            "FixedBudgetSearchEf", "FixedBudgetCandidatePoolSize",
            "FixedBudgetRecall", "FixedBudgetQPS", "RecallMatchedSearchEf",
            "RecallMatchedCandidatePoolSize", "ValidationTargetReached",
            "RecallMatchedQPS", "TestAchievedRecall", "FrozenExperimentCommit",
            "AttrsSha256", "GroundTruthSha256",
        }
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError("canonical Step 2 per-run schema is incomplete")
        rows = [dict(row) for row in reader if row.get("Distribution") == "Uniform"]
        fields = list(reader.fieldnames)
    if len(rows) != 60:
        raise ValueError(f"canonical Step 2 Uniform audit requires 60 rows, observed {len(rows)}")
    expected_coordinates = {
        (method, seed, ratio) for method in METHODS for seed in SEEDS for ratio in RATIOS
    }
    observed_coordinates: set[tuple[str, int, str]] = set()
    for row in rows:
        try:
            method = METHOD_DISPLAY_TO_SLUG[row["Method"]]
            seed = int(row["RepeatSeed"])
            ratio = f"{float(row['RangeRatio']):.2f}"
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("canonical Step 2 Uniform row identity is invalid") from error
        coordinate = (method, seed, ratio)
        if coordinate in observed_coordinates:
            raise ValueError(f"duplicate canonical Step 2 Uniform row: {coordinate}")
        observed_coordinates.add(coordinate)
        if (
            row.get("FrozenExperimentCommit") != expected_commit
            or row.get("FixedBudgetSearchEf") != "200"
            or row.get("FixedBudgetCandidatePoolSize") != "100"
            or row.get("ValidationTargetReached", "").lower() != "true"
        ):
            raise ValueError("canonical Step 2 fixed protocol/commit identity mismatch")
        child_relative = f"child_runs/uniform/seed_{seed}/{method}"
        required_child = (
            f"{child_relative}/run_config.json",
            f"{child_relative}/aggregated/final_checkpoint_summary.csv",
            f"{child_relative}/tuning/selected_params.csv",
            f"{child_relative}/workload/workload_manifest.json",
            f"{child_relative}/raw/checkpoint_metrics.csv",
        )
        if not all(relative in catalog for relative in required_child):
            raise ValueError(f"Step 2 catalog lacks canonical child evidence: {coordinate}")
        completion = _load_json(root / child_relative / "completion_status.json")
        config = _load_json(root / required_child[0])
        if (
            completion.get("completion_status") != "SUCCESS"
            or config.get("format_version") != 2
            or config.get("result_schema_version") != "phase7-online-v1"
            or config.get("git_commit") != expected_commit
            or config.get("repeat_seeds") != [seed]
            or config.get("methods") != [method]
            or config.get("final_size") != 100_000
            or config.get("fixed_search_ef") != 200
            or config.get("fixed_candidate_pool_size") != 100
            or config.get("test_query_count") != 1000
            or config.get("checkpoint_sizes") != list(range(25_000, 100_001, 5_000))
            or config.get("range_ratios") != [0.01, 0.08, 0.64]
            or config.get("budget_modes") != ["fixed", "recall_matched"]
        ):
            raise ValueError(f"canonical Step 2 child identity mismatch: {coordinate}")
        if (
            row.get("AttrsSha256") != config.get("attrs_sha256")
            or row.get("GroundTruthSha256") != config.get("groundtruth_sha256")
        ):
            raise ValueError(f"canonical Step 2 row/child hash mismatch: {coordinate}")
        with (root / required_child[1]).open(newline="", encoding="utf-8") as child_source:
            child_rows = list(csv.DictReader(child_source))
        exact_child_coordinates = {
            (f"{float(item.get('range_ratio', 'nan')):.2f}", item.get("budget_mode"))
            for item in child_rows
            if item.get("method") == method
            and item.get("current_size") == "100000"
        }
        if len(child_rows) != 6 or exact_child_coordinates != {
            (ratio_key, budget)
            for ratio_key in RATIOS for budget in ("fixed", "recall_matched")
        }:
            raise ValueError(f"canonical Step 2 child output grid is not exact: {coordinate}")
        matches = {
            child_row.get("budget_mode"): child_row for child_row in child_rows
            if child_row.get("method") == method
            and f"{float(child_row.get('range_ratio', 'nan')):.2f}" == ratio
            and child_row.get("current_size") == "100000"
        }
        if set(matches) != {"fixed", "recall_matched"}:
            raise ValueError(f"canonical Step 2 child reconciliation rows missing: {coordinate}")
        fixed = matches["fixed"]
        matched = matches["recall_matched"]
        if not all((
            fixed.get("search_ef") == "200",
            fixed.get("candidate_pool_size") == "100",
            matched.get("search_ef") == row.get("RecallMatchedSearchEf"),
            matched.get("candidate_pool_size") == row.get("RecallMatchedCandidatePoolSize"),
            _float_equal(
                fixed.get("query_qps", fixed.get("query_qps_mean")),
                row.get("FixedBudgetQPS"),
            ),
            _float_equal(
                fixed.get("current_state_recall", fixed.get("current_state_recall_mean")),
                row.get("FixedBudgetRecall"),
            ),
            _float_equal(
                matched.get("query_qps", matched.get("query_qps_mean")),
                row.get("RecallMatchedQPS"),
            ),
            _float_equal(
                matched.get("current_state_recall", matched.get("current_state_recall_mean")),
                row.get("TestAchievedRecall"),
            ),
        )):
            raise ValueError(f"canonical Step 2 per-child reconciliation mismatch: {coordinate}")
        with (root / required_child[2]).open(newline="", encoding="utf-8") as selected_source:
            selected = list(csv.DictReader(selected_source))
        selected_coordinates = {
            f"{float(item.get('range_ratio', 'nan')):.2f}" for item in selected
            if item.get("method") in {
                method, "winfilter" if method == "winfilter-p1" else method
            }
        }
        if len(selected) != 3 or selected_coordinates != set(RATIOS) or any(
            item.get("target_reached", "").lower() != "true" for item in selected
        ):
            raise ValueError(f"canonical Step 2 tuning grid is not exact: {coordinate}")
        selected_row = next((item for item in selected if (
            item.get("method") in {method, "winfilter" if method == "winfilter-p1" else method}
            and f"{float(item.get('range_ratio', 'nan')):.2f}" == ratio
        )), None)
        if (
            selected_row is None
            or selected_row.get("search_ef") != row.get("RecallMatchedSearchEf")
            or selected_row.get("candidate_pool_size") != row.get("RecallMatchedCandidatePoolSize")
        ):
            raise ValueError(f"canonical Step 2 tuning grid reconciliation mismatch: {coordinate}")
        _validate_task4_metrics(
            root / required_child[4], method=method, seed=seed, scale=100_000,
            frozen_commit=expected_commit,
        )
    if observed_coordinates != expected_coordinates:
        raise ValueError("canonical Step 2 Uniform coordinate set mismatch")
    return {
        "rows": rows,
        "fields": fields,
        "coordinates": sorted(observed_coordinates),
        "catalog_sha256": expected_catalog_sha256,
        "catalog_path": str((root / "checksums.json").resolve()),
        "canonical_source_paths": {
            "root": str(root.resolve()),
            "checksums": str((root / "checksums.json").resolve()),
            "per_run_results": str((root / "per_run_results.csv").resolve()),
            "manifest": str((root / "manifest.json").resolve()),
            "completion": str((root / "completion_status.json").resolve()),
        },
    }


def authenticated_step2_reuse_checks(authenticated: Mapping[str, object]) -> list[dict]:
    """Turn a completed canonical authentication into the exact ten audit gates."""
    coordinates = authenticated.get("coordinates")
    rows = authenticated.get("rows")
    paths = authenticated.get("canonical_source_paths")
    passed = (
        isinstance(coordinates, list) and len(coordinates) == 60
        and isinstance(rows, list) and len(rows) == 60
        and isinstance(paths, dict) and all(paths.values())
    )
    evidence = sorted(str(value) for value in paths.values()) if isinstance(paths, dict) else []
    return [{
        "name": name, "passed": passed, "canonical_source_paths": evidence,
        "details": "authenticated against canonical Step 2 catalog and child evidence",
    } for name in REUSE_CHECK_NAMES]


def import_step2_uniform_rows(
    result_root: Path,
    canonical_per_run: Path,
    checks: Sequence[Mapping],
    matrix: dict[tuple[str, int, int], dict],
    *,
    expected_catalog_sha256: str | None = None,
    expected_commit: str | None = None,
) -> dict:
    audit = audit_100k_reuse(checks)
    audit_path = Path(result_root) / "scale_100k_reuse_audit.json"
    atomic_json(audit_path, audit)
    if not audit["reuse_allowed"]:
        return audit
    if expected_catalog_sha256 is not None and expected_commit is not None:
        authenticated = authenticate_step2_uniform(
            Path(canonical_per_run).parent,
            expected_catalog_sha256,
            expected_commit,
        )
        rows, fields = authenticated["rows"], authenticated["fields"]
    else:
        rows, fields = _canonical_uniform_rows(canonical_per_run)
    import_path = Path(result_root) / "imports" / "100k_uniform_per_seed.csv"
    _atomic_csv(import_path, sorted(fields), rows)
    for method in METHODS:
        for seed in SEEDS:
            matrix[(method, 100_000, seed)].update({
                "Status": "SUCCESS",
                "Attempted": False,
                "ResultSource": "phase8_step2_uniform_reuse",
                "BlockedBy": "",
                "EvidencePath": str(Path(canonical_per_run).resolve()),
            })
    return audit


def create_attempt_directory(
    result_root: Path, method: str, scale: int, seed: int
) -> Path:
    parent = (
        Path(result_root) / "attempts" / scale_slug(scale) / method / f"seed_{seed}"
    )
    parent.mkdir(parents=True, exist_ok=True)
    existing = []
    for child in parent.iterdir():
        if child.is_dir() and child.name.startswith("attempt-"):
            try:
                existing.append(int(child.name.removeprefix("attempt-")))
            except ValueError:
                continue
    number = max(existing, default=0) + 1
    attempt = parent / f"attempt-{number:04d}"
    attempt.mkdir()
    return attempt


def _strict_nonnegative_integer(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"monitor {label} must be a nonnegative integer")
    return value


def _validate_process_row(row: object, *, environment: bool) -> None:
    required = {"pid", "ppid", "pgid", "starttime_ticks", "state", "command"}
    if not isinstance(row, dict) or not required.issubset(row):
        raise ValueError("monitor environment/process snapshot row schema is invalid")
    for key in ("pid", "ppid", "pgid", "starttime_ticks"):
        _strict_nonnegative_integer(row[key], f"process {key}")
    if not isinstance(row["state"], str) or not row["state"]:
        raise ValueError("monitor process state is invalid")
    if not isinstance(row["command"], str) or not row["command"]:
        raise ValueError("monitor process command is invalid")
    if not environment:
        for key in ("rss_bytes", "vm_swap_bytes"):
            _strict_nonnegative_integer(row.get(key), f"process {key}")


def _validate_task5_process_snapshots(
    report: Mapping, cap: int, status: str
) -> tuple[int, int]:
    snapshots = report.get("process_snapshots")
    if not isinstance(snapshots, list) or not snapshots:
        raise ValueError("monitor process snapshots are incomplete")
    maximum_rss = _strict_nonnegative_integer(
        report.get("maximum_process_tree_rss_bytes"), "maximum tree RSS"
    )
    last_rss = _strict_nonnegative_integer(
        report.get("last_process_tree_rss_bytes"), "last tree RSS"
    )
    process_swap = report.get("swap_evidence", {}).get("process_tree", {})
    maximum_swap = _strict_nonnegative_integer(
        process_swap.get("maximum_vm_swap_bytes"), "maximum tree swap"
    )
    last_swap = _strict_nonnegative_integer(
        process_swap.get("last_vm_swap_bytes"), "last tree swap"
    )
    last_snapshot_ns = -1
    observed_rss: list[int] = []
    observed_swap: list[int] = []
    for snapshot in snapshots:
        if (
            not isinstance(snapshot, dict)
            or set(snapshot) != {"monotonic_ns", "phase", "processes"}
            or snapshot.get("phase") != "child"
            or not isinstance(snapshot.get("processes"), list)
        ):
            raise ValueError("monitor process-tree snapshots are malformed")
        timestamp = _strict_nonnegative_integer(
            snapshot["monotonic_ns"], "process snapshot timestamp"
        )
        if timestamp <= last_snapshot_ns:
            raise ValueError("monitor process snapshots are not chronological")
        last_snapshot_ns = timestamp
        identities: set[tuple[int, int]] = set()
        rss_total = 0
        swap_total = 0
        for row in snapshot["processes"]:
            _validate_process_row(row, environment=False)
            identity = (int(row["pid"]), int(row["starttime_ticks"]))
            if identity in identities:
                raise ValueError("monitor process snapshot repeats a tracked identity")
            identities.add(identity)
            rss_total += int(row["rss_bytes"])
            swap_total += int(row["vm_swap_bytes"])
        if rss_total > maximum_rss or swap_total > maximum_swap:
            raise ValueError("monitor process snapshot exceeds declared tree maximum")
        if status == "SUCCESS" and rss_total > cap:
            raise ValueError("successful monitor process snapshot exceeds RSS cap")
        observed_rss.append(rss_total)
        observed_swap.append(swap_total)
    if max(observed_rss) != maximum_rss or observed_rss[-1] != last_rss:
        raise ValueError("monitor RSS declarations do not reconcile with snapshots")
    if max(observed_swap) != maximum_swap or observed_swap[-1] != last_swap:
        raise ValueError("monitor swap declarations do not reconcile with snapshots")
    if status != "RESOURCE_INVALID_SWAP" and any(observed_swap):
        raise ValueError("non-swap monitor status contains process-tree swap")
    return int(snapshots[0]["monotonic_ns"]), last_snapshot_ns


def _validate_task5_cgroup_swap(
    cgroup_swap: object, recovery_samples: object
) -> int | None:
    fields = {
        "initially_available", "last_available", "initial_swap_bytes",
        "maximum_swap_bytes", "last_swap_bytes",
    }
    if not isinstance(cgroup_swap, dict) or set(cgroup_swap) != fields:
        raise ValueError("monitor cgroup swap evidence schema is incomplete")
    if not isinstance(cgroup_swap["initially_available"], bool) or not isinstance(
        cgroup_swap["last_available"], bool
    ):
        raise ValueError("monitor cgroup swap availability flags are malformed")
    if not isinstance(recovery_samples, list) or any(
        not isinstance(sample, dict)
        or not isinstance(sample.get("cgroup_swap_available"), bool)
        for sample in recovery_samples
    ):
        raise ValueError("monitor recovery cgroup availability is malformed")
    required = cgroup_swap["initially_available"]
    if any(sample["cgroup_swap_available"] is not required for sample in recovery_samples):
        raise ValueError("monitor recovery cgroup availability contradicts baseline")
    if not required:
        if cgroup_swap["last_available"] is not False or any(
            cgroup_swap[key] is not None
            for key in ("initial_swap_bytes", "maximum_swap_bytes", "last_swap_bytes")
        ):
            raise ValueError("monitor optional cgroup absence is inconsistent")
        return None
    if cgroup_swap["last_available"] is not True:
        raise ValueError("monitor cgroup swap evidence became unavailable")
    values = [
        _strict_nonnegative_integer(cgroup_swap[key], f"cgroup swap {key}")
        for key in ("initial_swap_bytes", "maximum_swap_bytes", "last_swap_bytes")
    ]
    if len(set(values)) != 1:
        raise ValueError("monitor cgroup swap counters changed")
    return values[0]


def _validate_task5_recovery(
    report: Mapping, cap: int, first_snapshot_ns: int, last_snapshot_ns: int
) -> None:
    floor = _strict_nonnegative_integer(
        report.get("recovery_floor_bytes"), "recovery floor"
    )
    if floor < cap:
        raise ValueError("monitor recovery floor is below the authoritative cap")
    samples = report.get("recovery_samples")
    used = report.get("recovery_samples_used")
    safe_count = report.get("recovery_safe_sample_count")
    if (
        not isinstance(samples, list) or len(samples) < 2
        or isinstance(used, bool) or not isinstance(used, int) or used != len(samples)
        or isinstance(safe_count, bool) or not isinstance(safe_count, int)
    ):
        raise ValueError("monitor recovery sample count/schema is invalid")
    fields = {
        "monotonic_ns", "mem_available_bytes", "global_vmstat_available",
        "cgroup_swap_available", "swap_unchanged", "available_memory_safe",
        "process_sampling_safe", "group_pids", "descendant_pids", "safe_streak",
    }
    previous_ns = -1
    computed_streak = 0
    sampling_failure_ns = {
        event.get("monotonic_ns") for event in report.get("events", [])
        if isinstance(event, dict) and event.get("kind") == "sampling_failure"
    }
    swap_evidence = report.get("swap_evidence", {})
    global_swap = swap_evidence.get("global_vmstat", {})
    cgroup_swap = swap_evidence.get("cgroup", {})
    global_fields = {
        "initial_available", "last_available", "initial_pswpin_pages",
        "initial_pswpout_pages", "last_pswpin_pages", "last_pswpout_pages",
        "pswpin_delta_pages", "pswpout_delta_pages",
    }
    if not isinstance(global_swap, dict) or set(global_swap) != global_fields:
        raise ValueError("monitor global swap evidence schema is incomplete")
    if (
        global_swap["initial_available"] is not True
        or global_swap["last_available"] is not True
    ):
        raise ValueError("monitor global swap evidence became unavailable")
    global_numbers = {
        key: _strict_nonnegative_integer(global_swap[key], f"global swap {key}")
        for key in global_fields - {"initial_available", "last_available"}
    }
    if (
        global_numbers["last_pswpin_pages"] - global_numbers["initial_pswpin_pages"]
        != global_numbers["pswpin_delta_pages"]
        or global_numbers["last_pswpout_pages"]
        - global_numbers["initial_pswpout_pages"]
        != global_numbers["pswpout_delta_pages"]
    ):
        raise ValueError("monitor global swap counters contradict their deltas")
    global_swap_safe = (
        global_numbers["pswpin_delta_pages"] == 0
        and global_numbers["pswpout_delta_pages"] == 0
    )

    cgroup_value = _validate_task5_cgroup_swap(cgroup_swap, samples)
    cgroup_required = cgroup_value is not None
    cgroup_swap_safe = True
    for sample in samples:
        if not isinstance(sample, dict) or set(sample) != fields:
            raise ValueError("monitor recovery sample schema is invalid")
        timestamp = _strict_nonnegative_integer(
            sample["monotonic_ns"], "recovery monotonic timestamp"
        )
        available = _strict_nonnegative_integer(
            sample["mem_available_bytes"], "recovery MemAvailable"
        )
        if timestamp <= previous_ns:
            raise ValueError("monitor recovery samples are not chronological")
        previous_ns = timestamp
        for key in (
            "global_vmstat_available", "cgroup_swap_available", "swap_unchanged",
            "available_memory_safe", "process_sampling_safe",
        ):
            if not isinstance(sample[key], bool):
                raise ValueError("monitor recovery boolean evidence is invalid")
        for key in ("group_pids", "descendant_pids"):
            if not isinstance(sample[key], list) or any(
                isinstance(pid, bool) or not isinstance(pid, int) or pid < 0
                for pid in sample[key]
            ):
                raise ValueError("monitor recovery PID evidence is invalid")
        expected_available_safe = available >= floor
        if sample["available_memory_safe"] is not expected_available_safe:
            raise ValueError("monitor recovery available-memory safety flag is contradictory")
        expected_process_sampling_safe = timestamp not in sampling_failure_ns
        if sample["process_sampling_safe"] is not expected_process_sampling_safe:
            raise ValueError("monitor recovery process-sampling safety flag is contradictory")
        if sample["global_vmstat_available"] is not True:
            raise ValueError("monitor recovery global swap evidence is unavailable")
        expected_swap_unchanged = (
            sample["global_vmstat_available"] is True
            and (not cgroup_required or sample["cgroup_swap_available"] is True)
            and global_swap_safe and cgroup_swap_safe
        )
        if sample["swap_unchanged"] is not expected_swap_unchanged:
            raise ValueError("monitor recovery swap safety flag is contradictory")
        safe = (
            sample["global_vmstat_available"] is True
            and sample["cgroup_swap_available"] is cgroup_required
            and sample["swap_unchanged"] is True
            and sample["available_memory_safe"] is True
            and sample["process_sampling_safe"] is True
            and available >= floor
            and not sample["group_pids"] and not sample["descendant_pids"]
            and report.get("vmstat_stopped") is True
            and report.get("monitor_helpers_stopped") is True
        )
        computed_streak = computed_streak + 1 if safe else 0
        if sample["safe_streak"] != computed_streak:
            raise ValueError("monitor recovery safe streak is contradictory")
    if (
        safe_count != computed_streak or safe_count != 2
        or samples[-2]["safe_streak"] != 1 or samples[-1]["safe_streak"] != 2
        or report.get("recovery_gate_passed") is not True
        or report.get("remaining_group_pids") != samples[-1]["group_pids"]
        or report.get("remaining_descendant_pids") != samples[-1]["descendant_pids"]
        or report.get("process_group_exited") is not True
        or report.get("descendants_exited") is not True
    ):
        raise ValueError("monitor recovery terminal evidence is contradictory")
    first_recovery_ns = int(samples[0]["monotonic_ns"])
    last_recovery_ns = int(samples[-1]["monotonic_ns"])
    process_snapshots = report["process_snapshots"]
    overlapping_snapshots = [
        snapshot for snapshot in process_snapshots
        if first_recovery_ns <= int(snapshot["monotonic_ns"]) <= last_recovery_ns
    ]
    post_recovery_snapshots = [
        snapshot for snapshot in process_snapshots
        if int(snapshot["monotonic_ns"]) > last_recovery_ns
    ]
    if first_snapshot_ns >= first_recovery_ns or overlapping_snapshots:
        raise ValueError("monitor child/recovery snapshot chronology is contradictory")
    if post_recovery_snapshots:
        if (
            len(post_recovery_snapshots) != 1
            or post_recovery_snapshots[0] is not process_snapshots[-1]
            or post_recovery_snapshots[0]["processes"] != []
            or int(post_recovery_snapshots[0]["monotonic_ns"]) != last_snapshot_ns
        ):
            raise ValueError("monitor post-recovery bookend snapshot is contradictory")
    elif last_snapshot_ns >= first_recovery_ns:
        raise ValueError("monitor child/recovery snapshot chronology is contradictory")
    earliest = report.get("earliest_observed_event")
    if earliest is not None:
        earliest_ns = int(earliest["monotonic_ns"])
        if not first_snapshot_ns <= earliest_ns < first_recovery_ns:
            raise ValueError("monitor earliest event/recovery chronology is contradictory")

    environment = report.get("environment_process_snapshots")
    if not isinstance(environment, dict) or set(environment) != {"before", "after"}:
        raise ValueError("monitor environment snapshot schema is invalid")
    for phase in ("before", "after"):
        rows = environment[phase]
        if not isinstance(rows, list) or not rows:
            raise ValueError("monitor environment snapshots are incomplete")
        for row in rows:
            _validate_process_row(row, environment=True)


def _validate_task5_signals(report: Mapping, status: str) -> None:
    signals = report.get("signals")
    if not isinstance(signals, list):
        raise ValueError("monitor signal evidence is malformed")
    term_records: list[Mapping] = []
    kill_records: list[Mapping] = []
    previous_ns = -1
    for record in signals:
        if not isinstance(record, dict):
            raise ValueError("monitor controlled signal evidence is malformed")
        name = record.get("signal")
        scope = record.get("scope")
        timestamp = _strict_nonnegative_integer(
            record.get("monotonic_ns"), "controlled signal timestamp"
        )
        if timestamp < previous_ns:
            raise ValueError("monitor controlled signal chronology is invalid")
        previous_ns = timestamp
        if name == "SIGTERM" and scope == "tracked_tree":
            term_records.append(record)
        elif name == "SIGKILL" and scope == "survivors":
            kill_records.append(record)
        else:
            raise ValueError("monitor controlled signal scope/name is invalid")
        if "pids" in record:
            pids = record["pids"]
            if (
                not isinstance(pids, list) or not pids
                or any(isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0
                       for pid in pids)
                or len(set(pids)) != len(pids)
            ):
                raise ValueError("monitor controlled signal PID evidence is invalid")
    term_flag = report.get("sigterm_sent")
    kill_flag = report.get("sigkill_sent")
    if (
        not isinstance(term_flag, bool) or not isinstance(kill_flag, bool)
        or term_flag is not bool(term_records)
        or kill_flag is not bool(kill_records)
    ):
        raise ValueError("monitor controlled signal flags contradict records")
    if status == "SUCCESS":
        if signals or term_flag or kill_flag:
            raise ValueError("successful monitor contains controlled signals")
        return
    if len(term_records) > 1 or len(kill_records) > 1:
        raise ValueError("monitor contains duplicate controlled signals")
    if kill_records and not term_records:
        raise ValueError("monitor SIGKILL lacks preceding SIGTERM")
    if status == "RESOURCE_LIMIT_RSS" and len(term_records) != 1:
        raise ValueError("RSS cutoff requires exactly one SIGTERM")
    if status == "RESOURCE_INVALID_SWAP" and signals and report.get(
        "child_launch_attempted"
    ) is not True:
        raise ValueError("pre-launch swap invalidity cannot contain child signals")
    if not signals:
        return

    recovery = report.get("recovery_samples")
    if not isinstance(recovery, list) or not recovery:
        raise ValueError("controlled signals lack recovery timeline evidence")
    first_recovery_ns = _strict_nonnegative_integer(
        recovery[0].get("monotonic_ns") if isinstance(recovery[0], dict) else None,
        "first recovery timestamp",
    )
    trigger = (
        report.get("primary_event")
        if status == "RESOURCE_LIMIT_RSS"
        else report.get("earliest_observed_event")
    )
    if not isinstance(trigger, dict):
        raise ValueError("controlled signals lack an authoritative trigger event")
    trigger_ns = _strict_nonnegative_integer(
        trigger.get("monotonic_ns"), "resource trigger timestamp"
    )
    term_ns = int(term_records[0]["monotonic_ns"])
    if not trigger_ns <= term_ns < first_recovery_ns:
        raise ValueError("SIGTERM is outside the resource-to-recovery timeline")
    if kill_records:
        kill_ns = int(kill_records[0]["monotonic_ns"])
        if kill_ns - term_ns < 2_000_000_000:
            raise ValueError("SIGKILL violates Task 5's two-second grace")
        if kill_ns >= first_recovery_ns:
            raise ValueError("SIGKILL is not before recovery")


def validate_monitor_report(report: Mapping, expected_cap_bytes: int | None = None) -> str:
    status = report.get("primary_status")
    if status not in MONITOR_STATUSES:
        raise ValueError(f"monitor primary status is invalid: {status}")
    if not isinstance(report.get("events"), list):
        raise ValueError("monitor events evidence is missing")
    if not isinstance(report.get("secondary_evidence"), list):
        raise ValueError("monitor secondary evidence is missing")
    if expected_cap_bytes is not None:
        if report.get("rss_cap_bytes") != expected_cap_bytes:
            raise ValueError("monitor RSS cap identity mismatch")
        if report.get("rss_limit_scope") != "start_time_qualified_tracked_child_tree":
            raise ValueError("monitor RSS scope identity mismatch")
        expected_exit = {
            "SUCCESS": 0, "RESOURCE_LIMIT_RSS": 0,
            "RESOURCE_INVALID_SWAP": 3, "FAILED_UNEXPECTED": 2,
        }[status]
        if report.get("monitor_exit_code") != expected_exit:
            raise ValueError("monitor exit semantics mismatch")
        required_fields = (
            "maximum_process_tree_rss_bytes", "last_process_tree_rss_bytes",
            "swap_evidence", "signals", "process_group_exited",
            "descendants_exited", "vmstat_stopped", "monitor_helpers_stopped",
            "recovery_gate_passed", "recovery_safe_sample_count",
            "recovery_samples", "process_snapshots", "environment_process_snapshots",
        )
        if any(field not in report for field in required_fields):
            raise ValueError("monitor full report schema is incomplete")
        maximum_tree_rss = _strict_nonnegative_integer(
            report.get("maximum_process_tree_rss_bytes"), "maximum tree RSS"
        )
        last_tree_rss = _strict_nonnegative_integer(
            report.get("last_process_tree_rss_bytes"), "last tree RSS"
        )
        if last_tree_rss > maximum_tree_rss:
            raise ValueError("monitor last tree RSS exceeds maximum tree RSS")
        first_snapshot_ns, last_snapshot_ns = _validate_task5_process_snapshots(
            report, expected_cap_bytes, str(status)
        )
        for event in report["events"]:
            if (
                not isinstance(event, dict)
                or not isinstance(event.get("monotonic_ns"), int)
                or event.get("classification") not in MONITOR_STATUSES
            ):
                raise ValueError("monitor event schema is invalid")
        monotonic_values = [event["monotonic_ns"] for event in report["events"]]
        if monotonic_values != sorted(monotonic_values):
            raise ValueError("monitor event chronology is invalid")
        earliest = report.get("earliest_observed_event")
        expected_earliest = report["events"][0] if report["events"] else None
        if earliest != expected_earliest:
            raise ValueError("monitor earliest effective event mismatch")
        expected_chronological = (
            earliest["classification"] if earliest is not None else "SUCCESS"
        )
        if report.get("chronological_primary_status") != expected_chronological:
            raise ValueError("monitor chronological effective status mismatch")
        primary = report.get("primary_event")
        if primary is not None and primary not in report["events"]:
            raise ValueError("monitor primary event is not authenticated by events")
        if status == "SUCCESS" and primary is not None:
            raise ValueError("successful monitor has a primary event")
        if status in {"RESOURCE_LIMIT_RSS", "RESOURCE_INVALID_SWAP"} and (
            not isinstance(primary, dict) or primary.get("classification") != status
        ):
            raise ValueError("monitor resource effective status/event mismatch")
        expected_secondary = [event for event in report["events"] if event != primary]
        if report.get("secondary_evidence") != expected_secondary:
            raise ValueError("monitor secondary evidence does not match event chronology")
        if status != "RESOURCE_INVALID_SWAP" and report.get("recovery_gate_passed") is not True:
            raise ValueError("monitor recovery gate did not pass")
        if report.get("recovery_gate_passed") is True and (
            report.get("process_group_exited") is not True
            or report.get("descendants_exited") is not True
            or report.get("vmstat_stopped") is not True
            or report.get("monitor_helpers_stopped") is not True
            or int(report.get("recovery_safe_sample_count", 0)) < 2
            or len(report.get("recovery_samples", [])) < 2
        ):
            raise ValueError("monitor recovery evidence is incomplete")
        _validate_task5_signals(report, str(status))
        if status != "RESOURCE_INVALID_SWAP":
            _validate_task5_recovery(
                report, expected_cap_bytes, first_snapshot_ns, last_snapshot_ns
            )
    if status != "RESOURCE_INVALID_SWAP" and report.get("recovery_gate_passed") is not True:
        raise ValueError("monitor recovery gate did not pass")
    if status == "SUCCESS" and report.get("events"):
        raise ValueError("successful monitor report contains resource/crash events")
    if status == "RESOURCE_LIMIT_RSS":
        kinds = {str(event.get("kind")) for event in report["events"]}
        invalid_kinds = {
            "process_swap", "global_swap", "cgroup_swap",
            "global_swap_evidence_unavailable", "cgroup_swap_evidence_unavailable",
        }
        if "rss_limit" not in kinds or kinds & invalid_kinds:
            raise ValueError("RSS cutoff lacks exclusive rss_limit evidence")
        if report.get("sigterm_sent") is not True:
            raise ValueError("RSS cutoff lacks controlled SIGTERM evidence")
        if report.get("unexpected_reasons", []) or report.get("cleanup_errors", []):
            raise ValueError("RSS cutoff contains fatal reasons or cleanup errors")
        if expected_cap_bytes is not None:
            maximum_tree_rss = _strict_nonnegative_integer(
                report.get("maximum_process_tree_rss_bytes"), "maximum tree RSS"
            )
            primary_rss = _strict_nonnegative_integer(
                report["primary_event"].get("rss_bytes"), "primary RSS event value"
            )
            primary_cap = _strict_nonnegative_integer(
                report["primary_event"].get("rss_cap_bytes"), "primary RSS event cap"
            )
            if (
                maximum_tree_rss <= expected_cap_bytes
                or primary_rss <= expected_cap_bytes
                or primary_rss > maximum_tree_rss
                or primary_cap != expected_cap_bytes
            ):
                raise ValueError("RSS cutoff does not reconcile with the authoritative cap")
        swap = report.get("swap_evidence")
        try:
            process_swap = swap["process_tree"]["maximum_vm_swap_bytes"]
            pswpin = swap["global_vmstat"]["pswpin_delta_pages"]
            pswpout = swap["global_vmstat"]["pswpout_delta_pages"]
            cgroup_initial = swap["cgroup"]["initial_swap_bytes"]
            cgroup_maximum = swap["cgroup"]["maximum_swap_bytes"]
        except (KeyError, TypeError) as error:
            raise ValueError("RSS cutoff lacks complete zero swap evidence") from error
        full_evidence_invalid = False
        if expected_cap_bytes is not None:
            _validate_task5_cgroup_swap(
                swap.get("cgroup"), report.get("recovery_samples")
            )
            global_swap = swap.get("global_vmstat", {})
            process_tree = swap.get("process_tree", {})
            full_evidence_invalid = (
                process_tree.get("last_vm_swap_bytes") != 0
                or process_tree.get("authoritative") is not True
                or global_swap.get("initial_available") is not True
                or global_swap.get("last_available") is not True
            )
        if process_swap != 0 or pswpin != 0 or pswpout != 0 or full_evidence_invalid:
            raise ValueError("RSS cutoff requires zero swap evidence")
        if expected_cap_bytes is None and (
            cgroup_initial is not None and cgroup_maximum != cgroup_initial
        ):
            raise ValueError("RSS cutoff requires zero swap delta evidence")
    if status == "RESOURCE_INVALID_SWAP":
        swap_kinds = {
            "process_swap", "global_swap", "cgroup_swap",
            "global_swap_evidence_unavailable", "cgroup_swap_evidence_unavailable",
        }
        if not any(event.get("kind") in swap_kinds for event in report["events"]):
            raise ValueError("swap-invalid monitor report lacks swap event")
    if expected_cap_bytes is not None and status == "SUCCESS":
        if (
            report.get("child_exit_status") != 0
            or report.get("required_outputs_landed") is not True
            or report.get("child_launch_attempted") is not True
            or not isinstance(report.get("required_outputs"), list)
            or not report.get("required_outputs")
            or not all(
                isinstance(path, str) and path for path in report["required_outputs"]
            )
        ):
            raise ValueError("successful monitor child/output semantics mismatch")
        if (
            not isinstance(report.get("maximum_process_tree_rss_bytes"), int)
            or report["maximum_process_tree_rss_bytes"] > expected_cap_bytes
            or report["maximum_process_tree_rss_bytes"] < 0
        ):
            raise ValueError("successful monitor authoritative tree RSS exceeds cap")
        if report.get("signals") != [] or report.get("sigterm_sent") is not False or report.get(
            "sigkill_sent"
        ) is not False:
            raise ValueError("successful monitor contains controlled signal evidence")
        if report.get("unexpected_reasons", []) or report.get("cleanup_errors", []):
            raise ValueError("successful monitor contains fatal reasons or cleanup errors")
        swap = report.get("swap_evidence", {})
        process_tree = swap.get("process_tree", {})
        global_swap = swap.get("global_vmstat", {})
        cgroup_swap = swap.get("cgroup", {})
        _validate_task5_cgroup_swap(
            cgroup_swap, report.get("recovery_samples")
        )
        if (
            process_tree.get("maximum_vm_swap_bytes") != 0
            or process_tree.get("last_vm_swap_bytes") != 0
            or process_tree.get("authoritative") is not True
            or global_swap.get("initial_available") is not True
            or global_swap.get("last_available") is not True
            or global_swap.get("pswpin_delta_pages") != 0
            or global_swap.get("pswpout_delta_pages") != 0
        ):
            raise ValueError("successful monitor swap evidence is nonzero or unavailable")
    return str(status)


CHILD_CATALOG = "orchestrator_checksums.json"
CHILD_MANIFEST = "orchestrator_result_manifest.json"
REQUIRED_CHILD_ARTIFACTS = (
    "completion_status.json", "run_config.json", "workload_reference.json",
    "config.yaml", "environment.json", "resource_preflight.json",
    "trial_budgets.csv", "raw/checkpoint_metrics.csv",
    "raw/checkpoint_metrics.jsonl", "aggregated/final_checkpoint_summary.csv",
    "tuning/all_trials.csv", "tuning/selected_params.csv",
    "tuning/selected_params.json", "tuning/tuning_report.md",
)


def _child_payload_catalog(child: Path) -> dict[str, dict[str, object]]:
    catalog = checksum_tree(child)
    catalog.pop(CHILD_CATALOG, None)
    catalog.pop(CHILD_MANIFEST, None)
    return catalog


def seal_child_result(child: Path, expected: Mapping[str, object]) -> None:
    child = Path(child)
    catalog = _child_payload_catalog(child)
    atomic_json(child / CHILD_CATALOG, catalog)
    atomic_json(child / CHILD_MANIFEST, {
        "format_version": 1,
        "method": expected["method"], "seed": expected["seed"],
        "scale": expected["scale"], "frozen_commit": expected["frozen_commit"],
        "checksum_catalog_sha256": sha256_file(child / CHILD_CATALOG),
        "performance_path": "raw/checkpoint_metrics.csv",
    })


def _validate_child_catalog(child: Path, expected: Mapping[str, object]) -> None:
    catalog_path = child / CHILD_CATALOG
    manifest_path = child / CHILD_MANIFEST
    if not catalog_path.is_file() or not manifest_path.is_file():
        raise ValueError("child catalog or result manifest is missing")
    catalog = _load_json(catalog_path)
    manifest = _load_json(manifest_path)
    if manifest != {
        "format_version": 1,
        "method": expected["method"], "seed": expected["seed"],
        "scale": expected["scale"], "frozen_commit": expected["frozen_commit"],
        "checksum_catalog_sha256": sha256_file(catalog_path),
        "performance_path": "raw/checkpoint_metrics.csv",
    }:
        raise ValueError("child result manifest identity mismatch")
    validate_checksum_tree(child, catalog)
    if _child_payload_catalog(child) != catalog:
        raise ValueError("child checksum catalog is incomplete")
    repeat_raw = f"raw/repeat_01/{expected['method']}.jsonl"
    repeat_manifest = f"{repeat_raw}.manifest.json"
    required = set(REQUIRED_CHILD_ARTIFACTS) | {repeat_raw, repeat_manifest}
    if not required.issubset(catalog):
        missing = sorted(required - set(catalog))
        raise ValueError(f"child required Task 4 artifact tree is incomplete: {missing}")


def _validate_child_performance(child: Path, expected: Mapping[str, object]) -> None:
    _validate_task4_metrics(
        child / "raw" / "checkpoint_metrics.csv",
        method=str(expected["method"]), seed=int(expected["seed"]),
        scale=int(expected["scale"]), frozen_commit=str(expected["frozen_commit"]),
    )


def _load_frozen_python_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, Path(path))
    if spec is None or spec.loader is None:
        raise ValueError(f"cannot load frozen Task 4 validator: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_json_value(path: Path) -> object:
    try:
        with Path(path).open(encoding="utf-8") as source:
            return json.load(source)
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot parse Task 4 JSON evidence {path}: {error}") from error


def _read_jsonl(path: Path, label: str) -> list[dict]:
    rows: list[dict] = []
    try:
        with Path(path).open(encoding="utf-8") as source:
            for number, line in enumerate(source, 1):
                try:
                    value = json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(
                        f"Task 4 {label} JSONL line {number} is malformed"
                    ) from error
                if not isinstance(value, dict):
                    raise ValueError(
                        f"Task 4 {label} JSONL line {number} is not an object"
                    )
                rows.append(value)
    except OSError as error:
        raise ValueError(f"Task 4 {label} JSONL is unreadable") from error
    if not rows:
        raise ValueError(f"Task 4 {label} JSONL is empty")
    return rows


def _csv_scalar(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, (dict, list)):
        return json.dumps(value, separators=(",", ":"))
    return str(value)


def _task4_tuning_budget_coordinates(
    config: Mapping[str, object], method: str
) -> set[tuple[int, int]]:
    if method not in METHODS:
        raise ValueError("Task 4 tuning method identity is invalid")
    try:
        final_size = int(config["final_size"])
        fixed_ef = int(config["fixed_search_ef"])
        fixed_pool = int(config["fixed_candidate_pool_size"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("Task 4 tuning grid config is malformed") from error
    query_k = int(FROZEN_CONSTANTS["QUERY_K"])
    efs = sorted({fixed_ef, 100, 200, 400, 800, 1600, 3200, 6400})
    pools = sorted({
        fixed_pool, 100, 200, 400, 800, 1600, 3200, 6400, 10000,
    })
    return {
        (ef, pool) for ef in efs for pool in pools
        if query_k <= pool <= final_size and pool <= ef
    }


def _validate_task4_complete_evidence(
    child: Path, config: Mapping[str, object], expected: Mapping[str, object]
) -> None:
    child = Path(child)
    collector = _load_frozen_python_module(
        SCRIPT_DIR / "collect_phase61_online_dynamic.py",
        "phase8_frozen_task4_collector",
    )
    tuner = _load_frozen_python_module(
        SCRIPT_DIR / "tune_phase61_online_dynamic.py",
        "phase8_frozen_task4_tuner",
    )
    aggregator = _load_frozen_python_module(
        SCRIPT_DIR / "../../../analysis/phase61/aggregate_online_dynamic.py",
        "phase8_frozen_task4_aggregator",
    )
    selected_csv = child / "tuning/selected_params.csv"
    try:
        records = collector.validate(dict(config), child / "raw", selected_csv)
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise ValueError(f"Task 4 collector evidence validation failed: {error}") from error
    if not isinstance(records, list) or not records:
        raise ValueError("Task 4 collector returned no records")

    checkpoint_jsonl = _read_jsonl(
        child / "raw/checkpoint_metrics.jsonl", "checkpoint"
    )
    raw_jsonl = _read_jsonl(
        child / "raw/repeat_01" / f"{expected['method']}.jsonl", "method"
    )
    if checkpoint_jsonl != records or raw_jsonl != records:
        raise ValueError("Task 4 collector JSONL records do not reconcile")

    checkpoint_csv = child / "raw/checkpoint_metrics.csv"
    with checkpoint_csv.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        csv_fields = tuple(reader.fieldnames or ())
        csv_rows = list(reader)
    if csv_fields != tuple(collector.ALL_FIELDS) or len(csv_rows) != len(records):
        raise ValueError("Task 4 collector CSV exact schema/count mismatch")
    expected_csv_rows = [{
        field: _csv_scalar(record.get(field)) for field in collector.ALL_FIELDS
    } for record in records]
    if csv_rows != expected_csv_rows:
        raise ValueError("Task 4 collector CSV and JSONL records do not reconcile")

    trial_budget_path = child / "trial_budgets.csv"
    with trial_budget_path.open(newline="", encoding="utf-8") as source:
        budget_reader = csv.DictReader(source)
        if tuple(budget_reader.fieldnames or ()) != (
            "search_ef", "candidate_pool_size"
        ):
            raise ValueError("Task 4 trial budget schema mismatch")
        budget_rows = list(budget_reader)
    budgets: set[tuple[int, int]] = set()
    for row in budget_rows:
        try:
            coordinate = (int(row["search_ef"]), int(row["candidate_pool_size"]))
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("Task 4 trial budget row is malformed") from error
        if (
            coordinate in budgets or coordinate[0] <= 0 or coordinate[1] <= 0
            or coordinate[0] < coordinate[1]
        ):
            raise ValueError("Task 4 trial budget grid is invalid")
        budgets.add(coordinate)
    expected_budgets = _task4_tuning_budget_coordinates(
        config, str(expected["method"])
    )
    if budgets != expected_budgets:
        raise ValueError("Task 4 trial budget grid does not equal the frozen grid")

    all_trials_path = child / "tuning/all_trials.csv"
    try:
        trials = tuner.load_rows([all_trials_path])
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise ValueError(f"Task 4 tuning trials are invalid: {error}") from error
    tune_method = "winfilter" if expected["method"] == "winfilter-p1" else expected["method"]
    if (
        not trials
        or any(row["method"] != tune_method for row in trials)
        or any((int(row["ef"]), int(row["pool"])) not in budgets for row in trials)
    ):
        raise ValueError("Task 4 tuning trials do not match method/budget evidence")
    actual_trial_identities = {
        (
            str(row["method"]), row["ratio"], int(row["ef"]),
            int(row["pool"]), int(row["repeat"]),
        )
        for row in trials
    }
    expected_trial_identities = {
        (tune_method, ratio, ef, pool, repeat)
        for ef, pool in expected_budgets
        for ratio in tuner.RATIOS
        for repeat in (1, 2, 3)
    }
    if (
        len(actual_trial_identities) != len(trials)
        or actual_trial_identities != expected_trial_identities
    ):
        raise ValueError("Task 4 tuning trial product is incomplete or has extras")
    try:
        chosen = tuner.select(trials, (tune_method,))
    except (ValueError, KeyError, TypeError) as error:
        raise ValueError(f"Task 4 tuning selection failed: {error}") from error
    selected_json = _load_json_value(child / "tuning/selected_params.json")
    normalized_chosen = [{
        key: format(value, "f") if value.__class__.__name__ == "Decimal" else value
        for key, value in row.items()
    } for row in chosen]
    if selected_json != normalized_chosen:
        raise ValueError("Task 4 selected tuning JSON does not reconcile with trials")
    with selected_csv.open(newline="", encoding="utf-8") as source:
        selected_reader = csv.DictReader(source)
        selected_rows = list(selected_reader)
    expected_selected = [{
        "method": str(row["method"]), "range_ratio": str(row["ratio"]),
        "search_ef": str(row["ef"]), "candidate_pool_size": str(row["pool"]),
        "target_reached": str(row["target_reached"]).lower(),
    } for row in normalized_chosen]
    if selected_rows != expected_selected:
        raise ValueError("Task 4 selected tuning CSV/JSON mismatch")
    if (child / "tuning/tuning_report.md").stat().st_size <= 0:
        raise ValueError("Task 4 tuning report is empty")

    expected_summaries = aggregator.aggregate_queries(csv_rows)
    final_size = int(expected["scale"])
    expected_final = [
        row for row in expected_summaries if int(row["current_size"]) == final_size
    ]
    final_path = child / "aggregated/final_checkpoint_summary.csv"
    with final_path.open(newline="", encoding="utf-8") as source:
        final_reader = csv.DictReader(source)
        final_fields = list(final_reader.fieldnames or ())
        final_rows = list(final_reader)
    if not expected_final or final_fields != list(expected_final[0]):
        raise ValueError("Task 4 final summary schema does not match aggregator")
    normalized_final = [{key: _csv_scalar(value) for key, value in row.items()}
                        for row in expected_final]
    if final_rows != normalized_final:
        raise ValueError("Task 4 final summary does not reconcile with batch 15 raw metrics")


def validate_completed_child(
    child: Path, monitor_path: Path, expected: Mapping[str, object]
) -> None:
    completion = _load_json(Path(child) / "completion_status.json")
    config = _load_json(Path(child) / "run_config.json")
    reference = _load_json(Path(child) / "workload_reference.json")
    monitor = _load_json(monitor_path)
    if completion.get("completion_status") != "SUCCESS":
        raise ValueError("child completion schema is not successful")
    expected_cap = expected.get("rss_cap_bytes")
    if not isinstance(expected_cap, int):
        raise ValueError("expected child RSS cap identity is missing")
    if validate_monitor_report(monitor, expected_cap) != "SUCCESS":
        raise ValueError("completed child monitor status is not SUCCESS")
    _validate_child_catalog(Path(child), expected)
    scale = int(expected["scale"])
    initial, batch = SCHEDULES[scale]
    if (
        config.get("format_version") != 2
        or config.get("result_schema_version") != "phase7-online-v1"
        or config.get("git_commit") != expected.get("frozen_commit")
        or config.get("raw_record_git_commit") != expected.get("frozen_commit")
        or config.get("repeat_seeds") != [expected.get("seed")]
        or config.get("raw_record_repeat_seeds") != [expected.get("seed")]
        or config.get("methods") != [expected.get("method")]
        or config.get("initial_size") != initial
        or config.get("batch_size") != batch
        or config.get("final_size") != scale
        or config.get("checkpoint_sizes") != list(range(initial, scale + 1, batch))
        or config.get("range_ratios") != [0.01, 0.08, 0.64]
        or config.get("budget_modes") != ["fixed", "recall_matched"]
        or config.get("groundtruth_sha256") != expected.get("groundtruth_sha256")
    ):
        raise ValueError("child result schema mismatch")
    if (
        config.get("fixed_search_ef") != 200
        or config.get("fixed_candidate_pool_size") != 100
        or config.get("test_query_count") != 1000
    ):
        raise ValueError("child fixed protocol schema mismatch")
    if config.get("workload_manifest_sha256") != expected.get("workload_manifest_sha256"):
        raise ValueError("child workload manifest identity mismatch")
    if Path(str(reference.get("source", ""))).resolve() != Path(
        str(expected.get("shared_source", ""))
    ).resolve():
        raise ValueError("child external workload source mismatch")
    for key in ("workload_manifest_sha256", "checksum_catalog_sha256"):
        if reference.get(key) != expected.get(key):
            raise ValueError(f"child external workload {key} mismatch")
    if reference.get("groundtruth_sha256") != expected.get("groundtruth_sha256"):
        raise ValueError("child external workload groundtruth identity mismatch")
    _validate_child_performance(Path(child), expected)
    _validate_task4_complete_evidence(Path(child), config, expected)


def execute_coordinate(
    result_root: Path,
    coordinate: tuple[str, int, int],
    matrix: dict[tuple[str, int, int], dict],
    expected_child: Mapping[str, object],
    launcher: Callable[[Path, Path], Mapping],
    *,
    shared_workload_root: Path | None = None,
) -> str:
    method, scale, seed = coordinate
    if shared_workload_root is not None:
        validate_result_owned_paths(result_root, shared_workload_root)
    attempt = create_attempt_directory(result_root, method, scale, seed)
    child_staging = attempt / "child_result"
    monitor_path = attempt / "monitor_report.json"
    try:
        report = dict(launcher(attempt, child_staging))
    except BaseException as error:
        report = {
            "primary_status": "FAILED_UNEXPECTED",
            "events": [{"kind": "orchestrator_launcher_exception", "error": str(error)}],
            "secondary_evidence": [],
            "recovery_gate_passed": False,
        }
    report["orchestrator_coordinate"] = {
        "method": method, "scale": scale, "scale_slug": scale_slug(scale),
        "seed": seed,
    }
    report["orchestrator_input_identity"] = {
        key: expected_child.get(key) for key in (
            "frozen_commit", "rss_cap_bytes", "workload_manifest_sha256",
            "checksum_catalog_sha256", "groundtruth_sha256",
        )
    }
    atomic_json(monitor_path, report)
    try:
        status = validate_monitor_report(
            report, int(expected_child["rss_cap_bytes"])
        )
    except ValueError:
        status = "FAILED_UNEXPECTED"
    if status == "SUCCESS":
        try:
            seal_child_result(child_staging, expected_child)
            validate_completed_child(child_staging, monitor_path, expected_child)
            canonical = (
                Path(result_root) / "child_runs" / scale_slug(scale) / method
                / f"seed_{seed}"
            )
            if shared_workload_root is not None:
                validate_result_owned_paths(result_root, shared_workload_root)
            if canonical.exists():
                raise ValueError(f"canonical child already exists: {canonical}")
            canonical.parent.mkdir(parents=True, exist_ok=True)
            os.replace(child_staging, canonical)
        except (OSError, ValueError) as error:
            status = "FAILED_UNEXPECTED"
            report["orchestrator_validation_error"] = str(error)
            report["task5_primary_status"] = "SUCCESS"
            atomic_json(monitor_path, report)
    record_attempt_result(matrix, coordinate, status, str(monitor_path.resolve()))
    return status


def write_status_files(result_root: Path, matrix: Mapping, mode: str) -> None:
    ordered = [
        matrix[(method, scale, seed)] for scale in ALL_SCALES
        for method in METHODS for seed in SEEDS
    ]
    rows = [row for row in ordered if row.get("Status") in TERMINAL_STATUSES]
    _atomic_csv(Path(result_root) / "run_status.csv", RUN_STATUS_FIELDS, rows)
    pilot_rows = [
        matrix[(method, scale, 2025)] for scale in SCALES for method in METHODS
        if matrix[(method, scale, 2025)].get("Status") in TERMINAL_STATUSES
    ]
    _atomic_csv(
        Path(result_root) / "pilot_scaling_status.csv", RUN_STATUS_FIELDS, pilot_rows
    )
    schedule_fields = ("Scale", "ScaleSlug", "Method", "Seed", "Mode", "ScheduleState")
    schedule_rows = [{
        "Scale": row["Scale"], "ScaleSlug": row["ScaleSlug"],
        "Method": row["Method"], "Seed": row["Seed"], "Mode": mode,
        "ScheduleState": (
            "TERMINAL" if row.get("Status") in TERMINAL_STATUSES
            else "NOT_YET_ATTEMPTED"
        ),
    } for row in ordered]
    _atomic_csv(Path(result_root) / "scheduling_status.csv", schedule_fields, schedule_rows)


def _write_status_files(result_root: Path, matrix: Mapping, mode: str = "pilot") -> None:
    write_status_files(result_root, matrix, mode)


def _parse_bool(value: object) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes"}


def _load_status_matrix(path: Path) -> dict[tuple[str, int, int], dict]:
    matrix = initial_state_matrix()
    if not path.is_file():
        return matrix
    with path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        if tuple(reader.fieldnames or ()) != RUN_STATUS_FIELDS:
            raise ValueError("run_status.csv schema mismatch")
        seen = set()
        for raw in reader:
            coordinate = (raw["Method"], int(raw["Scale"]), int(raw["Seed"]))
            if coordinate not in matrix or coordinate in seen:
                raise ValueError("run_status.csv coordinate set is invalid")
            if raw.get("Status") not in TERMINAL_STATUSES:
                raise ValueError("run_status.csv contains a nonterminal status")
            if raw.get("ScaleSlug") != scale_slug(coordinate[1]):
                raise ValueError("run_status.csv scale slug mismatch")
            if raw.get("Attempted") not in {"True", "False"}:
                raise ValueError("run_status.csv Attempted is not explicit boolean")
            if not raw.get("ResultSource") or not raw.get("EvidencePath"):
                raise ValueError("run_status.csv evidence/source is incomplete")
            seen.add(coordinate)
            matrix[coordinate] = {
                **raw,
                "Scale": int(raw["Scale"]),
                "Seed": int(raw["Seed"]),
                "Attempted": _parse_bool(raw["Attempted"]),
            }
            validate_status_row(matrix[coordinate])
    return matrix


def _pid_entry_vanished(candidate: Path) -> bool:
    try:
        Path(candidate).stat()
        return False
    except FileNotFoundError:
        return True
    except OSError as error:
        if error.errno == errno.ENOENT:
            return True
        raise ValueError(
            f"process PID directory is unreadable: {candidate}: {error}"
        ) from error


def _process_snapshot(proc_root: Path = Path("/proc")) -> list[dict]:
    rows = []
    if not proc_root.is_dir():
        raise ValueError(f"process filesystem is unavailable: {proc_root}")
    for candidate in proc_root.iterdir():
        if not candidate.name.isdigit():
            continue
        try:
            stat_fields = (candidate / "stat").read_text(encoding="utf-8").split()
            status_text = (candidate / "status").read_text(encoding="utf-8")
            command = (candidate / "cmdline").read_bytes().replace(b"\0", b" ").decode(
                errors="replace"
            ).strip()
            if not status_text.strip() or "Name:" not in status_text or "State:" not in status_text:
                raise ValueError("process status is incomplete")
            if not command and len(stat_fields) > 1:
                command = f"[kernel:{stat_fields[1].strip('()')}]"
            rows.append({
                "pid": int(candidate.name),
                "ppid": int(stat_fields[3]),
                "pgid": int(stat_fields[4]),
                "command": command,
            })
        except FileNotFoundError as error:
            if _pid_entry_vanished(candidate):
                continue
            raise ValueError(
                f"process snapshot unreadable for persistent PID {candidate.name}: {error}"
            ) from error
        except OSError as error:
            if error.errno == errno.ENOENT:
                if _pid_entry_vanished(candidate):
                    continue
                raise ValueError(
                    f"process snapshot unreadable for persistent PID {candidate.name}: {error}"
                ) from error
            raise ValueError(
                f"process snapshot unreadable for PID {candidate.name}: {error}"
            ) from error
        except (IndexError, ValueError) as error:
            raise ValueError(
                f"process snapshot malformed for PID {candidate.name}: {error}"
            ) from error
    return sorted(rows, key=lambda row: row["pid"])


def _require_idle_snapshot(snapshot: Sequence[Mapping]) -> None:
    if not snapshot:
        raise ValueError("process snapshot is empty or unreadable")
    if any(not str(row.get("command", "")).strip() for row in snapshot):
        raise ValueError("process snapshot contains an unauditable empty command")
    benchmark_tokens = (
        "run_online_dynamic_method", "tune_online_dynamic_method",
        "generate_online_dynamic_workload", "collect_phase61_online_dynamic.py",
        "run_online_dynamic_multifilter", "tune_online_dynamic_multifilter",
        "run_phase8_scalability_formal.py", "monitor_phase8_scalability_process.py",
    )
    current = os.getpid()
    conflicts = [
        row for row in snapshot
        if row.get("pid") != current
        and any(token in str(row.get("command", "")) for token in benchmark_tokens)
    ]
    if conflicts:
        raise ValueError(f"WSL is not idle; scalability processes found: {conflicts}")


def validate_no_orphan_child_runs(
    result_root: Path, matrix: Mapping[tuple[str, int, int], Mapping]
) -> None:
    root = Path(result_root) / "child_runs"
    if not root.exists():
        return
    referenced = {
        (
            Path(result_root) / "child_runs" / scale_slug(scale) / method
            / f"seed_{seed}"
        ).resolve()
        for (method, scale, seed), row in matrix.items()
        if scale in SCALES and row.get("Status") == "SUCCESS"
        and row.get("ResultSource") == "child_run"
    }
    observed = {
        path.resolve()
        for path in root.glob("*/*/seed_*") if path.is_dir()
    }
    orphans = sorted(str(path) for path in observed - referenced)
    missing = sorted(str(path) for path in referenced - observed)
    if orphans:
        raise ValueError(f"orphan/unreferenced canonical child_runs detected: {orphans}")
    if missing:
        raise ValueError(f"referenced canonical child_runs are missing: {missing}")


def _load_workload_preparer(path: Path):
    spec = importlib.util.spec_from_file_location(
        "phase8_scalability_workload_semantic_validator", Path(path)
    )
    if spec is None or spec.loader is None:
        raise ValueError(f"cannot load workload semantic validator: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    if not callable(getattr(module, "validate_existing_shared", None)):
        raise ValueError("workload preparer lacks validate_existing_shared")
    return module


def _validate_inputs(
    scale_root: Path, shared_root: Path, workload_preparer: Path | None = None
) -> dict[str, dict]:
    preparer = _load_workload_preparer(workload_preparer) if workload_preparer else None
    identities: dict[str, dict] = {}
    for scale in ALL_SCALES:
        identities[scale_slug(scale)] = _canonical_scale_shared_identity(
            scale_root, shared_root, scale, preparer
        )
    return identities


def _canonical_scale_shared_identity(
    scale_root: Path, shared_root: Path, scale: int, preparer=None
) -> dict[str, dict]:
    slug = scale_slug(scale)
    scale_identity = validate_scale_manifest(scale_root, scale)
    shared_path = Path(shared_root) / slug
    shared_identity = validate_shared_workload(shared_path, scale)
    if preparer is not None:
        completion = _load_json(shared_path / "completion_status.json")
        semantic_identity = completion.get("identity")
        if not isinstance(semantic_identity, dict):
            raise ValueError(f"shared semantic identity is missing: {slug}")
        validated = preparer.validate_existing_shared(shared_path, semantic_identity)
        if validated != completion:
            raise ValueError(f"shared semantic validator result mismatch: {slug}")
        shared_identity["semantic_identity"] = semantic_identity
    validate_scale_shared_identity(scale_identity, shared_identity)
    return {"scale": scale_identity, "shared": shared_identity}


def canonical_scale_shared_identity(
    scale_root: Path, shared_root: Path, workload_preparer: Path, scale: int
) -> dict[str, dict]:
    return _canonical_scale_shared_identity(
        scale_root, shared_root, scale, _load_workload_preparer(workload_preparer)
    )


def _same_input_identity(observed: dict, expected: dict, slug: str) -> None:
    if observed != expected:
        raise ValueError(f"strict resume/input mutation detected for {slug}")


def derive_completion_status(
    matrix: Mapping[tuple[str, int, int], Mapping],
    paused_reason: str,
    pending_selected: Sequence[tuple[str, int, int]],
) -> str:
    if any(row.get("Status") == "FAILED_UNEXPECTED" for row in matrix.values()):
        return "FAILED_UNEXPECTED"
    if paused_reason:
        return "PAUSED"
    if pending_selected:
        return "PARTIAL"
    return "SUCCESS"


def scalability_note_path(note_builder: Path) -> Path:
    return Path(note_builder).resolve().with_name("scalability_complexity_notes.md")


def _seal_scalability_note(result_root: Path, note_path: Path) -> None:
    """Bind the ignored local note to the checksummed analysis audit."""
    root = Path(result_root)
    note = Path(note_path)
    if note.is_symlink() or not note.is_file() or note.stat().st_size == 0:
        raise ValueError("scalability complexity note is missing/empty")
    audit_path = root / "analysis_audit.json"
    audit = _load_json(audit_path)
    audit["complexity_note_output"] = {
        "path": str(note.resolve()),
        "size": note.stat().st_size,
        "sha256": sha256_file(note),
    }
    atomic_json(audit_path, audit)
    catalog = checksum_tree(root)
    for name in CONTROL_FILES:
        catalog.pop(name, None)
    atomic_json(root / "checksums.json", catalog)


def validate_scalability_analysis_outputs(
    result_root: Path, note_path: Path
) -> None:
    root = Path(result_root)
    required = [root / name for name in SCALABILITY_ANALYSIS_TOP_LEVEL]
    required.extend(
        root / "plots" / f"{stem}.{extension}"
        for stem in SCALABILITY_PLOT_STEMS
        for extension in ("svg", "png", "pdf")
    )
    required.append(Path(note_path))
    missing = [str(path) for path in required
               if path.is_symlink() or not path.is_file() or path.stat().st_size == 0]
    if missing:
        raise ValueError(f"scalability analysis outputs are missing/empty: {missing}")
    note = Path(note_path)
    audit = _load_json(root / "analysis_audit.json")
    note_identity = audit.get("complexity_note_output")
    expected_note_identity = {
        "path": str(note.resolve()),
        "size": note.stat().st_size,
        "sha256": sha256_file(note),
    }
    if note_identity != expected_note_identity:
        raise ValueError("scalability complexity note identity mismatch")
    catalog = _load_json(root / "checksums.json")
    if any(name in catalog for name in CONTROL_FILES):
        raise ValueError("scalability analysis checksum catalog includes control files")
    validate_checksum_tree(root, catalog)
    actual = checksum_tree(root)
    for name in CONTROL_FILES:
        actual.pop(name, None)
    if actual != catalog:
        missing = sorted(set(actual) - set(catalog))
        unexpected = sorted(set(catalog) - set(actual))
        changed = sorted(
            name for name in set(actual) & set(catalog)
            if actual[name] != catalog[name]
        )
        raise ValueError(
            "scalability analysis checksum catalog is incomplete: "
            f"missing={missing}, unexpected={unexpected}, changed={changed}"
        )
    required_relatives = {
        path.relative_to(root).as_posix() for path in required[:-1]
        if path.name != "checksums.json"
    }
    if not required_relatives.issubset(catalog):
        raise ValueError("scalability analysis checksum catalog lacks required outputs")


def _analysis_outputs_valid(result_root: Path, note_path: Path) -> bool:
    try:
        validate_scalability_analysis_outputs(result_root, note_path)
    except (OSError, ValueError, KeyError, json.JSONDecodeError):
        return False
    return True


def run_scalability_analysis_pipeline(
    result_root: Path, step2_result_root: Path, source_root: Path,
    aggregator: Path, plotter: Path, note_builder: Path,
) -> str:
    """Run formal-only Task 7 tools once, or validate and reuse sealed outputs."""
    result_root = Path(result_root).resolve()
    note_path = scalability_note_path(note_builder)
    if _analysis_outputs_valid(result_root, note_path):
        return "REUSED"
    stages = (
        (
            "aggregator", Path(aggregator),
            ["--result-root", str(result_root),
             "--step2-result-root", str(Path(step2_result_root).resolve()),
             "--reuse-audit", str(result_root / "scale_100k_reuse_audit.json")],
        ),
        (
            "plotter", Path(plotter),
            ["--result-root", str(result_root)],
        ),
        (
            "note builder", Path(note_builder),
            ["--result-root", str(result_root),
             "--source-root", str(Path(source_root).resolve()),
             "--output", str(note_path)],
        ),
    )
    for label, tool, arguments in stages:
        completed = subprocess.run(
            [sys.executable, str(tool.resolve()), *arguments],
            capture_output=True, text=True, check=False,
        )
        if completed.returncode:
            detail = completed.stderr.strip() or completed.stdout.strip()
            raise ValueError(
                f"scalability analysis {label} exited {completed.returncode}: {detail}"
            )
    _seal_scalability_note(result_root, note_path)
    validate_scalability_analysis_outputs(result_root, note_path)
    return "RAN"


def maybe_run_scalability_analysis(
    mode: str, completion: str, result_root: Path, step2_result_root: Path,
    source_root: Path, aggregator: Path, plotter: Path, note_builder: Path,
) -> str:
    if mode != "formal" or completion != "SUCCESS":
        return "NOT_FORMAL_SUCCESS"
    return run_scalability_analysis_pipeline(
        result_root, step2_result_root, source_root,
        aggregator, plotter, note_builder,
    )


def must_stop_after(status: str) -> bool:
    return status in {"RESOURCE_INVALID_SWAP", "FAILED_UNEXPECTED"}


def completion_exit_code(completion_status: str) -> int:
    if completion_status == "FAILED_UNEXPECTED":
        return 2
    if completion_status == "PAUSED":
        return 3
    return 0


def validate_child_timeout(value: float) -> float:
    value = float(value)
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError("child timeout must be finite positive seconds")
    return value


def _is_relative_to(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


def _stat_is_path_alias(metadata: os.stat_result) -> bool:
    reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
    attributes = int(getattr(metadata, "st_file_attributes", 0))
    return stat.S_ISLNK(metadata.st_mode) or bool(attributes & reparse_flag)


def _reject_existing_alias_components(path: Path, role: str) -> None:
    absolute = Path(os.path.abspath(Path(path)))
    chain = [absolute, *absolute.parents]
    for component in reversed(chain):
        try:
            metadata = component.lstat()
        except FileNotFoundError:
            continue
        except OSError as error:
            raise ValueError(
                f"cannot audit {role} path component: {component}: {error}"
            ) from error
        if _stat_is_path_alias(metadata):
            raise ValueError(
                f"{role} contains a symlink/reparse alias component: {component}"
            )


def _reject_existing_tree_aliases(root: Path, role: str) -> None:
    root = Path(root)
    if not root.exists():
        return
    if not root.is_dir():
        raise ValueError(f"{role} must be a directory when present: {root}")
    pending = [root]
    while pending:
        directory = pending.pop()
        try:
            entries = list(os.scandir(directory))
        except OSError as error:
            raise ValueError(f"cannot audit {role} directory: {directory}: {error}") from error
        for entry in entries:
            path = Path(entry.path)
            try:
                metadata = entry.stat(follow_symlinks=False)
            except OSError as error:
                raise ValueError(f"cannot audit {role} entry: {path}: {error}") from error
            if _stat_is_path_alias(metadata):
                raise ValueError(f"{role} contains a symlink/reparse alias: {path}")
            if stat.S_ISDIR(metadata.st_mode):
                pending.append(path)


RESULT_OWNED_DIRECTORY_NAMES = ("attempts", "child_runs", "imports", "plots")


def _reject_result_tree_aliases(result_root: Path, shared_workload_root: Path) -> None:
    result = Path(result_root)
    shared = Path(shared_workload_root).resolve(strict=False)
    if not result.exists():
        return
    if not result.is_dir():
        raise ValueError(f"result_root must be a directory when present: {result}")
    pending = [result]
    while pending:
        directory = pending.pop()
        try:
            entries = list(os.scandir(directory))
        except OSError as error:
            raise ValueError(f"cannot audit result output directory: {directory}: {error}") from error
        for entry in entries:
            path = Path(entry.path)
            try:
                metadata = entry.stat(follow_symlinks=False)
            except OSError as error:
                raise ValueError(f"cannot audit result output entry: {path}: {error}") from error
            if _stat_is_path_alias(metadata):
                raise ValueError(f"result output contains a symlink/reparse alias: {path}")
            if stat.S_ISDIR(metadata.st_mode):
                if path.resolve(strict=False) == shared:
                    if directory != result or path.name != "shared_workloads":
                        raise ValueError(
                            f"orphan result directory resolves to immutable shared workload: {path}"
                        )
                    continue
                pending.append(path)


def validate_result_owned_paths(result_root: Path, shared_workload_root: Path) -> None:
    raw_result = Path(result_root)
    shared = Path(shared_workload_root).resolve(strict=False)
    for name in RESULT_OWNED_DIRECTORY_NAMES:
        owned = raw_result / name
        _reject_existing_alias_components(owned, f"result-owned {name}")
        resolved = owned.resolve(strict=False)
        if _is_relative_to(resolved, shared) or _is_relative_to(shared, resolved):
            raise ValueError(
                f"result-owned {name} overlaps immutable shared workload: "
                f"{resolved} <-> {shared}"
            )
        _reject_existing_tree_aliases(owned, f"result-owned {name}")
    _reject_result_tree_aliases(raw_result, shared_workload_root)


def validate_protected_paths(result_root: Path, protected_paths: Sequence[Path]) -> None:
    result = Path(result_root).resolve(strict=False)
    for raw in protected_paths:
        protected = Path(raw).resolve(strict=False)
        if _is_relative_to(result, protected) or _is_relative_to(protected, result):
            raise ValueError(
                f"result root overlaps protected path: {result} <-> {protected}"
            )


def validate_result_paths(
    result_root: Path,
    repo: Path,
    protected_paths: Sequence[Path],
    *,
    shared_workload_root: Path | None = None,
) -> None:
    raw_result = Path(result_root)
    result = raw_result.resolve(strict=False)
    repository = Path(repo).resolve(strict=False)
    _reject_existing_alias_components(raw_result, "result_root")
    if _is_relative_to(result, repository):
        designated = tuple(
            (repository / "results" / name).resolve(strict=False)
            for name in (
                "phase8-scalability-formal-001",
                "phase8-scalability-formal-001-v2",
            )
        )
        if result not in designated:
            raise ValueError(
                "repository-local result must be an exact designated root: "
                + ", ".join(str(item) for item in designated)
            )
    elif _is_relative_to(repository, result):
        raise ValueError("external result root contains protected repository")
    if shared_workload_root is not None:
        raw_shared = Path(shared_workload_root)
        _reject_existing_alias_components(raw_shared, "shared_workload_root")
        shared = raw_shared.resolve(strict=False)
        expected_shared = result / "shared_workloads"
        lexical_shared = Path(os.path.abspath(raw_shared))
        lexical_expected = Path(os.path.abspath(raw_result)) / "shared_workloads"
        overlaps = _is_relative_to(result, shared) or _is_relative_to(shared, result)
        exact_nested = shared == expected_shared and lexical_shared == lexical_expected
        if overlaps and not exact_nested:
            raise ValueError(
                "shared_workload_root overlap is not the exact result_root/shared_workloads "
                f"layout: {result} <-> {shared}"
            )
        validate_result_owned_paths(raw_result, raw_shared)
    validate_protected_paths(result, protected_paths)


def _executable_path(command: str) -> Path | None:
    found = shutil.which(command)
    if not found:
        return None
    return Path(found).resolve()


def _git_repo_argument(executable: Path, repo: Path) -> str:
    if executable.suffix.lower() == ".exe" and os.name != "nt":
        completed = subprocess.run(
            ["wslpath", "-w", str(Path(repo).resolve())],
            text=True, capture_output=True, check=False,
        )
        if completed.returncode:
            raise ValueError(f"cannot convert repository path for {executable}")
        return completed.stdout.strip().replace("\\", "/")
    return str(Path(repo).resolve())


def resolve_git_tool(repo: Path, configured: Path | None = None) -> dict[str, str]:
    candidates: list[Path] = []
    if configured is not None:
        candidates.append(Path(configured).resolve())
    for name in ("git", "git.exe"):
        candidate = _executable_path(name)
        if candidate is not None and candidate not in candidates:
            candidates.append(candidate)
    errors = []
    for executable in candidates:
        if not executable.is_file():
            errors.append(f"missing {executable}")
            continue
        try:
            repo_argument = _git_repo_argument(executable, repo)
            completed = subprocess.run(
                [str(executable), "-C", repo_argument, "rev-parse", "HEAD"],
                text=True, capture_output=True, check=False,
            )
            observed = completed.stdout.replace("\r", "").strip()
            if completed.returncode == 0 and len(observed) == 40:
                return {
                    "executable": str(executable),
                    "executable_sha256": sha256_file(executable),
                    "repo_argument": repo_argument,
                }
            errors.append(completed.stderr.replace("\r", "").strip())
        except (OSError, ValueError) as error:
            errors.append(str(error))
    raise ValueError("no verified Git tool for repository: " + "; ".join(errors))


def git_output(tool: Mapping[str, str], *args: str) -> str:
    completed = subprocess.run(
        [tool["executable"], "-C", tool["repo_argument"], *args],
        text=True, capture_output=True, check=False,
    )
    if completed.returncode:
        raise ValueError(
            f"Git command failed ({completed.returncode}): "
            + completed.stderr.replace("\r", "").strip()
        )
    return completed.stdout.replace("\r", "").rstrip("\n")


def digest_catalog(catalog: Mapping[str, str]) -> str:
    encoded = json.dumps(
        dict(sorted(catalog.items())), separators=(",", ":"), sort_keys=True
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _implementation_catalog(repo: Path, paths: Sequence[Path]) -> dict[str, str]:
    root = Path(repo).resolve()
    catalog: dict[str, str] = {}
    for path in paths:
        resolved = Path(path).resolve()
        try:
            relative = resolved.relative_to(root).as_posix()
        except ValueError as error:
            raise ValueError(f"implementation path is outside repository: {path}") from error
        if relative in catalog:
            raise ValueError(f"duplicate implementation path: {relative}")
        catalog[relative] = sha256_file(resolved)
    if not catalog:
        raise ValueError("implementation path catalog cannot be empty")
    return dict(sorted(catalog.items()))


def build_pilot_source_identity(
    repo: Path, git_tool: Mapping[str, str], base_commit: str,
    implementation_paths: Sequence[Path],
) -> dict:
    catalog = _implementation_catalog(repo, implementation_paths)
    return {
        "format_version": 1,
        "pilot_base_commit": base_commit,
        "git_tool": dict(git_tool),
        "implementation_catalog": catalog,
        "implementation_digest": digest_catalog(catalog),
        "change_inventory": build_pilot_change_inventory(
            repo, git_tool, base_commit
        ),
    }


def _inventory_mode_for_worktree(
    repo: Path, git_tool: Mapping[str, str], relative: str, tracked: bool
) -> str:
    if tracked:
        indexed = git_output(git_tool, "ls-files", "-s", "--", relative).split()
        if not indexed:
            raise ValueError(f"pilot inventory tracked path is absent: {relative}")
        return indexed[0]
    if git_output(git_tool, "config", "--bool", "core.filemode") == "false":
        # DrvFS reports regular files as executable even though an ordinary
        # `git add` in a filemode-insensitive worktree records a 100644 blob.
        return "100644"
    mode = Path(repo, relative).stat().st_mode
    return "100755" if mode & 0o111 else "100644"


def build_pilot_change_inventory(
    repo: Path, git_tool: Mapping[str, str], base_commit: str
) -> dict[str, dict[str, str]]:
    if git_output(git_tool, "rev-parse", "HEAD") != base_commit:
        raise ValueError("pilot inventory base commit mismatch")
    inventory: dict[str, dict[str, str]] = {}
    for line in git_output(
        git_tool, "status", "--porcelain=v1", "--untracked-files=all"
    ).splitlines():
        if len(line) < 4:
            raise ValueError(f"pilot inventory status is malformed: {line!r}")
        code = line[:2]
        if "R" in code or "D" in code:
            raise ValueError("pilot inventory renames/deletes are not approved")
        relative = line[3:].replace("\\", "/")
        if " -> " in relative:
            raise ValueError("pilot inventory rename is not approved")
        path = Path(repo) / relative
        if not path.is_file() or path.is_symlink():
            raise ValueError(f"pilot inventory path is not a regular file: {relative}")
        status = "A" if code == "??" or "A" in code else "M"
        inventory[relative] = {
            "status": status,
            "type": "file",
            "mode": _inventory_mode_for_worktree(repo, git_tool, relative, code != "??"),
            "sha256": sha256_file(path),
        }
    return dict(sorted(inventory.items()))


def build_formal_change_inventory(
    repo: Path, git_tool: Mapping[str, str]
) -> dict[str, dict[str, str]]:
    inventory: dict[str, dict[str, str]] = {}
    output = git_output(
        git_tool, "diff-tree", "--no-commit-id", "--name-status", "-r", "HEAD"
    )
    for line in output.splitlines():
        parts = line.split("\t")
        if len(parts) != 2 or parts[0] not in {"A", "M"}:
            raise ValueError(f"formal commit has unsupported change inventory: {line}")
        status, relative = parts
        tree = git_output(git_tool, "ls-tree", "HEAD", "--", relative).split()
        path = Path(repo) / relative
        if len(tree) < 3 or tree[1] != "blob" or not path.is_file():
            raise ValueError(f"formal inventory path/type mismatch: {relative}")
        inventory[relative] = {
            "status": status, "type": "file", "mode": tree[0],
            "sha256": sha256_file(path),
        }
    return dict(sorted(inventory.items()))


PILOT_ALLOWED_PREFIXES = (
    ".gitignore", "configs/", "scripts/", "analysis/phase8/", "tests/multi_attr/",
)


def _pilot_dirty_paths(repo: Path, git_tool: Mapping[str, str]) -> list[Path]:
    paths: list[Path] = []
    for line in git_output(
        git_tool, "status", "--porcelain=v1", "--untracked-files=all"
    ).splitlines():
        if len(line) < 4:
            raise ValueError(f"cannot parse Git source state: {line!r}")
        if "D" in line[:2] or "R" in line[:2]:
            raise ValueError(f"pilot source deletion/rename is not permitted: {line}")
        relative = line[3:].split(" -> ")[-1].replace("\\", "/")
        if not any(
            relative == prefix or relative.startswith(prefix)
            for prefix in PILOT_ALLOWED_PREFIXES
        ):
            raise ValueError(f"pilot source has disallowed dirty path: {relative}")
        path = Path(repo) / relative
        if path.is_file():
            paths.append(path)
    return paths


def prepare_pilot_source_identity(
    path: Path, repo: Path, git_tool: Mapping[str, str], base_commit: str,
    required_repo_paths: Sequence[Path],
) -> dict:
    if git_output(git_tool, "rev-parse", "HEAD") != base_commit:
        raise ValueError("pilot frozen base commit mismatch")
    implementation_paths = list(_pilot_dirty_paths(repo, git_tool))
    root = Path(repo).resolve()
    implementation_paths.extend(
        Path(candidate) for candidate in required_repo_paths
        if _is_relative_to(Path(candidate).resolve(), root)
    )
    unique = sorted({Path(item).resolve() for item in implementation_paths})
    observed = build_pilot_source_identity(repo, git_tool, base_commit, unique)
    path = Path(path)
    if path.exists():
        previous = _load_json(path)
        if previous != observed:
            raise ValueError("pilot source identity changed after freeze")
        return previous
    atomic_json(path, observed)
    return observed


def _current_catalog(repo: Path, frozen: Mapping[str, str]) -> dict[str, str]:
    return {
        relative: sha256_file(Path(repo) / relative)
        for relative in sorted(frozen)
    }


def bind_formal_commit(
    path: Path, repo: Path, git_tool: Mapping[str, str], pilot_identity: Mapping
) -> dict:
    path = Path(path)
    if path.exists():
        return validate_formal_binding(path, repo, git_tool, pilot_identity)
    current = git_output(git_tool, "rev-parse", "HEAD")
    parents = git_output(git_tool, "rev-list", "--parents", "-n", "1", "HEAD").split()
    if len(parents) != 2:
        raise ValueError("formal-ready transition must be exactly one non-merge commit")
    parent = git_output(git_tool, "rev-parse", "HEAD^")
    if parent != pilot_identity.get("pilot_base_commit"):
        raise ValueError("formal-ready commit parent differs from pilot base")
    if git_output(git_tool, "status", "--porcelain"):
        raise ValueError("formal-ready commit binding requires clean source")
    frozen_inventory = pilot_identity.get("change_inventory")
    if not isinstance(frozen_inventory, dict):
        raise ValueError("pilot change inventory is missing")
    formal_inventory = build_formal_change_inventory(repo, git_tool)
    if formal_inventory != normalized_pilot_change_inventory(
        repo, git_tool, frozen_inventory
    ):
        raise ValueError("formal commit change inventory differs from pilot inventory")
    frozen = pilot_identity.get("implementation_catalog")
    if not isinstance(frozen, dict):
        raise ValueError("pilot implementation catalog is missing")
    current_catalog = _current_catalog(repo, frozen)
    if current_catalog != frozen or digest_catalog(current_catalog) != pilot_identity.get(
        "implementation_digest"
    ):
        raise ValueError("formal-ready commit content differs from pilot content")
    binding = {
        "format_version": 1,
        "formal_commit": current,
        "parent_commit": parent,
        "pilot_base_commit": pilot_identity["pilot_base_commit"],
        "implementation_digest": pilot_identity["implementation_digest"],
        "change_inventory_digest": digest_catalog({
            key: hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()
            for key, value in frozen_inventory.items()
        }),
        "git_tool": dict(git_tool),
    }
    atomic_json(path, binding)
    return binding


def validate_formal_binding(
    path: Path, repo: Path, git_tool: Mapping[str, str], pilot_identity: Mapping
) -> dict:
    binding = _load_json(path)
    if binding.get("pilot_base_commit") != pilot_identity.get("pilot_base_commit"):
        raise ValueError("formal binding pilot base mismatch")
    if binding.get("parent_commit") != pilot_identity.get("pilot_base_commit"):
        raise ValueError("formal binding parent differs from pilot base")
    if binding.get("implementation_digest") != pilot_identity.get("implementation_digest"):
        raise ValueError("formal binding content digest mismatch")
    frozen_inventory = pilot_identity.get("change_inventory")
    if not isinstance(frozen_inventory, dict):
        raise ValueError("pilot change inventory is missing")
    expected_inventory_digest = digest_catalog({
        key: hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()
        for key, value in frozen_inventory.items()
    })
    if binding.get("change_inventory_digest") != expected_inventory_digest:
        raise ValueError("formal binding inventory digest mismatch")
    if build_formal_change_inventory(repo, git_tool) != normalized_pilot_change_inventory(
        repo, git_tool, frozen_inventory
    ):
        raise ValueError("formal binding change inventory/content mismatch")
    if binding.get("git_tool") != dict(git_tool):
        raise ValueError("formal binding Git tool identity mismatch")
    if git_output(git_tool, "rev-parse", "HEAD") != binding.get("formal_commit"):
        raise ValueError("formal binding commit mismatch")
    if git_output(git_tool, "rev-parse", "HEAD^") != binding.get("parent_commit"):
        raise ValueError("formal binding parent mismatch")
    parents = git_output(git_tool, "rev-list", "--parents", "-n", "1", "HEAD").split()
    if len(parents) != 2:
        raise ValueError("formal binding commit is not a single-parent transition")
    frozen = pilot_identity.get("implementation_catalog", {})
    current = _current_catalog(repo, frozen)
    if current != frozen or digest_catalog(current) != binding.get("implementation_digest"):
        raise ValueError("formal binding content mutation detected")
    if git_output(git_tool, "status", "--porcelain"):
        raise ValueError("formal binding requires clean source")
    return binding


def normalized_pilot_change_inventory(
    repo: Path, git_tool: Mapping[str, str], inventory: Mapping[str, Mapping[str, str]]
) -> dict[str, dict[str, str]]:
    normalized = {relative: dict(item) for relative, item in inventory.items()}
    if git_output(git_tool, "config", "--bool", "core.filemode") == "false":
        for item in normalized.values():
            if item.get("status") == "A" and item.get("mode") == "100755":
                item["mode"] = "100644"
    return dict(sorted(normalized.items()))


def prepare_pilot_source_for_run(
    mode: str,
    path: Path,
    binding_path: Path,
    repo: Path,
    git_tool: Mapping[str, str],
    requested_commit: str,
    required_repo_paths: Sequence[Path],
) -> tuple[dict, dict | None]:
    path = Path(path)
    current = git_output(git_tool, "rev-parse", "HEAD")
    if current != requested_commit:
        raise ValueError("requested frozen commit is not current HEAD")
    if not path.exists():
        if mode == "formal":
            raise ValueError("formal mode requires frozen pilot source identity")
        return (
            prepare_pilot_source_identity(
                path, repo, git_tool, requested_commit, required_repo_paths
            ),
            None,
        )

    pilot = _load_json(path)
    if pilot.get("git_tool") != dict(git_tool):
        raise ValueError("Git tool differs from frozen pilot identity")
    pilot_base = str(pilot.get("pilot_base_commit", ""))
    if current == pilot_base:
        if mode == "formal":
            raise ValueError("formal mode requires a child commit of the pilot base")
        return (
            prepare_pilot_source_identity(
                path, repo, git_tool, pilot_base, required_repo_paths
            ),
            None,
        )
    if mode == "preflight":
        raise ValueError("preflight cannot transition to a formal-ready commit")
    if mode == "formal":
        return pilot, None
    if mode != "pilot":
        raise ValueError(f"unsupported source identity mode: {mode}")
    binding = bind_formal_commit(binding_path, repo, git_tool, pilot)
    if binding.get("formal_commit") != requested_commit:
        raise ValueError("requested commit differs from one-way binding")
    return pilot, binding


def reject_post_commit_pilot_launch(
    binding: Mapping | None, coordinate: tuple[str, int, int] | None
) -> None:
    if binding is not None and coordinate is not None:
        raise ValueError(
            "formal-ready pilot resume cannot launch an incomplete pilot coordinate"
        )


def _default_reuse_checks(
    step2_root: Path, scale_root: Path, shared_root: Path, repo: Path,
    step2_commit: str, step2_catalog_sha256: str,
    git_tool: Mapping[str, str] | None = None,
) -> list[dict]:
    step2_root = Path(step2_root)
    canonical = step2_root / "per_run_results.csv"
    child_root = Path(step2_root) / "child_runs" / "uniform"
    child_paths = [
        child_root / f"seed_{seed}" / method for seed in SEEDS for method in METHODS
    ]
    canonical_paths = sorted({
        str(step2_root.resolve()),
        str((step2_root / "checksums.json").resolve()),
        str(canonical.resolve()),
        str((step2_root / "manifest.json").resolve()),
        str((step2_root / "completion_status.json").resolve()),
    })
    try:
        authenticated = authenticate_step2_uniform(
            step2_root, step2_catalog_sha256, step2_commit
        )
        current_scale = _load_json(Path(scale_root) / "100k" / "scale_manifest.json")
        current_workload = _load_json(Path(shared_root) / "100k" / "workload_manifest.json")
        current_gt_sha = sha256_file(Path(shared_root) / "100k" / "online_groundtruth.odgt")
        configs = [_load_json(path / "run_config.json") for path in child_paths]
        workloads = [_load_json(path / "workload" / "workload_manifest.json") for path in child_paths]
        rows = authenticated["rows"]
    except (OSError, ValueError) as error:
        return [
            {
                "name": name, "passed": False,
                "canonical_source_paths": canonical_paths,
                "details": f"canonical audit input error: {error}",
            }
            for name in REUSE_CHECK_NAMES
        ]
    artifacts = current_scale.get("artifacts", {})
    checks = {
        "vector_identity": all(
            config.get("dataset_sha256") == artifacts.get("data", {}).get("sha256")
            for config in configs
        ),
        "attribute_identity": all(
            config.get("attrs_sha256") == artifacts.get("attributes", {}).get("sha256")
            for config in configs
        ),
        "dynamic_split_identity": all(
            config.get("initial_sha256") == artifacts.get("initial_labels", {}).get("sha256")
            and config.get("remaining_sha256") == artifacts.get("remaining_labels", {}).get("sha256")
            for config in configs
        ),
        "query_and_split_identity": all(
            config.get("query_sha256") == current_scale.get("common_query", {}).get("sha256")
            and workload.get("test_query_ids") == list(range(1000))
            and workload.get("validation_query_ids") == list(range(1000, 1200))
            for config, workload in zip(configs, workloads)
        ),
        "range_identity": all(
            workload.get("range_sha256") == current_workload.get("range_sha256")
            for workload in workloads
        ),
        "ground_truth_identity": all(
            config.get("groundtruth_sha256") == current_gt_sha for config in configs
        ),
        "fixed_protocol_identity": all(
            config.get("fixed_search_ef") == 200
            and config.get("fixed_candidate_pool_size") == 100
            and config.get("test_query_count") == 1000
            for config in configs
        ),
        "recall_matched_grid_identity": all(
            config.get("budget_modes") == ["fixed", "recall_matched"]
            and config.get("result_schema_version") == "phase7-online-v1"
            for config in configs
        ),
        "execution_and_aggregation_semantics": bool(rows) and all(
            config.get("checkpoint_sizes") == list(range(25_000, 100_001, 5_000))
            for config in configs
        ),
        "core_algorithm_semantics": False,
    }
    try:
        active_tool = git_tool or resolve_git_tool(repo)
        changed = git_output(
            active_tool, "diff", "--name-only", step2_commit, "HEAD", "--", "src", "include"
        )
        checks["core_algorithm_semantics"] = changed == ""
    except (KeyError, OSError, ValueError, subprocess.CalledProcessError):
        pass
    authenticated_core = authenticated.get("canonical_source_paths")
    if not isinstance(authenticated_core, Mapping):
        raise ValueError("authenticated Step 2 core source paths are missing")
    catalog_paths = [
        str((step2_root / relative).resolve())
        for relative in _load_json(step2_root / "checksums.json")
    ]
    sources = sorted({
        *(str(Path(value).resolve()) for value in authenticated_core.values()),
        *catalog_paths,
    })
    return [
        {
            "name": name,
            "passed": bool(checks[name]),
            "canonical_source_paths": sources,
            "details": "exact canonical Step 2 Uniform per-seed audit",
        }
        for name in REUSE_CHECK_NAMES
    ]


def _strict_resume_rows(
    result_root: Path,
    matrix: Mapping[tuple[str, int, int], Mapping],
    pilot_commit: str,
    inputs: Mapping[str, Mapping],
    cap: int,
    formal_commit: str | None = None,
) -> None:
    validate_no_orphan_child_runs(result_root, matrix)
    for (method, scale, seed), row in matrix.items():
        status = row.get("Status")
        if status == "PENDING":
            continue
        evidence = Path(str(row.get("EvidencePath", "")))
        if status == "SUCCESS" and row.get("ResultSource") == "child_run":
            slug = scale_slug(scale)
            shared = inputs[slug]["shared"]
            frozen_commit = pilot_commit if seed == 2025 else formal_commit
            if not frozen_commit:
                raise ValueError("formal child exists without a bound formal commit")
            child = Path(result_root) / "child_runs" / slug / method / f"seed_{seed}"
            expected = {
                "frozen_commit": frozen_commit,
                "method": method,
                "seed": seed,
                "scale": scale,
                "shared_source": shared["path"],
                "workload_manifest_sha256": shared["workload_manifest_sha256"],
                "checksum_catalog_sha256": shared["checksum_catalog_sha256"],
                "groundtruth_sha256": shared["groundtruth_sha256"],
                "rss_cap_bytes": cap,
            }
            validate_completed_child(child, evidence, expected)
        elif status in {"RESOURCE_LIMIT_RSS", "RESOURCE_INVALID_SWAP", "FAILED_UNEXPECTED"}:
            monitor = _load_json(evidence)
            observed = validate_monitor_report(monitor, cap)
            if monitor.get("orchestrator_coordinate") != {
                "method": method, "scale": scale, "scale_slug": scale_slug(scale),
                "seed": seed,
            }:
                raise ValueError("resume monitor coordinate identity mismatch")
            monitor_identity = monitor.get("orchestrator_input_identity")
            shared = inputs[scale_slug(scale)]["shared"]
            frozen_commit = pilot_commit if seed == 2025 else formal_commit
            if monitor_identity != {
                "frozen_commit": frozen_commit,
                "rss_cap_bytes": cap,
                "workload_manifest_sha256": shared["workload_manifest_sha256"],
                "checksum_catalog_sha256": shared["checksum_catalog_sha256"],
                "groundtruth_sha256": shared["groundtruth_sha256"],
            }:
                raise ValueError("resume monitor input identity mismatch")
            if observed != status and not (
                status == "FAILED_UNEXPECTED" and (
                    observed == "FAILED_UNEXPECTED"
                    or (
                        observed == "SUCCESS"
                        and isinstance(monitor.get("orchestrator_validation_error"), str)
                        and monitor.get("task5_primary_status") == "SUCCESS"
                    )
                )
            ):
                raise ValueError("resume monitor evidence/status mismatch")
        elif status == "NOT_ATTEMPTED_AFTER_RESOURCE_LIMIT":
            blocked = str(row.get("BlockedBy", ""))
            expected_prefix = f"{method}/"
            if not blocked.startswith(expected_prefix) or not evidence.is_file():
                raise ValueError("inherited cutoff row lacks real blocking evidence")
            blocker = next((
                candidate for candidate, blocker_row in matrix.items()
                if candidate[0] == method
                and blocker_row.get("Status") == "RESOURCE_LIMIT_RSS"
                and _blocked_coordinate(*candidate) == blocked
            ), None)
            if blocker is None or Path(
                str(matrix[blocker].get("EvidencePath", ""))
            ).resolve() != evidence.resolve():
                raise ValueError("inherited cutoff row blocker evidence mismatch")
        elif status == "SUCCESS" and row.get("ResultSource") == "phase8_step2_uniform_reuse":
            if not evidence.is_file():
                raise ValueError("imported 100K row canonical evidence is missing")
        else:
            raise ValueError(f"resume row has unsupported terminal identity: {row}")


def _launcher_for_coordinate(
    args: argparse.Namespace,
    values: Mapping[str, str],
    coordinate: tuple[str, int, int],
    cap: int,
    input_identity: Mapping,
) -> Callable[[Path, Path], Mapping]:
    method, scale, seed = coordinate
    slug = scale_slug(scale)
    scale_dir = args.scale_root / slug
    shared_dir = args.shared_workload_root / slug
    shared = input_identity["shared"]
    initial, batch = SCHEDULES[scale]

    def launch(attempt: Path, child: Path) -> Mapping:
        observed = canonical_scale_shared_identity(
            args.scale_root, args.shared_workload_root,
            args.workload_preparer, scale,
        )
        _same_input_identity(observed, dict(input_identity), slug)
        environment = build_child_environment(values)
        environment.update({
            "MODE": "formal",
            "RESULT_ROOT": str(child),
            "DATASET": f"sift{slug}",
            "N": str(scale),
            "DATASET_PATH": str(scale_dir / "data.bin"),
            "QUERY_PATH": str(args.scale_root / "query.bin"),
            "ATTRS_PATH": str(scale_dir / "attributes.bin"),
            "INITIAL_LABELS_PATH": str(scale_dir / "initial_labels.bin"),
            "REMAINING_LABELS_PATH": str(scale_dir / "remaining_labels.bin"),
            "SPLIT_SIDECAR_PATH": str(scale_dir / "dynamic_split.txt"),
            "REFERENCE_RANGES_ROOT": str(shared_dir / "ranges"),
            "RANGE_REFERENCE_MODE": "verify",
            "RANGE_GENERATION_MODE": "legacy",
            "RUN_METHODS": method,
            "REPEAT_SEEDS": str(seed),
            "TUNING_SEED": str(seed),
            "INITIAL_SIZE": str(initial),
            "BATCH_SIZE": str(batch),
            "PRECOMPUTED_WORKLOAD_DIR": str(shared_dir.resolve()),
            "PRECOMPUTED_WORKLOAD_MANIFEST_SHA256": str(
                shared["workload_manifest_sha256"]
            ),
            "PRECOMPUTED_WORKLOAD_CHECKSUMS_SHA256": str(
                shared["checksum_catalog_sha256"]
            ),
            "SCALABILITY_COMMON": str(args.scalability_common),
            "GIT_COMMIT_OVERRIDE": args.frozen_commit,
            "SKIP_PLOTS": "1",
        })
        environment.update(legacy_gate_neutralizers())
        for key, value in FROZEN_CONSTANTS.items():
            environment[key] = str(value)
        raw_monitor = attempt / "monitor_raw.json"
        vmstat_log = attempt / "vmstat.log"
        command = monitor_command(
            args.monitor, cap, raw_monitor, vmstat_log,
            child / "completion_status.json", args.child_timeout_seconds,
            args.child_runner,
        )
        with (attempt / "stdout.log").open("w", encoding="utf-8") as stdout, (
            attempt / "stderr.log"
        ).open("w", encoding="utf-8") as stderr:
            completed = subprocess.run(
                command, env=environment, stdout=stdout, stderr=stderr, check=False
            )
        report = _load_json(raw_monitor)
        report["monitor_exit_code"] = completed.returncode
        report["orchestrator_command"] = command
        report["child_environment_identity"] = {
            key: environment[key] for key in (
                "RESULT_ROOT", "DATASET", "N", "RUN_METHODS", "REPEAT_SEEDS",
                "PRECOMPUTED_WORKLOAD_DIR",
                "PRECOMPUTED_WORKLOAD_MANIFEST_SHA256",
                "PRECOMPUTED_WORKLOAD_CHECKSUMS_SHA256", "GIT_COMMIT_OVERRIDE",
            )
        }
        return report

    return launch


def _validate_paths(args: argparse.Namespace, values: Mapping[str, str]) -> None:
    for path in (
        args.repo, args.scale_root, args.shared_workload_root, args.step2_result_root
    ):
        if not Path(path).is_dir():
            raise ValueError(f"required directory is missing: {path}")
    for path in (
        args.config, args.child_runner, args.monitor, args.scalability_common,
        args.workload_preparer, args.scalability_aggregator,
        args.scalability_plotter, args.scalability_note_builder,
    ):
        if not Path(path).is_file():
            raise ValueError(f"required tool is missing: {path}")
    protected = [
        args.scale_root, args.step2_result_root, args.config, args.child_runner, args.monitor,
        args.scalability_common, args.workload_preparer,
        args.scalability_aggregator, args.scalability_plotter,
        args.scalability_note_builder,
    ]
    validate_result_paths(
        args.result_root, args.repo, protected,
        shared_workload_root=args.shared_workload_root,
    )
    disk_parent = Path(args.result_root).resolve(strict=False).parent
    while not disk_parent.exists() and disk_parent != disk_parent.parent:
        disk_parent = disk_parent.parent
    free = shutil.disk_usage(disk_parent).free
    required = int(float(values.get("MIN_DISK_FREE_GIB", "30")) * 1024**3)
    if free < required:
        raise ValueError(f"insufficient disk: need {required} bytes, observed {free}")


def _file_identity(path: Path) -> dict[str, object]:
    path = Path(path).resolve()
    if not path.is_file():
        raise ValueError(f"identity file is missing: {path}")
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": sha256_file(path)}


def build_tool_identity(args: argparse.Namespace, values: Mapping[str, str]) -> dict:
    script_dir = Path(args.child_runner).resolve().parent
    build_dir = Path(values["BUILD_DIR"]).resolve()
    paths = {
        "orchestrator": Path(__file__),
        "child_runner": args.child_runner,
        "monitor": args.monitor,
        "scalability_common": args.scalability_common,
        "workload_preparer": args.workload_preparer,
        "config": args.config,
        "workload_executable": build_dir / "apps/generate_online_dynamic_workload",
        "tuning_executable": build_dir / "apps/tune_online_dynamic_method",
        "method_executable": build_dir / "apps/run_online_dynamic_method",
        "tune_selector": script_dir / "tune_phase61_online_dynamic.py",
        "collector": script_dir / "collect_phase61_online_dynamic.py",
        "resource_check": script_dir / "check_phase61_resources.py",
        "aggregator": script_dir / "../../../analysis/phase61/aggregate_online_dynamic.py",
        "plotter": script_dir / "../../../analysis/phase61/plot_online_dynamic.py",
        "evidence_builder": script_dir / "../../../analysis/phase61/build_online_evidence.py",
        "scalability_aggregator": args.scalability_aggregator,
        "scalability_plotter": args.scalability_plotter,
        "scalability_note_builder": args.scalability_note_builder,
    }
    return {name: _file_identity(path) for name, path in sorted(paths.items())}


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    repo = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("preflight", "pilot", "formal"), required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--frozen-commit", required=True)
    parser.add_argument("--result-root", type=Path, required=True)
    parser.add_argument("--scale-root", type=Path, required=True)
    parser.add_argument("--shared-workload-root", type=Path, required=True)
    parser.add_argument("--step2-result-root", type=Path, required=True)
    parser.add_argument("--repo", type=Path, default=repo)
    parser.add_argument(
        "--child-runner", type=Path,
        default=repo / "scripts/multi_attr/experiments/run_phase61_online_dynamic.sh",
    )
    parser.add_argument(
        "--monitor", type=Path,
        default=repo / "scripts/multi_attr/experiments/monitor_phase8_scalability_process.py",
    )
    parser.add_argument(
        "--scalability-common", type=Path,
        default=repo / "scripts/multi_attr/experiments/phase8_scalability_common.py",
    )
    parser.add_argument(
        "--workload-preparer", type=Path,
        default=repo / "scripts/multi_attr/experiments/prepare_phase8_scalability_workloads.py",
    )
    parser.add_argument(
        "--scalability-aggregator", type=Path,
        default=repo / "analysis/phase8/aggregate_scalability_formal.py",
    )
    parser.add_argument(
        "--scalability-plotter", type=Path,
        default=repo / "analysis/phase8/plot_scalability_formal.py",
    )
    parser.add_argument(
        "--scalability-note-builder", type=Path,
        default=repo / "analysis/phase8/build_scalability_complexity_notes.py",
    )
    parser.add_argument("--git-tool", type=Path)
    parser.add_argument("--meminfo", type=Path, default=Path("/proc/meminfo"))
    parser.add_argument("--proc-root", type=Path, default=Path("/proc"))
    parser.add_argument("--child-timeout-seconds", type=float, default=86_400.0)
    return parser.parse_args(argv)


def _run(args: argparse.Namespace) -> int:
    if len(args.frozen_commit) != 40 or any(
        character not in "0123456789abcdef" for character in args.frozen_commit
    ):
        raise ValueError("invalid frozen commit")
    args.child_timeout_seconds = validate_child_timeout(args.child_timeout_seconds)
    values = source_config(args.config)
    _validate_paths(args, values)
    matrix = _load_status_matrix(args.result_root / "run_status.csv")
    validate_no_orphan_child_runs(args.result_root, matrix)
    git_tool = resolve_git_tool(args.repo, args.git_tool)
    if git_output(git_tool, "rev-parse", "HEAD") != args.frozen_commit:
        raise ValueError("requested frozen commit is not current HEAD")
    tool_identity = build_tool_identity(args, values)

    meminfo = _read_meminfo(args.meminfo)
    swap_used = meminfo["SwapTotal"] - meminfo["SwapFree"]
    if swap_used != 0:
        raise ValueError(f"preflight requires zero swap used, observed {swap_used} bytes")
    args.result_root.mkdir(parents=True, exist_ok=True)
    pilot_source_path = args.result_root / "pilot_source_identity.json"
    binding_path = args.result_root / "formal_commit_binding.json"
    required_repo_paths = [Path(item["path"]) for item in tool_identity.values()]
    pilot_source, binding = prepare_pilot_source_for_run(
        args.mode, pilot_source_path, binding_path, args.repo, git_tool,
        args.frozen_commit, required_repo_paths,
    )
    pilot_commit = str(pilot_source.get("pilot_base_commit", ""))
    cap_path = args.result_root / "cap_identity_manifest.json"
    cap = freeze_safe_child_cap(cap_path, lambda: meminfo["MemTotal"], pilot_commit)
    snapshot = _process_snapshot(args.proc_root)
    _require_idle_snapshot(snapshot)
    atomic_json(args.result_root / "preflight_process_snapshot.json", {
        "captured_monotonic_ns": time.monotonic_ns(),
        "processes": snapshot,
        "swap_used_bytes": swap_used,
        "mem_available_bytes": meminfo["MemAvailable"],
    })
    observed_inputs = _validate_inputs(
        args.scale_root, args.shared_workload_root, args.workload_preparer
    )

    identity_path = args.result_root / "manifest.json"
    identity = {
        "format_version": 1,
        "mode_family": "phase8_scalability",
        "pilot_base_commit": pilot_commit,
        "safe_child_rss_cap_bytes": cap,
        "methods": list(METHODS),
        "scales": list(SCALES),
        "seeds": list(SEEDS),
        "frozen_constants": FROZEN_CONSTANTS,
        "child_protocol_constants": CHILD_PROTOCOL_CONSTANTS,
        "effective_task4_batch_count": effective_task4_batch_count(values),
        "config_values": values,
        "git_tool": git_tool,
        "tool_identity": tool_identity,
        "pilot_source_identity": pilot_source,
        "scale_and_shared_inputs": observed_inputs,
    }
    if identity_path.exists():
        previous = _load_json(identity_path)
        if previous != identity:
            raise ValueError("strict resume experiment identity mismatch")
    else:
        atomic_json(identity_path, identity)

    if args.mode == "formal":
        if binding_path.exists():
            binding = validate_formal_binding(
                binding_path, args.repo, git_tool, pilot_source
            )
            if binding.get("formal_commit") != args.frozen_commit:
                raise ValueError("requested formal commit differs from one-way binding")

    checks = _default_reuse_checks(
        args.step2_result_root, args.scale_root, args.shared_workload_root,
        args.repo, values["STEP2_FROZEN_COMMIT"],
        values["STEP2_CHECKSUMS_SHA256"], git_tool,
    )
    audit = import_step2_uniform_rows(
        args.result_root,
        args.step2_result_root / "per_run_results.csv",
        checks,
        matrix,
        expected_catalog_sha256=values["STEP2_CHECKSUMS_SHA256"],
        expected_commit=values["STEP2_FROZEN_COMMIT"],
    )
    if not audit["reuse_allowed"]:
        _write_status_files(args.result_root, matrix, args.mode)
        raise ValueError("100K canonical reuse audit is not 10/10 PASS")
    _strict_resume_rows(
        args.result_root, matrix, pilot_commit, observed_inputs, cap,
        None if binding is None else str(binding["formal_commit"]),
    )
    if args.mode == "formal" and binding is None:
        binding = bind_formal_commit(
            args.result_root / "formal_commit_binding.json",
            args.repo, git_tool, pilot_source,
        )
        if binding.get("formal_commit") != args.frozen_commit:
            raise ValueError("requested formal commit differs from one-way binding")
    _write_status_files(args.result_root, matrix, args.mode)

    if args.mode == "preflight":
        atomic_json(args.result_root / "completion_status.json", {
            "completion_status": "SUCCESS",
            "mode": "preflight",
            "children_launched": 0,
            "safe_child_rss_cap_bytes": cap,
        })
        return 0

    pilot_status = {
        (method, scale): matrix[(method, scale, 2025)]["Status"]
        for method in METHODS for scale in SCALES
        if matrix[(method, scale, 2025)]["Status"] != "PENDING"
    }
    coordinates = formal_coordinates(pilot_status) if args.mode == "formal" else []
    launched = 0
    paused_reason = (
        "existing RESOURCE_INVALID_SWAP requires environment investigation"
        if globally_paused(matrix) else ""
    )
    while True:
        coordinate = select_next_coordinate(args.mode, matrix)
        reject_post_commit_pilot_launch(binding if args.mode == "pilot" else None, coordinate)
        if coordinate is None:
            break
        if args.mode == "formal":
            validate_formal_binding(
                args.result_root / "formal_commit_binding.json",
                args.repo, git_tool, pilot_source,
            )
        elif binding is None:
            prepare_pilot_source_identity(
                pilot_source_path, args.repo, git_tool, pilot_commit,
                required_repo_paths,
            )
        else:
            validate_formal_binding(
                binding_path, args.repo, git_tool, pilot_source,
            )
        method, scale, seed = coordinate
        slug = scale_slug(scale)
        observed = canonical_scale_shared_identity(
            args.scale_root, args.shared_workload_root,
            args.workload_preparer, scale,
        )
        _same_input_identity(observed, observed_inputs[slug], slug)
        shared = observed_inputs[slug]["shared"]
        expected = {
            "frozen_commit": args.frozen_commit,
            "method": method,
            "seed": seed,
            "scale": scale,
            "shared_source": shared["path"],
            "workload_manifest_sha256": shared["workload_manifest_sha256"],
            "checksum_catalog_sha256": shared["checksum_catalog_sha256"],
            "groundtruth_sha256": shared["groundtruth_sha256"],
            "rss_cap_bytes": cap,
        }
        launcher = _launcher_for_coordinate(
            args, values, coordinate, cap, observed_inputs[slug]
        )
        status = execute_coordinate(
            args.result_root, coordinate, matrix, expected, launcher,
            shared_workload_root=args.shared_workload_root,
        )
        post_observed = canonical_scale_shared_identity(
            args.scale_root, args.shared_workload_root,
            args.workload_preparer, scale,
        )
        _same_input_identity(post_observed, observed_inputs[slug], slug)
        validate_result_owned_paths(args.result_root, args.shared_workload_root)
        launched += 1
        _write_status_files(args.result_root, matrix, args.mode)
        if status == "RESOURCE_INVALID_SWAP":
            paused_reason = f"global swap-invalid pause at {slug}/{method}/seed{seed}"
            break
        if status == "FAILED_UNEXPECTED":
            paused_reason = f"unexpected child failure at {slug}/{method}/seed{seed}"
            break
    pending_selected = [
        coordinate for coordinate in coordinates if matrix[coordinate]["Status"] == "PENDING"
    ] if args.mode == "formal" else []
    unexpected = any(
        row["Status"] == "FAILED_UNEXPECTED" and row["Attempted"]
        for row in matrix.values()
    )
    completion = (
        "FAILED_UNEXPECTED" if unexpected
        else derive_completion_status(matrix, paused_reason, pending_selected)
    )
    if args.mode == "formal" and completion == "SUCCESS":
        atomic_json(args.result_root / "completion_status.json", {
            "completion_status": "ANALYZING",
            "mode": "formal",
            "children_launched_this_invocation": launched,
            "safe_child_rss_cap_bytes": cap,
        })
    validate_result_owned_paths(args.result_root, args.shared_workload_root)
    analysis_pipeline = maybe_run_scalability_analysis(
        args.mode, completion, args.result_root, args.step2_result_root, args.repo,
        args.scalability_aggregator, args.scalability_plotter,
        args.scalability_note_builder,
    )
    atomic_json(args.result_root / "completion_status.json", {
        "completion_status": completion,
        "mode": args.mode,
        "children_launched_this_invocation": launched,
        "paused_reason": paused_reason,
        "safe_child_rss_cap_bytes": cap,
        "analysis_pipeline": analysis_pipeline,
        "resource_limit_count": sum(
            row["Status"] == "RESOURCE_LIMIT_RSS" for row in matrix.values()
        ),
        "resource_invalid_swap_count": sum(
            row["Status"] == "RESOURCE_INVALID_SWAP" for row in matrix.values()
        ),
        "unexpected_failure_count": sum(
            row["Status"] == "FAILED_UNEXPECTED" for row in matrix.values()
        ),
    })
    return completion_exit_code(completion)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        return _run(args)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        try:
            validate_result_paths(
                args.result_root, args.repo, [
                    args.scale_root, args.step2_result_root, args.config, args.child_runner,
                    args.monitor, args.scalability_common, args.workload_preparer,
                    args.scalability_aggregator, args.scalability_plotter,
                    args.scalability_note_builder,
                ],
                shared_workload_root=args.shared_workload_root,
            )
            args.result_root.mkdir(parents=True, exist_ok=True)
            atomic_json(args.result_root / "completion_status.json", {
                "completion_status": "BLOCKED",
                "mode": args.mode,
                "reason": str(error),
            })
        except (OSError, ValueError):
            pass
        print(f"phase8 scalability runner blocked: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
