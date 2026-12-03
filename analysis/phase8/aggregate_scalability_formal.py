#!/usr/bin/env python3
"""Strict per-seed aggregation for the Phase 8 SIFT scalability study."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import os
import statistics
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Iterable, Mapping, Sequence


METHODS = ("Cell-DSG", "HNSW-PF", "Primary-DSG", "WinFilter-P1")
METHOD_SLUGS = {
    "cell": "Cell-DSG", "hnsw": "HNSW-PF", "primary": "Primary-DSG",
    "winfilter-p1": "WinFilter-P1", **{name: name for name in METHODS},
}
SEEDS = (2025, 2026, 2027, 2028, 2029)
RATIOS = ("0.01", "0.08", "0.64")
SCALE_SLUGS = {100_000: "100k", 250_000: "250k", 500_000: "500k", 1_000_000: "1m"}
RESOURCE_STATUSES = {"RESOURCE_LIMIT_RSS", "NOT_ATTEMPTED_AFTER_RESOURCE_LIMIT"}
INVALID_STATUSES = {"RESOURCE_INVALID_SWAP", "FAILED_UNEXPECTED", "PENDING"}
REUSE_CHECK_NAMES = (
    "vector_identity", "attribute_identity", "dynamic_split_identity",
    "query_and_split_identity", "range_identity", "ground_truth_identity",
    "fixed_protocol_identity", "recall_matched_grid_identity",
    "execution_and_aggregation_semantics", "core_algorithm_semantics",
)
DEFAULT_TASK6_RUNNER = (
    Path(__file__).resolve().parents[2]
    / "scripts/multi_attr/experiments/run_phase8_scalability_formal.py"
)

PER_RUN_FIELDS = (
    "Scale", "ScaleSlug", "Method", "Seed", "RangeRatio", "Status",
    "Attempted", "ResultSource", "BlockedBy", "EvidencePath",
    "FixedBudgetSearchEf", "FixedBudgetCandidatePoolSize", "FixedBudgetRecall",
    "FixedBudgetQPS", "RecallMatchedSearchEf",
    "RecallMatchedCandidatePoolSize", "ValidationTargetReached",
    "ValidationRecall", "RecallMatchedQPS", "TestAchievedRecall",
    "TestRecallQualified", "PeakRSSBytes", "MaintenanceTimeMs",
    "IndexSizeBytes", "AverageTouchedCells", "TotalCells", "NonEmptyCells",
    "DSGCells", "ExactListCells", "IndexedLabelCount",
    "ObservedMaximumProcessTreeRSSBytes", "FrozenRSSCapBytes",
    "FrozenExperimentCommit", "AttrsSha256", "GroundTruthSha256",
)

SUMMARY_PREFIXES = (
    "RecallMatchedQPS", "TestAchievedRecall", "FixedBudgetRecall",
    "FixedBudgetQPS", "CumulativeMaintenanceTimeMs", "PeakRSSBytes",
    "IndexSizeBytes", "RecallMatchedQPSPerObject", "FixedBudgetQPSPerObject",
    "CumulativeMaintenanceTimeMsPerObject", "PeakRSSBytesPerObject",
    "IndexSizeBytesPerObject", "AverageTouchedCells", "TotalCells",
    "NonEmptyCells", "DSGCells", "ExactListCells", "IndexedLabelCount",
)
PERFORMANCE_STAT_FIELDS = tuple(
    f"{prefix}{suffix}"
    for prefix in SUMMARY_PREFIXES
    for suffix in ("Q1", "Median", "Q3", "IQR")
)
PERFORMANCE_SUMMARY_FIELDS = PERFORMANCE_STAT_FIELDS + (
    "StrongestQualifiedBaselineQPSMedian",
    "CellSpeedupVsStrongestQualifiedBaseline",
)

SUMMARY_FIELDS = (
    "Scale", "ScaleSlug", "Method", "RangeRatio", "Status", "ResultSource",
    "SuccessfulSeedCount", *PERFORMANCE_STAT_FIELDS,
    "QualifiedSeedCount", "StableQualified", "StrongestQualifiedBaseline",
    "StrongestQualifiedBaselineQPSMedian",
    "CellSpeedupVsStrongestQualifiedBaseline",
)
QUALIFICATION_FIELDS = (
    "Scale", "ScaleSlug", "Method", "RangeRatio", "Status", "ResultSource",
    "SuccessfulSeedCount", "QualifiedSeedCount", "StableQualified",
    "StrongestQualifiedBaseline", "StrongestQualifiedBaselineQPSMedian",
    "CellSpeedupVsStrongestQualifiedBaseline",
)
RESOURCE_FIELDS = (
    "Scale", "ScaleSlug", "Method", "Status", "ResultSource",
    "SuccessfulSeedCount", "AttemptedSeedCount", "ResourceLimitedSeedCount",
    "NotAttemptedSeedCount", "FrozenRSSCapBytes",
    "ObservedMaximumProcessTreeRSSBytes", "EvidencePaths",
    "PeakRSSBytesQ1", "PeakRSSBytesMedian", "PeakRSSBytesQ3", "PeakRSSBytesIQR",
)


def _load_json(value: Path | Mapping) -> dict:
    if isinstance(value, Mapping):
        return dict(value)
    with Path(value).open(encoding="utf-8") as source:
        result = json.load(source)
    if not isinstance(result, dict):
        raise ValueError(f"JSON root is not an object: {value}")
    return result


def _load_csv(path: Path) -> list[dict[str, str]]:
    with Path(path).open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no schema: {path}")
        return list(reader)


def _atomic_csv(path: Path, fields: Sequence[str], rows: Iterable[Mapping]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", newline="", encoding="utf-8", dir=path.parent,
            prefix=f".{path.name}.", suffix=".tmp", delete=False,
        ) as output:
            temporary = Path(output.name)
            writer = csv.DictWriter(output, fieldnames=fields, extrasaction="raise")
            writer.writeheader()
            writer.writerows(rows)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.",
            suffix=".tmp", delete=False,
        ) as output:
            temporary = Path(output.name)
            json.dump(value, output, indent=2, sort_keys=True)
            output.write("\n")
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _atomic_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.",
            suffix=".tmp", delete=False,
        ) as output:
            temporary = Path(output.name)
            output.write(value)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _boolean(value: object, field: str) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text not in {"true", "false"}:
        raise ValueError(f"invalid {field} boolean")
    return text == "true"


def _number(value: object, field: str, *, minimum: float | None = 0.0) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"invalid {field}") from error
    if not math.isfinite(result) or (minimum is not None and result < minimum):
        raise ValueError(f"invalid {field}")
    return result


def _optional_number(value: object, field: str) -> float | str:
    if value in (None, "", "NA"):
        return "NA"
    return _number(value, field)


def _ratio(value: object) -> str:
    try:
        result = f"{float(value):.2f}"
    except (TypeError, ValueError) as error:
        raise ValueError("invalid RangeRatio") from error
    if result not in RATIOS:
        raise ValueError("invalid RangeRatio")
    return result


def validate_reuse_audit(value: Path | Mapping) -> dict:
    audit = _load_json(value)
    checks = audit.get("checks")
    if (
        audit.get("format_version") != 1
        or audit.get("required_check_count") != 10
        or audit.get("pass_count") != 10
        or audit.get("reuse_allowed") is not True
        or not isinstance(checks, list) or len(checks) != 10
    ):
        raise ValueError("100K reuse audit is not a valid 10/10 PASS audit")
    by_name = {item.get("name"): item for item in checks if isinstance(item, dict)}
    if set(by_name) != set(REUSE_CHECK_NAMES) or any(
        item.get("status") != "PASS" and item.get("passed") is not True
        for item in by_name.values()
    ):
        raise ValueError("100K reuse audit is not a valid 10/10 PASS audit")
    return audit


def _load_task6_runner(path: Path | None = None):
    path = Path(path or DEFAULT_TASK6_RUNNER).resolve()
    spec = importlib.util.spec_from_file_location(
        "phase8_scalability_task6_contracts", path
    )
    if spec is None or spec.loader is None:
        raise ValueError(f"cannot load Task 6 runner contracts: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _validated_step2_audit_paths(
    root: Path, audit: Mapping, authenticated: Mapping
) -> list[Path]:
    """Validate deterministic audit evidence against authenticated Step 2."""
    root = Path(root).resolve()
    canonical = authenticated.get("canonical_source_paths")
    if not isinstance(canonical, Mapping):
        raise ValueError("canonical Step 2 authentication lacks source paths")
    core = {Path(str(value)).resolve() for value in canonical.values()}
    if Path(str(canonical.get("root", ""))).resolve() != root:
        raise ValueError("canonical Step 2 root identity mismatch")
    raw_paths = audit.get("canonical_source_paths")
    if not isinstance(raw_paths, list) or not all(
        isinstance(value, str) and value for value in raw_paths
    ):
        raise ValueError("100K reuse audit source path list is invalid")
    paths = [Path(value) for value in raw_paths]
    if any(not path.is_absolute() for path in paths):
        raise ValueError("100K reuse audit source paths must be absolute")
    resolved_strings = [str(path.resolve()) for path in paths]
    if resolved_strings != sorted(set(resolved_strings)):
        raise ValueError("100K reuse audit source paths are not deterministic")
    resolved = [Path(value) for value in resolved_strings]
    resolved_set = set(resolved)
    if not core.issubset(resolved_set):
        raise ValueError("100K reuse audit lacks authenticated core source paths")
    for item in audit["checks"]:
        item_paths = item.get("canonical_source_paths")
        if not isinstance(item_paths, list) or item_paths != raw_paths:
            raise ValueError(
                f"100K reuse audit item source path identity mismatch: {item['name']}"
            )
    catalog = _load_json(root / "checksums.json")
    for path in resolved:
        try:
            relative = path.relative_to(root)
        except ValueError as error:
            raise ValueError(
                f"100K reuse audit path is outside exact Step 2 root: {path}"
            ) from error
        if path in core:
            if path == root:
                if path.is_symlink() or not path.is_dir():
                    raise ValueError("authenticated Step 2 root is missing")
            elif path.is_symlink() or not path.is_file():
                raise ValueError(f"authenticated Step 2 core path is missing: {path}")
            continue
        relative_name = relative.as_posix()
        if relative_name not in catalog:
            raise ValueError(
                f"100K reuse audit extra path is unlisted or missing: {path}"
            )
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"100K reuse audit extra path is missing: {path}")
    return resolved


def normalize_row(row: Mapping) -> dict:
    """Normalize a canonical or child-derived record to the one strict schema."""
    try:
        scale = int(row["Scale"])
        seed = int(row.get("Seed", row.get("RepeatSeed")))
        method = METHOD_SLUGS[str(row["Method"])]
        status = str(row.get("Status", "SUCCESS"))
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("invalid per-run coordinate identity") from error
    if scale not in SCALE_SLUGS or seed not in SEEDS:
        raise ValueError("invalid per-run coordinate identity")
    if str(row.get("ScaleSlug", SCALE_SLUGS[scale])) != SCALE_SLUGS[scale]:
        raise ValueError("scale/slug identity mismatch")
    if status not in {"SUCCESS", *RESOURCE_STATUSES, *INVALID_STATUSES}:
        raise ValueError(f"unknown per-run status: {status}")
    attempted = _boolean(row.get("Attempted", False), "Attempted")
    source = str(row.get("ResultSource", ""))
    if status == "SUCCESS":
        valid_source = source in {"phase8_step2_uniform_reuse", "child_run"}
        if not valid_source or (source == "phase8_step2_uniform_reuse" and attempted):
            raise ValueError("successful row ResultSource/Attempted mismatch")
    elif status == "RESOURCE_LIMIT_RSS" and (not attempted or source != "child_run"):
        raise ValueError("resource-limit row ResultSource/Attempted mismatch")
    elif status == "NOT_ATTEMPTED_AFTER_RESOURCE_LIMIT" and (
        attempted or source not in {"resource_cutoff", "child_run"}
    ):
        raise ValueError("resource-cutoff row ResultSource/Attempted mismatch")

    result = {field: "NA" for field in PER_RUN_FIELDS}
    result.update({
        "Scale": scale, "ScaleSlug": SCALE_SLUGS[scale], "Method": method,
        "Seed": seed, "RangeRatio": _ratio(row["RangeRatio"]),
        "Status": status, "Attempted": attempted, "ResultSource": source,
        "BlockedBy": str(row.get("BlockedBy", "")),
        "EvidencePath": str(row.get("EvidencePath", "")),
        "FrozenExperimentCommit": str(row.get("FrozenExperimentCommit", "")),
        "AttrsSha256": str(row.get("AttrsSha256", "")),
        "GroundTruthSha256": str(row.get("GroundTruthSha256", "")),
    })
    if status == "SUCCESS":
        integer_fields = (
            "FixedBudgetSearchEf", "FixedBudgetCandidatePoolSize",
            "RecallMatchedSearchEf", "RecallMatchedCandidatePoolSize",
        )
        for field in integer_fields:
            value = _number(row.get(field), field)
            if not value.is_integer() or value <= 0:
                raise ValueError(f"invalid {field}")
            result[field] = int(value)
        numeric = (
            "FixedBudgetRecall", "FixedBudgetQPS", "ValidationRecall",
            "RecallMatchedQPS", "TestAchievedRecall", "PeakRSSBytes",
            "MaintenanceTimeMs", "IndexSizeBytes",
        )
        for field in numeric:
            result[field] = _number(row.get(field), field)
        for field in ("FixedBudgetRecall", "ValidationRecall", "TestAchievedRecall"):
            if result[field] > 1:
                raise ValueError(f"invalid {field}")
        if result["RecallMatchedQPS"] <= 0 or result["FixedBudgetQPS"] <= 0:
            raise ValueError("successful QPS must be positive")
        result["ValidationTargetReached"] = _boolean(
            row.get("ValidationTargetReached"), "ValidationTargetReached"
        )
        qualified = result["TestAchievedRecall"] >= 0.985
        declared = _boolean(row.get("TestRecallQualified", qualified),
                            "TestRecallQualified")
        if declared != qualified:
            raise ValueError("TestRecallQualified differs from achieved recall")
        result["TestRecallQualified"] = qualified
        for field in (
            "AverageTouchedCells", "TotalCells", "NonEmptyCells", "DSGCells",
            "ExactListCells", "IndexedLabelCount",
            "ObservedMaximumProcessTreeRSSBytes", "FrozenRSSCapBytes",
        ):
            result[field] = _optional_number(row.get(field), field)
    else:
        for field in ("ObservedMaximumProcessTreeRSSBytes", "FrozenRSSCapBytes"):
            result[field] = _optional_number(row.get(field), field)
    return result


def import_step2_uniform_rows(
    step2_root: Path, reuse_audit: Path | Mapping, *,
    expected_catalog_sha256: str, expected_commit: str,
    runner_path: Path | None = None,
) -> list[dict]:
    audit = validate_reuse_audit(reuse_audit)
    root = Path(step2_root).resolve()
    path = root / "per_run_results.csv"
    runner = _load_task6_runner(runner_path)
    authenticated = runner.authenticate_step2_uniform(
        root, expected_catalog_sha256, expected_commit
    )
    _validated_step2_audit_paths(root, audit, authenticated)
    canonical = authenticated["canonical_source_paths"]
    if (
        path.resolve() != Path(str(canonical.get("per_run_results", ""))).resolve()
        or (root / "checksums.json").resolve()
        != Path(str(canonical.get("checksums", ""))).resolve()
    ):
        raise ValueError("100K reuse audit canonical source path identity mismatch")
    raw = authenticated.get("rows")
    if not isinstance(raw, list):
        raise ValueError("canonical Step 2 authentication returned no per-run rows")
    rows = []
    required = {
        "Distribution", "RepeatSeed", "Method", "RangeRatio",
        "FixedBudgetSearchEf", "FixedBudgetCandidatePoolSize",
        "FixedBudgetRecall", "FixedBudgetQPS", "RecallMatchedSearchEf",
        "RecallMatchedCandidatePoolSize", "ValidationTargetReached",
        "ValidationRecall", "RecallMatchedQPS", "TestAchievedRecall",
        "TestRecallQualified", "PeakRSSBytes", "MaintenanceTimeMs",
        "IndexSizeBytes", "FrozenExperimentCommit", "AttrsSha256",
        "GroundTruthSha256",
    }
    if not raw or not required.issubset(raw[0]):
        raise ValueError("canonical Step 2 per-run schema is incomplete")
    for item in raw:
        if item["Distribution"] != "Uniform":
            continue
        normalized = dict(item)
        normalized.update({
            "Scale": 100_000, "ScaleSlug": "100k",
            "Seed": item["RepeatSeed"], "Status": "SUCCESS",
            "Attempted": False, "ResultSource": "phase8_step2_uniform_reuse",
            "BlockedBy": "", "EvidencePath": str(path.resolve()),
        })
        rows.append(normalize_row(normalized))
    coordinates = {
        (row["Method"], row["Seed"], row["RangeRatio"]) for row in rows
    }
    expected = {(method, seed, ratio) for method in METHODS for seed in SEEDS
                for ratio in RATIOS}
    if len(rows) != 60 or coordinates != expected:
        raise ValueError("canonical Step 2 Uniform coordinate grid is not exact")
    return rows


def _evidence_path(root: Path, value: object) -> Path:
    path = Path(str(value))
    return path if path.is_absolute() else Path(root) / path


def _status_coordinate(row: Mapping) -> tuple[str, int, int]:
    try:
        method = str(row["Method"])
        scale = int(row["Scale"])
        seed = int(row["Seed"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("resource status coordinate identity is invalid") from error
    if method not in {"cell", "hnsw", "primary", "winfilter-p1"}:
        raise ValueError("resource status method identity is invalid")
    if scale not in SCALE_SLUGS or seed not in SEEDS:
        raise ValueError("resource status coordinate identity is invalid")
    return method, scale, seed


def _blocked_coordinate(method: str, scale: int, seed: int) -> str:
    return f"{method}/{SCALE_SLUGS[scale]}/seed{seed}"


def validate_resource_status_rows(
    root: Path, rows: Sequence[Mapping], cap_bytes: int,
    runner_path: Path | None = None,
) -> dict[tuple[str, int, int], dict]:
    """Authenticate every limiter and inherited cutoff through Task 6 evidence."""
    root = Path(root)
    runner = _load_task6_runner(runner_path)
    by_coordinate = {_status_coordinate(row): row for row in rows}
    if len(by_coordinate) != len(rows):
        raise ValueError("duplicate resource status coordinate")
    limiter_coordinates = defaultdict(list)
    for coordinate, row in by_coordinate.items():
        if str(row.get("Status")) == "RESOURCE_LIMIT_RSS":
            limiter_coordinates[coordinate[0]].append(coordinate)
    multiple = {
        method: coordinates for method, coordinates in limiter_coordinates.items()
        if len(coordinates) > 1
    }
    if multiple:
        raise ValueError(f"multiple resource limiters for one method: {multiple}")
    reports: dict[tuple[str, int, int], dict] = {}
    for coordinate, row in by_coordinate.items():
        method, scale, seed = coordinate
        status = str(row.get("Status"))
        attempted = _boolean(row.get("Attempted"), "Attempted")
        source = str(row.get("ResultSource", ""))
        if status == "RESOURCE_LIMIT_RSS":
            if not attempted or source != "child_run" or row.get("BlockedBy"):
                raise ValueError("resource limiter status semantics are invalid")
            evidence = _evidence_path(root, row.get("EvidencePath", ""))
            if evidence.is_symlink() or not evidence.is_file():
                raise ValueError("resource limiter evidence is missing")
            report = _load_json(evidence)
            try:
                observed = runner.validate_monitor_report(report, cap_bytes)
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"resource limiter monitor evidence is invalid: {error}") from error
            if observed != "RESOURCE_LIMIT_RSS":
                raise ValueError("resource limiter monitor status is not RESOURCE_LIMIT_RSS")
            if report.get("orchestrator_coordinate") != {
                "method": method, "scale": scale, "scale_slug": SCALE_SLUGS[scale],
                "seed": seed,
            }:
                raise ValueError("resource limiter monitor coordinate identity mismatch")
            reports[coordinate] = report
        elif status == "NOT_ATTEMPTED_AFTER_RESOURCE_LIMIT":
            if attempted or source != "resource_cutoff":
                raise ValueError("inherited resource status semantics are invalid")
        else:
            raise ValueError(f"non-resource status passed to resource validator: {status}")
    for coordinate, row in by_coordinate.items():
        if row["Status"] != "NOT_ATTEMPTED_AFTER_RESOURCE_LIMIT":
            continue
        method, _scale, _seed = coordinate
        blocked = str(row.get("BlockedBy", ""))
        limiter = next((candidate for candidate in reports
                        if candidate[0] == method
                        and _blocked_coordinate(*candidate) == blocked), None)
        if limiter is None:
            raise ValueError("inherited resource row blocker is missing or wrong-method")
        _limiter_method, limiter_scale, limiter_seed = limiter
        if not (
            _scale > limiter_scale
            or (_scale == limiter_scale and _seed > limiter_seed)
        ):
            raise ValueError(
                "inherited resource row is not causally after its limiter"
            )
        inherited_evidence = _evidence_path(root, row.get("EvidencePath", ""))
        limiter_evidence = _evidence_path(root, by_coordinate[limiter]["EvidencePath"])
        if inherited_evidence.resolve() != limiter_evidence.resolve():
            raise ValueError("inherited resource row evidence differs from blocker")
        reports[coordinate] = reports[limiter]
    return reports


def resource_row(*, scale: int, method: str, seed: int, ratio: str,
                 status: str, attempted: bool, evidence_path: str,
                 blocked_by: str = "", observed_rss: object = "NA",
                 cap_bytes: object = "NA") -> dict:
    source = "child_run" if status == "RESOURCE_LIMIT_RSS" else "resource_cutoff"
    return normalize_row({
        "Scale": scale, "ScaleSlug": SCALE_SLUGS[scale], "Method": method,
        "Seed": seed, "RangeRatio": ratio, "Status": status,
        "Attempted": attempted, "ResultSource": source,
        "BlockedBy": blocked_by, "EvidencePath": evidence_path,
        "ObservedMaximumProcessTreeRSSBytes": observed_rss,
        "FrozenRSSCapBytes": cap_bytes,
    })


def _inclusive(values: Sequence[float], prefix: str) -> dict:
    ordered = sorted(float(value) for value in values)
    if not ordered or any(not math.isfinite(value) for value in ordered):
        raise ValueError(f"no valid successful observations for {prefix}")
    if len(ordered) == 1:
        q1 = q3 = ordered[0]
    else:
        q1, _, q3 = statistics.quantiles(ordered, n=4, method="inclusive")
    return {
        f"{prefix}Q1": q1, f"{prefix}Median": statistics.median(ordered),
        f"{prefix}Q3": q3, f"{prefix}IQR": q3 - q1,
    }


def _source(group: Sequence[Mapping]) -> str:
    values = {str(row["ResultSource"]) for row in group}
    if values == {"phase8_step2_uniform_reuse"}:
        return "phase8_step2_uniform_reuse"
    if values == {"child_run"}:
        return "child_run"
    if values.issubset({"child_run", "resource_cutoff"}):
        return "resource_terminal"
    raise ValueError(f"inconsistent ResultSource group: {sorted(values)}")


def _group_rows(rows: Sequence[Mapping]) -> dict[tuple[int, str, str], list[dict]]:
    grouped = defaultdict(list)
    seen = set()
    for raw in rows:
        row = normalize_row(raw)
        identity = (row["Scale"], row["Method"], row["Seed"], row["RangeRatio"])
        if identity in seen:
            raise ValueError(f"duplicate per-run coordinate: {identity}")
        seen.add(identity)
        grouped[(row["Scale"], row["Method"], row["RangeRatio"])].append(row)
    return grouped


def _aggregate_groups(rows: Sequence[Mapping]) -> list[dict]:
    output = []
    for (scale, method, ratio), group in sorted(_group_rows(rows).items()):
        seeds = {row["Seed"] for row in group}
        if seeds != set(SEEDS) or len(group) != 5:
            raise ValueError(
                f"successful or resource group requires five distinct seeds: "
                f"{scale}/{method}/{ratio}"
            )
        statuses = {row["Status"] for row in group}
        if statuses & INVALID_STATUSES:
            raise ValueError(f"unexpected terminal invalidates aggregation: {statuses}")
        source = _source(group)
        base = {
            "Scale": scale, "ScaleSlug": SCALE_SLUGS[scale], "Method": method,
            "RangeRatio": ratio, "ResultSource": source,
            "SuccessfulSeedCount": sum(row["Status"] == "SUCCESS" for row in group),
        }
        if statuses != {"SUCCESS"}:
            if not statuses.issubset({"SUCCESS", *RESOURCE_STATUSES}):
                raise ValueError(f"unsupported mixed status group: {statuses}")
            base["Status"] = (
                "RESOURCE_LIMIT_RSS" if "RESOURCE_LIMIT_RSS" in statuses
                else "NOT_ATTEMPTED_AFTER_RESOURCE_LIMIT"
            )
            base.update({field: "NA" for field in PERFORMANCE_STAT_FIELDS})
            base.update({
                "QualifiedSeedCount": 0, "StableQualified": "false",
                "StrongestQualifiedBaseline": "NA",
                "StrongestQualifiedBaselineQPSMedian": "NA",
                "CellSpeedupVsStrongestQualifiedBaseline": "NA",
            })
            output.append(base)
            continue

        base["Status"] = "SUCCESS"
        metric_fields = {
            "RecallMatchedQPS": "RecallMatchedQPS",
            "TestAchievedRecall": "TestAchievedRecall",
            "FixedBudgetRecall": "FixedBudgetRecall",
            "FixedBudgetQPS": "FixedBudgetQPS",
            "CumulativeMaintenanceTimeMs": "MaintenanceTimeMs",
            "PeakRSSBytes": "PeakRSSBytes", "IndexSizeBytes": "IndexSizeBytes",
        }
        for prefix, field in metric_fields.items():
            base.update(_inclusive([row[field] for row in group], prefix))
        normalized_fields = {
            "RecallMatchedQPSPerObject": "RecallMatchedQPS",
            "FixedBudgetQPSPerObject": "FixedBudgetQPS",
            "CumulativeMaintenanceTimeMsPerObject": "MaintenanceTimeMs",
            "PeakRSSBytesPerObject": "PeakRSSBytes",
            "IndexSizeBytesPerObject": "IndexSizeBytes",
        }
        for prefix, field in normalized_fields.items():
            base.update(_inclusive([float(row[field]) / scale for row in group], prefix))
        for prefix in (
            "AverageTouchedCells", "TotalCells", "NonEmptyCells", "DSGCells",
            "ExactListCells", "IndexedLabelCount",
        ):
            values = [row[prefix] for row in group if row[prefix] != "NA"]
            if values:
                if len(values) != 5:
                    raise ValueError(f"partial successful metric observations: {prefix}")
                base.update(_inclusive(values, prefix))
            else:
                base.update({f"{prefix}{suffix}": "NA"
                             for suffix in ("Q1", "Median", "Q3", "IQR")})
        qualified = sum(bool(row["TestRecallQualified"]) for row in group)
        base.update({
            "QualifiedSeedCount": qualified,
            "StableQualified": "true" if qualified == 5 else "false",
            "StrongestQualifiedBaseline": "NA",
            "StrongestQualifiedBaselineQPSMedian": "NA",
            "CellSpeedupVsStrongestQualifiedBaseline": "NA",
        })
        output.append(base)
    return output


def aggregate(rows: Sequence[Mapping]) -> list[dict]:
    summaries = _aggregate_groups(rows)
    by_coordinate = defaultdict(list)
    for row in summaries:
        by_coordinate[(row["Scale"], row["RangeRatio"])].append(row)
    for group in by_coordinate.values():
        baselines = [
            row for row in group
            if row["Method"] != "Cell-DSG" and row["Status"] == "SUCCESS"
            and row["StableQualified"] == "true"
        ]
        baseline = max(baselines, key=lambda row: row["RecallMatchedQPSMedian"],
                       default=None)
        cell = next((row for row in group if row["Method"] == "Cell-DSG"), None)
        if cell is not None and baseline is not None:
            cell["StrongestQualifiedBaseline"] = baseline["Method"]
            cell["StrongestQualifiedBaselineQPSMedian"] = baseline[
                "RecallMatchedQPSMedian"
            ]
            if cell["Status"] == "SUCCESS" and cell["StableQualified"] == "true":
                cell["CellSpeedupVsStrongestQualifiedBaseline"] = (
                    cell["RecallMatchedQPSMedian"]
                    / baseline["RecallMatchedQPSMedian"]
                )
    return summaries


def qualification(rows: Sequence[Mapping]) -> dict:
    summaries = aggregate(rows)
    if len(summaries) != 1:
        raise ValueError("qualification() requires exactly one scale/method/ratio group")
    return {field: summaries[0][field] for field in QUALIFICATION_FIELDS}


def _resolve_evidence(root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def _child_success_rows(
    root: Path, status: Mapping, cap_bytes: int, runner_path: Path | None = None
) -> list[dict]:
    scale, seed = int(status["Scale"]), int(status["Seed"])
    method_slug = str(status["Method"])
    method = METHOD_SLUGS[method_slug]
    child = root / "child_runs" / SCALE_SLUGS[scale] / method_slug / f"seed_{seed}"
    raw = _load_csv(child / "raw/checkpoint_metrics.csv")
    queries = [row for row in raw if row.get("record_type") == "query"
               and int(row.get("current_size", -1)) == scale]
    final = {( _ratio(row["range_ratio"]), row["budget_mode"]): row for row in queries}
    if len(queries) != 6 or set(final) != {
        (ratio, budget) for ratio in RATIOS for budget in ("fixed", "recall_matched")
    }:
        raise ValueError("successful child final query grid is not exact")
    maintenance = [row for row in raw if row.get("record_type") == "maintenance"]
    if {int(row["batch_index"]) for row in maintenance} != set(range(1, 16)):
        raise ValueError("successful child maintenance grid is not exact")
    maintenance_ms = sum(_number(row["total_maintenance_time_ms"],
                                 "total_maintenance_time_ms") for row in maintenance)
    builds = [row for row in raw if row.get("record_type") == "build"]
    if len(builds) != 1:
        raise ValueError("successful child build record is not exact")
    diagnostics = [row for row in raw if row.get("record_type") == "cell_diagnostics"
                   and int(row.get("current_size", -1)) == scale]
    if method == "Cell-DSG":
        if len(diagnostics) != 1:
            raise ValueError("Cell successful child lacks final diagnostics")
        diagnostic = diagnostics[0]
        index_bytes = diagnostic["index_size_bytes"]
    else:
        if diagnostics:
            raise ValueError("non-Cell successful child has Cell diagnostics")
        diagnostic = {}
        index_bytes = builds[0]["initial_index_size_bytes"]
    config = _load_json(child / "run_config.json")
    monitor = _load_json(_resolve_evidence(root, str(status["EvidencePath"])))
    runner = _load_task6_runner(runner_path)
    try:
        observed_status = runner.validate_monitor_report(monitor, cap_bytes)
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"successful status row monitor evidence is invalid: {error}") from error
    if observed_status != "SUCCESS":
        raise ValueError("successful status row monitor is not successful")
    if monitor.get("orchestrator_coordinate") != {
        "method": method_slug, "scale": scale, "scale_slug": SCALE_SLUGS[scale],
        "seed": seed,
    }:
        raise ValueError("successful status row monitor coordinate identity mismatch")
    observed_rss = _number(monitor.get("maximum_process_tree_rss_bytes"),
                           "maximum_process_tree_rss_bytes")
    if monitor.get("rss_cap_bytes") != cap_bytes or observed_rss > cap_bytes:
        raise ValueError("successful status row authoritative RSS/cap mismatch")
    trials_path = child / "tuning/all_trials.csv"
    trials = _load_csv(trials_path) if trials_path.is_file() else []
    output = []
    for ratio in RATIOS:
        fixed, matched = final[(ratio, "fixed")], final[(ratio, "recall_matched")]
        validation = [
            _number(row.get("recall"), "validation recall") for row in trials
            if _ratio(row.get("range_ratio", row.get("ratio"))) == ratio
            and str(row.get("search_ef", row.get("ef"))) == str(matched["search_ef"])
            and str(row.get("candidate_pool_size", row.get("pool")))
            == str(matched["candidate_pool_size"])
        ]
        validation_recall = statistics.median(validation) if validation else _number(
            matched["current_state_recall"], "ValidationRecall"
        )
        output.append(normalize_row({
            "Scale": scale, "ScaleSlug": SCALE_SLUGS[scale], "Method": method,
            "Seed": seed, "RangeRatio": ratio, "Status": "SUCCESS",
            "Attempted": True, "ResultSource": "child_run", "BlockedBy": "",
            "EvidencePath": status["EvidencePath"], "FixedBudgetSearchEf": fixed["search_ef"],
            "FixedBudgetCandidatePoolSize": fixed["candidate_pool_size"],
            "FixedBudgetRecall": fixed["current_state_recall"],
            "FixedBudgetQPS": fixed["query_qps"],
            "RecallMatchedSearchEf": matched["search_ef"],
            "RecallMatchedCandidatePoolSize": matched["candidate_pool_size"],
            "ValidationTargetReached": matched["target_reached"],
            "ValidationRecall": validation_recall,
            "RecallMatchedQPS": matched["query_qps"],
            "TestAchievedRecall": matched["current_state_recall"],
            "TestRecallQualified": _number(matched["current_state_recall"], "recall") >= .985,
            "PeakRSSBytes": observed_rss, "MaintenanceTimeMs": maintenance_ms,
            "IndexSizeBytes": index_bytes,
            "AverageTouchedCells": matched.get("avg_touched_cells", "NA"),
            "TotalCells": diagnostic.get("total_cells", "NA"),
            "NonEmptyCells": diagnostic.get("non_empty_cells", "NA"),
            "DSGCells": diagnostic.get("dsg_cells", "NA"),
            "ExactListCells": diagnostic.get("exact_list_cells", "NA"),
            "IndexedLabelCount": diagnostic.get("indexed_label_count", "NA"),
            "ObservedMaximumProcessTreeRSSBytes": observed_rss,
            "FrozenRSSCapBytes": cap_bytes,
            "FrozenExperimentCommit": config.get("git_commit", ""),
            "AttrsSha256": config.get("attrs_sha256", ""),
            "GroundTruthSha256": config.get("groundtruth_sha256", ""),
        }))
    return output


def collect_per_run_rows(
    root: Path, step2_root: Path | None = None,
    reuse_audit: Path | Mapping | None = None,
    runner_path: Path | None = None,
) -> list[dict]:
    root = Path(root)
    manifest = _load_json(root / "manifest.json")
    cap = manifest.get("safe_child_rss_cap_bytes")
    if isinstance(cap, bool) or not isinstance(cap, int) or cap <= 0:
        raise ValueError("manifest safe_child_rss_cap_bytes is invalid")
    status_rows = _load_csv(root / "run_status.csv")
    status_by_coordinate = {}
    for row in status_rows:
        coordinate = (str(row["Method"]), int(row["Scale"]), int(row["Seed"]))
        if coordinate in status_by_coordinate:
            raise ValueError(f"duplicate run_status coordinate: {coordinate}")
        status_by_coordinate[coordinate] = row
    expected = {(slug, scale, seed) for slug in ("cell", "hnsw", "primary", "winfilter-p1")
                for scale in SCALE_SLUGS for seed in SEEDS}
    if set(status_by_coordinate) != expected:
        raise ValueError("run_status coordinate grid is incomplete or unexpected")
    audit_value = reuse_audit or root / "scale_100k_reuse_audit.json"
    audit = validate_reuse_audit(audit_value)
    canonical_per_run = [
        Path(value).resolve() for value in audit.get("canonical_source_paths", [])
        if Path(value).name == "per_run_results.csv"
    ]
    if len(canonical_per_run) != 1:
        raise ValueError("100K reuse audit must name one canonical per_run_results.csv")
    audited_step2_root = canonical_per_run[0].parent
    if step2_root is not None and Path(step2_root).resolve() != audited_step2_root:
        raise ValueError("requested Step 2 root differs from reuse-audit canonical source")
    config_values = manifest.get("config_values")
    if not isinstance(config_values, Mapping):
        raise ValueError("manifest lacks frozen Step 2 config identity")
    expected_catalog = str(config_values.get("STEP2_CHECKSUMS_SHA256", ""))
    expected_commit = str(config_values.get("STEP2_FROZEN_COMMIT", ""))
    imported_rows = import_step2_uniform_rows(
        audited_step2_root, audit,
        expected_catalog_sha256=expected_catalog,
        expected_commit=expected_commit, runner_path=runner_path,
    )
    rows = list(imported_rows)
    resource_status_rows = [
        row for (_method, scale, _seed), row in status_by_coordinate.items()
        if scale != 100_000 and row["Status"] in RESOURCE_STATUSES
    ]
    resource_reports = validate_resource_status_rows(
        root, resource_status_rows, cap, runner_path
    ) if resource_status_rows else {}
    for (method_slug, scale, seed), status in sorted(status_by_coordinate.items()):
        if scale == 100_000:
            if (status["Status"] != "SUCCESS"
                    or status["ResultSource"] != "phase8_step2_uniform_reuse"
                    or _boolean(status["Attempted"], "Attempted")):
                raise ValueError("100K run_status does not match canonical reuse")
            continue
        state = status["Status"]
        if state == "SUCCESS":
            rows.extend(_child_success_rows(root, status, cap, runner_path))
        elif state in RESOURCE_STATUSES:
            report = resource_reports[(method_slug, scale, seed)]
            observed = report["maximum_process_tree_rss_bytes"]
            for ratio in RATIOS:
                rows.append(resource_row(
                    scale=scale, method=method_slug, seed=seed, ratio=ratio,
                    status=state, attempted=_boolean(status["Attempted"], "Attempted"),
                    evidence_path=status["EvidencePath"], blocked_by=status["BlockedBy"],
                    observed_rss=observed, cap_bytes=cap,
                ))
        else:
            raise ValueError(f"unexpected terminal invalidates aggregation: {state}")
    expected_per_run = len(METHODS) * len(SCALE_SLUGS) * len(SEEDS) * len(RATIOS)
    if len(rows) != expected_per_run:
        raise ValueError("normalized per-run coordinate count is not exact")
    return rows


def _resource_summary(rows: Sequence[Mapping], summaries: Sequence[Mapping],
                      cap_bytes: int) -> list[dict]:
    grouped = defaultdict(list)
    for raw in rows:
        row = normalize_row(raw)
        grouped[(row["Scale"], row["Method"])].append(row)
    result = []
    for (scale, method), group in sorted(grouped.items()):
        per_seed = {}
        for row in group:
            prior = per_seed.setdefault(row["Seed"], row)
            if prior["Status"] != row["Status"]:
                raise ValueError("status differs across ratios for one run")
        statuses = {row["Status"] for row in per_seed.values()}
        status = ("RESOURCE_LIMIT_RSS" if "RESOURCE_LIMIT_RSS" in statuses else
                  "NOT_ATTEMPTED_AFTER_RESOURCE_LIMIT" if statuses & RESOURCE_STATUSES else
                  "SUCCESS")
        success_rss = [row["PeakRSSBytes"] for row in per_seed.values()
                       if row["Status"] == "SUCCESS"]
        rss_stats = (_inclusive(success_rss, "PeakRSSBytes")
                     if status == "SUCCESS" else
                     {f"PeakRSSBytes{x}": "NA" for x in ("Q1", "Median", "Q3", "IQR")})
        observed = [row["ObservedMaximumProcessTreeRSSBytes"] for row in per_seed.values()
                    if row["ObservedMaximumProcessTreeRSSBytes"] != "NA"]
        result.append({
            "Scale": scale, "ScaleSlug": SCALE_SLUGS[scale], "Method": method,
            "Status": status,
            "ResultSource": _source(list(per_seed.values())),
            "SuccessfulSeedCount": sum(row["Status"] == "SUCCESS" for row in per_seed.values()),
            "AttemptedSeedCount": sum(bool(row["Attempted"]) for row in per_seed.values()),
            "ResourceLimitedSeedCount": sum(row["Status"] == "RESOURCE_LIMIT_RSS"
                                             for row in per_seed.values()),
            "NotAttemptedSeedCount": sum(row["Status"] == "NOT_ATTEMPTED_AFTER_RESOURCE_LIMIT"
                                          for row in per_seed.values()),
            "FrozenRSSCapBytes": cap_bytes,
            "ObservedMaximumProcessTreeRSSBytes": max(observed) if observed else "NA",
            "EvidencePaths": ";".join(sorted({row["EvidencePath"] for row in per_seed.values()
                                               if row["EvidencePath"]})),
            **rss_stats,
        })
    return result


def _checksum_tree(root: Path) -> dict[str, dict[str, object]]:
    catalog = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"refusing symlink in result tree: {path.relative_to(root)}")
        if not path.is_file():
            continue
        relative = path.relative_to(root).as_posix()
        if relative in {"checksums.json", "completion_status.json"}:
            continue
        data = path.read_bytes()
        catalog[relative] = {"size": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    return catalog


def _atomic_copy(source: Path, destination: Path) -> None:
    payload = source.read_bytes()
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if destination.is_symlink() or not destination.is_file():
            raise ValueError(f"analysis input destination is not a regular file: {destination}")
        if destination.read_bytes() != payload:
            raise ValueError(f"existing analysis input differs from frozen source: {destination}")
        return
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            "wb", dir=destination.parent, prefix=f".{destination.name}.",
            suffix=".tmp", delete=False,
        ) as output:
            temporary = Path(output.name)
            output.write(payload)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, destination)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def materialize_analysis_inputs(root: Path, manifest: Mapping | None = None) -> dict:
    """Copy frozen external audit summaries into the required result-root slots."""
    root = Path(root)
    manifest = dict(manifest) if manifest is not None else _load_json(root / "manifest.json")
    identities = manifest.get("scale_and_shared_inputs")
    if not isinstance(identities, Mapping) or not identities:
        raise ValueError("manifest scale_and_shared_inputs identity is missing")
    first = next(iter(identities.values()))
    if not isinstance(first, Mapping):
        raise ValueError("manifest scale/shared identity is malformed")
    scale = first.get("scale")
    shared = first.get("shared")
    if not isinstance(scale, Mapping) or not isinstance(shared, Mapping):
        raise ValueError("manifest scale/shared identity is malformed")
    scale_manifest = Path(str(scale.get("manifest_path", "")))
    shared_scale = Path(str(shared.get("path", "")))
    if not scale_manifest.is_absolute() or not shared_scale.is_absolute():
        raise ValueError("manifest scale/shared paths must be absolute")
    scale_root = scale_manifest.parent.parent
    workload_preparation_root = shared_scale.parent.parent
    source_by_name = {
        "dataset_scale_audit.json": scale_root / "dataset_scale_audit.json",
        "attribute_prefix_audit.json": scale_root / "attribute_prefix_audit.json",
        "query_selectivity_summary.csv": workload_preparation_root / "query_selectivity_summary.csv",
        "a0_fraction_summary.csv": workload_preparation_root / "a0_fraction_summary.csv",
        "cell_occupancy_by_scale.csv": workload_preparation_root / "cell_occupancy_by_scale.csv",
        "groundtruth_manifest.json": workload_preparation_root / "groundtruth_manifest.json",
    }
    audit = {}
    for name, source in source_by_name.items():
        if source.is_symlink() or not source.is_file():
            raise ValueError(f"frozen analysis input is missing or not regular: {source}")
        _atomic_copy(source, root / name)
        payload = source.read_bytes()
        audit[name] = {
            "source_path": str(source.resolve()), "size": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
        }
    return audit


def canonical_step2_input_identities(
    reuse_audit: Path | Mapping, manifest: Mapping, step2_root: Path,
    runner_path: Path | None = None,
) -> dict[str, dict[str, object]]:
    audit = validate_reuse_audit(reuse_audit)
    config = manifest.get("config_values")
    if not isinstance(config, Mapping):
        raise ValueError("manifest lacks frozen Step 2 config identity")
    expected_catalog = str(config.get("STEP2_CHECKSUMS_SHA256", ""))
    expected_commit = str(config.get("STEP2_FROZEN_COMMIT", ""))
    root = Path(step2_root).resolve()
    runner = _load_task6_runner(runner_path)
    authenticated = runner.authenticate_step2_uniform(
        root, expected_catalog, expected_commit
    )
    paths = _validated_step2_audit_paths(root, audit, authenticated)
    canonical = authenticated["canonical_source_paths"]
    per_run_path = Path(str(canonical["per_run_results"])).resolve()
    catalog_path = Path(str(canonical["checksums"])).resolve()
    if paths.count(per_run_path) != 1 or paths.count(catalog_path) != 1:
        raise ValueError("reuse audit canonical Step 2 input paths are not exact")
    result = {}
    for label, path in (
        ("canonical_step2_per_run", per_run_path),
        ("canonical_step2_catalog", catalog_path),
    ):
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"canonical Step 2 input is missing: {path}")
        payload = path.read_bytes()
        result[label] = {
            "source_path": str(path), "size": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
        }
    if result["canonical_step2_catalog"]["sha256"] != expected_catalog:
        raise ValueError("canonical Step 2 catalog identity differs from manifest")
    return result


def publish_results(root: Path, rows: Sequence[Mapping], cap_bytes: int,
                    input_artifacts: Mapping | None = None) -> list[dict]:
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    normalized = [normalize_row(row) for row in rows]
    summaries = aggregate(normalized)
    qualification_rows = [{field: row[field] for field in QUALIFICATION_FIELDS}
                          for row in summaries]
    fixed_fields = (
        "Scale", "ScaleSlug", "Method", "RangeRatio", "Status", "ResultSource",
        "SuccessfulSeedCount", "FixedBudgetRecallQ1", "FixedBudgetRecallMedian",
        "FixedBudgetRecallQ3", "FixedBudgetRecallIQR", "FixedBudgetQPSQ1",
        "FixedBudgetQPSMedian", "FixedBudgetQPSQ3", "FixedBudgetQPSIQR",
    )
    matched_fields = (
        "Scale", "ScaleSlug", "Method", "RangeRatio", "Status", "ResultSource",
        "SuccessfulSeedCount", "RecallMatchedQPSQ1", "RecallMatchedQPSMedian",
        "RecallMatchedQPSQ3", "RecallMatchedQPSIQR", "TestAchievedRecallQ1",
        "TestAchievedRecallMedian", "TestAchievedRecallQ3",
        "TestAchievedRecallIQR", "QualifiedSeedCount", "StableQualified",
    )
    fixed = [{field: row[field] for field in fixed_fields} for row in summaries]
    matched = [{field: row[field] for field in matched_fields} for row in summaries]
    resources = _resource_summary(normalized, summaries, cap_bytes)
    _atomic_csv(root / "per_run_results.csv", PER_RUN_FIELDS, normalized)
    _atomic_csv(root / "fixed_budget_results.csv", fixed_fields, fixed)
    _atomic_csv(root / "recall_matched_results.csv", matched_fields, matched)
    _atomic_csv(root / "qualification_summary.csv", QUALIFICATION_FIELDS,
                qualification_rows)
    _atomic_csv(root / "resource_summary.csv", RESOURCE_FIELDS, resources)
    _atomic_csv(root / "scalability_summary.csv", SUMMARY_FIELDS, summaries)
    _atomic_json(root / "analysis_audit.json", {
        "format_version": 1, "status": "PASS", "per_run_row_count": len(normalized),
        "summary_group_count": len(summaries), "distinct_seed_requirement": 5,
        "stable_qualified_threshold": 0.985,
        "stable_qualified_rule": "all_five_test_recalls_at_least_threshold",
        "quartile_method": "statistics.quantiles(n=4, method=inclusive)",
        "resource_performance_representation": "NA",
        "rss_field": "maximum_process_tree_rss_bytes",
        "safe_child_rss_cap_bytes": cap_bytes,
        "result_sources": sorted({row["ResultSource"] for row in normalized}),
        "input_artifacts": dict(input_artifacts or {}),
    })
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        _atomic_json(manifest_path, {
            "format_version": 1, "mode_family": "phase8_scalability_analysis"
        })
    _atomic_text(root / "README.md",
        "# Phase 8 SIFT scalability benchmark\n\n"
        "This result tree contains strict five-seed summaries. Resource-limited "
        "groups use `NA` for performance fields; they are not zero-valued samples.\n",
    )
    _atomic_json(root / "checksums.json", _checksum_tree(root))
    return summaries


def run(root: Path, step2_root: Path | None = None,
        reuse_audit: Path | None = None) -> None:
    root = Path(root)
    manifest = _load_json(root / "manifest.json")
    input_artifacts = materialize_analysis_inputs(root, manifest)
    inherited = (
        "manifest.json", "scale_100k_reuse_audit.json", "dataset_scale_audit.json",
        "attribute_prefix_audit.json", "query_selectivity_summary.csv",
        "a0_fraction_summary.csv", "cell_occupancy_by_scale.csv",
        "groundtruth_manifest.json", "pilot_scaling_status.csv", "run_status.csv",
    )
    missing = [name for name in inherited if not (root / name).is_file()]
    if missing:
        raise ValueError(f"required inherited scalability artifacts are missing: {missing}")
    cap = manifest.get("safe_child_rss_cap_bytes")
    if isinstance(cap, bool) or not isinstance(cap, int) or cap <= 0:
        raise ValueError("manifest safe_child_rss_cap_bytes is invalid")
    rows = collect_per_run_rows(root, step2_root, reuse_audit)
    audit_value = reuse_audit or root / "scale_100k_reuse_audit.json"
    audit = validate_reuse_audit(audit_value)
    canonical_per_run = [
        Path(value).resolve() for value in audit["canonical_source_paths"]
        if Path(value).name == "per_run_results.csv"
    ]
    if len(canonical_per_run) != 1:
        raise ValueError("100K reuse audit must name one canonical per_run_results.csv")
    authenticated_step2_root = canonical_per_run[0].parent
    input_artifacts.update(canonical_step2_input_identities(
        audit_value, manifest, authenticated_step2_root
    ))
    publish_results(root, rows, cap, input_artifacts)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-root", type=Path, required=True)
    parser.add_argument("--step2-result-root", type=Path)
    parser.add_argument("--reuse-audit", type=Path)
    args = parser.parse_args()
    try:
        run(args.result_root, args.step2_result_root, args.reuse_audit)
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
