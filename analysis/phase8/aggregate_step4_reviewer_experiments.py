#!/usr/bin/env python3
"""Aggregate the narrowly scoped Phase 8 Step 4 reviewer experiments."""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import os
import statistics
import tempfile
from pathlib import Path
from typing import Mapping, Sequence


SEGMENTS = (2, 4, 8)
MIN_CELL_SIZES = (32, 64, 128)
SEEDS = (2025, 2026, 2027)
TERMINAL = {"SUCCESS", "RESOURCE_LIMIT_RSS"}

RESULT_FIELDS = (
    "SegmentsPerAttr", "MinCellSize", "Seed", "Status", "RecallAt10", "QPS",
    "MaintenanceTimeMs", "IndexSizeBytes", "PeakRSSBytes", "LogicalCellCount",
    "NonEmptyCells", "DSGCells", "ExactListCells", "PromotionCount",
    "AverageCellSize", "MinimumObservedCellSize", "MaximumObservedCellSize",
    "CellSizeP50", "CellSizeP90", "CellSizeP99", "EvidencePath",
)

METRICS = (
    "RecallAt10", "QPS", "MaintenanceTimeMs", "IndexSizeBytes", "PeakRSSBytes",
    "LogicalCellCount", "NonEmptyCells", "DSGCells", "ExactListCells",
    "PromotionCount", "AverageCellSize", "MinimumObservedCellSize",
    "MaximumObservedCellSize", "CellSizeP50", "CellSizeP90", "CellSizeP99",
)


def _load_json(path: Path) -> dict:
    with Path(path).open(encoding="utf-8") as source:
        value = json.load(source)
    if not isinstance(value, dict):
        raise ValueError(f"JSON object required: {path}")
    return value


def _load_runner(path: Path):
    spec = importlib.util.spec_from_file_location("phase8_step3_runner", path)
    if spec is None or spec.loader is None:
        raise ValueError(f"cannot load Step 3 runner: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _number(value: object, label: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"invalid numeric {label}")
    try:
        result = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"invalid numeric {label}") from error
    if not math.isfinite(result):
        raise ValueError(f"non-finite {label}")
    return result


def _integer(value: object, label: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"invalid integer {label}")
    try:
        result = int(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"invalid integer {label}") from error
    if str(value).strip() not in {str(result), f"{result}.0"} or result < 0:
        raise ValueError(f"invalid integer {label}")
    return result


def _atomic_csv(path: Path, fields: Sequence[str], rows: Sequence[Mapping]) -> None:
    path = Path(path)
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


def _read_statuses(path: Path) -> dict[tuple[int, int, int], dict]:
    with Path(path).open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        rows = list(reader)
    expected = {(s, m, seed) for s in SEGMENTS for m in MIN_CELL_SIZES for seed in SEEDS}
    found: dict[tuple[int, int, int], dict] = {}
    for row in rows:
        coordinate = (
            _integer(row.get("SegmentsPerAttr"), "SegmentsPerAttr"),
            _integer(row.get("MinCellSize"), "MinCellSize"),
            _integer(row.get("Seed"), "Seed"),
        )
        if coordinate in found:
            raise ValueError(f"duplicate Step 4 status coordinate: {coordinate}")
        found[coordinate] = row
    if set(found) != expected:
        raise ValueError("Step 4 status matrix is not exact 3x3x3")
    if any(row.get("Status") not in TERMINAL for row in found.values()):
        raise ValueError("Step 4 status matrix is not fully terminal")
    return found


def _read_jsonl(path: Path) -> list[dict]:
    rows = []
    with Path(path).open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"invalid JSONL row {line_number}: {path}") from error
            if not isinstance(row, dict):
                raise ValueError(f"JSONL object required at row {line_number}: {path}")
            rows.append(row)
    return rows


def _success_result(
    root: Path, coordinate: tuple[int, int, int], status: Mapping,
    cap_bytes: int, runner,
) -> dict:
    segments, minimum, seed = coordinate
    child = root / "child_runs" / "sensitivity" / f"S{segments}_m{minimum}" / f"seed_{seed}"
    completion = _load_json(child / "completion_status.json")
    config = _load_json(child / "run_config.json")
    if completion.get("completion_status") != "SUCCESS" or config.get("coordinate") != {
        "segments_per_attr": segments, "min_cell_size": minimum, "seed": seed
    }:
        raise ValueError(f"successful Step 4 child identity mismatch: {coordinate}")
    runner.validate_checksum_tree(child, _load_json(child / "checksums.json"))
    raw = _read_jsonl(child / "raw" / "checkpoint_metrics.jsonl")
    builds = [row for row in raw if row.get("record_type") == "build"]
    maintenance = [row for row in raw if row.get("record_type") == "maintenance"]
    diagnostics = [row for row in raw if row.get("record_type") == "cell_diagnostics"]
    queries = [row for row in raw if row.get("record_type") == "query"]
    if len(raw) != 48 or len(builds) != 1:
        raise ValueError(f"Step 4 raw record count mismatch: {coordinate}")
    if {int(row.get("batch_index", -1)) for row in maintenance} != set(range(1, 16)):
        raise ValueError(f"Step 4 maintenance checkpoint grid mismatch: {coordinate}")
    if {int(row.get("batch_index", -1)) for row in diagnostics} != set(range(16)):
        raise ValueError(f"Step 4 diagnostic checkpoint grid mismatch: {coordinate}")
    if {int(row.get("batch_index", -1)) for row in queries} != set(range(16)):
        raise ValueError(f"Step 4 fixed-query checkpoint grid mismatch: {coordinate}")
    for row in raw:
        if row.get("method") != "cell" or int(row.get("repeat_seed", -1)) != seed:
            raise ValueError(f"Step 4 child raw identity mismatch: {coordinate}")
    for row in queries:
        if (
            float(row.get("range_ratio", -1)) != 0.01
            or row.get("budget_mode") != "fixed"
            or row.get("query_mode") != "current"
            or int(row.get("search_ef", -1)) != 200
            or int(row.get("candidate_pool_size", -1)) != 100
            or int(row.get("query_count", -1)) != 1000
        ):
            raise ValueError(f"Step 4 query protocol mismatch: {coordinate}")
    final_query = next(row for row in queries if int(row["batch_index"]) == 15)
    final_diagnostic = next(row for row in diagnostics if int(row["batch_index"]) == 15)
    if int(final_query.get("current_size", -1)) != 100_000 or int(
        final_diagnostic.get("current_size", -1)
    ) != 100_000:
        raise ValueError(f"Step 4 final checkpoint size mismatch: {coordinate}")
    monitor = _load_json(child / "monitor_report.json")
    observed = runner.validate_monitor_report(monitor, cap_bytes)
    if observed != "SUCCESS":
        raise ValueError(f"Step 4 successful child monitor mismatch: {coordinate}")
    maintenance_ms = sum(
        _number(row.get("total_maintenance_time_ms"), "maintenance time")
        for row in maintenance
    )
    promotion_count = sum(
        _integer(row.get("brute_to_dsg_transition_count"), "promotion count")
        for row in maintenance
    )
    return {
        "SegmentsPerAttr": segments, "MinCellSize": minimum, "Seed": seed,
        "Status": "SUCCESS",
        "RecallAt10": _number(final_query.get("current_state_recall"), "RecallAt10"),
        "QPS": _number(final_query.get("query_qps"), "QPS"),
        "MaintenanceTimeMs": maintenance_ms,
        "IndexSizeBytes": _integer(final_diagnostic.get("index_size_bytes"), "index size"),
        "PeakRSSBytes": _integer(monitor.get("maximum_process_tree_rss_bytes"), "Peak RSS"),
        "LogicalCellCount": _integer(final_diagnostic.get("total_cells"), "logical cells"),
        "NonEmptyCells": _integer(final_diagnostic.get("non_empty_cells"), "nonempty cells"),
        "DSGCells": _integer(final_diagnostic.get("dsg_cells"), "DSG cells"),
        "ExactListCells": _integer(final_diagnostic.get("exact_list_cells"), "exact cells"),
        "PromotionCount": promotion_count,
        "AverageCellSize": _number(final_diagnostic.get("average_cell_size"), "average cell size"),
        "MinimumObservedCellSize": _integer(final_diagnostic.get("minimum_cell_size"), "minimum cell size"),
        "MaximumObservedCellSize": _integer(final_diagnostic.get("maximum_cell_size"), "maximum cell size"),
        "CellSizeP50": _number(final_diagnostic.get("cell_size_p50"), "cell size p50"),
        "CellSizeP90": _number(final_diagnostic.get("cell_size_p90"), "cell size p90"),
        "CellSizeP99": _number(final_diagnostic.get("cell_size_p99"), "cell size p99"),
        "EvidencePath": status.get("EvidencePath", ""),
    }


def _resource_result(
    root: Path, coordinate: tuple[int, int, int], status: Mapping,
    cap_bytes: int, runner,
) -> dict:
    evidence = Path(str(status.get("EvidencePath", "")))
    if not evidence.is_absolute():
        evidence = root / evidence
    monitor = _load_json(evidence)
    if runner.validate_monitor_report(monitor, cap_bytes) != "RESOURCE_LIMIT_RSS":
        raise ValueError(f"Step 4 resource terminal evidence mismatch: {coordinate}")
    segments, minimum, seed = coordinate
    return {
        "SegmentsPerAttr": segments, "MinCellSize": minimum, "Seed": seed,
        "Status": "RESOURCE_LIMIT_RSS", "PeakRSSBytes": monitor["maximum_process_tree_rss_bytes"],
        "EvidencePath": status.get("EvidencePath", ""),
        **{field: "NA" for field in METRICS if field != "PeakRSSBytes"},
    }


def collect_results(root: Path, runner_path: Path) -> list[dict]:
    root = Path(root)
    cap = _load_json(root / "cap_identity_manifest.json").get("safe_child_rss_cap_bytes")
    if isinstance(cap, bool) or not isinstance(cap, int) or cap <= 0:
        raise ValueError("Step 4 cap identity is invalid")
    runner = _load_runner(runner_path)
    statuses = _read_statuses(root / "run_status.csv")
    results = []
    for coordinate in sorted(statuses):
        status = statuses[coordinate]
        if status["Status"] == "SUCCESS":
            results.append(_success_result(root, coordinate, status, cap, runner))
        else:
            results.append(_resource_result(root, coordinate, status, cap, runner))
    return results


def _quartiles(values: Sequence[float]) -> tuple[float, float]:
    if len(values) < 2:
        return values[0], values[0]
    q1, _, q3 = statistics.quantiles(values, n=4, method="inclusive")
    return q1, q3


def summarize_results(rows: Sequence[Mapping]) -> tuple[list[str], list[dict]]:
    fields = ["SegmentsPerAttr", "MinCellSize", "SuccessCount", "ResourceLimitCount"]
    for metric in METRICS:
        fields.extend((f"{metric}Median", f"{metric}Q1", f"{metric}Q3",
                       f"{metric}Min", f"{metric}Max"))
    summaries = []
    for segments in SEGMENTS:
        for minimum in MIN_CELL_SIZES:
            group = [row for row in rows if row["SegmentsPerAttr"] == segments
                     and row["MinCellSize"] == minimum]
            if len(group) != 3:
                raise ValueError("Step 4 summary group does not have three seeds")
            output = {
                "SegmentsPerAttr": segments, "MinCellSize": minimum,
                "SuccessCount": sum(row["Status"] == "SUCCESS" for row in group),
                "ResourceLimitCount": sum(row["Status"] == "RESOURCE_LIMIT_RSS" for row in group),
            }
            for metric in METRICS:
                values = [float(row[metric]) for row in group if row.get(metric) not in ("", "NA", None)]
                if not values:
                    for suffix in ("Median", "Q1", "Q3", "Min", "Max"):
                        output[f"{metric}{suffix}"] = "NA"
                    continue
                q1, q3 = _quartiles(values)
                output.update({
                    f"{metric}Median": statistics.median(values),
                    f"{metric}Q1": q1, f"{metric}Q3": q3,
                    f"{metric}Min": min(values), f"{metric}Max": max(values),
                })
            summaries.append(output)
    return fields, summaries


def summarize_promotion(root: Path) -> dict:
    source = Path(root) / "child_runs" / "promotion" / "promotion_microbench.csv"
    with source.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    by_repeat: dict[int, list[dict]] = {}
    for row in rows:
        by_repeat.setdefault(int(row["Repetition"]), []).append(row)
    if len(by_repeat) < 30 or any(len(group) != 12 for group in by_repeat.values()):
        raise ValueError("promotion microbenchmark repetition grid is incomplete")
    promotion = []
    normal_exact = []
    normal_dsg = []
    ratios = []
    for repetition, group in sorted(by_repeat.items()):
        events = [row for row in group if row["PromotionEvent"] == "true"]
        if len(events) != 1 or events[0]["CellSizeBefore"] != "63" or events[0]["CellSizeAfter"] != "64":
            raise ValueError(f"promotion threshold identity mismatch in repetition {repetition}")
        event_latency = float(events[0]["InsertionLatencyNs"])
        normal_values = [
            float(row["InsertionLatencyNs"]) for row in group
            if row["PromotionEvent"] == "false"
            and row.get("RepresentationBefore") == "exact_list"
            and row.get("RepresentationAfter") == "exact_list"
        ]
        dsg_values = [
            float(row["InsertionLatencyNs"]) for row in group
            if row["PromotionEvent"] == "false"
            and row.get("RepresentationBefore") == "dsg"
            and row.get("RepresentationAfter") == "dsg"
        ]
        if len(normal_values) != 3 or len(dsg_values) != 8:
            raise ValueError(f"promotion comparison insertion classes mismatch: {repetition}")
        normal_median = statistics.median(normal_values)
        promotion.append(event_latency)
        normal_exact.extend(normal_values)
        normal_dsg.extend(dsg_values)
        ratios.append(event_latency / normal_median)
    output = {"TimedRepetitions": len(by_repeat), "PromotionThreshold": "63_to_64"}
    for label, values in (
        ("PromotionLatencyNs", promotion),
        ("NormalExactListInsertionLatencyNs", normal_exact),
        ("PostPromotionDsgInsertionLatencyNs", normal_dsg),
        ("PromotionToWithinRepeatNormalExactListMedianRatio", ratios),
    ):
        q1, q3 = _quartiles(values)
        output.update({
            f"{label}Median": statistics.median(values), f"{label}Q1": q1,
            f"{label}Q3": q3, f"{label}Min": min(values), f"{label}Max": max(values),
        })
    return output


def aggregate(root: Path, runner_path: Path) -> None:
    rows = collect_results(root, runner_path)
    _atomic_csv(Path(root) / "sensitivity_results.csv", RESULT_FIELDS, rows)
    summary_fields, summaries = summarize_results(rows)
    _atomic_csv(Path(root) / "sensitivity_summary.csv", summary_fields, summaries)
    promotion = summarize_promotion(root)
    _atomic_csv(Path(root) / "promotion_summary.csv", list(promotion), [promotion])


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-root", type=Path, required=True)
    parser.add_argument("--runner", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        aggregate(args.result_root, args.runner)
        return 0
    except (OSError, ValueError) as error:
        print(f"Step 4 aggregation error: {error}", file=__import__("sys").stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
