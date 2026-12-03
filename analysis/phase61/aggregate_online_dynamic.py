#!/usr/bin/env python3
"""Aggregate strict Phase 6.1 raw records using descriptive statistics."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
from collections import defaultdict
from pathlib import Path

QUERY_METRICS = (
    "query_qps", "query_time_ms", "current_state_recall",
    "snapshot_index_recall", "complete_query_ratio",
    "legacy_complete_query_ratio", "incomplete_query_count",
    "avg_candidate_count", "avg_returned_count", "visible_data_ratio",
    "freshness_loss", "current_gt_new_item_fraction",
    "new_item_hit_ratio", "delta_scanned_labels", "delta_scan_time_ms",
    "avg_candidates", "candidates_p50", "candidates_p90",
    "avg_touched_cells", "touched_cells_p50", "touched_cells_p90",
)
MAINTENANCE_METRICS = (
    "insert_time_ms", "rebuild_time_ms", "delta_append_time_ms",
    "total_maintenance_time_ms", "delta_buffer_size", "rebuild_count",
)
STAT_NAMES = ("count", "min", "max", "median", "mean", "std", "cv",
              "q1", "q3", "iqr")
CELL_DIAGNOSTIC_METRICS = (
    "total_cells", "non_empty_cells", "dsg_cells", "exact_list_cells",
    "average_cell_size", "minimum_cell_size", "maximum_cell_size",
    "cell_size_p50", "cell_size_p90", "cell_size_p99",
    "brute_to_dsg_transition_count", "index_size_bytes",
    "indexed_label_count",
)
CELL_OCCUPANCY_FIELDS = [
    "method", "repeat", "batch_index", "current_size", "cell_id",
    "cell_size", "representation",
]


def parse_number(text: str) -> float | None:
    if text == "":
        return None
    value = float(text)
    if not math.isfinite(value):
        raise ValueError("raw metric is non-finite")
    return value


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def stats(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {name: None for name in STAT_NAMES}
    mean = statistics.fmean(values)
    std = statistics.stdev(values) if len(values) > 1 else None
    q1, q3 = percentile(values, 0.25), percentile(values, 0.75)
    return {
        "count": len(values), "min": min(values), "max": max(values),
        "median": statistics.median(values), "mean": mean, "std": std,
        "cv": (std / mean if std is not None and mean != 0 else None),
        "q1": q1, "q3": q3, "iqr": q3 - q1,
    }


def write_rows(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def aggregate_queries(rows: list[dict]) -> list[dict]:
    key_fields = [
        "method", "batch_index", "current_size", "last_rebuilt_size",
        "range_ratio", "budget_mode", "query_mode", "search_ef",
        "candidate_pool_size", "target_reached",
    ]
    grouped = defaultdict(list)
    for row in rows:
        if row["record_type"] == "query":
            grouped[tuple(row[field] for field in key_fields)].append(row)
    output = []
    for key, group in sorted(grouped.items()):
        record = dict(zip(key_fields, key))
        for metric in QUERY_METRICS:
            values = [
                value for value in (parse_number(row[metric]) for row in group)
                if value is not None
            ]
            for stat_name, value in stats(values).items():
                record[f"{metric}_{stat_name}"] = value
        output.append(record)
    return output


def aggregate_maintenance(rows: list[dict]) -> list[dict]:
    grouped = defaultdict(list)
    for row in rows:
        if row["record_type"] == "maintenance":
            grouped[(row["method"], row["batch_index"], row["current_size"])].append(
                row
            )
    output = []
    for key, group in sorted(grouped.items()):
        record = dict(zip(("method", "batch_index", "current_size"), key))
        for metric in MAINTENANCE_METRICS:
            values = [parse_number(row[metric]) for row in group]
            for stat_name, value in stats([v for v in values if v is not None]).items():
                record[f"{metric}_{stat_name}"] = value
        output.append(record)
    return output


def aggregate_cumulative_maintenance(rows: list[dict]) -> list[dict]:
    per_repeat = defaultdict(list)
    for row in rows:
        if row["record_type"] == "maintenance":
            per_repeat[(row["method"], row["repeat"])].append(row)
    grouped = defaultdict(list)
    for (method, _repeat), records in per_repeat.items():
        cumulative = 0.0
        for row in sorted(records, key=lambda item: int(item["batch_index"])):
            cumulative += float(row["total_maintenance_time_ms"])
            grouped[
                (method, row["batch_index"], row["current_size"])
            ].append(cumulative)
    output = []
    for key, values in sorted(grouped.items()):
        record = dict(zip(("method", "batch_index", "current_size"), key))
        for name, value in stats(values).items():
            record[f"cumulative_maintenance_time_ms_{name}"] = value
        output.append(record)
    return output


def aggregate_cell_diagnostics(rows: list[dict]) -> list[dict]:
    grouped = defaultdict(list)
    for row in rows:
        if row["record_type"] == "cell_diagnostics":
            grouped[(row["method"], row["batch_index"], row["current_size"])].append(row)
    output = []
    for key, group in sorted(grouped.items()):
        record = dict(zip(("method", "batch_index", "current_size"), key))
        for metric in CELL_DIAGNOSTIC_METRICS:
            values = [parse_number(row[metric]) for row in group]
            for stat_name, value in stats([item for item in values if item is not None]).items():
                record[f"{metric}_{stat_name}"] = value
        output.append(record)
    return output


def cell_occupancy_rows(rows: list[dict]) -> list[dict]:
    diagnostics = [row for row in rows if row["record_type"] == "cell_diagnostics"]
    final_batch = defaultdict(int)
    for row in diagnostics:
        key = (row["method"], row["repeat"])
        final_batch[key] = max(final_batch[key], int(row["batch_index"]))
    output = []
    for row in diagnostics:
        batch = int(row["batch_index"])
        if batch not in (0, final_batch[(row["method"], row["repeat"])]):
            continue
        occupancy = json.loads(row["cell_occupancy"])
        for cell in occupancy:
            output.append({
                "method": row["method"], "repeat": row["repeat"],
                "batch_index": row["batch_index"],
                "current_size": row["current_size"],
                "cell_id": cell["cell_id"], "cell_size": cell["cell_size"],
                "representation": cell["representation"],
            })
    return output


def elapsed_seconds(text: str) -> float:
    parts = text.split(":")
    if len(parts) == 2:
        minutes, seconds = parts
        return float(minutes) * 60.0 + float(seconds)
    if len(parts) == 3:
        hours, minutes, seconds = parts
        return (
            float(hours) * 3600.0
            + float(minutes) * 60.0
            + float(seconds)
        )
    raise ValueError(f"invalid GNU time elapsed value: {text}")


def resource_rows(result_dir: Path) -> list[dict]:
    grouped_rss = defaultdict(list)
    grouped_elapsed = defaultdict(list)
    for path in sorted((result_dir / "logs").glob("repeat_*/*.resource.txt")):
        method = path.stem.replace(".resource", "")
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            if ":" in line:
                key, value = line.split(":", 1)
                if key.strip() == "Maximum resident set size (kbytes)":
                    grouped_rss[method].append(float(value.strip()))
            match = re.match(
                r"\s*Elapsed \(wall clock\) time .*?\):\s*(\S+)\s*$", line
            )
            if match:
                grouped_elapsed[method].append(elapsed_seconds(match.group(1)))
    rows = []
    for method in sorted(set(grouped_rss) | set(grouped_elapsed)):
        record = {"method": method}
        for name, value in stats(grouped_rss[method]).items():
            record[f"peak_rss_kib_{name}"] = value
        for name, value in stats(grouped_elapsed[method]).items():
            record[f"end_to_end_time_s_{name}"] = value
        rows.append(record)
    return rows


def aggregate_costs(rows: list[dict]) -> list[dict]:
    grouped = defaultdict(
        lambda: {"build": 0.0, "maintenance": 0.0, "query": 0.0}
    )
    seen_builds = set()
    for row in rows:
        key = (row["method"], row["repeat"])
        if row["record_type"] == "build":
            if key in seen_builds:
                raise ValueError("duplicate build record while aggregating cost")
            seen_builds.add(key)
            grouped[key]["build"] = float(row["build_time_ms"])
        elif row["record_type"] == "maintenance":
            grouped[key]["maintenance"] += float(
                row["total_maintenance_time_ms"]
            )
        elif row["record_type"] == "query":
            grouped[key]["query"] += float(row["query_time_ms"])
    methods = defaultdict(list)
    for (method, _repeat), values in grouped.items():
        values["online"] = (
            values["build"] + values["maintenance"] + values["query"]
        )
        methods[method].append(values)
    output = []
    for method, repeats in sorted(methods.items()):
        record = {"method": method}
        for field in ("build", "maintenance", "query", "online"):
            for name, value in stats([row[field] for row in repeats]).items():
                record[f"{field}_time_ms_{name}"] = value
        output.append(record)
    return output


def run(result_dir: Path) -> None:
    raw_path = result_dir / "raw" / "checkpoint_metrics.csv"
    with raw_path.open(newline="", encoding="utf-8") as handle:
        raw = list(csv.DictReader(handle))
    if not raw:
        raise ValueError("raw collector output is empty")
    output = result_dir / "aggregated"
    output.mkdir(exist_ok=False)
    query_rows = aggregate_queries(raw)
    query_fields = list(query_rows[0])
    write_rows(output / "checkpoint_median_iqr.csv", query_rows, query_fields)
    final_size = max(int(row["current_size"]) for row in query_rows)
    final_rows = [row for row in query_rows if int(row["current_size"]) == final_size]
    write_rows(output / "final_checkpoint_summary.csv", final_rows, query_fields)
    maintenance = aggregate_maintenance(raw)
    maintenance_fields = list(maintenance[0])
    write_rows(output / "strategy_summary.csv", maintenance, maintenance_fields)
    cumulative = aggregate_cumulative_maintenance(raw)
    write_rows(
        output / "cumulative_maintenance_summary.csv",
        cumulative,
        list(cumulative[0]),
    )
    resources = resource_rows(result_dir)
    if resources:
        write_rows(output / "resource_summary.csv", resources, list(resources[0]))
    else:
        write_rows(output / "resource_summary.csv", [], ["method"])
    costs = aggregate_costs(raw)
    write_rows(output / "cost_summary.csv", costs, list(costs[0]))
    cell_diagnostics = aggregate_cell_diagnostics(raw)
    if cell_diagnostics:
        write_rows(
            output / "cell_diagnostics.csv", cell_diagnostics,
            list(cell_diagnostics[0]),
        )
    else:
        write_rows(
            output / "cell_diagnostics.csv", [],
            ["method", "batch_index", "current_size"],
        )
    occupancy = cell_occupancy_rows(raw)
    write_rows(
        output / "cell_occupancy.csv", occupancy, CELL_OCCUPANCY_FIELDS
    )
    quality_fields = [
        field for field in query_fields
        if field in (
            "method", "batch_index", "current_size", "range_ratio",
            "budget_mode", "query_mode",
        ) or any(token in field for token in ("recall_", "complete_query_"))
    ]
    write_rows(
        output / "quality_summary.csv",
        [{field: row.get(field) for field in quality_fields} for row in query_rows],
        quality_fields,
    )
    variability_fields = [
        field for field in query_fields
        if field.endswith(("_count", "_std", "_cv", "_min", "_max"))
        or field in ("method", "current_size", "range_ratio", "budget_mode",
                     "query_mode")
    ]
    write_rows(
        output / "variability_summary.csv",
        [{field: row.get(field) for field in variability_fields}
         for row in query_rows],
        variability_fields,
    )
    selected = result_dir / "tuning" / "selected_params.csv"
    (output / "tuning_summary.csv").write_bytes(selected.read_bytes())


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        run(args.result_dir)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
