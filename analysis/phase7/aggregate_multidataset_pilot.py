#!/usr/bin/env python3
"""Build strict cross-dataset Phase 7 pilot tables and resource estimates."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path


DATASETS = ("sift100k", "gist100k")
METHODS = ("cell", "hnsw", "primary", "winfilter-p1")
RATIOS = ("0.01", "0.08", "0.64")
DISPLAY = {
    "cell": "Cell-DSG", "hnsw": "HNSW-PF", "primary": "Primary-DSG",
    "winfilter-p1": "WinFilter-P1",
}
CHARACTERISTIC_FIELDS = ["Dataset", "N", "Dimension", "ValidationQueries", "TestQueries", "Distance", "AttributeDimension", "InitialSize", "BatchSize", "Stages", "NonEmptyCellsFinal", "CellSizeP50", "CellSizeP90", "CellSizeP99"]
FIXED_FIELDS = ["Dataset", "RangeRatio", "Method", "Recall", "QueryQPS", "LatencyMs", "IncompleteQueries", "AvgTouchedCells", "AvgCandidates", "PeakRSS", "IndexSizeBytes", "MaintenanceTimeMs"]
MATCHED_FIELDS = ["Dataset", "RangeRatio", "Method", "TargetRecall", "AchievedRecall", "SelectedParameters", "QueryQPS", "LatencyMs", "PeakRSS", "MaintenanceTimeMs", "Attainable"]
DIAGNOSTIC_FIELDS = ["Dataset", "Stage", "NonEmptyCells", "DsgCells", "ExactListCells", "AvgCellSize", "MinCellSize", "MaxCellSize", "Transitions", "AvgTouchedCells", "AvgCandidates"]
RESOURCE_FIELDS = ["Dataset", "PilotN", "FullN", "ScaleFactor", "RepeatFactor", "Estimated1MDataBytes", "Estimated1MIndexBytes", "Estimated1MPeakRSSKiB", "Estimated1MBuildTimeMs", "Estimated1MDynamicRunTimeMs", "Estimated1MGroundTruthTimeMs", "EstimatedFiveRepeatTimeMs", "EstimatedTotalDiskBytes", "Formula", "SourcePaths", "LinearExtrapolationWarning"]


def fail(message: str) -> None:
    raise ValueError(message)


def load_json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        fail(f"JSON root is not an object: {path}")
    return value


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        fail(f"validated CSV is empty: {path}")
    return rows


def write_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    with path.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def finite(row: dict, field: str) -> float:
    try:
        value = float(row[field])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"invalid {field}") from error
    if not math.isfinite(value):
        fail(f"non-finite {field}")
    return value


def boolean(value: str) -> bool:
    if value.lower() == "true":
        return True
    if value.lower() == "false":
        return False
    fail(f"invalid boolean: {value}")


def keyed(rows: list[dict], fields: tuple[str, ...], context: str) -> dict:
    result = {}
    for row in rows:
        key = tuple(row[field] for field in fields)
        if key in result:
            fail(f"duplicate {context}: {key}")
        result[key] = row
    return result


def dataset_tables(result_root: Path, dataset: str, manifest_path: Path) -> dict:
    result = result_root / dataset
    manifest = load_json(manifest_path)
    config = load_json(result / "run_config.json")
    completion = load_json(result / "completion_status.json")
    workload = load_json(result / "workload" / "workload_manifest.json")
    if manifest.get("dataset") != dataset or config.get("dataset") != dataset:
        fail(f"dataset identity mismatch for {dataset}")
    if config.get("methods") != list(METHODS) or config.get("repeat_seeds") != [2025]:
        fail(f"method or seed coverage mismatch for {dataset}")
    if completion.get("completion_status") != "SUCCESS":
        fail(f"dataset run is incomplete: {dataset}")

    aggregated = result / "aggregated"
    final_rows = load_csv(aggregated / "final_checkpoint_summary.csv")
    final = keyed(final_rows, ("method", "range_ratio", "budget_mode"), "final row")
    expected = {
        (method, ratio, budget)
        for method in METHODS for ratio in RATIOS
        for budget in ("fixed", "recall_matched")
    }
    if set(final) != expected:
        fail(f"final method/ratio/budget coverage mismatch for {dataset}")
    resources = keyed(load_csv(aggregated / "resource_summary.csv"), ("method",), "resource")
    maintenance_rows = load_csv(aggregated / "cumulative_maintenance_summary.csv")
    maintenance = {}
    for row in maintenance_rows:
        key = row["method"]
        if key not in maintenance or int(row["current_size"]) > int(maintenance[key]["current_size"]):
            maintenance[key] = row
    raw_builds = [
        row for row in load_csv(result / "raw" / "checkpoint_metrics.csv")
        if row["record_type"] == "build"
    ]
    builds = keyed(raw_builds, ("method",), "build")
    method_keys = {(method,) for method in METHODS}
    if set(resources) != method_keys or set(maintenance) != set(METHODS) or set(builds) != method_keys:
        fail(f"resource/build/maintenance coverage mismatch for {dataset}")
    diagnostics = load_csv(aggregated / "cell_diagnostics.csv")
    diagnostics.sort(key=lambda row: int(row["batch_index"]))
    if not diagnostics or diagnostics[-1]["method"] != "cell":
        fail(f"Cell diagnostics missing for {dataset}")
    final_diag = diagnostics[-1]

    fixed_rows, matched_rows = [], []
    for ratio in RATIOS:
        for method in METHODS:
            common = final[(method, ratio, "fixed")]
            qps = finite(common, "query_qps_median")
            fixed_rows.append({
                "Dataset": dataset, "RangeRatio": ratio,
                "Method": DISPLAY[method], "Recall": common["current_state_recall_median"],
                "QueryQPS": common["query_qps_median"],
                "LatencyMs": 1000.0 / qps,
                "IncompleteQueries": common["incomplete_query_count_median"],
                "AvgTouchedCells": common["avg_touched_cells_median"],
                "AvgCandidates": common["avg_candidates_median"],
                "PeakRSS": resources[(method,)]["peak_rss_kib_median"],
                "IndexSizeBytes": builds[(method,)]["initial_index_size_bytes"],
                "MaintenanceTimeMs": maintenance[method]["cumulative_maintenance_time_ms_median"],
            })
            matched = final[(method, ratio, "recall_matched")]
            attainable = boolean(matched["target_reached"])
            matched_qps = finite(matched, "query_qps_median")
            matched_rows.append({
                "Dataset": dataset, "RangeRatio": ratio,
                "Method": DISPLAY[method], "TargetRecall": "0.99",
                "AchievedRecall": matched["current_state_recall_median"],
                "SelectedParameters": (
                    f"search_ef={matched['search_ef']};"
                    f"candidate_pool_size={matched['candidate_pool_size']}"
                ),
                "QueryQPS": matched["query_qps_median"],
                "LatencyMs": 1000.0 / matched_qps,
                "PeakRSS": resources[(method,)]["peak_rss_kib_median"],
                "MaintenanceTimeMs": maintenance[method]["cumulative_maintenance_time_ms_median"],
                "Attainable": str(attainable).lower(),
            })

    final_fixed_cell = [row for row in fixed_rows if row["Method"] == "Cell-DSG"]
    avg_touched = sum(float(row["AvgTouchedCells"]) for row in final_fixed_cell) / len(final_fixed_cell)
    avg_candidates = sum(float(row["AvgCandidates"]) for row in final_fixed_cell) / len(final_fixed_cell)
    diagnostic_rows = []
    for diagnostic in diagnostics:
        is_final = diagnostic is final_diag
        diagnostic_rows.append({
            "Dataset": dataset, "Stage": diagnostic["batch_index"],
            "NonEmptyCells": diagnostic["non_empty_cells_median"],
            "DsgCells": diagnostic["dsg_cells_median"],
            "ExactListCells": diagnostic["exact_list_cells_median"],
            "AvgCellSize": diagnostic["average_cell_size_median"],
            "MinCellSize": diagnostic["minimum_cell_size_median"],
            "MaxCellSize": diagnostic["maximum_cell_size_median"],
            "Transitions": diagnostic["brute_to_dsg_transition_count_median"],
            "AvgTouchedCells": avg_touched if is_final else "",
            "AvgCandidates": avg_candidates if is_final else "",
        })
    vectors = manifest["vectors"]
    parameters = manifest["parameters"]
    characteristic = {
        "Dataset": dataset, "N": vectors["data"]["count"],
        "Dimension": vectors["data"]["dimension"],
        "ValidationQueries": len(manifest["validation_query_ids"]),
        "TestQueries": len(manifest["test_query_ids"]), "Distance": "squared_l2",
        "AttributeDimension": parameters["attr_dim"],
        "InitialSize": parameters["initial_size"],
        "BatchSize": config.get("batch_size", 5000),
        "Stages": len(diagnostics),
        "NonEmptyCellsFinal": final_diag["non_empty_cells_median"],
        "CellSizeP50": final_diag["cell_size_p50_median"],
        "CellSizeP90": final_diag["cell_size_p90_median"],
        "CellSizeP99": final_diag["cell_size_p99_median"],
    }

    scale, repeats = 10, 5
    max_index = max(int(row["initial_index_size_bytes"]) for row in builds.values())
    max_rss = max(float(row["peak_rss_kib_median"]) for row in resources.values())
    max_build = max(float(row["build_time_ms"]) for row in builds.values())
    cost_rows = load_csv(aggregated / "cost_summary.csv")
    max_online = max(finite(row, "online_time_ms_median") for row in cost_rows)
    gt_time = float(workload["groundtruth_time_ms"])
    data_bytes = int(vectors["data"]["bytes"])
    estimated_disk = scale * (data_bytes + max_index + int(workload.get("groundtruth_size_bytes", 0)))
    resource_estimate = {
        "Dataset": dataset, "PilotN": 100000, "FullN": 1000000,
        "ScaleFactor": scale, "RepeatFactor": repeats,
        "Estimated1MDataBytes": data_bytes * scale,
        "Estimated1MIndexBytes": max_index * scale,
        "Estimated1MPeakRSSKiB": max_rss * scale,
        "Estimated1MBuildTimeMs": max_build * scale,
        "Estimated1MDynamicRunTimeMs": max_online * scale,
        "Estimated1MGroundTruthTimeMs": gt_time * scale,
        "EstimatedFiveRepeatTimeMs": max_online * scale * repeats + gt_time * scale,
        "EstimatedTotalDiskBytes": estimated_disk,
        "Formula": "1M=100K_measurement*10;five_repeats=1M_dynamic*5+1M_groundtruth",
        "SourcePaths": ";".join((
            str(aggregated / "resource_summary.csv"),
            str(aggregated / "cost_summary.csv"),
            str(result / "workload" / "workload_manifest.json"),
        )),
        "LinearExtrapolationWarning": "true",
    }
    return {
        "characteristic": characteristic, "fixed": fixed_rows,
        "matched": matched_rows, "diagnostics": diagnostic_rows,
        "resource": resource_estimate,
    }


def decision_section(dataset: str, tables: dict) -> tuple[str, str]:
    unattainable = [row for row in tables["matched"] if row["Attainable"] == "false"]
    status = "GO WITH CHANGES" if unattainable else "GO"
    fixed = tables["fixed"]
    advantages, disadvantages = [], []
    for ratio in RATIOS:
        rows = [row for row in fixed if row["RangeRatio"] == ratio]
        cell = next(row for row in rows if row["Method"] == "Cell-DSG")
        best_qps = max(float(row["QueryQPS"]) for row in rows)
        best_recall = max(float(row["Recall"]) for row in rows)
        if float(cell["QueryQPS"]) >= best_qps:
            advantages.append(f"ratio {ratio}: highest fixed-budget QueryQPS")
        else:
            disadvantages.append(f"ratio {ratio}: QueryQPS below the observed maximum")
        if float(cell["Recall"]) < best_recall:
            disadvantages.append(f"ratio {ratio}: recall below the observed maximum")
    if not advantages:
        advantages.append("diagnostic cell partition evidence was complete and reproducible")
    if not disadvantages:
        disadvantages.append("single-seed evidence cannot establish stability")
    lines = [
        f"## {dataset.upper()}: {status}", "",
        "This decision is based on pipeline validity, method coverage, resource cost, tuning coverage, and record completeness; Cell-DSG victory is not a decision rule.", "",
        "- Scientific value: adds a distinct public vector distribution to the DEEP-100K evidence.",
        "- Cell-DSG advantages: " + "; ".join(advantages) + ".",
        "- Cell-DSG disadvantages: " + "; ".join(disadvantages) + ".",
        f"- Parameter issues: {len(unattainable)} recall-matched rows were unattainable in the approved grid.",
        "- Resource estimate: see `comparison/resource_estimates.csv`; every 1M figure is a linear extrapolation.",
        "- Paper recommendation: do not add this single-seed pilot to the paper; request approval for a full 1M multi-seed run first.", "",
    ]
    return status, "\n".join(lines)


def run(result_root: Path, sift_manifest: Path, gist_manifest: Path) -> None:
    comparison = result_root / "comparison"
    if comparison.exists() or (result_root / "pilot_decision.md").exists():
        fail("comparison outputs exist; refusing overwrite")
    comparison.mkdir()
    manifests = {"sift100k": sift_manifest, "gist100k": gist_manifest}
    tables = {dataset: dataset_tables(result_root, dataset, manifests[dataset]) for dataset in DATASETS}
    write_csv(comparison / "dataset_characteristics.csv", CHARACTERISTIC_FIELDS, [tables[d]["characteristic"] for d in DATASETS])
    write_csv(comparison / "fixed_budget_summary.csv", FIXED_FIELDS, [row for d in DATASETS for row in tables[d]["fixed"]])
    write_csv(comparison / "recall_matched_summary.csv", MATCHED_FIELDS, [row for d in DATASETS for row in tables[d]["matched"]])
    write_csv(comparison / "diagnostic_summary.csv", DIAGNOSTIC_FIELDS, [row for d in DATASETS for row in tables[d]["diagnostics"]])
    write_csv(comparison / "resource_estimates.csv", RESOURCE_FIELDS, [tables[d]["resource"] for d in DATASETS])
    statuses = []
    sections = []
    for dataset in DATASETS:
        status, section = decision_section(dataset, tables[dataset])
        statuses.append({"Dataset": dataset, "Status": status, "MethodCoverage": 4, "RecordCompleteness": "complete", "OOMOrTimeout": "none"})
        sections.append(section)
    write_csv(comparison / "pilot_summary.csv", ["Dataset", "Status", "MethodCoverage", "RecordCompleteness", "OOMOrTimeout"], statuses)
    (result_root / "pilot_decision.md").write_text(
        "# Phase 7 multidataset pilot decision\n\n"
        "Warning: this is a single-seed pilot, not a statistical or paper result.\n\n"
        + "\n".join(sections), encoding="utf-8"
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-root", type=Path, required=True)
    parser.add_argument("--sift-manifest", type=Path, required=True)
    parser.add_argument("--gist-manifest", type=Path, required=True)
    args = parser.parse_args()
    try:
        run(args.result_root, args.sift_manifest, args.gist_manifest)
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
