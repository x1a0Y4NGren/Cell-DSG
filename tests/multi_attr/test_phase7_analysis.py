#!/usr/bin/env python3

import argparse
import csv
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path


METHODS = ("cell", "hnsw", "primary", "winfilter-p1")
RATIOS = ("0.01", "0.08", "0.64")


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def fixture(root: Path, dataset: str, dimension: int, unattainable: bool) -> Path:
    result = root / dataset
    aggregated = result / "aggregated"
    tuning = result / "tuning"
    raw = result / "raw"
    for directory in (aggregated, tuning, raw, result / "workload"):
        directory.mkdir(parents=True, exist_ok=True)
    final_rows = []
    for method_index, method in enumerate(METHODS):
        for ratio_index, ratio in enumerate(RATIOS):
            for budget in ("fixed", "recall_matched"):
                reached = not (unattainable and method == "cell" and ratio == "0.01" and budget == "recall_matched")
                final_rows.append({
                    "method": method, "batch_index": 15, "current_size": 100000,
                    "last_rebuilt_size": 100000, "range_ratio": ratio,
                    "budget_mode": budget,
                    "query_mode": "fresh" if method == "winfilter-p1" else "current",
                    "search_ef": 200 + method_index, "candidate_pool_size": 100,
                    "target_reached": str(reached),
                    "current_state_recall_median": 0.99 - method_index * 0.01,
                    "query_qps_median": 1000 - method_index * 100 - ratio_index * 10,
                    "query_time_ms_median": 1000,
                    "incomplete_query_count_median": method_index,
                    "avg_touched_cells_median": 2 if method == "cell" else "",
                    "touched_cells_p50_median": 1 if method == "cell" else "",
                    "touched_cells_p90_median": 3 if method == "cell" else "",
                    "avg_candidates_median": 50 + method_index,
                    "candidates_p50_median": 40 + method_index,
                    "candidates_p90_median": 60 + method_index,
                })
    write_csv(aggregated / "final_checkpoint_summary.csv", final_rows)
    write_csv(aggregated / "checkpoint_median_iqr.csv", final_rows)
    write_csv(aggregated / "resource_summary.csv", [
        {"method": method, "peak_rss_kib_median": 1000 + index * 100,
         "end_to_end_time_s_median": 10 + index}
        for index, method in enumerate(METHODS)
    ])
    write_csv(aggregated / "cumulative_maintenance_summary.csv", [
        {"method": method, "batch_index": 15, "current_size": 100000,
         "cumulative_maintenance_time_ms_median": 100 + index * 10}
        for index, method in enumerate(METHODS)
    ])
    write_csv(aggregated / "cost_summary.csv", [
        {"method": method, "build_time_ms_median": 10 + index,
         "online_time_ms_median": 1000 + index * 100}
        for index, method in enumerate(METHODS)
    ])
    write_csv(aggregated / "cell_diagnostics.csv", [
        {"method": "cell", "batch_index": batch, "current_size": size,
         "non_empty_cells_median": 8 + batch, "dsg_cells_median": 2 + batch,
         "exact_list_cells_median": 6, "average_cell_size_median": size / 16,
         "minimum_cell_size_median": 0, "maximum_cell_size_median": 10000,
         "cell_size_p50_median": 5000, "cell_size_p90_median": 9000,
         "cell_size_p99_median": 9900,
         "brute_to_dsg_transition_count_median": batch,
         "index_size_bytes_median": 2000, "indexed_label_count_median": size}
        for batch, size in ((0, 25000), (15, 100000))
    ])
    write_csv(aggregated / "cell_occupancy.csv", [
        {"method": "cell", "repeat": 1, "batch_index": batch,
         "current_size": size, "cell_id": cell, "cell_size": 100 + cell,
         "representation": "dsg" if cell % 2 else "exact_list"}
        for batch, size in ((0, 25000), (15, 100000)) for cell in range(4)
    ])
    write_csv(raw / "checkpoint_metrics.csv", [
        {"record_type": "build", "method": method, "repeat": 1,
         "build_time_ms": 10 + index, "initial_index_size_bytes": 2000 + index * 100}
        for index, method in enumerate(METHODS)
    ])
    selected_rows = [
        {"method": "winfilter" if method == "winfilter-p1" else method,
         "range_ratio": ratio, "search_ef": 200, "candidate_pool_size": 100,
         "target_reached": str(not (unattainable and method == "cell" and ratio == "0.01")).lower()}
        for method in METHODS for ratio in RATIOS
    ]
    write_csv(tuning / "selected_params.csv", selected_rows)
    write_csv(tuning / "all_trials.csv", [
        {"method": "cell", "range_ratio": ratio, "search_ef": 200,
         "candidate_pool_size": 100, "trial_repeat": 1,
         "recall": 0.98, "complete_query_ratio": 1, "query_qps": 900,
         "query_time_ms": 1}
        for ratio in RATIOS
    ])
    (result / "run_config.json").write_text(json.dumps({
        "format_version": 2, "dataset": dataset, "methods": list(METHODS),
        "repeat_seeds": [2025], "result_schema_version": "phase7-online-v1",
    }), encoding="utf-8")
    (result / "completion_status.json").write_text('{"completion_status":"SUCCESS"}\n')
    (result / "workload" / "workload_manifest.json").write_text(json.dumps({
        "format_version": 2, "groundtruth_time_ms": 50,
        "groundtruth_sha256": "f" * 64,
    }), encoding="utf-8")
    manifest = root / "datasets" / f"{dataset}_manifest.json"
    manifest.parent.mkdir(exist_ok=True)
    manifest.write_text(json.dumps({
        "format_version": 1, "dataset": dataset,
        "vectors": {
            "data": {"count": 100000, "dimension": dimension, "bytes": 4000000},
            "query": {"count": 1200 if dataset == "sift100k" else 1000,
                      "dimension": dimension, "bytes": 40000},
        },
        "test_query_ids": list(range(10)), "validation_query_ids": list(range(10, 12)),
        "parameters": {"N": 100000, "attr_dim": 3, "initial_size": 25000},
        "artifacts": {"conversion_manifest": {"bytes": 1000, "sha256": "a" * 64}},
    }), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--aggregator", type=Path, required=True)
    parser.add_argument("--plotter", type=Path, required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="phase7_analysis_") as temp:
        root = Path(temp)
        sift = fixture(root, "sift100k", 128, False)
        gist = fixture(root, "gist100k", 960, True)
        completed = subprocess.run([
            sys.executable, str(args.aggregator), "--result-root", str(root),
            "--sift-manifest", str(sift), "--gist-manifest", str(gist),
        ], text=True, capture_output=True)
        assert completed.returncode == 0, completed.stderr
        comparison = root / "comparison"
        expected_headers = {
            "dataset_characteristics.csv": ["Dataset", "N", "Dimension", "ValidationQueries", "TestQueries", "Distance", "AttributeDimension", "InitialSize", "BatchSize", "Stages", "NonEmptyCellsFinal", "CellSizeP50", "CellSizeP90", "CellSizeP99"],
            "fixed_budget_summary.csv": ["Dataset", "RangeRatio", "Method", "Recall", "QueryQPS", "LatencyMs", "IncompleteQueries", "AvgTouchedCells", "AvgCandidates", "PeakRSS", "IndexSizeBytes", "MaintenanceTimeMs"],
            "recall_matched_summary.csv": ["Dataset", "RangeRatio", "Method", "TargetRecall", "AchievedRecall", "SelectedParameters", "QueryQPS", "LatencyMs", "PeakRSS", "MaintenanceTimeMs", "Attainable"],
            "diagnostic_summary.csv": ["Dataset", "Stage", "NonEmptyCells", "DsgCells", "ExactListCells", "AvgCellSize", "MinCellSize", "MaxCellSize", "Transitions", "AvgTouchedCells", "AvgCandidates"],
        }
        for name, header in expected_headers.items():
            with (comparison / name).open(newline="", encoding="utf-8") as handle:
                reader = csv.DictReader(handle)
                assert reader.fieldnames == header
                rows = list(reader)
            if name in ("fixed_budget_summary.csv", "recall_matched_summary.csv"):
                assert len(rows) == 24
        matched = list(csv.DictReader((comparison / "recall_matched_summary.csv").open()))
        assert any(row["Attainable"] == "false" for row in matched)
        estimates = list(csv.DictReader((comparison / "resource_estimates.csv").open()))
        assert len(estimates) == 2
        assert all(row["ScaleFactor"] == "10" for row in estimates)
        assert all(row["RepeatFactor"] == "5" for row in estimates)
        assert all(row["LinearExtrapolationWarning"] == "true" for row in estimates)
        decision = (root / "pilot_decision.md").read_text(encoding="utf-8")
        assert "SIFT100K: GO" in decision
        assert "GIST100K: GO WITH CHANGES" in decision
        assert "single-seed pilot" in decision
        assert "Cell-DSG" in decision and "disadvantage" in decision.lower()

        environment = dict(os.environ, MPLBACKEND="Agg")
        plotted = subprocess.run([
            sys.executable, str(args.plotter), "--result-root", str(root)
        ], env=environment, text=True, capture_output=True)
        assert plotted.returncode == 0, plotted.stderr
        figures = root / "comparison" / "figures"
        names = ("recall_vs_qps", "maintenance_time", "peak_rss", "cell_size_distribution", "average_touched_cells", "average_candidates", "stage_cell_representation", "validation_tuning_curves")
        for name in names:
            assert (figures / f"{name}.png").stat().st_size > 0
            metadata = json.loads((figures / f"{name}.json").read_text())
            assert metadata["label"] == "single-seed pilot"
            assert "failure_annotations" in metadata


if __name__ == "__main__":
    main()
