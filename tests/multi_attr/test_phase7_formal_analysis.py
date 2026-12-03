#!/usr/bin/env python3

import argparse
import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


DATASETS = ("sift100k", "gist100k")
METHODS = ("cell", "hnsw", "primary", "winfilter-p1")
SEEDS = (2025, 2026, 2027, 2028, 2029)
RATIOS = ("0.01", "0.08", "0.64")
COMMIT = "a" * 40


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def child_fixture(root: Path, dataset: str, seed: int, method: str) -> None:
    child = root / dataset / "raw" / f"seed_{seed}" / method
    (child / "aggregated").mkdir(parents=True)
    (child / "tuning").mkdir()
    (child / "raw").mkdir()
    (child / "workload").mkdir()
    offset = seed - 2025
    method_index = METHODS.index(method)
    final = []
    for ratio_index, ratio in enumerate(RATIOS):
        for budget in ("fixed", "recall_matched"):
            recall = 0.992 + method_index * 0.0005
            if (dataset, seed, method, ratio, budget) == (
                "sift100k", 2025, "cell", "0.01", "recall_matched"
            ):
                recall = 0.984
            qps = 1000 + method_index * 100 + ratio_index * 10 + offset
            final.append({
                "method": method, "batch_index": 15, "current_size": 100000,
                "last_rebuilt_size": 100000, "range_ratio": ratio,
                "budget_mode": budget,
                "query_mode": "fresh" if method == "winfilter-p1" else "current",
                "search_ef": 100 + offset, "candidate_pool_size": 100,
                "target_reached": "True", "query_qps_median": qps,
                "query_time_ms_median": 1000 / qps * 100,
                "current_state_recall_median": recall,
                "incomplete_query_count_median": offset if method == "cell" else 0,
                "avg_touched_cells_median": 3 + offset if method == "cell" else "",
                "touched_cells_p90_median": 5 + offset if method == "cell" else "",
                "avg_candidates_median": 50 + method_index,
                "candidates_p90_median": 60 + method_index,
            })
    write_csv(child / "aggregated" / "final_checkpoint_summary.csv", final)
    write_csv(child / "aggregated" / "resource_summary.csv", [{
        "method": method, "peak_rss_kib_median": 1000 + method_index * 100 + offset,
        "end_to_end_time_s_median": 10 + offset,
    }])
    write_csv(child / "aggregated" / "cost_summary.csv", [{
        "method": method, "build_time_ms_median": 10 + offset,
        "maintenance_time_ms_median": 100 + offset,
        "online_time_ms_median": 1000 + offset,
    }])
    write_csv(child / "aggregated" / "cumulative_maintenance_summary.csv", [{
        "method": method, "batch_index": 15, "current_size": 100000,
        "cumulative_maintenance_time_ms_median": 100 + offset,
    }])
    if method == "cell":
        write_csv(child / "aggregated" / "cell_diagnostics.csv", [{
            "method": method, "batch_index": 15, "current_size": 100000,
            "total_cells_median": 16, "non_empty_cells_median": 16,
            "dsg_cells_median": 16, "exact_list_cells_median": 0,
            "cell_size_p50_median": 6200, "cell_size_p90_median": 6400,
            "cell_size_p99_median": 6500,
            "brute_to_dsg_transition_count_median": 0,
            "index_size_bytes_median": 5000 + offset,
        }])
    write_csv(child / "raw" / "checkpoint_metrics.csv", [
        {"record_type": "build", "method": method, "repeat": 1,
         "repeat_seed": seed, "git_commit": COMMIT, "batch_index": "",
         "insert_time_ms": "", "initial_index_size_bytes": 2000 + offset},
        {"record_type": "maintenance", "method": method, "repeat": 1,
         "repeat_seed": seed, "git_commit": COMMIT, "batch_index": 1,
         "insert_time_ms": 20 + offset, "initial_index_size_bytes": ""},
    ])
    tune_method = "winfilter" if method == "winfilter-p1" else method
    write_csv(child / "tuning" / "selected_params.csv", [
        {"method": tune_method, "range_ratio": ratio,
         "search_ef": 100 + offset, "candidate_pool_size": 100,
         "target_reached": "true"}
        for ratio in RATIOS
    ])
    write_csv(child / "tuning" / "all_trials.csv", [
        {"method": tune_method, "range_ratio": ratio,
         "search_ef": 100 + offset, "candidate_pool_size": 100,
         "trial_repeat": trial, "recall": 0.995,
         "complete_query_ratio": 1.0, "query_qps": 900,
         "query_time_ms": 1}
        for ratio in RATIOS for trial in (1, 2, 3)
    ])
    hashes = {
        "dataset_sha256": "1" * 64, "query_sha256": "2" * 64,
        "attrs_sha256": "3" * 64, "initial_sha256": "4" * 64,
        "remaining_sha256": "5" * 64, "groundtruth_sha256": "6" * 64,
        "query_split_sha256": "7" * 64, "workload_manifest_sha256": "8" * 64,
    }
    (child / "run_config.json").write_text(json.dumps({
        "git_commit": COMMIT, "dataset": dataset, "repeat_seeds": [seed],
        "methods": [method], **hashes,
    }), encoding="utf-8")
    (child / "workload" / "workload_manifest.json").write_text(json.dumps({
        "dataset": dataset, "seed": 2025, "groundtruth_sha256": "6" * 64,
        "range_sha256": {ratio: ratio.replace(".", "") * 16 for ratio in RATIOS},
        "test_query_ids": list(range(10)), "validation_query_ids": [10, 11],
    }), encoding="utf-8")
    (child / "completion_status.json").write_text(
        '{"completion_status":"SUCCESS"}\n', encoding="utf-8"
    )


def fixture(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / "frozen_commit.txt").write_text(COMMIT + "\n", encoding="utf-8")
    (root / "run_config.json").write_text(json.dumps({
        "frozen_experiment_commit": COMMIT, "repeat_seeds": list(SEEDS),
        "datasets": list(DATASETS), "methods": list(METHODS),
        "test_recall_tolerance": 0.005,
    }), encoding="utf-8")
    for dataset in DATASETS:
        for seed in SEEDS:
            for method in METHODS:
                child_fixture(root, dataset, seed, method)
    manifests = root / "datasets"
    manifests.mkdir()
    for dataset, dimension, tests, validation in (
        ("sift100k", 128, 1000, 200), ("gist100k", 960, 900, 100)
    ):
        (manifests / f"{dataset}_manifest.json").write_text(json.dumps({
            "dataset": dataset,
            "vectors": {"data": {"count": 100000, "dimension": dimension},
                        "query": {"count": tests + validation,
                                  "dimension": dimension}},
            "test_query_ids": list(range(tests)),
            "validation_query_ids": list(range(tests, tests + validation)),
            "parameters": {"attribute_seed": 2025, "initial_size": 25000,
                           "batch_size": 5000},
        }), encoding="utf-8")
        (manifests / f"{dataset}_pilot_workload_manifest.json").write_text(
            json.dumps({
                "seed": 2025, "groundtruth_sha256": "6" * 64,
                "range_sha256": {
                    ratio: ratio.replace(".", "") * 16 for ratio in RATIOS
                },
                "test_query_ids": list(range(10)),
                "validation_query_ids": [10, 11],
            }), encoding="utf-8",
        )


class FormalAnalysisTest(unittest.TestCase):
    def run_aggregator(self, root: Path):
        return subprocess.run(
            [sys.executable, ARGS.aggregator, "--result-root", str(root)],
            text=True, capture_output=True,
        )

    def test_median_iqr_qualification_and_exports(self):
        with tempfile.TemporaryDirectory(prefix="phase7_formal_analysis_") as temp:
            root = Path(temp)
            fixture(root)
            completed = self.run_aggregator(root)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            comparison = root / "comparison"
            fixed = read_csv(comparison / "fixed_budget_median_iqr.csv")
            self.assertEqual(len(fixed), 24)
            self.assertTrue({
                "LatencyMedianMs", "MaintenanceTimeMedianMs",
                "PeakRSSMedianBytes", "IndexSizeMedianBytes",
                "BuildTimeMedianMs", "InsertTimeMedianMs",
                "AvgTouchedCellsMedian", "AvgCandidatesMedian",
            } <= set(fixed[0]))
            cell = next(row for row in fixed if row["Dataset"] == "sift100k"
                        and row["Method"] == "Cell-DSG"
                        and row["RangeRatio"] == "0.01")
            self.assertEqual(cell["RepeatCount"], "5")
            self.assertEqual(float(cell["QueryQPSMedian"]), 1002.0)
            self.assertEqual(float(cell["QueryQPSQ1"]), 1001.0)
            self.assertEqual(float(cell["QueryQPSQ3"]), 1003.0)
            self.assertEqual(float(cell["QueryQPSIQR"]), 2.0)

            matched_summary = read_csv(
                comparison / "recall_matched_median_iqr.csv"
            )
            self.assertTrue({
                "LatencyMedianMs", "MaintenanceTimeMedianMs",
                "PeakRSSMedianBytes", "SelectedParametersPerSeed",
            } <= set(matched_summary[0]))

            all_rows = read_csv(comparison / "recall_matched_all_results.csv")
            self.assertEqual(len(all_rows), 120)
            failed = next(row for row in all_rows if row["Dataset"] == "sift100k"
                          and row["Method"] == "Cell-DSG"
                          and row["RangeRatio"] == "0.01"
                          and row["RepeatSeed"] == "2025")
            self.assertEqual(failed["Attainable"], "true")
            self.assertEqual(failed["TestRecallQualified"], "false")
            self.assertEqual(float(failed["TestRecallTolerance"]), 0.005)
            self.assertAlmostEqual(float(failed["RecallGap"]), -0.006)

            strict = read_csv(comparison / "recall_matched_test_qualified.csv")
            self.assertEqual(len(strict), 120)
            strict_failed = next(row for row in strict if
                                 row["Dataset"] == "sift100k"
                                 and row["Method"] == "Cell-DSG"
                                 and row["RangeRatio"] == "0.01"
                                 and row["RepeatSeed"] == "2025")
            self.assertEqual(strict_failed["StrictQPSRank"], "")
            diagnostics = read_csv(comparison / "diagnostics_median_iqr.csv")
            self.assertEqual(len(diagnostics), 6)
            self.assertTrue({
                "RangeRatio", "AvgTouchedCellsMedian", "TouchedCellsP90Median",
                "AvgCandidatesMedian", "CandidatesP90Median",
            } <= set(diagnostics[0]))
            failures = read_csv(comparison / "failure_summary.csv")
            self.assertTrue(any(row["FailureType"] == "test_recall_qualification"
                                for row in failures))
            self.assertTrue((root / "paper_export" / "candidate_table.tex").is_file())
            self.assertTrue((root / "formal_experiment_report.md").is_file())
            for dataset in DATASETS:
                dataset_root = root / dataset
                self.assertTrue((dataset_root / "tuning" /
                                 "selected_parameters_per_seed.csv").is_file())
                self.assertTrue((dataset_root / "aggregated" /
                                 "fixed_budget_median_iqr.csv").is_file())
                self.assertTrue((dataset_root / "tables" /
                                 "recall_matched_test_qualified.csv").is_file())
                self.assertTrue((dataset_root / "logs" /
                                 "child_run_index.csv").is_file())

            plotted = subprocess.run(
                [sys.executable, ARGS.plotter, "--result-root", str(root)],
                text=True, capture_output=True,
            )
            self.assertEqual(plotted.returncode, 0, plotted.stderr)
            figures = comparison / "figures"
            for name in (
                "fixed_budget_recall_qps", "validation_matched_qps",
                "strict_qualified_qps", "maintenance_time", "peak_rss",
                "index_size", "achieved_test_recall", "cell_diagnostics",
            ):
                self.assertGreater((figures / f"{name}.png").stat().st_size, 0)
                self.assertGreater((figures / f"{name}.svg").stat().st_size, 0)
            candidate = root / "paper_export" / "candidate_figure.pdf"
            self.assertTrue(candidate.read_bytes().startswith(b"%PDF"))
            for dataset in DATASETS:
                dataset_figures = root / dataset / "figures"
                self.assertGreater(
                    (dataset_figures / "strict_qualified_qps.svg").stat().st_size,
                    0,
                )
                metadata = json.loads(
                    (dataset_figures / "strict_qualified_qps.json").read_text()
                )
                self.assertTrue(all(
                    point["label"].startswith(dataset)
                    for point in metadata["points"]
                ))

    def test_rejects_missing_duplicate_and_commit_mismatch(self):
        cases = ("missing", "duplicate", "commit", "pilot-groundtruth")
        with tempfile.TemporaryDirectory(prefix="phase7_formal_invalid_") as temp:
            base = Path(temp)
            for case in cases:
                root = base / case
                fixture(root)
                if case == "missing":
                    target = root / "gist100k" / "raw" / "seed_2029" / "cell"
                    target.rename(root / "removed")
                elif case == "duplicate":
                    source = root / "sift100k" / "raw" / "seed_2025" / "cell"
                    source.rename(source.parent / "cell-duplicate")
                elif case == "commit":
                    path = (root / "sift100k" / "raw" / "seed_2025" /
                            "cell" / "run_config.json")
                    document = json.loads(path.read_text())
                    document["git_commit"] = "b" * 40
                    path.write_text(json.dumps(document))
                else:
                    path = root / "datasets" / "sift100k_pilot_workload_manifest.json"
                    document = json.loads(path.read_text())
                    document["groundtruth_sha256"] = "9" * 64
                    path.write_text(json.dumps(document))
                completed = self.run_aggregator(root)
                self.assertNotEqual(completed.returncode, 0, case)
                self.assertFalse((root / "comparison").exists(), case)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--aggregator", required=True)
    parser.add_argument("--plotter", required=True)
    return parser.parse_args()


if __name__ == "__main__":
    ARGS = parse_args()
    unittest.main(argv=["test_phase7_formal_analysis.py"])
