#!/usr/bin/env python3

import argparse
import csv
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path


def load_module(path: str):
    spec = importlib.util.spec_from_file_location("phase61_aggregate", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class AnalysisTest(unittest.TestCase):
    def test_delta_buffer_size_uses_index_snapshot_gap(self):
        module = load_module(ARGS.plot_metrics)
        row = {
            "current_size": "30000",
            "last_rebuilt_size": "25000",
            "delta_scanned_labels_median": "100000",
        }
        self.assertEqual(module.delta_buffer_size(row), 5000)

    def test_descriptive_statistics(self):
        module = load_module(ARGS.aggregator)
        result = module.stats([1.0, 2.0, 3.0, 4.0, 5.0])
        self.assertEqual(result["count"], 5)
        self.assertEqual(result["median"], 3.0)
        self.assertEqual(result["q1"], 2.0)
        self.assertEqual(result["q3"], 4.0)
        self.assertEqual(result["iqr"], 2.0)
        self.assertAlmostEqual(result["std"], 1.5811388300841898)
        self.assertIsNone(module.stats([0.0, 0.0])["cv"])

    def test_elapsed_time_and_cost_aggregation(self):
        module = load_module(ARGS.aggregator)
        self.assertEqual(module.elapsed_seconds("1:02.50"), 62.5)
        self.assertEqual(module.elapsed_seconds("1:02:03"), 3723.0)
        rows = [
            {
                "record_type": "build", "method": "cell", "repeat": "1",
                "build_time_ms": "10",
            },
            {
                "record_type": "maintenance", "method": "cell", "repeat": "1",
                "total_maintenance_time_ms": "5",
            },
            {
                "record_type": "query", "method": "cell", "repeat": "1",
                "query_time_ms": "2",
            },
        ]
        result = module.aggregate_costs(rows)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["online_time_ms_median"], 17.0)

    def test_cell_diagnostic_and_query_distribution_aggregation(self):
        module = load_module(ARGS.aggregator)
        occupancy_initial = json.dumps([
            {"cell_id": 0, "cell_size": 4, "representation": "exact_list"},
            {"cell_id": 1, "cell_size": 0, "representation": "empty"},
        ], separators=(",", ":"))
        occupancy_final = json.dumps([
            {"cell_id": 0, "cell_size": 5, "representation": "dsg"},
            {"cell_id": 1, "cell_size": 3, "representation": "exact_list"},
        ], separators=(",", ":"))
        rows = []
        for batch, current, occupancy, transitions in (
            ("0", "4", occupancy_initial, "0"),
            ("1", "8", occupancy_final, "1"),
        ):
            rows.append({
                "record_type": "cell_diagnostics", "method": "cell",
                "repeat": "1", "batch_index": batch, "current_size": current,
                "total_cells": "2", "non_empty_cells": "1" if batch == "0" else "2",
                "dsg_cells": "0" if batch == "0" else "1",
                "exact_list_cells": "1", "average_cell_size": str(int(current) / 2),
                "minimum_cell_size": "0" if batch == "0" else "3",
                "maximum_cell_size": "4" if batch == "0" else "5",
                "cell_size_p50": "2" if batch == "0" else "4",
                "cell_size_p90": "3.6" if batch == "0" else "4.8",
                "cell_size_p99": "3.96" if batch == "0" else "4.98",
                "brute_to_dsg_transition_count": transitions,
                "index_size_bytes": "100", "indexed_label_count": current,
                "cell_occupancy": occupancy,
            })
        diagnostics = module.aggregate_cell_diagnostics(rows)
        self.assertEqual(len(diagnostics), 2)
        self.assertEqual(diagnostics[-1]["indexed_label_count_median"], 8.0)
        self.assertEqual(
            diagnostics[-1]["brute_to_dsg_transition_count_median"], 1.0
        )
        occupancy_rows = module.cell_occupancy_rows(rows)
        self.assertEqual(
            list(occupancy_rows[0]),
            ["method", "repeat", "batch_index", "current_size", "cell_id",
             "cell_size", "representation"],
        )
        self.assertEqual(len(occupancy_rows), 4)
        self.assertEqual(occupancy_rows[-1]["cell_size"], 3)

        query = {
            "record_type": "query", "method": "cell", "batch_index": "1",
            "current_size": "8", "last_rebuilt_size": "8", "range_ratio": "0.01",
            "budget_mode": "recall_matched", "query_mode": "current",
            "search_ef": "8", "candidate_pool_size": "4", "target_reached": "False",
        }
        for metric in module.QUERY_METRICS:
            query[metric] = "0"
        query.update({
            "candidates_p50": "3", "candidates_p90": "5",
            "avg_candidates": "4", "avg_candidate_count": "4",
            "avg_touched_cells": "2", "touched_cells_p50": "1",
            "touched_cells_p90": "3", "incomplete_query_count": "2",
        })
        aggregated = module.aggregate_queries([query])[0]
        self.assertEqual(aggregated["candidates_p90_median"], 5.0)
        self.assertEqual(aggregated["touched_cells_p50_median"], 1.0)
        self.assertEqual(aggregated["incomplete_query_count_median"], 2.0)
        self.assertEqual(aggregated["target_reached"], "False")

    def test_evidence_outputs_and_manifest_cover_final_metadata(self):
        module = load_module(ARGS.evidence)
        with tempfile.TemporaryDirectory(prefix="phase61_evidence_") as temp:
            root = Path(temp)
            aggregated = root / "aggregated"
            figures = root / "figures"
            aggregated.mkdir()
            figures.mkdir()
            query_rows = []
            modes = {
                "cell": ("current",),
                "hnsw": ("current",),
                "primary": ("current",),
                "winfilter-p1": ("fresh",),
                "winfilter-p3": ("stale", "delta"),
                "winfilter-p5": ("stale", "delta"),
            }
            for method, query_modes in modes.items():
                for query_mode in query_modes:
                    query_rows.append({
                        "method": method, "current_size": "100000",
                        "budget_mode": "fixed", "range_ratio": "0.01",
                        "query_mode": query_mode,
                        "current_state_recall_median": "0.99",
                        "query_qps_median": "1000",
                        "complete_query_ratio_median": "1",
                        "search_ef": "200", "candidate_pool_size": "100",
                        "target_reached": "True",
                        "visible_data_ratio_median": "1",
                    })
            for method in ("cell", "hnsw", "primary", "winfilter-p1"):
                query_mode = "fresh" if method == "winfilter-p1" else "current"
                for ratio in ("0.01", "0.08", "0.64"):
                    query_rows.append({
                        "method": method, "current_size": "100000",
                        "budget_mode": "recall_matched",
                        "range_ratio": ratio, "query_mode": query_mode,
                        "current_state_recall_median": "0.995",
                        "query_qps_median": "900",
                        "complete_query_ratio_median": "1",
                        "search_ef": "400", "candidate_pool_size": "200",
                        "target_reached": "True",
                        "visible_data_ratio_median": "1",
                    })
            self.write_csv(
                aggregated / "checkpoint_median_iqr.csv", query_rows
            )
            maintenance_rows = []
            for method in modes:
                maintenance_rows.append({
                    "method": method, "current_size": "100000",
                    "total_maintenance_time_ms_median": "100",
                    "rebuild_count_median": (
                        "16" if method == "winfilter-p1"
                        else "6" if method == "winfilter-p3"
                        else "4" if method == "winfilter-p5"
                        else "0"
                    ),
                })
            self.write_csv(
                aggregated / "strategy_summary.csv", maintenance_rows
            )
            self.write_csv(
                aggregated / "cumulative_maintenance_summary.csv",
                [{
                    "method": method, "current_size": "100000",
                    "cumulative_maintenance_time_ms_median": "100",
                } for method in modes],
            )
            self.write_csv(
                aggregated / "resource_summary.csv",
                [{"method": method, "peak_rss_kib_median": "1048576"}
                 for method in modes],
            )
            for name in (
                "fig_dynamic_freshness_cost",
                "fig_maintenance_quality_tradeoff",
                "fig_recall_matched_query_qps",
                "fig_winfilter_delta_cost",
                "fig_resource_cost",
            ):
                for suffix in (".pdf", ".svg", ".png"):
                    (figures / f"{name}{suffix}").write_bytes(b"fixture")
            (root / "run_config.json").write_text(
                json.dumps({"git_commit": "fixture", "range_ratios": [0.01]}),
                encoding="utf-8",
            )
            (root / "environment.json").write_text(
                '{"platform":"fixture"}\n', encoding="utf-8"
            )
            (root / "completion_status.json").write_text(
                '{"completion_status":"SUCCESS"}\n', encoding="utf-8"
            )
            module.run(root)
            manifest = json.loads(
                (root / "manifest.json").read_text(encoding="utf-8")
            )
            self.assertIn("environment.json", manifest)
            self.assertIn("completion_status.json", manifest)
            self.assertTrue((root / "config.yaml").is_file())
            self.assertTrue((root / "failure_log.md").is_file())
            self.assertEqual(len(list((root / "tables").glob("*.tex"))), 3)
            self.assertEqual(len(list((root / "tables").glob("*.csv"))), 3)
            for table in (root / "tables").glob("*.tex"):
                content = table.read_text(encoding="utf-8")
                self.assertIn("\\toprule", content)
                self.assertNotIn("|", content)
            matched_table = (
                root / "tables" / "table_recall_matched.tex"
            ).read_text(encoding="utf-8")
            self.assertIn("1\\%", matched_table)
            self.assertIn("8\\%", matched_table)
            self.assertIn("64\\%", matched_table)

    @staticmethod
    def write_csv(path: Path, rows: list[dict]) -> None:
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--aggregator", required=True)
    parser.add_argument("--evidence", required=True)
    parser.add_argument("--plot-metrics", required=True)
    return parser.parse_args()


if __name__ == "__main__":
    ARGS = parse_args()
    unittest.main(argv=["test_phase61_analysis.py"])
