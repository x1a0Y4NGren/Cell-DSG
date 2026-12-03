#!/usr/bin/env python3

import argparse
import importlib.util
import unittest


def load_module(path: str):
    spec = importlib.util.spec_from_file_location("phase8_formal_analysis", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def diagnostic(batch, sizes, representations, transitions):
    return {
        "record_type": "cell_diagnostics",
        "batch_index": batch,
        "brute_to_dsg_transition_count": transitions,
        "cell_occupancy": [
            {"cell_id": index, "cell_size": size,
             "representation": representations[index]}
            for index, size in enumerate(sizes)
        ],
    }


class Phase8FormalAnalysisTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module = load_module(ARGS.aggregator)

    def test_promotion_events_are_reconstructed_and_cross_checked(self):
        records = [
            diagnostic(0, [57, 70, 0], ["exact_list", "dsg", "empty"], 0),
            {"record_type": "maintenance", "batch_index": 1,
             "brute_to_dsg_transition_count": 1},
            diagnostic(1, [64, 75, 0], ["dsg", "dsg", "empty"], 1),
            {"record_type": "maintenance", "batch_index": 2,
             "brute_to_dsg_transition_count": 0},
            diagnostic(2, [68, 80, 2], ["dsg", "dsg", "exact_list"], 1),
        ]
        events = self.module.reconstruct_promotion_events(records)
        self.assertEqual(events, [{
            "PromotionBatch": 1,
            "PromotedCellId": 0,
            "CellSizeBefore": 57,
            "CellSizeAfter": 64,
        }])
        records[1]["brute_to_dsg_transition_count"] = 0
        with self.assertRaisesRegex(ValueError, "promotion"):
            self.module.reconstruct_promotion_events(records)

    def test_strict_winner_excludes_unqualified_methods(self):
        rows = [
            {"Method": "Cell-DSG", "QueryQPS": 100.0,
             "TestRecallQualified": True},
            {"Method": "HNSW-PF", "QueryQPS": 200.0,
             "TestRecallQualified": False},
            {"Method": "Primary-DSG", "QueryQPS": 80.0,
             "TestRecallQualified": True},
            {"Method": "WinFilter-P1", "QueryQPS": 90.0,
             "TestRecallQualified": True},
        ]
        summary = self.module.strict_winner(rows)
        self.assertEqual(summary["strict_winner"], "Cell-DSG")
        self.assertEqual(summary["strongest_qualified_baseline"], "WinFilter-P1")
        self.assertAlmostEqual(
            summary["CellDSG_speedup_vs_strongest_qualified_baseline"], 10 / 9
        )

    def test_one_distribution_pilot_qualification_does_not_require_uniform(self):
        per_run = []
        for ratio in ("0.01", "0.08", "0.64"):
            for method in ("Cell-DSG", "HNSW-PF", "Primary-DSG", "WinFilter-P1"):
                per_run.append({
                    "Distribution": "Zipf-0.75", "RangeRatio": ratio,
                    "Method": method, "TestRecallQualified": True,
                    "RecallMatchedQPS": 100.0,
                })
        rows = self.module.qualification_rows(per_run, 1)
        self.assertEqual(len(rows), 12)
        self.assertEqual({row["Distribution"] for row in rows}, {"Zipf-0.75"})

    def test_split_selectivity_summary_and_exact_count_gate(self):
        rows = []
        for query in range(1200):
            rows.append({
                "distribution": "Uniform", "target_ratio": "0.01",
                "query_id": str(query), "target_count": "1000",
                "actual_count": "1000", "eligible_fraction": "0.01",
            })
        summary = self.module.selectivity_summary(rows)
        self.assertEqual(len(summary), 2)
        by_split = {row["split"]: row for row in summary}
        self.assertEqual(by_split["test"]["query_count"], 1000)
        self.assertEqual(by_split["validation"]["query_count"], 200)
        self.assertEqual(by_split["test"]["exact_target_miss_count"], 0)
        rows[0]["actual_count"] = "999"
        with self.assertRaisesRegex(ValueError, "recorded"):
            self.module.assert_recomputed_counts(rows, {0: 1000})


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--aggregator", required=True)
    return parser.parse_args()


if __name__ == "__main__":
    ARGS = parse_args()
    unittest.main(argv=["test_phase8_distribution_formal_analysis.py"])
