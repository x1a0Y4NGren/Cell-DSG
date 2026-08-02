#!/usr/bin/env python3

import argparse
import hashlib
import json
import subprocess
import tempfile
import unittest
from pathlib import Path


METHODS = (
    "cell", "hnsw", "primary", "winfilter-p1", "winfilter-p3", "winfilter-p5"
)


def build_record(method):
    return {
        "record_type": "build", "method": method, "repeat": 1,
        "initial_size": 4, "build_time_ms": 1.0,
        "initial_index_size_bytes": 10,
    }


def maintenance(method, batch, period):
    current = 4 + 4 * batch
    rebuilt = period and batch % period == 0
    last = current if rebuilt else 4 + 4 * (batch - batch % period) if period else 4
    return {
        "record_type": "maintenance", "method": method, "repeat": 1,
        "batch_index": batch, "current_size": current, "inserted_count": 4,
        "rebuilt": bool(rebuilt), "insert_time_ms": 0.0 if period else 1.0,
        "rebuild_time_ms": 1.0 if rebuilt else 0.0,
        "delta_append_time_ms": 0.1 if period else 0.0,
        "total_maintenance_time_ms": 1.1,
        "brute_to_dsg_transition_count": 0,
        "delta_buffer_size": 0 if rebuilt or not period else current-last,
        "rebuild_count": 1 + (batch // period if period else 0),
    }


def query_record(method, batch, ratio, budget, mode, period):
    current = 4 + 4 * batch
    last = current if not period else 4 + 4 * (batch - batch % period)
    return {
        "record_type": "query", "method": method, "repeat": 1,
        "batch_index": batch, "current_size": current,
        "last_rebuilt_size": last, "range_ratio": ratio,
        "budget_mode": budget, "query_mode": mode, "search_ef": 8,
        "candidate_pool_size": 4, "target_reached": True,
        "query_count": 4, "query_time_ms": 1.0, "query_qps": 4000.0,
        "current_state_recall": 1.0, "snapshot_index_recall": 1.0,
        "complete_query_ratio": 1.0, "legacy_complete_query_ratio": 1.0,
        "incomplete_query_count": 0, "legacy_incomplete_query_count": 0,
        "avg_candidate_count": 4.0, "avg_returned_count": 2.0,
        "visible_data_ratio": last/current, "freshness_loss": 0.0,
        "current_gt_new_item_fraction": 0.0, "new_item_hit_ratio": None,
        "delta_scanned_labels": (
            (current-last)*4 if mode == "delta" else 0
        ),
        "delta_scan_time_ms": 0.1 if mode == "delta" else 0.0,
    }


def fixture(root: Path):
    raw = root / "raw" / "repeat_01"
    raw.mkdir(parents=True)
    for method in METHODS:
        period = int(method[-1]) if method.startswith("winfilter-") else 0
        modes = (
            ("current",) if not period else
            ("fresh",) if period == 1 else ("stale", "delta")
        )
        records = [build_record(method)]
        records.extend(maintenance(method, b, period) for b in (1, 2))
        for batch in (0, 1, 2):
            for ratio in (0.01, 0.08, 0.64):
                for budget in ("fixed", "recall_matched"):
                    for mode in modes:
                        records.append(
                            query_record(method, batch, ratio, budget, mode, period)
                        )
        path = raw / f"{method}.jsonl"
        path.write_text(
            "".join(json.dumps(row) + "\n" for row in records),
            encoding="utf-8",
        )
        Path(str(path) + ".manifest.json").write_text(
            json.dumps({
                "method": method, "repeat": 1,
                "output_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "dataset_sha256": "d", "query_sha256": "q",
                "attrs_sha256": "a", "initial_sha256": "i",
                "remaining_sha256": "r", "groundtruth_sha256": "g",
            }),
            encoding="utf-8",
        )
    config = root / "run_config.json"
    config.write_text(json.dumps({
        "format_version": 1, "git_commit": "abc",
        "repeat_seeds": [2025], "methods": list(METHODS),
        "initial_size": 4, "batch_size": 4, "final_size": 12,
        "checkpoint_sizes": [4, 8, 12],
        "range_ratios": [0.01, 0.08, 0.64],
        "budget_modes": ["fixed", "recall_matched"],
        "test_query_count": 4, "fixed_search_ef": 8,
        "fixed_candidate_pool_size": 4,
        "dataset_sha256": "d", "query_sha256": "q",
        "attrs_sha256": "a", "initial_sha256": "i",
        "remaining_sha256": "r", "groundtruth_sha256": "g",
    }), encoding="utf-8")
    selected = root / "selected.csv"
    selected.write_text(
        "method,range_ratio,search_ef,candidate_pool_size,target_reached\n"
        + "".join(
            f"{method},{ratio},8,4,true\n"
            for method in ("cell", "hnsw", "primary", "winfilter")
            for ratio in ("0.01", "0.08", "0.64")
        ), encoding="utf-8"
    )
    return config, root / "raw", selected


class CollectorTest(unittest.TestCase):
    def run_collector(self, config, raw, selected, output):
        return subprocess.run([
            ARGS.python, ARGS.collector, "--run-config", str(config),
            "--raw-dir", str(raw), "--selected-params", str(selected),
            "--output-csv", str(output / "records.csv"),
            "--output-jsonl", str(output / "records.jsonl"),
        ], text=True, capture_output=True)

    def test_success_missing_and_duplicate(self):
        with tempfile.TemporaryDirectory(prefix="phase61_collector_") as temp:
            root = Path(temp)
            config, raw, selected = fixture(root)
            output = root / "collected"
            completed = self.run_collector(config, raw, selected, output)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertTrue((output / "records.csv").is_file())
            self.assertTrue((output / "records.jsonl").is_file())

            path = raw / "repeat_01" / "cell.jsonl"
            rows = path.read_text(encoding="utf-8").splitlines()
            path.write_text("\n".join(rows[:-1]) + "\n", encoding="utf-8")
            failed = self.run_collector(
                config, raw, selected, root / "missing-output"
            )
            self.assertNotEqual(failed.returncode, 0)
            self.assertFalse((root / "missing-output" / "records.csv").exists())

            path.write_text("\n".join(rows + [rows[-1]]) + "\n", encoding="utf-8")
            failed = self.run_collector(
                config, raw, selected, root / "duplicate-output"
            )
            self.assertNotEqual(failed.returncode, 0)
            self.assertFalse((root / "duplicate-output" / "records.csv").exists())


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--collector", required=True)
    parser.add_argument("--python", required=True)
    return parser.parse_args()


if __name__ == "__main__":
    ARGS = parse_args()
    unittest.main(argv=["test_phase61_online_collector.py"])
