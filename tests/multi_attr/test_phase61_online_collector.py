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
PILOT_METHODS = ("cell", "hnsw", "primary", "winfilter-p1")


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
        "avg_candidates": 4.0, "candidates_p50": 4.0,
        "candidates_p90": 4.0,
        "avg_touched_cells": 1.0 if method == "cell" else None,
        "touched_cells_p50": 1.0 if method == "cell" else None,
        "touched_cells_p90": 1.0 if method == "cell" else None,
        "visible_data_ratio": last/current, "freshness_loss": 0.0,
        "current_gt_new_item_fraction": 0.0, "new_item_hit_ratio": None,
        "delta_scanned_labels": (
            (current-last)*4 if mode == "delta" else 0
        ),
        "delta_scan_time_ms": 0.1 if mode == "delta" else 0.0,
    }


def cell_diagnostics(batch):
    occupancies = (
        [(2, "exact_list"), (2, "exact_list"), (0, "empty"), (0, "empty")]
        if batch == 0 else
        [(4, "dsg"), (2, "exact_list"), (2, "exact_list"), (0, "empty")]
        if batch == 1 else
        [(4, "dsg"), (4, "dsg"), (2, "exact_list"), (2, "exact_list")]
    )
    summaries = (
        (2, 0, 2, 1.0, 0, 2, 1.0, 2.0, 2.0, 0)
        if batch == 0 else
        (3, 1, 2, 2.0, 0, 4, 2.0, 3.4, 3.94, 1)
        if batch == 1 else
        (4, 2, 2, 3.0, 2, 4, 3.0, 4.0, 4.0, 2)
    )
    non_empty, dsg, exact, average, minimum, maximum, p50, p90, p99, transitions = summaries
    return {
        "record_type": "cell_diagnostics", "method": "cell", "repeat": 1,
        "batch_index": batch, "current_size": 4 + 4 * batch,
        "total_cells": 4, "non_empty_cells": non_empty,
        "dsg_cells": dsg, "exact_list_cells": exact,
        "average_cell_size": average, "minimum_cell_size": minimum,
        "maximum_cell_size": maximum, "cell_size_p50": p50,
        "cell_size_p90": p90, "cell_size_p99": p99,
        "brute_to_dsg_transition_count": transitions,
        "index_size_bytes": 10, "indexed_label_count": 4 + 4 * batch,
        "cell_occupancy": [
            {"cell_id": cell_id, "cell_size": size, "representation": representation}
            for cell_id, (size, representation) in enumerate(occupancies)
        ],
    }


def fixture(root: Path, methods=METHODS):
    raw = root / "raw" / "repeat_01"
    raw.mkdir(parents=True)
    for method in methods:
        period = int(method[-1]) if method.startswith("winfilter-") else 0
        modes = (
            ("current",) if not period else
            ("fresh",) if period == 1 else ("stale", "delta")
        )
        records = [build_record(method)]
        records.extend(maintenance(method, b, period) for b in (1, 2))
        if method == "cell":
            records.extend(cell_diagnostics(batch) for batch in (0, 1, 2))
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
                "dataset_sha256": "d" * 64, "query_sha256": "e" * 64,
                "attrs_sha256": "a" * 64, "initial_sha256": "1" * 64,
                "remaining_sha256": "2" * 64, "groundtruth_sha256": "f" * 64,
            }),
            encoding="utf-8",
        )
    config = root / "run_config.json"
    config.write_text(json.dumps({
        "format_version": 2, "result_schema_version": "phase7-online-v1",
        "git_commit": "abc", "dataset": "toy",
        "query_split_sha256": "3" * 64, "workload_manifest_sha256": "4" * 64,
        "repeat_seeds": [2025], "methods": list(methods),
        "initial_size": 4, "batch_size": 4, "final_size": 12,
        "checkpoint_sizes": [4, 8, 12],
        "range_ratios": [0.01, 0.08, 0.64],
        "budget_modes": ["fixed", "recall_matched"],
        "test_query_count": 4, "fixed_search_ef": 8,
        "fixed_candidate_pool_size": 4,
        "dataset_sha256": "d" * 64, "query_sha256": "e" * 64,
        "attrs_sha256": "a" * 64, "initial_sha256": "1" * 64,
        "remaining_sha256": "2" * 64, "groundtruth_sha256": "f" * 64,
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


def add_provenance(config: Path, raw: Path, methods=METHODS) -> None:
    document = json.loads(config.read_text(encoding="utf-8"))
    document["raw_record_git_commit"] = "a" * 40
    document["raw_record_repeat_seeds"] = [2025]
    config.write_text(json.dumps(document), encoding="utf-8")
    for method in methods:
        path = raw / "repeat_01" / f"{method}.jsonl"
        records = [json.loads(line) for line in path.read_text().splitlines()]
        for record in records:
            record["git_commit"] = "a" * 40
            record["repeat_seed"] = 2025
        path.write_text(
            "".join(json.dumps(record) + "\n" for record in records),
            encoding="utf-8",
        )
        manifest_path = Path(str(path) + ".manifest.json")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["git_commit"] = "a" * 40
        manifest["repeat_seed"] = 2025
        manifest["output_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")


def replace_records(raw: Path, method: str, records: list[dict]) -> None:
    path = raw / "repeat_01" / f"{method}.jsonl"
    path.write_text(
        "".join(json.dumps(record) + "\n" for record in records), encoding="utf-8"
    )
    manifest_path = Path(str(path) + ".manifest.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["output_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")


def read_records(raw: Path, method: str) -> list[dict]:
    path = raw / "repeat_01" / f"{method}.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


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

    def test_four_method_subset_and_invalid_method_lists(self):
        with tempfile.TemporaryDirectory(prefix="phase61_subset_collector_") as temp:
            root = Path(temp)
            config, raw, selected = fixture(root, PILOT_METHODS)
            completed = self.run_collector(config, raw, selected, root / "subset-output")
            self.assertEqual(completed.returncode, 0, completed.stderr)

            document = json.loads(config.read_text(encoding="utf-8"))
            for methods in (
                [], ["cell", "cell"], ["cell", "unsupported"], "cell hnsw"
            ):
                document["methods"] = methods
                config.write_text(json.dumps(document), encoding="utf-8")
                failed = self.run_collector(
                    config, raw, selected, root / f"invalid-{len(str(methods))}"
                )
                self.assertNotEqual(failed.returncode, 0)

    def test_rejects_invalid_cell_diagnostics(self):
        mutators = {
            "missing-stage": lambda records: [
                record for record in records
                if not (record["record_type"] == "cell_diagnostics" and record["batch_index"] == 1)
            ],
            "duplicate-stage": lambda records: records + [
                next(record for record in records if record["record_type"] == "cell_diagnostics")
            ],
            "representation-count": lambda records: _mutate_diagnostic(
                records, 1, "dsg_cells", 2
            ),
            "percentile-order": lambda records: _mutate_diagnostic(
                records, 1, "cell_size_p90", 1.0
            ),
            "missing-cell": lambda records: _mutate_occupancy(records, 1, "missing"),
            "duplicate-cell": lambda records: _mutate_occupancy(records, 1, "duplicate"),
            "size-sum": lambda records: _mutate_occupancy(records, 1, "size"),
        }
        with tempfile.TemporaryDirectory(prefix="phase61_bad_diagnostics_") as temp:
            root = Path(temp)
            for name, mutator in mutators.items():
                case = root / name
                config, raw, selected = fixture(case, PILOT_METHODS)
                replace_records(raw, "cell", mutator(read_records(raw, "cell")))
                failed = self.run_collector(config, raw, selected, case / "output")
                self.assertNotEqual(failed.returncode, 0, name)
                self.assertFalse((case / "output" / "records.csv").exists())

            case = root / "non-cell"
            config, raw, selected = fixture(case, PILOT_METHODS)
            hnsw = read_records(raw, "hnsw")
            invalid = cell_diagnostics(0)
            invalid["method"] = "hnsw"
            hnsw.append(invalid)
            replace_records(raw, "hnsw", hnsw)
            failed = self.run_collector(config, raw, selected, case / "output")
            self.assertNotEqual(failed.returncode, 0)

    def test_requires_frozen_commit_and_repeat_seed_when_configured(self):
        with tempfile.TemporaryDirectory(prefix="phase61_provenance_") as temp:
            root = Path(temp)
            config, raw, selected = fixture(root, PILOT_METHODS)
            add_provenance(config, raw, PILOT_METHODS)
            completed = self.run_collector(
                config, raw, selected, root / "valid-output"
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)

            records = read_records(raw, "cell")
            records[-1]["git_commit"] = "b" * 40
            replace_records(raw, "cell", records)
            failed = self.run_collector(
                config, raw, selected, root / "mismatch-output"
            )
            self.assertNotEqual(failed.returncode, 0)
            self.assertIn("provenance", failed.stderr.lower())


def _mutate_diagnostic(records, batch, field, value):
    records = json.loads(json.dumps(records))
    target = next(
        record for record in records
        if record["record_type"] == "cell_diagnostics" and record["batch_index"] == batch
    )
    target[field] = value
    return records


def _mutate_occupancy(records, batch, mode):
    records = json.loads(json.dumps(records))
    target = next(
        record for record in records
        if record["record_type"] == "cell_diagnostics" and record["batch_index"] == batch
    )
    if mode == "missing":
        target["cell_occupancy"].pop()
    elif mode == "duplicate":
        target["cell_occupancy"][1]["cell_id"] = 0
    else:
        target["cell_occupancy"][0]["cell_size"] += 1
    return records


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--collector", required=True)
    parser.add_argument("--python", required=True)
    return parser.parse_args()


if __name__ == "__main__":
    ARGS = parse_args()
    unittest.main(argv=["test_phase61_online_collector.py"])
