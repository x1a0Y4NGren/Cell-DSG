#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import subprocess
import tempfile
import unittest
from pathlib import Path


def load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Step4ReviewerExperimentsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        parser = argparse.ArgumentParser()
        parser.add_argument("--runner", type=Path, required=True)
        parser.add_argument("--aggregator", type=Path, required=True)
        parser.add_argument("--plotter", type=Path, required=True)
        parser.add_argument("--method-app", type=Path, required=True)
        parser.add_argument("--promotion-app", type=Path, required=True)
        cls.args = parser.parse_args()
        cls.runner = load(cls.args.runner, "step4_runner_tested")
        cls.aggregator = load(cls.args.aggregator, "step4_aggregator_tested")
        cls.plotter = load(cls.args.plotter, "step4_plotter_tested")

    def test_exact_frozen_matrix(self):
        self.assertEqual(len(self.runner.COORDINATES), 27)
        self.assertEqual({item[0] for item in self.runner.COORDINATES}, {2, 4, 8})
        self.assertEqual({item[1] for item in self.runner.COORDINATES}, {32, 64, 128})
        self.assertEqual({item[2] for item in self.runner.COORDINATES}, {2025, 2026, 2027})
        self.assertEqual(self.runner.PROMOTION_DECISION, "MICROBENCH_REQUIRED")

    def test_sensitivity_command_is_cell_fixed_one_percent_only(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            args = argparse.Namespace(
                scale_root=root / "scale", shared_workload_root=root / "shared",
                build_dir=root / "build",
            )
            command, raw, raw_manifest = self.runner._sensitivity_command(
                args, root / "attempt", (8, 128, 2027), "a" * 40
            )
            rendered = " ".join(command)
            self.assertIn("-method cell", rendered)
            self.assertIn("-range_ratio_filter 0.01", rendered)
            self.assertIn("-fixed_only 1", rendered)
            self.assertIn("-fixed_search_ef 200", rendered)
            self.assertIn("-fixed_candidate_pool_size 100", rendered)
            self.assertNotIn(" 0.08", rendered)
            self.assertNotIn(" 0.64", rendered)
            self.assertTrue(str(raw_manifest).endswith(".jsonl.manifest.json"))
            self.assertTrue(raw.parent.is_dir())

    def test_all_sensitivity_commands_omit_max_batches_for_full_schedule(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            args = argparse.Namespace(
                scale_root=root / "scale", shared_workload_root=root / "shared",
                build_dir=root / "build",
            )
            audited = []
            for coordinate in self.runner.COORDINATES:
                segments, minimum, seed = coordinate
                attempt = root / f"S{segments}_m{minimum}_seed{seed}"
                command, _, _ = self.runner._sensitivity_command(
                    args, attempt, coordinate, "b" * 40
                )
                self.assertNotIn("-max_batches", command)
                values = dict(zip(command[1::2], command[2::2]))
                self.assertEqual(values["-N"], "100000")
                self.assertEqual(values["-initial_size"], "25000")
                self.assertEqual(values["-batch_size"], "5000")
                self.assertEqual(values["-segments_per_attr"], str(segments))
                self.assertEqual(values["-min_cell_size"], str(minimum))
                self.assertEqual(values["-seed"], str(seed))
                self.assertEqual(values["-repeat_seed"], str(seed))
                self.assertEqual(values["-fixed_search_ef"], "200")
                self.assertEqual(values["-fixed_candidate_pool_size"], "100")
                self.assertEqual(values["-range_ratio_filter"], "0.01")
                self.assertEqual(values["-fixed_only"], "1")
                audited.append(coordinate)
            self.assertEqual(tuple(audited), self.runner.COORDINATES)

    @staticmethod
    def _raw_rows(segments=4, seed=2025, commit="b" * 40):
        common = {"method": "cell", "repeat_seed": seed, "git_commit": commit}
        rows = [{"record_type": "build", **common}]
        for batch in range(16):
            rows.append({
                "record_type": "cell_diagnostics", "batch_index": batch,
                "current_size": 25000 + batch * 5000, "total_cells": segments ** 2,
                **common,
            })
            rows.append({
                "record_type": "query", "batch_index": batch,
                "range_ratio": .01, "budget_mode": "fixed", "query_mode": "current",
                "search_ef": 200, "candidate_pool_size": 100, "query_count": 1000,
                **common,
            })
            if batch:
                rows.append({"record_type": "maintenance", "batch_index": batch, **common})
        return rows

    def test_raw_validator_accepts_exact_48_and_rejects_extra_ratio(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "raw.jsonl"
            rows = self._raw_rows()
            path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            self.runner._validate_sensitivity_raw(path, (4, 64, 2025), "b" * 40)
            next(row for row in rows if row["record_type"] == "query")["range_ratio"] = .08
            path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "query protocol"):
                self.runner._validate_sensitivity_raw(path, (4, 64, 2025), "b" * 40)

    def test_final_diagnostic_identity_uses_only_secondary_filter_dimensions(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "raw.jsonl"
            rows = self._raw_rows(segments=2, commit="c" * 40)
            for row in rows:
                if row["record_type"] == "cell_diagnostics":
                    row["total_cells"] = 2 ** 2
            path.write_text(
                "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
            )
            identity = self.runner._validate_sensitivity_raw(
                path, (2, 32, 2025), "c" * 40
            )
            self.assertEqual(identity["partitioned_attribute_dimensions"], 2)
            self.assertEqual(identity["expected_total_cells"], 4)
            self.assertEqual(identity["actual_total_cells"], 4)
            self.assertEqual(identity["benchmark_frozen_commit"], "c" * 40)

            stale = json.loads(json.dumps(rows))
            for row in stale:
                row["git_commit"] = "b" * 40
            path.write_text(
                "".join(json.dumps(row) + "\n" for row in stale), encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "raw identity"):
                self.runner._validate_sensitivity_raw(path, (2, 32, 2025), "c" * 40)

    def test_diagnostic_repair_lineage_authenticates_adopted_child_and_promotion(self):
        fixed_commit = "d" * 40
        manifest = {
            "input_identity": {"frozen_commit": fixed_commit},
            "invocation_repair_lineage": {
                "failed_invocation_commit": self.runner.INVOCATION_FAILED_COMMIT,
                "fixed_invocation_commit": self.runner.DIAGNOSTIC_FAILED_COMMIT,
                "promotion_canonical_unchanged": True,
            },
            "diagnostic_repair_lineage": {
                "failed_diagnostic_commit": self.runner.DIAGNOSTIC_FAILED_COMMIT,
                "fixed_diagnostic_commit": fixed_commit,
                "promotion_canonical_unchanged": True,
                "adopted_sensitivity_coordinates": [[2, 32, 2025]],
            },
        }
        promotion_config = {
            "frozen_commit": self.runner.INVOCATION_FAILED_COMMIT,
            "benchmark_frozen_commit": self.runner.FAILED_RUNNER_COMMIT,
            "adopted_without_benchmark_rerun": True,
        }
        self.assertTrue(
            self.runner._promotion_config_matches_lineage(promotion_config, manifest)
        )
        child_config = {
            "experiment": "sensitivity",
            "coordinate": {
                "segments_per_attr": 2, "min_cell_size": 32, "seed": 2025,
            },
            "frozen_commit": fixed_commit,
            "benchmark_frozen_commit": self.runner.DIAGNOSTIC_FAILED_COMMIT,
            "adopted_without_benchmark_rerun": True,
            "diagnostic_fixed_commit": fixed_commit,
        }
        self.assertEqual(
            self.runner._sensitivity_benchmark_commit(
                child_config, manifest, (2, 32, 2025)
            ),
            self.runner.DIAGNOSTIC_FAILED_COMMIT,
        )
        stale_manifest = json.loads(json.dumps(manifest))
        stale_manifest["diagnostic_repair_lineage"]["fixed_diagnostic_commit"] = "e" * 40
        with self.assertRaisesRegex(ValueError, "configuration lineage"):
            self.runner._sensitivity_benchmark_commit(
                child_config, stale_manifest, (2, 32, 2025)
            )

    def test_attempt_numbering_preserves_prior_attempts(self):
        with tempfile.TemporaryDirectory() as temporary:
            parent = Path(temporary)
            (parent / "attempt-0001").mkdir()
            path, number = self.runner._next_attempt(parent)
            self.assertEqual(number, 2)
            self.assertEqual(path.name, "attempt-0002")
            self.assertTrue((parent / "attempt-0001").is_dir())

    def test_result_root_is_exact_and_disjoint_from_protected_inputs(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            repo = root / "repo"
            designated = repo / "results/phase8-step4-reviewer-experiments-001"
            shared, step2, scale = root / "shared", root / "step2", root / "scale"
            for path in (repo, shared, step2, scale):
                path.mkdir(parents=True)
            args = argparse.Namespace(
                repo=repo, result_root=designated, shared_workload_root=shared,
                step2_root=step2, scale_root=scale,
            )
            # Path-only checks are embedded at the beginning of validate_inputs;
            # mismatched designated roots must fail before loading any module.
            args.result_root = repo / "results/other"
            with self.assertRaisesRegex(ValueError, "designated root"):
                self.runner.validate_inputs(args)

    def test_atomic_child_seal_refuses_overwrite_and_authenticates_payload(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "payload"
            source.mkdir()
            (source / "evidence.txt").write_text("evidence\n", encoding="utf-8")
            destination = root / "child"
            self.runner._copy_payload_and_seal(source, destination, {"coordinate": "test"})
            catalog = self.runner._load_json(destination / "checksums.json")
            self.runner.validate_checksum_tree(destination, catalog)
            self.assertEqual(
                self.runner._load_json(destination / "completion_status.json")["completion_status"],
                "SUCCESS",
            )
            with self.assertRaisesRegex(ValueError, "exists"):
                self.runner._copy_payload_and_seal(source, destination, {})

    def test_three_seed_summary_uses_inclusive_quartiles(self):
        rows = []
        for segments in (2, 4, 8):
            for minimum in (32, 64, 128):
                for index, seed in enumerate((2025, 2026, 2027), 1):
                    row = {
                        "SegmentsPerAttr": segments, "MinCellSize": minimum,
                        "Seed": seed, "Status": "SUCCESS", "EvidencePath": "evidence",
                    }
                    row.update({metric: float(index) for metric in self.aggregator.METRICS})
                    rows.append(row)
        _, summary = self.aggregator.summarize_results(rows)
        default = next(row for row in summary
                       if row["SegmentsPerAttr"] == 4 and row["MinCellSize"] == 64)
        self.assertEqual(default["QPSMedian"], 2.0)
        self.assertEqual(default["QPSQ1"], 1.5)
        self.assertEqual(default["QPSQ3"], 2.5)
        self.assertEqual(default["SuccessCount"], 3)

    def test_promotion_summary_requires_exact_63_to_64_transition(self):
        fields = (
            "Repetition", "EventIndex", "CellSizeBefore", "CellSizeAfter",
            "RepresentationBefore", "RepresentationAfter", "PromotionEvent",
            "InsertionLatencyNs",
        )
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            path = root / "child_runs/promotion/promotion_microbench.csv"
            path.parent.mkdir(parents=True)
            with path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
                for repetition in range(1, 31):
                    for before in range(60, 72):
                        writer.writerow({
                            "Repetition": repetition, "EventIndex": before - 59,
                            "CellSizeBefore": before, "CellSizeAfter": before + 1,
                            "RepresentationBefore": "exact_list" if before < 64 else "dsg",
                            "RepresentationAfter": "exact_list" if before + 1 < 64 else "dsg",
                            "PromotionEvent": str(before == 63).lower(),
                            "InsertionLatencyNs": 1000 if before != 63 else 5000,
                        })
            summary = self.aggregator.summarize_promotion(root)
            self.assertEqual(summary["TimedRepetitions"], 30)
            self.assertEqual(summary["PromotionThreshold"], "63_to_64")
            self.assertEqual(
                summary["PromotionToWithinRepeatNormalExactListMedianRatioMedian"], 5.0
            )

    def test_heatmap_requires_exact_grid_and_marks_default(self):
        rows = [{
            "SegmentsPerAttr": s, "MinCellSize": m, "QPSMedian": s * m,
        } for s in (2, 4, 8) for m in (32, 64, 128)]
        svg = self.plotter.heatmap(rows, "QPSMedian", "QPS", "")
        self.assertIn("outlined cell = frozen default", svg)
        with self.assertRaisesRegex(ValueError, "nine"):
            self.plotter.heatmap(rows[:-1], "QPSMedian", "QPS", "")

    def test_apps_expose_only_backward_compatible_optional_controls(self):
        method = subprocess.run(
            [str(self.args.method_app), "--help"], text=True, capture_output=True, check=False
        )
        promotion = subprocess.run(
            [str(self.args.promotion_app), "--help"], text=True, capture_output=True, check=False
        )
        self.assertEqual(method.returncode, 0, method.stderr)
        self.assertIn("-range_ratio_filter", method.stdout + method.stderr)
        self.assertIn("-fixed_only", method.stdout + method.stderr)
        self.assertEqual(promotion.returncode, 0, promotion.stderr)
        self.assertIn("--timed-repetitions", promotion.stdout)
        self.assertIn("--min-cell-size", promotion.stdout)

    def test_status_command_is_read_only_and_completion_sensitive(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            matrix = {key: row for key, row in zip(
                self.runner.COORDINATES, self.runner._initial_status_rows()
            )}
            self.runner._write_status(root, matrix)
            self.assertEqual(self.runner.status(root, require_complete=False), 0)
            self.assertEqual(self.runner.status(root, require_complete=True), 1)

    def test_monitor_adapter_has_one_exit_semantics_for_each_terminal_state(self):
        cases = (
            ("SUCCESS", 0, 0),
            ("RESOURCE_LIMIT_RSS", 0, -15),
            ("RESOURCE_INVALID_SWAP", 3, -15),
            ("FAILED_UNEXPECTED", 2, 17),
        )
        for status, monitor_exit, child_exit in cases:
            with self.subTest(status=status):
                report = {
                    "primary_status": status, "child_exit_status": child_exit,
                    "events": [], "secondary_evidence": [],
                }
                adapted = self.runner.finalize_monitor_report(
                    report, monitor_exit, {"experiment": "test"}, ["monitor", "child"]
                )
                self.assertEqual(adapted["monitor_exit_code"], monitor_exit)
                self.assertEqual(adapted["primary_status"], status)
                with self.assertRaisesRegex(ValueError, "process/report exit semantics"):
                    self.runner.finalize_monitor_report(
                        report, (monitor_exit + 1) % 4,
                        {"experiment": "test"}, ["monitor", "child"],
                    )

    def test_historical_success_exit_inference_is_fail_closed(self):
        report = {
            "primary_status": "SUCCESS", "chronological_primary_status": "SUCCESS",
            "child_exit_status": 0, "required_outputs_landed": True,
            "process_group_exited": True, "descendants_exited": True,
            "vmstat_stopped": True, "monitor_helpers_stopped": True,
            "recovery_gate_passed": True, "recovery_safe_sample_count": 2,
            "cleanup_errors": [], "unexpected_reasons": [], "events": [],
            "signals": [], "secondary_evidence": [],
            "swap_evidence": {
                "process_tree": {"maximum_vm_swap_bytes": 0, "last_vm_swap_bytes": 0},
                "global_vmstat": {"pswpin_delta_pages": 0, "pswpout_delta_pages": 0},
            },
        }
        self.assertEqual(self.runner.infer_historical_success_monitor_exit(report), 0)
        for field, value in (
            ("child_exit_status", 1), ("required_outputs_landed", False),
            ("recovery_gate_passed", False), ("events", [{"kind": "child_crash"}]),
        ):
            broken = json.loads(json.dumps(report))
            broken[field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.runner.infer_historical_success_monitor_exit(broken)
        swapped = json.loads(json.dumps(report))
        swapped["swap_evidence"]["process_tree"]["maximum_vm_swap_bytes"] = 4096
        with self.assertRaises(ValueError):
            self.runner.infer_historical_success_monitor_exit(swapped)

    def test_historical_promotion_reuse_requires_exact_complete_grid(self):
        fields = (
            "Repetition", "EventIndex", "Label", "CellId", "CellSizeBefore",
            "CellSizeAfter", "RepresentationBefore", "RepresentationAfter",
            "PromotionEvent", "InsertionLatencyNs", "MinCellSize",
            "SegmentsPerAttr", "DsgK", "DsgEfConstruction", "DsgEfMax",
            "DsgAlpha", "TargetCellInitialSize",
        )
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "promotion.csv"
            def write(repetitions):
                with path.open("w", newline="", encoding="utf-8") as handle:
                    writer = csv.DictWriter(handle, fieldnames=fields)
                    writer.writeheader()
                    for repetition in repetitions:
                        for event, before in enumerate(range(60, 72), 1):
                            writer.writerow({
                                "Repetition": repetition, "EventIndex": event,
                                "Label": 1000 + event, "CellId": 9,
                                "CellSizeBefore": before, "CellSizeAfter": before + 1,
                                "RepresentationBefore": "exact_list" if before < 64 else "dsg",
                                "RepresentationAfter": "exact_list" if before + 1 < 64 else "dsg",
                                "PromotionEvent": str(before == 63).lower(),
                                "InsertionLatencyNs": 5000 if before == 63 else 100,
                                "MinCellSize": 64, "SegmentsPerAttr": 4, "DsgK": 16,
                                "DsgEfConstruction": 200, "DsgEfMax": 500,
                                "DsgAlpha": "1.20000005", "TargetCellInitialSize": 60,
                            })
            write(range(1, 51))
            identity = self.runner.validate_promotion_microbench(path)
            self.assertEqual(identity["timed_repetitions"], 50)
            self.assertEqual(identity["row_count"], 600)
            self.assertEqual(identity["promotion_count"], 50)
            write(range(1, 50))
            with self.assertRaisesRegex(ValueError, "600 rows"):
                self.runner.validate_promotion_microbench(path)

    def test_repair_lineage_allows_only_runner_and_test_hash_changes(self):
        old = {
            "frozen_commit": "a" * 40, "paths": {"shared": "/shared"},
            "scale_identity": {"sha": "scale"},
            "shared_workload_identity": {"sha": "shared"},
            "step2_identity": {"sha": "step2"},
            "reuse_audit": {"pass_count": 10},
            "implementation_catalog": {
                "scripts/multi_attr/experiments/run_phase8_step4_reviewer_experiments.py": "old-runner",
                "tests/multi_attr/test_phase8_step4_reviewer_experiments.py": "old-test",
                "binary:promotion_executable": "same-binary",
            },
        }
        current = json.loads(json.dumps(old))
        current["frozen_commit"] = "b" * 40
        current["implementation_catalog"][
            "scripts/multi_attr/experiments/run_phase8_step4_reviewer_experiments.py"
        ] = "new-runner"
        current["implementation_catalog"][
            "tests/multi_attr/test_phase8_step4_reviewer_experiments.py"
        ] = "new-test"
        changes = self.runner.validate_repair_lineage_identity(old, current, "a" * 40)
        self.assertEqual(set(changes), {
            "scripts/multi_attr/experiments/run_phase8_step4_reviewer_experiments.py",
            "tests/multi_attr/test_phase8_step4_reviewer_experiments.py",
        })
        broken = json.loads(json.dumps(current))
        broken["implementation_catalog"]["binary:promotion_executable"] = "changed"
        with self.assertRaisesRegex(ValueError, "disallowed implementation change"):
            self.runner.validate_repair_lineage_identity(old, broken, "a" * 40)

    def test_historical_zero_max_batches_failure_is_history_only(self):
        with tempfile.TemporaryDirectory() as temporary:
            attempt = Path(temporary)
            (attempt / "payload/raw").mkdir(parents=True)
            (attempt / "launch.json").write_text(json.dumps({
                "command": ["method", "-max_batches", "0"],
                "monitor": ["monitor", "method", "-max_batches", "0"],
            }), encoding="utf-8")
            report = {
                "primary_status": "FAILED_UNEXPECTED",
                "chronological_primary_status": "FAILED_UNEXPECTED",
                "monitor_exit_code": 2, "child_exit_status": 1,
                "required_outputs_landed": False, "process_group_exited": True,
                "descendants_exited": True, "recovery_gate_passed": True,
                "signals": [], "cleanup_errors": [],
                "events": [{"kind": "child_crash"}],
                "maximum_process_tree_rss_bytes": 262144,
                "swap_evidence": {
                    "process_tree": {
                        "maximum_vm_swap_bytes": 0, "last_vm_swap_bytes": 0,
                    },
                    "global_vmstat": {
                        "pswpin_delta_pages": 0, "pswpout_delta_pages": 0,
                    },
                },
            }
            (attempt / "monitor_report.json").write_text(
                json.dumps(report), encoding="utf-8"
            )
            identity = self.runner.validate_historical_max_batches_failure(attempt)
            self.assertEqual(identity["actual_max_batches_argument"], "0")
            self.assertFalse(identity["benchmark_body_executed"])
            (attempt / "payload/raw/checkpoint_metrics.jsonl").write_text(
                "partial\n", encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "result evidence"):
                self.runner.validate_historical_max_batches_failure(attempt)

    def test_promotion_config_is_reused_only_by_authenticated_invocation_lineage(self):
        config = {
            "frozen_commit": self.runner.INVOCATION_FAILED_COMMIT,
            "benchmark_frozen_commit": self.runner.FAILED_RUNNER_COMMIT,
            "adopted_without_benchmark_rerun": True,
        }
        manifest = {
            "input_identity": {"frozen_commit": "c" * 40},
            "invocation_repair_lineage": {
                "failed_invocation_commit": self.runner.INVOCATION_FAILED_COMMIT,
                "fixed_invocation_commit": "c" * 40,
                "promotion_canonical_unchanged": True,
            },
        }
        self.assertTrue(self.runner._promotion_config_matches_lineage(config, manifest))
        manifest["invocation_repair_lineage"]["promotion_canonical_unchanged"] = False
        self.assertFalse(self.runner._promotion_config_matches_lineage(config, manifest))


if __name__ == "__main__":
    unittest.main(argv=[__file__])
