#!/usr/bin/env python3

import argparse
import csv
import hashlib
import importlib.util
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock


METHODS = ("Cell-DSG", "HNSW-PF", "Primary-DSG", "WinFilter-P1")
SEEDS = (2025, 2026, 2027, 2028, 2029)
RATIOS = ("0.01", "0.08", "0.64")
def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def step2_row(method, seed, ratio, qps=100.0, recall=0.99):
    return {
        "Distribution": "Uniform",
        "Theta": "",
        "RepeatSeed": seed,
        "Method": method,
        "RangeRatio": ratio,
        "FixedBudgetSearchEf": 200,
        "FixedBudgetCandidatePoolSize": 100,
        "FixedBudgetRecall": 0.9,
        "FixedBudgetQPS": qps * 2,
        "RecallMatchedSearchEf": 400,
        "RecallMatchedCandidatePoolSize": 200,
        "ValidationTargetReached": True,
        "ValidationRecall": 0.99,
        "RecallMatchedQPS": qps,
        "TestAchievedRecall": recall,
        "TestRecallQualified": recall >= 0.985,
        "PeakRSSBytes": 1000,
        "WallTimeSeconds": 2,
        "MaintenanceTimeMs": 500,
        "IndexSizeBytes": 250,
        "AverageTouchedCells": 3 if method == "Cell-DSG" else "",
        "FrozenExperimentCommit": "a" * 40,
        "AttrsSha256": "b" * 64,
        "GroundTruthSha256": "c" * 64,
    }


def normalized_success_rows(module, method, qps_values, recalls, scale=100_000,
                            ratio="0.01"):
    rows = []
    for seed, qps, recall in zip(SEEDS, qps_values, recalls):
        row = step2_row(method, seed, ratio, qps, recall)
        row.update({
            "Scale": scale,
            "ScaleSlug": "100k" if scale == 100_000 else "250k",
            "Seed": seed,
            "Status": "SUCCESS",
            "Attempted": False,
            "ResultSource": "phase8_step2_uniform_reuse",
            "EvidencePath": "canonical/per_run_results.csv",
        })
        row.pop("Distribution")
        row.pop("Theta")
        row.pop("RepeatSeed")
        rows.append(module.normalize_row(row))
    return rows


class Phase8ScalabilityAnalysisTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.aggregate = load_module("phase8_scalability_aggregate", ARGS.aggregator)
        cls.plot = load_module("phase8_scalability_plot", ARGS.plotter)
        cls.note = load_module("phase8_scalability_note", ARGS.note_builder)
        cls.runner = load_module("phase8_scalability_runner_for_analysis", ARGS.runner)
        cls.runner_fixtures = load_module(
            "phase8_scalability_runner_fixtures",
            str(Path(ARGS.source_root) / "tests/multi_attr/test_phase8_scalability_runner.py"),
        )

    def production_reuse_audit(self, base, step2, commit):
        scale_root = Path(base) / "default-reuse-scales"
        shared_root = Path(base) / "default-reuse-shared"
        identity = self.runner_fixtures.write_scale_and_shared_fixture(
            self.runner, scale_root, shared_root
        )
        catalog_sha = self.runner_fixtures.write_step2_fixture(
            step2, commit, identity
        )
        with mock.patch.object(self.runner, "git_output", return_value=""):
            checks = self.runner._default_reuse_checks(
                step2, scale_root, shared_root, Path(ARGS.source_root),
                commit, catalog_sha, git_tool={"executable": "fixture-git"},
            )
        audit = self.runner.audit_100k_reuse(checks)
        self.assertEqual(audit["pass_count"], 10)
        self.assertTrue(audit["reuse_allowed"])
        return catalog_sha, audit

    def test_step2_import_requires_passed_ten_check_audit_and_preserves_rows(self):
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            root = base / "step2"
            commit = "a" * 40
            catalog_sha, audit = self.production_reuse_audit(
                base, root, commit
            )
            authenticated = self.runner.authenticate_step2_uniform(
                root, catalog_sha, commit
            )
            core_paths = set(authenticated["canonical_source_paths"].values())
            self.assertTrue(core_paths.issubset(audit["canonical_source_paths"]))
            self.assertGreater(len(audit["canonical_source_paths"]), len(core_paths))
            rows = self.aggregate.import_step2_uniform_rows(
                root, audit, expected_catalog_sha256=catalog_sha,
                expected_commit=commit, runner_path=Path(ARGS.runner),
            )
            self.assertEqual(len(rows), 60)
            self.assertEqual({row["Method"] for row in rows}, set(METHODS))
            self.assertEqual({row["Seed"] for row in rows}, set(SEEDS))
            self.assertEqual({row["RangeRatio"] for row in rows}, set(RATIOS))
            self.assertTrue(all(row["Scale"] == 100_000 for row in rows))
            self.assertTrue(all(row["Attempted"] is False for row in rows))
            self.assertTrue(all(
                row["ResultSource"] == "phase8_step2_uniform_reuse" for row in rows
            ))
            bad = json.loads(json.dumps(audit))
            bad["checks"][9]["status"] = "FAIL"
            with self.assertRaisesRegex(ValueError, "10/10"):
                self.aggregate.import_step2_uniform_rows(
                    root, bad, expected_catalog_sha256=catalog_sha,
                    expected_commit=commit, runner_path=Path(ARGS.runner),
                )
            wrong_identity = json.loads(json.dumps(audit))
            wrong_identity["checks"][0]["canonical_source_paths"] = []
            with self.assertRaisesRegex(ValueError, "item source path identity"):
                self.aggregate.import_step2_uniform_rows(
                    root, wrong_identity, expected_catalog_sha256=catalog_sha,
                    expected_commit=commit, runner_path=Path(ARGS.runner),
                )
            outside = base / "outside-evidence.json"
            outside.write_text("{}\n", encoding="utf-8")
            outside_audit = json.loads(json.dumps(audit))
            outside_audit["canonical_source_paths"].append(str(outside.resolve()))
            outside_audit["canonical_source_paths"].sort()
            for item in outside_audit["checks"]:
                item["canonical_source_paths"].append(str(outside.resolve()))
                item["canonical_source_paths"].sort()
            with self.assertRaisesRegex(ValueError, "outside.*Step 2 root"):
                self.aggregate.import_step2_uniform_rows(
                    root, outside_audit, expected_catalog_sha256=catalog_sha,
                    expected_commit=commit, runner_path=Path(ARGS.runner),
                )
            missing_extra = root / "missing-extra.json"
            missing_audit = json.loads(json.dumps(audit))
            missing_audit["canonical_source_paths"].append(str(missing_extra.resolve()))
            missing_audit["canonical_source_paths"].sort()
            for item in missing_audit["checks"]:
                item["canonical_source_paths"].append(str(missing_extra.resolve()))
                item["canonical_source_paths"].sort()
            with self.assertRaisesRegex(ValueError, "unlisted|missing"):
                self.aggregate.import_step2_uniform_rows(
                    root, missing_audit, expected_catalog_sha256=catalog_sha,
                    expected_commit=commit, runner_path=Path(ARGS.runner),
                )
            extra = next(
                Path(value) for value in audit["canonical_source_paths"]
                if Path(value).name == "run_config.json"
            )
            extra_payload = extra.read_bytes()
            extra.write_bytes(extra_payload + b" ")
            with self.assertRaisesRegex(ValueError, "checksum|catalog"):
                self.aggregate.import_step2_uniform_rows(
                    root, audit, expected_catalog_sha256=catalog_sha,
                    expected_commit=commit, runner_path=Path(ARGS.runner),
                )
            extra.write_bytes(extra_payload)
            with (root / "per_run_results.csv").open("a", encoding="utf-8") as output:
                output.write("tampered\n")
            with self.assertRaisesRegex(ValueError, "checksum|catalog"):
                self.aggregate.import_step2_uniform_rows(
                    root, audit, expected_catalog_sha256=catalog_sha,
                    expected_commit=commit, runner_path=Path(ARGS.runner),
                )

    def test_resource_status_requires_valid_limiter_monitor_and_inherited_link(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            cap = 23_216_471_654
            evidence = root / "attempts/250k/winfilter-p1/seed_2025/monitor_report.json"
            report = self.runner_fixtures.realistic_monitor("RESOURCE_LIMIT_RSS", cap)
            report["orchestrator_coordinate"] = {
                "method": "winfilter-p1", "scale": 250_000,
                "scale_slug": "250k", "seed": 2025,
            }
            self.runner_fixtures.write_json(evidence, report)
            rows = [{
                "Scale": 250_000, "ScaleSlug": "250k", "Method": "winfilter-p1",
                "Seed": seed,
                "Status": "RESOURCE_LIMIT_RSS" if seed == 2025
                          else "NOT_ATTEMPTED_AFTER_RESOURCE_LIMIT",
                "Attempted": seed == 2025,
                "ResultSource": "child_run" if seed == 2025 else "resource_cutoff",
                "BlockedBy": "" if seed == 2025
                             else "winfilter-p1/250k/seed2025",
                "EvidencePath": str(evidence.resolve()),
            } for seed in SEEDS]
            validated = self.aggregate.validate_resource_status_rows(
                root, rows, cap, Path(ARGS.runner)
            )
            self.assertEqual(validated[("winfilter-p1", 250_000, 2025)][
                "maximum_process_tree_rss_bytes"
            ], cap + 1)
            missing = [dict(row) for row in rows]
            missing[0]["EvidencePath"] = str(root / "missing.json")
            with self.assertRaisesRegex(ValueError, "evidence"):
                self.aggregate.validate_resource_status_rows(
                    root, missing, cap, Path(ARGS.runner)
                )
            malformed = root / "malformed.json"
            malformed.write_text("{}\n", encoding="utf-8")
            malformed_rows = [dict(row) for row in rows]
            for row in malformed_rows:
                row["EvidencePath"] = str(malformed)
            with self.assertRaisesRegex(ValueError, "monitor"):
                self.aggregate.validate_resource_status_rows(
                    root, malformed_rows, cap, Path(ARGS.runner)
                )
            broken_link = [dict(row) for row in rows]
            broken_link[1]["BlockedBy"] = "primary/250k/seed2025"
            with self.assertRaisesRegex(ValueError, "blocker"):
                self.aggregate.validate_resource_status_rows(
                    root, broken_link, cap, Path(ARGS.runner)
                )
            second_evidence = root / "attempts/250k/winfilter-p1/seed_2026/monitor.json"
            second_report = self.runner_fixtures.realistic_monitor(
                "RESOURCE_LIMIT_RSS", cap
            )
            second_report["orchestrator_coordinate"] = {
                "method": "winfilter-p1", "scale": 250_000,
                "scale_slug": "250k", "seed": 2026,
            }
            self.runner_fixtures.write_json(second_evidence, second_report)
            multiple = [dict(row) for row in rows]
            multiple[1].update({
                "Status": "RESOURCE_LIMIT_RSS", "Attempted": True,
                "ResultSource": "child_run", "BlockedBy": "",
                "EvidencePath": str(second_evidence.resolve()),
            })
            with self.assertRaisesRegex(ValueError, "multiple.*limiter"):
                self.aggregate.validate_resource_status_rows(
                    root, multiple, cap, Path(ARGS.runner)
                )
            future_evidence = root / "attempts/250k/winfilter-p1/seed_2027/monitor.json"
            future_report = self.runner_fixtures.realistic_monitor(
                "RESOURCE_LIMIT_RSS", cap
            )
            future_report["orchestrator_coordinate"] = {
                "method": "winfilter-p1", "scale": 250_000,
                "scale_slug": "250k", "seed": 2027,
            }
            self.runner_fixtures.write_json(future_evidence, future_report)
            future = [
                {
                    "Scale": 250_000, "ScaleSlug": "250k",
                    "Method": "winfilter-p1", "Seed": 2027,
                    "Status": "RESOURCE_LIMIT_RSS", "Attempted": True,
                    "ResultSource": "child_run", "BlockedBy": "",
                    "EvidencePath": str(future_evidence.resolve()),
                },
                {
                    "Scale": 250_000, "ScaleSlug": "250k",
                    "Method": "winfilter-p1", "Seed": 2025,
                    "Status": "NOT_ATTEMPTED_AFTER_RESOURCE_LIMIT",
                    "Attempted": False, "ResultSource": "resource_cutoff",
                    "BlockedBy": "winfilter-p1/250k/seed2027",
                    "EvidencePath": str(future_evidence.resolve()),
                },
            ]
            with self.assertRaisesRegex(ValueError, "causally after"):
                self.aggregate.validate_resource_status_rows(
                    root, future, cap, Path(ARGS.runner)
                )
            larger_evidence = root / "attempts/500k/winfilter-p1/seed_2025/monitor.json"
            larger_report = self.runner_fixtures.realistic_monitor(
                "RESOURCE_LIMIT_RSS", cap
            )
            larger_report["orchestrator_coordinate"] = {
                "method": "winfilter-p1", "scale": 500_000,
                "scale_slug": "500k", "seed": 2025,
            }
            self.runner_fixtures.write_json(larger_evidence, larger_report)
            smaller_cutoff = [
                {
                    "Scale": 500_000, "ScaleSlug": "500k",
                    "Method": "winfilter-p1", "Seed": 2025,
                    "Status": "RESOURCE_LIMIT_RSS", "Attempted": True,
                    "ResultSource": "child_run", "BlockedBy": "",
                    "EvidencePath": str(larger_evidence.resolve()),
                },
                {
                    "Scale": 250_000, "ScaleSlug": "250k",
                    "Method": "winfilter-p1", "Seed": 2029,
                    "Status": "NOT_ATTEMPTED_AFTER_RESOURCE_LIMIT",
                    "Attempted": False, "ResultSource": "resource_cutoff",
                    "BlockedBy": "winfilter-p1/500k/seed2025",
                    "EvidencePath": str(larger_evidence.resolve()),
                },
            ]
            with self.assertRaisesRegex(ValueError, "causally after"):
                self.aggregate.validate_resource_status_rows(
                    root, smaller_cutoff, cap, Path(ARGS.runner)
                )

    def test_stable_qualification_is_five_of_five_and_quartiles_are_inclusive(self):
        rows = normalized_success_rows(
            self.aggregate, "Cell-DSG", [10, 20, 30, 40, 50],
            [0.99, 0.99, 0.99, 0.99, 0.984],
        )
        qualification = self.aggregate.qualification(rows)
        self.assertEqual(qualification["StableQualified"], "false")
        self.assertEqual(qualification["QualifiedSeedCount"], 4)
        summary = self.aggregate.aggregate(rows)[0]
        self.assertEqual(summary["RecallMatchedQPSQ1"], 20)
        self.assertEqual(summary["RecallMatchedQPSMedian"], 30)
        self.assertEqual(summary["RecallMatchedQPSQ3"], 40)
        self.assertEqual(summary["RecallMatchedQPSIQR"], 20)
        self.assertAlmostEqual(summary["PeakRSSBytesPerObjectMedian"], 0.01)
        self.assertAlmostEqual(summary["IndexSizeBytesPerObjectMedian"], 0.0025)
        self.assertAlmostEqual(
            summary["CumulativeMaintenanceTimeMsPerObjectMedian"], 0.005
        )

    def test_incomplete_success_group_is_rejected_and_resource_group_is_na(self):
        incomplete = normalized_success_rows(
            self.aggregate, "Cell-DSG", [10] * 5, [0.99] * 5,
        )[:-1]
        with self.assertRaisesRegex(ValueError, "five distinct seeds"):
            self.aggregate.aggregate(incomplete)
        resource = []
        for seed in SEEDS:
            resource.append(self.aggregate.resource_row(
                scale=250_000, method="WinFilter-P1", seed=seed,
                ratio="0.01",
                status=("RESOURCE_LIMIT_RSS" if seed == 2025
                        else "NOT_ATTEMPTED_AFTER_RESOURCE_LIMIT"),
                attempted=seed == 2025, evidence_path="monitor.json",
                blocked_by="winfilter-p1/250k/seed2025",
            ))
        summary = self.aggregate.aggregate(resource)[0]
        self.assertEqual(summary["Status"], "RESOURCE_LIMIT_RSS")
        for field in self.aggregate.PERFORMANCE_SUMMARY_FIELDS:
            self.assertEqual(summary[field], "NA", field)
        self.assertEqual(summary["QualifiedSeedCount"], 0)
        self.assertEqual(summary["StableQualified"], "false")
        unexpected = dict(resource[0], Status="FAILED_UNEXPECTED")
        with self.assertRaisesRegex(ValueError, "unexpected"):
            self.aggregate.aggregate([unexpected] + resource[1:])

    def test_cell_speedup_uses_fastest_stable_qualified_non_cell_only(self):
        rows = []
        rows += normalized_success_rows(
            self.aggregate, "Cell-DSG", [100] * 5, [0.99] * 5)
        rows += normalized_success_rows(
            self.aggregate, "HNSW-PF", [500] * 5,
            [0.99, 0.99, 0.99, 0.99, 0.984])
        rows += normalized_success_rows(
            self.aggregate, "Primary-DSG", [80] * 5, [0.99] * 5)
        rows += normalized_success_rows(
            self.aggregate, "WinFilter-P1", [70] * 5, [0.99] * 5)
        summaries = self.aggregate.aggregate(rows)
        cell = next(row for row in summaries if row["Method"] == "Cell-DSG")
        self.assertEqual(cell["StrongestQualifiedBaseline"], "Primary-DSG")
        self.assertEqual(cell["StrongestQualifiedBaselineQPSMedian"], 80)
        self.assertEqual(cell["CellSpeedupVsStrongestQualifiedBaseline"], 1.25)

    def test_plots_break_resource_series_mark_rl_and_draw_exact_rss_cap(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            base = {
                "RangeRatio": "0.01", "RecallMatchedQPSMedian": 100,
                "PeakRSSBytesMedian": 1000, "IndexSizeBytesMedian": 500,
                "CumulativeMaintenanceTimeMsMedian": 20,
            }
            rows = []
            for method in METHODS:
                for scale, slug in ((100_000, "100k"), (250_000, "250k"),
                                    (500_000, "500k"), (1_000_000, "1m")):
                    for ratio in RATIOS:
                        row = dict(base, Scale=scale, ScaleSlug=slug, Method=method,
                                   RangeRatio=ratio, Status="SUCCESS")
                        if method == "WinFilter-P1" and scale >= 250_000:
                            row.update(Status="RESOURCE_LIMIT_RSS",
                                       RecallMatchedQPSMedian="NA",
                                       PeakRSSBytesMedian="NA",
                                       IndexSizeBytesMedian="NA",
                                       CumulativeMaintenanceTimeMsMedian="NA")
                        rows.append(row)
            write_csv(root / "scalability_summary.csv", rows)
            self.plot.generate_svgs(root, 23_216_471_654)
            qps = (root / "plots/diagnostic_scalability_qps.svg").read_text(
                encoding="utf-8"
            )
            rss = (root / "plots/diagnostic_scalability_rss.svg").read_text(
                encoding="utf-8"
            )
            self.assertIn(">RL<", qps)
            self.assertIn('data-status="RESOURCE_LIMIT_RSS"', qps)
            self.assertNotIn('data-substituted-zero="true"', qps)
            self.assertIn("23216471654", rss)
            self.assertIn("Frozen RSS cap", rss)
            write_csv(root / "scalability_summary.csv", rows[:-1])
            with self.assertRaisesRegex(ValueError, "48"):
                self.plot.generate_svgs(root, 23_216_471_654)

    def test_publish_outputs_are_complete_and_cataloged(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            frozen_manifest = b'{"frozen_identity":"unchanged"}\n'
            (root / "manifest.json").write_bytes(frozen_manifest)
            rows = []
            for method in METHODS:
                rows += normalized_success_rows(
                    self.aggregate, method, [100] * 5, [0.99] * 5
                )
            self.aggregate.publish_results(root, rows, 23_216_471_654)
            self.assertEqual((root / "manifest.json").read_bytes(), frozen_manifest)
            required = {
                "per_run_results.csv", "recall_matched_results.csv",
                "fixed_budget_results.csv", "qualification_summary.csv",
                "resource_summary.csv", "scalability_summary.csv",
                "analysis_audit.json", "manifest.json", "README.md",
                "checksums.json",
            }
            self.assertTrue(required.issubset({path.name for path in root.iterdir()}))
            catalog = json.loads((root / "checksums.json").read_text(encoding="utf-8"))
            for name in required - {"checksums.json"}:
                self.assertIn(name, catalog)
                expected = hashlib.sha256((root / name).read_bytes()).hexdigest()
                value = catalog[name]
                digest = value["sha256"] if isinstance(value, dict) else value
                self.assertEqual(digest, expected)

    def test_external_scale_and_workload_audits_are_materialized_byte_identically(self):
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            result = base / "result"
            scale_root = base / "scales"
            workload_root = base / "workload-preparation"
            (scale_root / "100k").mkdir(parents=True)
            (workload_root / "shared_workloads/100k").mkdir(parents=True)
            (scale_root / "100k/scale_manifest.json").write_text("{}\n")
            (workload_root / "shared_workloads/100k/workload_manifest.json").write_text(
                "{}\n"
            )
            sources = {
                scale_root / "dataset_scale_audit.json": b'{"status":"PASS"}\n',
                scale_root / "attribute_prefix_audit.json": b'{"status":"PASS"}\n',
                workload_root / "query_selectivity_summary.csv": b"scale,count\n100k,1\n",
                workload_root / "a0_fraction_summary.csv": b"scale,median\n100k,0.01\n",
                workload_root / "cell_occupancy_by_scale.csv": b"scale,total\n100k,64\n",
                workload_root / "groundtruth_manifest.json": b'{"format_version":1}\n',
            }
            for path, payload in sources.items():
                path.write_bytes(payload)
            result.mkdir()
            manifest = {
                "scale_and_shared_inputs": {"100k": {
                    "scale": {"manifest_path": str(
                        (scale_root / "100k/scale_manifest.json").resolve()
                    )},
                    "shared": {"path": str(
                        (workload_root / "shared_workloads/100k").resolve()
                    )},
                }}
            }
            (result / "manifest.json").write_text(json.dumps(manifest))
            before = {path: hashlib.sha256(path.read_bytes()).hexdigest()
                      for path in sources}
            audit = self.aggregate.materialize_analysis_inputs(result, manifest)
            self.assertEqual(set(audit), {path.name for path in sources})
            for source, digest in before.items():
                self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(), digest)
                self.assertEqual((result / source.name).read_bytes(), source.read_bytes())

    def test_production_main_collects_signed_child_and_validated_resource_tree(self):
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            result = base / "result"
            result.mkdir()
            step2 = base / "step2"
            step2_commit = "a" * 40
            step2_catalog, audit = self.production_reuse_audit(
                base, step2, step2_commit
            )
            self.runner_fixtures.write_json(
                result / "scale_100k_reuse_audit.json", audit
            )

            scale_root = base / "scales"
            workload_root = base / "workload-preparation"
            (scale_root / "100k").mkdir(parents=True)
            shared = workload_root / "shared_workloads/100k"
            shared.mkdir(parents=True)
            (scale_root / "100k/scale_manifest.json").write_text("{}\n")
            (shared / "workload_manifest.json").write_text("{}\n")
            for path, payload in {
                scale_root / "dataset_scale_audit.json": '{"status":"PASS"}\n',
                scale_root / "attribute_prefix_audit.json": '{"status":"PASS"}\n',
                workload_root / "query_selectivity_summary.csv": "scale,count\n100k,1\n",
                workload_root / "a0_fraction_summary.csv": "scale,median\n100k,0.01\n",
                workload_root / "cell_occupancy_by_scale.csv": "scale,total\n100k,64\n",
                workload_root / "groundtruth_manifest.json": '{"format_version":1}\n',
            }.items():
                path.write_text(payload, encoding="utf-8")

            cap = 23_216_471_654
            formal_commit = "d" * 40
            manifest = {
                "safe_child_rss_cap_bytes": cap,
                "config_values": {
                    "STEP2_FROZEN_COMMIT": step2_commit,
                    "STEP2_CHECKSUMS_SHA256": step2_catalog,
                },
                "scale_and_shared_inputs": {"100k": {
                    "scale": {"manifest_path": str(
                        (scale_root / "100k/scale_manifest.json").resolve()
                    )},
                    "shared": {"path": str(shared.resolve())},
                }},
            }
            self.runner_fixtures.write_json(result / "manifest.json", manifest)
            status_rows = []
            for method in ("cell", "hnsw", "primary", "winfilter-p1"):
                for seed in SEEDS:
                    status_rows.append({
                        "Scale": 100_000, "ScaleSlug": "100k", "Method": method,
                        "Seed": seed, "Status": "SUCCESS", "Attempted": False,
                        "ResultSource": "phase8_step2_uniform_reuse", "BlockedBy": "",
                        "EvidencePath": str((step2 / "per_run_results.csv").resolve()),
                    })

            for seed in SEEDS:
                monitor_path = result / f"attempts/250k/cell/seed_{seed}/monitor.json"
                expected = {
                    "frozen_commit": formal_commit, "method": "cell", "seed": seed,
                    "scale": 250_000, "shared_source": str(shared.resolve()),
                    "workload_manifest_sha256": "e" * 64,
                    "checksum_catalog_sha256": "f" * 64,
                    "groundtruth_sha256": "c" * 64, "rss_cap_bytes": cap,
                }
                child = result / f"child_runs/250k/cell/seed_{seed}"
                self.runner_fixtures.write_signed_child(
                    self.runner, child, expected, monitor_path
                )
                monitor = json.loads(monitor_path.read_text(encoding="utf-8"))
                monitor["orchestrator_coordinate"] = {
                    "method": "cell", "scale": 250_000,
                    "scale_slug": "250k", "seed": seed,
                }
                self.runner_fixtures.write_json(monitor_path, monitor)
                status_rows.append({
                    "Scale": 250_000, "ScaleSlug": "250k", "Method": "cell",
                    "Seed": seed, "Status": "SUCCESS", "Attempted": True,
                    "ResultSource": "child_run", "BlockedBy": "",
                    "EvidencePath": str(monitor_path.resolve()),
                })

            blockers = {
                "cell": (500_000, "500k"),
                "hnsw": (250_000, "250k"),
                "primary": (250_000, "250k"),
                "winfilter-p1": (250_000, "250k"),
            }
            for method, (block_scale, block_slug) in blockers.items():
                evidence = result / f"attempts/{block_slug}/{method}/seed_2025/monitor.json"
                report = self.runner_fixtures.realistic_monitor(
                    "RESOURCE_LIMIT_RSS", cap
                )
                report["orchestrator_coordinate"] = {
                    "method": method, "scale": block_scale,
                    "scale_slug": block_slug, "seed": 2025,
                }
                self.runner_fixtures.write_json(evidence, report)
                blocked_by = f"{method}/{block_slug}/seed2025"
                for scale, slug in ((250_000, "250k"), (500_000, "500k"),
                                    (1_000_000, "1m")):
                    if method == "cell" and scale == 250_000:
                        continue
                    if scale < block_scale:
                        continue
                    for seed in SEEDS:
                        limiter = scale == block_scale and seed == 2025
                        status_rows.append({
                            "Scale": scale, "ScaleSlug": slug, "Method": method,
                            "Seed": seed,
                            "Status": "RESOURCE_LIMIT_RSS" if limiter
                                      else "NOT_ATTEMPTED_AFTER_RESOURCE_LIMIT",
                            "Attempted": limiter,
                            "ResultSource": "child_run" if limiter else "resource_cutoff",
                            "BlockedBy": "" if limiter else blocked_by,
                            "EvidencePath": str(evidence.resolve()),
                        })
            write_csv(result / "run_status.csv", status_rows)
            write_csv(result / "pilot_scaling_status.csv", status_rows[:4])
            stale = result / "imports/100k_uniform_per_seed.csv"
            stale.parent.mkdir()
            stale.write_text("stale copied import must not be read\n", encoding="utf-8")

            converter = shutil.which("convert")
            imagemagick = False
            if converter:
                version = subprocess.run(
                    [converter, "-version"], capture_output=True, text=True,
                    check=False,
                )
                imagemagick = version.returncode == 0 and "ImageMagick" in version.stdout
            pipeline_note = base / "scalability_complexity_notes.md"
            if imagemagick:
                note_copy = base / "build_scalability_complexity_notes.py"
                shutil.copy2(ARGS.note_builder, note_copy)
                outcome = self.runner.run_scalability_analysis_pipeline(
                    result, step2, Path(ARGS.source_root),
                    Path(ARGS.aggregator), Path(ARGS.plotter), note_copy,
                )
                self.assertEqual(outcome, "RAN")
                self.assertEqual(
                    self.runner.run_scalability_analysis_pipeline(
                        result, step2, Path(ARGS.source_root),
                        Path(ARGS.aggregator), Path(ARGS.plotter), note_copy,
                    ),
                    "REUSED",
                )
            else:
                self.aggregate.run(
                    result, step2, result / "scale_100k_reuse_audit.json"
                )
            with (result / "per_run_results.csv").open(
                newline="", encoding="utf-8"
            ) as source:
                per_run = list(csv.DictReader(source))
            self.assertEqual(len(per_run), 240)
            with (result / "scalability_summary.csv").open(
                newline="", encoding="utf-8"
            ) as source:
                summary_rows = list(csv.DictReader(source))
            self.assertEqual(len(summary_rows), 48)
            imported = next(row for row in per_run if row["ScaleSlug"] == "100k")
            self.assertEqual(imported["ResultSource"], "phase8_step2_uniform_reuse")
            self.assertNotIn("stale", json.dumps(imported))
            analysis_audit = json.loads(
                (result / "analysis_audit.json").read_text(encoding="utf-8")
            )
            self.assertEqual(
                analysis_audit["input_artifacts"]["canonical_step2_catalog"]["sha256"],
                step2_catalog,
            )
            self.assertEqual(
                analysis_audit["input_artifacts"]["canonical_step2_per_run"]["source_path"],
                str((step2 / "per_run_results.csv").resolve()),
            )
            if imagemagick:
                self.assertTrue(pipeline_note.is_file())
                self.assertEqual(len(list((result / "plots").glob("*"))), 12)
                checksum_catalog = json.loads(
                    (result / "checksums.json").read_text(encoding="utf-8")
                )
                self.assertIn(
                    "child_runs/250k/cell/seed_2025/completion_status.json",
                    checksum_catalog,
                )
            else:
                self.plot.generate_svgs(result, cap)
                output_note = base / "measured-note.md"
                self.note.build_note(result, Path(ARGS.source_root), output_note)
                self.assertTrue(output_note.is_file())

    def test_note_cites_measured_fields_and_avoids_unproved_claims(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            write_csv(root / "scalability_summary.csv", [{
                "Scale": 100_000, "ScaleSlug": "100k", "Method": "Cell-DSG",
                "RangeRatio": "0.01", "Status": "SUCCESS",
                "RecallMatchedQPSMedian": 123.5, "PeakRSSBytesMedian": 1000,
                "IndexSizeBytesMedian": 500,
                "IndexSizeBytesPerObjectMedian": 0.005,
                "CumulativeMaintenanceTimeMsMedian": 20,
                "AverageTouchedCellsMedian": 3.25,
                "TotalCellsMedian": 64, "NonEmptyCellsMedian": 61,
                "IndexedLabelCountMedian": 100_000,
            }])
            output = root / "note.md"
            self.note.build_note(root, Path(ARGS.source_root), output)
            text = output.read_text(encoding="utf-8")
            for field in (
                "RecallMatchedQPSMedian", "PeakRSSBytesMedian",
                "IndexSizeBytesPerObjectMedian", "AverageTouchedCellsMedian",
                "TotalCellsMedian", "IndexedLabelCountMedian",
            ):
                self.assertIn(field, text)
            self.assertIn("src/multi_attr/cell_dsg.cc", text)
            self.assertNotRegex(text, r"(?i)\b(asymptotic|theorem|big[- ]?o|proves?)\b|[ΘΩ]\s*\(")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--aggregator", required=True)
    parser.add_argument("--plotter", required=True)
    parser.add_argument("--note-builder", required=True)
    parser.add_argument("--runner", required=True)
    parser.add_argument("--source-root", required=True)
    return parser.parse_args()


if __name__ == "__main__":
    ARGS = parse_args()
    unittest.main(argv=["test_phase8_scalability_analysis.py"])
