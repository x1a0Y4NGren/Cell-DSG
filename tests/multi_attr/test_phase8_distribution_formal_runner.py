#!/usr/bin/env python3

import argparse
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path


def load_module(path: str):
    spec = importlib.util.spec_from_file_location("phase8_formal_runner", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class Phase8FormalRunnerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module = load_module(ARGS.runner)

    def test_exact_child_matrices_and_order(self):
        pilot = self.module.child_specs("pilot")
        self.assertEqual(len(pilot), 4)
        self.assertEqual(
            [(row.distribution, row.seed, row.method) for row in pilot],
            [
                ("Zipf-0.75", 2025, "cell"),
                ("Zipf-0.75", 2025, "hnsw"),
                ("Zipf-0.75", 2025, "primary"),
                ("Zipf-0.75", 2025, "winfilter-p1"),
            ],
        )
        formal = self.module.child_specs("formal")
        self.assertEqual(len(formal), 80)
        self.assertEqual(
            (formal[0].distribution, formal[0].seed, formal[0].method),
            ("Uniform", 2025, "cell"),
        )
        self.assertEqual(
            (formal[-1].distribution, formal[-1].seed, formal[-1].method),
            ("Zipf-0.90", 2029, "winfilter-p1"),
        )
        self.assertEqual(len({row.key for row in formal}), 80)

    def test_successful_child_is_validated_for_resume(self):
        with tempfile.TemporaryDirectory(prefix="phase8_resume_") as temp:
            root = Path(temp)
            spec = self.module.child_specs("formal")[0]
            child = root / "child"
            (child / "workload").mkdir(parents=True)
            (child / "completion_status.json").write_text(
                '{"completion_status":"SUCCESS"}\n', encoding="utf-8"
            )
            (child / "run_config.json").write_text(
                json.dumps({
                    "git_commit": "a" * 40,
                    "dataset": "sift100k",
                    "repeat_seeds": [2025],
                    "methods": ["cell"],
                    "attrs_sha256": "b" * 64,
                }),
                encoding="utf-8",
            )
            (child / "workload" / "workload_manifest.json").write_text(
                json.dumps({
                    "range_generation_mode": "distribution_matched",
                    "used_query_count": 1200,
                    "test_query_ids": list(range(1000)),
                    "validation_query_ids": list(range(1000, 1200)),
                    "range_sha256": {
                        "0.01": "1" * 64,
                        "0.08": "2" * 64,
                        "0.64": "3" * 64,
                    },
                }),
                encoding="utf-8",
            )
            for relative in (
                "tuning/selected_params.csv", "tuning/all_trials.csv",
                "raw/checkpoint_metrics.csv", "logs/repeat_01/cell.resource.txt",
            ):
                path = child / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("fixture\n", encoding="utf-8")
            monitor = root / "monitor.json"
            monitor.write_text(
                json.dumps({
                    "paper_result_valid": True,
                    "resource_violation": False,
                    "child_exit_status": 0,
                    "swap_in_delta_pages": 0,
                    "swap_out_delta_pages": 0,
                    "oom_detected": False,
                    "surviving_descendants_detected": False,
                }),
                encoding="utf-8",
            )
            expected = self.module.WorkloadIdentity(
                attrs_sha256="b" * 64,
                range_sha256={"0.01": "1" * 64, "0.08": "2" * 64,
                              "0.64": "3" * 64},
                test_query_ids=tuple(range(1000)),
                validation_query_ids=tuple(range(1000, 1200)),
            )
            self.module.validate_completed_child(
                child, monitor, spec, "a" * 40, expected
            )
            run_config = json.loads((child / "run_config.json").read_text())
            run_config["repeat_seeds"] = [2026]
            (child / "run_config.json").write_text(json.dumps(run_config))
            with self.assertRaisesRegex(ValueError, "identity"):
                self.module.validate_completed_child(
                    child, monitor, spec, "a" * 40, expected
                )

    def test_existing_incomplete_child_is_never_overwritten(self):
        with tempfile.TemporaryDirectory(prefix="phase8_incomplete_") as temp:
            child = Path(temp) / "existing"
            child.mkdir()
            with self.assertRaisesRegex(ValueError, "incomplete"):
                self.module.resume_decision(child)
            self.assertEqual(self.module.resume_decision(Path(temp) / "new"), "run")

    def test_formal_config_contract(self):
        values = self.module.validate_config_values({
            "MODE": "formal", "DATASET": "sift100k", "N": "100000",
            "QUERY_NUM": "1200", "TEST_QUERY_COUNT": "1000",
            "VALIDATION_QUERY_COUNT": "200", "QUERY_K": "10",
            "INITIAL_SIZE": "25000", "BATCH_SIZE": "5000",
            "WORKLOAD_SEED": "2025", "FIXED_SEARCH_EF": "200",
            "FIXED_CANDIDATE_POOL_SIZE": "100", "SEGMENTS_PER_ATTR": "4",
            "MIN_CELL_SIZE": "64", "DSG_K": "16",
            "DSG_EF_CONSTRUCTION": "200", "DSG_EF_MAX": "500",
            "DSG_ALPHA": "1.2", "SKIP_TUNING": "0", "MAX_BATCHES": "0",
            "RANGE_REFERENCE_MODE": "generate",
            "RANGE_GENERATION_MODE": "distribution_matched",
        })
        self.assertEqual(values["TEST_QUERY_COUNT"], "1000")
        invalid = dict(values, TEST_QUERY_COUNT="200")
        with self.assertRaisesRegex(ValueError, "TEST_QUERY_COUNT"):
            self.module.validate_config_values(invalid)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runner", required=True)
    return parser.parse_args()


if __name__ == "__main__":
    ARGS = parse_args()
    unittest.main(argv=["test_phase8_distribution_formal_runner.py"])
