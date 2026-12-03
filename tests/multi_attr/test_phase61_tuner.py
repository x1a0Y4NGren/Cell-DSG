#!/usr/bin/env python3

import argparse
import csv
import subprocess
import tempfile
import unittest
from pathlib import Path


HEADER = [
    "method", "range_ratio", "search_ef", "candidate_pool_size",
    "trial_repeat", "recall", "complete_query_ratio", "query_qps",
    "query_time_ms",
]


def write_trials(
    path: Path,
    omit=None,
    duplicate=False,
    methods=("cell", "hnsw", "primary", "winfilter"),
) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(HEADER)
        for method in methods:
            for ratio in ("0.01", "0.08", "0.64"):
                for ef, pool, recall, qps in (
                    (100, 100, "0.80", "200"),
                    (200, 200, "0.995", "150"),
                    (400, 200, "0.999", "100"),
                ):
                    for repeat in (1, 2, 3):
                        key = (method, ratio, ef, pool, repeat)
                        if key == omit:
                            continue
                        writer.writerow(
                            [method, ratio, ef, pool, repeat, recall,
                             recall, qps, "10"]
                        )
                        if duplicate and key == (
                            "cell", "0.01", 100, 100, 1
                        ):
                            writer.writerow(
                                [method, ratio, ef, pool, repeat, recall,
                                 recall, qps, "10"]
                            )


def read_csv(path: Path):
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


class TunerTest(unittest.TestCase):
    def run_tuner(self, source: Path, output: Path, methods=None):
        command = [
            ARGS.python, ARGS.tuner, "--input-csv", str(source),
            "--output-dir", str(output),
        ]
        if methods is not None:
            command.extend(["--methods", *methods])
        return subprocess.run(
            command,
            text=True, capture_output=True,
        )

    def test_selects_only_explicitly_requested_method(self):
        with tempfile.TemporaryDirectory(prefix="phase61_tuner_single_") as temp:
            root = Path(temp)
            source = root / "cell.csv"
            write_trials(source, methods=("cell",))
            output = root / "selected"

            completed = self.run_tuner(source, output, methods=("cell",))

            self.assertEqual(completed.returncode, 0, completed.stderr)
            rows = read_csv(output / "selected_params.csv")
            self.assertEqual(len(rows), 3)
            self.assertEqual({row["method"] for row in rows}, {"cell"})

    def test_success_and_strict_failures(self):
        with tempfile.TemporaryDirectory(prefix="phase61_tuner_") as temp:
            root = Path(temp)
            source = root / "trials.csv"
            write_trials(source)
            output = root / "selected"
            completed = self.run_tuner(source, output)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            rows = read_csv(output / "selected_params.csv")
            self.assertEqual(len(rows), 12)
            self.assertTrue(all(row["search_ef"] == "200" for row in rows))
            self.assertTrue(all(row["target_reached"] == "true" for row in rows))

            missing = root / "missing.csv"
            write_trials(
                missing, omit=("cell", "0.01", 200, 200, 3)
            )
            failed = self.run_tuner(missing, root / "missing-output")
            self.assertNotEqual(failed.returncode, 0)
            self.assertFalse((root / "missing-output").exists())

            duplicate = root / "duplicate.csv"
            write_trials(duplicate, duplicate=True)
            failed = self.run_tuner(duplicate, root / "duplicate-output")
            self.assertNotEqual(failed.returncode, 0)
            self.assertFalse((root / "duplicate-output").exists())


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tuner", required=True)
    parser.add_argument("--python", required=True)
    return parser.parse_args()


if __name__ == "__main__":
    ARGS = parse_args()
    unittest.main(argv=["test_phase61_tuner.py"])
