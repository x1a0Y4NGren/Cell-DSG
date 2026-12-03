#!/usr/bin/env python3

import argparse
import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


PEAKS_KIB = {
    ("sift100k", "cell"): 382828,
    ("sift100k", "hnsw"): 152812,
    ("sift100k", "primary"): 571456,
    ("sift100k", "winfilter-p1"): 12147940,
    ("gist100k", "cell"): 691600,
    ("gist100k", "hnsw"): 803692,
    ("gist100k", "primary"): 971572,
    ("gist100k", "winfilter-p1"): 19444808,
}
AVAILABLE = 24_629_985_280


def pilot_fixture(root: Path) -> Path:
    pilot = root / "pilot"
    for (dataset, method), peak in PEAKS_KIB.items():
        path = pilot / dataset / "logs" / "repeat_01" / f"{method}.resource.txt"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            f'\tCommand being timed: "run_online_dynamic_method -method {method} '
            f'-dataset {dataset}"\n'
            f"\tMaximum resident set size (kbytes): {peak}\n"
            "\tSwaps: 0\n\tExit status: 0\n",
            encoding="utf-8",
        )
    return pilot


class MethodResourceGateTest(unittest.TestCase):
    def test_table_uses_each_literal_pilot_peak_and_exact_formula(self):
        with tempfile.TemporaryDirectory(prefix="phase7_method_gate_") as temp:
            root = Path(temp)
            pilot = pilot_fixture(root)
            output = root / "resource_gate.csv"
            completed = subprocess.run([
                sys.executable, ARGS.checker, "table",
                "--pilot-result-root", str(pilot),
                "--available-bytes", str(AVAILABLE),
                "--output", str(output),
            ], text=True, capture_output=True)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            with output.open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(list(rows[0]), [
                "Dataset", "Method", "PilotPeakRSSBytes", "SafetyFactor",
                "RequiredMemoryBytes", "CurrentAvailableMemoryBytes", "Pass",
            ])
            self.assertEqual(len(rows), 8)
            observed = {(row["Dataset"], row["Method"]): row for row in rows}
            for key, peak_kib in PEAKS_KIB.items():
                peak = peak_kib * 1024
                required = max((peak * 120 + 99) // 100, peak + 2 * 1024**3)
                row = observed[key]
                self.assertEqual(int(row["PilotPeakRSSBytes"]), peak)
                self.assertEqual(row["SafetyFactor"], "1.20")
                self.assertEqual(int(row["RequiredMemoryBytes"]), required)
                self.assertEqual(int(row["CurrentAvailableMemoryBytes"]), AVAILABLE)
                self.assertEqual(row["Pass"], str(AVAILABLE >= required).lower())

    def test_method_decisions_are_independent_and_live_gate_is_strict(self):
        with tempfile.TemporaryDirectory(prefix="phase7_method_gate_live_") as temp:
            root = Path(temp)
            pilot = pilot_fixture(root)
            table = root / "low-memory.csv"
            available = 15_000_000_000
            completed = subprocess.run([
                sys.executable, ARGS.checker, "table",
                "--pilot-result-root", str(pilot),
                "--available-bytes", str(available), "--output", str(table),
            ], text=True, capture_output=True)
            self.assertEqual(completed.returncode, 2)
            with table.open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            status = {(row["Dataset"], row["Method"]): row["Pass"] for row in rows}
            self.assertEqual(status[("sift100k", "cell")], "true")
            self.assertEqual(status[("sift100k", "winfilter-p1")], "true")
            self.assertEqual(status[("gist100k", "winfilter-p1")], "false")

            report_path = root / "gate.json"
            completed = subprocess.run([
                sys.executable, ARGS.checker, "gate",
                "--pilot-result-root", str(pilot), "--dataset", "sift100k",
                "--method", "cell", "--disk-path", str(root),
                "--available-bytes", str(AVAILABLE),
                "--disk-free-bytes", str(40 * 1024**3),
                "--swap-used-bytes", "4096", "--formal-process-count", "1",
                "--output", str(report_path),
            ], text=True, capture_output=True)
            self.assertEqual(completed.returncode, 2)
            report = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertTrue(report["memory_gate_passed"])
            self.assertTrue(report["disk_gate_passed"])
            self.assertFalse(report["swap_gate_passed"])
            self.assertFalse(report["process_gate_passed"])
            self.assertFalse(report["formal_run_allowed"])

    def test_rejects_noncanonical_or_failed_time_record(self):
        with tempfile.TemporaryDirectory(prefix="phase7_method_gate_bad_") as temp:
            root = Path(temp)
            pilot = pilot_fixture(root)
            resource = (pilot / "sift100k" / "logs" / "repeat_01" /
                        "cell.resource.txt")
            resource.write_text(
                "Maximum resident set size (kbytes): 382828\nExit status: 9\n",
                encoding="utf-8",
            )
            completed = subprocess.run([
                sys.executable, ARGS.checker, "table",
                "--pilot-result-root", str(pilot),
                "--available-bytes", str(AVAILABLE),
                "--output", str(root / "bad.csv"),
            ], text=True, capture_output=True)
            self.assertNotEqual(completed.returncode, 0)
            self.assertIn("exit status", completed.stderr.lower())


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checker", required=True)
    return parser.parse_args()


if __name__ == "__main__":
    ARGS = parse_args()
    unittest.main(argv=["test_phase7_method_resource_gate.py"])
