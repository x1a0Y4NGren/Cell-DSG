#!/usr/bin/env python3

import argparse
import json
import subprocess
import tempfile
import unittest
from pathlib import Path


class ResourceGateTest(unittest.TestCase):
    def invoke(self, root: Path, available: int, disk: int):
        output = root / f"report-{available}-{disk}.json"
        completed = subprocess.run(
            [
                ARGS.python, ARGS.checker,
                "--known-peak-rss-kib", "100",
                "--safety-factor", "1.5",
                "--disk-path", str(root),
                "--min-disk-free-gib", "1",
                "--available-bytes", str(available),
                "--disk-free-bytes", str(disk),
                "--output", str(output),
            ],
            text=True, capture_output=True,
        )
        return completed, json.loads(output.read_text(encoding="utf-8"))

    def test_pass_and_fail(self):
        with tempfile.TemporaryDirectory(prefix="phase61_resources_") as temp:
            root = Path(temp)
            passed, report = self.invoke(root, 200_000, 2 * 1024**3)
            self.assertEqual(passed.returncode, 0, passed.stderr)
            self.assertTrue(report["formal_run_allowed"])
            failed, report = self.invoke(root, 100_000, 2 * 1024**3)
            self.assertEqual(failed.returncode, 2)
            self.assertFalse(report["memory_gate_passed"])
            failed, report = self.invoke(root, 200_000, 100)
            self.assertEqual(failed.returncode, 2)
            self.assertFalse(report["disk_gate_passed"])


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checker", required=True)
    parser.add_argument("--python", required=True)
    return parser.parse_args()


if __name__ == "__main__":
    ARGS = parse_args()
    unittest.main(argv=["test_phase61_resource_gate.py"])
