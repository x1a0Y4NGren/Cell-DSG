#!/usr/bin/env python3

import argparse
import json
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path


def executable(path: Path, body: str) -> Path:
    path.write_text("#!/usr/bin/env bash\nset -euo pipefail\n" + body, encoding="utf-8")
    path.chmod(0o755)
    return path


def write_meminfo(path: Path, available: int) -> None:
    path.write_text(
        f"MemTotal:       {32 * 1024**2} kB\n"
        f"MemAvailable:   {available // 1024} kB\n"
        "SwapTotal:      12582912 kB\nSwapFree:       12582912 kB\n",
        encoding="utf-8",
    )


def write_vmstat(path: Path, inside: int = 0, outside: int = 0) -> None:
    path.write_text(f"pswpin {inside}\npswpout {outside}\n", encoding="utf-8")


class FormalMonitorTest(unittest.TestCase):
    def invoke(self, root: Path, command: list[str], **overrides):
        report = root / "monitor.json"
        vmstat_log = root / "vmstat.log"
        meminfo = root / "meminfo"
        counters = root / "vmstat-counters"
        if not meminfo.exists():
            write_meminfo(meminfo, 20 * 1024**3)
        if not counters.exists():
            write_vmstat(counters)
        fake_vmstat = executable(root / "vmstat", 'while true; do echo "0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0"; sleep 0.02; done\n')
        arguments = [
            sys.executable, ARGS.monitor,
            "--report", str(report), "--vmstat-log", str(vmstat_log),
            "--required-memory-bytes", str(4 * 1024**3),
            "--pre-available-bytes", str(20 * 1024**3),
            "--meminfo", str(meminfo), "--vmstat-counters", str(counters),
            "--vmstat-binary", str(fake_vmstat), "--sample-interval", "0.02",
            "--recovery-timeout", "0.15",
        ]
        for value in overrides.pop("required_outputs", []):
            arguments.extend(("--required-output", str(value)))
        for key, value in overrides.items():
            arguments.extend(("--" + key.replace("_", "-"), str(value)))
        arguments.append("--")
        arguments.extend(command)
        completed = subprocess.run(arguments, text=True, capture_output=True)
        return completed, json.loads(report.read_text(encoding="utf-8")), vmstat_log

    def test_clean_command_requires_outputs_and_zero_swap(self):
        with tempfile.TemporaryDirectory(prefix="phase7_monitor_ok_") as temp:
            root = Path(temp)
            completion = root / "completion_status.json"
            resource = root / "method.resource.txt"
            command = executable(root / "child.sh", textwrap.dedent(f'''\
                printf '{{"completion_status":"SUCCESS"}}\n' > {completion!s}
                printf 'Maximum resident set size (kbytes): 100\nSwaps: 0\nExit status: 0\n' > {resource!s}
            '''))
            completed, report, vmstat_log = self.invoke(
                root, [str(command)], required_outputs=[completion, resource]
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertTrue(report["paper_result_valid"])
            self.assertEqual(report["swap_in_delta_pages"], 0)
            self.assertEqual(report["swap_out_delta_pages"], 0)
            self.assertTrue(report["process_group_exited"])
            self.assertTrue(report["memory_recovered"])
            self.assertFalse(report["resource_violation"])
            self.assertGreater(vmstat_log.stat().st_size, 0)

    def test_sustained_swap_terminates_and_invalidates_command(self):
        with tempfile.TemporaryDirectory(prefix="phase7_monitor_swap_") as temp:
            root = Path(temp)
            counters = root / "vmstat-counters"
            write_vmstat(counters)
            command = executable(root / "swap-child.sh", textwrap.dedent(f'''\
                for value in 1 2 3 4; do
                  printf 'pswpin %s\npswpout %s\n' "$value" "$value" > {counters!s}
                  sleep 0.04
                done
                sleep 1
            '''))
            completed, report, _ = self.invoke(
                root, [str(command)], sustained_swap_samples=3
            )
            self.assertEqual(completed.returncode, 2)
            self.assertEqual(report["stop_reason"], "sustained_swap_io")
            self.assertTrue(report["resource_violation"])
            self.assertFalse(report["paper_result_valid"])

    def test_memory_must_recover_after_process_exit(self):
        with tempfile.TemporaryDirectory(prefix="phase7_monitor_recovery_") as temp:
            root = Path(temp)
            meminfo = root / "meminfo"
            write_meminfo(meminfo, 20 * 1024**3)
            command = executable(root / "memory-child.sh", textwrap.dedent(f'''\
                printf 'MemTotal: 33554432 kB\nMemAvailable: 5242880 kB\nSwapTotal: 12582912 kB\nSwapFree: 12582912 kB\n' > {meminfo!s}
            '''))
            completed, report, _ = self.invoke(root, [str(command)])
            self.assertEqual(completed.returncode, 2)
            self.assertFalse(report["memory_recovered"])
            self.assertTrue(report["resource_violation"])
            self.assertFalse(report["paper_result_valid"])

    def test_process_group_rss_near_wsl_limit_is_stopped(self):
        with tempfile.TemporaryDirectory(prefix="phase7_monitor_rss_") as temp:
            root = Path(temp)
            command = executable(root / "rss-child.sh", "sleep 1\n")
            completed, report, _ = self.invoke(
                root, [str(command)], rss_limit_bytes=1,
                sustained_pressure_samples=1,
            )
            self.assertEqual(completed.returncode, 2)
            self.assertEqual(
                report["stop_reason"], "process_rss_near_memory_limit"
            )
            self.assertGreater(report["maximum_process_group_rss_bytes"], 1)
            self.assertTrue(report["resource_violation"])


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--monitor", required=True)
    return parser.parse_args()


if __name__ == "__main__":
    ARGS = parse_args()
    unittest.main(argv=["test_phase7_formal_monitor.py"])
