#!/usr/bin/env python3

import argparse
import importlib.util
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path


GIB = 1024**3


def load_monitor_module():
    spec = importlib.util.spec_from_file_location("phase8_monitor", ARGS.monitor)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class ScalabilityMonitorTest(unittest.TestCase):
    def invoke(self, root: Path, fixture: dict, cap: int = 200,
               required_outputs: list[Path] | None = None,
               extra_args: list[str] | None = None):
        fixture_path = root / "fixture.json"
        report_path = root / "report.json"
        vmstat_log = root / "vmstat.log"
        fixture_path.write_text(json.dumps(fixture), encoding="utf-8")
        command = [
            sys.executable,
            ARGS.monitor,
            "--rss-cap-bytes", str(cap),
            "--report", str(report_path),
            "--vmstat-log", str(vmstat_log),
            "--fixture-samples", str(fixture_path),
        ]
        command.extend(extra_args or [])
        for output in required_outputs or []:
            command.extend(("--required-output", str(output)))
        command.extend(("--", sys.executable, "-c", "raise SystemExit(99)"))
        completed = subprocess.run(command, text=True, capture_output=True)
        self.assertTrue(report_path.is_file(), completed.stderr)
        return completed, json.loads(report_path.read_text(encoding="utf-8"))

    def invoke_live(self, root: Path, command: list[str], *, cap: int = GIB,
                    timeout: float = 2.0, sample_interval: float = 0.02,
                    extra_args: list[str] | None = None,
                    required_outputs: list[Path] | None = None):
        report_path = root / "report.json"
        vmstat_log = root / "vmstat.log"
        arguments = [
            sys.executable, ARGS.monitor,
            "--rss-cap-bytes", str(cap),
            "--report", str(report_path),
            "--vmstat-log", str(vmstat_log),
            "--child-timeout-seconds", str(timeout),
            "--sample-interval", str(sample_interval),
            "--recovery-timeout", "2",
        ]
        for output in required_outputs or []:
            arguments.extend(("--required-output", str(output)))
        arguments.extend(extra_args or [])
        arguments.append("--")
        arguments.extend(command)
        completed = subprocess.run(arguments, text=True, capture_output=True,
                                   timeout=8)
        self.assertTrue(report_path.is_file(), completed.stderr)
        return completed, json.loads(report_path.read_text(encoding="utf-8"))

    @staticmethod
    def base_fixture(*, child_exit_status=0):
        return {
            "pre_child_mem_available_bytes": 3 * GIB,
            "samples": [
                {
                    "monotonic_ns": 100,
                    "group_rss_bytes": 100,
                    "process_swap_bytes": 0,
                    "global_pswpin_pages": 10,
                    "global_pswpout_pages": 20,
                    "cgroup_swap_bytes": 0,
                    "child_exit_status": child_exit_status,
                    "processes": [],
                }
            ],
            "termination": {
                "survivors_after_sigterm": [],
                "survivors_after_sigkill": [],
                "grace_elapsed_ns": 2_000_000_000,
            },
            "recovery_samples": [
                {
                    "monotonic_ns": 200,
                    "mem_available_bytes": 3 * GIB,
                    "global_pswpin_pages": 10,
                    "global_pswpout_pages": 20,
                    "cgroup_swap_bytes": 0,
                    "group_pids": [],
                    "descendant_pids": [],
                },
                {
                    "monotonic_ns": 300,
                    "mem_available_bytes": 3 * GIB,
                    "global_pswpin_pages": 10,
                    "global_pswpout_pages": 20,
                    "cgroup_swap_bytes": 0,
                    "group_pids": [],
                    "descendant_pids": [],
                },
            ],
            "helpers": {"vmstat_stopped": True, "monitor_helpers_stopped": True},
        }

    def test_same_sample_priority_is_swap_then_rss_then_crash(self):
        with tempfile.TemporaryDirectory(prefix="phase8_monitor_tie_") as temp:
            root = Path(temp)
            fixture = self.base_fixture()
            fixture["samples"].append({
                "monotonic_ns": 200,
                "group_rss_bytes": 201,
                "process_swap_bytes": 4096,
                "global_pswpin_pages": 10,
                "global_pswpout_pages": 20,
                "cgroup_swap_bytes": 0,
                "child_exit_status": 139,
                "processes": [],
            })
            completed, report = self.invoke(root, fixture)
            self.assertEqual(completed.returncode, 3, completed.stderr)
            self.assertEqual(report["primary_status"], "RESOURCE_INVALID_SWAP")
            secondary = {event["kind"] for event in report["secondary_evidence"]}
            self.assertGreaterEqual(secondary, {"rss_limit", "child_crash"})
            tied = [event for event in report["events"]
                    if event["monotonic_ns"] == 200]
            self.assertEqual([event["tie_priority"] for event in tied], [0, 1, 2])

    def test_later_swap_overrides_earlier_rss_for_orchestrator_outcome(self):
        with tempfile.TemporaryDirectory(prefix="phase8_monitor_earliest_") as temp:
            root = Path(temp)
            fixture = self.base_fixture()
            fixture["samples"] = [
                {"monotonic_ns": 100, "group_rss_bytes": 201,
                 "process_swap_bytes": 0, "global_pswpin_pages": 10,
                 "global_pswpout_pages": 20, "cgroup_swap_bytes": 0,
                 "child_exit_status": None,
                 "processes": []},
                {"monotonic_ns": 200, "group_rss_bytes": 150,
                 "process_swap_bytes": 4096, "global_pswpin_pages": 10,
                 "global_pswpout_pages": 20, "cgroup_swap_bytes": 0,
                 "child_exit_status": 0,
                 "processes": []},
            ]
            completed, report = self.invoke(root, fixture)
            self.assertEqual(completed.returncode, 3, completed.stderr)
            self.assertEqual(report["primary_status"], "RESOURCE_INVALID_SWAP")
            self.assertEqual(report["earliest_observed_event"]["kind"],
                             "rss_limit")
            self.assertEqual(report["chronological_primary_status"],
                             "RESOURCE_LIMIT_RSS")
            self.assertEqual(report["primary_event"]["kind"], "process_swap")

    def test_each_swap_source_invalidates_the_environment(self):
        cases = (
            ("process", {"process_swap_bytes": 4096}, "process_swap"),
            ("global", {"global_pswpout_pages": 21}, "global_swap"),
            ("cgroup", {"cgroup_swap_bytes": 4096}, "cgroup_swap"),
        )
        for name, change, expected_kind in cases:
            with self.subTest(source=name), tempfile.TemporaryDirectory(
                    prefix=f"phase8_monitor_{name}_") as temp:
                root = Path(temp)
                fixture = self.base_fixture()
                sample = dict(fixture["samples"][0])
                sample.update(change)
                fixture["samples"].append({**sample, "monotonic_ns": 200})
                completed, report = self.invoke(root, fixture)
                self.assertEqual(completed.returncode, 3, completed.stderr)
                self.assertEqual(report["primary_status"], "RESOURCE_INVALID_SWAP")
                self.assertIn(expected_kind,
                              {event["kind"] for event in report["events"]})

    def test_process_rows_are_summed_only_for_the_child_process_group(self):
        with tempfile.TemporaryDirectory(prefix="phase8_monitor_proc_sum_") as temp:
            root = Path(temp)
            fixture = self.base_fixture()
            fixture["process_group"] = 40
            fixture["samples"].append({
                "monotonic_ns": 200,
                "global_pswpin_pages": 10,
                "global_pswpout_pages": 20,
                "cgroup_swap_bytes": 0,
                "child_exit_status": 0,
                "processes": [
                    {"pid": 40, "ppid": 1, "pgid": 40, "status": "R",
                     "rss_bytes": 90, "vm_swap_bytes": 0},
                    {"pid": 41, "ppid": 40, "pgid": 40, "status": "S",
                     "rss_bytes": 111, "vm_swap_bytes": 4096},
                    {"pid": 90, "ppid": 1, "pgid": 90, "status": "S",
                     "rss_bytes": 50_000, "vm_swap_bytes": 50_000},
                ],
            })
            completed, report = self.invoke(root, fixture)
            self.assertEqual(completed.returncode, 3, completed.stderr)
            self.assertEqual(report["maximum_process_group_rss_bytes"], 201)
            process_swap = report["swap_evidence"]["process_group"]
            self.assertEqual(process_swap["maximum_vm_swap_bytes"], 4096)
            snapshot_pids = {
                process["pid"]
                for process in report["process_snapshots"][-1]["processes"]
            }
            self.assertEqual(snapshot_pids, {40, 41})

    def test_escaped_descendant_swap_is_in_authoritative_tree_aggregation(self):
        with tempfile.TemporaryDirectory(prefix="phase8_monitor_tree_swap_") as temp:
            root = Path(temp)
            fixture = self.base_fixture()
            fixture["process_group"] = 40
            fixture["samples"].append({
                "monotonic_ns": 200,
                "global_pswpin_pages": 10,
                "global_pswpout_pages": 20,
                "cgroup_swap_bytes": 0,
                "child_exit_status": 0,
                "processes": [
                    {"pid": 40, "ppid": 1, "pgid": 40, "status": "S",
                     "rss_bytes": 90, "vm_swap_bytes": 0},
                    {"pid": 41, "ppid": 40, "pgid": 41, "status": "S",
                     "rss_bytes": 111, "vm_swap_bytes": 4096},
                ],
            })
            completed, report = self.invoke(root, fixture)
            self.assertEqual(completed.returncode, 3, completed.stderr)
            self.assertEqual(report["primary_status"], "RESOURCE_INVALID_SWAP")
            self.assertEqual(report["maximum_process_tree_rss_bytes"], 201)
            self.assertEqual(
                report["swap_evidence"]["process_tree"]["maximum_vm_swap_bytes"],
                4096)
            self.assertEqual(report["maximum_original_process_group_rss_bytes"],
                             90)

    def test_rss_limit_escalates_after_two_seconds_and_cleans_survivors(self):
        with tempfile.TemporaryDirectory(prefix="phase8_monitor_rss_") as temp:
            root = Path(temp)
            fixture = self.base_fixture()
            fixture["samples"].append({
                **fixture["samples"][0], "monotonic_ns": 200,
                "group_rss_bytes": 201, "child_exit_status": None,
                "processes": [
                    {"pid": 41, "ppid": 40, "pgid": 40, "state": "S",
                     "rss_bytes": 150, "vm_swap_bytes": 0},
                    {"pid": 42, "ppid": 41, "pgid": 40, "state": "S",
                     "rss_bytes": 51, "vm_swap_bytes": 0},
                ],
            })
            fixture["termination"] = {
                "survivors_after_sigterm": [42],
                "survivors_after_sigkill": [],
                "grace_elapsed_ns": 2_000_000_000,
            }
            completed, report = self.invoke(root, fixture)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertEqual(report["primary_status"], "RESOURCE_LIMIT_RSS")
            self.assertTrue(report["sigterm_sent"])
            self.assertTrue(report["sigkill_sent"])
            self.assertEqual([signal["signal"] for signal in report["signals"]],
                             ["SIGTERM", "SIGKILL"])
            self.assertGreaterEqual(
                report["signals"][1]["monotonic_ns"] -
                report["signals"][0]["monotonic_ns"], 2_000_000_000)
            self.assertEqual(report["surviving_descendant_pids_detected"], [42])
            self.assertTrue(report["process_group_exited"])
            self.assertTrue(report["recovery_gate_passed"])
            self.assertEqual(report["maximum_process_group_rss_bytes"], 201)
            self.assertEqual(report["last_process_group_rss_bytes"], 201)

    def test_recovery_requires_two_unchanged_swap_and_available_samples(self):
        with tempfile.TemporaryDirectory(prefix="phase8_monitor_recovery_") as temp:
            root = Path(temp)
            fixture = self.base_fixture()
            fixture["samples"].append({
                **fixture["samples"][0], "monotonic_ns": 150,
                "group_rss_bytes": 201, "child_exit_status": None,
            })
            floor = max(200, 3 * GIB - GIB)
            fixture["recovery_samples"] = [
                {"monotonic_ns": 200, "mem_available_bytes": floor,
                 "global_pswpin_pages": 10, "global_pswpout_pages": 20,
                 "cgroup_swap_bytes": 0,
                 "group_pids": [], "descendant_pids": []},
                {"monotonic_ns": 300, "mem_available_bytes": floor - 1,
                 "global_pswpin_pages": 10, "global_pswpout_pages": 20,
                 "cgroup_swap_bytes": 0,
                 "group_pids": [], "descendant_pids": []},
                {"monotonic_ns": 400, "mem_available_bytes": floor,
                 "global_pswpin_pages": 10, "global_pswpout_pages": 20,
                 "cgroup_swap_bytes": 0,
                 "group_pids": [], "descendant_pids": []},
                {"monotonic_ns": 500, "mem_available_bytes": floor,
                 "global_pswpin_pages": 10, "global_pswpout_pages": 20,
                 "cgroup_swap_bytes": 0,
                 "group_pids": [], "descendant_pids": []},
                {"monotonic_ns": 600, "mem_available_bytes": floor,
                 "global_pswpin_pages": 10, "global_pswpout_pages": 20,
                 "cgroup_swap_bytes": 0,
                 "group_pids": [], "descendant_pids": []},
            ]
            completed, report = self.invoke(root, fixture)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertEqual(report["recovery_floor_bytes"], floor)
            self.assertEqual(report["recovery_safe_sample_count"], 2)
            self.assertEqual(report["recovery_samples_used"], 4)
            self.assertTrue(report["recovery_gate_passed"])

    def test_swap_increment_during_recovery_remains_environment_invalid(self):
        with tempfile.TemporaryDirectory(prefix="phase8_monitor_late_swap_") as temp:
            root = Path(temp)
            fixture = self.base_fixture(child_exit_status=0)
            fixture["recovery_samples"] = [
                {"monotonic_ns": 200, "mem_available_bytes": 3 * GIB,
                 "global_pswpin_pages": 10, "global_pswpout_pages": 21,
                 "cgroup_swap_bytes": 0, "group_pids": [],
                 "descendant_pids": []},
                {"monotonic_ns": 300, "mem_available_bytes": 3 * GIB,
                 "global_pswpin_pages": 10, "global_pswpout_pages": 21,
                 "cgroup_swap_bytes": 0, "group_pids": [],
                 "descendant_pids": []},
                {"monotonic_ns": 400, "mem_available_bytes": 3 * GIB,
                 "global_pswpin_pages": 10, "global_pswpout_pages": 21,
                 "cgroup_swap_bytes": 0, "group_pids": [],
                 "descendant_pids": []},
            ]
            completed, report = self.invoke(root, fixture)
            self.assertEqual(completed.returncode, 3, completed.stderr)
            self.assertEqual(report["primary_status"], "RESOURCE_INVALID_SWAP")
            self.assertEqual(report["events"][0]["kind"], "global_swap")
            self.assertTrue(report["recovery_gate_passed"])

    def test_recovery_fails_with_group_descendants_or_running_helpers(self):
        cases = (
            ("group", {"group_pids": [41]}, None),
            ("descendant", {"descendant_pids": [42]}, None),
            ("vmstat", {}, {"vmstat_stopped": False,
                            "monitor_helpers_stopped": True}),
            ("monitor", {}, {"vmstat_stopped": True,
                             "monitor_helpers_stopped": False}),
        )
        for name, recovery_change, helper_change in cases:
            with self.subTest(case=name), tempfile.TemporaryDirectory(
                    prefix=f"phase8_monitor_recovery_{name}_") as temp:
                root = Path(temp)
                fixture = self.base_fixture()
                for sample in fixture["recovery_samples"]:
                    sample.update(recovery_change)
                if helper_change:
                    fixture["helpers"] = helper_change
                completed, report = self.invoke(root, fixture)
                self.assertEqual(completed.returncode, 2, completed.stderr)
                self.assertFalse(report["recovery_gate_passed"])
                self.assertEqual(report["primary_status"], "FAILED_UNEXPECTED")

    def test_rss_evidence_with_failed_recovery_is_unexpected_not_cutoff(self):
        with tempfile.TemporaryDirectory(prefix="phase8_monitor_rss_recovery_") as temp:
            root = Path(temp)
            fixture = self.base_fixture()
            fixture["samples"].append({
                **fixture["samples"][0], "monotonic_ns": 150,
                "group_rss_bytes": 201, "child_exit_status": None,
            })
            for sample in fixture["recovery_samples"]:
                sample["descendant_pids"] = [42]
            completed, report = self.invoke(root, fixture)
            self.assertEqual(completed.returncode, 2, completed.stderr)
            self.assertEqual(report["primary_status"], "FAILED_UNEXPECTED")
            self.assertEqual(report["earliest_observed_event"]["kind"],
                             "rss_limit")
            self.assertFalse(report["recovery_gate_passed"])

    def test_recovery_sampling_failure_blocks_two_safe_samples_and_rss_cutoff(self):
        with tempfile.TemporaryDirectory(prefix="phase8_monitor_recovery_proc_") as temp:
            root = Path(temp)
            fixture = self.base_fixture()
            fixture["samples"].append({
                **fixture["samples"][0], "monotonic_ns": 150,
                "group_rss_bytes": 201, "child_exit_status": None,
            })
            for index, sample in enumerate(fixture["recovery_samples"]):
                sample["sampling_fatal_error"] = (
                    f"cannot enumerate recovery process evidence {index}")
            completed, report = self.invoke(root, fixture)
            self.assertEqual(completed.returncode, 2, completed.stderr)
            self.assertEqual(report["primary_status"], "FAILED_UNEXPECTED")
            self.assertFalse(report["recovery_gate_passed"])
            self.assertEqual(report["recovery_safe_sample_count"], 0)
            self.assertIn("proc_sampling_failure",
                          report["unexpected_reasons"])
            recovery_failures = [
                event for event in report["events"]
                if event["kind"] == "sampling_failure" and
                event["phase"] == "recovery"
            ]
            self.assertEqual(len(recovery_failures), 2)

    def test_fatal_signal_error_prevents_rss_cutoff_acceptance(self):
        with tempfile.TemporaryDirectory(prefix="phase8_monitor_signal_error_") as temp:
            root = Path(temp)
            fixture = self.base_fixture()
            fixture["samples"].append({
                **fixture["samples"][0], "monotonic_ns": 150,
                "group_rss_bytes": 201, "child_exit_status": None,
            })
            fixture["cleanup_errors"] = [{
                "monotonic_ns": 175,
                "error": "signal 15 pid 42: [Errno 1] Operation not permitted",
            }]
            completed, report = self.invoke(root, fixture)
            self.assertEqual(completed.returncode, 2, completed.stderr)
            self.assertEqual(report["primary_status"], "FAILED_UNEXPECTED")
            self.assertIn("cleanup_or_signal_failure",
                          report["unexpected_reasons"])
            failures = [event for event in report["events"]
                        if event["kind"] == "cleanup_failure"]
            self.assertEqual(failures[0]["monotonic_ns"], 175)
            self.assertTrue(report["recovery_gate_passed"])

    def test_required_vmstat_and_initial_cgroup_evidence_fail_closed(self):
        cases = (
            ("global_missing", {"global_vmstat_available": False},
             "global_swap_evidence_unavailable"),
            ("cgroup_lost", {"cgroup_swap_bytes": None},
             "cgroup_swap_evidence_unavailable"),
        )
        for name, change, event_kind in cases:
            with self.subTest(case=name), tempfile.TemporaryDirectory(
                    prefix=f"phase8_monitor_evidence_{name}_") as temp:
                root = Path(temp)
                fixture = self.base_fixture()
                fixture["samples"].append({
                    **fixture["samples"][0], **change, "monotonic_ns": 200,
                })
                completed, report = self.invoke(root, fixture)
                self.assertEqual(completed.returncode, 3, completed.stderr)
                self.assertEqual(report["primary_status"],
                                 "RESOURCE_INVALID_SWAP")
                self.assertIn(event_kind,
                              {event["kind"] for event in report["events"]})

    def test_fixture_deadline_is_unexpected_and_never_rss_cutoff(self):
        with tempfile.TemporaryDirectory(prefix="phase8_monitor_timeout_fixture_") as temp:
            root = Path(temp)
            fixture = self.base_fixture(child_exit_status=None)
            fixture["samples"].append({
                **fixture["samples"][0], "monotonic_ns": 500,
                "child_exit_status": None, "child_timeout": True,
            })
            completed, report = self.invoke(root, fixture)
            self.assertEqual(completed.returncode, 2, completed.stderr)
            self.assertEqual(report["primary_status"], "FAILED_UNEXPECTED")
            self.assertIn("child_timeout",
                          {event["kind"] for event in report["events"]})

    def test_normal_success_records_snapshots_and_requires_outputs(self):
        with tempfile.TemporaryDirectory(prefix="phase8_monitor_success_") as temp:
            root = Path(temp)
            output = root / "complete.json"
            output.write_text('{"completion_status":"SUCCESS"}\n',
                              encoding="utf-8")
            fixture = self.base_fixture(child_exit_status=0)
            fixture["samples"][0]["processes"] = [
                {"pid": 40, "ppid": 1, "pgid": 40, "state": "R",
                 "rss_bytes": 100, "vm_swap_bytes": 0}
            ]
            completed, report = self.invoke(root, fixture,
                                            required_outputs=[output])
            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertEqual(report["primary_status"], "SUCCESS")
            self.assertEqual(report["events"], [])
            self.assertEqual(report["secondary_evidence"], [])
            self.assertTrue(report["required_outputs_landed"])
            self.assertTrue(report["vmstat_stopped"])
            self.assertTrue(report["monitor_helpers_stopped"])
            self.assertTrue(report["recovery_gate_passed"])
            self.assertEqual(report["process_snapshots"][0]["processes"][0]
                             ["pid"], 40)

            missing = root / "missing.json"
            completed, report = self.invoke(root, fixture,
                                            required_outputs=[missing])
            self.assertEqual(completed.returncode, 2, completed.stderr)
            self.assertEqual(report["primary_status"], "FAILED_UNEXPECTED")
            self.assertFalse(report["required_outputs_landed"])

    def test_crash_is_unexpected_and_nonzero(self):
        with tempfile.TemporaryDirectory(prefix="phase8_monitor_crash_") as temp:
            completed, report = self.invoke(
                Path(temp), self.base_fixture(child_exit_status=139))
            self.assertEqual(completed.returncode, 2, completed.stderr)
            self.assertEqual(report["primary_status"], "FAILED_UNEXPECTED")
            self.assertEqual(report["events"][0]["kind"], "child_crash")

    @unittest.skipUnless(Path("/proc/self/stat").is_file(), "requires Linux /proc")
    def test_live_normal_child_parses_proc_and_environment_snapshots(self):
        with tempfile.TemporaryDirectory(prefix="phase8_monitor_live_ok_") as temp:
            completed, report = self.invoke_live(
                Path(temp), [sys.executable, "-c", "import time; time.sleep(.12)"])
            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertEqual(report["primary_status"], "SUCCESS")
            self.assertGreater(report["maximum_process_group_rss_bytes"], 0)
            child_rows = [
                process for snapshot in report["process_snapshots"]
                for process in snapshot["processes"]
            ]
            self.assertTrue(any("python" in row["command"] for row in child_rows))
            for phase in ("before", "after"):
                rows = report["environment_process_snapshots"][phase]
                self.assertTrue(rows)
                self.assertGreaterEqual(
                    set(rows[0]),
                    {"pid", "ppid", "pgid", "starttime_ticks", "state",
                     "command"},
                )

    @unittest.skipUnless(Path("/proc/self/stat").is_file(), "requires Linux /proc")
    def test_live_launch_failure_still_writes_failed_report_and_stops_helper(self):
        with tempfile.TemporaryDirectory(prefix="phase8_monitor_launch_fail_") as temp:
            completed, report = self.invoke_live(
                Path(temp), ["/definitely/missing/phase8-child"])
            self.assertEqual(completed.returncode, 2, completed.stderr)
            self.assertEqual(report["primary_status"], "FAILED_UNEXPECTED")
            self.assertIn("child_launch_failed", report["unexpected_reasons"])
            self.assertTrue(report["vmstat_stopped"])
            self.assertTrue(report["recovery_gate_passed"])

    @unittest.skipUnless(Path("/proc/self/stat").is_file(), "requires Linux /proc")
    def test_live_missing_required_vmstat_fails_closed_before_launch(self):
        with tempfile.TemporaryDirectory(prefix="phase8_monitor_vmstat_missing_") as temp:
            root = Path(temp)
            marker = root / "must-not-launch"
            child = [sys.executable, "-c",
                     f"from pathlib import Path; Path({str(marker)!r}).touch()"]
            completed, report = self.invoke_live(
                root, child,
                extra_args=["--vmstat-counters", str(root / "missing-vmstat")],
            )
            self.assertEqual(completed.returncode, 3, completed.stderr)
            self.assertEqual(report["primary_status"], "RESOURCE_INVALID_SWAP")
            self.assertFalse(marker.exists())
            self.assertIn("global_swap_evidence_unavailable",
                          {event["kind"] for event in report["events"]})

    @unittest.skipUnless(Path("/proc/self/stat").is_file(), "requires Linux /proc")
    def test_live_deadline_terminates_and_reaps_child(self):
        with tempfile.TemporaryDirectory(prefix="phase8_monitor_deadline_") as temp:
            root = Path(temp)
            pid_file = root / "pid"
            child = [
                sys.executable, "-c",
                ("import os,time; from pathlib import Path; "
                 f"Path({str(pid_file)!r}).write_text(str(os.getpid())); "
                 "time.sleep(30)"),
            ]
            completed, report = self.invoke_live(
                root, child, timeout=.25, sample_interval=.03)
            pid = int(pid_file.read_text(encoding="utf-8"))
            self.assertEqual(completed.returncode, 2, completed.stderr)
            self.assertEqual(report["primary_status"], "FAILED_UNEXPECTED")
            self.assertIn("child_timeout",
                          {event["kind"] for event in report["events"]})
            self.assertFalse(Path(f"/proc/{pid}").exists())
            self.assertTrue(report["recovery_gate_passed"])

    @unittest.skipUnless(Path("/proc/self/stat").is_file(), "requires Linux /proc")
    def test_live_rss_termination_is_valid_cutoff_after_recovery(self):
        with tempfile.TemporaryDirectory(prefix="phase8_monitor_live_rss_") as temp:
            completed, report = self.invoke_live(
                Path(temp), [sys.executable, "-c", "import time; time.sleep(30)"],
                cap=1, timeout=2, sample_interval=.03)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertEqual(report["primary_status"], "RESOURCE_LIMIT_RSS")
            self.assertEqual(report["earliest_observed_event"]["kind"],
                             "rss_limit")
            self.assertTrue(report["sigterm_sent"])
            self.assertTrue(report["recovery_gate_passed"])

    @unittest.skipUnless(Path("/proc/self/stat").is_file(), "requires Linux /proc")
    def test_live_rss_cutoff_does_not_require_terminated_child_output(self):
        with tempfile.TemporaryDirectory(prefix="phase8_monitor_rss_output_") as temp:
            root = Path(temp)
            missing = root / "completion.json"
            completed, report = self.invoke_live(
                root, [sys.executable, "-c", "import time; time.sleep(30)"],
                cap=1, timeout=2, sample_interval=.03,
                required_outputs=[missing])
            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertEqual(report["primary_status"], "RESOURCE_LIMIT_RSS")
            self.assertFalse(report["required_outputs_landed"])
            self.assertNotIn("required_output_missing_or_empty",
                             report["unexpected_reasons"])
            self.assertTrue(report["recovery_gate_passed"])

    @unittest.skipUnless(Path("/proc/self/stat").is_file(), "requires Linux /proc")
    def test_live_vmstat_helper_early_exit_is_unexpected_and_cleans_child(self):
        with tempfile.TemporaryDirectory(prefix="phase8_monitor_helper_exit_") as temp:
            completed, report = self.invoke_live(
                Path(temp), [sys.executable, "-c", "import time; time.sleep(30)"],
                timeout=2, sample_interval=.03,
                extra_args=["--vmstat-binary", "/bin/false"])
            self.assertEqual(completed.returncode, 2, completed.stderr)
            self.assertEqual(report["primary_status"], "FAILED_UNEXPECTED")
            self.assertIn("vmstat_helper_exited", report["unexpected_reasons"])
            self.assertTrue(report["vmstat_stopped"])
            self.assertTrue(report["recovery_gate_passed"])

    @unittest.skipUnless(Path("/proc/self/stat").is_file(), "requires Linux /proc")
    def test_live_subreaper_cleans_setsid_descendant_missed_between_samples(self):
        with tempfile.TemporaryDirectory(prefix="phase8_monitor_escape_") as temp:
            root = Path(temp)
            pid_file = root / "escaped-pid"
            code = (
                "import os,time\n"
                "from pathlib import Path\n"
                "pid=os.fork()\n"
                "if pid == 0:\n"
                " os.setsid()\n"
                f" Path({str(pid_file)!r}).write_text(str(os.getpid()))\n"
                " time.sleep(30)\n"
                " os._exit(0)\n"
                "time.sleep(.1)\n"
                "os._exit(0)\n"
            )
            escaped_pid = None
            try:
                completed, report = self.invoke_live(
                    root, [sys.executable, "-c", code],
                    timeout=.7, sample_interval=.5)
                escaped_pid = int(pid_file.read_text(encoding="utf-8"))
                self.assertEqual(completed.returncode, 2, completed.stderr)
                self.assertEqual(report["primary_status"], "FAILED_UNEXPECTED")
                self.assertIn("child_timeout",
                              {event["kind"] for event in report["events"]})
                self.assertIn(escaped_pid,
                              report["adopted_descendant_pids_detected"])
                self.assertFalse(Path(f"/proc/{escaped_pid}").exists())
                self.assertTrue(report["recovery_gate_passed"])
            finally:
                if escaped_pid is not None and Path(f"/proc/{escaped_pid}").exists():
                    try:
                        os.kill(escaped_pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    deadline = time.monotonic() + 1
                    while (Path(f"/proc/{escaped_pid}").exists() and
                           time.monotonic() < deadline):
                        time.sleep(.02)

    @unittest.skipUnless(Path("/proc/self/stat").is_file(), "requires Linux /proc")
    def test_live_delayed_fork_setsid_allocation_counts_toward_tree_cap(self):
        with tempfile.TemporaryDirectory(prefix="phase8_monitor_tree_rss_") as temp:
            root = Path(temp)
            pid_file = root / "escaped-memory-pid"
            code = (
                "import os,time\n"
                "from pathlib import Path\n"
                "time.sleep(.1)\n"
                "pid=os.fork()\n"
                "if pid == 0:\n"
                " os.setsid()\n"
                " block=bytearray(80*1024*1024)\n"
                " for offset in range(0,len(block),4096): block[offset]=1\n"
                f" Path({str(pid_file)!r}).write_text(str(os.getpid()))\n"
                " time.sleep(30)\n"
                " os._exit(0)\n"
                "os._exit(0)\n"
            )
            escaped_pid = None
            try:
                completed, report = self.invoke_live(
                    root, [sys.executable, "-c", code],
                    cap=20 * 1024**2, timeout=2, sample_interval=.5)
                escaped_pid = int(pid_file.read_text(encoding="utf-8"))
                self.assertIn(report["primary_status"],
                              {"RESOURCE_LIMIT_RSS", "RESOURCE_INVALID_SWAP"})
                self.assertNotEqual(report["primary_status"], "SUCCESS")
                self.assertGreaterEqual(report["maximum_process_tree_rss_bytes"],
                                        64 * 1024**2)
                self.assertIn(escaped_pid,
                              report["adopted_descendant_pids_detected"])
                self.assertFalse(Path(f"/proc/{escaped_pid}").exists())
                self.assertTrue(report["recovery_gate_passed"])
                expected_exit = (0 if report["primary_status"] ==
                                 "RESOURCE_LIMIT_RSS" else 3)
                self.assertEqual(completed.returncode, expected_exit,
                                 completed.stderr)
            finally:
                if escaped_pid is not None and Path(f"/proc/{escaped_pid}").exists():
                    try:
                        os.kill(escaped_pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass

    @unittest.skipUnless(Path("/proc/self/stat").is_file(), "requires Linux /proc")
    def test_live_proc_enumeration_failure_is_timestamped_and_cleans_child(self):
        with tempfile.TemporaryDirectory(prefix="phase8_monitor_proc_fail_") as temp:
            root = Path(temp)
            proc_link = root / "proc"
            empty_proc = root / "empty-proc"
            empty_proc.mkdir()
            proc_link.symlink_to("/proc", target_is_directory=True)
            pid_file = root / "pid"
            code = (
                "import os,time\n"
                "from pathlib import Path\n"
                f"Path({str(pid_file)!r}).write_text(str(os.getpid()))\n"
                "time.sleep(.1)\n"
                f"Path({str(proc_link)!r}).unlink()\n"
                f"Path({str(proc_link)!r}).symlink_to({str(empty_proc)!r}, "
                "target_is_directory=True)\n"
                "time.sleep(30)\n"
            )
            completed, report = self.invoke_live(
                root, [sys.executable, "-c", code], timeout=2,
                sample_interval=.5,
                extra_args=["--proc-root", str(proc_link)])
            pid = int(pid_file.read_text(encoding="utf-8"))
            self.assertEqual(completed.returncode, 2, completed.stderr)
            self.assertEqual(report["primary_status"], "FAILED_UNEXPECTED")
            failures = [event for event in report["events"]
                        if event["kind"] == "sampling_failure"]
            self.assertTrue(failures)
            self.assertIsInstance(failures[0]["monotonic_ns"], int)
            self.assertFalse(Path(f"/proc/{pid}").exists())
            self.assertIn("proc_sampling_failure", report["unexpected_reasons"])

    @unittest.skipUnless(Path("/proc/self/stat").is_file(), "requires Linux /proc")
    def test_live_recovery_proc_failure_prevents_next_child_gate(self):
        with tempfile.TemporaryDirectory(prefix="phase8_monitor_recovery_proc_live_") as temp:
            root = Path(temp)
            empty_proc = root / "empty-proc"
            empty_proc.mkdir()
            completed, report = self.invoke_live(
                root, [sys.executable, "-c", "import time; time.sleep(.1)"],
                timeout=2, sample_interval=.03,
                extra_args=["--recovery-proc-root", str(empty_proc)])
            self.assertEqual(completed.returncode, 2, completed.stderr)
            self.assertEqual(report["primary_status"], "FAILED_UNEXPECTED")
            self.assertFalse(report["recovery_gate_passed"])
            self.assertEqual(report["recovery_safe_sample_count"], 0)
            self.assertIn("proc_sampling_failure",
                          report["unexpected_reasons"])
            self.assertTrue(any(
                event["kind"] == "sampling_failure" and
                event["phase"] == "recovery"
                for event in report["events"]))

    @unittest.skipUnless(Path("/proc/self/stat").is_file(), "requires Linux /proc")
    def test_strict_process_permission_error_is_not_benign_disappearance(self):
        module = load_monitor_module()
        with tempfile.TemporaryDirectory(prefix="phase8_monitor_permission_") as temp:
            root = Path(temp)
            proc_root = root / "proc"
            blocked = root / "blocked"
            target = blocked / "123"
            proc_root.mkdir()
            target.mkdir(parents=True)
            (target / "stat").write_text("malformed\n", encoding="utf-8")
            (target / "status").write_text("VmSwap: 0 kB\n", encoding="utf-8")
            (proc_root / "123").symlink_to(target, target_is_directory=True)
            blocked.chmod(0)
            try:
                with self.assertRaises(module.ProcSnapshotError) as raised:
                    module.strict_proc_process(123, proc_root)
                self.assertIn("Permission", str(raised.exception))
            finally:
                blocked.chmod(0o700)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--monitor", required=True)
    return parser.parse_args()


if __name__ == "__main__":
    ARGS = parse_args()
    unittest.main(argv=["test_phase8_scalability_monitor.py"])
