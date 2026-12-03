#!/usr/bin/env python3
"""State-machine and evidence contracts for the Phase 8 scalability runner."""

import argparse
import csv
import errno
import hashlib
import importlib.util
import json
import math
import os
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
from pathlib import Path


def load_module(path: Path):
    spec = importlib.util.spec_from_file_location("phase8_scalability_runner", path)
    if spec is None or spec.loader is None:
        raise AssertionError("unable to load scalability runner")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


METHOD_LABELS = {
    "cell": "Cell-DSG", "hnsw": "HNSW-PF", "primary": "Primary-DSG",
    "winfilter-p1": "WinFilter-P1",
}
RATIOS = ("0.01", "0.08", "0.64")
TASK4_TUNING_BUDGETS = (
    (100, 100),
    (200, 100), (200, 200),
    (400, 100), (400, 200), (400, 400),
    (800, 100), (800, 200), (800, 400), (800, 800),
    (1600, 100), (1600, 200), (1600, 400), (1600, 800), (1600, 1600),
    (3200, 100), (3200, 200), (3200, 400), (3200, 800), (3200, 1600),
    (3200, 3200),
    (6400, 100), (6400, 200), (6400, 400), (6400, 800), (6400, 1600),
    (6400, 3200), (6400, 6400),
)


def file_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def write_analysis_pipeline_stub(path: Path, stage: str, exit_code: int = 0) -> None:
    path.write_text(f'''#!/usr/bin/env python3
import argparse, hashlib, json
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument("--result-root", type=Path, required=True)
p.add_argument("--step2-result-root")
p.add_argument("--reuse-audit")
p.add_argument("--source-root")
p.add_argument("--output", type=Path)
a=p.parse_args()
root=a.result_root
with (root.parent / "analysis-order.log").open("a", encoding="utf-8") as out:
    out.write("{stage}\\n")
if {exit_code}:
    raise SystemExit({exit_code})
stage="{stage}"
if stage == "aggregate":
    for name in (
        "per_run_results.csv", "recall_matched_results.csv",
        "fixed_budget_results.csv", "qualification_summary.csv",
        "resource_summary.csv", "scalability_summary.csv", "README.md",
    ):
        (root / name).write_text("fixture\\n", encoding="utf-8")
    (root / "analysis_audit.json").write_text("{{}}\\n", encoding="utf-8")
elif stage == "plot":
    plots=root / "plots"; plots.mkdir(exist_ok=True)
    for stem in (
        "diagnostic_scalability_qps", "diagnostic_scalability_rss",
        "diagnostic_scalability_index", "diagnostic_scalability_maintenance",
    ):
        for suffix in ("svg", "png", "pdf"):
            (plots / f"{{stem}}.{{suffix}}").write_text("plot\\n", encoding="utf-8")
    catalog={{}}
    for item in sorted(root.rglob("*")):
        if item.is_file() and item.name not in {{"checksums.json", "completion_status.json"}}:
            data=item.read_bytes()
            catalog[item.relative_to(root).as_posix()]={{
                "size":len(data), "sha256":hashlib.sha256(data).hexdigest()
            }}
    (root / "checksums.json").write_text(json.dumps(catalog), encoding="utf-8")
elif stage == "note":
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text("# measured note\\n", encoding="utf-8")
''', encoding="utf-8")


def write_complete_metrics(
    path: Path, method: str, seed: int, commit: str, scale: int
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = (
        "record_type", "method", "repeat_seed", "git_commit", "batch_index",
        "current_size", "range_ratio", "budget_mode", "query_mode", "query_count",
        "query_qps", "current_state_recall", "initial_size", "build_time_ms",
        "inserted_count", "total_maintenance_time_ms",
    )
    initial, batch = scale // 4, scale // 20
    common = {"method": method, "repeat_seed": seed, "git_commit": commit}
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerow({
            **common, "record_type": "build", "initial_size": initial,
            "build_time_ms": 1,
        })
        for batch_index in range(1, 16):
            writer.writerow({
                **common, "record_type": "maintenance", "batch_index": batch_index,
                "current_size": initial + batch * batch_index,
                "inserted_count": batch, "total_maintenance_time_ms": batch_index,
            })
        for batch_index in range(16):
            current_size = initial + batch * batch_index
            for ratio in RATIOS:
                for budget in ("fixed", "recall_matched"):
                    writer.writerow({
                        **common, "record_type": "query", "batch_index": batch_index,
                        "current_size": current_size, "range_ratio": ratio,
                        "budget_mode": budget,
                        "query_mode": "fresh" if method == "winfilter-p1" else "current",
                        "query_count": 1000, "query_qps": 1,
                        "current_state_recall": 0.99,
                    })
            if method == "cell":
                writer.writerow({
                    **common, "record_type": "cell_diagnostics",
                    "batch_index": batch_index, "current_size": current_size,
                })


def write_step2_fixture(
    root: Path, commit: str = "a" * 40, identity: dict | None = None
) -> str:
    identity = identity or {
        "dataset_sha256": "a" * 64, "query_sha256": "e" * 64,
        "attrs_sha256": "b" * 64, "initial_sha256": "f" * 64,
        "remaining_sha256": "1" * 64, "groundtruth_sha256": "c" * 64,
        "range_sha256": {ratio: "2" * 64 for ratio in RATIOS},
    }
    fields = (
        "Distribution", "Theta", "RepeatSeed", "Method", "RangeRatio",
        "FixedBudgetSearchEf", "FixedBudgetCandidatePoolSize",
        "FixedBudgetRecall", "FixedBudgetQPS", "RecallMatchedSearchEf",
        "RecallMatchedCandidatePoolSize", "ValidationTargetReached",
        "ValidationRecall", "RecallMatchedQPS", "TestAchievedRecall",
        "TestRecallQualified", "PeakRSSBytes", "WallTimeSeconds",
        "MaintenanceTimeMs", "IndexSizeBytes", "AverageTouchedCells",
        "FrozenExperimentCommit", "AttrsSha256", "GroundTruthSha256",
    )
    rows = []
    for seed in range(2025, 2030):
        for method, label in METHOD_LABELS.items():
            child = root / "child_runs" / "uniform" / f"seed_{seed}" / method
            write_json(child / "completion_status.json", {"completion_status": "SUCCESS"})
            write_json(child / "run_config.json", {
                "format_version": 2, "result_schema_version": "phase7-online-v1",
                "git_commit": commit, "repeat_seeds": [seed], "methods": [method],
                "final_size": 100_000, "checkpoint_sizes": list(range(25_000, 100_001, 5_000)),
                "range_ratios": [0.01, 0.08, 0.64],
                "budget_modes": ["fixed", "recall_matched"],
                "test_query_count": 1000, "fixed_search_ef": 200,
                "fixed_candidate_pool_size": 100,
                "dataset_sha256": identity["dataset_sha256"],
                "query_sha256": identity["query_sha256"],
                "attrs_sha256": identity["attrs_sha256"],
                "initial_sha256": identity["initial_sha256"],
                "remaining_sha256": identity["remaining_sha256"],
                "groundtruth_sha256": identity["groundtruth_sha256"],
            })
            write_json(child / "workload" / "workload_manifest.json", {
                "test_query_ids": list(range(1000)),
                "validation_query_ids": list(range(1000, 1200)),
                "range_sha256": identity["range_sha256"],
            })
            summary_fields = (
                "method", "repeat_seed", "range_ratio", "budget_mode",
                "search_ef", "candidate_pool_size", "target_reached",
                "query_qps", "current_state_recall", "current_size",
            )
            summary_rows = []
            for ratio_index, ratio in enumerate(RATIOS):
                fixed_qps = str(1000 + seed + ratio_index)
                matched_qps = str(2000 + seed + ratio_index)
                common = {
                    "Distribution": "Uniform", "Theta": "", "RepeatSeed": seed,
                    "Method": label, "RangeRatio": ratio,
                    "FixedBudgetSearchEf": 200, "FixedBudgetCandidatePoolSize": 100,
                    "FixedBudgetRecall": "0.99", "FixedBudgetQPS": fixed_qps,
                    "RecallMatchedSearchEf": 100, "RecallMatchedCandidatePoolSize": 100,
                    "ValidationTargetReached": "True", "ValidationRecall": "0.99",
                    "RecallMatchedQPS": matched_qps, "TestAchievedRecall": "0.99",
                    "TestRecallQualified": "True", "PeakRSSBytes": 10,
                    "WallTimeSeconds": 1, "MaintenanceTimeMs": 2,
                    "IndexSizeBytes": 3, "AverageTouchedCells": 4,
                    "FrozenExperimentCommit": commit,
                    "AttrsSha256": identity["attrs_sha256"],
                    "GroundTruthSha256": identity["groundtruth_sha256"],
                }
                rows.append(common)
                summary_rows.extend((
                    {
                        "method": method, "repeat_seed": seed, "range_ratio": ratio,
                        "budget_mode": "fixed", "search_ef": 200,
                        "candidate_pool_size": 100, "target_reached": "True",
                        "query_qps": fixed_qps, "current_state_recall": "0.99",
                        "current_size": 100_000,
                    },
                    {
                        "method": method, "repeat_seed": seed, "range_ratio": ratio,
                        "budget_mode": "recall_matched", "search_ef": 100,
                        "candidate_pool_size": 100, "target_reached": "True",
                        "query_qps": matched_qps, "current_state_recall": "0.99",
                        "current_size": 100_000,
                    },
                ))
            summary = child / "aggregated" / "final_checkpoint_summary.csv"
            summary.parent.mkdir(parents=True, exist_ok=True)
            with summary.open("w", newline="", encoding="utf-8") as output:
                writer = csv.DictWriter(output, fieldnames=summary_fields)
                writer.writeheader()
                writer.writerows(summary_rows)
            selected = child / "tuning" / "selected_params.csv"
            selected.parent.mkdir(parents=True, exist_ok=True)
            selected.write_text(
                "method,range_ratio,search_ef,candidate_pool_size,target_reached\n"
                + "".join(f"{method},{ratio},100,100,true\n" for ratio in RATIOS),
                encoding="utf-8",
            )
            write_complete_metrics(
                child / "raw" / "checkpoint_metrics.csv",
                method, seed, commit, 100_000,
            )
    per_run = root / "per_run_results.csv"
    root.mkdir(parents=True, exist_ok=True)
    with per_run.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    write_json(root / "manifest.json", {
        "aggregate_status": "SUCCESS", "actual_child_count": 20,
        "children": [
            {
                "distribution": "Uniform", "theta": None, "seed": seed,
                "method": method, "status": "SUCCESS",
                "result_path": f"child_runs/uniform/seed_{seed}/{method}",
                "monitor_path": f"monitoring/uniform_seed_{seed}_{method}.json",
            }
            for seed in range(2025, 2030) for method in METHOD_LABELS
        ],
    })
    write_json(root / "completion_status.json", {
        "completion_status": "SUCCESS", "failure_count": 0,
        "successful_child_count": 20,
    })
    catalog = {}
    relevant = [
        path for path in root.rglob("*") if path.is_file()
        and path.name not in {"checksums.json", "completion_status.json"}
    ]
    for path in sorted(relevant):
        catalog[path.relative_to(root).as_posix()] = file_digest(path)
    write_json(root / "checksums.json", catalog)
    return file_digest(root / "checksums.json")


def write_scale_and_shared_fixture(module, scale_root: Path, shared_root: Path) -> dict:
    scale_root.mkdir(parents=True)
    query = scale_root / "query.bin"
    query.write_bytes(b"query-fixture")
    identity_100k = {}
    for scale in module.ALL_SCALES:
        slug = module.scale_slug(scale)
        initial, batch = module.SCHEDULES[scale]
        scale_dir = scale_root / slug
        shared = shared_root / slug
        scale_dir.mkdir(parents=True)
        (shared / "ranges").mkdir(parents=True)
        artifacts = {}
        hashes = {}
        for key, filename in {
            "data": "data.bin", "attributes": "attributes.bin",
            "initial_labels": "initial_labels.bin",
            "remaining_labels": "remaining_labels.bin",
            "dynamic_split": "dynamic_split.txt",
        }.items():
            path = scale_dir / filename
            path.write_bytes(f"{slug}:{key}".encode())
            digest_value = file_digest(path)
            artifacts[key] = {"bytes": path.stat().st_size, "sha256": digest_value}
            hashes[key] = digest_value
        write_json(scale_dir / "scale_manifest.json", {
            "format_version": 1, "count": scale, "dimension": 128,
            "schedule": {"initial_size": initial, "batch_size": batch, "split_seed": 2025},
            "common_query": {"bytes": query.stat().st_size, "sha256": file_digest(query)},
            "artifacts": artifacts,
        })
        range_hashes = {}
        for ratio in RATIOS:
            filename = (
                f"range_{round(float(ratio) * 100):02d}pct_top10_"
                f"q1200_N{scale}_A3_ranges.bin"
            )
            range_path = shared / "ranges" / filename
            range_path.write_bytes(f"{slug}:{ratio}".encode())
            range_hashes[ratio] = file_digest(range_path)
        prefixes = [initial + batch * index for index in range(16)]
        odgt = shared / "online_groundtruth.odgt"
        with odgt.open("wb") as output:
            output.write(struct.pack(
                "<IIQIIIIIIIIQ", 0x5447444F, 1, scale, 128, 3, 1200,
                1000, 200, 10, 3, 16, 57_600,
            ))
            output.write(struct.pack("<3d", 0.01, 0.08, 0.64))
            output.write(struct.pack("<16Q", *prefixes))
            for prefix in prefixes:
                for ratio in (0.01, 0.08, 0.64):
                    for query_id in range(1200):
                        output.write(struct.pack(
                            "<IIdQQI", query_id,
                            1 if query_id < 1000 else 2,
                            ratio, prefix, 0, 0,
                        ))
        common = {
            "test_query_ids": list(range(1000)),
            "validation_query_ids": list(range(1000, 1200)),
        }
        workload = {
            **common, "format_version": 2, "range_reference_mode": "generate",
            "range_generation_mode": "distribution_matched", "point_count": scale,
            "used_query_count": 1200, "active_final_size": scale,
            "batch_count": 15, "seed": 2025, "range_sha256": range_hashes,
            "dataset_sha256": hashes["data"], "query_sha256": file_digest(query),
            "attrs_sha256": hashes["attributes"],
            "initial_sha256": hashes["initial_labels"],
            "remaining_sha256": hashes["remaining_labels"],
        }
        write_json(shared / "workload_manifest.json", workload)
        write_json(shared / "query_split.json", common)
        write_json(shared / "groundtruth_manifest.json", {
            "format_version": 1, "scale_n": scale, "scale_slug": slug,
            "prefix_sizes": prefixes, "prefix_count": 16, "record_count": 57_600,
            "predicate_count": 3600, "counteligible_recomputations": 3600,
            "distance": "squared_l2", "groundtruth_sha256": file_digest(odgt),
        })
        semantic_identity = {
            "format_version": 1, "scale_n": scale, "scale_slug": slug,
            "initial_size": initial, "batch_size": batch, "batch_count": 15,
            "query_count": 1200, "test_query_count": 1000,
            "validation_query_count": 200, "query_k": 10, "seed": 2025,
            "data_sha256": hashes["data"], "query_sha256": file_digest(query),
            "attrs_sha256": hashes["attributes"],
            "initial_sha256": hashes["initial_labels"],
            "remaining_sha256": hashes["remaining_labels"],
            "split_sidecar_sha256": hashes["dynamic_split"],
            "range_sha256": range_hashes,
        }
        catalog = module.checksum_tree(shared)
        write_json(shared / "checksums.json", catalog)
        write_json(shared / "completion_status.json", {
            "completion_status": "SUCCESS", "identity": semantic_identity,
            "checksum_catalog_sha256": file_digest(shared / "checksums.json"),
        })
        for path in shared.rglob("*"):
            if path.is_file():
                path.chmod(path.stat().st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
        if scale == 100_000:
            identity_100k = {
                "dataset_sha256": hashes["data"], "query_sha256": file_digest(query),
                "attrs_sha256": hashes["attributes"],
                "initial_sha256": hashes["initial_labels"],
                "remaining_sha256": hashes["remaining_labels"],
                "groundtruth_sha256": file_digest(odgt), "range_sha256": range_hashes,
            }
    return identity_100k


def realistic_monitor(status: str, cap: int) -> dict:
    event = None
    exit_code = 0
    child_exit = 0
    signals = []
    if status == "RESOURCE_LIMIT_RSS":
        event = {
            "kind": "rss_limit", "classification": status,
            "monotonic_ns": 10, "rss_bytes": cap + 1, "rss_cap_bytes": cap,
        }
        child_exit = -15
        signals = [{"signal": "SIGTERM", "scope": "tracked_tree", "monotonic_ns": 11}]
    elif status == "RESOURCE_INVALID_SWAP":
        event = {
            "kind": "process_swap", "classification": status,
            "monotonic_ns": 10, "process_group_swap_bytes": 4096,
        }
        exit_code = 3
        child_exit = -15
        signals = [{"signal": "SIGTERM", "scope": "tracked_tree", "monotonic_ns": 11}]
    elif status == "FAILED_UNEXPECTED":
        event = {
            "kind": "child_crash", "classification": status,
            "monotonic_ns": 10, "child_exit_status": 9,
        }
        exit_code = 2
        child_exit = 9
    events = [] if event is None else [event]
    process_rss = cap + 1 if status == "RESOURCE_LIMIT_RSS" else 100
    process_swap = 4096 if status == "RESOURCE_INVALID_SWAP" else 0
    process = {
        "pid": 40, "ppid": 1, "pgid": 40, "starttime_ticks": 100,
        "state": "S", "status": "S", "command": "child",
        "rss_bytes": process_rss, "vm_swap_bytes": process_swap,
    }
    environment_process = {
        key: process[key] for key in (
            "pid", "ppid", "pgid", "starttime_ticks", "state", "command"
        )
    }
    recovery_samples = [
        {
            "monotonic_ns": 20, "mem_available_bytes": cap + 1024**3,
            "global_vmstat_available": True, "cgroup_swap_available": True,
            "swap_unchanged": True, "available_memory_safe": True,
            "process_sampling_safe": True, "group_pids": [],
            "descendant_pids": [], "safe_streak": 1,
        },
        {
            "monotonic_ns": 30, "mem_available_bytes": cap + 1024**3,
            "global_vmstat_available": True, "cgroup_swap_available": True,
            "swap_unchanged": True, "available_memory_safe": True,
            "process_sampling_safe": True, "group_pids": [],
            "descendant_pids": [], "safe_streak": 2,
        },
    ]
    return {
        "primary_status": status, "primary_event": event,
        "earliest_observed_event": event,
        "chronological_primary_status": status,
        "events": events, "secondary_evidence": [],
        "rss_cap_bytes": cap, "rss_limit_scope": "start_time_qualified_tracked_child_tree",
        "maximum_process_group_rss_bytes": process_rss,
        "maximum_process_tree_rss_bytes": process_rss,
        "last_process_group_rss_bytes": process_rss,
        "last_process_tree_rss_bytes": process_rss,
        "swap_evidence": {
            "process_tree": {
                "maximum_vm_swap_bytes": 4096 if "SWAP" in status else 0,
                "last_vm_swap_bytes": 4096 if "SWAP" in status else 0,
                "authoritative": True,
            },
            "global_vmstat": {
                "initial_available": True, "last_available": True,
                "initial_pswpin_pages": 0, "initial_pswpout_pages": 0,
                "last_pswpin_pages": 0, "last_pswpout_pages": 0,
                "pswpin_delta_pages": 0, "pswpout_delta_pages": 0,
            },
            "cgroup": {
                "initially_available": True, "last_available": True,
                "initial_swap_bytes": 0, "maximum_swap_bytes": 0,
                "last_swap_bytes": 0,
            },
        },
        "signals": signals, "sigterm_sent": bool(signals), "sigkill_sent": False,
        "child_exit_status": child_exit, "required_outputs_landed": status == "SUCCESS",
        "required_outputs": ["completion_status.json"],
        "child_launch_attempted": True,
        "process_group_exited": True, "descendants_exited": True,
        "remaining_group_pids": [], "remaining_descendant_pids": [],
        "surviving_descendant_pids_detected": [],
        "vmstat_stopped": True, "monitor_helpers_stopped": True,
        "recovery_gate_passed": True, "recovery_floor_bytes": cap,
        "recovery_safe_sample_count": 2,
        "recovery_samples_used": 2, "recovery_samples": recovery_samples,
        "process_snapshots": [{
            "monotonic_ns": 10, "phase": "child", "processes": [process]
        }],
        "environment_process_snapshots": {
            "before": [environment_process], "after": [environment_process]
        },
        "monitor_exit_code": exit_code,
        "unexpected_reasons": ["child_crash"] if status == "FAILED_UNEXPECTED" else [],
        "cleanup_errors": [],
    }


def complete_task4_records(expected: dict) -> list[dict]:
    method, seed, commit, scale = (
        expected["method"], expected["seed"], expected["frozen_commit"],
        expected["scale"],
    )
    initial, batch = scale // 4, scale // 20
    common = {
        "method": method, "repeat": 1, "repeat_seed": seed,
        "git_commit": commit,
    }
    records = [{
        **common, "record_type": "build", "initial_size": initial,
        "build_time_ms": 1.0, "initial_index_size_bytes": 1,
    }]
    for index in range(1, 16):
        winfilter = method == "winfilter-p1"
        records.append({
            **common, "record_type": "maintenance", "batch_index": index,
            "current_size": initial + batch * index, "inserted_count": batch,
            "rebuilt": winfilter, "insert_time_ms": 1.0,
            "rebuild_time_ms": 1.0 if winfilter else 0.0,
            "delta_append_time_ms": 0.0, "total_maintenance_time_ms": 1.0,
            "brute_to_dsg_transition_count": 0, "delta_buffer_size": 0,
            "rebuild_count": index + 1 if winfilter else 0,
        })
    for index in range(16):
        current = initial + batch * index
        for ratio in (0.01, 0.08, 0.64):
            for budget in ("fixed", "recall_matched"):
                records.append({
                    **common, "record_type": "query", "batch_index": index,
                    "current_size": current, "last_rebuilt_size": current,
                    "range_ratio": ratio, "budget_mode": budget,
                    "query_mode": "fresh" if method == "winfilter-p1" else "current",
                    "search_ef": 200 if budget == "fixed" else 100,
                    "candidate_pool_size": 100, "target_reached": True,
                    "query_count": 1000, "query_time_ms": 1.0,
                    "query_qps": 1000.0 + index, "current_state_recall": 0.99,
                    "snapshot_index_recall": 0.99, "complete_query_ratio": 1.0,
                    "legacy_complete_query_ratio": 1.0,
                    "incomplete_query_count": 0,
                    "legacy_incomplete_query_count": 0,
                    "avg_candidate_count": 100.0, "avg_returned_count": 10.0,
                    "visible_data_ratio": 1.0, "freshness_loss": 0.0,
                    "current_gt_new_item_fraction": 0.0,
                    "new_item_hit_ratio": None, "delta_scanned_labels": 0,
                    "delta_scan_time_ms": 0.0, "avg_candidates": 100.0,
                    "candidates_p50": 100.0, "candidates_p90": 100.0,
                    "avg_touched_cells": 1.0 if method == "cell" else None,
                    "touched_cells_p50": 1.0 if method == "cell" else None,
                    "touched_cells_p90": 1.0 if method == "cell" else None,
                })
        if method == "cell":
            records.append({
                **common, "record_type": "cell_diagnostics", "batch_index": index,
                "current_size": current, "total_cells": 1, "non_empty_cells": 1,
                "dsg_cells": 0, "exact_list_cells": 1,
                "average_cell_size": float(current), "minimum_cell_size": current,
                "maximum_cell_size": current, "cell_size_p50": float(current),
                "cell_size_p90": float(current), "cell_size_p99": float(current),
                "brute_to_dsg_transition_count": 0, "index_size_bytes": 1,
                "indexed_label_count": current,
                "cell_occupancy": [{
                    "cell_id": 0, "cell_size": current,
                    "representation": "exact_list",
                }],
            })
    return records


def write_complete_task4_outputs(child: Path, expected: dict) -> None:
    repo = Path(__file__).resolve().parents[2]
    collector = load_module(
        repo / "scripts/multi_attr/experiments/collect_phase61_online_dynamic.py"
    )
    aggregator = load_module(repo / "analysis/phase61/aggregate_online_dynamic.py")
    records = complete_task4_records(expected)
    raw_method = child / "raw" / "repeat_01" / f"{expected['method']}.jsonl"
    raw_method.parent.mkdir(parents=True, exist_ok=True)
    raw_method.write_text(
        "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in records),
        encoding="utf-8",
    )
    write_json(Path(str(raw_method) + ".manifest.json"), {
        "method": expected["method"], "repeat": 1,
        "repeat_seed": expected["seed"], "git_commit": expected["frozen_commit"],
        "output_sha256": file_digest(raw_method),
        "dataset_sha256": "1" * 64, "query_sha256": "2" * 64,
        "attrs_sha256": "3" * 64, "initial_sha256": "4" * 64,
        "remaining_sha256": "5" * 64,
        "groundtruth_sha256": expected.get("groundtruth_sha256", "d" * 64),
    })
    collector.atomic_collect(
        records, child / "raw/checkpoint_metrics.csv",
        child / "raw/checkpoint_metrics.jsonl",
    )

    tune_method = "winfilter" if expected["method"] == "winfilter-p1" else expected["method"]
    tuning = child / "tuning"
    tuning.mkdir(parents=True)
    (tuning / "all_trials.csv").write_text(
        "method,range_ratio,search_ef,candidate_pool_size,trial_repeat,"
        "recall,complete_query_ratio,query_qps,query_time_ms\n"
        + "".join(
            f"{tune_method},{ratio},{ef},{pool},{repeat},0.99,1,"
            f"{100000 - ef - pool},1\n"
            for ef, pool in TASK4_TUNING_BUDGETS
            for ratio in RATIOS for repeat in (1, 2, 3)
        ), encoding="utf-8",
    )
    (tuning / "selected_params.csv").write_text(
        "method,range_ratio,search_ef,candidate_pool_size,target_reached\n"
        + "".join(f"{tune_method},{ratio},100,100,true\n" for ratio in RATIOS),
        encoding="utf-8",
    )
    write_json(tuning / "selected_params.json", [{
        "method": tune_method, "ratio": ratio, "ef": 100, "pool": 100,
        "median_recall": "0.99", "median_complete": "1",
        "median_qps": "99800", "target_reached": True,
    } for ratio in RATIOS])
    (tuning / "tuning_report.md").write_text("# complete tuning evidence\n", encoding="utf-8")
    (child / "trial_budgets.csv").write_text(
        "search_ef,candidate_pool_size\n"
        + "".join(f"{ef},{pool}\n" for ef, pool in TASK4_TUNING_BUDGETS),
        encoding="utf-8",
    )
    aggregator.run(child)


def write_signed_child(module, child: Path, expected: dict, monitor_path: Path) -> None:
    write_json(child / "completion_status.json", {"completion_status": "SUCCESS"})
    write_json(child / "run_config.json", {
        "format_version": 2, "result_schema_version": "phase7-online-v1",
        "git_commit": expected["frozen_commit"],
        "raw_record_git_commit": expected["frozen_commit"],
        "repeat_seeds": [expected["seed"]],
        "raw_record_repeat_seeds": [expected["seed"]],
        "methods": [expected["method"]], "final_size": expected["scale"],
        "initial_size": expected["scale"] // 4,
        "batch_size": expected["scale"] // 20,
        "checkpoint_sizes": list(range(
            expected["scale"] // 4, expected["scale"] + 1,
            expected["scale"] // 20,
        )),
        "range_ratios": [0.01, 0.08, 0.64],
        "budget_modes": ["fixed", "recall_matched"],
        "fixed_search_ef": 200, "fixed_candidate_pool_size": 100,
        "test_query_count": 1000,
        "dataset": f"sift{expected['scale']}",
        "query_split_sha256": "6" * 64,
        "dataset_sha256": "1" * 64, "query_sha256": "2" * 64,
        "attrs_sha256": "3" * 64, "initial_sha256": "4" * 64,
        "remaining_sha256": "5" * 64,
        "workload_manifest_sha256": expected["workload_manifest_sha256"],
        "groundtruth_sha256": expected.get("groundtruth_sha256", "d" * 64),
    })
    write_json(child / "workload_reference.json", {
        "source": expected["shared_source"],
        "workload_manifest_sha256": expected["workload_manifest_sha256"],
        "checksum_catalog_sha256": expected["checksum_catalog_sha256"],
        "groundtruth_sha256": expected.get("groundtruth_sha256", "d" * 64),
    })
    write_complete_task4_outputs(child, expected)
    required_payloads = {
        "config.yaml": "mode: formal\n",
        "environment.json": "{}\n",
        "resource_preflight.json": "{}\n",
    }
    for relative, contents in required_payloads.items():
        path = child / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(contents, encoding="utf-8")
    module.seal_child_result(child, expected)
    write_json(monitor_path, realistic_monitor("SUCCESS", expected["rss_cap_bytes"]))


class Phase8ScalabilityRunnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.module = load_module(Path(ARGS.runner))

    def test_exact_protocol_and_method_scale_continuation(self) -> None:
        module = self.module
        self.assertEqual(module.METHODS, ("cell", "hnsw", "primary", "winfilter-p1"))
        self.assertEqual(module.SCALES, (250_000, 500_000, 1_000_000))
        self.assertEqual(module.SEEDS, (2025, 2026, 2027, 2028, 2029))
        pilot = {
            ("cell", 250_000): "SUCCESS",
            ("cell", 500_000): "FAILED_UNEXPECTED",
        }
        self.assertTrue(module.formal_allowed(pilot, "cell", 250_000))
        self.assertFalse(module.formal_allowed(pilot, "cell", 500_000))
        self.assertFalse(module.formal_allowed(pilot, "cell", 1_000_000))

    def test_pilot_is_scale_then_method_and_requires_prior_scale_success(self) -> None:
        statuses = {
            ("cell", 250_000): "SUCCESS",
            ("hnsw", 250_000): "FAILED_UNEXPECTED",
            ("primary", 250_000): "SUCCESS",
            ("winfilter-p1", 250_000): "RESOURCE_LIMIT_RSS",
            ("cell", 500_000): "SUCCESS",
            ("primary", 500_000): "SUCCESS",
        }
        self.assertEqual(
            self.module.pilot_coordinates(statuses),
            [
                ("cell", 250_000, 2025),
                ("hnsw", 250_000, 2025),
                ("primary", 250_000, 2025),
                ("winfilter-p1", 250_000, 2025),
                ("cell", 500_000, 2025),
                ("primary", 500_000, 2025),
                ("cell", 1_000_000, 2025),
                ("primary", 1_000_000, 2025),
            ],
        )

    def test_online_pilot_scheduler_unlocks_next_scale_after_success(self) -> None:
        statuses = {}
        outcomes = {
            ("hnsw", 250_000): "FAILED_UNEXPECTED",
            ("winfilter-p1", 500_000): "RESOURCE_LIMIT_RSS",
        }
        observed = []
        while True:
            coordinate = self.module.next_pilot_coordinate(statuses)
            if coordinate is None:
                break
            method, scale, seed = coordinate
            observed.append(coordinate)
            statuses[(method, scale)] = outcomes.get((method, scale), "SUCCESS")
        self.assertEqual(
            observed,
            [
                *( (method, 250_000, 2025) for method in self.module.METHODS ),
                ("cell", 500_000, 2025),
                ("primary", 500_000, 2025),
                ("winfilter-p1", 500_000, 2025),
                ("cell", 1_000_000, 2025),
                ("primary", 1_000_000, 2025),
            ],
        )

    def test_formal_is_method_then_scale_then_nonpilot_seed(self) -> None:
        pilot = {
            ("cell", 250_000): "SUCCESS",
            ("cell", 500_000): "SUCCESS",
            ("hnsw", 250_000): "SUCCESS",
        }
        self.assertEqual(
            self.module.formal_coordinates(pilot),
            [
                *(('cell', 250_000, seed) for seed in range(2026, 2030)),
                *(('cell', 500_000, seed) for seed in range(2026, 2030)),
                *(('hnsw', 250_000, seed) for seed in range(2026, 2030)),
            ],
        )

    def test_rss_limit_marks_same_scale_remaining_and_all_larger(self) -> None:
        rows = self.module.apply_resource_cutoff("winfilter-p1", 250_000, 2025)
        self.assertEqual(
            rows[(250_000, 2026)]["Status"],
            "NOT_ATTEMPTED_AFTER_RESOURCE_LIMIT",
        )
        self.assertEqual(
            rows[(1_000_000, 2029)]["BlockedBy"],
            "winfilter-p1/250k/seed2025",
        )
        self.assertFalse(rows[(500_000, 2028)]["Attempted"])
        self.assertEqual(rows[(500_000, 2028)]["ResultSource"], "resource_cutoff")

    def test_formal_rss_cutoff_never_overwrites_completed_pilots(self) -> None:
        matrix = self.module.initial_state_matrix()
        for scale in self.module.SCALES:
            self.module.record_attempt_result(
                matrix, ("winfilter-p1", scale, 2025), "SUCCESS",
                f"{self.module.scale_slug(scale)}/pilot-monitor.json",
            )
        self.module.record_attempt_result(
            matrix, ("winfilter-p1", 250_000, 2026),
            "RESOURCE_LIMIT_RSS", "250k/formal-monitor.json",
        )
        for scale in self.module.SCALES:
            row = matrix[("winfilter-p1", scale, 2025)]
            self.assertEqual(row["Status"], "SUCCESS")
            self.assertTrue(row["Attempted"])
            self.assertIn("pilot-monitor", row["EvidencePath"])
        self.assertEqual(
            matrix[("winfilter-p1", 500_000, 2026)]["Status"],
            "NOT_ATTEMPTED_AFTER_RESOURCE_LIMIT",
        )

    def test_swap_invalid_pauses_globally_without_cutoff_rows(self) -> None:
        matrix = self.module.initial_state_matrix()
        coordinate = ("cell", 250_000, 2025)
        self.module.record_attempt_result(
            matrix,
            coordinate,
            "RESOURCE_INVALID_SWAP",
            "attempts/250k/cell/seed2025/attempt-0001/monitor_report.json",
        )
        self.assertEqual(matrix[coordinate]["Status"], "RESOURCE_INVALID_SWAP")
        self.assertFalse(any(
            row["Status"] == "NOT_ATTEMPTED_AFTER_RESOURCE_LIMIT"
            for row in matrix.values()
        ))
        self.assertTrue(self.module.globally_paused(matrix))
        self.assertIsNone(self.module.select_next_coordinate("pilot", matrix))
        self.assertIsNone(self.module.select_next_coordinate("formal", matrix))

    def test_every_coordinate_has_explicit_state_fields(self) -> None:
        matrix = self.module.initial_state_matrix()
        self.assertEqual(len(matrix), 4 * 4 * 5)
        self.assertEqual(
            set(matrix),
            {
                (method, scale, seed)
                for method in self.module.METHODS
                for scale in (100_000, *self.module.SCALES)
                for seed in self.module.SEEDS
            },
        )
        for row in matrix.values():
            self.assertEqual(
                set(row),
                {
                    "Scale", "ScaleSlug", "Method", "Seed", "Status",
                    "Attempted", "ResultSource", "BlockedBy", "EvidencePath",
                },
            )

    def test_memtotal_is_read_once_and_cap_is_immutable(self) -> None:
        calls = []

        def changing_reader() -> int:
            calls.append(None)
            return (40 if len(calls) == 1 else 24) * 1024**3

        with tempfile.TemporaryDirectory(prefix="phase8-cap-") as temp:
            root = Path(temp)
            first = self.module.freeze_safe_child_cap(
                root / "cap_identity_manifest.json", changing_reader, "a" * 40
            )
            second = self.module.freeze_safe_child_cap(
                root / "cap_identity_manifest.json", changing_reader, "a" * 40
            )
            self.assertEqual(first, 28 * 1024**3)
            self.assertEqual(second, first)
            self.assertEqual(len(calls), 1)

    def test_cap_and_frozen_commit_mismatch_refuse_resume(self) -> None:
        with tempfile.TemporaryDirectory(prefix="phase8-cap-resume-") as temp:
            path = Path(temp) / "cap_identity_manifest.json"
            self.module.freeze_safe_child_cap(path, lambda: 40 * 1024**3, "a" * 40)
            payload = json.loads(path.read_text(encoding="utf-8"))
            payload["safe_child_rss_cap_bytes"] -= 1
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "cap identity"):
                self.module.freeze_safe_child_cap(path, lambda: 40 * 1024**3, "a" * 40)
            payload["safe_child_rss_cap_bytes"] += 1
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "frozen commit"):
                self.module.freeze_safe_child_cap(path, lambda: 40 * 1024**3, "b" * 40)

    def test_config_requires_all_frozen_constants(self) -> None:
        values = {
            **{key: str(value) for key, value in self.module.FROZEN_CONSTANTS.items()},
            **{
                key: str(value)
                for key, value in self.module.CHILD_PROTOCOL_CONSTANTS.items()
            },
            "BUILD_DIR": "/build",
            "STEP2_FROZEN_COMMIT": "a" * 40,
            "STEP2_CHECKSUMS_SHA256": "b" * 64,
        }
        values["OMP_NUM_THREADS"] = "7"
        with self.assertRaisesRegex(ValueError, "OMP_NUM_THREADS"):
            self.module.validate_config_values(values)
        values["OMP_NUM_THREADS"] = "8"
        self.assertEqual(self.module.validate_config_values(values)["QUERY_NUM"], "1200")

    def test_reuse_audit_one_mismatch_blocks_and_ten_pass_imports_per_seed(self) -> None:
        with tempfile.TemporaryDirectory(prefix="phase8-reuse-") as temp:
            root = Path(temp)
            canonical = root / "step2" / "per_run_results.csv"
            canonical.parent.mkdir()
            with canonical.open("w", newline="", encoding="utf-8") as output:
                writer = csv.DictWriter(
                    output,
                    fieldnames=("Distribution", "RepeatSeed", "Method", "RangeRatio"),
                )
                writer.writeheader()
                for seed in range(2025, 2030):
                    for method in ("Cell-DSG", "HNSW-PF", "Primary-DSG", "WinFilter-P1"):
                        writer.writerow({
                            "Distribution": "Uniform", "RepeatSeed": seed,
                            "Method": method, "RangeRatio": "0.01",
                        })
            checks = [
                {"name": name, "passed": True, "canonical_source_paths": [str(canonical)]}
                for name in self.module.REUSE_CHECK_NAMES
            ]
            failed = [dict(item) for item in checks]
            failed[3]["passed"] = False
            audit = self.module.audit_100k_reuse(failed)
            self.assertEqual(audit["pass_count"], 9)
            self.assertFalse(audit["reuse_allowed"])

            result_root = root / "result"
            matrix = self.module.initial_state_matrix()
            audit = self.module.import_step2_uniform_rows(
                result_root, canonical, checks, matrix
            )
            self.assertEqual(audit["pass_count"], 10)
            self.assertTrue(audit["reuse_allowed"])
            self.assertEqual(len(audit["canonical_source_paths"]), 1)
            self.assertFalse((result_root / "child_runs" / "100k").exists())
            self.assertEqual(
                matrix[("cell", 100_000, 2025)]["ResultSource"],
                "phase8_step2_uniform_reuse",
            )
            self.assertFalse(matrix[("cell", 100_000, 2025)]["Attempted"])
            self.assertTrue((result_root / "imports" / "100k_uniform_per_seed.csv").is_file())

    def test_authenticated_step2_requires_60_unique_reconciled_uniform_rows(self) -> None:
        with tempfile.TemporaryDirectory(prefix="phase8-step2-auth-") as temp:
            root = Path(temp)
            catalog_sha = write_step2_fixture(root)
            authenticated = self.module.authenticate_step2_uniform(
                root, catalog_sha, "a" * 40
            )
            self.assertEqual(len(authenticated["rows"]), 60)
            self.assertEqual(len(authenticated["coordinates"]), 60)
            self.assertEqual(authenticated["catalog_sha256"], catalog_sha)
            catalog = json.loads((root / "checksums.json").read_text(encoding="utf-8"))
            self.assertNotIn("completion_status.json", catalog)
            self.assertNotIn(
                "child_runs/uniform/seed_2025/cell/completion_status.json", catalog
            )

    def test_real_step2_tree_authenticates_read_only_when_present(self) -> None:
        root = (
            Path(__file__).resolve().parents[2]
            / "results/phase8-distribution-formal-001"
        )
        if not root.is_dir():
            self.skipTest("ignored canonical Step 2 result tree is absent")
        catalog_path = root / "checksums.json"
        before = (catalog_path.stat().st_mtime_ns, file_digest(catalog_path))
        config = json.loads((
            root / "child_runs/uniform/seed_2025/cell/run_config.json"
        ).read_text(encoding="utf-8"))
        authenticated = self.module.authenticate_step2_uniform(
            root, before[1], config["git_commit"]
        )
        audit = self.module.audit_100k_reuse(
            self.module.authenticated_step2_reuse_checks(authenticated)
        )
        self.assertEqual(audit["pass_count"], 10)
        self.assertTrue(audit["reuse_allowed"])
        self.assertEqual(
            (catalog_path.stat().st_mtime_ns, file_digest(catalog_path)), before
        )

    def test_shared_preflight_uses_full_task3_semantic_validator(self) -> None:
        with tempfile.TemporaryDirectory(prefix="phase8-semantic-") as temporary:
            root = Path(temporary)
            scale_root = root / "scales"
            shared_root = root / "shared"
            write_scale_and_shared_fixture(self.module, scale_root, shared_root)
            preparer = (
                Path(__file__).resolve().parents[2]
                / "scripts/multi_attr/experiments/prepare_phase8_scalability_workloads.py"
            )
            identities = self.module._validate_inputs(
                scale_root, shared_root, preparer
            )
            self.assertEqual(
                identities["1m"]["shared"]["semantic_identity"]["scale_n"],
                1_000_000,
            )

            shared = shared_root / "250k"
            for path in shared.rglob("*"):
                if path.is_file():
                    path.chmod(path.stat().st_mode | stat.S_IWUSR)
            (shared / "online_groundtruth.odgt").write_bytes(b"forged")
            catalog = self.module.checksum_tree(shared)
            catalog.pop("checksums.json", None)
            catalog.pop("completion_status.json", None)
            write_json(shared / "checksums.json", catalog)
            completion = json.loads(
                (shared / "completion_status.json").read_text(encoding="utf-8")
            )
            completion["checksum_catalog_sha256"] = file_digest(
                shared / "checksums.json"
            )
            write_json(shared / "completion_status.json", completion)
            for path in shared.rglob("*"):
                if path.is_file():
                    path.chmod(path.stat().st_mode & ~stat.S_IWUSR)
            with self.assertRaisesRegex(ValueError, "(ODGT|ground-truth)"):
                self.module._validate_inputs(scale_root, shared_root, preparer)

    def test_authenticated_step2_rejects_missing_duplicate_and_poisoned_rows(self) -> None:
        mutations = ("missing", "duplicate", "poison")
        for mutation in mutations:
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory(
                prefix=f"phase8-step2-{mutation}-"
            ) as temp:
                root = Path(temp)
                write_step2_fixture(root)
                path = root / "per_run_results.csv"
                with path.open(newline="", encoding="utf-8") as source:
                    reader = csv.DictReader(source)
                    rows = list(reader)
                    fields = reader.fieldnames
                if mutation == "missing":
                    rows.pop()
                elif mutation == "duplicate":
                    rows[-1] = dict(rows[0])
                else:
                    rows[0]["FixedBudgetSearchEf"] = "201"
                with path.open("w", newline="", encoding="utf-8") as output:
                    writer = csv.DictWriter(output, fieldnames=fields)
                    writer.writeheader()
                    writer.writerows(rows)
                catalog = json.loads((root / "checksums.json").read_text())
                catalog["per_run_results.csv"] = file_digest(path)
                write_json(root / "checksums.json", catalog)
                catalog_sha = file_digest(root / "checksums.json")
                with self.assertRaisesRegex(ValueError, "(60|duplicate|fixed protocol|reconcile)"):
                    self.module.authenticate_step2_uniform(root, catalog_sha, "a" * 40)

    def test_authenticated_step2_rejects_catalog_and_cataloged_child_mutation(self) -> None:
        with tempfile.TemporaryDirectory(prefix="phase8-step2-catalog-") as temp:
            root = Path(temp)
            catalog_sha = write_step2_fixture(root)
            (root / "per_run_results.csv").write_text("poisoned\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "cataloged artifact"):
                self.module.authenticate_step2_uniform(root, catalog_sha, "a" * 40)
            write_step2_fixture(root)
            catalog_sha = file_digest(root / "checksums.json")
            catalog = json.loads((root / "checksums.json").read_text())
            catalog["per_run_results.csv"] = "0" * 64
            write_json(root / "checksums.json", catalog)
            with self.assertRaisesRegex(ValueError, "catalog identity"):
                self.module.authenticate_step2_uniform(root, catalog_sha, "a" * 40)

    def test_unique_attempt_paths_preserve_partial_attempts(self) -> None:
        with tempfile.TemporaryDirectory(prefix="phase8-attempt-") as temp:
            root = Path(temp)
            first = self.module.create_attempt_directory(root, "cell", 250_000, 2025)
            (first / "partial.log").write_text("partial", encoding="utf-8")
            second = self.module.create_attempt_directory(root, "cell", 250_000, 2025)
            self.assertNotEqual(first, second)
            self.assertEqual((first / "partial.log").read_text(encoding="utf-8"), "partial")

    def test_shared_resume_revalidates_complete_catalog_and_detects_mutation(self) -> None:
        with tempfile.TemporaryDirectory(prefix="phase8-shared-") as temp:
            root = Path(temp) / "shared"
            root.mkdir()
            payload = root / "payload.bin"
            payload.write_bytes(b"immutable")
            catalog = self.module.checksum_tree(root)
            (root / "checksums.json").write_text(json.dumps(catalog), encoding="utf-8")
            (root / "completion_status.json").write_text(
                json.dumps({
                    "completion_status": "SUCCESS",
                    "checksum_catalog_sha256": self.module.sha256_file(root / "checksums.json"),
                }),
                encoding="utf-8",
            )
            identity = self.module.validate_shared_workload(root)
            self.assertEqual(identity["checksum_catalog_sha256"], self.module.sha256_file(root / "checksums.json"))
            payload.write_bytes(b"mutation!")
            with self.assertRaisesRegex(ValueError, "mismatch"):
                self.module.validate_shared_workload(root)

    def test_scale_and_shared_workload_identity_must_cross_match(self) -> None:
        scale = {
            "artifacts": {
                "data": {"sha256": "a" * 64},
                "attributes": {"sha256": "b" * 64},
                "initial_labels": {"sha256": "c" * 64},
                "remaining_labels": {"sha256": "d" * 64},
            },
            "common_query": {"sha256": "e" * 64},
        }
        shared = {
            "dataset_sha256": "a" * 64,
            "attrs_sha256": "b" * 64,
            "initial_sha256": "c" * 64,
            "remaining_sha256": "d" * 64,
            "query_sha256": "e" * 64,
        }
        self.module.validate_scale_shared_identity(scale, shared)
        shared["attrs_sha256"] = "f" * 64
        with self.assertRaisesRegex(ValueError, "attributes"):
            self.module.validate_scale_shared_identity(scale, shared)

    def test_completed_child_resume_revalidates_schema_monitor_and_identities(self) -> None:
        with tempfile.TemporaryDirectory(prefix="phase8-child-resume-") as temp:
            root = Path(temp)
            child = root / "child"
            child.mkdir()
            monitor = root / "monitor.json"
            expected = {
                "frozen_commit": "a" * 40, "method": "cell", "seed": 2025,
                "scale": 250_000, "shared_source": str((root / "shared").resolve()),
                "workload_manifest_sha256": "b" * 64,
                "checksum_catalog_sha256": "c" * 64,
                "groundtruth_sha256": "d" * 64,
                "rss_cap_bytes": 24 * 1024**3,
            }
            write_signed_child(self.module, child, expected, monitor)
            self.module.validate_completed_child(child, monitor, expected)
            run_config = json.loads((child / "run_config.json").read_text())
            run_config["git_commit"] = "d" * 40
            (child / "run_config.json").write_text(json.dumps(run_config), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "(checksum|size|frozen commit)"):
                self.module.validate_completed_child(child, monitor, expected)
            shutil.rmtree(child)
            child.mkdir()
            write_signed_child(self.module, child, expected, monitor)
            broken = realistic_monitor("SUCCESS", expected["rss_cap_bytes"])
            broken["recovery_gate_passed"] = False
            write_json(monitor, broken)
            with self.assertRaisesRegex(ValueError, "recovery"):
                self.module.validate_completed_child(child, monitor, expected)

    def test_sparse_child_is_rejected_and_signed_performance_child_passes(self) -> None:
        with tempfile.TemporaryDirectory(prefix="phase8-signed-child-") as temp:
            root = Path(temp)
            child = root / "child"
            child.mkdir()
            monitor = root / "monitor.json"
            expected = {
                "frozen_commit": "a" * 40, "method": "cell", "seed": 2025,
                "scale": 250_000, "shared_source": str((root / "shared").resolve()),
                "workload_manifest_sha256": "b" * 64,
                "checksum_catalog_sha256": "c" * 64,
                "groundtruth_sha256": "d" * 64,
                "rss_cap_bytes": 24 * 1024**3,
            }
            write_json(child / "completion_status.json", {"completion_status": "SUCCESS"})
            write_json(child / "run_config.json", {})
            write_json(child / "workload_reference.json", {})
            write_json(monitor, realistic_monitor("SUCCESS", expected["rss_cap_bytes"]))
            with self.assertRaisesRegex(ValueError, "(schema|catalog|performance)"):
                self.module.validate_completed_child(child, monitor, expected)
            shutil.rmtree(child)
            child.mkdir()
            write_signed_child(self.module, child, expected, monitor)
            self.module.validate_completed_child(child, monitor, expected)
            metrics = child / "raw" / "checkpoint_metrics.csv"
            with metrics.open(newline="", encoding="utf-8") as source:
                reader = csv.DictReader(source)
                fields, rows = list(reader.fieldnames or ()), list(reader)
            removed = next(index for index, row in enumerate(rows)
                           if row["record_type"] == "maintenance")
            rows.pop(removed)
            with metrics.open("w", newline="", encoding="utf-8") as output:
                writer = csv.DictWriter(output, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)
            self.module.seal_child_result(child, expected)
            with self.assertRaisesRegex(ValueError, "(grid|maintenance|checkpoint)"):
                self.module.validate_completed_child(child, monitor, expected)

    def test_completed_child_reconciles_all_task4_collector_and_tuning_artifacts(self) -> None:
        def header_only(child: Path) -> None:
            (child / "tuning/all_trials.csv").write_text(
                "method,range_ratio,search_ef,candidate_pool_size,trial_repeat,"
                "recall,complete_query_ratio,query_qps,query_time_ms\n",
                encoding="utf-8",
            )

        def object_selected(child: Path) -> None:
            (child / "tuning/selected_params.json").write_text("{}\n", encoding="utf-8")

        def poisoned_jsonl(child: Path) -> None:
            (child / "raw/checkpoint_metrics.jsonl").write_text("{}\n", encoding="utf-8")

        def mismatched_summary(child: Path) -> None:
            path = child / "aggregated/final_checkpoint_summary.csv"
            with path.open(newline="", encoding="utf-8") as source:
                reader = csv.DictReader(source)
                fields, rows = list(reader.fieldnames or ()), list(reader)
            rows[0]["query_qps_mean"] = "999999"
            with path.open("w", newline="", encoding="utf-8") as output:
                writer = csv.DictWriter(output, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)

        for label, mutate in (
            ("header-only tuning", header_only),
            ("object selected JSON", object_selected),
            ("poisoned checkpoint JSONL", poisoned_jsonl),
            ("mismatched final summary", mismatched_summary),
        ):
            with self.subTest(label=label), tempfile.TemporaryDirectory(
                prefix="phase8-task4-reconcile-"
            ) as temporary:
                root = Path(temporary)
                child, monitor = root / "child", root / "monitor.json"
                child.mkdir()
                expected = {
                    "frozen_commit": "a" * 40, "method": "cell", "seed": 2025,
                    "scale": 250_000,
                    "shared_source": str((root / "shared").resolve()),
                    "workload_manifest_sha256": "b" * 64,
                    "checksum_catalog_sha256": "c" * 64,
                    "groundtruth_sha256": "d" * 64,
                    "rss_cap_bytes": 24 * 1024**3,
                }
                write_signed_child(self.module, child, expected, monitor)
                mutate(child)
                self.module.seal_child_result(child, expected)
                with self.assertRaisesRegex(
                    ValueError, "(tuning|selected|JSONL|collector|summary|reconcil)"
                ):
                    self.module.validate_completed_child(child, monitor, expected)

    def test_task4_tuning_requires_the_exact_advertised_grid_and_trial_product(self) -> None:
        def mutate_csv(path: Path, predicate, *, duplicate: bool = False) -> None:
            with path.open(newline="", encoding="utf-8") as source:
                reader = csv.DictReader(source)
                fields, rows = list(reader.fieldnames or ()), list(reader)
            matching = [row for row in rows if predicate(row)]
            if duplicate:
                rows.append(dict(matching[0]))
            else:
                rows = [row for row in rows if not predicate(row)]
            with path.open("w", newline="", encoding="utf-8") as output:
                writer = csv.DictWriter(output, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)

        def missing_budget(child: Path) -> None:
            mutate_csv(
                child / "trial_budgets.csv",
                lambda row: row["search_ef"] == "6400"
                and row["candidate_pool_size"] == "6400",
            )

        def extra_budget(child: Path) -> None:
            with (child / "trial_budgets.csv").open("a", encoding="utf-8") as output:
                output.write("300,100\n")

        def uncovered_advertised_budget(child: Path) -> None:
            mutate_csv(
                child / "tuning/all_trials.csv",
                lambda row: row["search_ef"] == "6400"
                and row["candidate_pool_size"] == "6400",
            )

        def missing_ratio(child: Path) -> None:
            mutate_csv(
                child / "tuning/all_trials.csv",
                lambda row: row["search_ef"] == "6400"
                and row["candidate_pool_size"] == "6400"
                and row["range_ratio"] == "0.64",
            )

        def missing_repeat(child: Path) -> None:
            mutate_csv(
                child / "tuning/all_trials.csv",
                lambda row: row["search_ef"] == "6400"
                and row["candidate_pool_size"] == "6400"
                and row["range_ratio"] == "0.64"
                and row["trial_repeat"] == "3",
            )

        def duplicate_trial(child: Path) -> None:
            mutate_csv(
                child / "tuning/all_trials.csv",
                lambda row: row["search_ef"] == "6400"
                and row["candidate_pool_size"] == "6400"
                and row["range_ratio"] == "0.64"
                and row["trial_repeat"] == "3",
                duplicate=True,
            )

        for label, mutate in (
            ("missing frozen budget", missing_budget),
            ("extra frozen budget", extra_budget),
            ("advertised budget without trials", uncovered_advertised_budget),
            ("advertised budget missing ratio", missing_ratio),
            ("advertised ratio missing repeat", missing_repeat),
            ("duplicate trial identity", duplicate_trial),
        ):
            with self.subTest(label=label), tempfile.TemporaryDirectory(
                prefix="phase8-task4-grid-"
            ) as temporary:
                root = Path(temporary)
                child, monitor = root / "child", root / "monitor.json"
                child.mkdir()
                expected = {
                    "frozen_commit": "a" * 40, "method": "winfilter-p1",
                    "seed": 2025, "scale": 250_000,
                    "shared_source": str((root / "shared").resolve()),
                    "workload_manifest_sha256": "b" * 64,
                    "checksum_catalog_sha256": "c" * 64,
                    "groundtruth_sha256": "d" * 64,
                    "rss_cap_bytes": 24 * 1024**3,
                }
                write_signed_child(self.module, child, expected, monitor)
                mutate(child)
                self.module.seal_child_result(child, expected)
                with self.assertRaisesRegex(ValueError, "(budget|trial|tuning)"):
                    self.module.validate_completed_child(child, monitor, expected)

    def test_full_monitor_schema_enforces_cap_exit_scope_swap_and_recovery(self) -> None:
        cap = 24 * 1024**3
        for status in (
            "SUCCESS", "RESOURCE_LIMIT_RSS", "RESOURCE_INVALID_SWAP",
            "FAILED_UNEXPECTED",
        ):
            with self.subTest(status=status):
                report = realistic_monitor(status, cap)
                self.assertEqual(
                    self.module.validate_monitor_report(report, cap), status
                )
        report = realistic_monitor("RESOURCE_INVALID_SWAP", cap)
        report["events"] = []
        with self.assertRaisesRegex(ValueError, "(swap event|effective event)"):
            self.module.validate_monitor_report(report, cap)
        report = realistic_monitor("SUCCESS", cap)
        report["rss_cap_bytes"] += 1
        with self.assertRaisesRegex(ValueError, "cap"):
            self.module.validate_monitor_report(report, cap)
        report = realistic_monitor("SUCCESS", cap)
        report["monitor_exit_code"] = 2
        with self.assertRaisesRegex(ValueError, "exit"):
            self.module.validate_monitor_report(report, cap)
        for mutation, pattern in (
            (("maximum_process_tree_rss_bytes", cap + 1), "RSS"),
            (("unexpected_reasons", ["fatal"]), "fatal"),
            (("signals", [{"signal": "SIGTERM"}]), "signal"),
        ):
            report = realistic_monitor("SUCCESS", cap)
            report[mutation[0]] = mutation[1]
            with self.subTest(field=mutation[0]), self.assertRaisesRegex(
                ValueError, pattern
            ):
                self.module.validate_monitor_report(report, cap)
        report = realistic_monitor("SUCCESS", cap)
        report["swap_evidence"]["global_vmstat"]["pswpin_delta_pages"] = 1
        with self.assertRaisesRegex(ValueError, "swap"):
            self.module.validate_monitor_report(report, cap)

    def test_success_monitor_rejects_rss_recovery_and_snapshot_contradictions(self) -> None:
        cap = 24 * 1024**3
        mutations = (
            ("last RSS string", lambda report: report.update(
                last_process_tree_rss_bytes="0"), "RSS"),
            ("last RSS over maximum", lambda report: report.update(
                last_process_tree_rss_bytes=101), "RSS"),
            ("empty recovery", lambda report: report.update(
                recovery_samples=[{}, {}]), "recovery"),
            ("unsafe recovery", lambda report: report["recovery_samples"][-1].update(
                process_sampling_safe=False), "recovery"),
            ("bad streak", lambda report: report["recovery_samples"][-1].update(
                safe_streak=1), "recovery"),
            ("low memory", lambda report: report["recovery_samples"][-1].update(
                mem_available_bytes=cap - 1), "recovery"),
            ("empty before", lambda report: report["environment_process_snapshots"].update(
                before=[]), "environment"),
            ("malformed after", lambda report: report["environment_process_snapshots"].update(
                after=[{"pid": "1"}]), "environment"),
        )
        for label, mutate, pattern in mutations:
            with self.subTest(label=label):
                report = realistic_monitor("SUCCESS", cap)
                mutate(report)
                with self.assertRaisesRegex(ValueError, pattern):
                    self.module.validate_monitor_report(report, cap)

    def test_monitor_reconciles_child_tree_totals_timeline_and_safety_flags(self) -> None:
        cap = 24 * 1024**3
        scoped = realistic_monitor("SUCCESS", cap)
        for phase in ("before", "after"):
            scoped["environment_process_snapshots"][phase][0].update({
                "rss_bytes": cap * 2, "vm_swap_bytes": cap,
            })
        self.assertEqual(self.module.validate_monitor_report(scoped, cap), "SUCCESS")

        def add_third_safe_sample(report: dict) -> None:
            report["recovery_samples"].append({
                **report["recovery_samples"][-1],
                "monotonic_ns": 40, "safe_streak": 2,
            })
            report["recovery_samples_used"] = 3
            report["recovery_safe_sample_count"] = 2

        def false_safe_memory(report: dict) -> None:
            report["recovery_samples"][0]["available_memory_safe"] = False
            report["recovery_samples"][0]["safe_streak"] = 0
            report["recovery_samples"][1]["safe_streak"] = 1
            add_third_safe_sample(report)

        def true_unsafe_memory(report: dict) -> None:
            report["recovery_samples"][0]["mem_available_bytes"] = cap - 1
            report["recovery_samples"][0]["safe_streak"] = 0
            report["recovery_samples"][1]["safe_streak"] = 1
            add_third_safe_sample(report)

        def false_swap_flag(report: dict) -> None:
            report["recovery_samples"][0]["swap_unchanged"] = False
            report["recovery_samples"][0]["safe_streak"] = 0
            report["recovery_samples"][1]["safe_streak"] = 1
            add_third_safe_sample(report)

        mutations = (
            ("snapshot RSS exceeds declaration", lambda report: report[
                "process_snapshots"][0]["processes"][0].update(rss_bytes=101)),
            ("snapshot swap contradicts zero tree swap", lambda report: report[
                "process_snapshots"][0]["processes"][0].update(vm_swap_bytes=1)),
            ("child snapshot overlaps recovery", lambda report: report[
                "process_snapshots"][0].update(monotonic_ns=20)),
            ("safe-memory flag false above floor", false_safe_memory),
            ("safe-memory flag true below floor", true_unsafe_memory),
            ("swap unchanged flag contradicts zero-swap evidence", false_swap_flag),
        )
        for label, mutate in mutations:
            with self.subTest(label=label):
                report = realistic_monitor("SUCCESS", cap)
                mutate(report)
                with self.assertRaisesRegex(
                    ValueError, "(snapshot|RSS|swap|recovery|memory|chronolog)"
                ):
                    self.module.validate_monitor_report(report, cap)
        report = realistic_monitor("RESOURCE_LIMIT_RSS", cap)
        report["events"][0]["monotonic_ns"] = 9
        with self.assertRaisesRegex(ValueError, "chronolog"):
            self.module.validate_monitor_report(report, cap)

    def test_optional_cgroup_absence_accepts_complete_process_global_recovery(self) -> None:
        cap = 24 * 1024**3
        report = realistic_monitor("SUCCESS", cap)
        report["swap_evidence"]["global_vmstat"].update({
            "initial_pswpin_pages": 0, "initial_pswpout_pages": 0,
            "last_pswpin_pages": 0, "last_pswpout_pages": 0,
        })
        report["swap_evidence"]["cgroup"] = {
            "initially_available": False, "last_available": False,
            "initial_swap_bytes": None, "maximum_swap_bytes": None,
            "last_swap_bytes": None,
        }
        for sample in report["recovery_samples"]:
            sample["cgroup_swap_available"] = False
        report["last_process_group_rss_bytes"] = 0
        report["last_process_tree_rss_bytes"] = 0
        report["process_snapshots"].append({
            "monotonic_ns": 31, "phase": "child", "processes": [],
        })
        self.assertEqual(self.module.validate_monitor_report(report, cap), "SUCCESS")
        available_unchanged = realistic_monitor("SUCCESS", cap)
        available_unchanged["swap_evidence"]["cgroup"].update({
            "initial_swap_bytes": 7, "maximum_swap_bytes": 7,
            "last_swap_bytes": 7,
        })
        self.assertEqual(
            self.module.validate_monitor_report(available_unchanged, cap), "SUCCESS"
        )

        def clone() -> dict:
            return json.loads(json.dumps(report))

        mutations = (
            ("absence becomes available", lambda item: item[
                "recovery_samples"][0].update(cgroup_swap_available=True)),
            ("absence has numeric counter", lambda item: item[
                "swap_evidence"]["cgroup"].update(maximum_swap_bytes=0)),
            ("malformed baseline flag", lambda item: item[
                "swap_evidence"]["cgroup"].update(initially_available=0)),
            ("missing global baseline", lambda item: item[
                "swap_evidence"]["global_vmstat"].pop("initial_pswpin_pages")),
            ("global swap delta", lambda item: item[
                "swap_evidence"]["global_vmstat"].update(
                    last_pswpin_pages=1, pswpin_delta_pages=1)),
            ("missing process swap", lambda item: item[
                "swap_evidence"]["process_tree"].pop("maximum_vm_swap_bytes")),
        )
        for label, mutate in mutations:
            with self.subTest(label=label):
                broken = clone()
                mutate(broken)
                with self.assertRaisesRegex(ValueError, "swap|cgroup|global|process"):
                    self.module.validate_monitor_report(broken, cap)

        overlapping_bookend = clone()
        overlapping_bookend["process_snapshots"][-1]["monotonic_ns"] = 25
        with self.assertRaisesRegex(ValueError, "chronolog|bookend"):
            self.module.validate_monitor_report(overlapping_bookend, cap)
        duplicate_bookend = clone()
        duplicate_bookend["process_snapshots"].append({
            "monotonic_ns": 32, "phase": "child", "processes": [],
        })
        with self.assertRaisesRegex(ValueError, "chronolog|bookend"):
            self.module.validate_monitor_report(duplicate_bookend, cap)

        available_then_missing = realistic_monitor("SUCCESS", cap)
        available_then_missing["swap_evidence"]["global_vmstat"].update({
            "initial_pswpin_pages": 0, "initial_pswpout_pages": 0,
            "last_pswpin_pages": 0, "last_pswpout_pages": 0,
        })
        available_then_missing["swap_evidence"]["cgroup"]["last_available"] = False
        available_then_missing["recovery_samples"][-1]["cgroup_swap_available"] = False
        with self.assertRaisesRegex(ValueError, "cgroup|swap|recovery"):
            self.module.validate_monitor_report(available_then_missing, cap)

        available_then_changed = realistic_monitor("SUCCESS", cap)
        available_then_changed["swap_evidence"]["global_vmstat"].update({
            "initial_pswpin_pages": 0, "initial_pswpout_pages": 0,
            "last_pswpin_pages": 0, "last_pswpout_pages": 0,
        })
        available_then_changed["swap_evidence"]["cgroup"].update({
            "maximum_swap_bytes": 1, "last_swap_bytes": 1,
        })
        with self.assertRaisesRegex(ValueError, "cgroup|swap|recovery"):
            self.module.validate_monitor_report(available_then_changed, cap)

    def test_rss_cutoff_accepts_only_consistent_optional_cgroup_evidence(self) -> None:
        cap = 24 * 1024**3

        def unavailable_report() -> dict:
            report = realistic_monitor("RESOURCE_LIMIT_RSS", cap)
            report["swap_evidence"]["cgroup"] = {
                "initially_available": False, "last_available": False,
                "initial_swap_bytes": None, "maximum_swap_bytes": None,
                "last_swap_bytes": None,
            }
            for sample in report["recovery_samples"]:
                sample["cgroup_swap_available"] = False
            return report

        self.assertEqual(
            self.module.validate_monitor_report(unavailable_report(), cap),
            "RESOURCE_LIMIT_RSS",
        )
        self.assertFalse(unavailable_report()["required_outputs_landed"])
        self.assertEqual(
            self.module.validate_monitor_report(
                realistic_monitor("RESOURCE_LIMIT_RSS", cap), cap
            ),
            "RESOURCE_LIMIT_RSS",
        )
        unchanged_available = realistic_monitor("RESOURCE_LIMIT_RSS", cap)
        unchanged_available["swap_evidence"]["cgroup"].update({
            "initial_swap_bytes": 7, "maximum_swap_bytes": 7,
            "last_swap_bytes": 7,
        })
        self.assertEqual(
            self.module.validate_monitor_report(unchanged_available, cap),
            "RESOURCE_LIMIT_RSS",
        )

        def clone(report: dict) -> dict:
            return json.loads(json.dumps(report))

        absent = unavailable_report()
        absent_mutations = (
            ("last availability true", lambda item: item[
                "swap_evidence"]["cgroup"].update(last_available=True)),
            ("numeric absent counter", lambda item: item[
                "swap_evidence"]["cgroup"].update(last_swap_bytes=0)),
            ("sample becomes available", lambda item: item[
                "recovery_samples"][-1].update(cgroup_swap_available=True)),
        )
        for label, mutate in absent_mutations:
            with self.subTest(label=label):
                broken = clone(absent)
                mutate(broken)
                with self.assertRaisesRegex(
                    ValueError, "cgroup|swap|recovery|RSS|fatal|cleanup"
                ):
                    self.module.validate_monitor_report(broken, cap)

        available_mutations = (
            ("available becomes missing", lambda item: item[
                "swap_evidence"]["cgroup"].update(last_available=False)),
            ("available counter changes", lambda item: item[
                "swap_evidence"]["cgroup"].update(
                    maximum_swap_bytes=1, last_swap_bytes=1)),
            ("process swap nonzero", lambda item: (
                item["swap_evidence"]["process_tree"].update(
                    maximum_vm_swap_bytes=1, last_vm_swap_bytes=1),
                item["process_snapshots"][0]["processes"][0].update(vm_swap_bytes=1),
            )),
            ("global swap delta", lambda item: item[
                "swap_evidence"]["global_vmstat"].update(
                    last_pswpout_pages=1, pswpout_delta_pages=1)),
            ("tree never reaches cap", lambda item: (
                item.update(
                    maximum_process_group_rss_bytes=cap - 1,
                    maximum_process_tree_rss_bytes=cap - 1,
                    last_process_group_rss_bytes=cap - 1,
                    last_process_tree_rss_bytes=cap - 1,
                ),
                item["process_snapshots"][0]["processes"][0].update(
                    rss_bytes=cap - 1),
                item["events"][0].update(rss_bytes=cap - 1),
                item["primary_event"].update(rss_bytes=cap - 1),
                item["earliest_observed_event"].update(rss_bytes=cap - 1),
            )),
            ("fatal cleanup reason", lambda item: item.update(
                cleanup_errors=[{"error": "cleanup failed", "monotonic_ns": 12}])),
        )
        available = realistic_monitor("RESOURCE_LIMIT_RSS", cap)
        for label, mutate in available_mutations:
            with self.subTest(label=label):
                broken = clone(available)
                mutate(broken)
                with self.assertRaisesRegex(
                    ValueError, "cgroup|swap|recovery|RSS|fatal|cleanup"
                ):
                    self.module.validate_monitor_report(broken, cap)

    def test_task5_controlled_signals_match_events_flags_grace_and_recovery(self) -> None:
        cap = 24 * 1024**3
        term_only = realistic_monitor("RESOURCE_LIMIT_RSS", cap)
        self.assertEqual(
            self.module.validate_monitor_report(term_only, cap),
            "RESOURCE_LIMIT_RSS",
        )

        def early_term(report: dict) -> None:
            report["signals"][0]["monotonic_ns"] = 9

        def late_term(report: dict) -> None:
            report["signals"][0]["monotonic_ns"] = 20

        def false_term_flag(report: dict) -> None:
            report["sigterm_sent"] = False

        def duplicate_term(report: dict) -> None:
            report["signals"].append(dict(report["signals"][0]))

        def early_kill(report: dict) -> None:
            report["signals"].append({
                "signal": "SIGKILL", "scope": "survivors", "pids": [41],
                "monotonic_ns": 2_000_000_010,
            })
            report["sigkill_sent"] = True
            report["recovery_samples"][0]["monotonic_ns"] = 3_000_000_020
            report["recovery_samples"][1]["monotonic_ns"] = 3_000_000_030

        def wrong_term_scope(report: dict) -> None:
            report["signals"][0]["scope"] = "survivors"

        for label, mutate in (
            ("TERM before RSS event", early_term),
            ("TERM not before recovery", late_term),
            ("TERM flag contradicts record", false_term_flag),
            ("duplicate TERM", duplicate_term),
            ("KILL before two-second grace", early_kill),
            ("TERM wrong scope", wrong_term_scope),
        ):
            with self.subTest(label=label):
                report = realistic_monitor("RESOURCE_LIMIT_RSS", cap)
                mutate(report)
                with self.assertRaisesRegex(
                    ValueError, "(signal|SIGTERM|SIGKILL|grace|recovery)"
                ):
                    self.module.validate_monitor_report(report, cap)

        term_kill = realistic_monitor("RESOURCE_LIMIT_RSS", cap)
        term_kill["signals"][0]["pids"] = [40]
        term_kill["signals"].append({
            "signal": "SIGKILL", "scope": "survivors", "pids": [41],
            "monotonic_ns": 2_000_000_011,
        })
        term_kill["sigkill_sent"] = True
        term_kill["surviving_descendant_pids_detected"] = [41]
        term_kill["recovery_samples"][0]["monotonic_ns"] = 3_000_000_020
        term_kill["recovery_samples"][1]["monotonic_ns"] = 3_000_000_030
        self.assertEqual(
            self.module.validate_monitor_report(term_kill, cap),
            "RESOURCE_LIMIT_RSS",
        )

        baseline_swap = realistic_monitor("RESOURCE_INVALID_SWAP", cap)
        baseline_event = {
            "kind": "global_swap_evidence_unavailable",
            "classification": "RESOURCE_INVALID_SWAP", "monotonic_ns": 10,
            "error": "baseline vmstat unavailable",
        }
        baseline_swap.update({
            "primary_event": baseline_event,
            "earliest_observed_event": baseline_event,
            "events": [baseline_event], "signals": [],
            "sigterm_sent": False, "sigkill_sent": False,
            "child_launch_attempted": False, "child_exit_status": None,
            "maximum_process_group_rss_bytes": 0,
            "maximum_process_tree_rss_bytes": 0,
            "last_process_group_rss_bytes": 0,
            "last_process_tree_rss_bytes": 0,
        })
        baseline_swap["process_snapshots"][0]["processes"] = []
        baseline_swap["swap_evidence"]["process_tree"].update({
            "maximum_vm_swap_bytes": 0, "last_vm_swap_bytes": 0,
        })
        baseline_swap["swap_evidence"]["global_vmstat"].update({
            "initial_available": False, "last_available": False,
            "pswpin_delta_pages": None, "pswpout_delta_pages": None,
        })
        self.assertEqual(
            self.module.validate_monitor_report(baseline_swap, cap),
            "RESOURCE_INVALID_SWAP",
        )

    def test_monitor_effective_status_controls_atomic_publish_and_preserves_failure(self) -> None:
        with tempfile.TemporaryDirectory(prefix="phase8-execute-") as temp:
            result = Path(temp)
            matrix = self.module.initial_state_matrix()
            coordinate = ("cell", 250_000, 2025)

            expected = {
                "frozen_commit": "a" * 40, "method": "cell", "seed": 2025,
                "scale": 250_000, "shared_source": str((result / "shared").resolve()),
                "workload_manifest_sha256": "b" * 64,
                "checksum_catalog_sha256": "c" * 64,
                "groundtruth_sha256": "d" * 64,
                "rss_cap_bytes": 24 * 1024**3,
            }

            def successful_launcher(attempt: Path, child: Path):
                child.mkdir()
                write_signed_child(self.module, child, expected, attempt / "unused-monitor.json")
                return realistic_monitor("SUCCESS", expected["rss_cap_bytes"])
            status = self.module.execute_coordinate(
                result, coordinate, matrix, expected, successful_launcher
            )
            canonical = result / "child_runs" / "250k" / "cell" / "seed_2025"
            self.assertEqual(status, "SUCCESS")
            self.assertTrue(canonical.is_dir())
            evidence = Path(matrix[coordinate]["EvidencePath"])
            self.assertTrue(evidence.is_file())
            self.assertEqual(
                json.loads(evidence.read_text(encoding="utf-8"))["secondary_evidence"],
                [],
            )

            failed_coordinate = ("hnsw", 250_000, 2025)

            def failed_launcher(attempt: Path, child: Path):
                (attempt / "partial.log").write_text("preserved", encoding="utf-8")
                return realistic_monitor("FAILED_UNEXPECTED", expected["rss_cap_bytes"])

            failed_expected = {**expected, "method": "hnsw"}
            status = self.module.execute_coordinate(
                result, failed_coordinate, matrix, failed_expected, failed_launcher
            )
            self.assertEqual(status, "FAILED_UNEXPECTED")
            self.assertFalse((result / "child_runs" / "250k" / "hnsw" / "seed_2025").exists())
            self.assertTrue(list((result / "attempts" / "250k" / "hnsw" / "seed_2025").glob("*/partial.log")))

            missing_coordinate = ("primary", 250_000, 2025)
            missing_expected = {**expected, "method": "primary"}

            def inconsistent_success_launcher(attempt: Path, child: Path):
                child.mkdir()
                (child / "partial-output.log").write_text("preserved", encoding="utf-8")
                return realistic_monitor("SUCCESS", expected["rss_cap_bytes"])

            status = self.module.execute_coordinate(
                result, missing_coordinate, matrix, missing_expected,
                inconsistent_success_launcher,
            )
            self.assertEqual(status, "FAILED_UNEXPECTED")
            self.assertEqual(matrix[missing_coordinate]["Status"], "FAILED_UNEXPECTED")
            missing_evidence = json.loads(Path(
                matrix[missing_coordinate]["EvidencePath"]
            ).read_text(encoding="utf-8"))
            self.assertIn("orchestrator_validation_error", missing_evidence)
            self.assertTrue(list(
                (result / "attempts" / "250k" / "primary" / "seed_2025")
                .glob("*/child_result/partial-output.log")
            ))

    def test_resource_status_requires_recovery_and_swap_never_becomes_cutoff(self) -> None:
        with self.assertRaisesRegex(ValueError, "recovery"):
            self.module.validate_monitor_report({
                "primary_status": "RESOURCE_LIMIT_RSS", "recovery_gate_passed": False,
                "events": [{"kind": "rss_limit"}], "secondary_evidence": [],
            })
        report = {
            "primary_status": "RESOURCE_INVALID_SWAP", "recovery_gate_passed": True,
            "events": [{"kind": "process_swap"}],
            "secondary_evidence": [{"kind": "rss_limit"}],
        }
        self.assertEqual(self.module.validate_monitor_report(report), "RESOURCE_INVALID_SWAP")
        report["recovery_gate_passed"] = False
        self.assertEqual(self.module.validate_monitor_report(report), "RESOURCE_INVALID_SWAP")

    def test_rss_cutoff_requires_controlled_signal_and_zero_swap_evidence(self) -> None:
        report = {
            "primary_status": "RESOURCE_LIMIT_RSS",
            "recovery_gate_passed": True,
            "events": [{"kind": "rss_limit"}],
            "secondary_evidence": [],
            "sigterm_sent": True,
            "swap_evidence": {
                "process_tree": {"maximum_vm_swap_bytes": 0},
                "global_vmstat": {
                    "pswpin_delta_pages": 0,
                    "pswpout_delta_pages": 0,
                },
                "cgroup": {"initial_swap_bytes": 0, "maximum_swap_bytes": 0},
            },
        }
        self.assertEqual(
            self.module.validate_monitor_report(report), "RESOURCE_LIMIT_RSS"
        )
        report["sigterm_sent"] = False
        with self.assertRaisesRegex(ValueError, "controlled SIGTERM"):
            self.module.validate_monitor_report(report)
        report["sigterm_sent"] = True
        report["swap_evidence"]["process_tree"]["maximum_vm_swap_bytes"] = 1
        with self.assertRaisesRegex(ValueError, "zero swap"):
            self.module.validate_monitor_report(report)

    def test_unexpected_terminal_result_is_nonzero_and_blocks_resume_launch(self) -> None:
        matrix = self.module.initial_state_matrix()
        self.module.record_attempt_result(
            matrix, ("cell", 250_000, 2025), "FAILED_UNEXPECTED", "monitor.json"
        )
        self.assertEqual(
            self.module.derive_completion_status(matrix, "", []), "FAILED_UNEXPECTED"
        )
        self.assertEqual(
            self.module.derive_completion_status(matrix, "swap pause", []),
            "FAILED_UNEXPECTED",
        )
        self.assertIsNone(self.module.select_next_coordinate("pilot", matrix))

    def test_recovered_unexpected_failure_stops_and_returns_nonzero(self) -> None:
        self.assertTrue(self.module.must_stop_after("FAILED_UNEXPECTED"))
        self.assertEqual(
            self.module.completion_exit_code("FAILED_UNEXPECTED"), 2
        )
        self.assertFalse(self.module.must_stop_after("SUCCESS"))

    def test_nan_and_infinite_child_timeouts_are_rejected(self) -> None:
        for value in (math.nan, math.inf, -math.inf, 0.0, -1.0):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "finite positive"):
                    self.module.validate_child_timeout(value)
        self.assertEqual(self.module.validate_child_timeout(12.5), 12.5)

    def test_result_root_overlap_is_rejected_in_both_directions_before_write(self) -> None:
        with tempfile.TemporaryDirectory(prefix="phase8-overlap-") as temp:
            root = Path(temp).resolve()
            protected = root / "protected"
            protected.mkdir()
            with self.assertRaisesRegex(ValueError, "overlaps protected"):
                self.module.validate_protected_paths(
                    protected / "results", [protected]
                )
            with self.assertRaisesRegex(ValueError, "overlaps protected"):
                self.module.validate_protected_paths(root, [protected])
            safe = root.parent / f"{root.name}-safe-results"
            self.module.validate_protected_paths(safe, [protected])
            self.assertFalse(safe.exists())

    def test_only_approved_v1_v2_repo_result_roots_are_allowed(self) -> None:
        with tempfile.TemporaryDirectory(prefix="phase8-designated-") as temporary:
            repo = Path(temporary) / "repo"
            repo.mkdir()
            for name in (
                "phase8-scalability-formal-001",
                "phase8-scalability-formal-001-v2",
            ):
                self.module.validate_result_paths(
                    repo / "results" / name,
                    repo,
                    [repo / "configs", repo / "scripts"],
                )
            for rejected in (
                repo, repo / "results", repo / "results" / "wrong-name",
                repo / "results" / "phase8-scalability-formal-001-v3",
                repo / "scripts" / "nested-results",
            ):
                with self.subTest(rejected=rejected), self.assertRaisesRegex(
                    ValueError, "(designated|protected|overlap)"
                ):
                    self.module.validate_result_paths(
                        rejected, repo, [repo / "configs", repo / "scripts"]
                    )

    def test_only_exact_shared_workloads_child_may_overlap_result_root(self) -> None:
        with tempfile.TemporaryDirectory(prefix="phase8-shared-layout-") as temporary:
            root = Path(temporary).resolve()
            repo = root / "repo"
            repo.mkdir()
            result = repo / "results" / "phase8-scalability-formal-001"
            exact_shared = result / "shared_workloads"
            exact_shared.mkdir(parents=True)
            disjoint_shared = root / "external-shared"
            disjoint_shared.mkdir()

            self.module.validate_result_paths(
                result, repo, [root / "scales"],
                shared_workload_root=exact_shared,
            )
            self.module.validate_result_paths(
                result, repo, [root / "scales"],
                shared_workload_root=disjoint_shared,
            )

            with self.assertRaisesRegex(ValueError, "overlap"):
                self.module.validate_result_paths(
                    result, repo, [exact_shared],
                    shared_workload_root=exact_shared,
                )

            rejected_shared_roots = (
                result,
                result / "child_runs",
                result / "attempts" / "shared_workloads",
                result / "imports" / "shared_workloads",
            )
            for shared in rejected_shared_roots:
                with self.subTest(shared=shared), self.assertRaisesRegex(
                    ValueError, "overlap|shared_workloads"
                ):
                    self.module.validate_result_paths(
                        result, repo, [shared], shared_workload_root=shared,
                    )

            containing_shared = root / "containing-shared"
            nested_result = containing_shared / "nested-result"
            with self.assertRaisesRegex(ValueError, "overlap"):
                self.module.validate_result_paths(
                    nested_result, root / "other-repo", [containing_shared],
                    shared_workload_root=containing_shared,
                )

            alias = root / "shared-alias"
            try:
                alias.symlink_to(exact_shared, target_is_directory=True)
            except OSError as error:
                self.skipTest(f"directory symlink unavailable: {error}")
            with self.assertRaisesRegex(ValueError, "symlink|shared_workloads"):
                self.module.validate_result_paths(
                    result, repo, [alias], shared_workload_root=alias,
                )
            result_alias = root / "result-alias"
            result_alias.symlink_to(result, target_is_directory=True)
            aliased_child = result_alias / "shared_workloads"
            with self.assertRaisesRegex(
                ValueError, "overlap|shared_workloads|alias|reparse"
            ):
                self.module.validate_result_paths(
                    result, repo, [aliased_child],
                    shared_workload_root=aliased_child,
                )

            protected_alias = root / "step2-alias"
            protected_alias.symlink_to(exact_shared, target_is_directory=True)
            with self.assertRaisesRegex(ValueError, "overlap"):
                self.module.validate_result_paths(
                    result, repo, [protected_alias],
                    shared_workload_root=exact_shared,
                )

    def test_shared_and_result_owned_paths_reject_all_existing_alias_components(self) -> None:
        if os.name == "nt":
            self.skipTest("POSIX symlink component regression runs under WSL")
        with tempfile.TemporaryDirectory(prefix="phase8-alias-components-") as temporary:
            root = Path(temporary).resolve()
            real_parent = root / "real-parent"
            repo = real_parent / "repo"
            result = repo / "results" / "phase8-scalability-formal-001"
            shared = result / "shared_workloads"
            shared.mkdir(parents=True)
            common_alias = root / "common-alias"
            common_alias.symlink_to(real_parent, target_is_directory=True)
            aliased_repo = common_alias / "repo"
            aliased_result = (
                aliased_repo / "results" / "phase8-scalability-formal-001"
            )
            aliased_shared = aliased_result / "shared_workloads"
            with self.assertRaisesRegex(ValueError, "alias|reparse|symlink"):
                self.module.validate_result_paths(
                    aliased_result, aliased_repo, [],
                    shared_workload_root=aliased_shared,
                )

            external = root / "external"
            external.mkdir()
            external_alias = root / "external-alias"
            external_alias.symlink_to(external, target_is_directory=True)
            with self.assertRaisesRegex(ValueError, "alias|reparse|symlink"):
                self.module.validate_result_paths(
                    result, repo, [], shared_workload_root=external_alias,
                )
            external_parent_alias = root / "external-parent-alias"
            external_parent_alias.symlink_to(root, target_is_directory=True)
            with self.assertRaisesRegex(ValueError, "alias|reparse|symlink"):
                self.module.validate_result_paths(
                    result, repo, [],
                    shared_workload_root=external_parent_alias / "external",
                )

            attempts = result / "attempts"
            attempts.symlink_to(shared, target_is_directory=True)
            with self.assertRaisesRegex(ValueError, "attempts|overlap|alias"):
                self.module.validate_result_paths(
                    result, repo, [], shared_workload_root=shared,
                )
            launched = []
            matrix = self.module.initial_state_matrix()
            coordinate = ("cell", 250_000, 2025)
            with self.assertRaisesRegex(ValueError, "attempts|overlap|alias"):
                self.module.execute_coordinate(
                    result, coordinate, matrix, {},
                    lambda _attempt, _child: launched.append(True),
                    shared_workload_root=shared,
                )
            self.assertEqual(launched, [])
            self.assertEqual(list(shared.glob("attempt-*")), [])
            attempts.unlink()
            attempts.mkdir()
            deep_alias = attempts / "orphan-scale-alias"
            deep_alias.symlink_to(shared, target_is_directory=True)
            with self.assertRaisesRegex(ValueError, "attempts|overlap|alias"):
                self.module.validate_result_paths(
                    result, repo, [], shared_workload_root=shared,
                )
            deep_alias.unlink()
            plots = result / "plots"
            plots.symlink_to(shared, target_is_directory=True)
            with self.assertRaisesRegex(ValueError, "plots|overlap|alias"):
                self.module.validate_result_paths(
                    result, repo, [], shared_workload_root=shared,
                )

    @unittest.skipUnless(os.name == "nt", "Windows junction regression")
    def test_windows_common_parent_junction_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory(prefix="phase8-junction-") as temporary:
            root = Path(temporary).resolve()
            real_parent = root / "real-parent"
            repo = real_parent / "repo"
            result = repo / "results" / "phase8-scalability-formal-001"
            shared = result / "shared_workloads"
            shared.mkdir(parents=True)
            junction = root / "common-junction"
            created = subprocess.run(
                ["cmd", "/d", "/c", "mklink", "/J", str(junction), str(real_parent)],
                text=True, capture_output=True, check=False,
            )
            if created.returncode:
                self.skipTest(f"junction creation unavailable: {created.stderr}")
            try:
                aliased_repo = junction / "repo"
                aliased_result = (
                    aliased_repo / "results" / "phase8-scalability-formal-001"
                )
                with self.assertRaisesRegex(ValueError, "alias|reparse|junction"):
                    self.module.validate_result_paths(
                        aliased_result, aliased_repo, [],
                        shared_workload_root=aliased_result / "shared_workloads",
                    )
            finally:
                os.rmdir(junction)

    def test_blocked_report_path_uses_same_nested_shared_layout_exception(self) -> None:
        with tempfile.TemporaryDirectory(prefix="phase8-blocked-layout-") as temporary:
            root = Path(temporary).resolve()
            repo = root / "repo"
            result = repo / "results" / "phase8-scalability-formal-001"
            shared = result / "shared_workloads"
            shared.mkdir(parents=True)
            argv = [
                "--mode", "preflight", "--config", str(root / "config.env"),
                "--frozen-commit", "a" * 40, "--result-root", str(result),
                "--scale-root", str(root / "scales"),
                "--shared-workload-root", str(shared),
                "--step2-result-root", str(root / "step2"), "--repo", str(repo),
            ]
            with mock.patch.object(
                self.module, "_run", side_effect=ValueError("synthetic preflight failure")
            ):
                self.assertEqual(self.module.main(argv), 2)
            completion = json.loads(
                (result / "completion_status.json").read_text(encoding="utf-8")
            )
            self.assertEqual(completion["completion_status"], "BLOCKED")
            self.assertEqual(completion["reason"], "synthetic preflight failure")

    def test_config_parser_rejects_substitution_duplicate_and_ambient_reference(self) -> None:
        with tempfile.TemporaryDirectory(prefix="phase8-config-literal-") as temporary:
            root = Path(temporary)
            sentinel = root / "executed"
            base = {
                **{key: str(value) for key, value in self.module.FROZEN_CONSTANTS.items()},
                **{
                    key: str(value)
                    for key, value in self.module.CHILD_PROTOCOL_CONSTANTS.items()
                },
                "BUILD_DIR": "/build", "STEP2_FROZEN_COMMIT": "a" * 40,
                "STEP2_CHECKSUMS_SHA256": "b" * 64,
            }
            for label, extra in (
                ("substitution", f"BUILD_DIR=$(touch {sentinel})"),
                ("duplicate", "QUERY_NUM=1200"),
                ("ambient", "BUILD_DIR=$HOME/build"),
            ):
                with self.subTest(label=label):
                    config = root / f"{label}.env"
                    lines = [f"{key}={value}" for key, value in base.items()]
                    lines.append(extra)
                    config.write_text("\n".join(lines) + "\n", encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, "(literal|duplicate|unsafe)"):
                        self.module.source_config(config)
            self.assertFalse(sentinel.exists())

    def test_idle_snapshot_detects_actual_task4_executables_and_malformed_pid(self) -> None:
        with self.assertRaisesRegex(ValueError, "not idle"):
            self.module._require_idle_snapshot([{
                "pid": 999998, "ppid": 1, "pgid": 9,
                "command": "/build/apps/run_online_dynamic_method --formal",
            }])
        with tempfile.TemporaryDirectory(prefix="phase8-proc-malformed-") as temporary:
            pid = Path(temporary) / "9"
            pid.mkdir()
            (pid / "cmdline").write_bytes(b"worker\0")
            (pid / "stat").write_text("malformed\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "(malformed|unreadable)"):
                self.module._process_snapshot(Path(temporary))

    def test_process_snapshot_skips_only_a_confirmed_vanished_pid(self) -> None:
        with tempfile.TemporaryDirectory(prefix="phase8-proc-race-") as temporary:
            root = Path(temporary)
            persistent = root / "2"
            persistent.mkdir()
            (persistent / "stat").write_text("2 (worker) S 1 2\n", encoding="utf-8")
            (persistent / "status").write_text(
                "Name:\tworker\nState:\tS\n", encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "PID 2"):
                self.module._process_snapshot(root)

            vanished = root / "3"
            vanished.mkdir()
            shutil.rmtree(vanished)
            with mock.patch.object(Path, "iterdir", return_value=iter([vanished])):
                self.assertEqual(self.module._process_snapshot(root), [])
            with mock.patch.object(
                Path, "stat", side_effect=PermissionError(errno.EACCES, "denied")
            ), self.assertRaisesRegex(ValueError, "unreadable"):
                self.module._pid_entry_vanished(Path("2"))

    def test_status_rows_enforce_cross_field_semantics(self) -> None:
        base = self.module._empty_row("cell", 250_000, 2025)
        poisoned = [
            {**base, "Status": "SUCCESS", "Attempted": False,
             "ResultSource": "child_run", "EvidencePath": "monitor.json"},
            {**base, "Status": "RESOURCE_LIMIT_RSS", "Attempted": True,
             "ResultSource": "phase8_step2_uniform_reuse", "EvidencePath": "x"},
            {**base, "Status": "NOT_ATTEMPTED_AFTER_RESOURCE_LIMIT",
             "Attempted": True, "ResultSource": "resource_cutoff",
             "BlockedBy": "cell/250k/seed2025", "EvidencePath": "x"},
        ]
        for row in poisoned:
            with self.assertRaisesRegex(ValueError, "status row"):
                self.module.validate_status_row(row)

    def test_child_environment_neutralizes_legacy_gates_but_monitor_keeps_real_cap(self) -> None:
        mem_total = int(27.3 * 1024**3)
        cap = self.module.safe_child_rss_cap(mem_total)
        self.assertGreaterEqual(cap, 20 * 1024**3)
        values = {
            **{key: str(value) for key, value in self.module.FROZEN_CONSTANTS.items()},
            **{
                key: str(value)
                for key, value in self.module.CHILD_PROTOCOL_CONSTANTS.items()
            }, "BUILD_DIR": "/build", "STEP2_FROZEN_COMMIT": "a" * 40,
            "STEP2_CHECKSUMS_SHA256": "b" * 64,
        }
        environment = self.module.build_child_environment(values, {"PATH": "/bin"})
        environment.update(self.module.legacy_gate_neutralizers())
        self.assertEqual(self.module.effective_task4_batch_count(values), 15)
        self.assertEqual(environment["MAX_BATCHES"], "0")
        self.assertEqual(environment["KNOWN_MAX_RSS_KIB"], "1")
        self.assertEqual(environment["MIN_DISK_FREE_GIB"], "0")
        command = self.module.monitor_command(
            Path("monitor.py"), cap, Path("report.json"), Path("vmstat.log"),
            Path("completion.json"), 60.0, Path("child.sh"),
        )
        self.assertEqual(command[command.index("--rss-cap-bytes") + 1], str(cap))
        with tempfile.TemporaryDirectory(prefix="phase8-real-task4-gate-") as temporary:
            output = Path(temporary) / "resource.json"
            meminfo = Path(temporary) / "meminfo"
            meminfo.write_text(
                f"MemTotal: {mem_total}\nMemAvailable: {mem_total}\n",
                encoding="utf-8",
            )
            check = Path(__file__).resolve().parents[2] / (
                "scripts/multi_attr/experiments/check_phase61_resources.py"
            )
            completed = subprocess.run([
                sys.executable, str(check), "--known-peak-rss-kib", "1",
                "--disk-path", temporary, "--min-disk-free-gib", "0",
                "--meminfo", str(meminfo),
                "--available-bytes", str(mem_total), "--disk-free-bytes", "0",
                "--output", str(output),
            ], text=True, capture_output=True, check=False)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertTrue(json.loads(
                output.read_text(encoding="utf-8")
            )["formal_run_allowed"])

    def test_published_run_status_contains_only_terminal_rows(self) -> None:
        matrix = self.module.initial_state_matrix()
        self.module.record_attempt_result(
            matrix, ("cell", 250_000, 2025), "SUCCESS", "monitor.json"
        )
        with tempfile.TemporaryDirectory(prefix="phase8-status-") as temp:
            root = Path(temp)
            self.module.write_status_files(root, matrix, "pilot")
            with (root / "run_status.csv").open(newline="", encoding="utf-8") as source:
                rows = list(csv.DictReader(source))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["Status"], "SUCCESS")
            self.assertNotIn("PENDING", (root / "run_status.csv").read_text())
            schedule = (root / "scheduling_status.csv").read_text(encoding="utf-8")
            self.assertIn("NOT_YET_ATTEMPTED", schedule)
            resumed = self.module._load_status_matrix(root / "run_status.csv")
            self.assertEqual(resumed[("cell", 250_000, 2025)]["Status"], "SUCCESS")
            self.assertEqual(resumed[("cell", 250_000, 2026)]["Status"], "PENDING")

    def test_process_snapshot_is_fail_closed_and_requires_auditable_commands(self) -> None:
        with self.assertRaisesRegex(ValueError, "(empty|readable)"):
            self.module._require_idle_snapshot([])
        with self.assertRaisesRegex(ValueError, "auditable"):
            self.module._require_idle_snapshot([{
                "pid": 999999, "ppid": 1, "pgid": 1, "command": ""
            }])

    def test_resume_rejects_orphan_canonical_child_directory(self) -> None:
        with tempfile.TemporaryDirectory(prefix="phase8-orphan-") as temporary:
            root = Path(temporary)
            orphan = root / "child_runs" / "250k" / "cell" / "seed_2026"
            orphan.mkdir(parents=True)
            with self.assertRaisesRegex(ValueError, "orphan"):
                self.module.validate_no_orphan_child_runs(
                    root, self.module.initial_state_matrix()
                )

    def test_child_environment_does_not_inherit_protocol_ambient_values(self) -> None:
        values = {
            **{key: str(value) for key, value in self.module.FROZEN_CONSTANTS.items()},
            **{
                key: str(value)
                for key, value in self.module.CHILD_PROTOCOL_CONSTANTS.items()
            },
            "BUILD_DIR": "/build", "MIN_DISK_FREE_GIB": "30",
        }
        environment = self.module.build_child_environment(
            values, {"PATH": "/safe", "QUERY_NUM": "999", "SECRET_TOKEN": "leak"}
        )
        self.assertEqual(environment["QUERY_NUM"], "1200")
        self.assertNotIn("SECRET_TOKEN", environment)

    def test_git_tool_resolves_linked_worktree_under_wsl_or_native(self) -> None:
        repo = Path(__file__).resolve().parents[2]
        tool = self.module.resolve_git_tool(repo)
        observed = self.module.git_output(tool, "rev-parse", "HEAD")
        self.assertEqual(len(observed), 40)
        self.assertEqual(tool["executable_sha256"], self.module.sha256_file(Path(tool["executable"])))

    def test_production_cli_loads_inside_wsl_linked_worktree(self) -> None:
        if os.name != "nt" or shutil.which("wsl") is None:
            self.skipTest("WSL linked-worktree regression is Windows-only")
        runner = Path(ARGS.runner).resolve()
        converted = subprocess.run(
            ["wsl", "wslpath", "-a", "-u", str(runner).replace("\\", "/")],
            capture_output=True, check=True,
        ).stdout.decode("utf-8", errors="replace").strip()
        completed = subprocess.run(
            ["wsl", "python3", converted, "--help"],
            capture_output=True, check=False,
        )
        self.assertEqual(
            completed.returncode, 0,
            completed.stderr.decode("utf-8", errors="replace"),
        )
        self.assertIn(b"preflight", completed.stdout)
        repo_wsl = converted.rsplit("/", 4)[0]
        code = (
            "import importlib.util,pathlib;"
            f"p=pathlib.Path({converted!r});"
            "s=importlib.util.spec_from_file_location('runner',p);"
            "m=importlib.util.module_from_spec(s);s.loader.exec_module(m);"
            f"t=m.resolve_git_tool(pathlib.Path({repo_wsl!r}));"
            "print(t['executable']);print(m.git_output(t,'rev-parse','HEAD'))"
        )
        verified = subprocess.run(
            ["wsl", "python3", "-c", code], capture_output=True, check=False
        )
        self.assertEqual(
            verified.returncode, 0,
            verified.stderr.decode("utf-8", errors="replace"),
        )
        lines = verified.stdout.decode("utf-8", errors="replace").splitlines()
        self.assertTrue(lines[0].endswith("git.exe"))
        self.assertEqual(len(lines[1]), 40)

    def test_production_preflight_cli_accepts_semantic_fixture_and_rejects_forgery(self) -> None:
        with tempfile.TemporaryDirectory(prefix="phase8-cli-") as temporary:
            root = Path(temporary)
            scales, shared, step2 = root / "scales", root / "shared", root / "step2"
            identity = write_scale_and_shared_fixture(self.module, scales, shared)
            repo = Path(__file__).resolve().parents[2]
            tool = self.module.resolve_git_tool(repo)
            commit = self.module.git_output(tool, "rev-parse", "HEAD")
            step2_sha = write_step2_fixture(step2, commit, identity)
            build = root / "build" / "apps"
            build.mkdir(parents=True)
            for name in (
                "generate_online_dynamic_workload", "tune_online_dynamic_method",
                "run_online_dynamic_method",
            ):
                (build / name).write_bytes(b"signed executable fixture")
            config = root / "formal.env"
            values = {
                **{key: str(value) for key, value in self.module.FROZEN_CONSTANTS.items()},
                **{
                    key: str(value)
                    for key, value in self.module.CHILD_PROTOCOL_CONSTANTS.items()
                },
                "BUILD_DIR": str(build.parent).replace("\\", "/"),
                "STEP2_FROZEN_COMMIT": commit,
                "STEP2_CHECKSUMS_SHA256": step2_sha,
            }
            config.write_text(
                "\n".join(f"{key}={value}" for key, value in values.items()) + "\n",
                encoding="utf-8",
            )
            meminfo = root / "meminfo"
            gib = 1024**3
            meminfo.write_text(
                f"MemTotal: {40 * gib}\nMemAvailable: {35 * gib}\n"
                "SwapTotal: 0\nSwapFree: 0\n", encoding="utf-8",
            )
            proc = root / "proc" / "1"
            proc.mkdir(parents=True)
            (proc / "cmdline").write_bytes(b"/sbin/init\0")
            (proc / "stat").write_text("1 (init) S 0 1\n", encoding="utf-8")
            (proc / "status").write_text("Name:\tinit\nState:\tS\n", encoding="utf-8")
            launch_marker = root / "monitor-launched"
            stub_monitor = root / "stub_monitor.py"
            stub_report = realistic_monitor("FAILED_UNEXPECTED", 0)
            stub_monitor.write_text(
                "import argparse,json,pathlib,sys\n"
                "p=argparse.ArgumentParser();p.add_argument('--rss-cap-bytes',type=int);"
                "p.add_argument('--report');a,_=p.parse_known_args()\n"
                f"r=json.loads({json.dumps(json.dumps(stub_report))});"
                "r['rss_cap_bytes']=a.rss_cap_bytes\n"
                f"pathlib.Path({str(launch_marker)!r}).write_text('launched')\n"
                "pathlib.Path(a.report).write_text(json.dumps(r))\n"
                "sys.exit(2)\n",
                encoding="utf-8",
            )
            base_command = [
                sys.executable, str(Path(ARGS.runner).resolve()), "--mode", "preflight",
                "--config", str(config), "--frozen-commit", commit,
                "--scale-root", str(scales), "--shared-workload-root", str(shared),
                "--step2-result-root", str(step2), "--repo", str(repo),
                "--meminfo", str(meminfo), "--proc-root", str(proc.parent),
                "--monitor", str(stub_monitor),
            ]
            protected_result = repo / "scripts" / "phase8-forbidden-result"
            protected = subprocess.run(
                [*base_command, "--result-root", str(protected_result)],
                text=True, capture_output=True, check=False,
            )
            self.assertNotEqual(protected.returncode, 0)
            self.assertNotIn("Traceback", protected.stderr)
            self.assertFalse(protected_result.exists())
            good_result = root / "result-good"
            completed = subprocess.run(
                [*base_command, "--result-root", str(good_result)],
                text=True, capture_output=True, check=False,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertEqual(
                json.loads((good_result / "completion_status.json").read_text())["completion_status"],
                "SUCCESS",
            )
            pilot_command = list(base_command)
            pilot_command[pilot_command.index("preflight")] = "pilot"
            pilot = subprocess.run(
                [*pilot_command, "--result-root", str(good_result)],
                text=True, capture_output=True, check=False,
            )
            self.assertNotEqual(pilot.returncode, 0)
            self.assertTrue(launch_marker.is_file(), pilot.stderr)
            pilot_completion = json.loads(
                (good_result / "completion_status.json").read_text(encoding="utf-8")
            )
            self.assertEqual(pilot_completion["completion_status"], "FAILED_UNEXPECTED")
            self.assertEqual(pilot_completion["children_launched_this_invocation"], 1)

            forged = shared / "500k"
            for path in forged.rglob("*"):
                if path.is_file():
                    path.chmod(path.stat().st_mode | stat.S_IWUSR)
            (forged / "online_groundtruth.odgt").write_bytes(b"forged")
            catalog = self.module.checksum_tree(forged)
            catalog.pop("checksums.json", None)
            catalog.pop("completion_status.json", None)
            write_json(forged / "checksums.json", catalog)
            completion = json.loads((forged / "completion_status.json").read_text())
            completion["checksum_catalog_sha256"] = file_digest(forged / "checksums.json")
            write_json(forged / "completion_status.json", completion)
            for path in forged.rglob("*"):
                if path.is_file():
                    path.chmod(path.stat().st_mode & ~stat.S_IWUSR)
            bad_result = root / "result-bad"
            rejected = subprocess.run(
                [*base_command, "--result-root", str(bad_result)],
                text=True, capture_output=True, check=False,
            )
            self.assertNotEqual(rejected.returncode, 0)
            self.assertIn("ODGT", rejected.stderr)

    def test_production_preflight_cli_accepts_designated_nested_shared_layout(self) -> None:
        with tempfile.TemporaryDirectory(prefix="phase8-cli-nested-") as temporary:
            root = Path(temporary)
            repo = root / "repo"
            repo.mkdir()
            subprocess.run(["git", "init", "-q", str(repo)], check=True)
            subprocess.run(
                ["git", "-C", str(repo), "config", "user.email", "test@example.com"],
                check=True,
            )
            subprocess.run(
                ["git", "-C", str(repo), "config", "user.name", "Phase8 Test"],
                check=True,
            )
            (repo / ".gitignore").write_text("results/\n", encoding="utf-8")
            monitor = repo / "scripts" / "stub_monitor.py"
            monitor.parent.mkdir(parents=True)
            launch_marker = root / "monitor-launched"
            monitor.write_text(
                "import pathlib\n"
                f"pathlib.Path({str(launch_marker)!r}).write_text('launched')\n",
                encoding="utf-8",
            )
            subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
            subprocess.run(
                ["git", "-C", str(repo), "commit", "-qm", "fixture"], check=True,
            )
            tool = self.module.resolve_git_tool(repo)
            commit = self.module.git_output(tool, "rev-parse", "HEAD")

            result = repo / "results" / "phase8-scalability-formal-001"
            shared = result / "shared_workloads"
            scales, step2 = root / "scales", root / "step2"
            identity = write_scale_and_shared_fixture(self.module, scales, shared)
            before_shared = {
                path.relative_to(shared).as_posix(): file_digest(path)
                for path in shared.rglob("*") if path.is_file()
            }
            step2_sha = write_step2_fixture(step2, commit, identity)
            build = root / "build" / "apps"
            build.mkdir(parents=True)
            for name in (
                "generate_online_dynamic_workload", "tune_online_dynamic_method",
                "run_online_dynamic_method",
            ):
                (build / name).write_bytes(b"signed executable fixture")
            values = {
                **{key: str(value) for key, value in self.module.FROZEN_CONSTANTS.items()},
                **{
                    key: str(value)
                    for key, value in self.module.CHILD_PROTOCOL_CONSTANTS.items()
                },
                "BUILD_DIR": str(build.parent).replace("\\", "/"),
                "STEP2_FROZEN_COMMIT": commit,
                "STEP2_CHECKSUMS_SHA256": step2_sha,
            }
            config = root / "formal.env"
            config.write_text(
                "\n".join(f"{key}={value}" for key, value in values.items()) + "\n",
                encoding="utf-8",
            )
            gib = 1024**3
            meminfo = root / "meminfo"
            meminfo.write_text(
                f"MemTotal: {40 * gib}\nMemAvailable: {35 * gib}\n"
                "SwapTotal: 0\nSwapFree: 0\n", encoding="utf-8",
            )
            proc = root / "proc" / "1"
            proc.mkdir(parents=True)
            (proc / "cmdline").write_bytes(b"/sbin/init\0")
            (proc / "stat").write_text("1 (init) S 0 1\n", encoding="utf-8")
            (proc / "status").write_text("Name:\tinit\nState:\tS\n", encoding="utf-8")

            completed = subprocess.run([
                sys.executable, str(Path(ARGS.runner).resolve()),
                "--mode", "preflight", "--config", str(config),
                "--frozen-commit", commit, "--result-root", str(result),
                "--scale-root", str(scales), "--shared-workload-root", str(shared),
                "--step2-result-root", str(step2), "--repo", str(repo),
                "--meminfo", str(meminfo), "--proc-root", str(proc.parent),
                "--monitor", str(monitor),
            ], text=True, capture_output=True, check=False)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            completion = json.loads(
                (result / "completion_status.json").read_text(encoding="utf-8")
            )
            self.assertEqual(completion["completion_status"], "SUCCESS")
            self.assertEqual(completion["children_launched"], 0)
            self.assertFalse(launch_marker.exists())
            after_shared = {
                path.relative_to(shared).as_posix(): file_digest(path)
                for path in shared.rglob("*") if path.is_file()
            }
            self.assertEqual(after_shared, before_shared)

    def test_formal_commit_binding_is_one_way_and_content_authenticated(self) -> None:
        with tempfile.TemporaryDirectory(prefix="phase8-bind-") as temp:
            repo = Path(temp) / "repo"
            repo.mkdir()
            subprocess.run(["git", "init", "-q", str(repo)], check=True)
            subprocess.run(["git", "-C", str(repo), "config", "user.email", "test@example.com"], check=True)
            subprocess.run(["git", "-C", str(repo), "config", "user.name", "Phase8 Test"], check=True)
            tracked = repo / "runner.py"
            tracked.write_text("frozen = 1\n", encoding="utf-8")
            subprocess.run(["git", "-C", str(repo), "add", "runner.py"], check=True)
            subprocess.run(["git", "-C", str(repo), "commit", "-qm", "base"], check=True)
            tool = self.module.resolve_git_tool(repo)
            base = self.module.git_output(tool, "rev-parse", "HEAD")
            tracked.write_text("frozen = 2\n", encoding="utf-8")
            pilot = self.module.build_pilot_source_identity(repo, tool, base, [tracked])
            subprocess.run(["git", "-C", str(repo), "add", "runner.py"], check=True)
            subprocess.run(["git", "-C", str(repo), "commit", "-qm", "formal ready"], check=True)
            binding_path = Path(temp) / "binding.json"
            binding = self.module.bind_formal_commit(binding_path, repo, tool, pilot)
            self.assertEqual(binding["parent_commit"], base)
            self.assertEqual(binding["formal_commit"], self.module.git_output(tool, "rev-parse", "HEAD"))
            self.assertEqual(self.module.bind_formal_commit(binding_path, repo, tool, pilot), binding)
            tracked.write_text("tampered\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "content"):
                self.module.validate_formal_binding(binding_path, repo, tool, pilot)

            tracked.write_text("frozen = 2\n", encoding="utf-8")
            forged_pilot = json.loads(json.dumps(pilot))
            forged_pilot["pilot_base_commit"] = "0" * 40
            forged_binding = dict(binding)
            forged_binding["pilot_base_commit"] = "0" * 40
            write_json(binding_path, forged_binding)
            with self.assertRaisesRegex(ValueError, "parent"):
                self.module.validate_formal_binding(
                    binding_path, repo, tool, forged_pilot
                )

    def test_completed_pilot_resume_accepts_exact_formal_ready_child_commit(self) -> None:
        with tempfile.TemporaryDirectory(prefix="phase8-pilot-commit-resume-") as temp:
            root = Path(temp)
            repo = root / "repo"
            repo.mkdir()
            subprocess.run(["git", "init", "-q", str(repo)], check=True)
            subprocess.run(
                ["git", "-C", str(repo), "config", "user.email", "test@example.com"],
                check=True,
            )
            subprocess.run(
                ["git", "-C", str(repo), "config", "user.name", "Phase8 Test"],
                check=True,
            )
            runner = repo / "scripts" / "runner.py"
            runner.parent.mkdir()
            runner.write_text("base = 1\n", encoding="utf-8")
            subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
            subprocess.run(["git", "-C", str(repo), "commit", "-qm", "base"], check=True)
            tool = self.module.resolve_git_tool(repo)
            base = self.module.git_output(tool, "rev-parse", "HEAD")

            runner.write_text("formal_ready = 1\n", encoding="utf-8")
            pilot = self.module.build_pilot_source_identity(repo, tool, base, [runner])
            pilot["change_inventory"] = self.module.build_pilot_change_inventory(
                repo, tool, base
            )
            source_path = root / "pilot_source_identity.json"
            binding_path = root / "formal_commit_binding.json"
            write_json(source_path, pilot)
            subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
            subprocess.run(
                ["git", "-C", str(repo), "commit", "-qm", "formal ready"], check=True,
            )
            formal_commit = self.module.git_output(tool, "rev-parse", "HEAD")

            observed, binding = self.module.prepare_pilot_source_for_run(
                "pilot", source_path, binding_path, repo, tool, formal_commit, [runner]
            )
            self.assertEqual(observed, pilot)
            self.assertEqual(binding["parent_commit"], base)
            self.assertEqual(binding["formal_commit"], formal_commit)
            self.assertEqual(
                self.module.prepare_pilot_source_for_run(
                    "pilot", source_path, binding_path, repo, tool,
                    formal_commit, [runner],
                ),
                (pilot, binding),
            )
            with self.assertRaisesRegex(ValueError, "cannot launch"):
                self.module.reject_post_commit_pilot_launch(binding, ("cell", 250_000, 2025))
            self.module.reject_post_commit_pilot_launch(binding, None)

            runner.write_text("tampered\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "content"):
                self.module.prepare_pilot_source_for_run(
                    "pilot", source_path, binding_path, repo, tool,
                    formal_commit, [runner],
                )

    def test_filemode_false_normalizes_drvfs_untracked_inventory(self) -> None:
        with tempfile.TemporaryDirectory(prefix="phase8-pilot-filemode-") as temp:
            root = Path(temp)
            repo = root / "repo"
            repo.mkdir()
            subprocess.run(["git", "init", "-q", str(repo)], check=True)
            subprocess.run(
                ["git", "-C", str(repo), "config", "user.email", "test@example.com"],
                check=True,
            )
            subprocess.run(
                ["git", "-C", str(repo), "config", "user.name", "Phase8 Test"],
                check=True,
            )
            subprocess.run(
                ["git", "-C", str(repo), "config", "core.filemode", "false"],
                check=True,
            )
            (repo / "base.txt").write_text("base\n", encoding="utf-8")
            subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
            subprocess.run(["git", "-C", str(repo), "commit", "-qm", "base"], check=True)
            tool = self.module.resolve_git_tool(repo)
            base = self.module.git_output(tool, "rev-parse", "HEAD")
            added = repo / "new.py"
            added.write_text("new = 1\n", encoding="utf-8")

            pilot = self.module.build_pilot_source_identity(repo, tool, base, [added])
            self.assertEqual(pilot["change_inventory"]["new.py"]["mode"], "100644")

            legacy = json.loads(json.dumps(pilot))
            legacy["change_inventory"]["new.py"]["mode"] = "100755"
            subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
            subprocess.run(
                ["git", "-C", str(repo), "commit", "-qm", "formal ready"], check=True,
            )
            binding = self.module.bind_formal_commit(
                root / "binding.json", repo, tool, legacy
            )
            self.assertEqual(binding["parent_commit"], base)
            self.assertEqual(
                self.module.validate_formal_binding(
                    root / "binding.json", repo, tool, legacy
                ),
                binding,
            )

    def test_formal_commit_binding_rejects_wrong_parent(self) -> None:
        with tempfile.TemporaryDirectory(prefix="phase8-bind-parent-") as temp:
            repo = Path(temp) / "repo"
            repo.mkdir()
            subprocess.run(["git", "init", "-q", str(repo)], check=True)
            subprocess.run(["git", "-C", str(repo), "config", "user.email", "test@example.com"], check=True)
            subprocess.run(["git", "-C", str(repo), "config", "user.name", "Phase8 Test"], check=True)
            tracked = repo / "runner.py"
            tracked.write_text("one\n", encoding="utf-8")
            subprocess.run(["git", "-C", str(repo), "add", "runner.py"], check=True)
            subprocess.run(["git", "-C", str(repo), "commit", "-qm", "base"], check=True)
            tool = self.module.resolve_git_tool(repo)
            base = self.module.git_output(tool, "rev-parse", "HEAD")
            tracked.write_text("two\n", encoding="utf-8")
            pilot = self.module.build_pilot_source_identity(
                repo, tool, base, [tracked]
            )
            pilot["pilot_base_commit"] = "0" * 40
            subprocess.run(["git", "-C", str(repo), "add", "runner.py"], check=True)
            subprocess.run(["git", "-C", str(repo), "commit", "-qm", "formal"], check=True)
            with self.assertRaisesRegex(ValueError, "parent"):
                self.module.bind_formal_commit(Path(temp) / "binding.json", repo, tool, pilot)

    def test_formal_binding_rejects_any_extra_committed_path(self) -> None:
        for extra_relative in ("src/extra.cpp", "notes/extra.txt"):
            with self.subTest(extra=extra_relative), tempfile.TemporaryDirectory(
                prefix="phase8-bind-extra-"
            ) as temporary:
                repo = Path(temporary) / "repo"
                repo.mkdir()
                subprocess.run(["git", "init", "-q", str(repo)], check=True)
                subprocess.run(["git", "-C", str(repo), "config", "user.email", "test@example.com"], check=True)
                subprocess.run(["git", "-C", str(repo), "config", "user.name", "Phase8 Test"], check=True)
                runner = repo / "scripts" / "runner.py"
                runner.parent.mkdir()
                runner.write_text("base\n", encoding="utf-8")
                subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
                subprocess.run(["git", "-C", str(repo), "commit", "-qm", "base"], check=True)
                tool = self.module.resolve_git_tool(repo)
                base = self.module.git_output(tool, "rev-parse", "HEAD")
                runner.write_text("formal\n", encoding="utf-8")
                pilot = self.module.build_pilot_source_identity(
                    repo, tool, base, [runner]
                )
                pilot["change_inventory"] = self.module.build_pilot_change_inventory(
                    repo, tool, base
                )
                extra = repo / extra_relative
                extra.parent.mkdir(parents=True, exist_ok=True)
                extra.write_text("unexpected\n", encoding="utf-8")
                subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
                subprocess.run(["git", "-C", str(repo), "commit", "-qm", "formal"], check=True)
                with self.assertRaisesRegex(ValueError, "inventory"):
                    self.module.bind_formal_commit(
                        Path(temporary) / "binding.json", repo, tool, pilot
                    )

    def test_formal_analysis_pipeline_is_ordered_checked_and_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            result = base / "result"
            result.mkdir()
            step2 = base / "step2"
            step2.mkdir()
            write_json(result / "manifest.json", {"identity": "frozen"})
            write_json(result / "scale_100k_reuse_audit.json", {"reuse_allowed": True})
            aggregator = base / "aggregate.py"
            plotter = base / "plot.py"
            note = base / "note.py"
            write_analysis_pipeline_stub(aggregator, "aggregate")
            write_analysis_pipeline_stub(plotter, "plot")
            write_analysis_pipeline_stub(note, "note")
            for mode, completion in (
                ("preflight", "SUCCESS"), ("pilot", "SUCCESS"),
                ("formal", "PARTIAL"),
            ):
                self.assertEqual(
                    self.module.maybe_run_scalability_analysis(
                        mode, completion, result, step2, base,
                        aggregator, plotter, note,
                    ),
                    "NOT_FORMAL_SUCCESS",
                )
            self.assertFalse((base / "analysis-order.log").exists())
            outcome = self.module.maybe_run_scalability_analysis(
                "formal", "SUCCESS", result, step2, base,
                aggregator, plotter, note,
            )
            self.assertEqual(outcome, "RAN")
            log = base / "analysis-order.log"
            self.assertEqual(log.read_text().splitlines(), ["aggregate", "plot", "note"])
            self.assertEqual(
                self.module.run_scalability_analysis_pipeline(
                    result, step2, base, aggregator, plotter, note
                ),
                "REUSED",
            )
            self.assertEqual(log.read_text().splitlines(), ["aggregate", "plot", "note"])

            self.module.scalability_note_path(note).write_text(
                "# stale measured note\n", encoding="utf-8"
            )
            self.assertEqual(
                self.module.run_scalability_analysis_pipeline(
                    result, step2, base, aggregator, plotter, note
                ),
                "RAN",
            )
            self.assertEqual(
                log.read_text().splitlines(),
                ["aggregate", "plot", "note", "aggregate", "plot", "note"],
            )

            (result / "plots/diagnostic_scalability_qps.svg").unlink()
            write_analysis_pipeline_stub(plotter, "plot", exit_code=7)
            with self.assertRaisesRegex(ValueError, "plotter.*7"):
                self.module.run_scalability_analysis_pipeline(
                    result, step2, base, aggregator, plotter, note
                )
            self.assertEqual(log.read_text().splitlines()[-2:], ["aggregate", "plot"])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runner", required=True)
    args, remaining = parser.parse_known_args()
    global ARGS
    ARGS = args
    return argparse.Namespace(remaining=remaining)


if __name__ == "__main__":
    parsed = parse_args()
    unittest.main(argv=["test_phase8_scalability_runner.py", *parsed.remaining])
