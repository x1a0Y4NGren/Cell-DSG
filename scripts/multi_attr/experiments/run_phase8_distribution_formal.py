#!/usr/bin/env python3
"""Resumable Phase 8 controlled attribute-distribution formal benchmark."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shlex
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import NamedTuple


DISTRIBUTIONS = ("Uniform", "Zipf-0.50", "Zipf-0.75", "Zipf-0.90")
SLUGS = {
    "Uniform": "uniform", "Zipf-0.50": "zipf-0.50",
    "Zipf-0.75": "zipf-0.75", "Zipf-0.90": "zipf-0.90",
}
THETA = {"Uniform": None, "Zipf-0.50": 0.50,
         "Zipf-0.75": 0.75, "Zipf-0.90": 0.90}
METHODS = ("cell", "hnsw", "primary", "winfilter-p1")
SEEDS = (2025, 2026, 2027, 2028, 2029)
RATIOS = ("0.01", "0.08", "0.64")
CONFIG_EXPECTED = {
    "MODE": "formal", "DATASET": "sift100k", "N": "100000",
    "QUERY_NUM": "1200", "TEST_QUERY_COUNT": "1000",
    "VALIDATION_QUERY_COUNT": "200", "QUERY_K": "10",
    "INITIAL_SIZE": "25000", "BATCH_SIZE": "5000",
    "WORKLOAD_SEED": "2025", "FIXED_SEARCH_EF": "200",
    "FIXED_CANDIDATE_POOL_SIZE": "100", "SEGMENTS_PER_ATTR": "4",
    "MIN_CELL_SIZE": "64", "DSG_K": "16",
    "DSG_EF_CONSTRUCTION": "200", "DSG_EF_MAX": "500",
    "DSG_ALPHA": "1.2", "SKIP_TUNING": "0", "MAX_BATCHES": "0",
}


class ChildSpec(NamedTuple):
    distribution: str
    seed: int
    method: str

    @property
    def key(self) -> str:
        return f"{SLUGS[self.distribution]}_seed_{self.seed}_{self.method}"


class WorkloadIdentity(NamedTuple):
    attrs_sha256: str
    range_sha256: dict[str, str]
    test_query_ids: tuple[int, ...]
    validation_query_ids: tuple[int, ...]


def child_specs(mode: str) -> list[ChildSpec]:
    if mode == "pilot":
        distributions, seeds = ("Zipf-0.75",), (2025,)
    elif mode == "formal":
        distributions, seeds = DISTRIBUTIONS, SEEDS
    else:
        raise ValueError(f"unknown mode: {mode}")
    return [
        ChildSpec(distribution, seed, method)
        for distribution in distributions
        for seed in seeds
        for method in METHODS
    ]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, delete=False
    ) as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
        temporary = Path(handle.name)
    os.replace(temporary, path)


def load_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as source:
        value = json.load(source)
    if not isinstance(value, dict):
        raise ValueError(f"JSON root is not an object: {path}")
    return value


def validate_config_values(values: dict[str, str]) -> dict[str, str]:
    for key, expected in CONFIG_EXPECTED.items():
        if values.get(key) != expected:
            raise ValueError(
                f"formal config {key} must be {expected}, observed {values.get(key)}"
            )
    if values.get("RANGE_REFERENCE_MODE") != "generate":
        raise ValueError("formal config must generate corrected ranges")
    if values.get("RANGE_GENERATION_MODE") != "distribution_matched":
        raise ValueError("formal config must use distribution_matched")
    return values


def source_config(path: Path) -> dict[str, str]:
    command = [
        "bash", "-c", 'set -a; source "$1"; set +a; env -0', "bash", str(path)
    ]
    completed = subprocess.run(command, capture_output=True, check=False)
    if completed.returncode:
        raise ValueError(
            f"could not source config {path}: "
            + completed.stderr.decode(errors="replace")
        )
    values = {}
    for item in completed.stdout.split(b"\0"):
        if b"=" in item:
            key, value = item.split(b"=", 1)
            values[key.decode(errors="replace")] = value.decode(errors="replace")
    return validate_config_values(values)


def resume_decision(child: Path) -> str:
    if not child.exists():
        return "run"
    completion = child / "completion_status.json"
    if not completion.is_file():
        raise ValueError(f"existing child is incomplete; refusing overwrite: {child}")
    try:
        successful = load_json(completion).get("completion_status") == "SUCCESS"
    except (OSError, ValueError, json.JSONDecodeError) as error:
        raise ValueError(f"existing child is incomplete: {child}") from error
    if not successful:
        raise ValueError(f"existing child is incomplete; refusing overwrite: {child}")
    return "validate"


def validate_completed_child(
    child: Path,
    monitor_path: Path,
    spec: ChildSpec,
    commit: str,
    expected: WorkloadIdentity,
) -> None:
    completion = load_json(child / "completion_status.json")
    config = load_json(child / "run_config.json")
    workload = load_json(child / "workload" / "workload_manifest.json")
    monitor = load_json(monitor_path)
    if completion.get("completion_status") != "SUCCESS":
        raise ValueError(f"child completion identity is not successful: {spec.key}")
    if (
        config.get("git_commit") != commit
        or config.get("dataset") != "sift100k"
        or config.get("repeat_seeds") != [spec.seed]
        or config.get("methods") != [spec.method]
    ):
        raise ValueError(f"child identity mismatch: {spec.key}")
    if config.get("attrs_sha256") != expected.attrs_sha256:
        raise ValueError(f"child workload identity attrs mismatch: {spec.key}")
    if (
        workload.get("range_generation_mode") != "distribution_matched"
        or workload.get("used_query_count") != 1200
        or tuple(workload.get("test_query_ids", ())) != expected.test_query_ids
        or tuple(workload.get("validation_query_ids", ()))
        != expected.validation_query_ids
        or workload.get("range_sha256") != expected.range_sha256
    ):
        raise ValueError(f"child workload identity mismatch: {spec.key}")
    invalid_monitor = any((
        monitor.get("paper_result_valid") is not True,
        monitor.get("resource_violation") is not False,
        monitor.get("child_exit_status") != 0,
        monitor.get("swap_in_delta_pages") != 0,
        monitor.get("swap_out_delta_pages") != 0,
        monitor.get("oom_detected") is not False,
        monitor.get("surviving_descendants_detected") is not False,
    ))
    if invalid_monitor:
        raise ValueError(f"child resource identity mismatch: {spec.key}")
    required = (
        child / "tuning" / "selected_params.csv",
        child / "tuning" / "all_trials.csv",
        child / "raw" / "checkpoint_metrics.csv",
        child / "logs" / "repeat_01" / f"{spec.method}.resource.txt",
    )
    if any(not path.is_file() or path.stat().st_size == 0 for path in required):
        raise ValueError(f"child output schema incomplete: {spec.key}")


def expected_workload_identity(
    audit_root: Path, reference_manifest: dict, distribution: str
) -> WorkloadIdentity:
    checksums = load_json(audit_root / "checksums.json")
    value = checksums[distribution]
    ranges = value["ranges"]
    by_ratio = {}
    for filename, digest in ranges.items():
        ratio = "0.01" if "01pct" in filename else (
            "0.08" if "08pct" in filename else "0.64"
        )
        by_ratio[ratio] = digest
    if set(by_ratio) != set(RATIOS):
        raise ValueError(f"formal audit range set incomplete: {distribution}")
    return WorkloadIdentity(
        attrs_sha256=value["attributes"],
        range_sha256=by_ratio,
        test_query_ids=tuple(reference_manifest["test_query_ids"]),
        validation_query_ids=tuple(reference_manifest["validation_query_ids"]),
    )


def validate_workload_audit(root: Path, reference_manifest: dict) -> None:
    required = (
        "checksums.json", "query_selectivity_details.csv",
        "query_selectivity_summary.csv", "cell_occupancy_summary.csv",
        "query_touched_cells_summary.csv", "promotion_potential.csv",
    )
    if any(not (root / name).is_file() for name in required):
        raise ValueError(f"formal workload audit is incomplete: {root}")
    with (root / "query_selectivity_details.csv").open(
        newline="", encoding="utf-8"
    ) as source:
        rows = list(csv.DictReader(source))
    if len(rows) != 4 * 3 * 1200:
        raise ValueError("formal selectivity row count mismatch")
    for row in rows:
        if int(row["actual_count"]) != int(row["target_count"]):
            raise ValueError("formal selectivity exact-target audit failed")
    identities = [
        expected_workload_identity(root, reference_manifest, distribution)
        for distribution in DISTRIBUTIONS
    ]
    if any(identity.test_query_ids != tuple(range(1000)) for identity in identities):
        raise ValueError("formal test split differs from frozen manifest")
    if any(
        identity.validation_query_ids != tuple(range(1000, 1200))
        for identity in identities
    ):
        raise ValueError("formal validation split differs from frozen manifest")


def query_vector_split_audit(query_path: Path, reference_manifest: dict) -> dict:
    with query_path.open("rb") as source:
        header = source.read(8)
        if len(header) != 8:
            raise ValueError("truncated query vector header")
        count, dimension = struct.unpack("<II", header)
        payload = source.read()
    row_bytes = dimension * 4
    if len(payload) != count * row_bytes:
        raise ValueError("query vector shape mismatch")
    rows = [payload[index * row_bytes:(index + 1) * row_bytes]
            for index in range(count)]
    test_ids = tuple(reference_manifest["test_query_ids"])
    validation_ids = tuple(reference_manifest["validation_query_ids"])
    if set(test_ids) & set(validation_ids):
        raise ValueError("validation/test query IDs overlap")
    test_vectors = {rows[index] for index in test_ids}
    validation_vectors = {rows[index] for index in validation_ids}
    duplicate_vectors = test_vectors & validation_vectors
    if duplicate_vectors:
        raise ValueError("validation/test query vectors overlap")
    return {
        "format_version": 1,
        "test_query_count": len(test_ids),
        "validation_query_count": len(validation_ids),
        "test_query_ids": list(test_ids),
        "validation_query_ids": list(validation_ids),
        "query_id_overlap_count": 0,
        "query_vector_overlap_count": 0,
        "range_split_mapping": "RANGE row query_id follows frozen query split",
        "parameter_selection_source": "validation queries only",
        "test_recall_used_for_selection": False,
        "test_qps_used_for_selection": False,
        "workload_changes_across_repeat_seeds": False,
        "status": "PASS",
    }


def git_output(repo: Path, *args: str) -> str:
    command = ["git"]
    git_entry = repo / ".git"
    if git_entry.is_file():
        line = git_entry.read_text(encoding="utf-8").strip()
        if not line.startswith("gitdir: "):
            raise ValueError(f"invalid linked-worktree pointer: {git_entry}")
        raw = line.removeprefix("gitdir: ")
        if len(raw) >= 3 and raw[1:3] == ":/":
            raw = f"/mnt/{raw[0].lower()}/{raw[3:]}"
        git_directory = Path(raw)
        if not git_directory.is_dir():
            raise ValueError(f"linked-worktree Git directory is missing: {git_directory}")
        command.extend([
            "--git-dir", str(git_directory), "--work-tree", str(repo)
        ])
    else:
        command.extend(["-C", str(repo)])
    return subprocess.check_output(
        [*command, *args], text=True
    ).strip()


def check_source_state(repo: Path, commit: str, formal: bool) -> str:
    observed = git_output(repo, "rev-parse", "HEAD")
    if observed != commit:
        raise ValueError(
            f"frozen commit mismatch: expected {commit}, observed {observed}"
        )
    diff = git_output(repo, "status", "--porcelain", "--untracked-files=no")
    if formal and diff:
        raise ValueError("formal source changed after frozen commit")
    return hashlib.sha256(diff.encode()).hexdigest()


def run_checked(command: list[str], **kwargs) -> subprocess.CompletedProcess:
    completed = subprocess.run(command, check=False, **kwargs)
    if completed.returncode:
        raise ValueError(
            f"command failed ({completed.returncode}): "
            + " ".join(shlex.quote(value) for value in command)
        )
    return completed


def prepare_workload_audit(
    args: argparse.Namespace, values: dict[str, str], reference: Path
) -> Path:
    root = args.result_root / "workload_audit"
    manifest = load_json(reference / "workload" / "workload_manifest.json")
    if root.exists():
        validate_workload_audit(root, manifest)
        return root
    command = [
        sys.executable, str(args.preflight_driver),
        "--attribute-generator", str(args.attribute_generator),
        "--auditor", str(args.auditor), "--python", sys.executable,
        "--uniform-attrs", values["ATTRS_PATH"],
        "--initial-labels", values["INITIAL_LABELS_PATH"],
        "--remaining-labels", values["REMAINING_LABELS_PATH"],
        "--legacy-ranges", str(reference / "workload" / "ranges"),
        "--output", str(root), "--query-count", "1200",
    ]
    run_checked(command)
    (root / "README.md").write_text(
        "# Phase 8 formal workload audit\n\n"
        "These are deterministic q1200 workload artifacts for the controlled "
        "Uniform and Zipfian distribution benchmark. The corrected "
        "distribution-matched generator preserves frozen formal-002 a0 bounds.\n",
        encoding="utf-8",
    )
    validate_workload_audit(root, manifest)
    return root


def child_path(root: Path, spec: ChildSpec) -> Path:
    return (
        root / "child_runs" / SLUGS[spec.distribution]
        / f"seed_{spec.seed}" / spec.method
    )


def update_manifest(
    root: Path, mode: str, commit: str, specs: list[ChildSpec], started: str
) -> None:
    rows = []
    successful = 0
    for spec in specs:
        child = child_path(root, spec)
        monitor = root / "monitoring" / f"{spec.key}.json"
        status = "SUCCESS" if (
            (child / "completion_status.json").is_file() and monitor.is_file()
        ) else "PENDING"
        successful += status == "SUCCESS"
        rows.append({
            "distribution": spec.distribution,
            "theta": THETA[spec.distribution],
            "seed": spec.seed, "method": spec.method,
            "status": status,
            "result_path": str(child.relative_to(root)),
            "monitor_path": str(monitor.relative_to(root)),
        })
    atomic_json(root / "manifest.json", {
        "format_version": 1, "mode": mode,
        "frozen_experiment_commit": commit,
        "formal_002_frozen_commit": "0aba9629c0bd4ffa6e31078db450876552dbb9a7",
        "dataset": "sift100k", "distributions": list(DISTRIBUTIONS),
        "methods": list(METHODS), "seeds": list(SEEDS),
        "ratios": [0.01, 0.08, 0.64],
        "expected_child_count": len(specs),
        "actual_child_count": sum(row["status"] != "PENDING" for row in rows),
        "successful_child_count": successful,
        "failed_child_count": 0,
        "process_concurrency": 1,
        "execution_order": "distribution -> repeat seed -> method",
        "start_time_utc": started,
        "children": rows,
    })


def append_command(path: Path, command: list[str], env: dict[str, str]) -> None:
    selected = {
        key: env[key] for key in (
            "ATTRS_PATH", "FROZEN_RANGES_ROOT", "RUN_METHODS",
            "REPEAT_SEEDS", "TUNING_SEED", "OMP_NUM_THREADS", "RESULT_ROOT",
            "GIT_COMMIT_OVERRIDE",
        )
    }
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"environment": selected, "command": command},
                                sort_keys=True) + "\n")


def run_child(
    args: argparse.Namespace,
    values: dict[str, str],
    audit_root: Path,
    reference_manifest: dict,
    spec: ChildSpec,
) -> None:
    child = child_path(args.result_root, spec)
    monitor_path = args.result_root / "monitoring" / f"{spec.key}.json"
    expected = expected_workload_identity(
        audit_root, reference_manifest, spec.distribution
    )
    decision = resume_decision(child)
    if decision == "validate":
        validate_completed_child(child, monitor_path, spec, args.frozen_commit,
                                 expected)
        print(f"[Phase8Formal] resume validated {spec.key}", flush=True)
        return

    gate_path = args.result_root / "resource_gates" / f"{spec.key}.json"
    stdout_path = args.result_root / "logs" / f"{spec.key}.stdout.log"
    stderr_path = args.result_root / "logs" / f"{spec.key}.stderr.log"
    vmstat_path = args.result_root / "monitoring" / f"{spec.key}.vmstat.log"
    for path in (gate_path, monitor_path, stdout_path, stderr_path, vmstat_path):
        if path.exists():
            raise ValueError(f"duplicate rerun artifact exists: {path}")
        path.parent.mkdir(parents=True, exist_ok=True)

    gate_command = [
        sys.executable, str(args.resource_gate), "gate",
        "--pilot-result-root", str(args.pilot_resource_root),
        "--dataset", "sift100k", "--method", spec.method,
        "--disk-path", str(args.result_root.parent),
        "--min-disk-free-gib", str(args.min_disk_free_gib),
        "--output", str(gate_path),
    ]
    run_checked(gate_command)
    gate = load_json(gate_path)
    if gate.get("formal_run_allowed") is not True:
        raise ValueError(f"resource gate blocked {spec.key}")

    environment = dict(os.environ)
    environment.update(values)
    environment.update({
        "ATTRS_PATH": str(
            audit_root / "workloads" / SLUGS[spec.distribution] / "attributes.bin"
        ),
        "RANGE_REFERENCE_MODE": "generate",
        "RANGE_GENERATION_MODE": "distribution_matched",
        "FROZEN_RANGES_ROOT": str(audit_root / "frozen_formal_ranges"),
        "RUN_METHODS": spec.method,
        "REPEAT_SEEDS": str(spec.seed),
        "TUNING_SEED": str(spec.seed),
        "OMP_NUM_THREADS": str(args.thread_count),
        "THREAD_COUNT": str(args.thread_count),
        "RESULT_ROOT": str(child),
        "GIT_COMMIT_OVERRIDE": args.frozen_commit,
        "SKIP_PLOTS": "1",
    })
    monitor_command = [
        sys.executable, str(args.process_monitor),
        "--report", str(monitor_path), "--vmstat-log", str(vmstat_path),
        "--required-memory-bytes", str(gate["RequiredMemoryBytes"]),
        "--pre-available-bytes", str(gate["CurrentAvailableMemoryBytes"]),
        "--required-output", str(child / "completion_status.json"),
        "--required-output",
        str(child / "logs" / "repeat_01" / f"{spec.method}.resource.txt"),
        "--", "bash", str(args.child_runner),
    ]
    append_command(args.result_root / "commands.jsonl", monitor_command, environment)
    print(f"[Phase8Formal] start {spec.key}", flush=True)
    with stdout_path.open("w", encoding="utf-8") as stdout, stderr_path.open(
        "w", encoding="utf-8"
    ) as stderr:
        completed = subprocess.run(
            monitor_command, env=environment, stdout=stdout, stderr=stderr,
            check=False,
        )
    if completed.returncode:
        raise ValueError(
            f"monitored child failed ({completed.returncode}): {spec.key}; "
            f"see {stderr_path}"
        )
    validate_completed_child(
        child, monitor_path, spec, args.frozen_commit, expected
    )
    print(f"[Phase8Formal] success {spec.key}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("pilot", "formal"), required=True)
    parser.add_argument("--result-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--frozen-commit", required=True)
    parser.add_argument("--formal-reference-root", type=Path, required=True)
    parser.add_argument("--pilot-resource-root", type=Path, required=True)
    parser.add_argument("--thread-count", type=int, default=8)
    parser.add_argument("--min-disk-free-gib", type=float, default=30.0)
    repo = Path(__file__).resolve().parents[3]
    parser.add_argument(
        "--child-runner", type=Path,
        default=repo / "scripts/multi_attr/experiments/run_phase61_online_dynamic.sh"
    )
    parser.add_argument(
        "--preflight-driver", type=Path,
        default=repo / "scripts/multi_attr/experiments/run_phase8_distribution_preflight.py"
    )
    parser.add_argument(
        "--attribute-generator", type=Path,
        default=repo / "scripts/multi_attr/generate_synthetic_attrs.py"
    )
    parser.add_argument(
        "--auditor", type=Path,
        default=repo / "build/apps/audit_distribution_preflight"
    )
    parser.add_argument(
        "--resource-gate", type=Path,
        default=repo / "scripts/multi_attr/experiments/check_phase7_method_resources.py"
    )
    parser.add_argument(
        "--process-monitor", type=Path,
        default=repo / "scripts/multi_attr/experiments/monitor_phase7_formal_process.py"
    )
    parser.add_argument(
        "--aggregator", type=Path,
        default=repo / "analysis/phase8/aggregate_distribution_formal.py"
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    repo = Path(__file__).resolve().parents[3]
    if len(args.frozen_commit) != 40 or any(
        character not in "0123456789abcdef" for character in args.frozen_commit
    ):
        raise SystemExit("invalid frozen commit")
    values = source_config(args.config)
    for key in (
        "DATASET_PATH", "QUERY_PATH", "ATTRS_PATH", "INITIAL_LABELS_PATH",
        "REMAINING_LABELS_PATH", "SPLIT_SIDECAR_PATH",
    ):
        if not Path(values[key]).is_file():
            raise SystemExit(f"missing formal input {key}: {values[key]}")
    check_source_state(repo, args.frozen_commit, args.mode == "formal")
    reference_manifest_path = (
        args.formal_reference_root / "workload" / "workload_manifest.json"
    )
    reference_manifest = load_json(reference_manifest_path)
    if (
        reference_manifest.get("test_query_ids") != list(range(1000))
        or reference_manifest.get("validation_query_ids")
        != list(range(1000, 1200))
    ):
        raise SystemExit("formal-002 frozen query split differs from q1000/q200")

    args.result_root.mkdir(parents=True, exist_ok=True)
    started_path = args.result_root / "started_utc.txt"
    if not started_path.exists():
        started = subprocess.check_output(
            ["date", "-u", "+%Y-%m-%dT%H:%M:%SZ"], text=True
        ).strip()
        started_path.write_text(started + "\n", encoding="utf-8")
    started = started_path.read_text(encoding="utf-8").strip()
    if (args.result_root / "manifest.json").exists():
        existing = load_json(args.result_root / "manifest.json")
        if (
            existing.get("mode") != args.mode
            or existing.get("frozen_experiment_commit") != args.frozen_commit
        ):
            raise SystemExit("result root identity differs; refusing resume")
    else:
        (args.result_root / "commands.jsonl").touch()

    audit_root = prepare_workload_audit(
        args, values, args.formal_reference_root
    )
    split_audit = query_vector_split_audit(
        Path(values["QUERY_PATH"]), reference_manifest
    )
    atomic_json(args.result_root / "query_split_audit.json", split_audit)
    specs = child_specs(args.mode)
    update_manifest(args.result_root, args.mode, args.frozen_commit, specs, started)
    try:
        for spec in specs:
            check_source_state(repo, args.frozen_commit, args.mode == "formal")
            run_child(args, values, audit_root, reference_manifest, spec)
            update_manifest(
                args.result_root, args.mode, args.frozen_commit, specs, started
            )
    except (OSError, ValueError, json.JSONDecodeError) as error:
        atomic_json(args.result_root / "completion_status.json", {
            "completion_status": "BLOCKED", "reason": str(error)
        })
        print(f"phase8 formal runner blocked: {error}", file=sys.stderr)
        return 2

    run_checked([
        sys.executable, str(args.aggregator), "--mode", args.mode,
        "--result-root", str(args.result_root),
    ])
    atomic_json(args.result_root / "completion_status.json", {
        "completion_status": "SUCCESS", "failure_count": 0,
        "successful_child_count": len(specs),
    })
    print(f"[Phase8Formal] completed {args.mode}: {args.result_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
