#!/usr/bin/env python3

import argparse
import json
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Dict


def executable(path: Path, body: str) -> Path:
    path.write_text("#!/usr/bin/env bash\nset -euo pipefail\n" + body, encoding="utf-8")
    path.chmod(0o755)
    return path


def load_example(path: Path) -> Dict[str, str]:
    script = 'set -a; source "$1"; set +a; env'
    completed = subprocess.run(
        ["bash", "-c", script, "bash", str(path)],
        env=dict(os.environ, DATA_ROOT="/external/datasets", BUILD_DIR="/release/build"),
        text=True,
        capture_output=True,
    )
    assert completed.returncode == 0, completed.stderr
    return dict(line.split("=", 1) for line in completed.stdout.splitlines() if "=" in line)


def assert_repository_ignore_contract(repo: Path) -> None:
    git = "git"
    git_repo = str(repo)
    if os.name != "nt" and os.environ.get("WSL_DISTRO_NAME"):
        git = "git.exe"
        git_repo = subprocess.check_output(
            ["wslpath", "-w", str(repo)], text=True
        ).strip()
    ignored = (
        "results/phase7-fixture/output.jsonl",
        "downloads/sift.tar.gz",
        "datasets/sift1m/raw/sift_base.fvecs",
        "datasets/gist1m/prepared/data.bin",
        "datasets/sift1m/pilot100k/dataset_manifest.json",
        "groundtruth/sift100k/reference.odgt",
        "indexes/sift100k/cell.index",
        "logs/phase7/run.log",
    )
    for candidate in ignored:
        completed = subprocess.run(
            [git, "-C", git_repo, "check-ignore", "-q", candidate],
            text=True,
            capture_output=True,
        )
        assert completed.returncode == 0, candidate
    tracked_example = subprocess.run(
        [git, "-C", git_repo, "check-ignore", "-q", "configs/pilot_sift100k.env.example"],
        text=True,
        capture_output=True,
    )
    assert tracked_example.returncode == 1


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runner", type=Path, required=True)
    args = parser.parse_args()
    repo = args.runner.resolve().parents[3]
    expected_common = {
        "N": "100000",
        "RUN_METHODS": "cell hnsw primary winfilter-p1",
        "RANGE_REFERENCE_MODE": "generate",
        "REPEAT_SEEDS": "2025",
        "INITIAL_SIZE": "25000",
        "BATCH_SIZE": "5000",
        "FIXED_SEARCH_EF": "200",
        "FIXED_CANDIDATE_POOL_SIZE": "100",
        "SEGMENTS_PER_ATTR": "4",
        "MIN_CELL_SIZE": "64",
        "DSG_K": "16",
        "DSG_EF_CONSTRUCTION": "200",
        "DSG_EF_MAX": "500",
        "DSG_ALPHA": "1.2",
        "QUERY_K": "10",
    }
    for filename, dataset, query_num, test_count, validation_count in (
        ("pilot_sift100k.env.example", "sift100k", "1200", "1000", "200"),
        ("pilot_gist100k.env.example", "gist100k", "1000", "900", "100"),
    ):
        config_path = repo / "configs" / filename
        text = config_path.read_text(encoding="utf-8")
        assert "/path/to" not in text and "C:\\" not in text and "D:\\" not in text
        values = load_example(config_path)
        assert values["DATASET"] == dataset
        assert values["QUERY_NUM"] == query_num
        assert values["TEST_QUERY_COUNT"] == test_count
        assert values["VALIDATION_QUERY_COUNT"] == validation_count
        for key, value in expected_common.items():
            assert values[key] == value, (filename, key)
    assert_repository_ignore_contract(repo)

    with tempfile.TemporaryDirectory(prefix="phase7_runner_") as temp:
        root = Path(temp)
        trace = root / "trace.txt"
        manifests = root / "manifests"
        manifests.mkdir()
        configs = {}
        for dataset in ("sift100k", "gist100k"):
            manifest = manifests / f"{dataset}.json"
            manifest.write_text(json.dumps({"dataset": dataset}))
            config = root / f"{dataset}.env"
            config.write_text(
                f'DATASET="{dataset}"\nDATASET_MANIFEST="{manifest}"\n'
                'RUN_METHODS="cell hnsw primary winfilter-p1"\n'
                'RANGE_REFERENCE_MODE="generate"\nREPEAT_SEEDS="2025"\n',
                encoding="utf-8",
            )
            configs[dataset] = config
        child = executable(root / "child.sh", """
printf '%s:%s:%s\n' "$DATASET" "$OMP_NUM_THREADS" "$RUN_METHODS" >> "$PHASE7_TEST_TRACE"
[[ "${FAIL_DATASET:-}" != "$DATASET" ]] || exit 17
mkdir -p "$RESULT_ROOT"
printf '{"completion_status":"SUCCESS"}\n' > "$RESULT_ROOT/completion_status.json"
""")
        aggregator = executable(root / "aggregator.sh", """
printf 'aggregate:%s:%s\n' "$3" "$5" >> "$PHASE7_TEST_TRACE"
mkdir -p "$2/comparison"
printf 'ok\n' > "$2/pilot_decision.md"
""")
        plotter = executable(root / "plotter.sh", """
printf 'plot\n' >> "$PHASE7_TEST_TRACE"
mkdir -p "$2/comparison/figures"
""")
        gate = executable(root / "gate.sh", """
printf 'gate\n' >> "$PHASE7_TEST_TRACE"
exit "${GATE_STATUS:-0}"
""")

        result = root / "result"
        environment = dict(os.environ, RESULT_ROOT=str(result),
            SIFT_CONFIG=str(configs["sift100k"]), GIST_CONFIG=str(configs["gist100k"]),
            THREAD_COUNT="3", PHASE7_CHILD_RUNNER=str(child),
            PHASE7_AGGREGATOR=str(aggregator), PHASE7_PLOTTER=str(plotter),
            PHASE7_RESOURCE_GATE=str(gate), PHASE7_TEST_TRACE=str(trace))
        completed = subprocess.run(["bash", str(args.runner)], env=environment,
                                   text=True, capture_output=True)
        assert completed.returncode == 0, completed.stderr
        lines = trace.read_text().splitlines()
        assert lines[:3] == [
            "gate",
            "sift100k:3:cell hnsw primary winfilter-p1",
            "gist100k:3:cell hnsw primary winfilter-p1",
        ]
        assert lines[-1] == "plot"
        environment_json = json.loads((result / "environment.json").read_text())
        assert {
            "os", "wsl_version", "kernel", "cpu", "physical_cores",
            "logical_cores", "ram_bytes", "compiler", "cmake", "python",
            "openmp", "git_commit", "build_type", "thread_count", "gnu_time",
            "filesystem", "start_time_utc", "end_time_utc",
        } <= set(environment_json)
        assert environment_json["thread_count"] == 3
        assert environment_json["start_time_utc"] <= environment_json["end_time_utc"]
        assert environment_json["git_commit"]
        assert (result / "commands.sh").is_file()
        assert (result / "datasets" / "sift100k_manifest.json").is_file()
        assert (result / "datasets" / "gist100k_manifest.json").is_file()

        refused = subprocess.run(["bash", str(args.runner)], env=environment,
                                 text=True, capture_output=True)
        assert refused.returncode != 0
        assert "exists" in refused.stderr.lower()

        failed_result = root / "failed-result"
        failed_env = dict(environment, RESULT_ROOT=str(failed_result), FAIL_DATASET="gist100k")
        failed = subprocess.run(["bash", str(args.runner)], env=failed_env,
                                text=True, capture_output=True)
        assert failed.returncode != 0
        failed_dirs = list(root.glob("failed-result.failed.*"))
        assert len(failed_dirs) == 1
        assert (failed_dirs[0] / "sift100k" / "completion_status.json").is_file()
        assert not (failed_dirs[0] / "comparison").exists()

        blocked_trace = root / "blocked-trace.txt"
        blocked_env = dict(environment, RESULT_ROOT=str(root / "blocked"),
                           PHASE7_TEST_TRACE=str(blocked_trace), GATE_STATUS="9")
        blocked = subprocess.run(["bash", str(args.runner)], env=blocked_env,
                                 text=True, capture_output=True)
        assert blocked.returncode != 0
        assert blocked_trace.read_text().splitlines() == ["gate"]


if __name__ == "__main__":
    main()
