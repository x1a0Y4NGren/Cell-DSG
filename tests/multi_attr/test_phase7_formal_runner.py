#!/usr/bin/env python3

import argparse
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path


COMMIT = "a" * 40
SEEDS = "2025 2026 2027 2028 2029"
METHODS = "cell hnsw primary winfilter-p1"


def executable(path: Path, body: str) -> Path:
    path.write_text("#!/usr/bin/env bash\nset -euo pipefail\n" + body, encoding="utf-8")
    path.chmod(0o755)
    return path


def config(path: Path, dataset: str, manifest: Path) -> Path:
    path.write_text(
        f'DATASET="{dataset}"\nDATASET_MANIFEST="{manifest}"\n'
        f'RUN_METHODS="{METHODS}"\nREPEAT_SEEDS="{SEEDS}"\n'
        'WORKLOAD_SEED="2025"\nRANGE_REFERENCE_MODE="generate"\n'
        'N="100000"\nINITIAL_SIZE="25000"\nBATCH_SIZE="5000"\n'
        'FIXED_SEARCH_EF="200"\nFIXED_CANDIDATE_POOL_SIZE="100"\n'
        'SEGMENTS_PER_ATTR="4"\nMIN_CELL_SIZE="64"\nDSG_K="16"\n'
        'DSG_EF_CONSTRUCTION="200"\nDSG_EF_MAX="500"\nDSG_ALPHA="1.2"\n'
        'QUERY_K="10"\nSKIP_PLOTS="1"\n',
        encoding="utf-8",
    )
    return path


class FormalRunnerTest(unittest.TestCase):
    def test_repository_formal_configs(self):
        repo = Path(ARGS.runner).resolve().parents[3]
        for filename, dataset, queries, tests, validation in (
            ("formal_sift100k.env.example", "sift100k", "1200", "1000", "200"),
            ("formal_gist100k.env.example", "gist100k", "1000", "900", "100"),
        ):
            path = repo / "configs" / filename
            completed = subprocess.run(
                ["bash", "-c", 'set -a; source "$1"; set +a; env', "bash", str(path)],
                env=dict(os.environ, DATA_ROOT="/external", BUILD_DIR="/release"),
                text=True, capture_output=True,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            values = dict(line.split("=", 1) for line in completed.stdout.splitlines()
                          if "=" in line)
            self.assertEqual(values["DATASET"], dataset)
            self.assertEqual(values["QUERY_NUM"], queries)
            self.assertEqual(values["TEST_QUERY_COUNT"], tests)
            self.assertEqual(values["VALIDATION_QUERY_COUNT"], validation)
            self.assertEqual(values["REPEAT_SEEDS"], SEEDS)
            self.assertEqual(values["RUN_METHODS"], METHODS)
            self.assertEqual(values["SKIP_PLOTS"], "1")

    def setup_case(self, root: Path):
        trace = root / "trace.txt"
        manifests = root / "manifests"
        manifests.mkdir()
        configs = {}
        pilot = root / "pilot"
        for dataset in ("sift100k", "gist100k"):
            manifest = manifests / f"{dataset}.json"
            manifest.write_text(json.dumps({"dataset": dataset}), encoding="utf-8")
            configs[dataset] = config(root / f"{dataset}.env", dataset, manifest)
            workload = pilot / dataset / "workload"
            workload.mkdir(parents=True)
            (workload / "workload_manifest.json").write_text(
                json.dumps({"dataset": dataset, "seed": 2025}), encoding="utf-8"
            )
            resource_logs = pilot / dataset / "logs" / "repeat_01"
            resource_logs.mkdir(parents=True)
            for method in METHODS.split():
                (resource_logs / f"{method}.resource.txt").write_text(
                    f'Command being timed: "run_online_dynamic_method '
                    f'-dataset {dataset} -method {method}"\n'
                    "Maximum resident set size (kbytes): 100\n"
                    "Swaps: 0\nExit status: 0\n",
                    encoding="utf-8",
                )
            source = "sift1m" if dataset == "sift100k" else "gist1m"
            for relative in ("raw/download_manifest.json",
                             "prepared/conversion_manifest.json"):
                path = root / source / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("{}\n", encoding="utf-8")
        child = executable(root / "child.sh", r'''
printf '%s:%s:%s:%s:%s:%s\n' "$DATASET" "$REPEAT_SEEDS" "$RUN_METHODS" "$TUNING_SEED" "$OMP_NUM_THREADS" "$GIT_COMMIT_OVERRIDE" >> "$PHASE7_TEST_TRACE"
if [[ "${FAIL_KEY:-}" == "$DATASET:$REPEAT_SEEDS:$RUN_METHODS" ]]; then
  exit 17
fi
mkdir -p "$RESULT_ROOT"
printf '{"completion_status":"SUCCESS"}\n' > "$RESULT_ROOT/completion_status.json"
mkdir -p "$RESULT_ROOT/logs/repeat_01"
printf 'Maximum resident set size (kbytes): 100\nSwaps: 0\nExit status: 0\n' > "$RESULT_ROOT/logs/repeat_01/$RUN_METHODS.resource.txt"
''')
        aggregator = executable(root / "aggregator.sh", r'''
printf 'aggregate\n' >> "$PHASE7_TEST_TRACE"
mkdir -p "$2/comparison" "$2/paper_export"
printf 'report\n' > "$2/formal_experiment_report.md"
''')
        plotter = executable(root / "plotter.sh", r'''
printf 'plot\n' >> "$PHASE7_TEST_TRACE"
mkdir -p "$2/comparison/figures"
''')
        gate = executable(root / "gate.sh", r'''
mode="$1"
shift
output=""
dataset=""
method=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --output) output="$2"; shift 2 ;;
    --dataset) dataset="$2"; shift 2 ;;
    --method) method="$2"; shift 2 ;;
    *) shift ;;
  esac
done
mkdir -p "$(dirname "$output")"
if [[ "$mode" == table ]]; then
  printf 'table\n' >> "$PHASE7_TEST_TRACE"
  printf 'Dataset,Method,PilotPeakRSSBytes,SafetyFactor,RequiredMemoryBytes,CurrentAvailableMemoryBytes,Pass\n' > "$output"
  exit 0
fi
printf 'gate:%s:%s:%s\n' "$dataset" "$REPEAT_SEEDS" "$method" >> "$PHASE7_TEST_TRACE"
allowed=true
status=0
if [[ "${GATE_FAIL_KEY:-}" == "$dataset:$REPEAT_SEEDS:$method" ]]; then
  allowed=false
  status=2
fi
printf '{"RequiredMemoryBytes":1000,"CurrentAvailableMemoryBytes":2000,"formal_run_allowed":%s}\n' "$allowed" > "$output"
exit "$status"
''')
        monitor = executable(root / "monitor.sh", r'''
report=""
vmstat_log=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --report) report="$2"; shift 2 ;;
    --vmstat-log) vmstat_log="$2"; shift 2 ;;
    --required-output) shift 2 ;;
    --) shift; break ;;
    *) shift 2 ;;
  esac
done
printf 'monitor:%s:%s:%s\n' "$DATASET" "$REPEAT_SEEDS" "$RUN_METHODS" >> "$PHASE7_TEST_TRACE"
set +e
"$@"
child_status=$?
set -e
resource_violation=false
status="$child_status"
if [[ "${MONITOR_FAIL_KEY:-}" == "$DATASET:$REPEAT_SEEDS:$RUN_METHODS" ]]; then
  resource_violation=true
  status=2
fi
mkdir -p "$(dirname "$report")" "$(dirname "$vmstat_log")"
printf 'vmstat\n' > "$vmstat_log"
printf '{"child_exit_status":%s,"resource_violation":%s,"paper_result_valid":%s}\n' "$child_status" "$resource_violation" "$([[ "$status" == 0 ]] && echo true || echo false)" > "$report"
exit "$status"
''')
        validator = executable(root / "validator.sh", r'''
printf 'validate\n' >> "$PHASE7_TEST_TRACE"
while [[ $# -gt 0 ]]; do
  if [[ "$1" == "--output" ]]; then
    mkdir -p "$(dirname "$2")"
    printf '{"status":"SUCCESS"}\n' > "$2"
    break
  fi
  shift
done
''')
        env = dict(
            os.environ, SIFT_CONFIG=str(configs["sift100k"]),
            GIST_CONFIG=str(configs["gist100k"]), THREAD_COUNT="8",
            FROZEN_EXPERIMENT_COMMIT=COMMIT, PHASE7_CHILD_RUNNER=str(child),
            PHASE7_FORMAL_AGGREGATOR=str(aggregator),
            PHASE7_FORMAL_PLOTTER=str(plotter), PHASE7_RESOURCE_GATE=str(gate),
            PHASE7_PROCESS_MONITOR=str(monitor),
            PHASE7_DATA_VALIDATOR=str(validator), DATA_ROOT=str(root),
            PHASE7_PILOT_RESULT_ROOT=str(pilot),
            PHASE7_TEST_TRACE=str(trace), PHASE7_TEST_MODE="1",
        )
        return trace, env

    def test_success_order_metadata_and_overwrite_refusal(self):
        with tempfile.TemporaryDirectory(prefix="phase7_formal_runner_") as temp:
            root = Path(temp)
            trace, env = self.setup_case(root)
            result = root / "result"
            env["RESULT_ROOT"] = str(result)
            completed = subprocess.run(
                ["bash", ARGS.runner], env=env, text=True, capture_output=True
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            lines = trace.read_text().splitlines()
            self.assertEqual(lines[:5], [
                "validate", "table", "gate:sift100k:2025:cell",
                "monitor:sift100k:2025:cell",
                "sift100k:2025:cell:2025:8:" + COMMIT,
            ])
            child_lines = [line for line in lines if line.startswith(
                ("sift100k:", "gist100k:")
            )]
            self.assertEqual(len(child_lines), 40)
            self.assertEqual(len([line for line in lines if line.startswith("gate:")]), 40)
            self.assertEqual(len([line for line in lines if line.startswith("monitor:")]), 40)
            self.assertEqual(
                child_lines[:5],
                [
                    "sift100k:2025:cell:2025:8:" + COMMIT,
                    "sift100k:2025:hnsw:2025:8:" + COMMIT,
                    "sift100k:2025:primary:2025:8:" + COMMIT,
                    "sift100k:2025:winfilter-p1:2025:8:" + COMMIT,
                    "sift100k:2026:cell:2026:8:" + COMMIT,
                ],
            )
            self.assertEqual(lines[-2:], ["aggregate", "plot"])
            self.assertEqual((result / "frozen_commit.txt").read_text().strip(), COMMIT)
            run_config = json.loads((result / "run_config.json").read_text())
            self.assertEqual(run_config["repeat_seeds"], [2025, 2026, 2027, 2028, 2029])
            self.assertEqual(run_config["method_order"], METHODS.split())
            self.assertEqual(run_config["test_recall_tolerance"], 0.005)
            self.assertEqual(
                json.loads((result / "completion_status.json").read_text())[
                    "completion_status"
                ], "SUCCESS"
            )
            self.assertTrue((result / "environment.json").is_file())
            self.assertTrue((result / "commands.sh").is_file())
            self.assertTrue((result / "resource_gate_table.csv").is_file())
            self.assertEqual(len(list((result / "resource_gates").glob("*.json"))), 40)
            self.assertEqual(len(list((result / "monitoring").glob("*.json"))), 40)
            self.assertEqual(len(list((result / "monitoring").glob("*.vmstat.log"))), 40)
            self.assertTrue(
                (result / "datasets" / "sift100k_pilot_workload_manifest.json").is_file()
            )

            refused = subprocess.run(
                ["bash", ARGS.runner], env=env, text=True, capture_output=True
            )
            self.assertNotEqual(refused.returncode, 0)
            self.assertIn("refusing overwrite", refused.stderr.lower())

    def test_dry_run_commit_guard_and_failure_continuation(self):
        with tempfile.TemporaryDirectory(prefix="phase7_formal_runner_guards_") as temp:
            root = Path(temp)
            trace, env = self.setup_case(root)
            dry = root / "dry"
            dry_env = dict(env, RESULT_ROOT=str(dry), DRY_RUN="1")
            completed = subprocess.run(
                ["bash", ARGS.runner], env=dry_env, text=True, capture_output=True
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertEqual(len(completed.stdout.splitlines()), 40)
            self.assertFalse(dry.exists())

            mismatch = dict(env, RESULT_ROOT=str(root / "mismatch"),
                            FROZEN_EXPERIMENT_COMMIT="b" * 40)
            completed = subprocess.run(
                ["bash", ARGS.runner], env=mismatch, text=True, capture_output=True
            )
            self.assertNotEqual(completed.returncode, 0)
            self.assertIn("frozen", completed.stderr.lower())
            self.assertFalse((root / "mismatch").exists())

            trace.write_text("")
            partial = root / "partial"
            failure = dict(
                env, RESULT_ROOT=str(partial),
                FAIL_KEY="sift100k:2025:hnsw",
            )
            completed = subprocess.run(
                ["bash", ARGS.runner], env=failure, text=True, capture_output=True
            )
            self.assertNotEqual(completed.returncode, 0)
            child_lines = [line for line in trace.read_text().splitlines() if ":" in line]
            child_lines = [line for line in child_lines if line.startswith(
                ("sift100k:", "gist100k:")
            )]
            self.assertEqual(len(child_lines), 40)
            status = json.loads((partial / "completion_status.json").read_text())
            self.assertEqual(status["completion_status"], "PARTIAL")
            self.assertEqual(status["failure_count"], 1)
            self.assertFalse((partial / "comparison").exists())

    def test_resource_failure_stops_current_formal_directory(self):
        with tempfile.TemporaryDirectory(prefix="phase7_formal_resource_stop_") as temp:
            root = Path(temp)
            trace, env = self.setup_case(root)
            result = root / "blocked"
            gate_failure = dict(
                env, RESULT_ROOT=str(result),
                GATE_FAIL_KEY="sift100k:2025:hnsw",
            )
            completed = subprocess.run(
                ["bash", ARGS.runner], env=gate_failure,
                text=True, capture_output=True,
            )
            self.assertNotEqual(completed.returncode, 0)
            lines = trace.read_text().splitlines()
            self.assertIn("gate:sift100k:2025:hnsw", lines)
            self.assertNotIn("monitor:sift100k:2025:hnsw", lines)
            self.assertFalse(result.exists())
            self.assertEqual(len(list(root.glob("blocked.failed.*"))), 1)

            trace.write_text("")
            monitored = root / "monitored"
            monitor_failure = dict(
                env, RESULT_ROOT=str(monitored),
                MONITOR_FAIL_KEY="sift100k:2025:cell",
            )
            completed = subprocess.run(
                ["bash", ARGS.runner], env=monitor_failure,
                text=True, capture_output=True,
            )
            self.assertNotEqual(completed.returncode, 0)
            lines = trace.read_text().splitlines()
            self.assertIn("monitor:sift100k:2025:cell", lines)
            self.assertNotIn("gate:sift100k:2025:hnsw", lines)
            self.assertFalse(monitored.exists())
            self.assertEqual(len(list(root.glob("monitored.failed.*"))), 1)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runner", required=True)
    return parser.parse_args()


if __name__ == "__main__":
    ARGS = parse_args()
    unittest.main(argv=["test_phase7_formal_runner.py"])
