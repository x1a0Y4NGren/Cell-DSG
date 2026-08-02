#!/usr/bin/env python3

import argparse
import csv
import shlex
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runner", required=True, type=Path)
    parser.add_argument("--collector", required=True, type=Path)
    parser.add_argument("--attribute-generator", required=True, type=Path)
    return parser.parse_args()


ARGS: argparse.Namespace
RATIOS = (1, 2, 4, 8, 16, 32, 64)


def find_bash_python() -> str:
    result = subprocess.run(
        ["bash", "-lc", "command -v python3 || command -v python"],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0 or not result.stdout.strip():
        raise unittest.SkipTest("Bash-visible Python interpreter is unavailable")
    return result.stdout.strip()


def bash_path(path: Path) -> str:
    resolved = str(path.resolve())
    if len(resolved) >= 3 and resolved[1:3] == ":\\":
        drive = resolved[0].lower()
        suffix = resolved[3:].replace("\\", "/")
        return f"/{'mnt'}/{drive}/{suffix}"
    return resolved


def write_vectors(path: Path, count: int, dimension: int) -> None:
    values = [float(index % 17) for index in range(count * dimension)]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as stream:
        stream.write(struct.pack("<II", count, dimension))
        stream.write(struct.pack(f"<{len(values)}f", *values))


STUB = r'''#!/usr/bin/env bash
set -euo pipefail
name="$(basename "$0")"
printf '%s' "$name" >> "$STUB_CALLS"
printf ' %q' "$@" >> "$STUB_CALLS"
printf '\n' >> "$STUB_CALLS"

value() {
  local flag="$1"
  shift
  while (($#)); do
    if [[ "$1" == "$flag" ]]; then
      printf '%s\n' "$2"
      return 0
    fi
    shift
  done
  return 1
}

emit_simple_query() {
  local prefix="$1"
  local extra="$2"
  local ratio
  for ratio in 1 2 4 8 16 32 64; do
    printf '%s[Range ratio %.4f%%] Recall=0.9000 Latency=0.100000 ms QPS=10000.00 %s\n' \
      "$prefix" "$ratio" "$extra"
  done
}

case "$name" in
  generate_groundtruth_multi_attr)
    root="$(value -groundtruth_root "$@")"
    dataset="$(value -dataset "$@")"
    dim="$(value -attr_dim "$@")"
    leaf="$root/$dataset/A$dim"
    mkdir -p "$leaf"
    for ratio in 1 2 4 8 16 32 64; do
      : > "$leaf/range_${ratio}pct_ranges.bin"
      : > "$leaf/range_${ratio}pct_neighbors.bin"
    done
    ;;
  build_static_index)
    index="$(value -index_path "$@")"
    mkdir -p "$(dirname "$index")"
    printf dsg > "$index"
    echo '[DSG][static] Build finished in 0.025 seconds'
    ;;
  build_multi_attr_hnsw_index)
    index="$(value -index_path "$@")"
    mkdir -p "$(dirname "$index")"
    printf hnsw > "$index"
    echo '[MA-Postfilter-HNSW][build] BuildTimeMs=12.5 IndexSizeBytes=4 PointCount=64 Dimension=2 M=8 EfConstruction=32 Seed=2025'
    ;;
  build_winfilter_style_index)
    index="$(value -index_dir "$@")"
    mkdir -p "$index"
    printf winfilter > "$index/index.bin"
    echo '[MA-WinFilter-style][build] BuildTimeMs=21.5 IndexSizeBytes=9 PointCount=64 Dimension=2 AttrDim=3 MinNodeSize=8 HnswNodeCount=3 LogicalNodeCount=127 M=8 EfConstruction=32 Seed=2025'
    ;;
  build_cell_dsg_index)
    index="$(value -index_dir "$@")"
    segment="$(value -segments_per_attr "$@")"
    mkdir -p "$index"
    printf cell > "$index/meta.bin"
    echo "[Cell-DSG][build] BuildTimeMs=32.5 IndexSizeBytes=4 TotalCells=4 NonEmptyCells=4 DsgCells=2 BruteCells=2 AvgCellSize=16.0 MinCellSize=4 MaxCellSize=20 SegmentsPerAttr=$segment AttrDim=3"
    ;;
  query_multi_attr_prefilter)
    emit_simple_query '[MA-Prefilter]' 'AvgEligible=4.0000 IncompleteQueryCount=0'
    ;;
  query_multi_attr_prefilter_indexed)
    emit_simple_query '[MA-Prefilter-Indexed]' 'AvgPrimaryCandidateCount=6.0000 AvgFinalCandidateCount=4.0000 IncompleteQueryCount=0'
    ;;
  query_multi_attr_postfilter_hnsw)
    emit_simple_query '[MA-Postfilter-HNSW][search_ef 32][candidate_pool 16]' 'IndexSizeBytes=4 IncompleteQueryCount=1 AvgReturnedAfterFilter=2.5000'
    ;;
  query_multi_attr_primary_dsg)
    emit_simple_query '[Primary-DSG][search_ef 32][candidate_pool 16]' 'IndexSizeBytes=3 IncompleteQueryCount=1 AvgReturnedAfterFilter=2.5000'
    ;;
  query_winfilter_style_index)
    emit_simple_query '[MA-WinFilter-style][search_ef 32][candidate_pool 16]' 'IndexSizeBytes=9 AvgTouchedNodes=2.0000 AvgCandidateCount=15.0000 AvgReturnedAfterFilter=2.7500 IncompleteQueryCount=1'
    ;;
  query_cell_dsg_index)
    segment="$(value -segments_per_attr "$@")"
    emit_simple_query "[Cell-DSG][segments $segment][search_ef 32][candidate_pool 16]" 'IndexSizeBytes=4 AvgTouchedCells=2.0000 AvgCandidateCount=14.0000 AvgReturnedAfterFilter=2.2500 IncompleteQueryCount=1'
    ;;
  *)
    echo "unexpected stub name: $name" >&2
    exit 80
    ;;
esac
'''


class RunnerFixture:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.build = root / "build dir" / "apps"
        self.build.mkdir(parents=True)
        self.data = root / "input data" / "data.bin"
        self.query = root / "input data" / "query.bin"
        write_vectors(self.data, 64, 2)
        write_vectors(self.query, 8, 2)
        self.calls = root / "calls.log"
        names = (
            "generate_groundtruth_multi_attr",
            "build_static_index",
            "query_multi_attr_prefilter",
            "query_multi_attr_prefilter_indexed",
            "build_multi_attr_hnsw_index",
            "query_multi_attr_postfilter_hnsw",
            "query_multi_attr_primary_dsg",
            "build_winfilter_style_index",
            "query_winfilter_style_index",
            "build_cell_dsg_index",
            "query_cell_dsg_index",
        )
        for name in names:
            path = self.build / name
            path.write_text(STUB, encoding="utf-8", newline="\n")
            path.chmod(0o755)
        self.result_root = root / "result root"
        self.env = {
                "PYTHON": find_bash_python(),
                "COLLECTOR": bash_path(ARGS.collector),
                "ATTR_GENERATOR": bash_path(ARGS.attribute_generator),
                "DATASET": "toy",
                "N": "64",
                "ATTR_DIM": "3",
                "SEED": "2025",
                "QUERY_NUM": "8",
                "QUERY_K": "3",
                "DATASET_PATH": bash_path(self.data),
                "QUERY_PATH": bash_path(self.query),
                "BUILD_DIR": bash_path(self.build.parent),
                "RESULT_ROOT": bash_path(self.result_root),
                "SEARCH_EF": "32",
                "CANDIDATE_POOL_SIZE": "16",
                "SEGMENTS_LIST": "2 4",
                "MIN_CELL_SIZE": "8",
                "DSG_K": "8",
                "DSG_EF_CONSTRUCTION": "32",
                "DSG_EF_MAX": "64",
                "DSG_ALPHA": "1.2",
                "HNSW_M": "8",
                "HNSW_EF_CONSTRUCTION": "32",
                "WINFILTER_MIN_NODE_SIZE": "8",
                "STUB_CALLS": bash_path(self.calls),
            }

    @property
    def result_dir(self) -> Path:
        return self.result_root / "toy_N64_A3_seed2025"

    def run(self, **overrides: str) -> subprocess.CompletedProcess[str]:
        env = self.env.copy()
        env.update(overrides)
        assignments = [f"{key}={value}" for key, value in env.items()]
        command = "exec env " + shlex.join(
            [*assignments, "bash", bash_path(ARGS.runner)]
        )
        return subprocess.run(
            ["bash", "-lc", command],
            capture_output=True,
            text=True,
            check=False,
        )


class StaticExperimentRunnerTest(unittest.TestCase):
    def test_success_runs_all_methods_and_generates_csv(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            fixture = RunnerFixture(Path(temp_dir))
            result = fixture.run()
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            calls = fixture.calls.read_text(encoding="utf-8")
            for name in (
                "query_multi_attr_prefilter",
                "query_multi_attr_prefilter_indexed",
                "query_multi_attr_postfilter_hnsw",
                "query_multi_attr_primary_dsg",
                "query_winfilter_style_index",
            ):
                self.assertIn(name, calls)
            self.assertEqual(calls.count("build_cell_dsg_index "), 2)
            self.assertEqual(calls.count("query_cell_dsg_index "), 2)

            config = (fixture.result_dir / "run_config.txt").read_text(encoding="utf-8")
            for key in (
                "git_commit=",
                "build_dir=",
                "dataset_path=",
                "query_path=",
                "attrs_path=",
                "gt_root=",
                "result_dir=",
                "segments_list=2 4",
                "force_rebuild=0",
                "force_regenerate_workload=0",
            ):
                self.assertIn(key, config)

            with (fixture.result_dir / "static_all_methods.csv").open(
                newline="", encoding="utf-8"
            ) as stream:
                long_rows = list(csv.DictReader(stream))
            with (fixture.result_dir / "static_all_methods_summary.csv").open(
                newline="", encoding="utf-8"
            ) as stream:
                summary_rows = list(csv.DictReader(stream))
            self.assertEqual(len(long_rows), 49)
            self.assertEqual(len(summary_rows), 7)
            expected_logs = (
                "prefilter_scan.log",
                "prefilter_indexed.log",
                "hnsw_build.log",
                "hnsw_query.log",
                "primary_dsg_build.log",
                "primary_dsg_query.log",
                "winfilter_build.log",
                "winfilter_query.log",
                "cell_dsg_s2_build.log",
                "cell_dsg_s2_query.log",
                "cell_dsg_s4_build.log",
                "cell_dsg_s4_query.log",
            )
            for name in expected_logs:
                self.assertTrue((fixture.result_dir / "logs" / name).is_file(), name)

    def test_second_run_reuses_build_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            fixture = RunnerFixture(Path(temp_dir))
            first = fixture.run()
            self.assertEqual(first.returncode, 0, first.stdout + first.stderr)
            fixture.calls.write_text("", encoding="utf-8")
            second = fixture.run()
            self.assertEqual(second.returncode, 0, second.stdout + second.stderr)
            calls = fixture.calls.read_text(encoding="utf-8")
            self.assertNotIn("build_static_index ", calls)
            self.assertNotIn("build_multi_attr_hnsw_index ", calls)
            self.assertNotIn("build_winfilter_style_index ", calls)
            self.assertNotIn("build_cell_dsg_index ", calls)
            self.assertIn("query_cell_dsg_index ", calls)
            self.assertIn("[runner][reuse]", (fixture.result_dir / "logs" / "hnsw_build.log").read_text(encoding="utf-8"))

    def test_force_rebuild_invokes_builders_again(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            fixture = RunnerFixture(Path(temp_dir))
            first = fixture.run()
            self.assertEqual(first.returncode, 0, first.stdout + first.stderr)
            fixture.calls.write_text("", encoding="utf-8")
            forced = fixture.run(FORCE_REBUILD="1")
            self.assertEqual(forced.returncode, 0, forced.stdout + forced.stderr)
            calls = fixture.calls.read_text(encoding="utf-8")
            self.assertIn("build_static_index ", calls)
            self.assertIn("build_multi_attr_hnsw_index ", calls)
            self.assertEqual(calls.count("build_cell_dsg_index "), 2)

    def test_force_regenerate_workload_preserves_compatible_indexes(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            fixture = RunnerFixture(Path(temp_dir))
            first = fixture.run()
            self.assertEqual(first.returncode, 0, first.stdout + first.stderr)
            fixture.calls.write_text("", encoding="utf-8")
            forced = fixture.run(FORCE_REGENERATE_WORKLOAD="1")
            self.assertEqual(forced.returncode, 0, forced.stdout + forced.stderr)
            calls = fixture.calls.read_text(encoding="utf-8")
            self.assertIn("generate_groundtruth_multi_attr ", calls)
            self.assertNotIn("build_static_index ", calls)
            self.assertNotIn("build_multi_attr_hnsw_index ", calls)
            self.assertNotIn("build_winfilter_style_index ", calls)
            self.assertNotIn("build_cell_dsg_index ", calls)

    def test_mismatched_sidecar_rejects_silent_reuse(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            fixture = RunnerFixture(Path(temp_dir))
            first = fixture.run()
            self.assertEqual(first.returncode, 0, first.stdout + first.stderr)
            sidecar = fixture.result_dir / "indexes" / "hnsw.index.phase35.config"
            sidecar.write_text("wrong=config\n", encoding="utf-8")
            failed = fixture.run()
            self.assertNotEqual(failed.returncode, 0)
            self.assertIn("sidecar", (failed.stdout + failed.stderr).lower())
            self.assertFalse((fixture.result_dir / "static_all_methods.csv").exists())

    def test_failed_method_keeps_log_and_removes_current_csv(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            fixture = RunnerFixture(Path(temp_dir))
            first = fixture.run()
            self.assertEqual(first.returncode, 0, first.stdout + first.stderr)
            failing = fixture.build / "query_multi_attr_postfilter_hnsw"
            failing.write_text(
                "#!/usr/bin/env bash\necho 'injected query failure' >&2\nexit 97\n",
                encoding="utf-8",
                newline="\n",
            )
            failing.chmod(0o755)
            failed = fixture.run()
            self.assertNotEqual(failed.returncode, 0)
            log = fixture.result_dir / "logs" / "hnsw_query.log"
            self.assertIn("injected query failure", log.read_text(encoding="utf-8"))
            self.assertFalse((fixture.result_dir / "static_all_methods.csv").exists())
            self.assertFalse(
                (fixture.result_dir / "static_all_methods_summary.csv").exists()
            )

    def test_invalid_segments_fail_before_apps_run(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            fixture = RunnerFixture(Path(temp_dir))
            failed = fixture.run(SEGMENTS_LIST="2 2")
            self.assertNotEqual(failed.returncode, 0)
            self.assertIn("duplicate", (failed.stdout + failed.stderr).lower())
            self.assertFalse(fixture.calls.exists())


if __name__ == "__main__":
    ARGS = parse_args()
    unittest.main(argv=[sys.argv[0]])
