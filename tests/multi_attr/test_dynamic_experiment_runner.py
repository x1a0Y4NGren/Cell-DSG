#!/usr/bin/env python3

import argparse
import csv
import hashlib
import shlex
import shutil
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


def expected_file_signature(path: Path) -> str:
    payload = path.read_bytes()
    return f"{bash_path(path)}|{len(payload)}|{hashlib.sha256(payload).hexdigest()}"


def expected_artifact_signature(physical: Path, logical: Path) -> str:
    payload = physical.read_bytes()
    return f"{bash_path(logical)}|{len(payload)}|{hashlib.sha256(payload).hexdigest()}"


def expected_tree_manifest(physical: Path, logical: Path, key: str) -> str:
    lines = []
    for path in sorted(
        (candidate for candidate in physical.rglob("*") if candidate.is_file()),
        key=lambda candidate: candidate.relative_to(physical).as_posix(),
    ):
        relative = path.relative_to(physical)
        if (
            path.name.endswith(".phase45.config")
            or ".runner-tmp." in path.name
            or ".backup." in path.name
        ):
            continue
        lines.append(
            f"{key}={expected_artifact_signature(path, logical / relative)}"
        )
    return "\n".join(lines)


def write_vectors(path: Path, count: int, dimension: int) -> None:
    values = [float(index % 17) for index in range(count * dimension)]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as stream:
        stream.write(struct.pack("<II", count, dimension))
        stream.write(struct.pack(f"<{len(values)}f", *values))


APP_STUB = r'''#!/usr/bin/env bash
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

case "$name" in
  generate_groundtruth_multi_attr)
    root="$(value -groundtruth_root "$@")"
    dataset="$(value -dataset "$@")"
    dim="$(value -attr_dim "$@")"
    n="$(value -N "$@")"
    query_num="$(value -query_num "$@")"
    query_k="$(value -query_k "$@")"
    leaf="$root/$dataset/A$dim"
    mkdir -p "$leaf"
    for percent in 1 2 4 8 16 32 64; do
      prefix="range_$(printf '%02d' "$percent")pct_top${query_k}_q${query_num}_N${n}_A${dim}"
      "$PYTHON" - "$leaf/${prefix}_ranges.bin" "$leaf/${prefix}_neighbors.bin" \
        "$query_num" "$query_k" "$dim" <<'PY'
import struct
import sys

ranges, neighbors, query_num, query_k, attr_dim = sys.argv[1:]
query_num, query_k, attr_dim = map(int, (query_num, query_k, attr_dim))
with open(ranges, "wb") as stream:
    stream.write(struct.pack("<IIII", 0x4D415247, 1, query_num, attr_dim))
    stream.write(bytes(query_num * attr_dim * 2 * 4))
with open(neighbors, "wb") as stream:
    stream.write(struct.pack("<IIII", 0x4D414E4E, 1, query_num, query_k))
    stream.write(bytes(query_num * query_k * 4))
PY
    done
    ;;
  build_dynamic_cell_dsg_index)
    index="$(value -index_dir "$@")"
    remaining_path="$(value -remaining_labels_path "$@")"
    n="$(value -N "$@")"
    ratio="$(value -initial_ratio "$@")"
    initial="$($PYTHON - "$n" "$ratio" <<'PY'
import math
import sys
print(math.floor(float(sys.argv[2]) * int(sys.argv[1])))
PY
)"
    remaining=$((n - initial))
    mkdir -p "$index" "$(dirname "$remaining_path")"
    printf cell > "$index/meta.bin"
    printf labels > "$index/cell_labels.bin"
    printf dsg-index > "$index/cell_0.dsg"
    "$PYTHON" - "$remaining_path" "$n" "$initial" <<'PY'
import struct
import sys

path, n, initial = sys.argv[1:]
n, initial = int(n), int(initial)
labels = list(range(initial, n))
with open(path, "wb") as stream:
    stream.write(struct.pack("<IIQ", 0x4C424753, 1, len(labels)))
    stream.write(struct.pack(f"<{len(labels)}I", *labels))
PY
    if [[ "${STUB_BUILD_CORRUPT_AFTER_SUCCESS:-0}" == "1" ]]; then
      printf corrupt > "$remaining_path"
    fi
    index_size="$($PYTHON - "$index" <<'PY'
from pathlib import Path
import sys
print(sum(path.stat().st_size for path in Path(sys.argv[1]).rglob("*") if path.is_file()))
PY
)"
    printf '[DynamicCellDSG][Build] BuildTimeMs=32.5 IndexSizeBytes=%s InitialSize=%s RemainingSize=%s TotalCells=4 NonEmptyCells=4 DsgCells=2 BruteCells=2 AvgCellSize=16.0 MinCellSize=4 MaxCellSize=20\n' \
      "$index_size" "$initial" "$remaining"
    ;;
  insert_and_query_dynamic_cell_dsg_index)
    if [[ "${STUB_FAIL_QUERY:-0}" == "1" ]]; then
      echo "injected dynamic query failure" >&2
      exit 97
    fi
    index="$(value -index_dir "$@")"
    remaining_path="$(value -remaining_labels_path "$@")"
    remaining="$($PYTHON - "$remaining_path" <<'PY'
import struct
import sys
with open(sys.argv[1], "rb") as stream:
    _, _, count = struct.unpack("<IIQ", stream.read(16))
print(count)
PY
)"
    index_size="$($PYTHON - "$index" <<'PY'
from pathlib import Path
import sys
print(sum(path.stat().st_size for path in Path(sys.argv[1]).rglob("*") if path.is_file()))
PY
)"
    query_qps="${STUB_QUERY_QPS:-10000}"
    echo "[DynamicCellDSG][Insert] InsertTimeMs=10.5 InsertQPS=1000 InsertedCount=$remaining BruteToDsgTransitionCount=2"
    for percent in ${STUB_QUERY_RATIOS:-1 2 4 8 16 32 64}; do
      case "${STUB_RATIO_FORMAT:-fixed4}" in
        fixed4)
          printf -v displayed_percent '%.4f' "$percent"
          ;;
        raw)
          displayed_percent="$percent"
          ;;
        *)
          echo "unexpected STUB_RATIO_FORMAT: $STUB_RATIO_FORMAT" >&2
          exit 81
          ;;
      esac
      echo "[DynamicCellDSG][Query] RangeRatio=$displayed_percent QueryRecall=0.9 QueryQPS=$query_qps QueryLatencyMs=0.1 IndexSizeBytes=$index_size AvgTouchedCells=2 AvgCandidateCount=14 AvgReturnedAfterFilter=3 IncompleteQueryCount=0"
    done
    ;;
  *)
    echo "unexpected stub name: $name" >&2
    exit 80
    ;;
esac
'''


COLLECTOR_WRAPPER = r'''#!/usr/bin/env python3
import os
import subprocess
import sys

record = os.environ.get("STUB_COLLECTOR_RECORD")
if record:
    with open(record, "a", encoding="utf-8") as stream:
        stream.write("called\n")
if os.environ.get("STUB_COLLECTOR_FAIL") == "1":
    print("injected collector failure", file=sys.stderr)
    raise SystemExit(96)
raise SystemExit(subprocess.run([sys.executable, __REAL_COLLECTOR__, *sys.argv[1:]]).returncode)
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
        for name in (
            "generate_groundtruth_multi_attr",
            "build_dynamic_cell_dsg_index",
            "insert_and_query_dynamic_cell_dsg_index",
        ):
            path = self.build / name
            path.write_text(APP_STUB, encoding="utf-8", newline="\n")
            path.chmod(0o755)

        self.collector = ARGS.collector.resolve()

        self.result_root = root / "result root"
        self.env = {
            "PYTHON": find_bash_python(),
            "COLLECTOR": bash_path(self.collector),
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
            "INITIAL_RATIOS": "0.5",
            "MIN_CELL_SIZE": "8",
            "DSG_K": "8",
            "DSG_EF_CONSTRUCTION": "32",
            "DSG_EF_MAX": "64",
            "DSG_ALPHA": "1.2",
            "FORCE_REBUILD": "1",
            "FORCE_REGENERATE_WORKLOAD": "1",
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

    def call_lines(self) -> list[str]:
        if not self.calls.exists():
            return []
        return self.calls.read_text(encoding="utf-8").splitlines()


class DynamicExperimentRunnerTest(unittest.TestCase):
    @staticmethod
    def _flip_one_byte(path: Path, offset: int = -1) -> None:
        payload = bytearray(path.read_bytes())
        if not payload:
            raise AssertionError(f"cannot bit-flip empty artifact: {path}")
        payload[offset] ^= 0x01
        path.write_bytes(payload)

    @staticmethod
    def _seed_formal_triplet(result_dir: Path) -> dict[Path, bytes]:
        seeded = {
            result_dir / "run_config.txt": b"old-run-config\n",
            result_dir / "dynamic_cell_dsg.csv": b"old-long-csv\n",
            result_dir / "dynamic_cell_dsg_summary.csv": b"old-wide-csv\n",
        }
        result_dir.mkdir(parents=True, exist_ok=True)
        for path, payload in seeded.items():
            path.write_bytes(payload)
        return seeded

    @staticmethod
    def _assert_bytes_unchanged(seeded: dict[Path, bytes]) -> None:
        for path, payload in seeded.items():
            assert path.read_bytes() == payload, path

    @staticmethod
    def _collector_wrapper(fixture: RunnerFixture) -> Path:
        wrapper = fixture.root / "collector-wrapper.py"
        wrapper.write_text(
            COLLECTOR_WRAPPER.replace(
                "__REAL_COLLECTOR__", repr(str(ARGS.collector.resolve()))
            ),
            encoding="utf-8",
            newline="\n",
        )
        return wrapper

    def test_missing_workload_without_force_fails(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            fixture = RunnerFixture(Path(temp_dir))
            result = fixture.run(
                FORCE_REBUILD="0", FORCE_REGENERATE_WORKLOAD="0"
            )
            self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn("workload", (result.stdout + result.stderr).lower())
            self.assertFalse(fixture.calls.exists(), result.stdout + result.stderr)

    def test_force_regenerate_creates_matching_phase45_sidecars(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            fixture = RunnerFixture(Path(temp_dir))
            result = fixture.run(N="32")
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            derived = fixture.result_dir.parent / "toy_N32_A3_seed2025" / "workload" / "data" / "toy_N32.bin"
            result_dir = fixture.result_dir.parent / "toy_N32_A3_seed2025"
            attrs = result_dir / "workload" / "attributes" / "toy_N32_A3_seed2025.bin"
            gt_leaf = result_dir / "workload" / "groundtruth" / "toy" / "A3"
            source_signature = expected_file_signature(fixture.data)
            data_signature = expected_file_signature(derived)
            query_signature = expected_file_signature(fixture.query)
            attr_signature = expected_file_signature(attrs)
            expected_manifests = {
                derived: (
                    "kind=derived_dataset\n"
                    f"source={source_signature}\n"
                    "n=32\n"
                    "version=vector_prefix_v1\n"
                    f"artifact={expected_artifact_signature(derived, derived)}\n"
                ).encode(),
                attrs: (
                    "kind=attributes\n"
                    f"data={data_signature}\n"
                    "n=32\n"
                    "attr_dim=3\n"
                    "seed=2025\n"
                    "value_max=31\n"
                    "version=generate_synthetic_attrs_v1\n"
                    f"artifact={expected_artifact_signature(attrs, attrs)}\n"
                ).encode(),
                gt_leaf: (
                    "kind=groundtruth\n"
                    f"data={data_signature}\n"
                    f"query={query_signature}\n"
                    f"attrs={attr_signature}\n"
                    "n=32\n"
                    "attr_dim=3\n"
                    "seed=2025\n"
                    "query_num=8\n"
                    "query_k=3\n"
                    "ratios=0.01,0.02,0.04,0.08,0.16,0.32,0.64\n"
                    "version=multi_attribute_groundtruth_v1\n"
                    f"{expected_tree_manifest(gt_leaf, gt_leaf, 'artifact_file')}\n"
                ).encode(),
            }
            for artifact, expected_manifest in expected_manifests.items():
                sidecar = Path(str(artifact) + ".phase45.config")
                self.assertEqual(sidecar.read_bytes(), expected_manifest)
                self.assertFalse(Path(str(artifact) + ".phase35.config").exists())
            index_sidecar = result_dir / "indexes" / "cell_dsg_s2_r050.phase45.config"
            remaining_sidecar = result_dir / "remaining" / "cell_dsg_s2_r050_remaining_labels.bin.phase45.config"
            expected_pair_manifest = (
                "kind=dynamic_cell_dsg_partial\n"
                f"data={data_signature}\n"
                f"attrs={attr_signature}\n"
                "n=32\n"
                "attr_dim=3\n"
                "seed=2025\n"
                "configuration=s2_r050\n"
                "segments_per_attr=2\n"
                "initial_ratio=0.5\n"
                "min_cell_size=8\n"
                "dsg_k=8\n"
                "dsg_ef_construction=32\n"
                "dsg_ef_max=64\n"
                "dsg_alpha=1.2\n"
                "metadata_version=2\n"
                "cell_labels_version=1\n"
                "remaining_labels_version=1\n"
                f"{expected_tree_manifest(result_dir / 'indexes' / 'cell_dsg_s2_r050', result_dir / 'indexes' / 'cell_dsg_s2_r050', 'index_file')}\n"
                f"remaining={expected_artifact_signature(result_dir / 'remaining' / 'cell_dsg_s2_r050_remaining_labels.bin', result_dir / 'remaining' / 'cell_dsg_s2_r050_remaining_labels.bin')}\n"
                f"build_log={expected_artifact_signature(result_dir / 'logs' / 'dynamic_cell_dsg_s2_r050_build.log', result_dir / 'logs' / 'dynamic_cell_dsg_s2_r050_build.log')}\n"
            ).encode()
            self.assertEqual(index_sidecar.read_bytes(), expected_pair_manifest)
            self.assertEqual(remaining_sidecar.read_bytes(), expected_pair_manifest)

    def test_matching_workload_is_reused(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            fixture = RunnerFixture(Path(temp_dir))
            first = fixture.run()
            self.assertEqual(first.returncode, 0, first.stdout + first.stderr)
            attrs = fixture.result_dir / "workload" / "attributes" / "toy_N64_A3_seed2025.bin"
            attrs_before = attrs.read_bytes()
            sidecar_before = Path(str(attrs) + ".phase45.config").read_bytes()
            fixture.calls.write_text("", encoding="utf-8")
            second = fixture.run(FORCE_REBUILD="0", FORCE_REGENERATE_WORKLOAD="0")
            self.assertEqual(second.returncode, 0, second.stdout + second.stderr)
            self.assertEqual(attrs.read_bytes(), attrs_before)
            self.assertEqual(Path(str(attrs) + ".phase45.config").read_bytes(), sidecar_before)
            self.assertFalse(any(line.startswith("generate_groundtruth_multi_attr ") for line in fixture.call_lines()))

    def test_mismatched_workload_sidecar_requires_force(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            fixture = RunnerFixture(Path(temp_dir))
            first = fixture.run()
            self.assertEqual(first.returncode, 0, first.stdout + first.stderr)
            attrs = fixture.result_dir / "workload" / "attributes" / "toy_N64_A3_seed2025.bin"
            Path(str(attrs) + ".phase45.config").write_text("wrong=config\n", encoding="utf-8")
            fixture.calls.write_text("", encoding="utf-8")
            failed = fixture.run(FORCE_REBUILD="0", FORCE_REGENERATE_WORKLOAD="0")
            self.assertNotEqual(failed.returncode, 0, failed.stdout + failed.stderr)
            self.assertIn("sidecar", (failed.stdout + failed.stderr).lower())
            repaired = fixture.run(FORCE_REBUILD="1", FORCE_REGENERATE_WORKLOAD="1")
            self.assertEqual(repaired.returncode, 0, repaired.stdout + repaired.stderr)

    def test_incomplete_groundtruth_requires_force(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            fixture = RunnerFixture(Path(temp_dir))
            first = fixture.run()
            self.assertEqual(first.returncode, 0, first.stdout + first.stderr)
            missing = next((fixture.result_dir / "workload" / "groundtruth" / "toy" / "A3").glob("*_neighbors.bin"))
            missing.unlink()
            failed = fixture.run(FORCE_REBUILD="0", FORCE_REGENERATE_WORKLOAD="0")
            self.assertNotEqual(failed.returncode, 0, failed.stdout + failed.stderr)
            self.assertIn("incomplete", (failed.stdout + failed.stderr).lower())
            repaired = fixture.run(FORCE_REBUILD="1", FORCE_REGENERATE_WORKLOAD="1")
            self.assertEqual(repaired.returncode, 0, repaired.stdout + repaired.stderr)

    def test_equal_size_derived_dataset_bitflip_requires_workload_regeneration(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            fixture = RunnerFixture(Path(temp_dir))
            first = fixture.run(N="32", SEGMENTS_LIST="2")
            self.assertEqual(first.returncode, 0, first.stdout + first.stderr)
            result_dir = fixture.result_root / "toy_N32_A3_seed2025"
            derived = result_dir / "workload" / "data" / "toy_N32.bin"
            self._flip_one_byte(derived)
            failed = fixture.run(
                N="32", SEGMENTS_LIST="2", FORCE_REBUILD="0",
                FORCE_REGENERATE_WORKLOAD="0",
            )
            self.assertNotEqual(failed.returncode, 0, failed.stdout + failed.stderr)
            self.assertIn("sidecar", (failed.stdout + failed.stderr).lower())

    def test_equal_size_attr_bitflip_requires_workload_regeneration(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            fixture = RunnerFixture(Path(temp_dir))
            first = fixture.run(SEGMENTS_LIST="2")
            self.assertEqual(first.returncode, 0, first.stdout + first.stderr)
            attrs = (
                fixture.result_dir / "workload" / "attributes"
                / "toy_N64_A3_seed2025.bin"
            )
            self._flip_one_byte(attrs)
            failed = fixture.run(
                SEGMENTS_LIST="2", FORCE_REBUILD="0",
                FORCE_REGENERATE_WORKLOAD="0",
            )
            self.assertNotEqual(failed.returncode, 0, failed.stdout + failed.stderr)
            self.assertIn("sidecar", (failed.stdout + failed.stderr).lower())

    def test_equal_size_groundtruth_bitflip_requires_workload_regeneration(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            fixture = RunnerFixture(Path(temp_dir))
            first = fixture.run(SEGMENTS_LIST="2")
            self.assertEqual(first.returncode, 0, first.stdout + first.stderr)
            gt_leaf = fixture.result_dir / "workload" / "groundtruth" / "toy" / "A3"
            artifact = sorted(gt_leaf.glob("*_neighbors.bin"))[0]
            self._flip_one_byte(artifact)
            failed = fixture.run(
                SEGMENTS_LIST="2", FORCE_REBUILD="0",
                FORCE_REGENERATE_WORKLOAD="0",
            )
            self.assertNotEqual(failed.returncode, 0, failed.stdout + failed.stderr)
            self.assertIn("sidecar", (failed.stdout + failed.stderr).lower())

    def test_partial_index_and_remaining_are_reused_as_pair(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            fixture = RunnerFixture(Path(temp_dir))
            first = fixture.run()
            self.assertEqual(first.returncode, 0, first.stdout + first.stderr)
            build_log = fixture.result_dir / "logs" / "dynamic_cell_dsg_s2_r050_build.log"
            retained_build_log = build_log.read_bytes()
            self.assertIn(b"[DynamicCellDSG][Build] BuildTimeMs=32.5", retained_build_log)
            fixture.calls.write_text("", encoding="utf-8")
            second = fixture.run(FORCE_REBUILD="0", FORCE_REGENERATE_WORKLOAD="0")
            self.assertEqual(second.returncode, 0, second.stdout + second.stderr)
            lines = fixture.call_lines()
            self.assertFalse(any(line.startswith("build_dynamic_cell_dsg_index ") for line in lines))
            self.assertEqual(sum(line.startswith("insert_and_query_dynamic_cell_dsg_index ") for line in lines), 2)
            self.assertEqual(build_log.read_bytes(), retained_build_log)

    def test_cpp_double_floor_initial_size_is_accepted(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            fixture = RunnerFixture(Path(temp_dir))
            result = fixture.run(N="50", SEGMENTS_LIST="2", INITIAL_RATIOS="0.58")
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            result_dir = fixture.result_root / "toy_N50_A3_seed2025"
            config = self._read_config_from_dir(result_dir)
            self.assertEqual(config["initial_ratios"], "0.58")
            self.assertEqual(config["configurations"], "s2_r058")
            build_log = result_dir / "logs" / "dynamic_cell_dsg_s2_r058_build.log"
            self.assertIn(
                "InitialSize=28 RemainingSize=22",
                build_log.read_text(encoding="utf-8"),
            )

    def test_missing_remaining_sidecar_rejects_reuse(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            fixture = RunnerFixture(Path(temp_dir))
            first = fixture.run()
            self.assertEqual(first.returncode, 0, first.stdout + first.stderr)
            sidecar = fixture.result_dir / "remaining" / "cell_dsg_s2_r050_remaining_labels.bin.phase45.config"
            sidecar.unlink()
            fixture.calls.write_text("", encoding="utf-8")
            failed = fixture.run(FORCE_REBUILD="0", FORCE_REGENERATE_WORKLOAD="0")
            self.assertNotEqual(failed.returncode, 0, failed.stdout + failed.stderr)
            self.assertIn("sidecar", (failed.stdout + failed.stderr).lower())
            self.assertFalse(any(line.startswith("build_dynamic_cell_dsg_index ") for line in fixture.call_lines()))

    def test_nonidentical_pair_sidecars_rejects_reuse(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            fixture = RunnerFixture(Path(temp_dir))
            first = fixture.run()
            self.assertEqual(first.returncode, 0, first.stdout + first.stderr)
            sidecar = fixture.result_dir / "remaining" / "cell_dsg_s2_r050_remaining_labels.bin.phase45.config"
            sidecar.write_bytes(sidecar.read_bytes() + b"different=true\n")
            failed = fixture.run(FORCE_REBUILD="0", FORCE_REGENERATE_WORKLOAD="0")
            self.assertNotEqual(failed.returncode, 0, failed.stdout + failed.stderr)
            self.assertIn("identical", (failed.stdout + failed.stderr).lower())

    def test_missing_or_malformed_build_log_rejects_reuse(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            fixture = RunnerFixture(Path(temp_dir))
            first = fixture.run()
            self.assertEqual(first.returncode, 0, first.stdout + first.stderr)
            build_log = fixture.result_dir / "logs" / "dynamic_cell_dsg_s2_r050_build.log"
            build_log.unlink()
            missing = fixture.run(FORCE_REBUILD="0", FORCE_REGENERATE_WORKLOAD="0")
            self.assertNotEqual(missing.returncode, 0, missing.stdout + missing.stderr)
            rebuilt = fixture.run(FORCE_REBUILD="1", FORCE_REGENERATE_WORKLOAD="0")
            self.assertEqual(rebuilt.returncode, 0, rebuilt.stdout + rebuilt.stderr)
            build_log.write_text("malformed build log\n", encoding="utf-8")
            malformed = fixture.run(FORCE_REBUILD="0", FORCE_REGENERATE_WORKLOAD="0")
            self.assertNotEqual(malformed.returncode, 0, malformed.stdout + malformed.stderr)
            self.assertIn("build log", (malformed.stdout + malformed.stderr).lower())

    def test_force_rebuild_replaces_index_and_remaining_together(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            fixture = RunnerFixture(Path(temp_dir))
            first = fixture.run(SEGMENTS_LIST="2")
            self.assertEqual(first.returncode, 0, first.stdout + first.stderr)
            index = fixture.result_dir / "indexes" / "cell_dsg_s2_r050"
            remaining = fixture.result_dir / "remaining" / "cell_dsg_s2_r050_remaining_labels.bin"
            (index / "old-only.bin").write_bytes(b"old index")
            remaining.write_bytes(b"old remaining")
            rebuilt = fixture.run(SEGMENTS_LIST="2", FORCE_REBUILD="1", FORCE_REGENERATE_WORKLOAD="0")
            self.assertEqual(rebuilt.returncode, 0, rebuilt.stdout + rebuilt.stderr)
            self.assertFalse((index / "old-only.bin").exists())
            self.assertNotEqual(remaining.read_bytes(), b"old remaining")
            self.assertEqual(Path(str(index) + ".phase45.config").read_bytes(), Path(str(remaining) + ".phase45.config").read_bytes())

    def test_equal_size_partial_index_bitflip_rejects_reuse(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            fixture = RunnerFixture(Path(temp_dir))
            first = fixture.run(SEGMENTS_LIST="2")
            self.assertEqual(first.returncode, 0, first.stdout + first.stderr)
            index = fixture.result_dir / "indexes" / "cell_dsg_s2_r050"
            self._flip_one_byte(index / "cell_0.dsg")
            failed = fixture.run(
                SEGMENTS_LIST="2", FORCE_REBUILD="0",
                FORCE_REGENERATE_WORKLOAD="0",
            )
            self.assertNotEqual(failed.returncode, 0, failed.stdout + failed.stderr)
            self.assertIn("sidecar", (failed.stdout + failed.stderr).lower())

    def test_missing_cell_dsg_file_rejects_reuse(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            fixture = RunnerFixture(Path(temp_dir))
            first = fixture.run(SEGMENTS_LIST="2")
            self.assertEqual(first.returncode, 0, first.stdout + first.stderr)
            index = fixture.result_dir / "indexes" / "cell_dsg_s2_r050"
            (index / "cell_0.dsg").unlink()
            failed = fixture.run(
                SEGMENTS_LIST="2", FORCE_REBUILD="0",
                FORCE_REGENERATE_WORKLOAD="0",
            )
            self.assertNotEqual(failed.returncode, 0, failed.stdout + failed.stderr)
            self.assertIn("set FORCE_REBUILD=1", failed.stdout + failed.stderr)

    def test_equal_size_remaining_labels_change_rejects_reuse(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            fixture = RunnerFixture(Path(temp_dir))
            first = fixture.run(SEGMENTS_LIST="2")
            self.assertEqual(first.returncode, 0, first.stdout + first.stderr)
            remaining = (
                fixture.result_dir / "remaining"
                / "cell_dsg_s2_r050_remaining_labels.bin"
            )
            payload = bytearray(remaining.read_bytes())
            struct.pack_into("<I", payload, 16, 0)
            remaining.write_bytes(payload)
            failed = fixture.run(
                SEGMENTS_LIST="2", FORCE_REBUILD="0",
                FORCE_REGENERATE_WORKLOAD="0",
            )
            self.assertNotEqual(failed.returncode, 0, failed.stdout + failed.stderr)
            self.assertIn("sidecar", (failed.stdout + failed.stderr).lower())

    def test_parseable_build_log_change_rejects_reuse(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            fixture = RunnerFixture(Path(temp_dir))
            first = fixture.run(SEGMENTS_LIST="2")
            self.assertEqual(first.returncode, 0, first.stdout + first.stderr)
            build_log = (
                fixture.result_dir / "logs"
                / "dynamic_cell_dsg_s2_r050_build.log"
            )
            build_log.write_text(
                build_log.read_text(encoding="utf-8").replace(
                    "BuildTimeMs=32.5", "BuildTimeMs=32.6", 1
                ),
                encoding="utf-8",
            )
            failed = fixture.run(
                SEGMENTS_LIST="2", FORCE_REBUILD="0",
                FORCE_REGENERATE_WORKLOAD="0",
            )
            self.assertNotEqual(failed.returncode, 0, failed.stdout + failed.stderr)
            self.assertIn("sidecar", (failed.stdout + failed.stderr).lower())

    def test_successful_builder_with_invalid_artifacts_cleans_staging_and_retains_log(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            fixture = RunnerFixture(Path(temp_dir))
            first = fixture.run(SEGMENTS_LIST="2")
            self.assertEqual(first.returncode, 0, first.stdout + first.stderr)
            index = fixture.result_dir / "indexes" / "cell_dsg_s2_r050"
            remaining = (
                fixture.result_dir / "remaining"
                / "cell_dsg_s2_r050_remaining_labels.bin"
            )
            formal_before = {
                path: path.read_bytes()
                for path in (
                    index / "meta.bin", index / "cell_labels.bin", index / "cell_0.dsg",
                    remaining, Path(str(index) + ".phase45.config"),
                    Path(str(remaining) + ".phase45.config"),
                    fixture.result_dir / "logs" / "dynamic_cell_dsg_s2_r050_build.log",
                )
            }
            failed = fixture.run(
                SEGMENTS_LIST="2", FORCE_REBUILD="1",
                FORCE_REGENERATE_WORKLOAD="0",
                STUB_BUILD_CORRUPT_AFTER_SUCCESS="1",
            )
            self.assertNotEqual(failed.returncode, 0, failed.stdout + failed.stderr)
            for path, original in formal_before.items():
                self.assertEqual(path.read_bytes(), original, path)
            self.assertFalse(
                any(fixture.result_dir.rglob("*.runner-tmp.*")),
                list(fixture.result_dir.rglob("*.runner-tmp.*")),
            )
            failed_logs = list(
                (fixture.result_dir / "logs" / "failed").glob(
                    "*/dynamic_cell_dsg_s2_r050_build.log"
                )
            )
            self.assertEqual(len(failed_logs), 1, failed.stdout + failed.stderr)
            self.assertIn("[DynamicCellDSG][Build]", failed_logs[0].read_text(encoding="utf-8"))

    def test_pair_publish_failure_restores_both_old_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            fixture = RunnerFixture(Path(temp_dir))
            first = fixture.run(SEGMENTS_LIST="2")
            self.assertEqual(first.returncode, 0, first.stdout + first.stderr)
            index = fixture.result_dir / "indexes" / "cell_dsg_s2_r050"
            remaining = fixture.result_dir / "remaining" / "cell_dsg_s2_r050_remaining_labels.bin"
            index_sidecar = Path(str(index) + ".phase45.config")
            remaining_sidecar = Path(str(remaining) + ".phase45.config")
            build_log = fixture.result_dir / "logs" / "dynamic_cell_dsg_s2_r050_build.log"
            old_index = {str(path.relative_to(index)): path.read_bytes() for path in index.rglob("*") if path.is_file()}
            old_members = tuple(path.read_bytes() for path in (remaining, index_sidecar, remaining_sidecar, build_log))
            hook = fixture.root / "fail pair publication.sh"
            hook.write_text("#!/usr/bin/env bash\nexit 97\n", encoding="utf-8", newline="\n")
            hook.chmod(0o755)
            failed = fixture.run(
                SEGMENTS_LIST="2", FORCE_REBUILD="1", FORCE_REGENERATE_WORKLOAD="0",
                PHASE45_RUNNER_TEST_PAIR_PUBLISH_HOOK=bash_path(hook),
            )
            self.assertNotEqual(failed.returncode, 0, failed.stdout + failed.stderr)
            self.assertEqual({str(path.relative_to(index)): path.read_bytes() for path in index.rglob("*") if path.is_file()}, old_index)
            self.assertEqual(tuple(path.read_bytes() for path in (remaining, index_sidecar, remaining_sidecar, build_log)), old_members)
            failed_logs = list((fixture.result_dir / "logs" / "failed").glob("*/dynamic_cell_dsg_s2_r050_build.log"))
            self.assertEqual(len(failed_logs), 1)
            self.assertIn("[DynamicCellDSG][Build]", failed_logs[0].read_text(encoding="utf-8"))

    def test_reuse_still_reruns_insert_and_query(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            fixture = RunnerFixture(Path(temp_dir))
            first = fixture.run(SEGMENTS_LIST="2 4", INITIAL_RATIOS="0.25 0.5")
            self.assertEqual(first.returncode, 0, first.stdout + first.stderr)
            fixture.calls.write_text("", encoding="utf-8")
            second = fixture.run(
                SEGMENTS_LIST="2 4", INITIAL_RATIOS="0.25 0.5",
                FORCE_REBUILD="0", FORCE_REGENERATE_WORKLOAD="0",
            )
            self.assertEqual(second.returncode, 0, second.stdout + second.stderr)
            lines = fixture.call_lines()
            self.assertEqual(sum(line.startswith("insert_and_query_dynamic_cell_dsg_index ") for line in lines), 4)
            self.assertFalse(any(line.startswith("build_dynamic_cell_dsg_index ") for line in lines))

    def test_grid_runs_in_declared_order_and_headers_are_first_line(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            fixture = RunnerFixture(Path(temp_dir))
            result = fixture.run(
                SEGMENTS_LIST="2 4", INITIAL_RATIOS="0.25 0.5 0.75"
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            calls = fixture.call_lines()
            builders = [
                line for line in calls if line.startswith("build_dynamic_cell_dsg_index ")
            ]
            queries = [
                line
                for line in calls
                if line.startswith("insert_and_query_dynamic_cell_dsg_index ")
            ]
            self.assertEqual(len(builders), 6)
            self.assertEqual(len(queries), 6)
            names = "s2_r025 s2_r050 s2_r075 s4_r025 s4_r050 s4_r075".split()
            ordered_calls = []
            for line in calls:
                tokens = shlex.split(line)
                if tokens[0] not in (
                    "build_dynamic_cell_dsg_index",
                    "insert_and_query_dynamic_cell_dsg_index",
                ):
                    continue
                index_dir = tokens[tokens.index("-index_dir") + 1]
                configuration = (
                    index_dir.rsplit("/", 1)[-1]
                    .removeprefix("cell_dsg_")
                    .split(".runner-tmp.", 1)[0]
                )
                ordered_calls.append((tokens[0], configuration))
            self.assertEqual(
                ordered_calls,
                [
                    (application, name)
                    for name in names
                    for application in (
                        "build_dynamic_cell_dsg_index",
                        "insert_and_query_dynamic_cell_dsg_index",
                    )
                ],
            )
            config = self._read_config(fixture)
            self.assertEqual(config["configurations"].split(), names)
            ratios = ("0.25", "0.5", "0.75", "0.25", "0.5", "0.75")
            segments = ("2", "2", "2", "4", "4", "4")
            for name, segment, ratio in zip(names, segments, ratios):
                expected = (
                    "[runner][config] method=Dynamic-Cell-DSG "
                    f"segments_per_attr={segment} initial_ratio={ratio} "
                    "search_ef=32 candidate_pool_size=16 query_k=3 "
                    "min_cell_size=8 seed=2025"
                )
                for suffix in ("build", "insert_query"):
                    log = fixture.result_dir / "logs" / f"dynamic_cell_dsg_{name}_{suffix}.log"
                    self.assertEqual(log.read_text(encoding="utf-8").splitlines()[0], expected)

    def test_ratio_spelling_normalizes_to_one_configuration(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            fixture = RunnerFixture(Path(temp_dir))
            result = fixture.run(SEGMENTS_LIST="2", INITIAL_RATIOS="0.50")
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            config = self._read_config(fixture)
            self.assertEqual(config["initial_ratios"], "0.5")
            self.assertEqual(config["configurations"], "s2_r050")
            calls = fixture.call_lines()
            self.assertEqual(
                sum(line.startswith("build_dynamic_cell_dsg_index ") for line in calls), 1
            )
            self.assertEqual(
                sum(
                    line.startswith("insert_and_query_dynamic_cell_dsg_index ")
                    for line in calls
                ),
                1,
            )

    def test_duplicate_normalized_ratio_is_rejected_before_apps(self) -> None:
        self._assert_preflight_failure("duplicate", INITIAL_RATIOS="0.5 0.50")

    def test_fractional_percent_ratio_is_rejected_before_apps(self) -> None:
        self._assert_preflight_failure("integral percentage", INITIAL_RATIOS="0.333")

    def test_fraction_syntax_is_rejected_before_apps(self) -> None:
        self._assert_preflight_failure("valid decimal", INITIAL_RATIOS="1/2")

    def test_duplicate_segment_is_rejected_before_apps(self) -> None:
        self._assert_preflight_failure("duplicate", SEGMENTS_LIST="2 02")

    def test_invalid_candidate_budget_is_rejected_before_apps(self) -> None:
        self._assert_preflight_failure("candidate_pool_size", CANDIDATE_POOL_SIZE="2")

    def test_concrete_output_role_collision_is_rejected_before_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            fixture = RunnerFixture(Path(temp_dir))
            collision = (
                fixture.result_dir / "indexes" / "cell_dsg_s2_r050"
            )
            result = fixture.run(
                SEGMENTS_LIST="2", ATTRS=bash_path(collision)
            )
            self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn(
                "output role collision", (result.stdout + result.stderr).lower()
            )
            self.assertFalse(fixture.calls.exists(), result.stdout + result.stderr)
            self.assertFalse(fixture.result_root.exists())
            self.assertFalse(collision.exists())

    def test_ancestor_output_role_collision_is_rejected_before_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            fixture = RunnerFixture(Path(temp_dir))
            collision = (
                fixture.result_dir / "indexes" / "cell_dsg_s2_r050" / "attrs.bin"
            )
            result = fixture.run(
                SEGMENTS_LIST="2", ATTRS=bash_path(collision)
            )
            self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn(
                "output role collision", (result.stdout + result.stderr).lower()
            )
            self.assertFalse(fixture.calls.exists(), result.stdout + result.stderr)
            self.assertFalse(fixture.result_root.exists())
            self.assertFalse(collision.exists())

    def test_unrepresentable_run_config_value_is_rejected_before_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            fixture = RunnerFixture(Path(temp_dir))
            unrepresentable = fixture.root / "attrs=unrepresentable.bin"
            result = fixture.run(ATTRS=bash_path(unrepresentable))
            self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn(
                "run config value cannot contain '='",
                (result.stdout + result.stderr).lower(),
            )
            self.assertFalse(fixture.calls.exists(), result.stdout + result.stderr)
            self.assertFalse(fixture.result_root.exists())
            self.assertFalse(unrepresentable.exists())

    def test_attrs_cannot_replace_collector_dependency(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            fixture = RunnerFixture(Path(temp_dir))
            collector_bytes = fixture.collector.read_bytes()
            result = fixture.run(
                ATTRS=bash_path(fixture.collector),
                FORCE_REGENERATE_WORKLOAD="1",
            )
            self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn(
                "read-only dependency collision",
                (result.stdout + result.stderr).lower(),
            )
            self.assertEqual(fixture.collector.read_bytes(), collector_bytes)
            self.assertFalse(fixture.calls.exists(), result.stdout + result.stderr)
            self.assertFalse(fixture.result_root.exists())

    def test_config_index_cannot_contain_build_dependencies(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            fixture = RunnerFixture(Path(temp_dir))
            index_root = fixture.root / "protected indexes"
            nested_build = index_root / "cell_dsg_s2_r050" / "toolchain"
            nested_apps = nested_build / "apps"
            nested_apps.mkdir(parents=True)
            dependency_bytes = {}
            for source in fixture.build.iterdir():
                destination = nested_apps / source.name
                shutil.copy2(source, destination)
                dependency_bytes[destination] = destination.read_bytes()

            result = fixture.run(
                SEGMENTS_LIST="2",
                INDEX_ROOT=bash_path(index_root),
                BUILD_DIR=bash_path(nested_build),
            )
            self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn(
                "read-only dependency collision",
                (result.stdout + result.stderr).lower(),
            )
            for dependency, original in dependency_bytes.items():
                self.assertTrue(dependency.is_file(), dependency)
                self.assertEqual(dependency.read_bytes(), original, dependency)
            self.assertFalse(fixture.calls.exists(), result.stdout + result.stderr)
            self.assertFalse(fixture.result_root.exists())

    def test_attrs_cannot_replace_python_executable_dependency(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            fixture = RunnerFixture(Path(temp_dir))
            python_wrapper = fixture.root / "configured-python"
            python_wrapper.write_text(
                "#!/usr/bin/env bash\n"
                f"exec {shlex.quote(fixture.env['PYTHON'])} \"$@\"\n",
                encoding="utf-8",
                newline="\n",
            )
            python_wrapper.chmod(0o755)
            interpreter_bytes = python_wrapper.read_bytes()

            result = fixture.run(
                PYTHON=bash_path(python_wrapper),
                ATTRS=bash_path(python_wrapper),
                FORCE_REGENERATE_WORKLOAD="1",
            )
            self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn(
                "read-only dependency collision",
                (result.stdout + result.stderr).lower(),
            )
            self.assertEqual(python_wrapper.read_bytes(), interpreter_bytes)
            self.assertFalse(fixture.calls.exists(), result.stdout + result.stderr)
            self.assertFalse(fixture.result_root.exists())

    def test_run_config_contains_all_reproducibility_fields(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            fixture = RunnerFixture(Path(temp_dir))
            result = fixture.run(SEGMENTS_LIST="4 2", INITIAL_RATIOS="0.75 0.25")
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            config = self._read_config(fixture)
            expected_keys = {
                "git_commit", "git_branch", "build_dir", "dataset_path",
                "query_path", "attrs_path", "gt_root", "result_dir",
                "index_root", "log_dir", "remaining_root", "dataset", "n",
                "attr_dim", "seed", "query_num", "query_k", "search_ef",
                "candidate_pool_size", "segments_list", "initial_ratios",
                "configurations", "min_cell_size", "dsg_k",
                "dsg_ef_construction", "dsg_ef_max", "dsg_alpha",
                "force_rebuild", "force_regenerate_workload", "started_utc",
            }
            self.assertEqual(set(config), expected_keys)
            for key in (
                "build_dir", "dataset_path", "query_path", "attrs_path",
                "gt_root", "result_dir", "index_root", "log_dir",
                "remaining_root",
            ):
                self.assertTrue(config[key].startswith("/"), f"{key}={config[key]}")
            self.assertEqual(config["segments_list"], "4 2")
            self.assertEqual(config["initial_ratios"], "0.75 0.25")
            self.assertEqual(
                config["configurations"], "s4_r075 s4_r025 s2_r075 s2_r025"
            )
            self.assertRegex(config["git_commit"], r"^(?:[0-9a-f]{40}|unknown)$")
            self.assertTrue(config["git_branch"])
            self.assertRegex(config["started_utc"], r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")

    def test_query_failure_preserves_previous_formal_log_and_result_triplet(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            fixture = RunnerFixture(Path(temp_dir))
            seeded = self._seed_formal_triplet(fixture.result_dir)
            formal_log = fixture.result_dir / "logs" / "dynamic_cell_dsg_s2_r050_insert_query.log"
            formal_log.parent.mkdir(parents=True, exist_ok=True)
            old_log = b"old-formal-query-log\n"
            formal_log.write_bytes(old_log)

            result = fixture.run(
                SEGMENTS_LIST="2", STUB_FAIL_QUERY="1",
                STUB_COLLECTOR_RECORD=bash_path(fixture.root / "collector-called"),
            )
            self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertEqual(formal_log.read_bytes(), old_log)
            self._assert_bytes_unchanged(seeded)

    def test_query_failure_moves_attempt_log_under_failed_run_id(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            fixture = RunnerFixture(Path(temp_dir))
            seeded = self._seed_formal_triplet(fixture.result_dir)
            result = fixture.run(SEGMENTS_LIST="2", STUB_FAIL_QUERY="1")
            self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
            failed_logs = list(
                (fixture.result_dir / "logs" / "failed").glob(
                    "*/dynamic_cell_dsg_s2_r050_insert_query.log"
                )
            )
            self.assertEqual(len(failed_logs), 1, result.stdout + result.stderr)
            lines = failed_logs[0].read_text(encoding="utf-8").splitlines()
            self.assertEqual(
                lines[0],
                "[runner][config] method=Dynamic-Cell-DSG segments_per_attr=2 "
                "initial_ratio=0.5 search_ef=32 candidate_pool_size=16 "
                "query_k=3 min_cell_size=8 seed=2025",
            )
            self.assertIn("injected dynamic query failure", "\n".join(lines[1:]))
            self._assert_bytes_unchanged(seeded)

    def test_query_failure_does_not_call_collector(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            fixture = RunnerFixture(Path(temp_dir))
            seeded = self._seed_formal_triplet(fixture.result_dir)
            record = fixture.root / "collector-called"
            wrapper = self._collector_wrapper(fixture)
            result = fixture.run(
                SEGMENTS_LIST="2", STUB_FAIL_QUERY="1",
                COLLECTOR=bash_path(wrapper),
                STUB_COLLECTOR_RECORD=bash_path(record),
            )
            self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertFalse(record.exists(), result.stdout + result.stderr)
            self._assert_bytes_unchanged(seeded)

    def test_collector_failure_preserves_old_run_config_and_csv_pair(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            fixture = RunnerFixture(Path(temp_dir))
            seeded = self._seed_formal_triplet(fixture.result_dir)
            wrapper = self._collector_wrapper(fixture)
            record = fixture.root / "collector-called"
            result = fixture.run(
                SEGMENTS_LIST="2", COLLECTOR=bash_path(wrapper),
                STUB_COLLECTOR_FAIL="1",
                STUB_COLLECTOR_RECORD=bash_path(record),
            )
            self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertEqual(record.read_text(encoding="utf-8"), "called\n")
            self._assert_bytes_unchanged(seeded)
            self.assertTrue(
                (fixture.result_dir / "logs" / "dynamic_cell_dsg_s2_r050_insert_query.log").is_file()
            )

    def test_triplet_publish_failure_restores_all_three_files(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            fixture = RunnerFixture(Path(temp_dir))
            seeded = self._seed_formal_triplet(fixture.result_dir)
            hook = fixture.root / "fail-triplet-publish"
            hook.write_text("#!/usr/bin/env bash\nexit 79\n", encoding="utf-8", newline="\n")
            hook.chmod(0o755)
            result = fixture.run(
                SEGMENTS_LIST="2",
                PHASE45_RUNNER_TEST_TRIPLET_PUBLISH_HOOK=bash_path(hook),
            )
            self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
            self._assert_bytes_unchanged(seeded)

    def test_success_publishes_matching_run_config_and_csv_pair(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            fixture = RunnerFixture(Path(temp_dir))
            result = fixture.run(SEGMENTS_LIST="2 4", INITIAL_RATIOS="0.25 0.5")
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            with (fixture.result_dir / "dynamic_cell_dsg.csv").open(
                newline="", encoding="utf-8"
            ) as stream:
                long_rows = list(csv.DictReader(stream))
            with (fixture.result_dir / "dynamic_cell_dsg_summary.csv").open(
                newline="", encoding="utf-8"
            ) as stream:
                wide_rows = list(csv.DictReader(stream))
            config = self._read_config(fixture)
            configuration_count = len(config["configurations"].split())
            self.assertEqual(len(long_rows), 7 * configuration_count)
            self.assertEqual(len(wide_rows), configuration_count)
            self.assertEqual(
                {(row["segments_per_attr"], row["initial_ratio"]) for row in wide_rows},
                {("2", "0.25"), ("2", "0.5"), ("4", "0.25"), ("4", "0.5")},
            )

    def test_every_successful_rerun_replaces_insert_query_log(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            fixture = RunnerFixture(Path(temp_dir))
            first = fixture.run(SEGMENTS_LIST="2", STUB_QUERY_QPS="11111")
            self.assertEqual(first.returncode, 0, first.stdout + first.stderr)
            formal_log = fixture.result_dir / "logs" / "dynamic_cell_dsg_s2_r050_insert_query.log"
            self.assertIn("QueryQPS=11111", formal_log.read_text(encoding="utf-8"))
            second = fixture.run(
                SEGMENTS_LIST="2", FORCE_REBUILD="0", FORCE_REGENERATE_WORKLOAD="0",
                STUB_QUERY_QPS="22222",
            )
            self.assertEqual(second.returncode, 0, second.stdout + second.stderr)
            contents = formal_log.read_text(encoding="utf-8")
            self.assertIn("QueryQPS=22222", contents)
            self.assertNotIn("QueryQPS=11111", contents)

    def test_accepts_real_cpp_fixed_four_decimal_range_ratios(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            fixture = RunnerFixture(Path(temp_dir))
            result = fixture.run(SEGMENTS_LIST="2")
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            log = (
                fixture.result_dir
                / "logs"
                / "dynamic_cell_dsg_s2_r050_insert_query.log"
            ).read_text(encoding="utf-8")
            for percent in (1, 2, 4, 8, 16, 32, 64):
                self.assertIn(f"RangeRatio={percent:.4f}", log)

    def test_rejects_invalid_numeric_range_ratio_sets(self) -> None:
        invalid_sets = {
            "non-integral": "1 2 4 8 16 32 64.5",
            "nan": "1 2 4 8 16 32 NaN",
            "infinity": "1 2 4 8 16 32 Infinity",
            "duplicate": "1 2 4 8 16 32 32",
            "wrong-set": "1 2 4 8 16 32 63",
        }
        for label, ratios in invalid_sets.items():
            with self.subTest(label=label), tempfile.TemporaryDirectory() as temp_dir:
                fixture = RunnerFixture(Path(temp_dir))
                result = fixture.run(
                    SEGMENTS_LIST="2",
                    STUB_RATIO_FORMAT="raw",
                    STUB_QUERY_RATIOS=ratios,
                )
                self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertFalse(
                    (fixture.result_dir / "dynamic_cell_dsg.csv").exists(),
                    result.stdout + result.stderr,
                )

    def _assert_preflight_failure(self, message: str, **overrides: str) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            fixture = RunnerFixture(Path(temp_dir))
            result = fixture.run(**overrides)
            self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn(message, (result.stdout + result.stderr).lower())
            self.assertFalse(fixture.calls.exists(), result.stdout + result.stderr)
            self.assertFalse(fixture.result_root.exists())

    @staticmethod
    def _read_config(fixture: RunnerFixture) -> dict[str, str]:
        return DynamicExperimentRunnerTest._read_config_from_dir(fixture.result_dir)

    @staticmethod
    def _read_config_from_dir(result_dir: Path) -> dict[str, str]:
        lines = (result_dir / "run_config.txt").read_text(
            encoding="utf-8"
        ).splitlines()
        return dict(line.split("=", 1) for line in lines)


if __name__ == "__main__":
    ARGS = parse_args()
    unittest.main(argv=[sys.argv[0]])
