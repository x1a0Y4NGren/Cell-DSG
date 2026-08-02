#!/usr/bin/env python3

import argparse
import math
import os
import re
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
from pathlib import Path


POINT_COUNT = 64
ATTR_DIM = 3
QUERY_COUNT = 8
TOPK = 3
RATIOS = (1, 2, 4, 8, 16, 32, 64)
SEGMENTS = (2, 4)

BUILD_PATTERN = re.compile(
    r"^\[Cell-DSG\]\[build\] BuildTimeMs=([^ ]+) "
    r"IndexSizeBytes=(\d+) TotalCells=(\d+) NonEmptyCells=(\d+) "
    r"DsgCells=(\d+) BruteCells=(\d+) AvgCellSize=([^ ]+) "
    r"MinCellSize=(\d+) MaxCellSize=(\d+) "
    r"SegmentsPerAttr=(\d+) AttrDim=(\d+)$"
)
QUERY_PATTERN = re.compile(
    r"^\[Cell-DSG\]\[segments (\d+)\]\[search_ef (\d+)\]"
    r"\[candidate_pool (\d+)\]\[Range ratio (\d+\.\d{4})%\] "
    r"Recall=([^ ]+) Latency=([^ ]+) ms QPS=([^ ]+) "
    r"IndexSizeBytes=(\d+) AvgTouchedCells=([^ ]+) "
    r"AvgCandidateCount=([^ ]+) AvgReturnedAfterFilter=([^ ]+) "
    r"IncompleteQueryCount=(\d+)$"
)


def run(command: list[str], env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command, capture_output=True, text=True, check=False, env=env
    )


def write_vectors(path: Path, rows: list[list[float]]) -> None:
    dimension = len(rows[0])
    values = [value for row in rows for value in row]
    with path.open("wb") as output:
        output.write(struct.pack("<II", len(rows), dimension))
        output.write(struct.pack(f"<{len(values)}f", *values))


def snapshot(directory: Path) -> tuple[tuple[str, str, bytes | str | None, int], ...]:
    entries = []
    for path in (directory, *directory.rglob("*")):
        metadata = path.lstat()
        relative = "." if path == directory else str(path.relative_to(directory))
        if stat.S_ISLNK(metadata.st_mode):
            kind = "symlink"
            payload: bytes | str | None = os.readlink(path)
        elif stat.S_ISREG(metadata.st_mode):
            kind = "file"
            payload = path.read_bytes()
        elif stat.S_ISDIR(metadata.st_mode):
            kind = "directory"
            payload = None
        else:
            kind = "other"
            payload = None
        entries.append((relative, kind, payload, metadata.st_mtime_ns))
    return tuple(sorted(entries))


def directory_size(directory: Path) -> int:
    return sum(path.stat().st_size for path in directory.rglob("*") if path.is_file())


def require_success(command: list[str], env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    result = run(command, env)
    assert result.returncode == 0, result.stdout + result.stderr
    return result


def require_failure(command: list[str], expected: str, env: dict[str, str] | None = None) -> None:
    result = run(command, env)
    assert result.returncode != 0, "command unexpectedly succeeded: " + " ".join(command)
    output = result.stdout + result.stderr
    assert expected.lower() in output.lower(), f"expected {expected!r} in:\n{output}"


def remove_arg(command: list[str], flag: str) -> list[str]:
    changed = command.copy()
    index = changed.index(flag)
    del changed[index : index + 2]
    return changed


def replace_arg(command: list[str], flag: str, value: str) -> list[str]:
    changed = command.copy()
    changed[changed.index(flag) + 1] = value
    return changed


def build_line(output: str) -> re.Match[str]:
    lines = [line for line in output.splitlines() if line.strip()]
    assert len(lines) == 1, output
    match = BUILD_PATTERN.fullmatch(lines[0])
    assert match is not None, lines[0]
    return match


def validate_build(output: str, size: int, segments: int) -> tuple[str, ...]:
    match = build_line(output)
    (
        build_time,
        reported_size,
        total_cells,
        non_empty,
        dsg_cells,
        brute_cells,
        average,
        minimum,
        maximum,
        reported_segments,
        attr_dim,
    ) = match.groups()
    assert math.isfinite(float(build_time)) and float(build_time) >= 0.0
    assert int(reported_size) == size and size > 0
    assert 0 < int(total_cells) <= segments**ATTR_DIM
    assert 0 < int(non_empty) <= POINT_COUNT
    assert int(dsg_cells) + int(brute_cells) == int(non_empty)
    for value in (average,):
        assert math.isfinite(float(value)) and float(value) > 0.0
    assert 1 <= int(minimum) <= int(maximum) <= POINT_COUNT
    assert (int(reported_segments), int(attr_dim)) == (segments, ATTR_DIM)
    return match.groups()


def validate_query(output: str, size: int, segments: int) -> None:
    assert "BuildTime" not in output
    lines = [line for line in output.splitlines() if line.strip()]
    assert len(lines) == len(RATIOS), output
    observed_ratios = []
    for line in lines:
        match = QUERY_PATTERN.fullmatch(line)
        assert match is not None, line
        (
            reported_segments,
            search_ef,
            pool,
            ratio,
            recall,
            latency,
            qps,
            reported_size,
            touched,
            candidates,
            returned,
            incomplete,
        ) = match.groups()
        assert (int(reported_segments), int(search_ef), int(pool)) == (segments, 32, 16)
        observed_ratios.append(float(ratio))
        for value in (recall, latency, qps, touched, candidates, returned):
            assert math.isfinite(float(value)) and float(value) >= 0.0, line
        assert 0.0 <= float(recall) <= 1.0
        assert int(reported_size) == size
        assert 0.0 <= float(returned) <= TOPK
        assert 0 <= int(incomplete) <= QUERY_COUNT
    assert observed_ratios == [float(ratio) for ratio in RATIOS]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--generator", type=Path, required=True)
    parser.add_argument("--attribute-generator", type=Path, required=True)
    parser.add_argument("--builder", type=Path, required=True)
    parser.add_argument("--production-builder", type=Path, required=True)
    parser.add_argument("--query", type=Path, required=True)
    parser.add_argument("--runner", type=Path, required=True)
    parser.add_argument("--toy-data", type=Path, required=True)
    parser.add_argument("--toy-query", type=Path, required=True)
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as temp_dir:
        temp = Path(temp_dir)
        points = temp / "points.bin"
        queries = temp / "queries.bin"
        attrs = temp / "attrs.bin"
        groundtruth_root = temp / "groundtruth"
        point_rows = [
            [float(label), float(label % 11), float((label * 7) % 13)]
            for label in range(POINT_COUNT)
        ]
        query_rows = [point_rows[label].copy() for label in (0, 5, 11, 19, 27, 36, 47, 58)]
        write_vectors(points, point_rows)
        write_vectors(queries, query_rows)

        require_success(
            [
                "python3", str(args.attribute_generator), "--N", "64",
                "--attr-dim", "3", "--seed", "2025", "--value-max", "63",
                "--output", str(attrs),
            ]
        )
        generator = [
            str(args.generator), "-dataset", "toy3", "-N", "64",
            "-dataset_path", str(points), "-query_path", str(queries),
            "-attrs_path", str(attrs), "-attr_dim", "3", "-query_num", "8",
            "-query_k", "3", "-groundtruth_root", str(groundtruth_root),
            "-seed", "2025",
        ]
        require_success(generator)

        builders: dict[int, list[str]] = {}
        queries_by_segment: dict[int, list[str]] = {}
        published_snapshots: dict[
            int, tuple[tuple[str, str, bytes | str | None, int], ...]
        ] = {}
        for segments in SEGMENTS:
            index_dir = temp / f"cell-dsg-s{segments}"
            builder = [
                str(args.builder), "-dataset", "toy3", "-N", "64",
                "-dataset_path", str(points), "-query_path", str(queries),
                "-attrs_path", str(attrs), "-attr_dim", "3",
                "-segments_per_attr", str(segments), "-index_dir", str(index_dir),
                "-k", "8", "-ef_construction", "32", "-ef_max", "64",
                "-alpha", "1.2", "-min_cell_size", "8", "-seed", "2025",
            ]
            built = require_success(builder)
            size = directory_size(index_dir)
            validate_build(built.stdout, size, segments)
            assert (index_dir / "meta.bin").is_file()
            assert (index_dir / "cell_labels.bin").is_file()

            query = [
                str(args.query), "-dataset", "toy3", "-N", "64",
                "-dataset_path", str(points), "-query_path", str(queries),
                "-attrs_path", str(attrs), "-attr_dim", "3",
                "-segments_per_attr", str(segments), "-index_dir", str(index_dir),
                "-groundtruth_root", str(groundtruth_root), "-query_num", "8",
                "-query_k", "3", "-search_ef", "32",
                "-candidate_pool_size", "16",
            ]
            before = snapshot(index_dir)
            queried = require_success(query)
            validate_query(queried.stdout, size, segments)
            assert snapshot(index_dir) == before
            builders[segments] = builder
            queries_by_segment[segments] = query
            published_snapshots[segments] = before

        builder = builders[2]
        query = queries_by_segment[2]
        assert b"CELL_DSG_TEST_PUBLICATION_FAULT" not in args.production_builder.read_bytes()
        runner_source = args.runner.read_text(encoding="utf-8")
        assert "CELL_DSG_RUNNER_TEST_" not in runner_source

        production_index = temp / "production-builder-env-is-inert"
        production_builder = builder.copy()
        production_builder[0] = str(args.production_builder)
        production_builder = replace_arg(
            production_builder, "-index_dir", str(production_index)
        )
        production_fault_env = os.environ.copy()
        production_fault_env["CELL_DSG_TEST_PUBLICATION_FAULT"] = "staging-install"
        production_result = require_success(production_builder, production_fault_env)
        validate_build(
            production_result.stdout, directory_size(production_index), 2
        )
        require_failure(remove_arg(builder, "-attrs_path"), "missing required flag")
        require_failure(builder + ["-N", "64"], "duplicate flag")
        require_failure(builder + ["-bogus", "1"], "unknown flag")
        require_failure(replace_arg(builder, "-attr_dim", "1"), "attr_dim")
        require_failure(replace_arg(builder, "-segments_per_attr", "0"), "segments_per_attr")
        require_failure(replace_arg(builder, "-index_dir", str(points)), "overlap")
        symlink_input_tree = temp / "symlink-input-tree"
        symlink_input_tree.mkdir()
        real_symlink_points = symlink_input_tree / "points.bin"
        real_symlink_points.write_bytes(points.read_bytes())
        point_alias = temp / "points-alias.bin"
        point_alias.symlink_to(real_symlink_points)
        aliased_builder = replace_arg(builder, "-dataset_path", str(point_alias))
        aliased_builder = replace_arg(
            aliased_builder, "-index_dir", str(symlink_input_tree)
        )
        require_failure(aliased_builder, "overlap")
        assert real_symlink_points.read_bytes() == points.read_bytes()
        require_failure(remove_arg(query, "-index_dir"), "missing required flag")
        require_failure(query + ["-N", "64"], "duplicate flag")
        require_failure(query + ["-bogus", "1"], "unknown flag")
        require_failure(replace_arg(query, "-candidate_pool_size", "2"), "candidate_pool_size")
        require_failure(replace_arg(query, "-index_dir", str(temp / "missing-index")), "meta")
        require_failure(replace_arg(query, "-segments_per_attr", "4"), "segments_per_attr")

        corrupt_index = temp / "corrupt-index"
        corrupt_index.mkdir()
        (corrupt_index / "meta.bin").write_bytes(b"not-a-cell-dsg-index")
        require_failure(replace_arg(query, "-index_dir", str(corrupt_index)), "metadata")

        mismatched_attrs = temp / "attrs-secondary-mismatch.bin"
        changed = bytearray(attrs.read_bytes())
        header_size = struct.calcsize("<IIQI")
        secondary_offset = header_size + struct.calcsize("<i")
        original = struct.unpack_from("<i", changed, secondary_offset)[0]
        struct.pack_into("<i", changed, secondary_offset, original + 1000)
        mismatched_attrs.write_bytes(changed)
        require_failure(replace_arg(query, "-attrs_path", str(mismatched_attrs)), "fingerprint")

        old_snapshot = published_snapshots[2]
        bad_attrs = temp / "bad-attrs.bin"
        bad_attrs.write_bytes(b"bad")
        require_failure(replace_arg(builder, "-attrs_path", str(bad_attrs)), "ATTR")
        assert snapshot(temp / "cell-dsg-s2") == old_snapshot
        assert not list(temp.glob("cell-dsg-s2.tmp.*"))
        assert not list(temp.glob("cell-dsg-s2.backup.*"))

        publication_fault_env = os.environ.copy()
        publication_fault_env["CELL_DSG_TEST_PUBLICATION_FAULT"] = "staging-install"
        require_failure(builder, "publish index", publication_fault_env)
        assert snapshot(temp / "cell-dsg-s2") == old_snapshot
        assert not list(temp.glob("cell-dsg-s2.tmp.*"))
        assert not list(temp.glob("cell-dsg-s2.backup.*"))

        default_dir = temp / "default-min"
        explicit_dir = temp / "explicit-min"
        default_builder = replace_arg(builder, "-index_dir", str(default_dir))
        default_builder = remove_arg(default_builder, "-min_cell_size")
        explicit_builder = replace_arg(builder, "-index_dir", str(explicit_dir))
        explicit_builder = replace_arg(explicit_builder, "-min_cell_size", "64")
        default_groups = validate_build(
            require_success(default_builder).stdout, directory_size(default_dir), 2
        )
        explicit_groups = validate_build(
            require_success(explicit_builder).stdout, directory_size(explicit_dir), 2
        )
        assert default_groups[2:] == explicit_groups[2:]
        assert int(default_groups[4]) == 0

        # Repository toy binaries are intentionally ignored. A clean worktree
        # therefore exercises the runner with the equivalent fixtures created
        # above instead of depending on files from another worktree.
        runner_source_data = args.toy_data if args.toy_data.is_file() else points
        runner_query_data = args.toy_query if args.toy_query.is_file() else queries
        runner_root = temp / "runner-output"
        runner_env = os.environ.copy()
        runner_env.update(
            {
                "BUILD_DIR": str(args.builder.parent),
                "SOURCE_DATA": str(runner_source_data),
                "QUERY_PATH": str(runner_query_data),
                "OUTPUT_ROOT": str(runner_root),
                "SEGMENTS_LIST": "2 4",
            }
        )
        runner = require_success(["bash", str(args.runner)], runner_env)
        runner_lines = [line for line in runner.stdout.splitlines() if line.strip()]
        assert len(runner_lines) == 16, runner.stdout
        runner_build_lines = [line for line in runner_lines if BUILD_PATTERN.fullmatch(line)]
        runner_query_lines = [line for line in runner_lines if QUERY_PATTERN.fullmatch(line)]
        assert len(runner_build_lines) == 2, runner.stdout
        assert len(runner_query_lines) == 14, runner.stdout
        assert {int(BUILD_PATTERN.fullmatch(line).group(10)) for line in runner_build_lines} == {2, 4}
        assert {int(QUERY_PATTERN.fullmatch(line).group(1)) for line in runner_query_lines} == {2, 4}

        runner_targets = (
            runner_root / "data" / "toy_N64_data.bin",
            runner_root / "attributes" / "toy_N64_A3_seed2025.bin",
            runner_root / "groundtruth",
            runner_root / "indexes" / "cell_dsg_s2",
            runner_root / "indexes" / "cell_dsg_s4",
        )
        before_fault = {target: snapshot(target) for target in runner_targets}
        shim_dir = temp / "publication-command-shims"
        shim_dir.mkdir()
        mv_shim = shim_dir / "mv"
        mv_shim.write_text(
            """#!/usr/bin/env bash
source_path="${@: -2:1}"
destination="${@: -1}"
if [[ -n "${CELL_DSG_SHIM_FAIL_MV_DESTINATION:-}" &&
      "$source_path" == *".runner-tmp."* &&
      "$destination" == "$CELL_DSG_SHIM_FAIL_MV_DESTINATION" ]]; then
  echo "injected publication install failure" >&2
  exit 1
fi
exec /usr/bin/mv "$@"
""",
            encoding="utf-8",
        )
        mv_shim.chmod(0o755)
        rm_shim = shim_dir / "rm"
        rm_shim.write_text(
            """#!/usr/bin/env bash
if [[ "${CELL_DSG_SHIM_FAIL_BACKUP_GC:-0}" == "1" ]]; then
  for argument in "$@"; do
    if [[ "$argument" == *".runner-backup."* ]]; then
      exit 1
    fi
  done
fi
exec /usr/bin/rm "$@"
""",
            encoding="utf-8",
        )
        rm_shim.chmod(0o755)

        install_fault_env = runner_env.copy()
        install_fault_env["PATH"] = str(shim_dir) + os.pathsep + install_fault_env["PATH"]
        install_fault_env["CELL_DSG_SHIM_FAIL_MV_DESTINATION"] = str(
            runner_targets[1]
        )
        require_failure(
            ["bash", str(args.runner)], "injected publication install failure",
            install_fault_env,
        )
        assert {target: snapshot(target) for target in runner_targets} == before_fault
        debris = [
            path
            for path in temp.rglob("*")
            if ".runner-tmp." in path.name or ".runner-backup." in path.name
        ]
        assert not debris, debris

        gc_fault_env = runner_env.copy()
        gc_fault_env["MIN_CELL_SIZE"] = "64"
        gc_fault_env["PATH"] = str(shim_dir) + os.pathsep + gc_fault_env["PATH"]
        gc_fault_env["CELL_DSG_SHIM_FAIL_BACKUP_GC"] = "1"
        gc_fault = require_success(["bash", str(args.runner)], gc_fault_env)
        assert "complete new publication remains active" in gc_fault.stderr
        assert snapshot(runner_root / "indexes" / "cell_dsg_s2") != before_fault[
            runner_root / "indexes" / "cell_dsg_s2"
        ]
        retained_backups = [
            path for path in temp.rglob("*") if ".runner-backup." in path.name
        ]
        assert retained_backups
        for backup in retained_backups:
            if backup.is_dir() and not backup.is_symlink():
                shutil.rmtree(backup)
            else:
                backup.unlink()
        assert not [path for path in temp.rglob("*") if ".runner-backup." in path.name]

        spaced_build = temp / "build path with spaces"
        spaced_apps = spaced_build / "apps"
        spaced_apps.mkdir(parents=True)
        for executable, installed_name in (
            (args.generator, args.generator.name),
            (args.production_builder, "build_cell_dsg_index"),
            (args.query, args.query.name),
        ):
            (spaced_apps / installed_name).symlink_to(executable)
        spaced_tools = temp / "tools path with spaces"
        spaced_tools.mkdir()
        spaced_python = spaced_tools / "python3"
        spaced_python.symlink_to(Path(sys.executable))
        spaced_env = runner_env.copy()
        spaced_env["BUILD_DIR"] = str(spaced_build)
        spaced_env["PYTHON"] = str(spaced_python)
        spaced_env["OUTPUT_ROOT"] = str(temp / "runner output with spaces")
        spaced = require_success(["bash", str(args.runner)], spaced_env)
        spaced_lines = [line for line in spaced.stdout.splitlines() if line.strip()]
        assert len(spaced_lines) == 16, spaced.stdout
        assert sum(BUILD_PATTERN.fullmatch(line) is not None for line in spaced_lines) == 2
        assert sum(QUERY_PATTERN.fullmatch(line) is not None for line in spaced_lines) == 14

        collision_env = runner_env.copy()
        collision_env["OUTPUT_ROOT"] = str(runner_source_data.parent)
        require_failure(["bash", str(args.runner)], "collision", collision_env)

        failed_root = temp / "runner-failed-output"
        failed_env = runner_env.copy()
        failed_env["OUTPUT_ROOT"] = str(failed_root)
        failed_env["ALPHA"] = "not-a-number"
        require_failure(["bash", str(args.runner)], "alpha", failed_env)
        assert not failed_root.exists()

        parent_failure = temp / "runner-parent-failure"
        parent_failure.mkdir()
        blocker = parent_failure / "blocker"
        blocker.write_bytes(b"protected")
        early_output = parent_failure / "new-output"
        parent_env = runner_env.copy()
        parent_env["OUTPUT_ROOT"] = str(early_output)
        parent_env["GT_ROOT"] = str(blocker / "groundtruth")
        require_failure(["bash", str(args.runner)], "not a directory", parent_env)
        assert blocker.read_bytes() == b"protected"
        assert not early_output.exists()


if __name__ == "__main__":
    main()
