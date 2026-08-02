#!/usr/bin/env python3

import argparse
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path


RATIOS = (1, 2, 4, 8, 16, 32, 64)
POINT_COUNT = 64
ATTR_DIM = 3
QUERY_COUNT = 8
TOPK = 3
ATTR_MAGIC = 0x41545452
FORMAT_VERSION = 1


def run(command: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(command, capture_output=True, text=True, check=False)


def snapshot_path(path: Path) -> object:
    if not path.exists():
        return None
    if path.is_file():
        return ("file", path.read_bytes())
    directories = tuple(
        sorted(
            str(entry.relative_to(path))
            for entry in path.rglob("*")
            if entry.is_dir()
        )
    )
    files = tuple(
        sorted(
            (str(entry.relative_to(path)), entry.read_bytes())
            for entry in path.rglob("*")
            if entry.is_file()
        )
    )
    return ("directory", directories, files)


def runner_failure_errors(
    runner: Path,
    environment: dict[str, str],
    expected_text: str,
    protected_paths: list[Path],
) -> list[str]:
    before = {path: snapshot_path(path) for path in protected_paths}
    result = subprocess.run(
        ["bash", str(runner)],
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    output = result.stdout + result.stderr
    errors = []
    if result.returncode == 0:
        errors.append(f"runner unexpectedly succeeded; expected {expected_text!r}")
    if expected_text not in output:
        errors.append(f"expected {expected_text!r} in runner output:\n{output}")
    for path, expected_state in before.items():
        actual_state = snapshot_path(path)
        if actual_state != expected_state:
            errors.append(f"runner changed protected path {path}")
    return errors


def require_failure(command: list[str], expected_text: str) -> None:
    result = run(command)
    assert result.returncode != 0, f"command unexpectedly succeeded: {' '.join(command)}"
    output = result.stdout + result.stderr
    assert expected_text in output, f"expected {expected_text!r} in:\n{output}"


def remove_arg(command: list[str], flag: str) -> list[str]:
    changed = command.copy()
    index = changed.index(flag)
    del changed[index : index + 2]
    return changed


def replace_arg(command: list[str], flag: str, value: str) -> list[str]:
    changed = command.copy()
    changed[changed.index(flag) + 1] = value
    return changed


def write_vectors(path: Path, rows: list[list[float]]) -> None:
    dimension = len(rows[0])
    values = [value for row in rows for value in row]
    with path.open("wb") as output:
        output.write(struct.pack("<II", len(rows), dimension))
        output.write(struct.pack(f"<{len(values)}f", *values))


def write_attributes(path: Path) -> None:
    values = [value for label in range(POINT_COUNT) for value in (label, label, label)]
    with path.open("wb") as output:
        output.write(
            struct.pack("<IIQI", ATTR_MAGIC, FORMAT_VERSION, POINT_COUNT, ATTR_DIM)
        )
        output.write(struct.pack(f"<{len(values)}i", *values))


def validate_primary_metrics(output: str, index_size: int) -> None:
    lines = [line for line in output.splitlines() if line.startswith("[Primary-DSG]")]
    assert len(lines) == len(RATIOS), output
    pattern = re.compile(
        r"^\[Primary-DSG\]\[search_ef (\d+)\]\[candidate_pool (\d+)\]"
        r"\[Range ratio (\d+\.\d{4})%\] "
        r"Recall=([^ ]+) Latency=([^ ]+) ms QPS=([^ ]+) "
        r"IndexSizeBytes=(\d+) IncompleteQueryCount=(\d+) "
        r"AvgReturnedAfterFilter=([^ ]+)$"
    )
    parsed_ratios = []
    for line in lines:
        match = pattern.fullmatch(line)
        assert match is not None, line
        search_ef, pool, ratio, recall, latency, qps, size, incomplete, returned = (
            match.groups()
        )
        assert int(search_ef) == 32
        assert int(pool) == 16
        parsed_ratios.append(float(ratio))
        for metric in (recall, latency, qps, returned):
            assert math.isfinite(float(metric)), line
        assert 0.0 <= float(recall) <= 1.0
        assert float(latency) >= 0.0
        assert float(qps) >= 0.0
        assert int(size) == index_size and int(size) > 0
        assert 0 <= int(incomplete) <= QUERY_COUNT
        assert 0.0 <= float(returned) <= TOPK
    assert parsed_ratios == [float(ratio) for ratio in RATIOS]


def validate_hnsw_build_metrics(output: str, index_size: int) -> None:
    lines = [
        line
        for line in output.splitlines()
        if line.startswith("[MA-Postfilter-HNSW][build]")
    ]
    assert len(lines) == 1, output
    pattern = re.compile(
        r"^\[MA-Postfilter-HNSW\]\[build\] "
        r"BuildTimeMs=([^ ]+) IndexSizeBytes=(\d+) "
        r"PointCount=(\d+) Dimension=(\d+) M=(\d+) "
        r"EfConstruction=(\d+) Seed=(\d+)$"
    )
    match = pattern.fullmatch(lines[0])
    assert match is not None, lines[0]
    build_time, size, point_count, dimension, m, ef_construction, seed = (
        match.groups()
    )
    assert math.isfinite(float(build_time))
    assert float(build_time) >= 0.0
    assert int(size) == index_size and int(size) > 0
    assert int(point_count) == POINT_COUNT
    assert int(dimension) == 2
    assert int(m) == 8
    assert int(ef_construction) == 32
    assert int(seed) == 2025


def validate_hnsw_query_metrics(
    output: str, index_size: int, candidate_pool_size: int
) -> int:
    lines = [
        line
        for line in output.splitlines()
        if line.startswith("[MA-Postfilter-HNSW][search_ef")
    ]
    assert len(lines) == len(RATIOS), output
    pattern = re.compile(
        r"^\[MA-Postfilter-HNSW\]\[search_ef (\d+)\]"
        r"\[candidate_pool (\d+)\]\[Range ratio (\d+\.\d{4})%\] "
        r"Recall=([^ ]+) Latency=([^ ]+) ms QPS=([^ ]+) "
        r"IndexSizeBytes=(\d+) IncompleteQueryCount=(\d+) "
        r"AvgReturnedAfterFilter=([^ ]+)$"
    )
    parsed_ratios = []
    incomplete_sum = 0
    for line in lines:
        match = pattern.fullmatch(line)
        assert match is not None, line
        search_ef, pool, ratio, recall, latency, qps, size, incomplete, returned = (
            match.groups()
        )
        assert int(search_ef) == 32
        assert int(pool) == candidate_pool_size
        parsed_ratios.append(float(ratio))
        for metric in (recall, latency, qps, returned):
            assert math.isfinite(float(metric)), line
        assert 0.0 <= float(recall) <= 1.0
        assert float(latency) >= 0.0
        assert float(qps) >= 0.0
        assert int(size) == index_size and int(size) > 0
        assert 0 <= int(incomplete) <= QUERY_COUNT
        assert 0.0 <= float(returned) <= TOPK
        incomplete_sum += int(incomplete)
    assert parsed_ratios == [float(ratio) for ratio in RATIOS]
    return incomplete_sum


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--generator", type=Path, required=True)
    parser.add_argument("--dsg-builder", type=Path, required=True)
    parser.add_argument("--primary-dsg", type=Path, required=True)
    parser.add_argument("--hnsw-builder", type=Path, required=True)
    parser.add_argument("--hnsw-query", type=Path, required=True)
    parser.add_argument("--runner", type=Path)
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as temp_dir:
        temp = Path(temp_dir)
        points = temp / "points.bin"
        queries = temp / "queries.bin"
        attrs = temp / "attrs.bin"
        index = temp / "toy2.dsg"
        hnsw_index = temp / "hnsw" / "toy2.hnsw"
        zero_index = temp / "zero.dsg"
        groundtruth_root = temp / "groundtruth"

        point_rows = [[float(label), float(label % 7)] for label in range(POINT_COUNT)]
        query_labels = (0, 5, 11, 19, 27, 36, 47, 58)
        query_rows = [
            [float(label) + 0.125, float(label % 7) - 0.125]
            for label in query_labels
        ]
        write_vectors(points, point_rows)
        write_vectors(queries, query_rows)

        hnsw_build = [
            str(args.hnsw_builder),
            "-dataset_path",
            str(points),
            "-N",
            "64",
            "-index_path",
            str(hnsw_index),
            "-M",
            "8",
            "-ef_construction",
            "32",
            "-seed",
            "2025",
        ]
        hnsw_built = run(hnsw_build)
        assert hnsw_built.returncode == 0, hnsw_built.stdout + hnsw_built.stderr
        assert hnsw_index.stat().st_size > 0
        validate_hnsw_build_metrics(hnsw_built.stdout, hnsw_index.stat().st_size)

        builder_collision_errors: list[str] = []
        for collision_kind in ("same-path", "hard-link"):
            collision_root = temp / f"hnsw-builder-{collision_kind}"
            collision_root.mkdir()
            collision_dataset = collision_root / "points-copy.bin"
            shutil.copy2(points, collision_dataset)
            if collision_kind == "same-path":
                collision_index = collision_dataset
            else:
                collision_index = collision_root / "index-alias.hnsw"
                os.link(collision_dataset, collision_index)
            before_collision = snapshot_path(collision_root)
            collision_command = replace_arg(
                hnsw_build, "-dataset_path", str(collision_dataset)
            )
            collision_command = replace_arg(
                collision_command, "-index_path", str(collision_index)
            )
            collision_result = run(collision_command)
            collision_output = collision_result.stdout + collision_result.stderr
            if collision_result.returncode == 0:
                builder_collision_errors.append(
                    f"HNSW builder accepted {collision_kind} dataset/index paths"
                )
            if collision_kind == "same-path":
                if collision_output.count(str(collision_dataset)) < 2:
                    builder_collision_errors.append(
                        "same-path rejection did not report both conflicting paths:\n"
                        + collision_output
                    )
            elif (
                str(collision_dataset) not in collision_output
                or str(collision_index) not in collision_output
            ):
                builder_collision_errors.append(
                    "hard-link rejection did not report both conflicting paths:\n"
                    + collision_output
                )
            if snapshot_path(collision_root) != before_collision:
                builder_collision_errors.append(
                    f"HNSW builder changed the {collision_kind} source copy"
                )
            collision_artifacts = sorted(
                path.name
                for path in collision_root.iterdir()
                if ".tmp." in path.name or ".backup." in path.name
            )
            if collision_artifacts:
                builder_collision_errors.append(
                    f"HNSW builder left {collision_kind} transaction artifacts: "
                    + repr(collision_artifacts)
                )
        assert not builder_collision_errors, "\n".join(builder_collision_errors)

        require_failure(
            remove_arg(hnsw_build, "-dataset_path"),
            "missing required flag",
        )
        require_failure(
            replace_arg(hnsw_build, "-dataset_path", str(temp / "missing.bin")),
            "failed to open point file",
        )
        invalid_output = temp / "must-not-exist" / "invalid.hnsw"
        mismatched_n = replace_arg(hnsw_build, "-N", "63")
        mismatched_n = replace_arg(mismatched_n, "-index_path", str(invalid_output))
        require_failure(mismatched_n, "point count does not match -N")
        assert not invalid_output.parent.exists()
        require_failure(replace_arg(hnsw_build, "-M", "0"), "-M")
        require_failure(
            replace_arg(hnsw_build, "-M", "1"),
            "-M must be between 2 and 10000",
        )
        require_failure(
            replace_arg(hnsw_build, "-M", "10001"),
            "-M must be between 2 and 10000",
        )
        require_failure(
            replace_arg(hnsw_build, "-ef_construction", "0"),
            "-ef_construction",
        )
        require_failure(
            replace_arg(hnsw_build, "-ef_construction", "7"),
            "-ef_construction must be at least -M",
        )
        require_failure(hnsw_build + ["-seed", "7"], "duplicate flag")
        require_failure(hnsw_build + ["-attrs_path", str(attrs)], "unknown flag")

        blocked_parent = temp / "blocked-parent"
        blocked_parent.write_text("not a directory", encoding="utf-8")
        require_failure(
            replace_arg(
                hnsw_build,
                "-index_path",
                str(blocked_parent / "index.hnsw"),
            ),
            "output directory",
        )

        stale_index = b"stale index contents"
        hnsw_index.write_bytes(stale_index)
        replaced = run(hnsw_build)
        assert replaced.returncode == 0, replaced.stdout + replaced.stderr
        assert hnsw_index.read_bytes() != stale_index
        validate_hnsw_build_metrics(replaced.stdout, hnsw_index.stat().st_size)

        read_only_dir = temp / "read-only-output"
        read_only_dir.mkdir()
        read_only_index = read_only_dir / "existing.hnsw"
        read_only_index.write_bytes(stale_index)
        read_only_index.chmod(0o444)
        read_only_dir.chmod(0o555)
        try:
            failed_save = run(
                replace_arg(hnsw_build, "-index_path", str(read_only_index))
            )
            assert failed_save.returncode != 0, (
                "unwritable output unexpectedly succeeded:\n"
                + failed_save.stdout
                + failed_save.stderr
            )
            assert "temporary index" in failed_save.stdout + failed_save.stderr
            assert read_only_index.read_bytes() == stale_index
            assert list(read_only_dir.iterdir()) == [read_only_index]
        finally:
            read_only_dir.chmod(0o755)
            read_only_index.chmod(0o644)

        zero_count = temp / "zero-count.bin"
        zero_count.write_bytes(struct.pack("<II", 0, 2))
        require_failure(
            replace_arg(hnsw_build, "-dataset_path", str(zero_count)),
            "point vector shape must be positive",
        )
        zero_dimension = temp / "zero-dimension.bin"
        zero_dimension.write_bytes(struct.pack("<II", POINT_COUNT, 0))
        require_failure(
            replace_arg(hnsw_build, "-dataset_path", str(zero_dimension)),
            "point vector shape must be positive",
        )
        truncated = temp / "truncated.bin"
        truncated.write_bytes(struct.pack("<II", POINT_COUNT, 2))
        require_failure(
            replace_arg(hnsw_build, "-dataset_path", str(truncated)),
            "point vector payload does not match its shape",
        )

        write_attributes(attrs)

        generator = [
            str(args.generator),
            "-dataset",
            "toy2",
            "-N",
            "64",
            "-dataset_path",
            str(points),
            "-query_path",
            str(queries),
            "-attrs_path",
            str(attrs),
            "-attr_dim",
            "3",
            "-query_num",
            "8",
            "-query_k",
            "3",
            "-groundtruth_root",
            str(groundtruth_root),
            "-seed",
            "2025",
        ]
        generated = run(generator)
        assert generated.returncode == 0, generated.stdout + generated.stderr

        dsg_build = [
            str(args.dsg_builder),
            "-dataset",
            "toy2",
            "-N",
            "64",
            "-dataset_path",
            str(points),
            "-query_path",
            str(queries),
            "-index_path",
            str(index),
            "-query_num",
            "8",
            "-query_k",
            "3",
            "-k",
            "8",
            "-ef_construction",
            "32",
            "-ef_max",
            "64",
            "-seed",
            "2025",
        ]
        built = run(dsg_build)
        assert built.returncode == 0, built.stdout + built.stderr
        assert index.stat().st_size > 0

        primary = [
            str(args.primary_dsg),
            "-dataset",
            "toy2",
            "-N",
            "64",
            "-dataset_path",
            str(points),
            "-query_path",
            str(queries),
            "-attrs_path",
            str(attrs),
            "-attr_dim",
            "3",
            "-index_path",
            str(index),
            "-groundtruth_root",
            str(groundtruth_root),
            "-query_num",
            "8",
            "-query_k",
            "3",
            "-search_ef",
            "32",
            "-candidate_pool_size",
            "16",
        ]
        result = run(primary)
        assert result.returncode == 0, result.stdout + result.stderr
        validate_primary_metrics(result.stdout, index.stat().st_size)

        require_failure(remove_arg(primary, "-index_path"), "Usage:")
        require_failure(primary + ["-search_ef", "64"], "duplicate flag")
        require_failure(
            replace_arg(primary, "-candidate_pool_size", "2"),
            "candidate_pool_size",
        )
        require_failure(
            replace_arg(primary, "-candidate_pool_size", "65"),
            "candidate_pool_size",
        )
        require_failure(replace_arg(primary, "-dataset", "../escape"), "dataset")
        zero_index.write_bytes(b"")
        require_failure(replace_arg(primary, "-index_path", str(zero_index)), "index")

        hnsw_query = [
            str(args.hnsw_query),
            "-dataset",
            "toy2",
            "-N",
            "64",
            "-dataset_path",
            str(points),
            "-query_path",
            str(queries),
            "-attrs_path",
            str(attrs),
            "-attr_dim",
            "3",
            "-index_path",
            str(hnsw_index),
            "-groundtruth_root",
            str(groundtruth_root),
            "-query_num",
            "8",
            "-query_k",
            "3",
            "-search_ef",
            "32",
            "-candidate_pool_size",
            "16",
        ]
        hnsw_result = run(hnsw_query)
        assert hnsw_result.returncode == 0, hnsw_result.stdout + hnsw_result.stderr
        validate_hnsw_query_metrics(
            hnsw_result.stdout, hnsw_index.stat().st_size, 16
        )

        small_pool_query = replace_arg(hnsw_query, "-candidate_pool_size", "3")
        small_pool_result = run(small_pool_query)
        assert small_pool_result.returncode == 0, (
            small_pool_result.stdout + small_pool_result.stderr
        )
        assert (
            validate_hnsw_query_metrics(
                small_pool_result.stdout, hnsw_index.stat().st_size, 3
            )
            > 0
        )

        require_failure(
            replace_arg(hnsw_query, "-index_path", str(temp / "missing.hnsw")),
            "index",
        )
        zero_hnsw_index = temp / "zero.hnsw"
        zero_hnsw_index.write_bytes(b"")
        require_failure(
            replace_arg(hnsw_query, "-index_path", str(zero_hnsw_index)),
            "index",
        )
        require_failure(
            replace_arg(hnsw_query, "-candidate_pool_size", "2"),
            "candidate_pool_size",
        )
        require_failure(
            replace_arg(hnsw_query, "-attr_dim", "2"),
            "attribute dimension",
        )
        require_failure(
            replace_arg(hnsw_query, "-dataset", "../escape"),
            "dataset",
        )
        require_failure(hnsw_query + ["-search_ef", "64"], "duplicate flag")
        require_failure(hnsw_query + ["-unknown", "value"], "unknown flag")

        if args.runner is not None:
            runner_root = temp / "runner"
            runner_env = os.environ.copy()
            leaked_root = temp / "inherited-runner-outputs"
            runner_env.update(
                {
                    "ATTRS": str(leaked_root / "attrs.bin"),
                    "GT_ROOT": str(leaked_root / "groundtruth"),
                    "DSG_INDEX_PATH": str(leaked_root / "index.dsg"),
                    "HNSW_INDEX_PATH": str(leaked_root / "index.hnsw"),
                }
            )
            for inherited_path_variable in (
                "ATTRS",
                "GT_ROOT",
                "DSG_INDEX_PATH",
                "HNSW_INDEX_PATH",
                "SOURCE_DATA",
                "QUERY_PATH",
                "PYTHON",
            ):
                runner_env.pop(inherited_path_variable, None)
            runner_python = sys.executable
            if not runner_python.startswith("/"):
                discovered_python = subprocess.run(
                    ["bash", "-c", "command -v python3"],
                    env=runner_env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                assert discovered_python.returncode == 0, (
                    discovered_python.stdout + discovered_python.stderr
                )
                runner_python = discovered_python.stdout.strip()
            runner_env.update(
                {
                    "BUILD_DIR": str(args.primary_dsg.parent.parent),
                    "PYTHON": runner_python,
                    "N": "64",
                    "ATTR_DIM": "3",
                    "SEED": "2025",
                    "QUERY_NUM": "8",
                    "QUERY_K": "3",
                    "SEARCH_EF": "32",
                    "CANDIDATE_POOL_SIZE": "16",
                    "OUTPUT_ROOT": str(runner_root),
                    "SOURCE_DATA": str(points),
                    "QUERY_PATH": str(queries),
                }
            )
            runner_result = subprocess.run(
                ["bash", str(args.runner)],
                env=runner_env,
                capture_output=True,
                text=True,
                check=False,
            )
            runner_output = runner_result.stdout + runner_result.stderr
            assert runner_result.returncode == 0, runner_output
            assert not leaked_root.exists()

            dsg_indexes = list(runner_root.rglob("*.dsg"))
            hnsw_indexes = list(runner_root.rglob("*.hnsw"))
            assert len(dsg_indexes) == 1, dsg_indexes
            assert len(hnsw_indexes) == 1, hnsw_indexes
            assert dsg_indexes[0].stat().st_size > 0
            assert hnsw_indexes[0].stat().st_size > 0
            validate_primary_metrics(runner_output, dsg_indexes[0].stat().st_size)
            validate_hnsw_query_metrics(
                runner_output, hnsw_indexes[0].stat().st_size, 16
            )

            missing_source_root = temp / "runner-missing-source"
            missing_source = temp / "missing-source.bin"
            missing_source_env = runner_env.copy()
            missing_source_env.update(
                {
                    "SOURCE_DATA": str(missing_source),
                    "OUTPUT_ROOT": str(missing_source_root),
                }
            )
            missing_source_result = subprocess.run(
                ["bash", str(args.runner)],
                env=missing_source_env,
                capture_output=True,
                text=True,
                check=False,
            )
            missing_source_output = (
                missing_source_result.stdout + missing_source_result.stderr
            )
            assert missing_source_result.returncode != 0, missing_source_output
            assert str(missing_source) in missing_source_output
            assert not missing_source_root.exists()

            safety_errors: list[str] = []

            attr_collision_root = temp / "runner-attr-collision"
            attr_collision_points = temp / "attr-collision-points.bin"
            write_vectors(attr_collision_points, point_rows)
            attr_collision_env = runner_env.copy()
            attr_collision_env.update(
                {
                    "SOURCE_DATA": str(attr_collision_points),
                    "ATTRS": str(attr_collision_points),
                    "OUTPUT_ROOT": str(attr_collision_root),
                }
            )
            safety_errors.extend(
                runner_failure_errors(
                    args.runner,
                    attr_collision_env,
                    "path collision",
                    [attr_collision_points, attr_collision_root],
                )
            )

            dsg_collision_root = temp / "runner-dsg-collision"
            dsg_collision_queries = temp / "dsg-collision-queries.bin"
            write_vectors(dsg_collision_queries, query_rows)
            dsg_collision_env = runner_env.copy()
            dsg_collision_env.update(
                {
                    "QUERY_PATH": str(dsg_collision_queries),
                    "DSG_INDEX_PATH": str(dsg_collision_queries),
                    "OUTPUT_ROOT": str(dsg_collision_root),
                }
            )
            safety_errors.extend(
                runner_failure_errors(
                    args.runner,
                    dsg_collision_env,
                    "path collision",
                    [dsg_collision_queries, dsg_collision_root],
                )
            )

            same_output_root = temp / "runner-same-output"
            same_output = same_output_root / "same.index"
            same_output_env = runner_env.copy()
            same_output_env.update(
                {
                    "OUTPUT_ROOT": str(same_output_root),
                    "DSG_INDEX_PATH": str(same_output),
                    "HNSW_INDEX_PATH": str(same_output),
                }
            )
            safety_errors.extend(
                runner_failure_errors(
                    args.runner,
                    same_output_env,
                    "path collision",
                    [same_output_root],
                )
            )

            nested_output_root = temp / "runner-nested-output"
            nested_output_dir = nested_output_root / "shared"
            nested_output_env = runner_env.copy()
            nested_output_env.update(
                {
                    "OUTPUT_ROOT": str(nested_output_root),
                    "GT_ROOT": str(nested_output_dir),
                    "ATTRS": str(nested_output_dir / "attrs.bin"),
                }
            )
            safety_errors.extend(
                runner_failure_errors(
                    args.runner,
                    nested_output_env,
                    "path collision",
                    [nested_output_root],
                )
            )

            def sentinel_environment(
                root: Path, query: Path, query_num: str = "8"
            ) -> dict[str, str]:
                attrs_path = root / "attrs.bin"
                gt_path = root / "groundtruth"
                dsg_path = root / "old.dsg"
                hnsw_path = root / "old.hnsw"
                gt_path.mkdir(parents=True)
                attrs_path.write_bytes(b"old attrs")
                (gt_path / "keep.bin").write_bytes(b"old groundtruth")
                dsg_path.write_bytes(b"old dsg")
                hnsw_path.write_bytes(b"old hnsw")
                environment = runner_env.copy()
                environment.update(
                    {
                        "OUTPUT_ROOT": str(root),
                        "SOURCE_DATA": str(points),
                        "QUERY_PATH": str(query),
                        "QUERY_NUM": query_num,
                        "ATTRS": str(attrs_path),
                        "GT_ROOT": str(gt_path),
                        "DSG_INDEX_PATH": str(dsg_path),
                        "HNSW_INDEX_PATH": str(hnsw_path),
                    }
                )
                return environment

            bad_query = temp / "bad-runner-query.bin"
            bad_query.write_bytes(struct.pack("<II", QUERY_COUNT, 2) + b"\x00")
            bad_query_root = temp / "runner-bad-query"
            bad_query_env = sentinel_environment(bad_query_root, bad_query)
            safety_errors.extend(
                runner_failure_errors(
                    args.runner,
                    bad_query_env,
                    "query vector payload",
                    [bad_query_root],
                )
            )

            too_many_root = temp / "runner-too-many-queries"
            too_many_env = sentinel_environment(too_many_root, queries, "9")
            safety_errors.extend(
                runner_failure_errors(
                    args.runner,
                    too_many_env,
                    "QUERY_NUM exceeds query vector count",
                    [too_many_root],
                )
            )

            failing_build = temp / "failing-build"
            failing_apps = failing_build / "apps"
            failing_apps.mkdir(parents=True)
            linked_apps = {
                "generate_groundtruth_multi_attr": args.generator,
                "build_static_index": args.dsg_builder,
                "query_multi_attr_primary_dsg": args.primary_dsg,
                "build_multi_attr_hnsw_index": args.hnsw_builder,
            }
            for name, target in linked_apps.items():
                os.symlink(target.resolve(), failing_apps / name)
            failing_hnsw_query = failing_apps / "query_multi_attr_postfilter_hnsw"
            failing_hnsw_query.write_text(
                "#!/usr/bin/env bash\necho 'forced HNSW query failure' >&2\nexit 97\n",
                encoding="utf-8",
            )
            failing_hnsw_query.chmod(0o755)

            downstream_failure_root = temp / "runner-downstream-failure"
            downstream_failure_env = sentinel_environment(
                downstream_failure_root, queries
            )
            downstream_failure_env["BUILD_DIR"] = str(failing_build)
            safety_errors.extend(
                runner_failure_errors(
                    args.runner,
                    downstream_failure_env,
                    "forced HNSW query failure",
                    [downstream_failure_root],
                )
            )

            mv_wrapper_dir = temp / "mv-wrapper"
            mv_wrapper_dir.mkdir()
            mv_counter = mv_wrapper_dir / "counter"
            mv_failed = mv_wrapper_dir / "failed"
            mv_wrapper = mv_wrapper_dir / "mv"
            mv_wrapper.write_text(
                """#!/usr/bin/env bash
set -euo pipefail
arguments=("$@")
argument_count="${#arguments[@]}"
source_path="${arguments[$((argument_count - 2))]}"
destination_path="${arguments[$((argument_count - 1))]}"
if [[ "$source_path" == *".runner-tmp."* &&
      "$destination_path" != *".runner-tmp."* ]]; then
  current=0
  if [[ -f "$MV_COUNTER" ]]; then
    read -r current < "$MV_COUNTER"
  fi
  current=$((current + 1))
  printf '%s\n' "$current" > "$MV_COUNTER"
  if [[ "$current" -eq "$MV_FAIL_AT" && ! -e "$MV_FAILED" ]]; then
    : > "$MV_FAILED"
    echo "forced publish mv failure" >&2
    exit 99
  fi
fi
exec "$REAL_MV" "$@"
""",
                encoding="utf-8",
            )
            mv_wrapper.chmod(0o755)
            real_mv = shutil.which("mv", path=runner_env.get("PATH"))
            assert real_mv is not None

            transaction_points = temp / "transaction-points.bin"
            transaction_rows = point_rows + [[64.0, 1.0]]
            write_vectors(transaction_points, transaction_rows)
            publish_failure_root = temp / "runner-publish-failure"
            publish_failure_env = sentinel_environment(
                publish_failure_root, queries
            )
            publish_failure_env.update(
                {
                    "SOURCE_DATA": str(transaction_points),
                    "PATH": str(mv_wrapper_dir)
                    + os.pathsep
                    + publish_failure_env["PATH"],
                    "REAL_MV": real_mv,
                    "MV_COUNTER": str(mv_counter),
                    "MV_FAILED": str(mv_failed),
                    "MV_FAIL_AT": "3",
                }
            )
            derived_sentinel = (
                publish_failure_root / "data" / "toy_N64_data.bin"
            )
            derived_sentinel.parent.mkdir()
            derived_sentinel.write_bytes(b"old derived data")
            gt_leaf = publish_failure_root / "groundtruth" / "toy" / "A3"
            gt_leaf.mkdir(parents=True)
            (gt_leaf / "old.mann").write_bytes(b"old groundtruth leaf")
            safety_errors.extend(
                runner_failure_errors(
                    args.runner,
                    publish_failure_env,
                    "forced publish mv failure",
                    [publish_failure_root],
                )
            )
            if not mv_failed.exists():
                safety_errors.append("publish mv failure was not injected")

            mv_counter.unlink(missing_ok=True)
            mv_failed.unlink(missing_ok=True)
            fresh_publish_failure_root = temp / "runner-fresh-publish-failure"
            fresh_publish_failure_env = runner_env.copy()
            fresh_publish_failure_env.update(
                {
                    "SOURCE_DATA": str(transaction_points),
                    "OUTPUT_ROOT": str(fresh_publish_failure_root),
                    "PATH": str(mv_wrapper_dir)
                    + os.pathsep
                    + fresh_publish_failure_env["PATH"],
                    "REAL_MV": real_mv,
                    "MV_COUNTER": str(mv_counter),
                    "MV_FAILED": str(mv_failed),
                    "MV_FAIL_AT": "3",
                }
            )
            fresh_persistent_directories = [
                fresh_publish_failure_root,
                fresh_publish_failure_root / "data",
                fresh_publish_failure_root / "attributes",
                fresh_publish_failure_root / "groundtruth",
                fresh_publish_failure_root / "groundtruth" / "toy",
                fresh_publish_failure_root / "indexes",
            ]
            safety_errors.extend(
                runner_failure_errors(
                    args.runner,
                    fresh_publish_failure_env,
                    "forced publish mv failure",
                    fresh_persistent_directories,
                )
            )
            if not mv_failed.exists():
                safety_errors.append("fresh publish mv failure was not injected")

            signal_mv_wrapper_dir = temp / "signal-mv-wrapper"
            signal_mv_wrapper_dir.mkdir()
            signal_mv_wrapper = signal_mv_wrapper_dir / "mv"
            signal_mv_wrapper.write_text(
                """#!/usr/bin/env bash
set -euo pipefail
arguments=("$@")
argument_count="${#arguments[@]}"
source_path="${arguments[$((argument_count - 2))]}"
destination_path="${arguments[$((argument_count - 1))]}"
if [[ "$source_path" == *".runner-tmp."* &&
      "$destination_path" == "$MV_SIGNAL_DESTINATION" &&
      ! -e "$MV_SIGNAL_SENT" ]]; then
  "$REAL_MV" "$@"
  : > "$MV_SIGNAL_SENT"
  kill -HUP "$PPID"
  exit 0
fi
exec "$REAL_MV" "$@"
""",
                encoding="utf-8",
            )
            signal_mv_wrapper.chmod(0o755)
            signal_protected_paths = [
                points,
                queries,
                args.runner,
                args.runner.parent / "generate_synthetic_attrs.py",
                args.generator,
                args.dsg_builder,
                args.primary_dsg,
                args.hnsw_builder,
                args.hnsw_query,
            ]
            signal_protected_before = {
                path: snapshot_path(path) for path in signal_protected_paths
            }
            for target_type in ("file", "directory"):
                for target_state in ("fresh", "existing"):
                    case_name = f"{target_type}-{target_state}"
                    signal_publish_root = temp / f"runner-publish-signal-{case_name}"
                    signal_attrs = signal_publish_root / "attrs.bin"
                    signal_gt_root = signal_publish_root / "groundtruth"
                    signal_dsg = signal_publish_root / "index.dsg"
                    signal_hnsw = signal_publish_root / "index.hnsw"
                    if target_type == "file":
                        signal_target = signal_attrs
                        existing_sentinel = b"existing attribute sentinel"
                    else:
                        signal_target = signal_gt_root / "toy" / "A3"
                        existing_sentinel = b"existing groundtruth sentinel"
                    if target_state == "existing":
                        if target_type == "file":
                            signal_target.parent.mkdir(parents=True)
                            signal_target.write_bytes(existing_sentinel)
                        else:
                            signal_target.mkdir(parents=True)
                            (signal_target / "sentinel.bin").write_bytes(
                                existing_sentinel
                            )
                    before_signal_root = snapshot_path(signal_publish_root)
                    signal_sent = signal_mv_wrapper_dir / f"sent-{case_name}"
                    signal_publish_env = runner_env.copy()
                    signal_publish_env.update(
                        {
                            "OUTPUT_ROOT": str(signal_publish_root),
                            "ATTRS": str(signal_attrs),
                            "GT_ROOT": str(signal_gt_root),
                            "DSG_INDEX_PATH": str(signal_dsg),
                            "HNSW_INDEX_PATH": str(signal_hnsw),
                            "PATH": str(signal_mv_wrapper_dir)
                            + os.pathsep
                            + signal_publish_env["PATH"],
                            "REAL_MV": real_mv,
                            "MV_SIGNAL_DESTINATION": str(signal_target),
                            "MV_SIGNAL_SENT": str(signal_sent),
                        }
                    )
                    signal_publish_result = subprocess.run(
                        ["bash", str(args.runner)],
                        env=signal_publish_env,
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    signal_publish_output = (
                        signal_publish_result.stdout + signal_publish_result.stderr
                    )
                    if signal_publish_result.returncode != 130:
                        safety_errors.append(
                            f"publish-signal {case_name} returned "
                            f"{signal_publish_result.returncode}, expected 130:\n"
                            + signal_publish_output
                        )
                    if not signal_sent.exists():
                        safety_errors.append(
                            f"publish-signal {case_name} did not inject HUP"
                        )
                    if snapshot_path(signal_publish_root) != before_signal_root:
                        safety_errors.append(
                            f"publish-signal {case_name} did not restore its final tree"
                        )
            for path, expected_state in signal_protected_before.items():
                if snapshot_path(path) != expected_state:
                    safety_errors.append(
                        f"publish-signal cases changed protected input {path}"
                    )

            mkdir_wrapper_dir = temp / "mkdir-wrapper"
            mkdir_wrapper_dir.mkdir()
            mkdir_signal_sent = mkdir_wrapper_dir / "signal-sent"
            mkdir_wrapper = mkdir_wrapper_dir / "mkdir"
            mkdir_wrapper.write_text(
                """#!/usr/bin/env bash
set -euo pipefail
/bin/mkdir "$@"
if [[ ! -e "$MKDIR_SIGNAL_SENT" ]]; then
  : > "$MKDIR_SIGNAL_SENT"
  kill -HUP "$PPID"
fi
exit 0
""",
                encoding="utf-8",
            )
            mkdir_wrapper.chmod(0o755)
            signal_failure_root = temp / "runner-signal-failure"
            signal_failure_env = runner_env.copy()
            signal_failure_env.update(
                {
                    "OUTPUT_ROOT": str(signal_failure_root),
                    "PATH": str(mkdir_wrapper_dir)
                    + os.pathsep
                    + signal_failure_env["PATH"],
                    "MKDIR_SIGNAL_SENT": str(mkdir_signal_sent),
                }
            )
            signal_failure_result = subprocess.run(
                ["bash", str(args.runner)],
                env=signal_failure_env,
                capture_output=True,
                text=True,
                check=False,
            )
            signal_failure_output = (
                signal_failure_result.stdout + signal_failure_result.stderr
            )
            if signal_failure_result.returncode != 130:
                safety_errors.append(
                    "signal-injected runner returned "
                    f"{signal_failure_result.returncode}, expected 130:\n"
                    + signal_failure_output
                )
            if not mkdir_signal_sent.exists():
                safety_errors.append("mkdir wrapper did not inject HUP")
            signal_persistent_directories = [
                signal_failure_root,
                signal_failure_root / "attributes",
                signal_failure_root / "groundtruth",
                signal_failure_root / "groundtruth" / "toy",
                signal_failure_root / "indexes",
            ]
            for path in signal_persistent_directories:
                if path.exists():
                    safety_errors.append(
                        f"runner left signal-created directory behind: {path}"
                    )
            leaked_transaction_paths = sorted(
                str(path)
                for path in temp.rglob("*")
                if ".runner-tmp." in path.name
                or ".runner-backup." in path.name
            )
            if leaked_transaction_paths:
                safety_errors.append(
                    "runner left staging or backup paths after fresh rollback: "
                    + repr(leaked_transaction_paths)
                )

            protected_script_root = temp / "protected-script-root"
            protected_multi_attr = (
                protected_script_root / "scripts" / "multi_attr"
            )
            protected_multi_attr.mkdir(parents=True)
            protected_runner = protected_multi_attr / "run_phase2_toy.sh"
            protected_generator = (
                protected_multi_attr / "generate_synthetic_attrs.py"
            )
            shutil.copy2(args.runner, protected_runner)
            shutil.copy2(
                args.runner.parent / "generate_synthetic_attrs.py",
                protected_generator,
            )
            generator_collision_root = temp / "runner-generator-collision"
            generator_collision_env = runner_env.copy()
            generator_collision_env.update(
                {
                    "OUTPUT_ROOT": str(generator_collision_root),
                    "ATTRS": str(protected_generator),
                }
            )
            safety_errors.extend(
                runner_failure_errors(
                    protected_runner,
                    generator_collision_env,
                    "protected input collision",
                    [protected_generator, generator_collision_root],
                )
            )

            protected_build = temp / "protected-build"
            protected_apps = protected_build / "apps"
            protected_apps.mkdir(parents=True)
            protected_app_sources = {
                "generate_groundtruth_multi_attr": args.generator,
                "build_static_index": args.dsg_builder,
                "query_multi_attr_primary_dsg": args.primary_dsg,
                "build_multi_attr_hnsw_index": args.hnsw_builder,
                "query_multi_attr_postfilter_hnsw": args.hnsw_query,
            }
            for name, source in protected_app_sources.items():
                shutil.copy2(source, protected_apps / name)
            protected_hnsw_query = (
                protected_apps / "query_multi_attr_postfilter_hnsw"
            )
            executable_collision_root = temp / "runner-executable-collision"
            executable_collision_env = runner_env.copy()
            executable_collision_env.update(
                {
                    "BUILD_DIR": str(protected_build),
                    "OUTPUT_ROOT": str(executable_collision_root),
                    "HNSW_INDEX_PATH": str(protected_hnsw_query),
                }
            )
            safety_errors.extend(
                runner_failure_errors(
                    args.runner,
                    executable_collision_env,
                    "protected input collision",
                    [protected_hnsw_query, executable_collision_root],
                )
            )

            assert not safety_errors, "\n".join(safety_errors)


if __name__ == "__main__":
    main()
