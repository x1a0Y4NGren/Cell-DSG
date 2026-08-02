#!/usr/bin/env python3

import argparse
import hashlib
import math
import os
import re
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path


N = 64
ATTR_DIM = 3
QUERY_COUNT = 8
QUERY_K = 3
RATIOS = ("1.0000", "2.0000", "4.0000", "8.0000", "16.0000", "32.0000", "64.0000")

BUILD = re.compile(
    r"^\[DynamicCellDSG\]\[Build\] "
    r"BuildTimeMs=([0-9.]+) IndexSizeBytes=(\d+) "
    r"InitialSize=(\d+) RemainingSize=(\d+) TotalCells=(\d+) "
    r"NonEmptyCells=(\d+) DsgCells=(\d+) BruteCells=(\d+) "
    r"AvgCellSize=([0-9.]+) MinCellSize=(\d+) MaxCellSize=(\d+)$"
)
INSERT = re.compile(
    r"^\[DynamicCellDSG\]\[Insert\] "
    r"InsertTimeMs=([0-9.]+) InsertQPS=([0-9.]+) "
    r"InsertedCount=(\d+) BruteToDsgTransitionCount=(\d+)$"
)
QUERY = re.compile(
    r"^\[DynamicCellDSG\]\[Query\] RangeRatio=([0-9.]+) "
    r"QueryRecall=([0-9.]+) QueryQPS=([0-9.]+) "
    r"QueryLatencyMs=([0-9.]+) IndexSizeBytes=(\d+) "
    r"AvgTouchedCells=([0-9.]+) AvgCandidateCount=([0-9.]+) "
    r"AvgReturnedAfterFilter=([0-9.]+) IncompleteQueryCount=(\d+)$"
)


def run(
    command: list[str], env: dict[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command, capture_output=True, text=True, check=False, env=env
    )


def require_success(
    command: list[str], env: dict[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    result = run(command, env)
    assert result.returncode == 0, result.stdout + result.stderr
    return result


def require_failure(
    command: list[str], expected: str, env: dict[str, str] | None = None
) -> None:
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


def write_vectors(path: Path, rows: list[list[float]]) -> None:
    values = [value for row in rows for value in row]
    with path.open("wb") as output:
        output.write(struct.pack("<II", len(rows), len(rows[0])))
        output.write(struct.pack(f"<{len(values)}f", *values))


def write_attrs(path: Path, rows: list[list[int]]) -> None:
    values = [value for row in rows for value in row]
    with path.open("wb") as output:
        output.write(struct.pack("<IIQI", 0x41545452, 1, len(rows), len(rows[0])))
        output.write(struct.pack(f"<{len(values)}i", *values))


def read_remaining(path: Path) -> list[int]:
    payload = path.read_bytes()
    magic, version, count = struct.unpack_from("<IIQ", payload)
    assert (magic, version, len(payload)) == (0x4C424753, 1, 16 + count * 4)
    return list(struct.unpack_from(f"<{count}I", payload, 16))


def write_remaining(path: Path, labels: list[int]) -> None:
    with path.open("wb") as output:
        output.write(struct.pack("<IIQ", 0x4C424753, 1, len(labels)))
        output.write(struct.pack(f"<{len(labels)}I", *labels))


def workload_name(ratio: float, kind: str) -> str:
    return f"range_{round(ratio * 100):02d}pct_top3_q8_N64_A3_{kind}.bin"


def write_workloads(
    root: Path,
    points: list[list[float]],
    queries: list[list[float]],
    attrs: list[list[int]],
    singleton_labels: list[int] | None = None,
) -> None:
    directory = root / "toy3" / "A3"
    directory.mkdir(parents=True)
    query_labels = [points.index(query) for query in queries]
    if singleton_labels is not None:
        assert len(singleton_labels) == len(queries)
        query_labels = singleton_labels
    full_bounds = [(0, N - 1), (0, 7), (0, 15)]
    range_rows = [
        [(attrs[label][dim], attrs[label][dim]) for dim in range(ATTR_DIM)]
        if singleton_labels is not None
        else full_bounds
        for label in query_labels
    ]
    if singleton_labels is not None:
        neighbors = [
            value
            for label in singleton_labels
            for value in (label, (label + 1) % N, (label + 2) % N)
        ]
    else:
        neighbors = []
        for query in queries:
            ranked = sorted(
                range(N),
                key=lambda label: (
                    sum((points[label][dim] - query[dim]) ** 2 for dim in range(len(query))),
                    label,
                ),
            )
            neighbors.extend(ranked[:QUERY_K])
    for ratio in (0.01, 0.02, 0.04, 0.08, 0.16, 0.32, 0.64):
        with (directory / workload_name(ratio, "ranges")).open("wb") as output:
            output.write(struct.pack("<IIII", 0x4D415247, 1, QUERY_COUNT, ATTR_DIM))
            values = [value for bounds in range_rows for bound in bounds for value in bound]
            output.write(struct.pack(f"<{len(values)}i", *values))
        with (directory / workload_name(ratio, "neighbors")).open("wb") as output:
            output.write(struct.pack("<IIII", 0x4D414E4E, 1, QUERY_COUNT, QUERY_K))
            output.write(struct.pack(f"<{len(neighbors)}i", *neighbors))


def directory_snapshot(directory: Path) -> tuple[tuple[str, str], ...]:
    return tuple(
        sorted(
            (str(path.relative_to(directory)), hashlib.sha256(path.read_bytes()).hexdigest())
            for path in directory.rglob("*")
            if path.is_file()
        )
    )


def directory_size(directory: Path) -> int:
    return sum(path.stat().st_size for path in directory.rglob("*") if path.is_file())


def validate_build(output: str, index_size: int) -> None:
    lines = [line for line in output.splitlines() if line.strip()]
    assert len(lines) == 1, output
    match = BUILD.fullmatch(lines[0])
    assert match is not None, lines[0]
    (
        build_ms, reported_size, initial_size, remaining_size, total_cells,
        non_empty, dsg_cells, brute_cells, average, minimum, maximum,
    ) = match.groups()
    assert math.isfinite(float(build_ms)) and float(build_ms) >= 0.0
    assert int(reported_size) == index_size and index_size > 0
    assert (int(initial_size), int(remaining_size)) == (32, 32)
    assert 0 < int(total_cells) <= 2 ** ATTR_DIM
    assert 0 < int(non_empty) <= 32
    assert int(dsg_cells) + int(brute_cells) == int(non_empty)
    assert math.isfinite(float(average)) and float(average) > 0.0
    assert 1 <= int(minimum) <= int(maximum) <= 32


def validate_insert_and_query(output: str, index_size: int) -> None:
    lines = [line for line in output.splitlines() if line.strip()]
    assert len(lines) == 8, output
    insertion = INSERT.fullmatch(lines[0])
    assert insertion is not None, lines[0]
    insert_ms, insert_qps, count, transitions = insertion.groups()
    assert math.isfinite(float(insert_ms)) and float(insert_ms) >= 0.0
    assert math.isfinite(float(insert_qps)) and float(insert_qps) >= 0.0
    assert int(count) == 32
    assert 0 <= int(transitions) <= 32

    observed = []
    for line in lines[1:]:
        match = QUERY.fullmatch(line)
        assert match is not None, line
        (
            ratio, recall, qps, latency, reported_size, touched,
            candidates, returned, incomplete,
        ) = match.groups()
        observed.append(ratio)
        for value in (recall, qps, latency, touched, candidates, returned):
            assert math.isfinite(float(value)) and float(value) >= 0.0
        assert 0.0 <= float(recall) <= 1.0
        assert float(recall) > 0.0, line
        assert int(reported_size) == index_size
        assert float(touched) > 0.0
        assert float(candidates) > 0.0
        assert 0.0 < float(returned) <= QUERY_K
        assert 0 <= int(incomplete) <= QUERY_COUNT
    assert observed == list(RATIOS)


def validate_singleton_insert_and_query(output: str, index_size: int) -> None:
    lines = [line for line in output.splitlines() if line.strip()]
    assert len(lines) == 8, output
    assert INSERT.fullmatch(lines[0]) is not None, lines[0]
    observed = []
    for line in lines[1:]:
        match = QUERY.fullmatch(line)
        assert match is not None, line
        (
            ratio, recall, _qps, _latency, reported_size, touched,
            _candidates, returned, incomplete,
        ) = match.groups()
        observed.append(ratio)
        assert float(recall) > 0.0, line
        assert int(reported_size) == index_size
        assert float(touched) > 0.0
        assert float(returned) == 1.0, line
        assert int(incomplete) == QUERY_COUNT, line
    assert observed == list(RATIOS)


def main() -> None:
    cell_dsg_source = (
        Path(__file__).resolve().parents[2] / "src" / "multi_attr" / "cell_dsg.cc"
    ).read_text(encoding="utf-8")
    assert "inserted_bitmap" not in cell_dsg_source, (
        "dynamic Cell-DSG search must not auxiliary-scan inserted labels"
    )

    parser = argparse.ArgumentParser()
    parser.add_argument("--builder", type=Path, required=True)
    parser.add_argument("--static-builder", type=Path)
    parser.add_argument("--query", type=Path, required=True)
    parser.add_argument(
        "--runner",
        type=Path,
        default=Path(__file__).resolve().parents[2]
        / "scripts"
        / "multi_attr"
        / "run_phase4_dynamic_cell_dsg_toy.sh",
    )
    parser.add_argument("--generator", type=Path)
    parser.add_argument(
        "--attribute-generator",
        type=Path,
        default=Path(__file__).resolve().parents[2]
        / "scripts"
        / "multi_attr"
        / "generate_synthetic_attrs.py",
    )
    args = parser.parse_args()
    if args.static_builder is None:
        args.static_builder = args.builder.parent / "build_cell_dsg_index"
    if args.generator is None:
        args.generator = args.builder.parent / "generate_groundtruth_multi_attr"

    with tempfile.TemporaryDirectory() as temp_dir:
        temp = Path(temp_dir)
        points_path = temp / "points.bin"
        queries_path = temp / "queries.bin"
        attrs_path = temp / "attrs.bin"
        groundtruth_root = temp / "groundtruth"
        singleton_groundtruth_root = temp / "singleton-groundtruth"
        index_dir = temp / "partial-index"
        remaining_path = temp / "remaining.bin"

        points = [
            [float(label), float(label % 11), float((label * 7) % 13)]
            for label in range(N)
        ]
        queries = [points[label].copy() for label in (0, 5, 11, 19, 27, 36, 47, 58)]
        attrs = [[label, label % 8, (label * 3) % 16] for label in range(N)]
        write_vectors(points_path, points)
        write_vectors(queries_path, queries)
        write_attrs(attrs_path, attrs)
        write_workloads(groundtruth_root, points, queries, attrs)

        builder = [
            str(args.builder), "-dataset", "toy3", "-N", "64",
            "-dataset_path", str(points_path), "-query_path", str(queries_path),
            "-attrs_path", str(attrs_path), "-attr_dim", "3",
            "-segments_per_attr", "2", "-index_dir", str(index_dir),
            "-remaining_labels_path", str(remaining_path), "-initial_ratio", "0.5",
            "-k", "8", "-ef_construction", "32", "-ef_max", "64",
            "-alpha", "1.2", "-min_cell_size", "8", "-seed", "2025",
        ]
        built = require_success(builder)
        size = directory_size(index_dir)
        validate_build(built.stdout, size)
        assert remaining_path.is_file()
        remaining_labels = read_remaining(remaining_path)
        initial_labels = sorted(set(range(N)) - set(remaining_labels))

        default_index_dir = temp / "default-seed-partial-index"
        default_remaining_path = temp / "default-seed-remaining.bin"
        default_builder = remove_arg(builder, "-seed")
        default_builder = replace_arg(
            default_builder, "-index_dir", str(default_index_dir)
        )
        default_builder = replace_arg(
            default_builder,
            "-remaining_labels_path",
            str(default_remaining_path),
        )
        default_built = require_success(default_builder)
        validate_build(default_built.stdout, directory_size(default_index_dir))
        assert read_remaining(default_remaining_path) == remaining_labels

        omitted_query_index_dir = temp / "omitted-query-partial-index"
        omitted_query_remaining_path = temp / "omitted-query-remaining.bin"
        omitted_query_builder = remove_arg(builder, "-query_path")
        omitted_query_builder = replace_arg(
            omitted_query_builder, "-index_dir", str(omitted_query_index_dir)
        )
        omitted_query_builder = replace_arg(
            omitted_query_builder,
            "-remaining_labels_path",
            str(omitted_query_remaining_path),
        )
        omitted_query_built = require_success(omitted_query_builder)
        validate_build(
            omitted_query_built.stdout, directory_size(omitted_query_index_dir)
        )
        assert read_remaining(omitted_query_remaining_path) == remaining_labels

        ignored_query_index_dir = temp / "ignored-query-partial-index"
        ignored_query_remaining_path = temp / "ignored-query-remaining.bin"
        ignored_query_builder = replace_arg(
            builder, "-query_path", str(temp / "missing-optional-query.bin")
        )
        ignored_query_builder = replace_arg(
            ignored_query_builder, "-index_dir", str(ignored_query_index_dir)
        )
        ignored_query_builder = replace_arg(
            ignored_query_builder,
            "-remaining_labels_path",
            str(ignored_query_remaining_path),
        )
        ignored_query_built = require_success(ignored_query_builder)
        validate_build(
            ignored_query_built.stdout, directory_size(ignored_query_index_dir)
        )
        assert read_remaining(ignored_query_remaining_path) == remaining_labels

        write_workloads(
            singleton_groundtruth_root,
            points,
            queries,
            attrs,
            singleton_labels=[points.index(query) for query in queries],
        )

        query = [
            str(args.query), "-dataset", "toy3", "-N", "64",
            "-dataset_path", str(points_path), "-query_path", str(queries_path),
            "-attrs_path", str(attrs_path), "-attr_dim", "3",
            "-segments_per_attr", "2", "-index_dir", str(index_dir),
            "-remaining_labels_path", str(remaining_path),
            "-groundtruth_root", str(groundtruth_root), "-query_num", "8",
            "-query_k", "3", "-search_ef", "32", "-candidate_pool_size", "16",
        ]
        before = directory_snapshot(index_dir)
        evaluated = require_success(query)
        validate_insert_and_query(evaluated.stdout, size)
        assert directory_snapshot(index_dir) == before

        brute_index_dir = temp / "brute-partial-index"
        brute_remaining_path = temp / "brute-remaining.bin"
        brute_builder = replace_arg(builder, "-index_dir", str(brute_index_dir))
        brute_builder = replace_arg(
            brute_builder, "-remaining_labels_path", str(brute_remaining_path)
        )
        brute_builder = replace_arg(brute_builder, "-min_cell_size", "64")
        brute_built = require_success(brute_builder)
        brute_size = directory_size(brute_index_dir)
        validate_build(brute_built.stdout, brute_size)

        singleton_query = replace_arg(query, "-index_dir", str(brute_index_dir))
        singleton_query = replace_arg(
            singleton_query, "-remaining_labels_path", str(brute_remaining_path)
        )
        singleton_query = replace_arg(
            singleton_query, "-groundtruth_root", str(singleton_groundtruth_root)
        )
        brute_before = directory_snapshot(brute_index_dir)
        singleton_evaluated = require_success(singleton_query)
        validate_singleton_insert_and_query(singleton_evaluated.stdout, brute_size)
        assert directory_snapshot(brute_index_dir) == brute_before
        assert directory_snapshot(index_dir) == before

        require_failure(builder + ["-initial_size", "32"], "mutually exclusive")
        require_failure(replace_arg(builder, "-initial_ratio", "0"), "initial subset")
        require_failure(replace_arg(builder, "-initial_ratio", "1"), "initial subset")
        size_builder = remove_arg(builder, "-initial_ratio") + ["-initial_size", "0"]
        require_failure(size_builder, "initial subset")
        require_failure(replace_arg(size_builder, "-initial_size", "64"), "initial subset")
        require_failure(builder + ["-N", "64"], "duplicate flag")
        require_failure(builder + ["-bogus", "1"], "unknown flag")
        require_failure(remove_arg(builder, "-remaining_labels_path"), "missing required flag")
        require_failure(replace_arg(builder, "-index_dir", str(points_path)), "overlap")
        require_failure(replace_arg(builder, "-remaining_labels_path", str(index_dir / "remaining.bin")), "overlap")
        if os.name == "nt":
            case_root = temp / "CaseOverlapRoot"
            case_root.mkdir()
            case_builder = replace_arg(
                builder, "-index_dir", str(case_root / "FutureIndex")
            )
            case_builder = replace_arg(
                case_builder,
                "-remaining_labels_path",
                str(case_root / "futureindex" / "remaining.bin"),
            )
            require_failure(case_builder, "overlap")

        tiny_alpha = replace_arg(builder, "-alpha", "1e-46")
        tiny_alpha = replace_arg(
            tiny_alpha, "-dataset_path", str(temp / "missing-points.bin")
        )
        require_failure(tiny_alpha, "must be finite and positive")

        attr_mismatch = temp / "attrs-mismatch.bin"
        write_attrs(attr_mismatch, attrs[:-1])
        require_failure(replace_arg(builder, "-attrs_path", str(attr_mismatch)), "attribute count")

        require_failure(query + ["-N", "64"], "duplicate flag")
        require_failure(query + ["-bogus", "1"], "unknown flag")
        require_failure(remove_arg(query, "-remaining_labels_path"), "missing required flag")
        require_failure(replace_arg(query, "-candidate_pool_size", "2"), "candidate_pool_size")
        require_failure(replace_arg(query, "-segments_per_attr", "4"), "segments_per_attr")

        empty_remaining = temp / "empty-remaining.bin"
        write_remaining(empty_remaining, [])
        require_failure(
            replace_arg(query, "-remaining_labels_path", str(empty_remaining)),
            "non-empty remaining",
        )

        full_index_dir = temp / "full-index"
        full_builder = [
            str(args.static_builder), "-dataset", "toy3", "-N", "64",
            "-dataset_path", str(points_path), "-query_path", str(queries_path),
            "-attrs_path", str(attrs_path), "-attr_dim", "3",
            "-segments_per_attr", "2", "-index_dir", str(full_index_dir),
            "-k", "8", "-ef_construction", "32", "-ef_max", "64",
            "-alpha", "1.2", "-min_cell_size", "8", "-seed", "2025",
        ]
        require_success(full_builder)
        full_query = replace_arg(query, "-index_dir", str(full_index_dir))
        full_query = replace_arg(
            full_query, "-remaining_labels_path", str(empty_remaining)
        )
        require_failure(full_query, "strict partial index")

        changed_attrs = [row.copy() for row in attrs]
        changed_attrs[0][1] += 1000
        fingerprint_mismatch = temp / "attrs-fingerprint-mismatch.bin"
        write_attrs(fingerprint_mismatch, changed_attrs)
        require_failure(replace_arg(query, "-attrs_path", str(fingerprint_mismatch)), "fingerprint")

        corrupt_remaining = temp / "corrupt-remaining.bin"
        corrupt_remaining.write_bytes(b"not-remaining-labels")
        require_failure(replace_arg(query, "-remaining_labels_path", str(corrupt_remaining)), "remaining labels")

        truncated_header = temp / "truncated-header-remaining.bin"
        truncated_header.write_bytes(struct.pack("<II", 0x4C424753, 1))
        require_failure(
            replace_arg(query, "-remaining_labels_path", str(truncated_header)),
            "truncated remaining labels header",
        )

        truncated_payload = temp / "truncated-payload-remaining.bin"
        truncated_payload.write_bytes(remaining_path.read_bytes()[:-4])
        require_failure(
            replace_arg(query, "-remaining_labels_path", str(truncated_payload)),
            "truncated remaining labels payload",
        )

        overlap_remaining = temp / "overlap-remaining.bin"
        write_remaining(overlap_remaining, [initial_labels[0], *remaining_labels[1:]])
        require_failure(replace_arg(query, "-remaining_labels_path", str(overlap_remaining)), "already indexed")

        omitted_remaining = temp / "omitted-remaining.bin"
        write_remaining(omitted_remaining, remaining_labels[:-1])
        require_failure(replace_arg(query, "-remaining_labels_path", str(omitted_remaining)), "cover")

        runner_root = temp / "phase4-runner"
        runner_env = os.environ.copy()
        runner_env.update({
            "BUILD_DIR": str(args.builder.parent.parent),
            "GROUNDTRUTH_GENERATOR": str(args.generator),
            "ATTR_GENERATOR": str(args.attribute_generator),
            "OUTPUT_ROOT": str(runner_root),
            "SOURCE_DATA": str(points_path),
            "QUERY_PATH": str(queries_path),
            "INITIAL_RATIO": "0.5",
            "SEGMENTS_PER_ATTR": "2",
            "MIN_CELL_SIZE": "8",
        })
        result = require_success(["bash", str(args.runner)], env=runner_env)
        lines = [line for line in result.stdout.splitlines() if line.strip()]
        assert len(lines) == 9, result.stdout
        assert sum(BUILD.fullmatch(line) is not None for line in lines) == 1
        assert sum(INSERT.fullmatch(line) is not None for line in lines) == 1
        assert sum(QUERY.fullmatch(line) is not None for line in lines) == 7
        assert runner_root.is_symlink()
        runner_pointer = os.readlink(runner_root)
        assert not os.path.isabs(runner_pointer)
        assert runner_pointer.startswith(runner_root.name + ".runner-generation.")
        assert (runner_root / "index" / "meta.bin").is_file()
        runner_workload = runner_root / "groundtruth" / "toy" / "A3"
        assert (runner_workload / workload_name(0.01, "ranges")).is_file()
        assert (runner_workload / workload_name(0.01, "neighbors")).is_file()

        source_before = points_path.read_bytes()
        query_before = queries_path.read_bytes()
        published_before = directory_snapshot(runner_root)

        require_failure(
            ["bash", str(args.runner)], "already exists", runner_env
        )
        assert points_path.read_bytes() == source_before
        assert queries_path.read_bytes() == query_before
        assert directory_snapshot(runner_root) == published_before

        dangling_output = temp / "phase4-dangling-output"
        dangling_target = temp / "phase4-dangling-target"
        dangling_output.symlink_to(dangling_target, target_is_directory=True)
        dangling_text = os.readlink(dangling_output)
        dangling_env = runner_env.copy()
        dangling_env["OUTPUT_ROOT"] = str(dangling_output)
        require_failure(
            ["bash", str(args.runner)], "already exists", dangling_env
        )
        assert os.path.lexists(dangling_output)
        assert dangling_output.is_symlink()
        assert os.readlink(dangling_output) == dangling_text
        assert not os.path.lexists(dangling_target)

        invalid_ratio_env = runner_env.copy()
        invalid_ratio_env["INITIAL_RATIO"] = "0"
        require_failure(
            ["bash", str(args.runner)], "INITIAL_RATIO", invalid_ratio_env
        )
        assert points_path.read_bytes() == source_before
        assert queries_path.read_bytes() == query_before
        assert directory_snapshot(runner_root) == published_before

        staged_failure_env = runner_env.copy()
        staged_failure_root = temp / "phase4-staged-failure"
        staged_failure_env["OUTPUT_ROOT"] = str(staged_failure_root)
        staged_failure_env["INITIAL_RATIO"] = "1e-300"
        require_failure(
            ["bash", str(args.runner)], "initial subset", staged_failure_env
        )
        assert points_path.read_bytes() == source_before
        assert queries_path.read_bytes() == query_before
        assert not os.path.lexists(staged_failure_root)
        assert directory_snapshot(runner_root) == published_before

        collision_env = runner_env.copy()
        collision_env["OUTPUT_ROOT"] = str(points_path)
        require_failure(["bash", str(args.runner)], "collision", collision_env)
        assert points_path.read_bytes() == source_before
        assert queries_path.read_bytes() == query_before
        assert directory_snapshot(runner_root) == published_before

        for protected_root in (
            args.builder.parent.parent / "phase4-protected-build-descendant",
            args.runner.parent / "phase4-protected-runner-descendant",
            args.attribute_generator.parent / "phase4-protected-generator-descendant",
        ):
            protected_env = runner_env.copy()
            protected_env["OUTPUT_ROOT"] = str(protected_root)
            require_failure(
                ["bash", str(args.runner)], "protected path", protected_env
            )
            assert directory_snapshot(runner_root) == published_before

        scripts_root = args.runner.parent.parent
        case_variant_scripts = scripts_root.parent / scripts_root.name.swapcase()
        try:
            case_variant_is_same = os.path.samefile(
                case_variant_scripts, scripts_root
            )
        except FileNotFoundError:
            case_variant_is_same = False
        if case_variant_is_same:
            case_variant_env = runner_env.copy()
            case_variant_env["OUTPUT_ROOT"] = str(
                case_variant_scripts / "phase4-case-variant-output"
            )
            case_variant_env["INITIAL_RATIO"] = "1e-300"
            require_failure(
                ["bash", str(args.runner)], "protected path", case_variant_env
            )
            assert not Path(case_variant_env["OUTPUT_ROOT"]).exists()
            assert directory_snapshot(runner_root) == published_before

        missing_executables_env = runner_env.copy()
        missing_executables_env["BUILD_DIR"] = str(temp / "missing-build")
        missing_executables_env["OUTPUT_ROOT"] = str(
            temp / "phase4-missing-executable-output"
        )
        require_failure(
            ["bash", str(args.runner)],
            "required executable",
            missing_executables_env,
        )
        assert points_path.read_bytes() == source_before
        assert queries_path.read_bytes() == query_before
        assert not os.path.lexists(missing_executables_env["OUTPUT_ROOT"])
        assert directory_snapshot(runner_root) == published_before

        hook_dir = temp / "phase4-publication-hooks"
        hook_dir.mkdir()
        after_output_preflight_hook = hook_dir / "after-output-preflight"
        after_output_preflight_hook.write_text(
            """#!/usr/bin/env bash
set -euo pipefail
target="$1.dangling-target"
ln -s -- "$target" "$1"
""",
            encoding="utf-8",
        )
        after_output_preflight_hook.chmod(0o755)
        before_publish_hook = hook_dir / "before-publish"
        before_publish_hook.write_text(
            """#!/usr/bin/env bash
set -euo pipefail
case "${PHASE4_PUBLISH_HOOK_MODE:-}" in
  fail)
    echo "injected publication failure" >&2
    exit 91
    ;;
  concurrent)
    mkdir -- "$1"
    printf 'concurrent sentinel\n' > "$1/sentinel.txt"
    ;;
  replace-stage)
    shopt -s nullglob
    generations=("$1".runner-generation.*)
    if ((${#generations[@]} != 1)); then
      echo "expected exactly one staging generation" >&2
      exit 97
    fi
    rm -rf -- "${generations[0]}"
    mkdir -- "${generations[0]}"
    printf 'replacement stage sentinel\n' > "${generations[0]}/sentinel.txt"
    echo "injected stage path replacement" >&2
    exit 92
    ;;
  *)
    echo "unknown before-publish hook mode" >&2
    exit 94
    ;;
esac
""",
            encoding="utf-8",
        )
        before_publish_hook.chmod(0o755)
        after_publish_hook = hook_dir / "after-publish"
        after_publish_hook.write_text(
            """#!/usr/bin/env bash
set -euo pipefail
case "${PHASE4_PUBLISH_HOOK_MODE:-}" in
  replace-dir)
    unlink -- "$1"
    mkdir -- "$1"
    printf 'replacement sentinel\n' > "$1/sentinel.txt"
    kill -TERM "$PPID"
    sleep 0.05
    ;;
  *)
    echo "unknown after-publish hook mode" >&2
    exit 95
    ;;
esac
""",
            encoding="utf-8",
        )
        after_publish_hook.chmod(0o755)
        before_commit_hook = hook_dir / "before-commit"
        before_commit_hook.write_text(
            """#!/usr/bin/env bash
set -euo pipefail
case "${PHASE4_PUBLISH_HOOK_MODE:-}" in
  INT|TERM)
    kill "-${PHASE4_PUBLISH_HOOK_MODE}" "$PPID"
    sleep 0.05
    ;;
  *)
    echo "unknown before-commit hook mode" >&2
    exit 96
    ;;
esac
""",
            encoding="utf-8",
        )
        before_commit_hook.chmod(0o755)

        dangling_race_root = temp / "phase4-publish-dangling-race"
        dangling_race_target = Path(str(dangling_race_root) + ".dangling-target")
        dangling_race_env = runner_env.copy()
        dangling_race_env["OUTPUT_ROOT"] = str(dangling_race_root)
        dangling_race_env["PHASE4_RUNNER_TEST_AFTER_OUTPUT_PREFLIGHT_HOOK"] = str(
            after_output_preflight_hook
        )
        require_failure(
            ["bash", str(args.runner)], "appeared concurrently", dangling_race_env
        )
        assert os.path.lexists(dangling_race_root)
        assert dangling_race_root.is_symlink()
        assert os.readlink(dangling_race_root) == str(dangling_race_target)
        assert not os.path.lexists(dangling_race_target)
        assert not list(
            temp.glob("phase4-publish-dangling-race*.runner-generation.*")
        )
        assert directory_snapshot(runner_root) == published_before
        dangling_race_root.unlink()

        for mode in ("fail", "INT", "TERM"):
            boundary_root = temp / f"phase4-publish-{mode.lower()}"
            boundary_env = runner_env.copy()
            boundary_env["OUTPUT_ROOT"] = str(boundary_root)
            boundary_env["PHASE4_PUBLISH_HOOK_MODE"] = mode
            hook_name = (
                "PHASE4_RUNNER_TEST_BEFORE_PUBLISH_HOOK"
                if mode == "fail"
                else "PHASE4_RUNNER_TEST_BEFORE_COMMIT_HOOK"
            )
            boundary_env[hook_name] = str(
                before_publish_hook if mode == "fail" else before_commit_hook
            )
            expected = "injected publication failure" if mode == "fail" else "interrupted"
            require_failure(["bash", str(args.runner)], expected, boundary_env)
            assert not os.path.lexists(boundary_root), boundary_root
            assert not list(temp.glob(f"{boundary_root.name}.runner-generation.*"))
            assert points_path.read_bytes() == source_before
            assert queries_path.read_bytes() == query_before
            assert directory_snapshot(runner_root) == published_before

        concurrent_root = temp / "phase4-publish-concurrent"
        concurrent_env = runner_env.copy()
        concurrent_env["OUTPUT_ROOT"] = str(concurrent_root)
        concurrent_env["PHASE4_PUBLISH_HOOK_MODE"] = "concurrent"
        concurrent_env["PHASE4_RUNNER_TEST_BEFORE_PUBLISH_HOOK"] = str(
            before_publish_hook
        )
        require_failure(
            ["bash", str(args.runner)], "appeared concurrently", concurrent_env
        )
        assert (concurrent_root / "sentinel.txt").read_bytes() == b"concurrent sentinel\n"
        assert not list(temp.glob("phase4-publish-concurrent.runner-generation.*"))
        assert directory_snapshot(runner_root) == published_before
        shutil.rmtree(concurrent_root)

        stage_replacement_root = temp / "phase4-stage-replacement"
        stage_replacement_env = runner_env.copy()
        stage_replacement_env["OUTPUT_ROOT"] = str(stage_replacement_root)
        stage_replacement_env["PHASE4_PUBLISH_HOOK_MODE"] = "replace-stage"
        stage_replacement_env["PHASE4_RUNNER_TEST_BEFORE_PUBLISH_HOOK"] = str(
            before_publish_hook
        )
        require_failure(
            ["bash", str(args.runner)], "cleanup refused", stage_replacement_env
        )
        assert not os.path.lexists(stage_replacement_root)
        stage_replacement_debris = list(
            temp.glob("phase4-stage-replacement.runner-generation.*")
        )
        assert len(stage_replacement_debris) == 1
        assert (
            stage_replacement_debris[0] / "sentinel.txt"
        ).read_bytes() == b"replacement stage sentinel\n"
        shutil.rmtree(stage_replacement_debris[0])

        replacement_root = temp / "phase4-publish-replacement"
        replacement_env = runner_env.copy()
        replacement_env["OUTPUT_ROOT"] = str(replacement_root)
        replacement_env["PHASE4_PUBLISH_HOOK_MODE"] = "replace-dir"
        replacement_env["PHASE4_RUNNER_TEST_AFTER_PUBLISH_HOOK"] = str(
            after_publish_hook
        )
        require_failure(
            ["bash", str(args.runner)], "cleanup refused", replacement_env
        )
        assert os.path.lexists(replacement_root)
        assert replacement_root.is_dir() and not replacement_root.is_symlink()
        assert (replacement_root / "sentinel.txt").read_bytes() == b"replacement sentinel\n"
        assert not list(temp.glob("phase4-publish-replacement.runner-generation.*"))
        shutil.rmtree(replacement_root)

        cleanup_shim_dir = temp / "phase4-cleanup-failure-shims"
        cleanup_shim_dir.mkdir()
        (cleanup_shim_dir / "rm").write_text(
            """#!/usr/bin/env bash
for argument in "$@"; do
  if [[ "$argument" == *".runner-generation."* ]]; then
    echo "injected cleanup removal failure" >&2
    exit 93
  fi
done
exec /usr/bin/rm "$@"
""",
            encoding="utf-8",
        )
        (cleanup_shim_dir / "rm").chmod(0o755)
        cleanup_failure_root = temp / "phase4-cleanup-failure"
        cleanup_failure_env = runner_env.copy()
        cleanup_failure_env["OUTPUT_ROOT"] = str(cleanup_failure_root)
        cleanup_failure_env["PATH"] = (
            str(cleanup_shim_dir) + os.pathsep + cleanup_failure_env["PATH"]
        )
        cleanup_failure_env["PHASE4_PUBLISH_HOOK_MODE"] = "fail"
        cleanup_failure_env["PHASE4_RUNNER_TEST_BEFORE_PUBLISH_HOOK"] = str(
            before_publish_hook
        )
        require_failure(
            ["bash", str(args.runner)], "cleanup failed", cleanup_failure_env
        )
        assert not os.path.lexists(cleanup_failure_root)
        cleanup_debris = list(temp.glob("phase4-cleanup-failure.runner-generation.*"))
        assert cleanup_debris
        for path in cleanup_debris:
            shutil.rmtree(path)

        spaced_env = runner_env.copy()
        spaced_env["OUTPUT_ROOT"] = str(temp / "phase4 runner with spaces")
        spaced_inputs = temp / "phase4 inputs with spaces"
        spaced_inputs.mkdir()
        spaced_points = spaced_inputs / "points with spaces.bin"
        spaced_queries = spaced_inputs / "queries with spaces.bin"
        spaced_points.write_bytes(source_before)
        spaced_queries.write_bytes(query_before)
        spaced_env["SOURCE_DATA"] = str(spaced_points)
        spaced_env["QUERY_PATH"] = str(spaced_queries)
        spaced = require_success(["bash", str(args.runner)], env=spaced_env)
        spaced_lines = [line for line in spaced.stdout.splitlines() if line.strip()]
        assert len(spaced_lines) == 9, spaced.stdout
        assert sum(BUILD.fullmatch(line) is not None for line in spaced_lines) == 1
        assert sum(INSERT.fullmatch(line) is not None for line in spaced_lines) == 1
        assert sum(QUERY.fullmatch(line) is not None for line in spaced_lines) == 7
        assert points_path.read_bytes() == source_before
        assert queries_path.read_bytes() == query_before


if __name__ == "__main__":
    main()
