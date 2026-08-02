#!/usr/bin/env python3

import argparse
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path


RATIOS = (1, 2, 4, 8, 16, 32, 64)
ATTR_MAGIC = 0x41545452
MARG_MAGIC = 0x4D415247
MANN_MAGIC = 0x4D414E4E
FORMAT_VERSION = 1
POINT_COUNT = 64
ATTR_DIM = 3
QUERY_COUNT = 8
TOPK = 3


def write_vectors(path: Path, count: int, dimension: int) -> list[list[float]]:
    rows = [
        [float((row + 1) * (column + 1)) for column in range(dimension)]
        for row in range(count)
    ]
    values = [value for row in rows for value in row]
    with path.open("wb") as output:
        output.write(struct.pack("<II", count, dimension))
        output.write(struct.pack(f"<{len(values)}f", *values))
    return rows


def run(command: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(command, capture_output=True, text=True, check=False)


def require_failure(command: list[str], expected_text: str) -> None:
    result = run(command)
    assert result.returncode != 0, f"command unexpectedly succeeded: {' '.join(command)}"
    output = result.stdout + result.stderr
    assert expected_text in output, f"expected {expected_text!r} in:\n{output}"


def replace_arg(command: list[str], flag: str, value: str) -> list[str]:
    changed = command.copy()
    changed[changed.index(flag) + 1] = value
    return changed


def remove_arg(command: list[str], flag: str) -> list[str]:
    changed = command.copy()
    index = changed.index(flag)
    del changed[index : index + 2]
    return changed


def load_attributes(path: Path) -> list[list[int]]:
    data = path.read_bytes()
    assert len(data) >= 20
    magic, version, point_count, attr_dim = struct.unpack_from("<IIQI", data)
    assert (magic, version, point_count, attr_dim) == (
        ATTR_MAGIC,
        FORMAT_VERSION,
        POINT_COUNT,
        ATTR_DIM,
    )
    assert len(data) == 20 + point_count * attr_dim * 4
    values = struct.unpack_from(f"<{point_count * attr_dim}i", data, 20)
    return [
        list(values[row * attr_dim : (row + 1) * attr_dim])
        for row in range(point_count)
    ]


def load_ranges(path: Path) -> list[list[tuple[int, int]]]:
    data = path.read_bytes()
    assert len(data) >= 16
    magic, version, query_count, attr_dim = struct.unpack_from("<IIII", data)
    assert (magic, version, query_count, attr_dim) == (
        MARG_MAGIC,
        FORMAT_VERSION,
        QUERY_COUNT,
        ATTR_DIM,
    )
    assert len(data) == 16 + query_count * attr_dim * 2 * 4
    values = struct.unpack_from(f"<{query_count * attr_dim * 2}i", data, 16)
    ranges = []
    offset = 0
    for _ in range(query_count):
        row = []
        for _ in range(attr_dim):
            lower, upper = values[offset : offset + 2]
            assert lower <= upper
            row.append((lower, upper))
            offset += 2
        ranges.append(row)
    return ranges


def load_neighbors(path: Path) -> list[list[int]]:
    data = path.read_bytes()
    assert len(data) >= 16
    magic, version, query_count, topk = struct.unpack_from("<IIII", data)
    assert (magic, version, query_count, topk) == (
        MANN_MAGIC,
        FORMAT_VERSION,
        QUERY_COUNT,
        TOPK,
    )
    assert len(data) == 16 + query_count * topk * 4
    values = struct.unpack_from(f"<{query_count * topk}i", data, 16)
    rows = [
        list(values[row * topk : (row + 1) * topk])
        for row in range(query_count)
    ]
    assert all(0 <= label < POINT_COUNT for row in rows for label in row)
    return rows


def expected_names() -> set[str]:
    return {
        f"range_{ratio:02d}pct_top3_q8_N64_A3_{kind}.bin"
        for ratio in RATIOS
        for kind in ("ranges", "neighbors")
    }


def validate_outputs(
    output_dir: Path,
    points: list[list[float]],
    queries: list[list[float]],
    attributes: list[list[int]],
) -> dict[str, bytes]:
    actual_names = {path.name for path in output_dir.iterdir() if path.is_file()}
    assert actual_names == expected_names(), (actual_names, expected_names())

    for ratio in RATIOS:
        prefix = f"range_{ratio:02d}pct_top3_q8_N64_A3"
        ranges = load_ranges(output_dir / f"{prefix}_ranges.bin")
        neighbors = load_neighbors(output_dir / f"{prefix}_neighbors.bin")
        for query_index, bounds in enumerate(ranges):
            candidates = []
            for label, point in enumerate(points):
                if all(
                    lower <= attributes[label][dimension] <= upper
                    for dimension, (lower, upper) in enumerate(bounds)
                ):
                    squared_l2 = sum(
                        (point[column] - queries[query_index][column]) ** 2
                        for column in range(len(point))
                    )
                    candidates.append((squared_l2, label))
            exact = [label for _, label in sorted(candidates)[:TOPK]]
            assert len(exact) == TOPK
            assert neighbors[query_index] == exact

    return {name: (output_dir / name).read_bytes() for name in actual_names}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--generator", type=Path, required=True)
    parser.add_argument("--prefilter", type=Path, required=True)
    args = parser.parse_args()

    attribute_generator = (
        Path(__file__).resolve().parents[2]
        / "scripts"
        / "multi_attr"
        / "generate_synthetic_attrs.py"
    )

    with tempfile.TemporaryDirectory() as temp_dir:
        temp = Path(temp_dir)
        points_path = temp / "points.bin"
        queries_path = temp / "queries.bin"
        attrs_path = temp / "attrs.bin"
        output_root = temp / "groundtruth" / "multi_attr"
        points = write_vectors(points_path, POINT_COUNT, 4)
        queries = write_vectors(queries_path, QUERY_COUNT, 4)

        prefilter_result = run(
            [
                sys.executable,
                str(attribute_generator),
                "--N",
                "64",
                "--attr-dim",
                "3",
                "--seed",
                "2025",
                "--value-max",
                "99",
                "--output",
                str(attrs_path),
            ]
        )
        assert prefilter_result.returncode == 0, prefilter_result.stdout + prefilter_result.stderr
        attributes = load_attributes(attrs_path)

        command = [
            str(args.generator),
            "-dataset",
            "toy_phase1",
            "-N",
            "64",
            "-dataset_path",
            str(points_path),
            "-query_path",
            str(queries_path),
            "-attrs_path",
            str(attrs_path),
            "-attr_dim",
            "3",
            "-query_num",
            "8",
            "-query_k",
            "3",
            "-groundtruth_root",
            str(output_root),
            "-seed",
            "2025",
        ]
        result = run(command)
        assert result.returncode == 0, result.stdout + result.stderr

        prefilter_command = [
            str(args.prefilter),
            "-dataset",
            "toy_phase1",
            "-N",
            "64",
            "-dataset_path",
            str(points_path),
            "-query_path",
            str(queries_path),
            "-attrs_path",
            str(attrs_path),
            "-attr_dim",
            "3",
            "-query_num",
            "8",
            "-query_k",
            "3",
            "-groundtruth_root",
            str(output_root),
        ]
        prefilter_result = run(prefilter_command)
        assert prefilter_result.returncode == 0, (
            prefilter_result.stdout + prefilter_result.stderr
        )
        metric_lines = prefilter_result.stdout.splitlines()
        assert len(metric_lines) == len(RATIOS), prefilter_result.stdout
        metric_pattern = re.compile(
            r"^\[MA-Prefilter\]\[Range ratio (\d+\.\d{4})%\] "
            r"Recall=1\.0000 Latency=\d+\.\d+ ms QPS=\d+\.\d+ "
            r"AvgEligible=\d+\.\d+ IncompleteQueryCount=0$"
        )
        parsed_ratios = []
        for line in metric_lines:
            match = metric_pattern.fullmatch(line)
            assert match is not None, line
            parsed_ratios.append(float(match.group(1)))
        assert parsed_ratios == [float(ratio) for ratio in RATIOS]

        output_dir = output_root / "toy_phase1" / "A3"
        first_files = validate_outputs(output_dir, points, queries, attributes)
        assert not [path for path in output_root.rglob("*") if ".tmp." in path.name]

        require_failure(remove_arg(prefilter_command, "-attrs_path"), "Usage:")
        require_failure(prefilter_command + ["-N", "64"], "duplicate flag")
        require_failure(prefilter_command + ["-unknown", "value"], "unknown flag")
        require_failure(
            replace_arg(prefilter_command, "-query_num", "8 "),
            "unsigned integer",
        )
        require_failure(replace_arg(prefilter_command, "-N", "63"), "point")
        require_failure(
            replace_arg(prefilter_command, "-attr_dim", "2"), "attribute"
        )
        require_failure(
            replace_arg(prefilter_command, "-query_num", "9"), "quer"
        )
        require_failure(replace_arg(prefilter_command, "-query_k", "0"), "Usage:")
        require_failure(
            replace_arg(prefilter_command, "-dataset", "../escape"), "dataset"
        )

        missing_workload_command = replace_arg(
            prefilter_command,
            "-groundtruth_root",
            str(temp / "missing_groundtruth"),
        )
        require_failure(missing_workload_command, "workload file")

        corrupt_ranges_root = temp / "corrupt_ranges"
        shutil.copytree(output_root, corrupt_ranges_root)
        corrupt_ranges = next(corrupt_ranges_root.rglob("*_ranges.bin"))
        corrupt_ranges.write_bytes(b"truncated")
        require_failure(
            replace_arg(
                prefilter_command,
                "-groundtruth_root",
                str(corrupt_ranges_root),
            ),
            "workload file",
        )

        corrupt_neighbors_root = temp / "corrupt_neighbors"
        shutil.copytree(output_root, corrupt_neighbors_root)
        corrupt_neighbors = next(corrupt_neighbors_root.rglob("*_neighbors.bin"))
        corrupt_neighbors.write_bytes(b"truncated")
        require_failure(
            replace_arg(
                prefilter_command,
                "-groundtruth_root",
                str(corrupt_neighbors_root),
            ),
            "workload file",
        )

        second_root = temp / "groundtruth_second" / "multi_attr"
        second_command = replace_arg(command, "-groundtruth_root", str(second_root))
        second_result = run(second_command)
        assert second_result.returncode == 0, second_result.stdout + second_result.stderr
        second_files = validate_outputs(
            second_root / "toy_phase1" / "A3", points, queries, attributes
        )
        assert first_files == second_files
        assert not [path for path in second_root.rglob("*") if ".tmp." in path.name]

        longer_queries_path = temp / "queries_long.bin"
        longer_queries = write_vectors(longer_queries_path, 10, 4)
        longer_root = temp / "groundtruth_long_queries" / "multi_attr"
        longer_command = replace_arg(command, "-query_path", str(longer_queries_path))
        longer_command = replace_arg(
            longer_command, "-groundtruth_root", str(longer_root)
        )
        longer_result = run(longer_command)
        assert longer_result.returncode == 0, longer_result.stdout + longer_result.stderr
        validate_outputs(
            longer_root / "toy_phase1" / "A3",
            points,
            longer_queries[:QUERY_COUNT],
            attributes,
        )

        attrs_index = command.index("-attrs_path")
        without_attrs = command[:attrs_index] + command[attrs_index + 2 :]
        require_failure(without_attrs, "Usage:")

        mismatched_n = command.copy()
        mismatched_n[mismatched_n.index("-N") + 1] = "63"
        require_failure(mismatched_n, "point")

        mismatched_attr_dim = command.copy()
        mismatched_attr_dim[mismatched_attr_dim.index("-attr_dim") + 1] = "2"
        require_failure(mismatched_attr_dim, "attribute")

        insufficient_queries = command.copy()
        insufficient_queries[insufficient_queries.index("-query_num") + 1] = "9"
        require_failure(insufficient_queries, "quer")

        invalid_topk = command.copy()
        invalid_topk[invalid_topk.index("-query_k") + 1] = "0"
        require_failure(invalid_topk, "Usage:")

        require_failure(replace_arg(command, "-dataset", "../escape"), "dataset")
        require_failure(
            replace_arg(command, "-dataset", str(temp / "absolute_dataset")),
            "dataset",
        )

        for numeric_flag, invalid_value in (
            ("-seed", "+2025"),
            ("-seed", " -0"),
            ("-N", " 64"),
            ("-query_num", "8 "),
            ("-attr_dim", "3x"),
        ):
            require_failure(
                replace_arg(command, numeric_flag, invalid_value),
                "unsigned integer",
            )

        require_failure(command + ["-seed", "2026"], "duplicate flag")
        require_failure(command + ["-unknown", "value"], "unknown flag")

        mismatched_queries_path = temp / "queries_bad_dim.bin"
        write_vectors(mismatched_queries_path, 8, 3)
        mismatched_vector_dims = command.copy()
        mismatched_vector_dims[mismatched_vector_dims.index("-query_path") + 1] = str(mismatched_queries_path)
        require_failure(mismatched_vector_dims, "dimension")

        short_attrs_path = temp / "attrs_short.bin"
        short_attrs_result = run(
            [
                sys.executable,
                str(attribute_generator),
                "--N",
                "63",
                "--attr-dim",
                "3",
                "--seed",
                "2025",
                "--value-max",
                "99",
                "--output",
                str(short_attrs_path),
            ]
        )
        assert short_attrs_result.returncode == 0, short_attrs_result.stdout + short_attrs_result.stderr
        mismatched_attrs = command.copy()
        mismatched_attrs[mismatched_attrs.index("-attrs_path") + 1] = str(short_attrs_path)
        require_failure(mismatched_attrs, "attribute")

        publish_failure_root = temp / "groundtruth_forced_error" / "multi_attr"
        forced_final = (
            publish_failure_root
            / "toy_phase1"
            / "A3"
            / "range_01pct_top3_q8_N64_A3_ranges.bin"
        )
        forced_final.mkdir(parents=True)
        sentinel = forced_final / "old-final-sentinel"
        sentinel.write_text("preserve me", encoding="utf-8")
        publish_failure_command = replace_arg(
            command, "-groundtruth_root", str(publish_failure_root)
        )
        require_failure(publish_failure_command, "failed to publish")
        assert sentinel.read_text(encoding="utf-8") == "preserve me"
        assert not [
            path
            for path in publish_failure_root.rglob("*")
            if ".tmp." in path.name
        ]


if __name__ == "__main__":
    main()
