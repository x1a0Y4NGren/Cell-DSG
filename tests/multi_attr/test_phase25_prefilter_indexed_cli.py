#!/usr/bin/env python3

import argparse
import math
import re
import struct
import subprocess
import tempfile
from pathlib import Path


POINT_COUNT = 64
ATTR_DIM = 3
QUERY_COUNT = 8
TOPK = 3
RATIOS = (1, 2, 4, 8, 16, 32, 64)


def run(command: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(command, capture_output=True, text=True, check=False)


def write_vectors(path: Path, rows: list[list[float]]) -> None:
    dimension = len(rows[0])
    values = [value for row in rows for value in row]
    with path.open("wb") as output:
        output.write(struct.pack("<II", len(rows), dimension))
        output.write(struct.pack(f"<{len(values)}f", *values))


def write_attributes(path: Path) -> None:
    values = [value for label in range(POINT_COUNT) for value in (label, label, label)]
    with path.open("wb") as output:
        output.write(struct.pack("<IIQI", 0x41545452, 1, POINT_COUNT, ATTR_DIM))
        output.write(struct.pack(f"<{len(values)}i", *values))


def require_failure(command: list[str], expected: str) -> None:
    result = run(command)
    assert result.returncode != 0, "command unexpectedly succeeded: " + " ".join(command)
    output = result.stdout + result.stderr
    assert expected in output, f"expected {expected!r} in:\n{output}"


def remove_arg(command: list[str], flag: str) -> list[str]:
    changed = command.copy()
    index = changed.index(flag)
    del changed[index : index + 2]
    return changed


def replace_arg(command: list[str], flag: str, value: str) -> list[str]:
    changed = command.copy()
    changed[changed.index(flag) + 1] = value
    return changed


def validate_metrics(output: str) -> None:
    lines = [
        line
        for line in output.splitlines()
        if line.startswith("[MA-Prefilter-Indexed]")
    ]
    assert len(lines) == len(RATIOS), output
    pattern = re.compile(
        r"^\[MA-Prefilter-Indexed\]\[Range ratio (\d+\.\d{4})%\] "
        r"Recall=([^ ]+) Latency=([^ ]+) ms QPS=([^ ]+) "
        r"AvgPrimaryCandidateCount=([^ ]+) "
        r"AvgFinalCandidateCount=([^ ]+) "
        r"IncompleteQueryCount=(\d+)$"
    )
    parsed_ratios = []
    for line in lines:
        match = pattern.fullmatch(line)
        assert match is not None, line
        ratio, recall, latency, qps, primary, final, incomplete = match.groups()
        parsed_ratios.append(float(ratio))
        assert float(recall) == 1.0, line
        for metric in (latency, qps, primary, final):
            assert math.isfinite(float(metric)), line
            assert float(metric) >= 0.0, line
        assert float(final) <= float(primary), line
        assert int(incomplete) == 0, line
    assert parsed_ratios == [float(ratio) for ratio in RATIOS]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--generator", type=Path, required=True)
    parser.add_argument("--indexed-prefilter", type=Path, required=True)
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as temp_dir:
        temp = Path(temp_dir)
        points = temp / "points.bin"
        queries = temp / "queries.bin"
        attrs = temp / "attrs.bin"
        groundtruth_root = temp / "groundtruth"

        point_rows = [[float(label), float(label % 7)] for label in range(POINT_COUNT)]
        query_labels = (0, 5, 11, 19, 27, 36, 47, 58)
        query_rows = [
            [float(label) + 0.125, float(label % 7) - 0.125]
            for label in query_labels
        ]
        write_vectors(points, point_rows)
        write_vectors(queries, query_rows)
        write_attributes(attrs)

        generator = [
            str(args.generator),
            "-dataset", "toy25",
            "-N", str(POINT_COUNT),
            "-dataset_path", str(points),
            "-query_path", str(queries),
            "-attrs_path", str(attrs),
            "-attr_dim", str(ATTR_DIM),
            "-query_num", str(QUERY_COUNT),
            "-query_k", str(TOPK),
            "-groundtruth_root", str(groundtruth_root),
            "-seed", "2025",
        ]
        generated = run(generator)
        assert generated.returncode == 0, generated.stdout + generated.stderr

        indexed = [
            str(args.indexed_prefilter),
            "-dataset", "toy25",
            "-N", str(POINT_COUNT),
            "-dataset_path", str(points),
            "-query_path", str(queries),
            "-attrs_path", str(attrs),
            "-attr_dim", str(ATTR_DIM),
            "-query_num", str(QUERY_COUNT),
            "-query_k", str(TOPK),
            "-groundtruth_root", str(groundtruth_root),
        ]
        result = run(indexed)
        assert result.returncode == 0, result.stdout + result.stderr
        validate_metrics(result.stdout)

        require_failure(remove_arg(indexed, "-attrs_path"), "missing required flag")
        require_failure(indexed + ["-query_k", "4"], "duplicate flag")
        require_failure(indexed + ["-unknown", "value"], "unknown flag")
        require_failure(replace_arg(indexed, "-attr_dim", "2"), "dimension")
        require_failure(
            replace_arg(indexed, "-groundtruth_root", str(temp / "missing")),
            "failed to inspect workload file",
        )


if __name__ == "__main__":
    main()
