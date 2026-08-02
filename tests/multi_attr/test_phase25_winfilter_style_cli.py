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


def snapshot(directory: Path) -> tuple[tuple[str, bytes, int], ...]:
    return tuple(
        sorted(
            (
                str(path.relative_to(directory)),
                path.read_bytes(),
                path.stat().st_mtime_ns,
            )
            for path in directory.rglob("*")
            if path.is_file()
        )
    )


def directory_size(directory: Path) -> int:
    return sum(path.stat().st_size for path in directory.rglob("*") if path.is_file())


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


def validate_build(output: str, size: int) -> None:
    lines = [line for line in output.splitlines() if line.startswith("[MA-WinFilter-style][build]")]
    assert len(lines) == 1, output
    pattern = re.compile(
        r"^\[MA-WinFilter-style\]\[build\] "
        r"BuildTimeMs=([^ ]+) IndexSizeBytes=(\d+) "
        r"PointCount=(\d+) Dimension=(\d+) AttrDim=(\d+) "
        r"MinNodeSize=(\d+) HnswNodeCount=(\d+) LogicalNodeCount=(\d+) "
        r"M=(\d+) EfConstruction=(\d+) Seed=(\d+)$"
    )
    match = pattern.fullmatch(lines[0])
    assert match is not None, lines[0]
    build_time, reported_size, count, dimension, attr_dim, minimum, hnsw_nodes, logical, m, ef, seed = match.groups()
    assert math.isfinite(float(build_time)) and float(build_time) >= 0.0
    assert int(reported_size) == size and size > 0
    assert (int(count), int(dimension), int(attr_dim)) == (64, 2, 3)
    assert int(minimum) == 8
    assert int(hnsw_nodes) == 15
    assert int(logical) == 127
    assert (int(m), int(ef), int(seed)) == (8, 32, 2025)


def validate_query(output: str, size: int) -> None:
    assert "BuildTime" not in output
    lines = [line for line in output.splitlines() if line.startswith("[MA-WinFilter-style][search_ef")]
    assert len(lines) == len(RATIOS), output
    pattern = re.compile(
        r"^\[MA-WinFilter-style\]\[search_ef (\d+)\]"
        r"\[candidate_pool (\d+)\]\[Range ratio (\d+\.\d{4})%\] "
        r"Recall=([^ ]+) Latency=([^ ]+) ms QPS=([^ ]+) "
        r"IndexSizeBytes=(\d+) AvgTouchedNodes=([^ ]+) "
        r"AvgCandidateCount=([^ ]+) AvgReturnedAfterFilter=([^ ]+) "
        r"IncompleteQueryCount=(\d+)$"
    )
    ratios = []
    for line in lines:
        match = pattern.fullmatch(line)
        assert match is not None, line
        search_ef, pool, ratio, recall, latency, qps, reported_size, touched, candidates, returned, incomplete = match.groups()
        assert (int(search_ef), int(pool)) == (32, 16)
        ratios.append(float(ratio))
        for value in (recall, latency, qps, touched, candidates, returned):
            assert math.isfinite(float(value)), line
            assert float(value) >= 0.0, line
        assert 0.0 <= float(recall) <= 1.0
        assert int(reported_size) == size
        assert float(returned) <= TOPK
        assert 0 <= int(incomplete) <= QUERY_COUNT
    assert ratios == [float(ratio) for ratio in RATIOS]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--generator", type=Path, required=True)
    parser.add_argument("--builder", type=Path, required=True)
    parser.add_argument("--query", type=Path, required=True)
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as temp_dir:
        temp = Path(temp_dir)
        points = temp / "points.bin"
        queries = temp / "queries.bin"
        attrs = temp / "attrs.bin"
        groundtruth_root = temp / "groundtruth"
        index_dir = temp / "winfilter-index"
        point_rows = [[float(label), float(label % 7)] for label in range(POINT_COUNT)]
        query_rows = [[float(label) + 0.125, float(label % 7) - 0.125] for label in (0, 5, 11, 19, 27, 36, 47, 58)]
        write_vectors(points, point_rows)
        write_vectors(queries, query_rows)
        write_attributes(attrs)

        generator = [str(args.generator), "-dataset", "toy25w", "-N", "64", "-dataset_path", str(points), "-query_path", str(queries), "-attrs_path", str(attrs), "-attr_dim", "3", "-query_num", "8", "-query_k", "3", "-groundtruth_root", str(groundtruth_root), "-seed", "2025"]
        generated = run(generator)
        assert generated.returncode == 0, generated.stdout + generated.stderr

        builder = [str(args.builder), "-dataset_path", str(points), "-N", "64", "-attrs_path", str(attrs), "-attr_dim", "3", "-index_dir", str(index_dir), "-min_node_size", "8", "-M", "8", "-ef_construction", "32", "-seed", "2025"]
        built = run(builder)
        assert built.returncode == 0, built.stdout + built.stderr
        size = directory_size(index_dir)
        validate_build(built.stdout, size)
        assert (index_dir / "meta.bin").is_file()
        assert (index_dir / "node_1.hnsw").is_file()

        query = [str(args.query), "-dataset", "toy25w", "-N", "64", "-dataset_path", str(points), "-query_path", str(queries), "-attrs_path", str(attrs), "-attr_dim", "3", "-index_dir", str(index_dir), "-groundtruth_root", str(groundtruth_root), "-query_num", "8", "-query_k", "3", "-search_ef", "32", "-candidate_pool_size", "16"]
        before = snapshot(index_dir)
        queried = run(query)
        assert queried.returncode == 0, queried.stdout + queried.stderr
        validate_query(queried.stdout, size)
        assert snapshot(index_dir) == before

        require_failure(remove_arg(builder, "-attrs_path"), "missing required flag")
        require_failure(replace_arg(builder, "-min_node_size", "0"), "min_node_size")
        require_failure(replace_arg(builder, "-M", "1"), "M")
        require_failure(replace_arg(builder, "-ef_construction", "7"), "ef_construction")
        require_failure(replace_arg(builder, "-index_dir", str(points)), "overlap")
        assert snapshot(index_dir) == before
        assert not list(temp.glob("winfilter-index.tmp.*"))
        assert not list(temp.glob("winfilter-index.backup.*"))

        require_failure(remove_arg(query, "-index_dir"), "missing required flag")
        require_failure(replace_arg(query, "-index_dir", str(temp / "missing-index")), "metadata")
        require_failure(replace_arg(query, "-candidate_pool_size", "2"), "candidate_pool_size")
        require_failure(replace_arg(query, "-attr_dim", "2"), "dimension")

        metadata = index_dir / "meta.bin"
        corrupted = bytearray(metadata.read_bytes())
        corrupted[0] ^= 0xFF
        metadata.write_bytes(corrupted)
        require_failure(query, "magic")


if __name__ == "__main__":
    main()
