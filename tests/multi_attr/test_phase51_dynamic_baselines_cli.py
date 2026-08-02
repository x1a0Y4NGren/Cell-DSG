#!/usr/bin/env python3

import argparse
import hashlib
import pathlib
import re
import struct
import subprocess
import tempfile
import unittest


N = 64
QUERY_COUNT = 8
QUERY_K = 3


def write_vectors(path: pathlib.Path, rows: list[list[float]]) -> None:
    values = [value for row in rows for value in row]
    with path.open("wb") as output:
        output.write(struct.pack("<II", len(rows), len(rows[0])))
        output.write(struct.pack(f"<{len(values)}f", *values))


def write_attrs(path: pathlib.Path) -> None:
    rows = [[label, label % 8, (label * 3) % 16] for label in range(N)]
    values = [value for row in rows for value in row]
    with path.open("wb") as output:
        output.write(struct.pack("<IIQI", 0x41545452, 1, len(rows), len(rows[0])))
        output.write(struct.pack(f"<{len(values)}i", *values))


def workload_name(ratio: float, kind: str) -> str:
    return f"range_{round(ratio * 100):02d}pct_top3_q8_N64_A3_{kind}.bin"


def write_workloads(
    root: pathlib.Path,
    points: list[list[float]],
    queries: list[list[float]],
) -> None:
    directory = root / "toy3" / "A3"
    directory.mkdir(parents=True)
    bounds = [(0, N - 1), (0, 7), (0, 15)]
    range_values = [value for _ in queries for bound in bounds for value in bound]
    neighbors: list[int] = []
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
            output.write(struct.pack("<IIII", 0x4D415247, 1, QUERY_COUNT, 3))
            output.write(struct.pack(f"<{len(range_values)}i", *range_values))
        with (directory / workload_name(ratio, "neighbors")).open("wb") as output:
            output.write(struct.pack("<IIII", 0x4D414E4E, 1, QUERY_COUNT, QUERY_K))
            output.write(struct.pack(f"<{len(neighbors)}i", *neighbors))


def sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Phase51DynamicBaselinesCliTest(unittest.TestCase):
    split_generator: pathlib.Path
    cell_builder: pathlib.Path
    cell_query: pathlib.Path
    exact_scan: pathlib.Path
    hnsw_builder: pathlib.Path
    hnsw_query: pathlib.Path
    primary_dsg_builder: pathlib.Path
    primary_dsg_query: pathlib.Path

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self.temp_dir.name)
        self.points = self.root / "points.bin"
        self.queries = self.root / "queries.bin"
        self.attrs = self.root / "attrs.bin"
        self.groundtruth = self.root / "groundtruth"
        self.point_rows = [
            [float(label), float(label % 11), float((label * 7) % 13)]
            for label in range(N)
        ]
        self.query_rows = [
            self.point_rows[label].copy() for label in (0, 5, 11, 19, 27, 36, 47, 58)
        ]
        write_vectors(self.points, self.point_rows)
        write_vectors(self.queries, self.query_rows)
        write_attrs(self.attrs)
        write_workloads(self.groundtruth, self.point_rows, self.query_rows)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def run_command(self, *command: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            list(command), text=True, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, check=False
        )

    def create_split(
        self, name: str = "canonical", seed: int = 2025
    ) -> tuple[pathlib.Path, pathlib.Path, pathlib.Path]:
        initial = self.root / f"{name}_initial.bin"
        remaining = self.root / f"{name}_remaining.bin"
        sidecar = self.root / f"{name}.phase51.config"
        completed = self.run_command(
            str(self.split_generator), "-N", str(N), "-seed", str(seed),
            "-initial_ratio", "0.5", "-initial_labels_path", str(initial),
            "-remaining_labels_path", str(remaining), "-sidecar_path", str(sidecar),
        )
        self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
        return initial, remaining, sidecar

    def builder_command(
        self,
        initial: pathlib.Path,
        remaining: pathlib.Path,
        index: pathlib.Path,
    ) -> list[str]:
        return [
            str(self.cell_builder), "-dataset", "toy3", "-N", str(N),
            "-dataset_path", str(self.points), "-attrs_path", str(self.attrs),
            "-attr_dim", "3", "-segments_per_attr", "2", "-index_dir", str(index),
            "-initial_labels_path", str(initial),
            "-remaining_labels_path", str(remaining), "-k", "8",
            "-ef_construction", "32", "-ef_max", "64", "-alpha", "1.2",
            "-min_cell_size", "8", "-seed", "2025",
        ]

    def query_command(
        self,
        initial: pathlib.Path,
        remaining: pathlib.Path,
        index: pathlib.Path,
    ) -> list[str]:
        return [
            str(self.cell_query), "-dataset", "toy3", "-N", str(N),
            "-dataset_path", str(self.points), "-query_path", str(self.queries),
            "-attrs_path", str(self.attrs), "-attr_dim", "3",
            "-segments_per_attr", "2", "-index_dir", str(index),
            "-initial_labels_path", str(initial),
            "-remaining_labels_path", str(remaining),
            "-groundtruth_root", str(self.groundtruth), "-query_num", "8",
            "-query_k", "3", "-search_ef", "32", "-candidate_pool_size", "16",
        ]

    def exact_command(
        self, initial: pathlib.Path, remaining: pathlib.Path
    ) -> list[str]:
        return [
            str(self.exact_scan), "-dataset", "toy3", "-N", str(N),
            "-dataset_path", str(self.points), "-query_path", str(self.queries),
            "-attrs_path", str(self.attrs), "-attr_dim", "3",
            "-initial_labels_path", str(initial),
            "-remaining_labels_path", str(remaining),
            "-groundtruth_root", str(self.groundtruth), "-query_num", "8",
            "-query_k", "3",
        ]

    def hnsw_builder_command(
        self,
        initial: pathlib.Path,
        remaining: pathlib.Path,
        split_sidecar: pathlib.Path,
        index: pathlib.Path,
        index_sidecar: pathlib.Path,
    ) -> list[str]:
        return [
            str(self.hnsw_builder), "-N", str(N),
            "-dataset_path", str(self.points),
            "-initial_labels_path", str(initial),
            "-remaining_labels_path", str(remaining),
            "-split_sidecar_path", str(split_sidecar),
            "-index_path", str(index), "-sidecar_path", str(index_sidecar),
            "-M", "8", "-ef_construction", "32", "-seed", "2025",
        ]

    def hnsw_query_command(
        self,
        initial: pathlib.Path,
        remaining: pathlib.Path,
        split_sidecar: pathlib.Path,
        index: pathlib.Path,
        index_sidecar: pathlib.Path,
    ) -> list[str]:
        return [
            str(self.hnsw_query), "-dataset", "toy3", "-N", str(N),
            "-dataset_path", str(self.points), "-query_path", str(self.queries),
            "-attrs_path", str(self.attrs), "-attr_dim", "3",
            "-initial_labels_path", str(initial),
            "-remaining_labels_path", str(remaining),
            "-split_sidecar_path", str(split_sidecar),
            "-index_path", str(index), "-sidecar_path", str(index_sidecar),
            "-groundtruth_root", str(self.groundtruth), "-query_num", "8",
            "-query_k", "3", "-search_ef", "32",
            "-candidate_pool_size", "16", "-seed", "2025",
        ]

    def primary_dsg_builder_command(
        self,
        initial: pathlib.Path,
        remaining: pathlib.Path,
        split_sidecar: pathlib.Path,
        index: pathlib.Path,
        index_sidecar: pathlib.Path,
    ) -> list[str]:
        return [
            str(self.primary_dsg_builder), "-dataset", "toy3", "-N", str(N),
            "-dataset_path", str(self.points), "-attrs_path", str(self.attrs),
            "-attr_dim", "3", "-initial_labels_path", str(initial),
            "-remaining_labels_path", str(remaining),
            "-split_sidecar_path", str(split_sidecar),
            "-index_path", str(index), "-sidecar_path", str(index_sidecar),
            "-k", "8", "-ef_construction", "32", "-ef_max", "64",
            "-alpha", "1.2", "-seed", "2025",
        ]

    def primary_dsg_query_command(
        self,
        initial: pathlib.Path,
        remaining: pathlib.Path,
        split_sidecar: pathlib.Path,
        index: pathlib.Path,
        index_sidecar: pathlib.Path,
    ) -> list[str]:
        return [
            str(self.primary_dsg_query), "-dataset", "toy3", "-N", str(N),
            "-dataset_path", str(self.points), "-query_path", str(self.queries),
            "-attrs_path", str(self.attrs), "-attr_dim", "3",
            "-initial_labels_path", str(initial),
            "-remaining_labels_path", str(remaining),
            "-split_sidecar_path", str(split_sidecar),
            "-index_path", str(index), "-sidecar_path", str(index_sidecar),
            "-groundtruth_root", str(self.groundtruth), "-query_num", "8",
            "-query_k", "3", "-search_ef", "32",
            "-candidate_pool_size", "16", "-seed", "2025",
        ]

    def test_cell_builder_consumes_canonical_split_without_modifying_it(self) -> None:
        initial, remaining, _ = self.create_split()
        before = (sha256(initial), sha256(remaining))
        completed = self.run_command(
            *self.builder_command(initial, remaining, self.root / "index")
        )
        self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
        self.assertIn("InitialSize=32", completed.stdout)
        self.assertIn("RemainingSize=32", completed.stdout)
        self.assertEqual(before, (sha256(initial), sha256(remaining)))

    def test_canonical_mode_rejects_legacy_size_selectors(self) -> None:
        initial, remaining, _ = self.create_split()
        base = self.builder_command(initial, remaining, self.root / "index")
        for flag, value in (("-initial_ratio", "0.5"), ("-initial_size", "32")):
            with self.subTest(flag=flag):
                completed = self.run_command(*base, flag, value)
                self.assertNotEqual(completed.returncode, 0)
                self.assertIn("canonical", (completed.stdout + completed.stderr).lower())

    def test_canonical_mode_rejects_missing_or_reversed_role_files(self) -> None:
        initial, remaining, _ = self.create_split()
        missing_initial = self.builder_command(
            self.root / "missing-initial.bin", remaining, self.root / "missing-index"
        )
        missing_remaining = self.builder_command(
            initial, self.root / "missing-remaining.bin", self.root / "missing-rem-index"
        )
        reversed_roles = self.builder_command(
            remaining, initial, self.root / "reversed-index"
        )
        for command in (missing_initial, missing_remaining, reversed_roles):
            completed = self.run_command(*command)
            self.assertNotEqual(completed.returncode, 0)

    def test_canonical_mode_rejects_noncomplementary_pair(self) -> None:
        initial, _, _ = self.create_split("first", 2025)
        _, remaining, _ = self.create_split("second", 2026)
        completed = self.run_command(
            *self.builder_command(initial, remaining, self.root / "mixed-index")
        )
        self.assertNotEqual(completed.returncode, 0)
        self.assertRegex((completed.stdout + completed.stderr).lower(), "overlap|cover")

    def test_cell_query_consumes_canonical_remaining_without_modifying_split(self) -> None:
        initial, remaining, _ = self.create_split()
        index = self.root / "query-index"
        built = self.run_command(*self.builder_command(initial, remaining, index))
        self.assertEqual(built.returncode, 0, built.stdout + built.stderr)
        before = (sha256(initial), sha256(remaining))
        queried = self.run_command(*self.query_command(initial, remaining, index))
        self.assertEqual(queried.returncode, 0, queried.stdout + queried.stderr)
        lines = [line for line in queried.stdout.splitlines() if line.strip()]
        self.assertEqual(len(lines), 8, queried.stdout)
        self.assertTrue(lines[0].startswith("[DynamicCellDSG][Insert]"))
        self.assertEqual(
            sum(line.startswith("[DynamicCellDSG][Query]") for line in lines), 7
        )
        self.assertEqual(before, (sha256(initial), sha256(remaining)))

    def test_cell_query_rejects_reversed_canonical_roles(self) -> None:
        initial, remaining, _ = self.create_split()
        index = self.root / "reversed-query-index"
        built = self.run_command(*self.builder_command(initial, remaining, index))
        self.assertEqual(built.returncode, 0, built.stdout + built.stderr)
        queried = self.run_command(*self.query_command(remaining, initial, index))
        self.assertNotEqual(queried.returncode, 0)
        self.assertIn("role", (queried.stdout + queried.stderr).lower())

    def test_dynamic_exact_scan_reports_exact_post_insertion_results(self) -> None:
        initial, remaining, _ = self.create_split()
        before = (sha256(initial), sha256(remaining))
        completed = self.run_command(*self.exact_command(initial, remaining))
        self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
        lines = [line for line in completed.stdout.splitlines() if line.strip()]
        self.assertEqual(len(lines), 9, completed.stdout)
        self.assertEqual(
            lines[0], "[DynamicExactScan][BuildContext] InitialSize=32 RemainingSize=32"
        )
        self.assertRegex(
            lines[1],
            r"^\[DynamicExactScan\]\[Insert\] InsertTimeMs=[0-9.]+ "
            r"InsertQPS=[0-9.]+ InsertedCount=32$",
        )
        expected_ratios = ("1.0000", "2.0000", "4.0000", "8.0000", "16.0000", "32.0000", "64.0000")
        observed_ratios: list[str] = []
        for line in lines[2:]:
            match = re.fullmatch(
                r"\[DynamicExactScan\]\[Query\] RangeRatio=([0-9.]+) "
                r"QueryRecall=([0-9.]+) QueryQPS=([0-9.]+) "
                r"QueryLatencyMs=([0-9.]+) AvgCandidateCount=([0-9.]+) "
                r"AvgReturnedAfterFilter=([0-9.]+) IncompleteQueryCount=(\d+)",
                line,
            )
            self.assertIsNotNone(match, line)
            assert match is not None
            ratio, recall, _qps, _latency, candidates, returned, incomplete = match.groups()
            observed_ratios.append(ratio)
            self.assertEqual(float(recall), 1.0)
            self.assertEqual(float(candidates), float(N))
            self.assertEqual(float(returned), float(QUERY_K))
            self.assertEqual(int(incomplete), 0)
        self.assertEqual(tuple(observed_ratios), expected_ratios)
        self.assertNotIn("BuildTimeMs", completed.stdout)
        self.assertNotIn("IndexSizeBytes", completed.stdout)
        self.assertNotIn("PartialIndexSizeBytes", completed.stdout)
        self.assertEqual(before, (sha256(initial), sha256(remaining)))

    def test_dynamic_hnsw_build_insert_and_query_preserve_partial_artifact(self) -> None:
        initial, remaining, split_sidecar = self.create_split()
        index = self.root / "partial.hnsw"
        index_sidecar = self.root / "partial.hnsw.phase51.config"
        split_before = (sha256(initial), sha256(remaining), sha256(split_sidecar))

        built = self.run_command(
            *self.hnsw_builder_command(
                initial, remaining, split_sidecar, index, index_sidecar
            )
        )
        self.assertEqual(built.returncode, 0, built.stdout + built.stderr)
        build_match = re.fullmatch(
            r"\[DynamicHNSW\]\[Build\] BuildTimeMs=([0-9.]+) "
            r"PartialIndexSizeBytes=(\d+) InitialSize=32 RemainingSize=32 "
            r"Capacity=64\n?",
            built.stdout,
        )
        self.assertIsNotNone(build_match, built.stdout)
        assert build_match is not None
        partial_size = int(build_match.group(2))
        self.assertEqual(index.stat().st_size, partial_size)
        partial_before = (sha256(index), sha256(index_sidecar))

        queried = self.run_command(
            *self.hnsw_query_command(
                initial, remaining, split_sidecar, index, index_sidecar
            )
        )
        self.assertEqual(queried.returncode, 0, queried.stdout + queried.stderr)
        lines = [line for line in queried.stdout.splitlines() if line.strip()]
        self.assertEqual(len(lines), 8, queried.stdout)
        self.assertRegex(
            lines[0],
            r"^\[DynamicHNSW\]\[Insert\] InsertTimeMs=[0-9.]+ "
            r"InsertQPS=[0-9.]+ InsertedCount=32$",
        )
        expected_ratios = (
            "1.0000",
            "2.0000",
            "4.0000",
            "8.0000",
            "16.0000",
            "32.0000",
            "64.0000",
        )
        observed_ratios: list[str] = []
        for line in lines[1:]:
            match = re.fullmatch(
                r"\[DynamicHNSW\]\[Query\] RangeRatio=([0-9.]+) "
                r"QueryRecall=([0-9.]+) QueryQPS=([0-9.]+) "
                r"QueryLatencyMs=([0-9.]+) PartialIndexSizeBytes=(\d+) "
                r"AvgCandidateCount=([0-9.]+) "
                r"AvgReturnedAfterFilter=([0-9.]+) IncompleteQueryCount=(\d+)",
                line,
            )
            self.assertIsNotNone(match, line)
            assert match is not None
            (
                ratio,
                recall,
                _qps,
                _latency,
                size,
                candidates,
                returned,
                incomplete,
            ) = match.groups()
            observed_ratios.append(ratio)
            self.assertGreaterEqual(float(recall), 0.0)
            self.assertLessEqual(float(recall), 1.0)
            self.assertEqual(int(size), partial_size)
            self.assertLessEqual(float(candidates), 16.0)
            self.assertLessEqual(float(returned), float(QUERY_K))
            self.assertLessEqual(int(incomplete), QUERY_COUNT)
        self.assertEqual(tuple(observed_ratios), expected_ratios)
        self.assertEqual(
            split_before,
            (sha256(initial), sha256(remaining), sha256(split_sidecar)),
        )
        self.assertEqual(partial_before, (sha256(index), sha256(index_sidecar)))

    def test_dynamic_hnsw_rejects_split_sidecar_from_another_split(self) -> None:
        initial, remaining, split_sidecar = self.create_split("first", 2025)
        _, _, other_sidecar = self.create_split("second", 2026)
        index = self.root / "partial.hnsw"
        index_sidecar = self.root / "partial.hnsw.phase51.config"
        built = self.run_command(
            *self.hnsw_builder_command(
                initial, remaining, split_sidecar, index, index_sidecar
            )
        )
        self.assertEqual(built.returncode, 0, built.stdout + built.stderr)
        queried = self.run_command(
            *self.hnsw_query_command(
                initial, remaining, other_sidecar, index, index_sidecar
            )
        )
        self.assertNotEqual(queried.returncode, 0)
        self.assertRegex(
            (queried.stdout + queried.stderr).lower(), r"split|sidecar|sha256|path"
        )

    def test_dynamic_primary_dsg_build_insert_and_query(self) -> None:
        initial, remaining, split_sidecar = self.create_split()
        index = self.root / "partial-primary.dsg"
        index_sidecar = self.root / "partial-primary.dsg.phase51.config"
        built = self.run_command(
            *self.primary_dsg_builder_command(
                initial, remaining, split_sidecar, index, index_sidecar
            )
        )
        self.assertEqual(built.returncode, 0, built.stdout + built.stderr)
        build_match = re.fullmatch(
            r"\[DynamicPrimaryDSG\]\[Build\] BuildTimeMs=([0-9.]+) "
            r"PartialIndexSizeBytes=(\d+) InitialSize=32 RemainingSize=32\n?",
            built.stdout,
        )
        self.assertIsNotNone(build_match, built.stdout)
        assert build_match is not None
        partial_size = int(build_match.group(2))
        before = (sha256(index), sha256(index_sidecar))

        queried = self.run_command(
            *self.primary_dsg_query_command(
                initial, remaining, split_sidecar, index, index_sidecar
            )
        )
        self.assertEqual(queried.returncode, 0, queried.stdout + queried.stderr)
        lines = [line for line in queried.stdout.splitlines() if line.strip()]
        self.assertEqual(len(lines), 8, queried.stdout)
        self.assertRegex(
            lines[0],
            r"^\[DynamicPrimaryDSG\]\[Insert\] InsertTimeMs=[0-9.]+ "
            r"InsertQPS=[0-9.]+ InsertedCount=32$",
        )
        expected_ratios = (
            "1.0000", "2.0000", "4.0000", "8.0000",
            "16.0000", "32.0000", "64.0000",
        )
        observed_ratios: list[str] = []
        for line in lines[1:]:
            match = re.fullmatch(
                r"\[DynamicPrimaryDSG\]\[Query\] RangeRatio=([0-9.]+) "
                r"QueryRecall=([0-9.]+) QueryQPS=([0-9.]+) "
                r"QueryLatencyMs=([0-9.]+) PartialIndexSizeBytes=(\d+) "
                r"AvgCandidateCount=([0-9.]+) "
                r"AvgReturnedAfterFilter=([0-9.]+) IncompleteQueryCount=(\d+)",
                line,
            )
            self.assertIsNotNone(match, line)
            assert match is not None
            ratio, recall, _qps, _latency, size, candidates, returned, incomplete = match.groups()
            observed_ratios.append(ratio)
            self.assertGreaterEqual(float(recall), 0.0)
            self.assertLessEqual(float(recall), 1.0)
            self.assertEqual(int(size), partial_size)
            self.assertLessEqual(float(candidates), 16.0)
            self.assertLessEqual(float(returned), float(QUERY_K))
            self.assertLessEqual(int(incomplete), QUERY_COUNT)
        self.assertEqual(tuple(observed_ratios), expected_ratios)
        self.assertEqual(before, (sha256(index), sha256(index_sidecar)))

    def test_dynamic_primary_dsg_rejects_wrong_initial_split(self) -> None:
        initial, remaining, split_sidecar = self.create_split("first", 2025)
        other_initial, other_remaining, other_sidecar = self.create_split(
            "second", 2026
        )
        index = self.root / "partial-primary.dsg"
        index_sidecar = self.root / "partial-primary.dsg.phase51.config"
        built = self.run_command(
            *self.primary_dsg_builder_command(
                initial, remaining, split_sidecar, index, index_sidecar
            )
        )
        self.assertEqual(built.returncode, 0, built.stdout + built.stderr)
        queried = self.run_command(
            *self.primary_dsg_query_command(
                other_initial,
                other_remaining,
                other_sidecar,
                index,
                index_sidecar,
            )
        )
        self.assertNotEqual(queried.returncode, 0)
        self.assertRegex(
            (queried.stdout + queried.stderr).lower(), r"split|initial|sha256|label"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split-generator", required=True, type=pathlib.Path)
    parser.add_argument("--cell-builder", required=True, type=pathlib.Path)
    parser.add_argument("--cell-query", required=True, type=pathlib.Path)
    parser.add_argument("--exact-scan", required=True, type=pathlib.Path)
    parser.add_argument("--hnsw-builder", required=True, type=pathlib.Path)
    parser.add_argument("--hnsw-query", required=True, type=pathlib.Path)
    parser.add_argument("--primary-dsg-builder", required=True, type=pathlib.Path)
    parser.add_argument("--primary-dsg-query", required=True, type=pathlib.Path)
    args, unittest_args = parser.parse_known_args()
    Phase51DynamicBaselinesCliTest.split_generator = args.split_generator
    Phase51DynamicBaselinesCliTest.cell_builder = args.cell_builder
    Phase51DynamicBaselinesCliTest.cell_query = args.cell_query
    Phase51DynamicBaselinesCliTest.exact_scan = args.exact_scan
    Phase51DynamicBaselinesCliTest.hnsw_builder = args.hnsw_builder
    Phase51DynamicBaselinesCliTest.hnsw_query = args.hnsw_query
    Phase51DynamicBaselinesCliTest.primary_dsg_builder = args.primary_dsg_builder
    Phase51DynamicBaselinesCliTest.primary_dsg_query = args.primary_dsg_query
    unittest.main(argv=[__file__, *unittest_args])


if __name__ == "__main__":
    main()
