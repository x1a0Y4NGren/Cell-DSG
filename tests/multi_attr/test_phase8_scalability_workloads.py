#!/usr/bin/env python3
"""Contracts for Phase 8 scaled RANGE templates and shared workloads."""

import argparse
import hashlib
import importlib.util
import json
import os
import random
import stat
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np


ATTR_MAGIC = 0x41545452
ATTR_VERSION = 1
RANGE_MAGIC = 0x4D415247
RATIOS = (0.01, 0.08, 0.64)
QUERY_COUNT = 1200


def load_module():
    spec = importlib.util.spec_from_file_location(
        "prepare_phase8_scalability_workloads", ARGS.preparer
    )
    if spec is None or spec.loader is None:
        raise AssertionError("unable to load workload preparer")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def write_vectors(path: Path, rows: list[tuple[float, ...]]) -> None:
    dimension = len(rows[0])
    with path.open("wb") as output:
        output.write(struct.pack("<II", len(rows), dimension))
        for row in rows:
            output.write(struct.pack(f"<{dimension}f", *row))


def write_attributes(path: Path, rows: list[tuple[int, int, int]]) -> None:
    with path.open("wb") as output:
        output.write(struct.pack("<IIQI", ATTR_MAGIC, ATTR_VERSION, len(rows), 3))
        for row in rows:
            output.write(struct.pack("<3i", *row))


def write_ranges(path: Path, predicates: np.ndarray) -> None:
    path.write_bytes(
        struct.pack(
            "<IIII", RANGE_MAGIC, 1, predicates.shape[0], predicates.shape[1]
        )
        + predicates.astype("<i4", copy=False).tobytes()
    )


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_writable(root: Path) -> None:
    if not root.exists():
        return
    for candidate in root.rglob("*"):
        if candidate.is_file():
            candidate.chmod(candidate.stat().st_mode | stat.S_IWUSR)


class Fixture:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.dataset = root / "dataset"
        self.scale = self.dataset / "100"
        self.frozen = root / "frozen"
        self.output = root / "output"
        self.dataset.mkdir()
        self.scale.mkdir()
        self.frozen.mkdir()

        data = self.scale / "data.bin"
        query = self.dataset / "query.bin"
        attributes = self.scale / "attributes.bin"
        write_vectors(
            data,
            [(float(label), float(label * 2)) for label in range(100)],
        )
        write_vectors(
            query,
            [(float(query_id % 100), float((query_id * 7) % 100))
             for query_id in range(QUERY_COUNT)],
        )
        rng = random.Random(2025)
        write_attributes(
            attributes,
            [(label, rng.randint(0, 99_999), rng.randint(0, 99_999))
             for label in range(100)],
        )

        self.initial = self.scale / "initial_labels.bin"
        self.remaining = self.scale / "remaining_labels.bin"
        self.sidecar = self.scale / "dynamic_split.txt"
        completed = subprocess.run(
            [
                ARGS.split_generator,
                "-N", "100",
                "-seed", "2025",
                "-initial_size", "25",
                "-initial_labels_path", str(self.initial),
                "-remaining_labels_path", str(self.remaining),
                "-sidecar_path", str(self.sidecar),
            ],
            text=True,
            capture_output=True,
            check=False,
        )
        if completed.returncode:
            raise AssertionError(completed.stderr)

        for ratio, width in ((0.01, 1), (0.08, 8), (0.64, 64)):
            predicates = np.empty((QUERY_COUNT, 3, 2), dtype=np.int32)
            maximum_lower = 100 - width
            for query_id in range(QUERY_COUNT):
                lower = query_id % (maximum_lower + 1)
                upper = lower + width - 1
                predicates[query_id] = (
                    (round(lower * 99_999 / 99), round(upper * 99_999 / 99)),
                    (0, 99_999),
                    (0, 99_999),
                )
            write_ranges(
                self.frozen /
                f"range_{round(ratio * 100):02d}pct_top10_q1200_N100000_A3_ranges.bin",
                predicates,
            )

        artifacts = {
            "data": data,
            "attributes": attributes,
            "initial_labels": self.initial,
            "remaining_labels": self.remaining,
            "dynamic_split": self.sidecar,
        }
        manifest = {
            "format_version": 1,
            "count": 100,
            "dimension": 2,
            "source_sha256": "a" * 64,
            "internal_source_sha256": "b" * 64,
            "schedule": {
                "initial_size": 25,
                "batch_size": 5,
                "split_seed": 2025,
            },
            "common_query": {"bytes": query.stat().st_size, "sha256": digest(query)},
            "artifacts": {
                name: {"bytes": path.stat().st_size, "sha256": digest(path)}
                for name, path in artifacts.items()
            },
        }
        (self.scale / "scale_manifest.json").write_text(
            json.dumps(manifest), encoding="utf-8"
        )

    def command(self) -> list[str]:
        return [
            ARGS.python,
            ARGS.preparer,
            "--dataset-root", str(self.dataset),
            "--frozen-ranges-root", str(self.frozen),
            "--auditor", ARGS.auditor,
            "--generator", ARGS.generator,
            "--output", str(self.output),
            "--scale-spec", "100:25:5",
        ]


class Phase8ScalabilityWorkloadTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.module = load_module()

    def test_scaled_a0_always_comes_from_100k_and_other_dimensions_stay_frozen(self) -> None:
        frozen = np.array([[[12_345, 45_678], [7, 11], [13, 17]]], dtype=np.int32)
        scaled_250 = self.module.scale_frozen_ranges(frozen, 250_000)
        scaled_500 = self.module.scale_frozen_ranges(frozen, 500_000)
        self.assertEqual(
            int(scaled_500[0, 0, 0]),
            self.module.map_a0_bound(int(frozen[0, 0, 0]), 500_000),
        )
        self.assertNotEqual(
            int(scaled_500[0, 0, 0]),
            self.module.map_a0_bound(int(scaled_250[0, 0, 0]), 500_000),
        )
        np.testing.assert_array_equal(scaled_500[:, 1:, :], frozen[:, 1:, :])

    def test_manifest_requires_initial_plus_fifteen_checkpoints(self) -> None:
        path = Path(tempfile.mkstemp(prefix="bad-prefixes-", suffix=".odgt")[1])
        try:
            path.write_bytes(
                struct.pack(
                    "<IIQIIIIIIIIQ",
                    0x5447444F, 1, 100, 2, 3, 1200, 1000, 200, 10, 3, 4, 0,
                )
                + struct.pack("<3d", *RATIOS)
                + struct.pack("<4Q", 25, 30, 35, 40)
            )
            with self.assertRaisesRegex(ValueError, "checkpoint set"):
                self.module.validate_odgt(
                    path, scale_n=100, initial_size=25, batch_size=5,
                    expected_batches=15,
                )
        finally:
            path.unlink(missing_ok=True)

    def test_selectivity_validation_recomputes_counteligible_and_nearest_count(self) -> None:
        attributes = np.array(
            [[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0], [4, 0, 0]],
            dtype=np.int32,
        )
        ranges = {"0.64": np.array([[[0, 2], [0, 0], [0, 0]]], dtype=np.int32)}
        rows = [{
            "target_ratio": "0.64", "query_id": "0", "target_count": "3",
            "actual_count": "3", "absolute_error": "0", "relative_error": "0",
            "eligible_fraction": "0.6", "a0_lower": "0", "a0_upper": "2",
        }]
        validated = self.module.validate_selectivity_rows(
            attributes, ranges, rows, query_count=1, ratios=(0.64,)
        )
        self.assertEqual(validated[0]["actual_count"], 3)
        broken = [dict(rows[0], actual_count="2")]
        with self.assertRaisesRegex(ValueError, "CountEligible"):
            self.module.validate_selectivity_rows(
                attributes, ranges, broken, query_count=1, ratios=(0.64,)
            )

    def test_selectivity_rejects_non_nearest_count_after_a1_is_fixed(self) -> None:
        attributes = np.array(
            [[0, 0, 0], [1, 0, 0], [2, 0, 1],
             [3, 1, 0], [4, 1, 1], [5, 0, 0]],
            dtype=np.int32,
        )
        nearest = {"0.64": np.array([[[0, 4], [0, 0], [0, 1]]], dtype=np.int32)}
        nearest_rows = [{
            "target_ratio": "0.64", "query_id": "0", "target_count": "4",
            "actual_count": "3", "absolute_error": "1", "relative_error": "0.25",
            "eligible_fraction": "0.5", "a0_lower": "0", "a0_upper": "4",
        }]
        self.module.validate_selectivity_rows(
            attributes, nearest, nearest_rows, query_count=1, ratios=(0.64,)
        )

        non_nearest = {"0.64": np.array([[[0, 4], [0, 0], [0, 0]]], dtype=np.int32)}
        rows = [{
            "target_ratio": "0.64", "query_id": "0", "target_count": "4",
            "actual_count": "2", "absolute_error": "2", "relative_error": "0.5",
            "eligible_fraction": str(2 / 6), "a0_lower": "0", "a0_upper": "4",
        }]
        with self.assertRaisesRegex(ValueError, "nearest-achievable"):
            self.module.validate_selectivity_rows(
                attributes, non_nearest, rows, query_count=1, ratios=(0.64,)
            )

    def test_selectivity_nearest_search_never_uses_an_empty_a2_interval(self) -> None:
        attributes = np.array(
            [[label, 0, 7] for label in range(5)], dtype=np.int32
        )
        ranges = {"0.40": np.array([[[0, 4], [0, 0], [7, 7]]], dtype=np.int32)}
        rows = [{
            "target_ratio": "0.40", "query_id": "0", "target_count": "2",
            "actual_count": "5", "absolute_error": "3", "relative_error": "1.5",
            "eligible_fraction": "1.0", "a0_lower": "0", "a0_upper": "4",
        }]
        self.module.validate_selectivity_rows(
            attributes, ranges, rows, query_count=1, ratios=(0.40,)
        )

    def test_query_split_must_be_disjoint_and_complete(self) -> None:
        self.module.validate_query_split({
            "test_query_ids": list(range(1000)),
            "validation_query_ids": list(range(1000, 1200)),
        })
        with self.assertRaisesRegex(ValueError, "query split"):
            self.module.validate_query_split({
                "test_query_ids": list(range(1000)),
                "validation_query_ids": list(range(999, 1199)),
            })

    def test_checksum_validation_detects_mutation_and_incomplete_shared_directory(self) -> None:
        with tempfile.TemporaryDirectory(prefix="phase8-immutable-") as temp:
            root = Path(temp)
            artifact = root / "artifact.bin"
            artifact.write_bytes(b"exact")
            catalog = self.module.checksum_tree(root)
            self.module.validate_payload_catalog(root, catalog)
            artifact.write_bytes(b"mutated")
            with self.assertRaisesRegex(ValueError, "mismatch"):
                self.module.validate_payload_catalog(root, catalog)

            incomplete = root / "shared"
            incomplete.mkdir()
            (incomplete / "partial").write_text("partial", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "incomplete shared directory"):
                self.module.validate_existing_shared(incomplete, {"scale_n": 100})

            identity = {"scale_n": 100}
            catalog = self.module.checksum_tree(incomplete)
            (incomplete / "checksums.json").write_text(
                json.dumps(catalog), encoding="utf-8"
            )
            (incomplete / "completion_status.json").write_text(
                json.dumps({
                    "completion_status": "SUCCESS",
                    "identity": identity,
                    "checksum_catalog_sha256": digest(incomplete / "checksums.json"),
                }),
                encoding="utf-8",
            )
            for path in incomplete.iterdir():
                path.chmod(path.stat().st_mode & ~stat.S_IWUSR)
            with self.assertRaisesRegex(ValueError, "incomplete shared directory"):
                self.module.validate_existing_shared(incomplete, identity)
            make_writable(incomplete)

    def test_end_to_end_publishes_complete_immutable_shared_workload(self) -> None:
        with tempfile.TemporaryDirectory(prefix="phase8-workloads-") as temp:
            fixture = Fixture(Path(temp))
            try:
                completed = subprocess.run(
                    fixture.command(), text=True, capture_output=True, check=False
                )
                self.assertEqual(
                    completed.returncode, 0,
                    completed.stderr + "\nstdout:\n" + completed.stdout,
                )
                shared = fixture.output / "shared_workloads" / "100"
                workload = json.loads(
                    (shared / "workload_manifest.json").read_text(encoding="utf-8")
                )
                self.assertEqual(workload["used_query_count"], 1200)
                self.assertEqual(workload["test_query_ids"], list(range(1000)))
                self.assertEqual(
                    workload["validation_query_ids"], list(range(1000, 1200))
                )
                groundtruth = json.loads(
                    (shared / "groundtruth_manifest.json").read_text(encoding="utf-8")
                )
                self.assertEqual(groundtruth["prefix_count"], 16)
                self.assertEqual(groundtruth["record_count"], 57_600)
                self.assertEqual(groundtruth["predicate_count"], 3_600)
                self.assertEqual(groundtruth["counteligible_recomputations"], 3_600)
                self.assertEqual(
                    groundtruth["range_sha256"], workload["range_sha256"]
                )
                completion = json.loads(
                    (shared / "completion_status.json").read_text(encoding="utf-8")
                )
                self.assertEqual(completion["completion_status"], "SUCCESS")
                catalog = json.loads(
                    (shared / "checksums.json").read_text(encoding="utf-8")
                )
                self.module.validate_payload_catalog(shared, catalog)
                self.assertFalse(
                    bool((shared / "online_groundtruth.odgt").stat().st_mode & stat.S_IWUSR)
                )
                self.assertEqual(
                    len((fixture.output / "query_selectivity_summary.csv").read_text().splitlines()),
                    7,
                )
                self.assertEqual(
                    len((fixture.output / "a0_fraction_summary.csv").read_text().splitlines()),
                    7,
                )
                self.assertEqual(
                    len((fixture.output / "cell_occupancy_by_scale.csv").read_text().splitlines()),
                    3,
                )
            finally:
                make_writable(fixture.output)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--preparer", required=True)
    parser.add_argument("--auditor", required=True)
    parser.add_argument("--generator", required=True)
    parser.add_argument("--split-generator", required=True)
    parser.add_argument("--python", default=sys.executable)
    return parser.parse_args()


if __name__ == "__main__":
    ARGS = parse_args()
    unittest.main(argv=["test_phase8_scalability_workloads.py"])
