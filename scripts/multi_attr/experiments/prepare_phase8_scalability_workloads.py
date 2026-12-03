#!/usr/bin/env python3
"""Prepare directly scaled Phase 8 RANGE templates and exact shared workloads."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np


THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from phase8_scalability_common import (  # noqa: E402
    SCALES,
    ScaleConfig,
    atomic_json,
    checksum_tree,
    map_a0_bound,
    sha256_file,
    validate_checksum_tree,
)
from run_phase8_distribution_preflight import (  # noqa: E402
    eligible_counts,
    occupancy_summary,
    read_attributes,
    read_csv,
    read_ranges,
    summarize,
    write_ranges,
)


RATIOS = (0.01, 0.08, 0.64)
QUERY_COUNT = 1200
TEST_QUERY_COUNT = 1000
VALIDATION_QUERY_COUNT = 200
QUERY_K = 10
EXPECTED_BATCHES = 15
EXPECTED_PREFIX_COUNT = EXPECTED_BATCHES + 1
EXPECTED_RECORD_COUNT = EXPECTED_PREFIX_COUNT * len(RATIOS) * QUERY_COUNT
CONTROL_FILES = {"checksums.json", "completion_status.json"}


class WorkloadPreparationError(RuntimeError):
    """A scale input or generated workload violates the frozen protocol."""


@dataclass(frozen=True)
class ScaleInput:
    config: ScaleConfig
    directory: Path
    data: Path
    query: Path
    attributes: Path
    initial: Path
    remaining: Path
    sidecar: Path
    manifest: dict


def _ratio_key(ratio: float) -> str:
    return f"{ratio:.2f}"


def _range_filename(ratio: float, n: int) -> str:
    return (
        f"range_{int(round(ratio * 100)):02d}pct_top{QUERY_K}_"
        f"q{QUERY_COUNT}_N{n}_A3_ranges.bin"
    )


def _read_json(path: Path) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"invalid JSON: {path}: {error}") from error
    if not isinstance(value, dict):
        raise ValueError(f"JSON root must be an object: {path}")
    return value


def _parse_scale_spec(value: str | None) -> tuple[ScaleConfig, ...]:
    if value is None:
        return SCALES
    scales: list[ScaleConfig] = []
    for item in value.split(","):
        pieces = item.split(":")
        if len(pieces) != 3:
            raise ValueError("scale-spec entries must be N:INITIAL:BATCH")
        try:
            n, initial, batch = (int(piece) for piece in pieces)
        except ValueError as error:
            raise ValueError("scale-spec entries must use integers") from error
        if n <= 1 or initial <= 0 or batch <= 0 or initial + EXPECTED_BATCHES * batch != n:
            raise ValueError("scale-spec must encode initial plus exactly fifteen batches")
        scales.append(ScaleConfig(n, str(n), initial, batch))
    if not scales or len({scale.n for scale in scales}) != len(scales):
        raise ValueError("scale-spec must contain unique scales")
    return tuple(scales)


def scale_frozen_ranges(predicates: np.ndarray, n: int) -> np.ndarray:
    """Map a0 directly from the frozen 100K template and preserve a1/a2."""
    if predicates.ndim != 3 or predicates.shape[1:] != (3, 2):
        raise ValueError("frozen RANGE predicates must have shape (Q, 3, 2)")
    scaled = predicates.copy()
    scaled[:, 0, 0] = [map_a0_bound(int(value), n) for value in predicates[:, 0, 0]]
    scaled[:, 0, 1] = [map_a0_bound(int(value), n) for value in predicates[:, 0, 1]]
    if np.any(scaled[:, 0, 0] > scaled[:, 0, 1]):
        raise ValueError("scaled a0 lower bound exceeds upper bound")
    if np.any(scaled[:, 0, 0] < 0) or np.any(scaled[:, 0, 1] >= n):
        raise ValueError("scaled a0 bound is outside the target scale")
    if not np.array_equal(scaled[:, 1:, :], predicates[:, 1:, :]):
        raise AssertionError("RANGE scaling changed a1/a2")
    return scaled


def _artifact_matches(path: Path, metadata: object, name: str) -> None:
    if not isinstance(metadata, dict) or set(metadata) != {"bytes", "sha256"}:
        raise ValueError(f"invalid scale manifest metadata for {name}")
    if not path.is_file():
        raise ValueError(f"missing scale artifact: {path}")
    if metadata["bytes"] != path.stat().st_size or metadata["sha256"] != sha256_file(path):
        raise ValueError(f"scale manifest mismatch for {name}")


def load_scale_input(dataset_root: Path, config: ScaleConfig) -> ScaleInput:
    directory = dataset_root / config.slug
    manifest = _read_json(directory / "scale_manifest.json")
    schedule = manifest.get("schedule")
    if (
        manifest.get("format_version") != 1
        or manifest.get("count") != config.n
        or not isinstance(schedule, dict)
        or schedule.get("initial_size") != config.initial_size
        or schedule.get("batch_size") != config.batch_size
        or schedule.get("split_seed") != 2025
    ):
        raise ValueError(f"scale manifest identity mismatch: {config.slug}")
    paths = {
        "data": directory / "data.bin",
        "attributes": directory / "attributes.bin",
        "initial_labels": directory / "initial_labels.bin",
        "remaining_labels": directory / "remaining_labels.bin",
        "dynamic_split": directory / "dynamic_split.txt",
    }
    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, dict):
        raise ValueError(f"scale manifest lacks artifacts: {config.slug}")
    for name, path in paths.items():
        _artifact_matches(path, artifacts.get(name), name)
    query = dataset_root / "query.bin"
    _artifact_matches(query, manifest.get("common_query"), "common_query")
    values = read_attributes(paths["attributes"])
    if values.shape != (config.n, 3) or not np.array_equal(
        values[:, 0], np.arange(config.n, dtype=np.int32)
    ):
        raise ValueError(f"scale attributes do not have a0=label: {config.slug}")
    return ScaleInput(
        config,
        directory,
        paths["data"],
        query,
        paths["attributes"],
        paths["initial_labels"],
        paths["remaining_labels"],
        paths["dynamic_split"],
        manifest,
    )


def _discover_frozen_ranges(root: Path) -> dict[str, np.ndarray]:
    discovered: dict[str, np.ndarray] = {}
    for ratio in RATIOS:
        token = f"range_{int(round(ratio * 100)):02d}pct_"
        candidates = [path for path in root.rglob("*_ranges.bin") if token in path.name]
        if len(candidates) != 1:
            raise ValueError(f"frozen RANGE set must contain one {_ratio_key(ratio)} artifact")
        if "N100000" not in candidates[0].name:
            raise ValueError("frozen RANGE template is not the 100K source")
        predicates = read_ranges(candidates[0])
        if predicates.shape != (QUERY_COUNT, 3, 2):
            raise ValueError("frozen RANGE set must contain three ratios x 1200 predicates")
        discovered[_ratio_key(ratio)] = predicates
    return discovered


def _same_tree(left: Path, right: Path) -> bool:
    return checksum_tree(left) == checksum_tree(right)


def _publish_or_match(staging: Path, destination: Path, label: str) -> Path:
    if os.path.lexists(destination):
        if destination.is_symlink() or not destination.is_dir():
            raise ValueError(f"{label} destination is not a regular directory")
        if not _same_tree(staging, destination):
            raise ValueError(f"existing {label} differs from deterministic staging")
        shutil.rmtree(staging)
        return destination
    os.replace(staging, destination)
    return destination


def prepare_scaled_templates(
    root: Path, scales: Sequence[ScaleConfig], frozen: dict[str, np.ndarray]
) -> dict[str, Path]:
    root.mkdir(parents=True, exist_ok=True)
    result: dict[str, Path] = {}
    for scale in scales:
        staging = Path(tempfile.mkdtemp(prefix=f".{scale.slug}.staging.", dir=root))
        try:
            for ratio in RATIOS:
                write_ranges(
                    staging / _range_filename(ratio, scale.n),
                    scale_frozen_ranges(frozen[_ratio_key(ratio)], scale.n),
                )
            result[scale.slug] = _publish_or_match(
                staging, root / scale.slug, "scaled-template"
            )
            staging = None
        finally:
            if staging is not None:
                shutil.rmtree(staging, ignore_errors=True)
    return result


def _run(command: list[str], label: str) -> subprocess.CompletedProcess[str]:
    completed = subprocess.run(command, text=True, capture_output=True, check=False)
    if completed.returncode != 0:
        raise WorkloadPreparationError(
            f"{label} failed ({completed.returncode})\n"
            f"stdout:\n{completed.stdout}\nstderr:\n{completed.stderr}"
        )
    return completed


def run_auditor(
    auditor: Path, scale_input: ScaleInput, template_dir: Path, audit_root: Path
) -> Path:
    audit_root.mkdir(parents=True, exist_ok=True)
    scale = scale_input.config
    staging = Path(tempfile.mkdtemp(prefix=f".{scale.slug}.staging.", dir=audit_root))
    try:
        _run(
            [
                str(auditor),
                "-attrs_path", str(scale_input.attributes),
                "-initial_labels_path", str(scale_input.initial),
                "-remaining_labels_path", str(scale_input.remaining),
                "-segments", "4",
                "-threshold", "64",
                "-batch_size", str(scale.batch_size),
                "-query_count", str(QUERY_COUNT),
                "-query_k", str(QUERY_K),
                "-seed", "2025",
                "-occupancy_output", str(staging / "cell_occupancy.csv"),
                "-promotion_output", str(staging / "promotion_potential.csv"),
                "-selectivity_output", str(staging / "query_selectivity.csv"),
                "-ranges_dir", str(staging / "ranges"),
                "-frozen_ranges_dir", str(template_dir),
            ],
            f"production distribution auditor for {scale.slug}",
        )
        destination = _publish_or_match(staging, audit_root / scale.slug, "audit")
        staging = None
        return destination
    finally:
        if staging is not None:
            shutil.rmtree(staging, ignore_errors=True)


def _ranges_by_ratio(root: Path, n: int) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    arrays: dict[str, np.ndarray] = {}
    hashes: dict[str, str] = {}
    for ratio in RATIOS:
        path = root / _range_filename(ratio, n)
        predicates = read_ranges(path)
        if predicates.shape != (QUERY_COUNT, 3, 2):
            raise ValueError("auditor did not emit three ratios x 1200 predicates")
        key = _ratio_key(ratio)
        arrays[key] = predicates
        hashes[key] = sha256_file(path)
    return arrays, hashes


def _best_contiguous_a2_error(
    attributes: np.ndarray, predicate: np.ndarray, target: int
) -> int:
    fixed = (
        (attributes[:, 0] >= predicate[0, 0])
        & (attributes[:, 0] <= predicate[0, 1])
        & (attributes[:, 1] >= predicate[1, 0])
        & (attributes[:, 1] <= predicate[1, 1])
    )
    a2_values = attributes[fixed, 2]
    if a2_values.size == 0:
        raise ValueError("fixed a0/a1 interval contains no labels")
    _, masses = np.unique(a2_values, return_counts=True)
    left = 0
    count = 0
    best_error: int | None = None
    for right, mass in enumerate(masses.tolist()):
        count += int(mass)
        while left <= right and count > target:
            error = count - target
            best_error = error if best_error is None else min(best_error, error)
            count -= int(masses[left])
            left += 1
        if left <= right:
            error = target - count
            best_error = error if best_error is None else min(best_error, error)
    if best_error is None:
        raise AssertionError("contiguous a2 search considered no interval")
    return best_error


def validate_selectivity_rows(
    attributes: np.ndarray,
    ranges_by_ratio: dict[str, np.ndarray],
    rows: list[dict[str, str]],
    *,
    query_count: int = QUERY_COUNT,
    ratios: Sequence[float] = RATIOS,
) -> list[dict[str, object]]:
    """Recompute CountEligible and reconcile every production-auditor row."""
    expected_keys = {
        (_ratio_key(ratio), query_id)
        for ratio in ratios
        for query_id in range(query_count)
    }
    indexed: dict[tuple[str, int], dict[str, str]] = {}
    for row in rows:
        try:
            key = (f"{float(row['target_ratio']):.2f}", int(row["query_id"]))
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("invalid selectivity row identity") from error
        if key in indexed:
            raise ValueError(f"duplicate selectivity row: {key}")
        indexed[key] = row
    if set(indexed) != expected_keys:
        raise ValueError("selectivity rows do not cover three ratios x 1200 predicates")

    validated: list[dict[str, object]] = []
    n = attributes.shape[0]
    for ratio in ratios:
        ratio_key = _ratio_key(ratio)
        predicates = ranges_by_ratio.get(ratio_key)
        if predicates is None or predicates.shape != (query_count, attributes.shape[1], 2):
            raise ValueError(f"missing RANGE predicates for {ratio_key}")
        recomputed = eligible_counts(attributes, predicates)
        target = min(n, max(1, int(math.floor(ratio * n + 0.5))))
        for query_id, actual in enumerate(recomputed.tolist()):
            row = indexed[(ratio_key, query_id)]
            try:
                recorded_target = int(row["target_count"])
                recorded_actual = int(row["actual_count"])
                absolute_error = int(row["absolute_error"])
                relative_error = float(row["relative_error"])
                eligible_fraction = float(row["eligible_fraction"])
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError("invalid selectivity numeric value") from error
            if recorded_actual != actual:
                raise ValueError(
                    f"CountEligible equality failed for {ratio_key}/{query_id}"
                )
            if recorded_target != target or absolute_error != abs(actual - target):
                raise ValueError("nearest-achievable count accounting mismatch")
            predicate = predicates[query_id]
            best_error = _best_contiguous_a2_error(attributes, predicate, target)
            if absolute_error != best_error:
                raise ValueError(
                    "nearest-achievable count is not optimal for fixed a0/a1"
                )
            a0_lower = int(predicate[0, 0])
            a0_upper = int(predicate[0, 1])
            expected_relative = absolute_error / target if target else 0.0
            if not math.isclose(relative_error, expected_relative, rel_tol=0.0, abs_tol=1e-9):
                raise ValueError("relative selectivity error mismatch")
            if not math.isclose(eligible_fraction, actual / n, rel_tol=0.0, abs_tol=1e-9):
                raise ValueError("eligible fraction mismatch")
            for dimension in range(attributes.shape[1]):
                for endpoint, suffix in ((0, "lower"), (1, "upper")):
                    field = f"a{dimension}_{suffix}"
                    if field in row and int(row[field]) != int(predicates[query_id, dimension, endpoint]):
                        raise ValueError("selectivity CSV RANGE bounds mismatch")
            validated.append({
                "target_ratio": ratio_key,
                "query_id": query_id,
                "split": "test" if query_id < TEST_QUERY_COUNT else "validation",
                "target_count": target,
                "actual_count": actual,
                "absolute_error": absolute_error,
                "eligible_fraction": actual / n,
                "selection": "exact" if absolute_error == 0 else "nearest_achievable",
                "a0_lower": a0_lower,
                "a0_upper": a0_upper,
            })
    return validated


def validate_query_split(document: dict) -> None:
    test = document.get("test_query_ids")
    validation = document.get("validation_query_ids")
    if (
        test != list(range(TEST_QUERY_COUNT))
        or validation != list(range(TEST_QUERY_COUNT, QUERY_COUNT))
        or set(test).intersection(validation)
        or sorted([*test, *validation]) != list(range(QUERY_COUNT))
    ):
        raise ValueError("query split is not disjoint and complete")


def _read_exact(source, size: int, context: str) -> bytes:
    value = source.read(size)
    if len(value) != size:
        raise ValueError(f"truncated ODGT {context}")
    return value


def validate_odgt(
    path: Path,
    *,
    scale_n: int,
    initial_size: int,
    batch_size: int,
    expected_batches: int = EXPECTED_BATCHES,
) -> dict[str, object]:
    """Validate the complete ODGT Cartesian product without loading it in memory."""
    header_struct = struct.Struct("<IIQIIIIIIIIQ")
    record_struct = struct.Struct("<IIdQQI")
    result_struct = struct.Struct("<if")
    with path.open("rb") as source:
        header = header_struct.unpack(_read_exact(source, header_struct.size, "header"))
        (
            magic, version, point_count, vector_dim, attr_dim, query_count,
            test_count, validation_count, topk, ratio_count, prefix_count,
            record_count,
        ) = header
        ratios = list(struct.unpack(
            f"<{ratio_count}d", _read_exact(source, ratio_count * 8, "ratios")
        ))
        prefixes = list(struct.unpack(
            f"<{prefix_count}Q", _read_exact(source, prefix_count * 8, "prefixes")
        ))
        expected_prefixes = [
            initial_size + batch_size * index for index in range(expected_batches + 1)
        ]
        if prefixes != expected_prefixes:
            raise ValueError(
                f"ODGT checkpoint set mismatch: {prefixes} != {expected_prefixes}"
            )
        expected_records = len(expected_prefixes) * len(RATIOS) * QUERY_COUNT
        if (
            magic != 0x5447444F
            or version != 1
            or point_count != scale_n
            or vector_dim == 0
            or attr_dim != 3
            or query_count != QUERY_COUNT
            or test_count != TEST_QUERY_COUNT
            or validation_count != VALIDATION_QUERY_COUNT
            or topk != QUERY_K
            or ratios != list(RATIOS)
            or prefix_count != expected_batches + 1
            or record_count != expected_records
        ):
            raise ValueError("ODGT header identity or record count mismatch")
        keys: set[tuple[int, float, int]] = set()
        for _ in range(record_count):
            query_id, partition, ratio, data_size, _eligible, result_count = (
                record_struct.unpack(_read_exact(source, record_struct.size, "record"))
            )
            if (
                query_id >= QUERY_COUNT
                or partition != (1 if query_id < TEST_QUERY_COUNT else 2)
                or ratio not in RATIOS
                or data_size not in expected_prefixes
                or result_count > QUERY_K
            ):
                raise ValueError("ODGT record identity mismatch")
            key = (query_id, ratio, data_size)
            if key in keys:
                raise ValueError("ODGT contains a duplicate record")
            keys.add(key)
            labels: set[int] = set()
            previous: tuple[float, int] | None = None
            for _ in range(result_count):
                label, distance = result_struct.unpack(
                    _read_exact(source, result_struct.size, "result")
                )
                current = (distance, label)
                if (
                    label < 0
                    or label >= scale_n
                    or label in labels
                    or not math.isfinite(distance)
                    or distance < 0.0
                    or (previous is not None and current < previous)
                ):
                    raise ValueError("ODGT exact-result ordering is invalid")
                labels.add(label)
                previous = current
        if source.read(1):
            raise ValueError("ODGT contains trailing bytes")
    if len(keys) != expected_records:
        raise ValueError("ODGT Cartesian record set is incomplete")
    return {
        "point_count": point_count,
        "vector_dim": vector_dim,
        "attr_dim": attr_dim,
        "query_count": query_count,
        "test_query_count": test_count,
        "validation_query_count": validation_count,
        "topk": topk,
        "ratios": ratios,
        "prefix_sizes": prefixes,
        "prefix_count": prefix_count,
        "record_count": record_count,
    }


def validate_payload_catalog(root: Path, catalog: dict) -> None:
    if any(name in catalog for name in CONTROL_FILES):
        raise ValueError("payload checksum catalog contains a control file")
    validate_checksum_tree(root, catalog)
    actual = checksum_tree(root)
    for name in CONTROL_FILES:
        actual.pop(name, None)
    if actual != catalog:
        raise ValueError("payload checksum catalog does not describe the complete tree")


def _identity(scale_input: ScaleInput, range_hashes: dict[str, str]) -> dict:
    return {
        "format_version": 1,
        "scale_n": scale_input.config.n,
        "scale_slug": scale_input.config.slug,
        "initial_size": scale_input.config.initial_size,
        "batch_size": scale_input.config.batch_size,
        "batch_count": EXPECTED_BATCHES,
        "query_count": QUERY_COUNT,
        "test_query_count": TEST_QUERY_COUNT,
        "validation_query_count": VALIDATION_QUERY_COUNT,
        "query_k": QUERY_K,
        "seed": 2025,
        "data_sha256": sha256_file(scale_input.data),
        "query_sha256": sha256_file(scale_input.query),
        "attrs_sha256": sha256_file(scale_input.attributes),
        "initial_sha256": sha256_file(scale_input.initial),
        "remaining_sha256": sha256_file(scale_input.remaining),
        "split_sidecar_sha256": sha256_file(scale_input.sidecar),
        "range_sha256": range_hashes,
    }


def validate_existing_shared(root: Path, expected_identity: dict) -> dict:
    if not os.path.lexists(root):
        raise ValueError(f"shared directory does not exist: {root}")
    if root.is_symlink() or not root.is_dir():
        raise ValueError("shared workload path is not a regular directory")
    completion_path = root / "completion_status.json"
    catalog_path = root / "checksums.json"
    if not completion_path.is_file() or not catalog_path.is_file():
        raise ValueError(f"incomplete shared directory: {root}")
    completion = _read_json(completion_path)
    if completion.get("completion_status") != "SUCCESS":
        raise ValueError(f"incomplete shared directory: {root}")
    if completion.get("identity") != expected_identity:
        raise ValueError("completed shared workload identity mismatch")
    if completion.get("checksum_catalog_sha256") != sha256_file(catalog_path):
        raise ValueError("shared checksum catalog SHA-256 mismatch")
    catalog = _read_json(catalog_path)
    validate_payload_catalog(root, catalog)
    required_payload = {
        "online_groundtruth.odgt",
        "query_split.json",
        "workload_manifest.json",
        "groundtruth_manifest.json",
    }
    scale_n = expected_identity.get("scale_n")
    if isinstance(scale_n, int):
        required_payload.update(
            f"ranges/{_range_filename(ratio, scale_n)}" for ratio in RATIOS
        )
    if not required_payload.issubset(catalog):
        raise ValueError(f"incomplete shared directory: {root}")

    workload = _read_json(root / "workload_manifest.json")
    split = _read_json(root / "query_split.json")
    groundtruth = _read_json(root / "groundtruth_manifest.json")
    validate_query_split(workload)
    validate_query_split(split)
    range_hashes = expected_identity.get("range_sha256")
    if not isinstance(range_hashes, dict):
        raise ValueError("completed shared workload lacks RANGE identity")
    actual_range_hashes = {
        _ratio_key(ratio): sha256_file(root / "ranges" / _range_filename(ratio, scale_n))
        for ratio in RATIOS
    }
    if actual_range_hashes != range_hashes or workload.get("range_sha256") != range_hashes:
        raise ValueError("completed shared workload RANGE identity mismatch")
    odgt_path = root / "online_groundtruth.odgt"
    odgt = validate_odgt(
        odgt_path,
        scale_n=scale_n,
        initial_size=expected_identity.get("initial_size"),
        batch_size=expected_identity.get("batch_size"),
        expected_batches=expected_identity.get("batch_count"),
    )
    if (
        groundtruth.get("groundtruth_sha256") != sha256_file(odgt_path)
        or groundtruth.get("prefix_sizes") != odgt["prefix_sizes"]
        or groundtruth.get("prefix_count") != EXPECTED_PREFIX_COUNT
        or groundtruth.get("record_count") != EXPECTED_RECORD_COUNT
        or groundtruth.get("predicate_count") != len(RATIOS) * QUERY_COUNT
        or groundtruth.get("counteligible_recomputations") != len(RATIOS) * QUERY_COUNT
        or groundtruth.get("distance") != "squared_l2"
    ):
        raise ValueError("completed shared workload ground-truth identity mismatch")
    write_mask = stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH
    for path in root.rglob("*"):
        if path.is_file() and path.stat().st_mode & write_mask:
            raise ValueError(f"shared workload file is writable: {path}")
    return completion


def _set_tree_read_only(root: Path) -> None:
    write_mask = stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH
    for path in root.rglob("*"):
        if path.is_file():
            path.chmod(path.stat().st_mode & ~write_mask)


def publish_shared_workload(
    generator: Path,
    scale_input: ScaleInput,
    template_dir: Path,
    auditor_range_hashes: dict[str, str],
    selectivity_recomputations: int,
    shared_root: Path,
) -> dict:
    scale = scale_input.config
    destination = shared_root / scale.slug
    identity = _identity(scale_input, auditor_range_hashes)
    if os.path.lexists(destination):
        validate_existing_shared(destination, identity)
        return _read_json(destination / "groundtruth_manifest.json")

    shared_root.mkdir(parents=True, exist_ok=True)
    container = Path(tempfile.mkdtemp(prefix=f".{scale.slug}.staging.", dir=shared_root))
    staging = container / "payload"
    started = time.perf_counter()
    try:
        _run(
            [
                str(generator),
                "-dataset", f"sift{scale.slug}",
                "-N", str(scale.n),
                "-dataset_path", str(scale_input.data),
                "-query_path", str(scale_input.query),
                "-attrs_path", str(scale_input.attributes),
                "-attr_dim", "3",
                "-initial_labels_path", str(scale_input.initial),
                "-remaining_labels_path", str(scale_input.remaining),
                "-split_sidecar_path", str(scale_input.sidecar),
                "-range_reference_mode", "generate",
                "-range_generation_mode", "distribution_matched",
                "-frozen_ranges_root", str(template_dir),
                "-output_dir", str(staging),
                "-query_num", str(QUERY_COUNT),
                "-test_query_count", str(TEST_QUERY_COUNT),
                "-validation_query_count", str(VALIDATION_QUERY_COUNT),
                "-query_k", str(QUERY_K),
                "-seed", "2025",
                "-initial_size", str(scale.initial_size),
                "-batch_size", str(scale.batch_size),
            ],
            f"exact online workload generator for {scale.slug}",
        )
        wall_time_ms = (time.perf_counter() - started) * 1000.0
        workload = _read_json(staging / "workload_manifest.json")
        split = _read_json(staging / "query_split.json")
        validate_query_split(workload)
        validate_query_split(split)
        if (
            workload.get("format_version") != 2
            or workload.get("range_reference_mode") != "generate"
            or workload.get("range_generation_mode") != "distribution_matched"
            or workload.get("point_count") != scale.n
            or workload.get("used_query_count") != QUERY_COUNT
            or workload.get("active_final_size") != scale.n
            or workload.get("batch_count") != EXPECTED_BATCHES
            or workload.get("range_sha256") != auditor_range_hashes
        ):
            raise ValueError("generated workload manifest identity mismatch")
        generated_arrays, generated_hashes = _ranges_by_ratio(staging / "ranges", scale.n)
        del generated_arrays
        if generated_hashes != auditor_range_hashes:
            raise ValueError("generator RANGE hashes differ from auditor RANGE hashes")
        odgt_path = staging / "online_groundtruth.odgt"
        odgt = validate_odgt(
            odgt_path,
            scale_n=scale.n,
            initial_size=scale.initial_size,
            batch_size=scale.batch_size,
        )
        groundtruth_manifest = {
            "format_version": 1,
            "scale_n": scale.n,
            "scale_slug": scale.slug,
            "prefix_sizes": odgt["prefix_sizes"],
            "prefix_count": odgt["prefix_count"],
            "record_count": odgt["record_count"],
            "predicate_count": len(RATIOS) * QUERY_COUNT,
            "counteligible_recomputations": selectivity_recomputations,
            "distance": "squared_l2",
            "eligibility": "inclusive_multi_attribute_range",
            "groundtruth_time_ms": workload.get("groundtruth_time_ms"),
            "generator_wall_time_ms": wall_time_ms,
            "groundtruth_bytes": odgt_path.stat().st_size,
            "groundtruth_sha256": sha256_file(odgt_path),
            "range_sha256": auditor_range_hashes,
            "test_query_ids": list(range(TEST_QUERY_COUNT)),
            "validation_query_ids": list(range(TEST_QUERY_COUNT, QUERY_COUNT)),
        }
        atomic_json(staging / "groundtruth_manifest.json", groundtruth_manifest)
        catalog = checksum_tree(staging)
        atomic_json(staging / "checksums.json", catalog)
        atomic_json(staging / "completion_status.json", {
            "completion_status": "SUCCESS",
            "identity": identity,
            "checksum_catalog_sha256": sha256_file(staging / "checksums.json"),
        })
        validate_payload_catalog(staging, catalog)
        os.replace(staging, destination)
        _set_tree_read_only(destination)
        validate_existing_shared(destination, identity)
        return groundtruth_manifest
    finally:
        shutil.rmtree(container, ignore_errors=True)


def _summary_fields(prefix: str, values: Sequence[float]) -> dict[str, float]:
    stats = summarize(values)
    return {f"{prefix}_{field}": stats[field] for field in (
        "min", "q1", "median", "q3", "max", "mean"
    )}


def _selectivity_summary(scale: ScaleConfig, rows: list[dict[str, object]]) -> list[dict]:
    output: list[dict] = []
    for ratio in RATIOS:
        ratio_key = _ratio_key(ratio)
        for split in ("test", "validation"):
            group = [row for row in rows if row["target_ratio"] == ratio_key and row["split"] == split]
            result = {
                "scale": scale.slug,
                "n": scale.n,
                "split": split,
                "target_ratio": ratio_key,
                "query_count": len(group),
                "exact_target_queries": sum(row["absolute_error"] == 0 for row in group),
                "nearest_achievable_queries": sum(row["absolute_error"] != 0 for row in group),
            }
            result.update(_summary_fields(
                "eligible_fraction", [float(row["eligible_fraction"]) for row in group]
            ))
            result.update(_summary_fields(
                "absolute_error", [float(row["absolute_error"]) for row in group]
            ))
            output.append(result)
    return output


def _a0_summary(scale: ScaleConfig, rows: list[dict[str, object]]) -> list[dict]:
    output: list[dict] = []
    for ratio in RATIOS:
        ratio_key = _ratio_key(ratio)
        for split in ("test", "validation"):
            group = [row for row in rows if row["target_ratio"] == ratio_key and row["split"] == split]
            fractions = [
                (int(row["a0_upper"]) - int(row["a0_lower"]) + 1) / scale.n
                for row in group
            ]
            result = {
                "scale": scale.slug,
                "n": scale.n,
                "split": split,
                "target_ratio": ratio_key,
                "query_count": len(group),
            }
            result.update(_summary_fields("a0_fraction", fractions))
            output.append(result)
    return output


def _occupancy_rows(scale: ScaleConfig, audit_dir: Path) -> list[dict]:
    rows = read_csv(audit_dir / "cell_occupancy.csv")
    if not rows:
        raise ValueError("production CellPartitionLayout audit contains no cells")
    output: list[dict] = []
    for stage, field in (("initial", "initial_occupancy"), ("final", "final_occupancy")):
        result = occupancy_summary(
            "Uniform", stage, [int(row[field]) for row in rows]
        )
        result.pop("distribution")
        result.update({"scale": scale.slug, "n": scale.n, "stage": stage})
        output.append(result)
    return output


def _atomic_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"cannot write empty CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", newline="", encoding="utf-8", dir=path.parent,
            prefix=f".{path.name}.", suffix=".tmp", delete=False,
        ) as output:
            temporary = Path(output.name)
            writer = csv.DictWriter(output, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def prepare(args: argparse.Namespace) -> None:
    scales = _parse_scale_spec(args.scale_spec)
    if not args.auditor.is_file() or not args.generator.is_file():
        raise ValueError("production auditor and generator must be regular files")
    if os.path.lexists(args.output) and (args.output.is_symlink() or not args.output.is_dir()):
        raise ValueError("output must be a regular directory")
    args.output.mkdir(parents=True, exist_ok=True)
    frozen = _discover_frozen_ranges(args.frozen_ranges_root)
    scale_inputs = [load_scale_input(args.dataset_root, scale) for scale in scales]
    templates = prepare_scaled_templates(args.output / "scaled_templates", scales, frozen)

    selectivity_summary_rows: list[dict] = []
    a0_summary_rows: list[dict] = []
    occupancy_rows: list[dict] = []
    groundtruth_rows: list[dict] = []
    total_recomputations = 0
    for scale_input in scale_inputs:
        scale = scale_input.config
        audit_dir = run_auditor(
            args.auditor, scale_input, templates[scale.slug], args.output / "audits"
        )
        ranges, range_hashes = _ranges_by_ratio(audit_dir / "ranges", scale.n)
        validated = validate_selectivity_rows(
            read_attributes(scale_input.attributes),
            ranges,
            read_csv(audit_dir / "query_selectivity.csv"),
        )
        recomputations = len(validated)
        if recomputations != len(RATIOS) * QUERY_COUNT:
            raise ValueError("selectivity CountEligible recomputation count mismatch")
        total_recomputations += recomputations
        selectivity_summary_rows.extend(_selectivity_summary(scale, validated))
        a0_summary_rows.extend(_a0_summary(scale, validated))
        occupancy_rows.extend(_occupancy_rows(scale, audit_dir))
        groundtruth_rows.append(publish_shared_workload(
            args.generator,
            scale_input,
            templates[scale.slug],
            range_hashes,
            recomputations,
            args.output / "shared_workloads",
        ))

    _atomic_csv(args.output / "query_selectivity_summary.csv", selectivity_summary_rows)
    _atomic_csv(args.output / "a0_fraction_summary.csv", a0_summary_rows)
    _atomic_csv(args.output / "cell_occupancy_by_scale.csv", occupancy_rows)
    atomic_json(args.output / "groundtruth_manifest.json", {
        "format_version": 1,
        "scale_count": len(scales),
        "ratio_count": len(RATIOS),
        "query_count": QUERY_COUNT,
        "expected_batches": EXPECTED_BATCHES,
        "expected_prefix_count": EXPECTED_PREFIX_COUNT,
        "expected_records_per_scale": EXPECTED_RECORD_COUNT,
        "counteligible_recomputations": total_recomputations,
        "scales": groundtruth_rows,
    })


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--frozen-ranges-root", type=Path, required=True)
    parser.add_argument("--auditor", type=Path, required=True)
    parser.add_argument("--generator", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scale-spec")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    try:
        prepare(parse_args(argv))
    except (OSError, ValueError, WorkloadPreparationError, struct.error) as error:
        print(f"Phase 8 workload preparation error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
