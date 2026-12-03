#!/usr/bin/env python3
"""Prepare and bind one verified SIFT100K or GIST100K pilot dataset."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


class PreparationError(RuntimeError):
    pass


@dataclass(frozen=True)
class Shape:
    count: int
    dimension: int
    bytes: int
    sha256: str


PRODUCTION = {
    "sift100k": {"base": 100_000, "dimension": 128, "test": 1_000, "validation": 200},
    "gist100k": {"base": 100_000, "dimension": 960, "test": 900, "validation": 100},
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError as error:
        raise PreparationError(f"failed to hash {path}: {error}") from error
    return digest.hexdigest()


def load_json(path: Path, context: str) -> dict:
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise PreparationError(f"failed to read {context} {path}: {error}") from error
    if not isinstance(document, dict):
        raise PreparationError(f"{context} must contain a JSON object: {path}")
    return document


def inspect_vectors(path: Path) -> Shape:
    try:
        size = path.stat().st_size
        with path.open("rb") as source:
            header = source.read(8)
    except OSError as error:
        raise PreparationError(f"failed to inspect vector file {path}: {error}") from error
    if len(header) != 8:
        raise PreparationError(f"truncated vector header: {path}")
    count, dimension = struct.unpack("<II", header)
    if count == 0 or dimension == 0:
        raise PreparationError(f"invalid vector shape in {path}: {count}x{dimension}")
    expected = 8 + count * dimension * 4
    if size != expected:
        raise PreparationError(
            f"vector size mismatch in {path}: expected {expected}, observed {size}"
        )
    return Shape(count, dimension, size, sha256_file(path))


def require_equal(observed: object, expected: object, context: str) -> None:
    if observed != expected:
        raise PreparationError(f"{context} mismatch: expected {expected!r}, observed {observed!r}")


def validate_conversion(
    manifest_path: Path, data_path: Path, query_path: Path
) -> tuple[dict, Shape, Shape]:
    manifest = load_json(manifest_path, "conversion manifest")
    for key, expected in (
        ("format_version", 1), ("dtype", "float32"),
        ("endianness", "little"), ("distance", "squared_l2"),
    ):
        require_equal(manifest.get(key), expected, f"conversion {key}")
    data_shape = inspect_vectors(data_path)
    query_shape = inspect_vectors(query_path)
    for key, path, shape in (("base", data_path, data_shape), ("query", query_path, query_shape)):
        record = manifest.get(key)
        if not isinstance(record, dict):
            raise PreparationError(f"conversion manifest is missing {key} record")
        expected_path = (manifest_path.parent / str(record.get("output_file", ""))).resolve()
        require_equal(path.resolve(), expected_path, f"conversion {key} output path")
        require_equal(record.get("output_count"), shape.count, f"conversion {key} count")
        require_equal(record.get("dimension"), shape.dimension, f"conversion {key} dimension")
        require_equal(record.get("output_size_bytes"), shape.bytes, f"conversion {key} bytes")
        require_equal(record.get("output_sha256"), shape.sha256, f"conversion {key} sha256")
    require_equal(query_shape.dimension, data_shape.dimension, "base/query dimension")
    return manifest, data_shape, query_shape


def parse_sidecar(path: Path) -> dict[str, str]:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeError) as error:
        raise PreparationError(f"failed to read split sidecar {path}: {error}") from error
    fields: dict[str, str] = {}
    for line in lines:
        if "=" not in line or line.startswith("="):
            raise PreparationError("malformed dynamic split sidecar")
        key, value = line.split("=", 1)
        if key in fields:
            raise PreparationError(f"duplicate dynamic split sidecar key: {key}")
        fields[key] = value
    expected = {
        "format_version", "generator_version", "N", "seed", "initial_size",
        "initial_count", "remaining_count", "initial_path", "remaining_path",
        "initial_size_bytes", "remaining_size_bytes", "initial_sha256", "remaining_sha256",
    }
    if set(fields) != expected:
        raise PreparationError("dynamic split sidecar has missing or unknown keys")
    return fields


def read_labels(path: Path, expected_role: int, point_count: int) -> list[int]:
    try:
        payload = path.read_bytes()
    except OSError as error:
        raise PreparationError(f"failed to read dynamic split file {path}: {error}") from error
    if len(payload) < 32:
        raise PreparationError(f"truncated dynamic split file: {path}")
    magic, version, role, reserved, observed_points, label_count = struct.unpack_from(
        "<IIIIQQ", payload
    )
    require_equal(magic, 0x4C505344, "dynamic split magic")
    require_equal(version, 1, "dynamic split version")
    require_equal(role, expected_role, "dynamic split role")
    require_equal(reserved, 0, "dynamic split reserved field")
    require_equal(observed_points, point_count, "dynamic split point count")
    require_equal(len(payload), 32 + label_count * 4, "dynamic split file size")
    if label_count == 0:
        raise PreparationError("dynamic split label set is empty")
    labels = list(struct.unpack_from(f"<{label_count}I", payload, 32))
    if len(set(labels)) != len(labels):
        raise PreparationError(f"duplicate label in dynamic split file: {path}")
    if any(label >= point_count for label in labels):
        raise PreparationError(f"out-of-range label in dynamic split file: {path}")
    return labels


def artifact(path: Path) -> dict[str, object]:
    return {"bytes": path.stat().st_size, "sha256": sha256_file(path)}


def run_command(command: list[str]) -> dict[str, object]:
    completed = subprocess.run(command, check=False, capture_output=True, text=True)
    record = {
        "argv": command,
        "exit_code": completed.returncode,
        "stdout": completed.stdout,
        "stderr": completed.stderr,
    }
    if completed.returncode != 0:
        raise PreparationError(
            f"command failed with exit code {completed.returncode}: {command!r}\n{completed.stderr}"
        )
    return record


def production_or_toy_parameters(args: argparse.Namespace) -> dict[str, int]:
    fixed = PRODUCTION[args.dataset]
    toy_values = (
        args.toy_base_count, args.toy_dimension, args.toy_test_query_count,
        args.toy_validation_query_count, args.toy_initial_size,
    )
    if args.mode == "production":
        if any(value is not None for value in toy_values):
            raise PreparationError("--toy-* overrides require --mode toy")
        return {**fixed, "initial": 25_000}
    if any(value is None for value in toy_values):
        raise PreparationError("all --toy-* overrides are required in toy mode")
    values = {
        "base": args.toy_base_count, "dimension": args.toy_dimension,
        "test": args.toy_test_query_count, "validation": args.toy_validation_query_count,
        "initial": args.toy_initial_size,
    }
    if any(value <= 0 for value in values.values()) or values["initial"] >= values["base"]:
        raise PreparationError("toy counts and dimension must be positive and initial < base")
    return values


def prepare(args: argparse.Namespace) -> None:
    if args.output_dir.exists():
        raise PreparationError(f"output directory exists; refusing overwrite: {args.output_dir}")
    expected_manifest = args.output_dir.resolve() / args.manifest.name
    if args.manifest.resolve() != expected_manifest:
        raise PreparationError("manifest must be a direct child of output directory")
    if not args.build_dir.is_dir():
        raise PreparationError(f"build directory does not exist: {args.build_dir}")
    if not args.attribute_generator.is_file() or not args.split_generator.is_file():
        raise PreparationError("attribute or split generator does not exist")
    parameters = production_or_toy_parameters(args)
    conversion, data_shape, query_shape = validate_conversion(
        args.conversion_manifest, args.data, args.query
    )
    require_equal(data_shape.count, parameters["base"], "pilot base count")
    require_equal(data_shape.dimension, parameters["dimension"], "pilot dimension")
    required_queries = parameters["test"] + parameters["validation"]
    if query_shape.count < required_queries:
        raise PreparationError(
            f"query file is too short: need {required_queries}, observed {query_shape.count}"
        )
    if args.dataset == "gist100k" and query_shape.count != required_queries:
        raise PreparationError(
            f"GIST query count mismatch: expected {required_queries}, observed {query_shape.count}"
        )

    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    args.output_dir.mkdir()
    try:
        attributes = args.output_dir / "attributes.bin"
        attribute_manifest = args.output_dir / "attribute_manifest.json"
        initial = args.output_dir / "initial_labels.bin"
        remaining = args.output_dir / "remaining_labels.bin"
        sidecar = args.output_dir / "dynamic_split.txt"
        commands = []
        commands.append(run_command([
            sys.executable, str(args.attribute_generator.resolve()),
            "--N", str(data_shape.count), "--attr-dim", "3", "--seed", "2025",
            "--value-max", "99999", "--output", str(attributes.resolve()),
            "--manifest", str(attribute_manifest.resolve()),
        ]))
        commands.append(run_command([
            str(args.split_generator.resolve()), "-N", str(data_shape.count),
            "-seed", "2025", "-initial_size", str(parameters["initial"]),
            "-initial_labels_path", str(initial.resolve()),
            "-remaining_labels_path", str(remaining.resolve()),
            "-sidecar_path", str(sidecar.resolve()),
        ]))

        attribute_document = load_json(attribute_manifest, "attribute manifest")
        require_equal(attribute_document.get("format_version"), 1, "attribute format version")
        require_equal(
            attribute_document.get("generator"),
            {"N": data_shape.count, "attr_dim": 3, "seed": 2025, "value_max": 99999},
            "attribute generator parameters",
        )
        require_equal(attribute_document.get("artifact"), artifact(attributes), "attribute artifact")

        initial_labels = read_labels(initial, 1, data_shape.count)
        remaining_labels = read_labels(remaining, 2, data_shape.count)
        if set(initial_labels).intersection(remaining_labels):
            raise PreparationError("initial and remaining dynamic split labels overlap")
        if sorted(initial_labels + remaining_labels) != list(range(data_shape.count)):
            raise PreparationError("dynamic split labels do not cover the full base set")
        require_equal(len(initial_labels), parameters["initial"], "initial split size")
        sidecar_fields = parse_sidecar(sidecar)
        for key, expected in (
            ("format_version", "1"), ("N", str(data_shape.count)), ("seed", "2025"),
            ("initial_size", str(parameters["initial"])),
            ("initial_count", str(len(initial_labels))),
            ("remaining_count", str(len(remaining_labels))),
            ("initial_path", str(initial.resolve())),
            ("remaining_path", str(remaining.resolve())),
            ("initial_size_bytes", str(initial.stat().st_size)),
            ("remaining_size_bytes", str(remaining.stat().st_size)),
            ("initial_sha256", sha256_file(initial)),
            ("remaining_sha256", sha256_file(remaining)),
        ):
            require_equal(sidecar_fields.get(key), expected, f"dynamic split sidecar {key}")

        test_ids = list(range(parameters["test"]))
        validation_ids = list(range(parameters["test"], required_queries))
        manifest = {
            "format_version": 1,
            "dataset": args.dataset,
            "mode": args.mode,
            "vectors": {
                "data": {"path": str(args.data.resolve()), **artifact(args.data),
                         "count": data_shape.count, "dimension": data_shape.dimension},
                "query": {"path": str(args.query.resolve()), **artifact(args.query),
                          "count": query_shape.count, "dimension": query_shape.dimension},
            },
            "conversion_manifest_sha256": sha256_file(args.conversion_manifest),
            "conversion_format_version": conversion["format_version"],
            "test_query_ids": test_ids,
            "validation_query_ids": validation_ids,
            "parameters": {
                "N": data_shape.count, "attr_dim": 3, "attribute_seed": 2025,
                "attribute_value_max": 99999, "initial_size": parameters["initial"],
                "split_seed": 2025,
            },
            "attribute_statistics": attribute_document,
            "split": {"initial_labels": initial_labels, "remaining_labels": remaining_labels},
            "artifacts": {
                "data": artifact(args.data), "query": artifact(args.query),
                "conversion_manifest": artifact(args.conversion_manifest),
                "attributes": artifact(attributes), "attribute_manifest": artifact(attribute_manifest),
                "initial_labels": artifact(initial), "remaining_labels": artifact(remaining),
                "dynamic_split_sidecar": artifact(sidecar),
            },
            "commands": commands,
        }
        with args.manifest.open("x", encoding="utf-8", newline="\n") as output:
            json.dump(manifest, output, indent=2, sort_keys=True)
            output.write("\n")
            output.flush()
            os.fsync(output.fileno())
    except BaseException:
        shutil.rmtree(args.output_dir, ignore_errors=True)
        raise


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=sorted(PRODUCTION), required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--query", type=Path, required=True)
    parser.add_argument("--conversion-manifest", type=Path, required=True)
    parser.add_argument("--build-dir", type=Path, required=True)
    parser.add_argument("--attribute-generator", type=Path, required=True)
    parser.add_argument("--split-generator", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--mode", choices=("production", "toy"), default="production")
    parser.add_argument("--toy-base-count", type=int)
    parser.add_argument("--toy-dimension", type=int)
    parser.add_argument("--toy-test-query-count", type=int)
    parser.add_argument("--toy-validation-query-count", type=int)
    parser.add_argument("--toy-initial-size", type=int)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        prepare(args)
    except (PreparationError, OSError, ValueError, struct.error) as error:
        print(f"pilot preparation error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
