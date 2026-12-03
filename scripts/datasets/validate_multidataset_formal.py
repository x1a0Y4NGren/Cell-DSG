#!/usr/bin/env python3
"""Hash and shape gate for the Phase 7 formal SIFT/GIST artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import tempfile
from pathlib import Path


PROFILES = {
    "sift100k": {"count": 100000, "dimension": 128, "queries": 10000,
                  "test": 1000, "validation": 200},
    "gist100k": {"count": 100000, "dimension": 960, "queries": 1000,
                  "test": 900, "validation": 100},
}


def fail(message: str) -> None:
    raise ValueError(message)


def load(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        fail(f"JSON root is not an object: {path}")
    return value


def hashes(path: Path) -> tuple[str, str, int]:
    sha256 = hashlib.sha256()
    md5 = hashlib.md5(usedforsecurity=False)
    size = 0
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            size += len(chunk)
            sha256.update(chunk)
            md5.update(chunk)
    return sha256.hexdigest(), md5.hexdigest(), size


def verify_file(path: Path, expected: dict, context: str) -> dict:
    if not path.is_file():
        fail(f"missing {context}: {path}")
    sha256, _, size = hashes(path)
    if size != int(expected["bytes"]) or sha256 != expected["sha256"]:
        fail(f"{context} size or SHA-256 mismatch")
    return {"path": str(path), "bytes": size, "sha256": sha256}


def vector_path(value: str, manifest_path: Path) -> Path:
    path = Path(value)
    if path.is_file():
        return path
    candidate = manifest_path.parent.parent / "prepared" / path.name
    return candidate


def verify_vector(manifest_path: Path, vector: dict, context: str) -> dict:
    path = vector_path(vector["path"], manifest_path)
    observed = verify_file(path, vector, context)
    with path.open("rb") as handle:
        header = handle.read(8)
    if len(header) != 8:
        fail(f"truncated vector header: {path}")
    count, dimension = struct.unpack("<II", header)
    if count != int(vector["count"]) or dimension != int(vector["dimension"]):
        fail(f"{context} header shape mismatch")
    expected_size = 8 + count * dimension * 4
    if observed["bytes"] != expected_size:
        fail(f"{context} is not little-endian float32 matrix storage")
    return {**observed, "count": count, "dimension": dimension,
            "dtype": "float32", "endianness": "little"}


def verify_dataset(manifest_path: Path, download_path: Path,
                   archive_path: Path) -> dict:
    manifest = load(manifest_path)
    download = load(download_path)
    dataset = manifest.get("dataset")
    if not isinstance(dataset, str) or not dataset:
        fail("dataset identity is missing")
    parameters = manifest.get("parameters", {})
    if parameters.get("attribute_seed") != 2025 or parameters.get("split_seed") != 2025:
        fail(f"dataset or split seed mismatch: {dataset}")
    test_ids = manifest.get("test_query_ids")
    validation_ids = manifest.get("validation_query_ids")
    if (not isinstance(test_ids, list) or not isinstance(validation_ids, list)
            or set(test_ids) & set(validation_ids)):
        fail(f"validation/test query split overlap or malformed split: {dataset}")
    if len(set(test_ids)) != len(test_ids) or len(set(validation_ids)) != len(validation_ids):
        fail(f"duplicate query ID: {dataset}")

    data = verify_vector(manifest_path, manifest["vectors"]["data"],
                         f"{dataset} prepared data")
    query = verify_vector(manifest_path, manifest["vectors"]["query"],
                          f"{dataset} prepared query")
    profile = PROFILES.get(dataset)
    if profile and (
        data["count"] != profile["count"] or data["dimension"] != profile["dimension"]
        or query["count"] != profile["queries"] or query["dimension"] != profile["dimension"]
        or len(test_ids) != profile["test"] or len(validation_ids) != profile["validation"]
    ):
        fail(f"formal dataset profile mismatch: {dataset}")

    artifacts = manifest["artifacts"]
    artifact_names = {
        "attributes": "attributes.bin", "initial_labels": "initial_labels.bin",
        "remaining_labels": "remaining_labels.bin",
        "dynamic_split_sidecar": "dynamic_split.txt",
    }
    verified_artifacts = {}
    for key, filename in artifact_names.items():
        verified_artifacts[key] = verify_file(
            manifest_path.parent / filename, artifacts[key], f"{dataset} {key}"
        )

    archive_sha256, archive_md5, archive_size = hashes(archive_path)
    if (archive_size != int(download["size_bytes"])
            or archive_sha256 != download["sha256"]
            or archive_md5 != download["md5"]
            or archive_md5 != download["official_md5"]):
        fail(f"source archive MD5/SHA-256 mismatch: {dataset}")
    return {
        "dataset": dataset, "source_archive": {
            "path": str(archive_path), "bytes": archive_size,
            "md5": archive_md5, "official_md5": download["official_md5"],
            "sha256": archive_sha256, "canonical_url": download.get("canonical_url"),
            "transport_url": download.get("url"),
        },
        "prepared_data": data, "prepared_query": query,
        "test_query_count": len(test_ids),
        "validation_query_count": len(validation_ids),
        "query_split_overlap": False, "artifacts": verified_artifacts,
    }


def run(manifests: list[Path], downloads: list[Path], archives: list[Path],
        output: Path) -> None:
    if output.exists():
        fail(f"output exists; refusing overwrite: {output}")
    if not (len(manifests) == len(downloads) == len(archives) == 2):
        fail("exactly two dataset/manifest/archive triples are required")
    datasets = [
        verify_dataset(manifest, download, archive)
        for manifest, download, archive in zip(manifests, downloads, archives)
    ]
    names = [item["dataset"] for item in datasets]
    if len(set(names)) != 2:
        fail("duplicate dataset validation input")
    payload = {"format_version": 1, "status": "SUCCESS", "datasets": datasets}
    output.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=output.name + ".tmp.",
                                              dir=output.parent)
    os.close(descriptor)
    temp_path = Path(temporary)
    try:
        temp_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        os.replace(temp_path, output)
    except Exception:
        temp_path.unlink(missing_ok=True)
        raise


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-manifest", type=Path, action="append", required=True)
    parser.add_argument("--download-manifest", type=Path, action="append", required=True)
    parser.add_argument("--archive", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        run(args.dataset_manifest, args.download_manifest, args.archive, args.output)
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
