#!/usr/bin/env python3
"""Stream TEXMEX .fvecs files into the Cell-DSG vector format."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import struct
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import BinaryIO


class ConversionError(RuntimeError):
    pass


@dataclass(frozen=True)
class VectorScanResult:
    source_count: int
    output_count: int
    dimension: int
    source_size_bytes: int
    source_sha256: str
    first_vector_sha256: str
    last_vector_sha256: str


@dataclass(frozen=True)
class InternalVectorShape:
    count: int
    dimension: int
    size_bytes: int
    sha256: str


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def scan_fvecs(
    path: Path,
    writer: BinaryIO | None,
    limit: int | None,
) -> VectorScanResult:
    if limit is not None and limit <= 0:
        raise ConversionError("base-limit must be positive")
    digest = hashlib.sha256()
    dimension: int | None = None
    source_count = 0
    output_count = 0
    first_digest = ""
    last_digest = ""
    try:
        source_size = path.stat().st_size
        source = path.open("rb")
    except OSError as error:
        raise ConversionError(f"failed to open fvecs file {path}: {error}")
    with source:
        while True:
            prefix = source.read(4)
            if not prefix:
                break
            digest.update(prefix)
            if len(prefix) != 4:
                if source_count > 0:
                    raise ConversionError(
                        f"trailing data in {path} after record {source_count - 1}: "
                        f"expected EOF, observed {len(prefix)} extra bytes"
                    )
                raise ConversionError(
                    f"truncated dimension prefix in {path} at record "
                    f"{source_count}: expected 4 bytes, observed {len(prefix)}"
                )
            record_dimension = struct.unpack("<i", prefix)[0]
            if record_dimension <= 0:
                raise ConversionError(
                    f"invalid dimension {record_dimension} in {path} at record "
                    f"{source_count}"
                )
            if dimension is None:
                dimension = record_dimension
            elif record_dimension != dimension:
                raise ConversionError(
                    f"mixed dimensions in {path} at record {source_count}: "
                    f"expected {dimension}, observed {record_dimension}"
                )
            expected = record_dimension * 4
            payload = source.read(expected)
            digest.update(payload)
            if len(payload) != expected:
                raise ConversionError(
                    f"truncated vector payload in {path} at record "
                    f"{source_count}: expected {expected} bytes, "
                    f"observed {len(payload)}"
                )
            if limit is None or output_count < limit:
                if writer is not None:
                    writer.write(payload)
                vector_digest = hashlib.sha256(payload).hexdigest()
                if output_count == 0:
                    first_digest = vector_digest
                last_digest = vector_digest
                output_count += 1
            source_count += 1
    if source_count == 0 or dimension is None:
        raise ConversionError(f"empty fvecs file: {path}")
    if limit is not None and source_count < limit:
        raise ConversionError(
            f"base-limit {limit} exceeds available records {source_count} in {path}"
        )
    return VectorScanResult(
        source_count=source_count,
        output_count=output_count,
        dimension=dimension,
        source_size_bytes=source_size,
        source_sha256=digest.hexdigest(),
        first_vector_sha256=first_digest,
        last_vector_sha256=last_digest,
    )


def validate_internal_vectors(path: Path) -> InternalVectorShape:
    try:
        size = path.stat().st_size
        with path.open("rb") as source:
            header = source.read(8)
    except OSError as error:
        raise ConversionError(f"failed to inspect converted vector file {path}: {error}")
    if len(header) != 8:
        raise ConversionError(f"truncated internal vector header: {path}")
    count, dimension = struct.unpack("<II", header)
    if count == 0 or dimension == 0:
        raise ConversionError(f"invalid internal vector shape in {path}")
    expected = 8 + count * dimension * 4
    if size != expected:
        raise ConversionError(
            f"internal vector size mismatch in {path}: expected {expected}, observed {size}"
        )
    return InternalVectorShape(count, dimension, size, sha256_file(path))


def convert_one(
    source_path: Path,
    output_path: Path,
    limit: int | None,
) -> tuple[VectorScanResult, InternalVectorShape]:
    with output_path.open("w+b") as output:
        output.write(b"\0" * 8)
        scan = scan_fvecs(source_path, output, limit)
        output.seek(0)
        output.write(struct.pack("<II", scan.output_count, scan.dimension))
        output.flush()
        os.fsync(output.fileno())
    shape = validate_internal_vectors(output_path)
    if shape.count != scan.output_count or shape.dimension != scan.dimension:
        raise ConversionError(f"converted vector verification failed: {output_path}")
    return scan, shape


def manifest_record(
    source_path: Path,
    output_name: str,
    scan: VectorScanResult,
    shape: InternalVectorShape,
) -> dict:
    record = asdict(scan)
    record.update({
        "source_path": str(source_path.resolve()),
        "output_file": output_name,
        "output_size_bytes": shape.size_bytes,
        "output_sha256": shape.sha256,
    })
    return record


def prepare(base: Path, query: Path, output_dir: Path, base_limit: int | None) -> None:
    if output_dir.exists():
        raise ConversionError(f"output directory exists; refusing overwrite: {output_dir}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(prefix=f".{output_dir.name}.staging.", dir=output_dir.parent)
    )
    try:
        base_scan, base_shape = convert_one(base, staging / "data.bin", base_limit)
        query_scan, query_shape = convert_one(query, staging / "query.bin", None)
        if base_shape.dimension != query_shape.dimension:
            raise ConversionError(
                "base/query dimension mismatch: "
                f"{base_shape.dimension} != {query_shape.dimension}"
            )
        manifest = {
            "format_version": 1,
            "dtype": "float32",
            "endianness": "little",
            "distance": "squared_l2",
            "base_limit": base_limit,
            "base": manifest_record(base, "data.bin", base_scan, base_shape),
            "query": manifest_record(query, "query.bin", query_scan, query_shape),
        }
        manifest_path = staging / "conversion_manifest.json"
        with manifest_path.open("w", encoding="utf-8", newline="\n") as output:
            json.dump(manifest, output, indent=2, sort_keys=True)
            output.write("\n")
            output.flush()
            os.fsync(output.fileno())
        os.replace(staging, output_dir)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stream .fvecs into the Cell-DSG binary vector format"
    )
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--query", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--base-limit", type=int)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        prepare(args.base, args.query, args.output_dir, args.base_limit)
    except (ConversionError, OSError, struct.error) as error:
        print(f"TEXMEX conversion error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
