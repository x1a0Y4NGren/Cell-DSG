#!/usr/bin/env python3
"""Publish nested SIFT scale artifacts from canonical local inputs."""

from __future__ import annotations

import argparse
import base64
import ctypes
import errno
import hashlib
import os
import struct
import subprocess
import sys
import tempfile
import re
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Sequence

THIS_DIR = Path(__file__).resolve().parent
SCRIPTS_DIR = THIS_DIR.parent
sys.path.insert(0, str(SCRIPTS_DIR / "multi_attr"))
sys.path.insert(0, str(SCRIPTS_DIR / "multi_attr" / "experiments"))

from generate_synthetic_attrs import ATTR_MAGIC, ATTR_VERSION, generate_rows
from phase8_scalability_common import SCALES, ScaleConfig, atomic_json, sha256_file


COPY_CHUNK_BYTES = 1024 * 1024
SIDECAR_KEYS = (
    "format_version", "generator_version", "N", "seed", "initial_size",
    "initial_count", "remaining_count", "initial_path", "remaining_path",
    "initial_size_bytes", "remaining_size_bytes", "initial_sha256", "remaining_sha256",
)
SIDECAR_GENERATOR_VERSION = "phase5.1"
TRUSTED_POWERSHELL = Path("/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe")


class PreparationError(RuntimeError):
    """A canonical input or staged artifact violates the publication contract."""


@dataclass(frozen=True)
class VectorSource:
    count: int
    dimension: int
    size_bytes: int
    sha256: str
    source_sha256: str


def _read_exact(source: BinaryIO, size: int, context: str) -> bytes:
    payload = source.read(size)
    if len(payload) != size:
        raise PreparationError(f"truncated {context}")
    return payload


def _files_byte_equal(left: Path, right: Path) -> bool:
    if left.stat().st_size != right.stat().st_size:
        return False
    with left.open("rb") as first, right.open("rb") as second:
        while True:
            first_chunk = first.read(1024 * 1024)
            second_chunk = second.read(1024 * 1024)
            if first_chunk != second_chunk:
                return False
            if not first_chunk:
                return True


def _payload_prefix_equal(smaller: Path, larger: Path, header_size: int) -> bool:
    remaining = smaller.stat().st_size - header_size
    with smaller.open("rb") as first, larger.open("rb") as second:
        first.seek(header_size)
        second.seek(header_size)
        while remaining:
            size = min(remaining, 1024 * 1024)
            if _read_exact(first, size, "smaller payload") != _read_exact(
                second, size, "larger payload"
            ):
                return False
            remaining -= size
    return True


def scan_and_convert_fvecs(source: Path, output: Path, required_count: int) -> VectorSource:
    """Validate a complete fvec stream once and publish it in internal format."""
    if required_count <= 0:
        raise PreparationError("required count must be positive")
    dimension: int | None = None
    count = 0
    source_digest = hashlib.sha256()
    output.parent.mkdir(parents=True, exist_ok=True)
    with source.open("rb") as incoming, output.open("w+b") as converted:
        converted.write(b"\0" * 8)
        while True:
            prefix = incoming.read(4)
            if not prefix:
                break
            if len(prefix) != 4:
                raise PreparationError("truncated fvec dimension prefix")
            source_digest.update(prefix)
            observed_dimension = struct.unpack("<i", prefix)[0]
            if observed_dimension <= 0:
                raise PreparationError("invalid fvec dimension")
            if dimension is None:
                dimension = observed_dimension
            elif observed_dimension != dimension:
                raise PreparationError("mixed dimensions in canonical fvecs")
            payload = _read_exact(
                incoming, observed_dimension * 4, "fvec vector payload"
            )
            source_digest.update(payload)
            converted.write(payload)
            count += 1
        if dimension is None:
            raise PreparationError("empty canonical fvecs file")
        if count < required_count:
            raise PreparationError(
                f"canonical base shorter than required scale: {count} < {required_count}"
            )
        converted.seek(0)
        converted.write(struct.pack("<II", count, dimension))
        converted.flush()
        os.fsync(converted.fileno())
    return VectorSource(
        count, dimension, output.stat().st_size, sha256_file(output),
        source_digest.hexdigest(),
    )


def _read_internal_header(path: Path) -> tuple[int, int]:
    with path.open("rb") as source:
        raw = source.read(8)
    if len(raw) != 8:
        raise PreparationError(f"truncated internal vector header: {path}")
    count, dimension = struct.unpack("<II", raw)
    if count == 0 or dimension == 0:
        raise PreparationError(f"invalid internal vector header: {path}")
    expected_size = 8 + count * dimension * 4
    if path.stat().st_size != expected_size:
        raise PreparationError(f"internal vector size mismatch: {path}")
    return count, dimension


def write_vector_prefix(source_internal: Path, output: Path, n: int, dimension: int) -> None:
    """Write a self-describing internal vector prefix without rereading fvecs."""
    available, observed_dimension = _read_internal_header(source_internal)
    if observed_dimension != dimension or n <= 0 or n > available:
        raise PreparationError("invalid vector prefix request")
    remaining = n * dimension * 4
    with source_internal.open("rb") as incoming, output.open("wb") as published:
        incoming.seek(8)
        published.write(struct.pack("<II", n, dimension))
        while remaining:
            chunk_size = min(remaining, COPY_CHUNK_BYTES)
            published.write(_read_exact(incoming, chunk_size, "internal vector payload"))
            remaining -= chunk_size
        published.flush()
        os.fsync(published.fileno())


def audit_vector_prefixes(paths: Sequence[Path], dimension: int) -> dict:
    """Check that adjacent vector artifacts differ only by their headers/suffixes."""
    counts: list[int] = []
    for path in paths:
        count, observed_dimension = _read_internal_header(path)
        if observed_dimension != dimension:
            raise PreparationError(f"vector dimension mismatch in audit: {path}")
        counts.append(count)
    checks = [
        "PASS" if _payload_prefix_equal(earlier, later, 8) else "FAIL"
        for earlier, later in zip(paths, paths[1:])
    ]
    if any(check != "PASS" for check in checks):
        raise PreparationError("vector payload prefix audit failed")
    return {"counts": counts, "nested_payload_checks": checks}


def _parse_scale_spec(value: str | None) -> tuple[ScaleConfig, ...]:
    if value is None:
        return SCALES
    parsed: list[ScaleConfig] = []
    for item in value.split(","):
        pieces = item.split(":")
        if len(pieces) != 3:
            raise PreparationError("scale-spec entries must be N:INITIAL:BATCH")
        try:
            n, initial_size, batch_size = (int(piece) for piece in pieces)
        except ValueError as error:
            raise PreparationError("scale-spec entries must use integers") from error
        if n <= 1 or initial_size <= 0 or initial_size >= n or batch_size <= 0:
            raise PreparationError("invalid scale-spec schedule")
        parsed.append(ScaleConfig(n, str(n), initial_size, batch_size))
    if not parsed or any(left.n >= right.n for left, right in zip(parsed, parsed[1:])):
        raise PreparationError("scale-spec counts must be strictly increasing")
    return tuple(parsed)


def _verify_step2_vector(step2_data: Path, generated: Path) -> bool:
    if sha256_file(step2_data) != sha256_file(generated):
        raise PreparationError("Step 2 data does not byte-match the smallest scale")
    return _files_byte_equal(step2_data, generated)


def _attribute_header(path: Path) -> tuple[int, int]:
    header = path.read_bytes()[:20]
    if len(header) != 20:
        raise PreparationError(f"truncated ATTR header: {path}")
    magic, version, count, dimensions = struct.unpack("<IIQI", header)
    if (magic, version, dimensions) != (ATTR_MAGIC, ATTR_VERSION, 3) or count == 0:
        raise PreparationError(f"invalid ATTR header: {path}")
    if path.stat().st_size != 20 + count * dimensions * 4:
        raise PreparationError(f"ATTR size mismatch: {path}")
    return count, dimensions


def _write_attribute_prefixes(scales: Sequence[ScaleConfig], root: Path) -> list[Path]:
    paths = [root / scale.slug / "attributes.bin" for scale in scales]
    handles: list[BinaryIO] = []
    try:
        for scale, path in zip(scales, paths):
            handle = path.open("wb")
            handles.append(handle)
            handle.write(struct.pack("<IIQI", ATTR_MAGIC, ATTR_VERSION, scale.n, 3))
        for row in generate_rows(scales[-1].n, 3, 2025, 99_999):
            packed = struct.pack("<3i", *row)
            for scale, handle in zip(scales, handles):
                if row[0] < scale.n:
                    handle.write(packed)
        for handle in handles:
            handle.flush()
            os.fsync(handle.fileno())
    finally:
        for handle in handles:
            handle.close()
    return paths


def _audit_attribute_prefixes(paths: Sequence[Path], step2_attributes: Path) -> dict:
    counts: list[int] = []
    for path in paths:
        count, dimensions = _attribute_header(path)
        if dimensions != 3:
            raise PreparationError("ATTR dimension must be three")
        counts.append(count)
    if sha256_file(step2_attributes) != sha256_file(paths[0]):
        raise PreparationError("Step 2 attributes do not byte-match the smallest scale")
    checks = [
        "PASS" if _payload_prefix_equal(earlier, later, 20) else "FAIL"
        for earlier, later in zip(paths, paths[1:])
    ]
    if any(check != "PASS" for check in checks):
        raise PreparationError("attribute payload prefix audit failed")
    return {
        "step2_100k_byte_equal": _files_byte_equal(step2_attributes, paths[0]),
        "counts": counts,
        "nested_payload_checks": checks,
    }


def _split_paths(directory: Path) -> tuple[Path, Path, Path]:
    return (
        (directory / "initial_labels.bin").resolve(),
        (directory / "remaining_labels.bin").resolve(),
        (directory / "dynamic_split.txt").resolve(),
    )


def _verify_split_generator(generator: Path, scale: ScaleConfig, directory: Path) -> None:
    initial, remaining, sidecar = _split_paths(directory)
    command = [
        str(generator.resolve()), "--verify", "-N", str(scale.n), "-seed", "2025",
        "-initial_labels_path", str(initial),
        "-remaining_labels_path", str(remaining), "-sidecar_path", str(sidecar),
    ]
    completed = subprocess.run(command, text=True, capture_output=True, check=False)
    if completed.returncode != 0:
        raise PreparationError(
            f"dynamic split verification failed for {scale.slug}: {completed.stderr.strip()}"
        )


def _run_split_generator(generator: Path, scale: ScaleConfig, directory: Path) -> None:
    initial, remaining, sidecar = _split_paths(directory)
    command = [
        str(generator.resolve()), "-N", str(scale.n), "-seed", "2025",
        "-initial_size", str(scale.initial_size),
        "-initial_labels_path", str(initial),
        "-remaining_labels_path", str(remaining), "-sidecar_path", str(sidecar),
    ]
    completed = subprocess.run(command, text=True, capture_output=True, check=False)
    if completed.returncode != 0:
        raise PreparationError(
            f"dynamic split generator failed for {scale.slug}: {completed.stderr.strip()}"
        )
    _verify_split_generator(generator, scale, directory)


def _validate_split_sidecar(
    sidecar: Path,
    scale: ScaleConfig,
    expected_initial_path: Path,
    expected_remaining_path: Path,
    initial_labels: Path,
    remaining_labels: Path,
) -> list[tuple[str, str, str]]:
    """Strictly validate a sidecar while allowing '=' in its value text."""
    try:
        lines = sidecar.read_text(encoding="utf-8").splitlines(keepends=True)
    except (OSError, UnicodeError) as error:
        raise PreparationError(f"failed to read dynamic split sidecar: {sidecar}") from error
    if len(lines) != len(SIDECAR_KEYS):
        raise PreparationError("dynamic split sidecar has missing or extra fields")

    expected = {
        "format_version": "1",
        "generator_version": SIDECAR_GENERATOR_VERSION,
        "N": str(scale.n),
        "seed": "2025",
        "initial_size": str(scale.initial_size),
        "initial_count": str(scale.initial_size),
        "remaining_count": str(scale.n - scale.initial_size),
        "initial_path": str(expected_initial_path.resolve()),
        "remaining_path": str(expected_remaining_path.resolve()),
        "initial_size_bytes": str(initial_labels.stat().st_size),
        "remaining_size_bytes": str(remaining_labels.stat().st_size),
        "initial_sha256": sha256_file(initial_labels),
        "remaining_sha256": sha256_file(remaining_labels),
    }
    parsed: list[tuple[str, str, str]] = []
    for expected_key, line in zip(SIDECAR_KEYS, lines):
        content = line.rstrip("\r\n")
        ending = line[len(content):]
        if not content or "=" not in content:
            raise PreparationError("malformed dynamic split sidecar")
        key, value = content.split("=", 1)
        if key != expected_key or not value:
            raise PreparationError("dynamic split sidecar keys are invalid or reordered")
        if value != expected[key]:
            raise PreparationError(f"dynamic split sidecar value mismatch: {key}")
        parsed.append((key, value, ending))
    return parsed


def _rewrite_split_sidecar_paths(
    sidecar: Path, scale: ScaleConfig, staging_initial: Path, staging_remaining: Path,
    final_initial: Path, final_remaining: Path,
) -> None:
    """Retarget only validated path RHS values, then validate the finished sidecar."""
    parsed = _validate_split_sidecar(
        sidecar, scale, staging_initial, staging_remaining, staging_initial, staging_remaining
    )
    final_paths = {
        "initial_path": str(final_initial.resolve()),
        "remaining_path": str(final_remaining.resolve()),
    }

    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{sidecar.name}.", dir=sidecar.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as output:
            output.write("".join(
                f"{key}={final_paths.get(key, value)}{ending}"
                for key, value, ending in parsed
            ))
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, sidecar)
    except BaseException:
        if temporary.exists():
            temporary.unlink()
        raise
    _validate_split_sidecar(
        sidecar, scale, final_initial, final_remaining, staging_initial, staging_remaining
    )


def _atomic_noreplace_rename(source: Path, destination: Path) -> None:
    """Move a directory without ever replacing an existing destination."""
    if os.name == "nt":
        # Windows os.rename fails if destination already exists.
        os.rename(source, destination)
        return
    try:
        library = ctypes.CDLL(None, use_errno=True)
        renameat2 = library.renameat2
    except AttributeError as error:
        raise PreparationError("atomic no-replace rename is unavailable on this platform") from error
    renameat2.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    renameat2.restype = ctypes.c_int
    if renameat2(-100, os.fsencode(source), -100, os.fsencode(destination), 1) == 0:
        return
    error_number = ctypes.get_errno()
    if error_number == errno.EEXIST:
        raise PreparationError(f"output directory exists; refusing overwrite: {destination}")
    if error_number in (errno.EINVAL, errno.ENOSYS, errno.EOPNOTSUPP):
        _drvfs_noreplace_rename(source, destination, error_number)
        return
    raise OSError(error_number, os.strerror(error_number), destination)


def _wsl_windows_path(path: Path) -> str:
    completed = subprocess.run(
        ["wslpath", "-w", str(path)], text=True, capture_output=True, check=False
    )
    if completed.returncode != 0 or not completed.stdout.strip():
        raise PreparationError("unable to translate DrvFS publication path")
    translated = completed.stdout.strip()
    if re.fullmatch(r"[A-Za-z]:\\.*", translated) is None:
        raise PreparationError("publication path is not a Windows drive-letter DrvFS path")
    round_trip = subprocess.run(
        ["wslpath", "-u", translated], text=True, capture_output=True, check=False
    )
    if round_trip.returncode != 0 or Path(round_trip.stdout.strip()).resolve() != path.resolve():
        raise PreparationError("ambiguous DrvFS publication path translation")
    return translated


def _drvfs_noreplace_rename(source: Path, destination: Path, error_number: int) -> None:
    """Use Windows' no-replace Directory.Move only for unsupported WSL DrvFS renameat2."""
    if sys.platform != "linux" or not os.environ.get("WSL_INTEROP"):
        raise OSError(error_number, os.strerror(error_number), destination)
    source_windows = _wsl_windows_path(source)
    destination_windows = _wsl_windows_path(destination)
    if source_windows[:2].casefold() != destination_windows[:2].casefold():
        raise PreparationError("DrvFS publication paths are not on the same Windows volume")
    if not TRUSTED_POWERSHELL.is_file():
        raise PreparationError("trusted Windows PowerShell executable is unavailable")
    command = (
        "$s=$env:DSG_PUBLISH_SOURCE;$d=$env:DSG_PUBLISH_DESTINATION;"
        "if([IO.Directory]::Exists($d)-or [IO.File]::Exists($d)){exit 17};"
        "[IO.Directory]::Move($s,$d)"
    )
    encoded = base64.b64encode(command.encode("utf-16-le")).decode("ascii")
    environment = os.environ.copy()
    # WSL only propagates explicit interop variables to Windows children. Keep
    # the paths out of the command line and let WSLENV perform path conversion.
    environment["DSG_PUBLISH_SOURCE"] = str(source)
    environment["DSG_PUBLISH_DESTINATION"] = str(destination)
    wslenv = environment.get("WSLENV", "")
    additions = "DSG_PUBLISH_SOURCE/p:DSG_PUBLISH_DESTINATION/p"
    environment["WSLENV"] = f"{wslenv}:{additions}" if wslenv else additions
    completed = subprocess.run(
        [str(TRUSTED_POWERSHELL), "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
         "-EncodedCommand", encoded],
        text=True, capture_output=True, check=False, env=environment,
        encoding="utf-8", errors="replace",
    )
    if completed.returncode == 17:
        raise PreparationError(f"output directory exists; refusing overwrite: {destination}")
    if completed.returncode != 0:
        raise PreparationError(
            "DrvFS no-replace publication failed: "
            f"{completed.stderr.strip() or completed.stdout.strip()}"
        )


def _artifact(path: Path) -> dict[str, object]:
    return {"bytes": path.stat().st_size, "sha256": sha256_file(path)}


def prepare(args: argparse.Namespace) -> None:
    scales = _parse_scale_spec(args.scale_spec)
    if os.path.lexists(args.output):
        raise PreparationError(f"output directory exists; refusing overwrite: {args.output}")
    if not args.split_generator.is_file():
        raise PreparationError(f"split generator is not a regular file: {args.split_generator}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{args.output.name}.staging.", dir=args.output.parent))
    final_root = args.output.resolve()
    try:
        source_internal = staging / "canonical-data.bin"
        base = scan_and_convert_fvecs(args.base, source_internal, scales[-1].n)
        query = scan_and_convert_fvecs(args.query, staging / "query.bin", 1)
        if query.dimension != base.dimension:
            raise PreparationError("base/query dimension mismatch")
        data_paths: list[Path] = []
        for scale in scales:
            directory = staging / scale.slug
            directory.mkdir()
            data = directory / "data.bin"
            write_vector_prefix(source_internal, data, scale.n, base.dimension)
            data_paths.append(data)
        step2_equal = _verify_step2_vector(args.step2_data, data_paths[0])
        vector_audit = audit_vector_prefixes(data_paths, base.dimension)
        vector_audit.update({
            "status": "PASS", "dimension": base.dimension,
            "source_sha256": base.source_sha256,
            "step2_100k_byte_equal": step2_equal,
            "query_sha256": sha256_file(staging / "query.bin"),
        })
        attribute_paths = _write_attribute_prefixes(scales, staging)
        attribute_audit = _audit_attribute_prefixes(attribute_paths, args.step2_attributes)
        for scale, data, attributes in zip(scales, data_paths, attribute_paths):
            directory = staging / scale.slug
            _run_split_generator(args.split_generator, scale, directory)
            _rewrite_split_sidecar_paths(
                directory / "dynamic_split.txt",
                scale,
                directory / "initial_labels.bin",
                directory / "remaining_labels.bin",
                final_root / scale.slug / "initial_labels.bin",
                final_root / scale.slug / "remaining_labels.bin",
            )
            atomic_json(directory / "scale_manifest.json", {
                "format_version": 1,
                "count": scale.n,
                "dimension": base.dimension,
                "source_sha256": base.source_sha256,
                "internal_source_sha256": base.sha256,
                "schedule": {"initial_size": scale.initial_size, "batch_size": scale.batch_size, "split_seed": 2025},
                "common_query": _artifact(staging / "query.bin"),
                "artifacts": {
                    "data": _artifact(data), "attributes": _artifact(attributes),
                    "initial_labels": _artifact(directory / "initial_labels.bin"),
                    "remaining_labels": _artifact(directory / "remaining_labels.bin"),
                    "dynamic_split": _artifact(directory / "dynamic_split.txt"),
                },
            })
        atomic_json(staging / "dataset_scale_audit.json", vector_audit)
        atomic_json(staging / "attribute_prefix_audit.json", attribute_audit)
        (staging / "canonical-data.bin").unlink()
        _atomic_noreplace_rename(staging, final_root)
    except BaseException as error:
        detail = f"staging preserved for diagnosis at {staging}"
        if isinstance(error, Exception):
            raise PreparationError(f"{error}; {detail}") from error
        error.add_note(detail)
        raise


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--query", type=Path, required=True)
    parser.add_argument("--step2-data", type=Path, required=True)
    parser.add_argument("--step2-attributes", type=Path, required=True)
    parser.add_argument("--split-generator", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scale-spec")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    try:
        prepare(parse_args(argv))
    except (OSError, PreparationError, struct.error, ValueError) as error:
        print(f"SIFT scalability preparation error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
