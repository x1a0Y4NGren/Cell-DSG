#!/usr/bin/env python3

"""Shared pure-Python contracts for the Phase 8 scalability benchmark."""

import argparse
import hashlib
import json
import math
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Sequence


@dataclass(frozen=True)
class ScaleConfig:
    n: int
    slug: str
    initial_size: int
    batch_size: int


SCALES = (
    ScaleConfig(100_000, "100k", 25_000, 5_000),
    ScaleConfig(250_000, "250k", 62_500, 12_500),
    ScaleConfig(500_000, "500k", 125_000, 25_000),
    ScaleConfig(1_000_000, "1m", 250_000, 50_000),
)


def map_a0_bound(value: int, n: int) -> int:
    if not 0 <= value <= 99_999 or n <= 1:
        raise ValueError("invalid normalized a0 input")
    return (value * (n - 1) + 49_999) // 99_999


def safe_child_rss_cap(mem_total_bytes: int) -> int:
    if mem_total_bytes <= 0:
        raise ValueError("MemTotal must be positive")
    return min(28 * 1024**3, (mem_total_bytes * 85) // 100)


def sha256_file(path: Path) -> str:
    path = Path(path)
    if path.is_symlink():
        raise ValueError(f"refusing symlink: {path}")
    if not path.is_file():
        raise ValueError(f"not a regular file: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolved_root(root: Path) -> tuple[Path, Path]:
    root = Path(root)
    if root.is_symlink():
        raise ValueError(f"refusing symlink root: {root}")
    if not root.exists() or not root.is_dir():
        raise ValueError(f"root is not a directory: {root}")
    return root, root.resolve()


def _relative_path(value: object) -> Path:
    if not isinstance(value, str) or not value:
        raise ValueError("catalog paths must be non-empty strings")
    if "\\" in value:
        raise ValueError(f"catalog path is not POSIX: {value!r}")
    relative = PurePosixPath(value)
    if relative.is_absolute() or any(part in ("", ".", "..") for part in relative.parts):
        raise ValueError(f"catalog path must stay relative to root: {value!r}")
    return Path(*relative.parts)


def _safe_catalog_file(root: Path, root_resolved: Path, relative: object) -> Path:
    relative_path = _relative_path(relative)
    candidate = root
    for component in relative_path.parts:
        candidate /= component
        if candidate.is_symlink():
            raise ValueError(f"refusing symlink path component: {relative}")
    candidate_resolved = candidate.resolve()
    try:
        candidate_resolved.relative_to(root_resolved)
    except ValueError as error:
        raise ValueError(f"artifact is outside root: {relative}") from error
    if not candidate.is_file():
        raise ValueError(f"cataloged artifact is not a regular file: {relative}")
    return candidate


def checksum_tree(root: Path) -> dict[str, dict[str, object]]:
    root, root_resolved = _resolved_root(Path(root))
    catalog: dict[str, dict[str, object]] = {}
    for candidate in sorted(root.rglob("*"), key=lambda path: path.relative_to(root).as_posix()):
        relative = candidate.relative_to(root).as_posix()
        if candidate.is_symlink():
            raise ValueError(f"refusing symlink in tree: {relative}")
        if candidate.is_dir():
            candidate_resolved = candidate.resolve()
            try:
                candidate_resolved.relative_to(root_resolved)
            except ValueError as error:
                raise ValueError(f"tree entry is outside root: {relative}") from error
            continue
        if not candidate.is_file():
            raise ValueError(f"tree entry is not a regular file: {relative}")
        safe_candidate = _safe_catalog_file(root, root_resolved, relative)
        catalog[relative] = {
            "size": safe_candidate.stat().st_size,
            "sha256": sha256_file(safe_candidate),
        }
    return catalog


def validate_checksum_tree(root: Path, expected: dict) -> None:
    root, root_resolved = _resolved_root(Path(root))
    if not isinstance(expected, dict):
        raise ValueError("checksum catalog must be a JSON object")
    for relative, metadata in expected.items():
        candidate = _safe_catalog_file(root, root_resolved, relative)
        if not isinstance(metadata, dict):
            raise ValueError(f"invalid checksum metadata for {relative}")
        if set(metadata) != {"size", "sha256"}:
            raise ValueError(f"invalid checksum metadata for {relative}")
        size = metadata["size"]
        digest = metadata["sha256"]
        if isinstance(size, bool) or not isinstance(size, int) or size < 0:
            raise ValueError(f"invalid size for {relative}")
        if not isinstance(digest, str) or len(digest) != hashlib.sha256().digest_size * 2:
            raise ValueError(f"invalid SHA-256 for {relative}")
        if candidate.stat().st_size != size:
            raise ValueError(f"size mismatch for {relative}")
        if sha256_file(candidate) != digest:
            raise ValueError(f"SHA-256 mismatch for {relative}")


def atomic_json(path: Path, value: object) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            json.dump(value, handle, ensure_ascii=False, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
        temporary_path = None
    finally:
        if temporary_path is not None:
            try:
                temporary_path.unlink()
            except FileNotFoundError:
                pass


def stable_qualified(recalls: Sequence[float]) -> bool:
    if len(recalls) != 5:
        raise ValueError("StableQualified requires exactly five recalls")
    return all(math.isfinite(value) and value >= 0.985 for value in recalls)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="validate-tree")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--catalog-sha256", required=True)
    args = parser.parse_args(argv)
    try:
        actual_catalog_sha256 = sha256_file(args.catalog)
        if actual_catalog_sha256 != args.catalog_sha256:
            raise ValueError("catalog SHA-256 does not match --catalog-sha256")
        with args.catalog.open("r", encoding="utf-8") as handle:
            catalog = json.load(handle)
        validate_checksum_tree(args.root, catalog)
    except (OSError, TypeError, ValueError, json.JSONDecodeError) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
