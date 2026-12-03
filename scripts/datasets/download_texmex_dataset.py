#!/usr/bin/env python3
"""Download and safely extract one canonical TEXMEX benchmark archive."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tarfile
import tempfile
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Optional


class AcquisitionError(RuntimeError):
    pass


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def md5_file(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise


def load_catalog(path: Path, dataset: str) -> tuple[dict, str]:
    try:
        raw = path.read_bytes()
        catalog = json.loads(raw.decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise AcquisitionError(f"failed to load source catalogue {path}: {error}")
    if catalog.get("format_version") != 1 or not isinstance(
        catalog.get("datasets"), dict
    ):
        raise AcquisitionError("source catalogue schema is invalid")
    if dataset not in catalog["datasets"]:
        raise AcquisitionError(f"dataset is not present in source catalogue: {dataset}")
    entry = catalog["datasets"][dataset]
    required = {
        "url", "archive_name", "base_member", "query_member", "learn_member",
        "groundtruth_member", "distance", "redistribution_notice",
    }
    if not isinstance(entry, dict) or not required.issubset(entry):
        raise AcquisitionError(f"source catalogue entry is incomplete: {dataset}")
    official_md5 = entry.get("official_md5")
    official_md5_url = entry.get("official_md5_url")
    if (official_md5 is None) != (official_md5_url is None):
        raise AcquisitionError("official_md5 and official_md5_url must appear together")
    if official_md5 is not None and (
        not isinstance(official_md5, str)
        or len(official_md5) != 32
        or any(character not in "0123456789abcdef" for character in official_md5)
    ):
        raise AcquisitionError("official_md5 must be 32 lowercase hexadecimal characters")
    archive_name = Path(entry["archive_name"])
    if archive_name.is_absolute() or len(archive_name.parts) != 1:
        raise AcquisitionError("archive_name must be a safe filename")
    return entry, hashlib.sha256(raw).hexdigest()


def expected_members(entry: dict) -> tuple[str, ...]:
    return tuple(
        entry[key]
        for key in (
            "base_member", "query_member", "learn_member", "groundtruth_member"
        )
    )


def safe_member_name(name: str) -> bool:
    candidate = PurePosixPath(name)
    return bool(name) and not candidate.is_absolute() and ".." not in candidate.parts


def validate_members(archive_path: Path, entry: dict) -> list[tarfile.TarInfo]:
    wanted = set(expected_members(entry))
    try:
        with tarfile.open(archive_path, "r:*") as archive:
            members = archive.getmembers()
    except (OSError, tarfile.TarError) as error:
        raise AcquisitionError(f"invalid TEXMEX archive {archive_path}: {error}")
    files: list[tarfile.TarInfo] = []
    for member in members:
        if not safe_member_name(member.name):
            raise AcquisitionError(f"unsafe archive member: {member.name}")
        if member.isdir():
            continue
        if not member.isfile():
            raise AcquisitionError(f"unsupported archive member type: {member.name}")
        files.append(member)
    actual = {member.name for member in files}
    if actual != wanted:
        missing = sorted(wanted - actual)
        unexpected = sorted(actual - wanted)
        raise AcquisitionError(
            f"archive member set mismatch; missing={missing}, unexpected={unexpected}"
        )
    return sorted(files, key=lambda member: member.name)


def download_to_partial(url: str, partial_path: Path) -> None:
    partial_path.parent.mkdir(parents=True, exist_ok=True)
    offset = partial_path.stat().st_size if partial_path.exists() else 0
    request = urllib.request.Request(url, headers={"User-Agent": "Cell-DSG/phase7"})
    if offset:
        request.add_header("Range", f"bytes={offset}-")
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            append = offset > 0 and getattr(response, "status", None) == 206
            mode = "ab" if append else "wb"
            with partial_path.open(mode) as output:
                shutil.copyfileobj(response, output, length=1024 * 1024)
                output.flush()
                os.fsync(output.fileno())
    except (OSError, urllib.error.URLError) as error:
        raise AcquisitionError(f"download failed for {url}: {error}")


def write_manual_instructions(
    download_dir: Path,
    dataset: str,
    entry: dict,
    download_url: str,
    error: Exception,
) -> None:
    download_dir.mkdir(parents=True, exist_ok=True)
    path = download_dir / f"{dataset}-manual-download.txt"
    text = (
        f"Automatic download failed: {error}\n\n"
        f"Download this archive manually:\n{download_url}\n\n"
        f"Canonical source:\n{entry['url']}\n\n"
        f"Place it at:\n{download_dir / entry['archive_name']}\n\n"
        "Re-run the same command. The archive will be validated before extraction.\n"
    )
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(text, encoding="utf-8", newline="\n")
    os.replace(temporary, path)


def extract_selected_members(
    archive_path: Path,
    members: list[tarfile.TarInfo],
    raw_dir: Path,
) -> tuple[list[dict], Path]:
    raw_dir.parent.mkdir(parents=True, exist_ok=True)
    if raw_dir.exists():
        if any(raw_dir.iterdir()):
            raise AcquisitionError(f"raw directory is not empty; refusing overwrite: {raw_dir}")
        raw_dir.rmdir()
    staging = Path(tempfile.mkdtemp(prefix=f".{raw_dir.name}.staging.", dir=raw_dir.parent))
    records: list[dict] = []
    try:
        with tarfile.open(archive_path, "r:*") as archive:
            for member in members:
                source = archive.extractfile(member)
                if source is None:
                    raise AcquisitionError(f"failed to read archive member: {member.name}")
                output_name = PurePosixPath(member.name).name
                target = staging / output_name
                with source, target.open("wb") as output:
                    shutil.copyfileobj(source, output, length=1024 * 1024)
                    output.flush()
                    os.fsync(output.fileno())
                records.append({
                    "archive_member": member.name,
                    "output_name": output_name,
                    "size_bytes": target.stat().st_size,
                    "sha256": sha256_file(target),
                })
        return records, staging
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def acquire(
    dataset: str,
    catalog_path: Path,
    download_dir: Path,
    raw_dir: Path,
    download_url: Optional[str] = None,
) -> None:
    entry, catalog_hash = load_catalog(catalog_path, dataset)
    acquisition_url = download_url or entry["url"]
    if download_url and not entry.get("official_md5"):
        raise AcquisitionError(
            "--download-url requires an official_md5 in the source catalogue"
        )
    download_dir.mkdir(parents=True, exist_ok=True)
    archive_path = download_dir / entry["archive_name"]
    partial_path = archive_path.with_name(f"{archive_path.name}.part")

    if archive_path.exists():
        members = validate_members(archive_path, entry)
    else:
        try:
            download_to_partial(acquisition_url, partial_path)
            members = validate_members(partial_path, entry)
            if entry.get("official_md5") and md5_file(partial_path) != entry["official_md5"]:
                raise AcquisitionError(
                    f"official MD5 mismatch for downloaded archive: {partial_path}"
                )
        except AcquisitionError as error:
            write_manual_instructions(
                download_dir, dataset, entry, acquisition_url, error
            )
            raise
        os.replace(partial_path, archive_path)

    archive_hash = sha256_file(archive_path)
    archive_md5 = md5_file(archive_path)
    if entry.get("official_md5") and archive_md5 != entry["official_md5"]:
        raise AcquisitionError(
            f"official MD5 mismatch for completed archive: {archive_path}"
        )
    archive_size = archive_path.stat().st_size
    records, staging = extract_selected_members(archive_path, members, raw_dir)
    manifest = {
        "format_version": 1,
        "dataset": dataset,
        "url": acquisition_url,
        "canonical_url": entry["url"],
        "archive_name": entry["archive_name"],
        "acquired_at_utc": datetime.now(timezone.utc).isoformat(),
        "size_bytes": archive_size,
        "sha256": archive_hash,
        "md5": archive_md5,
        "official_md5": entry.get("official_md5"),
        "official_md5_url": entry.get("official_md5_url"),
        "members": records,
        "source_catalog_sha256": catalog_hash,
        "distance": entry["distance"],
        "redistribution_notice": entry["redistribution_notice"],
    }
    try:
        write_json_atomic(staging / "download_manifest.json", manifest)
        os.replace(staging, raw_dir)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download, validate, and safely extract a TEXMEX dataset"
    )
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--download-dir", type=Path, required=True)
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument(
        "--download-url",
        help=(
            "alternate transport URL; accepted only when the catalogue "
            "provides an official MD5"
        ),
    )
    parser.add_argument(
        "--catalog",
        type=Path,
        default=Path(__file__).with_name("texmex_sources.json"),
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        acquire(
            args.dataset,
            args.catalog,
            args.download_dir,
            args.raw_dir,
            args.download_url,
        )
    except (AcquisitionError, OSError) as error:
        print(f"TEXMEX acquisition error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
