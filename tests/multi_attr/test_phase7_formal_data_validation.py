#!/usr/bin/env python3

import argparse
import hashlib
import json
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


def digest(path: Path, algorithm: str = "sha256") -> str:
    value = hashlib.new(algorithm)
    value.update(path.read_bytes())
    return value.hexdigest()


def fixture(root: Path, dataset: str) -> tuple[Path, Path, Path]:
    prepared = root / dataset / "prepared"
    pilot = root / dataset / "pilot100k"
    raw = root / dataset / "raw"
    for directory in (prepared, pilot, raw):
        directory.mkdir(parents=True)
    data = prepared / "data.bin"
    query = prepared / "query.bin"
    data.write_bytes(struct.pack("<II", 2, 3) + b"\0" * 24)
    query.write_bytes(struct.pack("<II", 2, 3) + b"\0" * 24)
    artifacts = {}
    for name, payload in (
        ("attributes.bin", b"attrs"), ("initial_labels.bin", b"initial"),
        ("remaining_labels.bin", b"remaining"), ("dynamic_split.txt", b"split"),
    ):
        path = pilot / name
        path.write_bytes(payload)
        key = {
            "attributes.bin": "attributes", "initial_labels.bin": "initial_labels",
            "remaining_labels.bin": "remaining_labels",
            "dynamic_split.txt": "dynamic_split_sidecar",
        }[name]
        artifacts[key] = {"bytes": len(payload), "sha256": digest(path)}
    manifest = pilot / "dataset_manifest.json"
    manifest.write_text(json.dumps({
        "dataset": dataset, "parameters": {"attribute_seed": 2025,
        "split_seed": 2025, "N": 2, "initial_size": 1},
        "vectors": {
            "data": {"path": str(data), "count": 2, "dimension": 3,
                     "bytes": data.stat().st_size, "sha256": digest(data)},
            "query": {"path": str(query), "count": 2, "dimension": 3,
                      "bytes": query.stat().st_size, "sha256": digest(query)},
        }, "artifacts": artifacts,
        "test_query_ids": [0], "validation_query_ids": [1],
    }), encoding="utf-8")
    archive = root / f"{dataset}.tar.gz"
    archive.write_bytes((dataset + " archive").encode())
    download = raw / "download_manifest.json"
    download.write_text(json.dumps({
        "dataset": dataset.replace("100k", "1m"),
        "archive_name": archive.name, "size_bytes": archive.stat().st_size,
        "md5": digest(archive, "md5"), "official_md5": digest(archive, "md5"),
        "sha256": digest(archive), "members": [],
    }), encoding="utf-8")
    return manifest, download, archive


class FormalDataValidationTest(unittest.TestCase):
    def test_success_and_hash_split_failures(self):
        with tempfile.TemporaryDirectory(prefix="phase7_data_validation_") as temp:
            root = Path(temp)
            arguments = []
            manifests = []
            for dataset in ("toy_a100k", "toy_b100k"):
                manifest, download, archive = fixture(root, dataset)
                manifests.append(manifest)
                arguments.extend([
                    "--dataset-manifest", str(manifest),
                    "--download-manifest", str(download),
                    "--archive", str(archive),
                ])
            output = root / "valid.json"
            completed = subprocess.run(
                [sys.executable, ARGS.validator, *arguments, "--output", str(output)],
                text=True, capture_output=True,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            report = json.loads(output.read_text())
            self.assertEqual(report["status"], "SUCCESS")
            self.assertEqual(len(report["datasets"]), 2)

            document = json.loads(manifests[0].read_text())
            document["test_query_ids"] = [0, 1]
            manifests[0].write_text(json.dumps(document))
            failed = subprocess.run(
                [sys.executable, ARGS.validator, *arguments,
                 "--output", str(root / "overlap.json")],
                text=True, capture_output=True,
            )
            self.assertNotEqual(failed.returncode, 0)
            self.assertFalse((root / "overlap.json").exists())

            document["test_query_ids"] = [0]
            document["vectors"]["data"]["sha256"] = "0" * 64
            manifests[0].write_text(json.dumps(document))
            failed = subprocess.run(
                [sys.executable, ARGS.validator, *arguments,
                 "--output", str(root / "hash.json")],
                text=True, capture_output=True,
            )
            self.assertNotEqual(failed.returncode, 0)
            self.assertFalse((root / "hash.json").exists())


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--validator", required=True)
    return parser.parse_args()


if __name__ == "__main__":
    ARGS = parse_args()
    unittest.main(argv=["test_phase7_formal_data_validation.py"])
