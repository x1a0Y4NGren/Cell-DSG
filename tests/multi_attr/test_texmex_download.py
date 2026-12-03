#!/usr/bin/env python3

import argparse
import contextlib
import hashlib
import io
import json
import socket
import subprocess
import tarfile
import tempfile
import threading
import unittest
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


MEMBERS = {
    "fixture/fixture_base.fvecs": b"base-records",
    "fixture/fixture_query.fvecs": b"query-records",
    "fixture/fixture_learn.fvecs": b"learn-records",
    "fixture/fixture_groundtruth.ivecs": b"truth-records",
}


def make_archive(path: Path, additions=None):
    entries = dict(MEMBERS)
    if additions:
        entries.update(additions)
    with tarfile.open(path, "w:gz") as archive:
        for name, payload in entries.items():
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            archive.addfile(info, io.BytesIO(payload))


def write_catalog(path: Path, url: str, official_md5=None):
    path.write_text(json.dumps({
        "format_version": 1,
        "datasets": {
            "sift1m": {
                "url": url,
                "archive_name": "sift.tar.gz",
                "base_member": "fixture/fixture_base.fvecs",
                "query_member": "fixture/fixture_query.fvecs",
                "learn_member": "fixture/fixture_learn.fvecs",
                "groundtruth_member": "fixture/fixture_groundtruth.ivecs",
                "base_count": 1,
                "query_count": 1,
                "dimension": 2,
                "distance": "squared_l2",
                "count_note": "verify fixture",
                "citation": "fixture",
                "redistribution_notice": "Fixture data is not redistributed.",
                **({
                    "official_md5": official_md5,
                    "official_md5_url": url.rsplit("/", 1)[0] + "/MD5SUM",
                } if official_md5 else {}),
            }
        },
    }), encoding="utf-8")


@contextlib.contextmanager
def serve(directory: Path):
    class QuietHandler(SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(directory), **kwargs)

        def log_message(self, _format, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), QuietHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/sift.tar.gz"
    finally:
        server.shutdown()
        thread.join()
        server.server_close()


def unused_local_url():
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    return f"http://127.0.0.1:{port}/missing.tar.gz"


class TexmexDownloadTest(unittest.TestCase):
    def run_downloader(self, catalog: Path, downloads: Path, raw: Path, *extra):
        return subprocess.run([
            ARGS.python, ARGS.downloader,
            "--catalog", str(catalog),
            "--dataset", "sift1m",
            "--download-dir", str(downloads),
            "--raw-dir", str(raw),
            *extra,
        ], text=True, capture_output=True)

    def test_verified_alternate_url_records_provenance(self):
        with tempfile.TemporaryDirectory(prefix="texmex_alternate_") as temp:
            root = Path(temp)
            archive = root / "mirror" / "sift.tar.gz"
            archive.parent.mkdir()
            make_archive(archive)
            official_md5 = hashlib.md5(archive.read_bytes()).hexdigest()
            catalog = root / "catalog.json"
            canonical = unused_local_url()
            write_catalog(catalog, canonical, official_md5)
            with serve(archive.parent) as mirror_url:
                completed = self.run_downloader(
                    catalog, root / "downloads", root / "raw",
                    "--download-url", mirror_url,
                )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            manifest = json.loads(
                (root / "raw" / "download_manifest.json").read_text(encoding="utf-8")
            )
            self.assertEqual(manifest["canonical_url"], canonical)
            self.assertEqual(manifest["url"], mirror_url)
            self.assertEqual(manifest["official_md5"], official_md5)
            self.assertEqual(manifest["md5"], official_md5)

            bad_root = root / "bad"
            write_catalog(catalog, canonical, "0" * 32)
            with serve(archive.parent) as mirror_url:
                rejected = self.run_downloader(
                    catalog, bad_root / "downloads", bad_root / "raw",
                    "--download-url", mirror_url,
                )
            self.assertNotEqual(rejected.returncode, 0)
            self.assertIn("md5", rejected.stderr.lower())
            self.assertFalse((bad_root / "raw" / "download_manifest.json").exists())

    def test_download_hashes_and_extracts_expected_members(self):
        with tempfile.TemporaryDirectory(prefix="texmex_download_") as temp:
            root = Path(temp)
            archive = root / "server" / "sift.tar.gz"
            archive.parent.mkdir()
            make_archive(archive)
            with serve(archive.parent) as url:
                catalog = root / "catalog.json"
                write_catalog(catalog, url)
                completed = self.run_downloader(
                    catalog, root / "downloads", root / "raw"
                )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            manifest_path = root / "raw" / "download_manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(manifest["dataset"], "sift1m")
            self.assertEqual(
                manifest["sha256"], hashlib.sha256(archive.read_bytes()).hexdigest()
            )
            self.assertEqual(manifest["size_bytes"], archive.stat().st_size)
            self.assertEqual(
                (root / "raw" / "fixture_base.fvecs").read_bytes(),
                MEMBERS["fixture/fixture_base.fvecs"],
            )
            self.assertEqual(len(manifest["members"]), 4)
            self.assertEqual(len(manifest["source_catalog_sha256"]), 64)
            self.assertIn("not redistributed", manifest["redistribution_notice"])

    def test_rejects_archive_path_traversal_and_unexpected_members(self):
        for bad_name in ("../escape.bin", "fixture/unexpected.bin"):
            with self.subTest(bad_name=bad_name), tempfile.TemporaryDirectory(
                prefix="texmex_bad_archive_"
            ) as temp:
                root = Path(temp)
                archive = root / "server" / "sift.tar.gz"
                archive.parent.mkdir()
                make_archive(archive, {bad_name: b"bad"})
                with serve(archive.parent) as url:
                    catalog = root / "catalog.json"
                    write_catalog(catalog, url)
                    completed = self.run_downloader(
                        catalog, root / "downloads", root / "raw"
                    )
                self.assertNotEqual(completed.returncode, 0)
                self.assertFalse((root / "raw" / "download_manifest.json").exists())
                self.assertFalse((root / "escape.bin").exists())

    def test_refuses_mismatched_completed_archive(self):
        with tempfile.TemporaryDirectory(prefix="texmex_existing_") as temp:
            root = Path(temp)
            archive = root / "server" / "sift.tar.gz"
            archive.parent.mkdir()
            make_archive(archive)
            downloads = root / "downloads"
            downloads.mkdir()
            completed_archive = downloads / "sift.tar.gz"
            completed_archive.write_bytes(b"not-the-source-archive")
            before = completed_archive.read_bytes()
            with serve(archive.parent) as url:
                catalog = root / "catalog.json"
                write_catalog(catalog, url)
                completed = self.run_downloader(catalog, downloads, root / "raw")
            self.assertNotEqual(completed.returncode, 0)
            self.assertEqual(completed_archive.read_bytes(), before)
            self.assertFalse((root / "raw" / "download_manifest.json").exists())

    def test_recovers_from_interrupted_partial_file(self):
        with tempfile.TemporaryDirectory(prefix="texmex_partial_") as temp:
            root = Path(temp)
            archive = root / "server" / "sift.tar.gz"
            archive.parent.mkdir()
            make_archive(archive)
            downloads = root / "downloads"
            downloads.mkdir()
            (downloads / "sift.tar.gz.part").write_bytes(b"interrupted")
            with serve(archive.parent) as url:
                catalog = root / "catalog.json"
                write_catalog(catalog, url)
                completed = self.run_downloader(catalog, downloads, root / "raw")
            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertFalse((downloads / "sift.tar.gz.part").exists())
            self.assertEqual(
                (downloads / "sift.tar.gz").read_bytes(), archive.read_bytes()
            )

    def test_unreachable_source_writes_manual_instructions(self):
        with tempfile.TemporaryDirectory(prefix="texmex_unreachable_") as temp:
            root = Path(temp)
            catalog = root / "catalog.json"
            write_catalog(catalog, unused_local_url())
            completed = self.run_downloader(
                catalog, root / "downloads", root / "raw"
            )
            self.assertNotEqual(completed.returncode, 0)
            instructions = root / "downloads" / "sift1m-manual-download.txt"
            self.assertTrue(instructions.is_file())
            self.assertIn("sift.tar.gz", instructions.read_text(encoding="utf-8"))
            self.assertFalse((root / "raw" / "download_manifest.json").exists())


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--downloader", required=True)
    parser.add_argument("--catalog", required=True)
    parser.add_argument("--python", default="python3")
    return parser.parse_args()


if __name__ == "__main__":
    ARGS = parse_args()
    unittest.main(argv=["test_texmex_download.py"])
