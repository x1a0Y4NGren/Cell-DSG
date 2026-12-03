#!/usr/bin/env python3

import argparse
import hashlib
import json
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path


def write_fvecs(path: Path, rows: list[tuple[float, ...]]) -> None:
    with path.open("wb") as output:
        for row in rows:
            output.write(struct.pack("<i", len(row)))
            output.write(struct.pack(f"<{len(row)}f", *row))


def read_internal(path: Path) -> tuple[int, int, list[tuple[float, ...]]]:
    raw = path.read_bytes()
    count, dimension = struct.unpack_from("<II", raw, 0)
    rows = []
    offset = 8
    for _ in range(count):
        rows.append(struct.unpack_from(f"<{dimension}f", raw, offset))
        offset += dimension * 4
    if offset != len(raw):
        raise AssertionError("internal vector fixture contains trailing bytes")
    return count, dimension, rows


class PrepareTexmexDatasetTest(unittest.TestCase):
    def run_converter(
        self, base: Path, query: Path, output: Path, base_limit: int | None = 3
    ):
        command = [
            ARGS.python, ARGS.converter,
            "--base", str(base),
            "--query", str(query),
            "--output-dir", str(output),
        ]
        if base_limit is not None:
            command.extend(("--base-limit", str(base_limit)))
        return subprocess.run(command, text=True, capture_output=True)

    def test_streams_base_limit_and_preserves_all_queries(self):
        with tempfile.TemporaryDirectory(prefix="prepare_texmex_") as temp:
            root = Path(temp)
            base = root / "base.fvecs"
            query = root / "query.fvecs"
            base_rows = [
                (1.0, 1.5), (2.0, 2.5), (3.0, 3.5),
                (4.0, 4.5), (5.0, 5.5),
            ]
            query_rows = [(10.0, 10.5), (11.0, 11.5), (12.0, 12.5)]
            write_fvecs(base, base_rows)
            write_fvecs(query, query_rows)
            output = root / "prepared"

            completed = self.run_converter(base, query, output)

            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertEqual(read_internal(output / "data.bin"), (3, 2, base_rows[:3]))
            self.assertEqual(read_internal(output / "query.bin"), (3, 2, query_rows))
            manifest = json.loads(
                (output / "conversion_manifest.json").read_text(encoding="utf-8")
            )
            self.assertEqual(manifest["format_version"], 1)
            self.assertEqual(manifest["dtype"], "float32")
            self.assertEqual(manifest["endianness"], "little")
            self.assertEqual(manifest["distance"], "squared_l2")
            self.assertEqual(manifest["base"]["source_count"], 5)
            self.assertEqual(manifest["base"]["output_count"], 3)
            self.assertEqual(manifest["base"]["dimension"], 2)
            self.assertEqual(manifest["query"]["source_count"], 3)
            self.assertEqual(manifest["query"]["output_count"], 3)
            self.assertEqual(
                manifest["base"]["source_sha256"],
                hashlib.sha256(base.read_bytes()).hexdigest(),
            )
            first_payload = struct.pack("<2f", *base_rows[0])
            last_payload = struct.pack("<2f", *base_rows[2])
            self.assertEqual(
                manifest["base"]["first_vector_sha256"],
                hashlib.sha256(first_payload).hexdigest(),
            )
            self.assertEqual(
                manifest["base"]["last_vector_sha256"],
                hashlib.sha256(last_payload).hexdigest(),
            )

    def assert_conversion_failure(
        self,
        base_bytes: bytes,
        query_bytes: bytes,
        expected_error: str,
        base_limit: int | None = 1,
    ):
        with tempfile.TemporaryDirectory(prefix="prepare_texmex_bad_") as temp:
            root = Path(temp)
            base = root / "base.fvecs"
            query = root / "query.fvecs"
            output = root / "prepared"
            base.write_bytes(base_bytes)
            query.write_bytes(query_bytes)
            completed = self.run_converter(base, query, output, base_limit)
            self.assertNotEqual(completed.returncode, 0)
            self.assertIn(expected_error, completed.stderr)
            self.assertFalse(output.exists())

    def test_rejects_empty_file(self):
        query = struct.pack("<i2f", 2, 1.0, 2.0)
        self.assert_conversion_failure(b"", query, "empty fvecs file")

    def test_rejects_nonpositive_dimension(self):
        query = struct.pack("<i2f", 2, 1.0, 2.0)
        for dimension in (0, -2):
            with self.subTest(dimension=dimension):
                self.assert_conversion_failure(
                    struct.pack("<i", dimension), query, "invalid dimension"
                )

    def test_rejects_mixed_dimensions(self):
        base = (
            struct.pack("<i2f", 2, 1.0, 2.0)
            + struct.pack("<i3f", 3, 3.0, 4.0, 5.0)
        )
        query = struct.pack("<i2f", 2, 1.0, 2.0)
        self.assert_conversion_failure(base, query, "mixed dimensions")

    def test_rejects_truncated_prefix_payload_and_trailing_bytes(self):
        query = struct.pack("<i2f", 2, 1.0, 2.0)
        cases = (
            (b"\x02\x00", "truncated dimension prefix"),
            (struct.pack("<i", 2) + struct.pack("<f", 1.0), "truncated vector payload"),
            (struct.pack("<i2f", 2, 1.0, 2.0) + b"\xff", "trailing data"),
        )
        for payload, expected in cases:
            with self.subTest(expected=expected):
                self.assert_conversion_failure(payload, query, expected)

    def test_rejects_invalid_base_limits(self):
        base = struct.pack("<i2f", 2, 1.0, 2.0)
        query = struct.pack("<i2f", 2, 1.0, 2.0)
        self.assert_conversion_failure(base, query, "base-limit must be positive", 0)
        self.assert_conversion_failure(base, query, "exceeds available records", 2)

    def test_rejects_base_query_dimension_mismatch(self):
        base = struct.pack("<i2f", 2, 1.0, 2.0)
        query = struct.pack("<i3f", 3, 1.0, 2.0, 3.0)
        self.assert_conversion_failure(base, query, "base/query dimension mismatch")

    def test_refuses_existing_output_directory(self):
        with tempfile.TemporaryDirectory(prefix="prepare_texmex_existing_") as temp:
            root = Path(temp)
            base = root / "base.fvecs"
            query = root / "query.fvecs"
            write_fvecs(base, [(1.0, 2.0)])
            write_fvecs(query, [(3.0, 4.0)])
            output = root / "prepared"
            output.mkdir()
            sentinel = output / "sentinel"
            sentinel.write_text("keep", encoding="utf-8")
            completed = self.run_converter(base, query, output, 1)
            self.assertNotEqual(completed.returncode, 0)
            self.assertIn("refusing overwrite", completed.stderr)
            self.assertEqual(sentinel.read_text(encoding="utf-8"), "keep")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--converter", required=True)
    parser.add_argument("--python", default="python3")
    return parser.parse_args()


if __name__ == "__main__":
    ARGS = parse_args()
    unittest.main(argv=["test_prepare_texmex_dataset.py"])
