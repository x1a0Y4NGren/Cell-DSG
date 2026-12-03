#!/usr/bin/env python3
"""Integration coverage for canonical nested SIFT scalability artifacts."""

import argparse
import hashlib
import importlib.util
import json
import random
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ATTR_MAGIC = 0x41545452
ATTR_VERSION = 1
SCALE_SPEC = "4:1:1,6:2:1,9:3:2,12:3:3"
SIDECAR_KEYS = {
    "format_version", "generator_version", "N", "seed", "initial_size",
    "initial_count", "remaining_count", "initial_path", "remaining_path",
    "initial_size_bytes", "remaining_size_bytes", "initial_sha256", "remaining_sha256",
}


def write_fvecs(path: Path, rows: list[tuple[float, ...]]) -> None:
    with path.open("wb") as output:
        for row in rows:
            output.write(struct.pack("<i", len(row)))
            output.write(struct.pack(f"<{len(row)}f", *row))


def write_internal(path: Path, rows: list[tuple[float, ...]]) -> None:
    dimension = len(rows[0])
    with path.open("wb") as output:
        output.write(struct.pack("<II", len(rows), dimension))
        for row in rows:
            output.write(struct.pack(f"<{dimension}f", *row))


def write_attributes(path: Path, n: int) -> None:
    rng = random.Random(2025)
    with path.open("wb") as output:
        output.write(struct.pack("<IIQI", ATTR_MAGIC, ATTR_VERSION, n, 3))
        for label in range(n):
            output.write(struct.pack("<3i", label, rng.randint(0, 99_999), rng.randint(0, 99_999)))


def parse_sidecar(path: Path) -> dict[str, str]:
    fields: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if "=" not in line or line.startswith("="):
            raise AssertionError(f"malformed sidecar line in {path}: {line!r}")
        key, value = line.split("=", 1)
        if key in fields:
            raise AssertionError(f"duplicate sidecar key in {path}: {key}")
        fields[key] = value
    if set(fields) != SIDECAR_KEYS:
        raise AssertionError(f"unexpected sidecar keys in {path}: {set(fields)}")
    return fields


def load_preparer():
    spec = importlib.util.spec_from_file_location("prepare_sift_scalability", ARGS.preparer)
    if spec is None or spec.loader is None:
        raise AssertionError("unable to load SIFT scalability preparer")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class Fixture:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.base = root / "base.fvecs"
        self.query = root / "query.fvecs"
        self.step2_data = root / "step2-data.bin"
        self.step2_attributes = root / "step2-attributes.bin"
        self.output = root / "prepared = output"
        self.base_rows = [tuple(float(row * 10 + column) for column in range(4)) for row in range(12)]
        self.query_rows = [tuple(float(100 + row * 10 + column) for column in range(4)) for row in range(5)]
        write_fvecs(self.base, self.base_rows)
        write_fvecs(self.query, self.query_rows)
        write_internal(self.step2_data, self.base_rows[:4])
        write_attributes(self.step2_attributes, 4)

    def command(self) -> list[str]:
        return [
            ARGS.python, ARGS.preparer,
            "--base", str(self.base),
            "--query", str(self.query),
            "--step2-data", str(self.step2_data),
            "--step2-attributes", str(self.step2_attributes),
            "--split-generator", ARGS.split_generator,
            "--output", str(self.output),
            "--scale-spec", SCALE_SPEC,
        ]

    def run(self) -> subprocess.CompletedProcess[str]:
        return subprocess.run(self.command(), text=True, capture_output=True, check=False)


def preparation_args(fixture: Fixture) -> argparse.Namespace:
    return argparse.Namespace(
        base=fixture.base, query=fixture.query, step2_data=fixture.step2_data,
        step2_attributes=fixture.step2_attributes, split_generator=Path(ARGS.split_generator),
        output=fixture.output, scale_spec=SCALE_SPEC,
    )


def fake_split_generator(module, mutate):
    def generate(generator: Path, scale: object, directory: Path) -> None:
        initial, remaining, sidecar = module._split_paths(directory)
        initial.write_bytes(b"initial")
        remaining.write_bytes(b"remaining")
        fields = {
            "format_version": "1", "generator_version": "phase5.1", "N": str(scale.n),
            "seed": "2025", "initial_size": str(scale.initial_size),
            "initial_count": str(scale.initial_size),
            "remaining_count": str(scale.n - scale.initial_size),
            "initial_path": str(initial), "remaining_path": str(remaining),
            "initial_size_bytes": str(initial.stat().st_size),
            "remaining_size_bytes": str(remaining.stat().st_size),
            "initial_sha256": module.sha256_file(initial),
            "remaining_sha256": module.sha256_file(remaining),
        }
        lines = [f"{key}={fields[key]}" for key in module.SIDECAR_KEYS]
        mutate(lines)
        sidecar.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return generate


class PrepareSiftScalabilityTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory(prefix="prepare_sift_scalability_")
        self.fixture = Fixture(Path(self.temp.name))

    def tearDown(self) -> None:
        self.temp.cleanup()

    def test_publishes_header_correct_nested_payloads(self) -> None:
        completed = self.fixture.run()
        self.assertEqual(completed.returncode, 0, completed.stderr)
        audit = json.loads((self.fixture.output / "dataset_scale_audit.json").read_text())
        self.assertEqual(audit["status"], "PASS")
        self.assertEqual(audit["dimension"], 4)
        self.assertEqual(audit["nested_payload_checks"], ["PASS", "PASS", "PASS"])
        attributes = json.loads((self.fixture.output / "attribute_prefix_audit.json").read_text())
        self.assertIs(attributes["step2_100k_byte_equal"], True)
        self.assertEqual(attributes["nested_payload_checks"], ["PASS", "PASS", "PASS"])
        expected_query = struct.pack("<II", 5, 4) + b"".join(
            struct.pack("<4f", *row) for row in self.fixture.query_rows
        )
        self.assertEqual((self.fixture.output / "query.bin").read_bytes(), expected_query)
        for n, slug in ((4, "4"), (6, "6"), (9, "9"), (12, "12")):
            scale = self.fixture.output / slug
            data = (scale / "data.bin").read_bytes()
            self.assertEqual(struct.unpack_from("<II", data), (n, 4))
            self.assertEqual(data[8:], (self.fixture.output / "12" / "data.bin").read_bytes()[8:8 + n * 16])
            attributes_payload = (scale / "attributes.bin").read_bytes()
            self.assertEqual(struct.unpack_from("<IIQI", attributes_payload), (ATTR_MAGIC, ATTR_VERSION, n, 3))
            self.assertTrue((scale / "initial_labels.bin").is_file())
            self.assertTrue((scale / "remaining_labels.bin").is_file())
            self.assertTrue((scale / "dynamic_split.txt").is_file())
            sidecar = scale / "dynamic_split.txt"
            fields = parse_sidecar(sidecar)
            self.assertEqual(fields["initial_path"], str((scale / "initial_labels.bin").resolve()))
            self.assertEqual(fields["remaining_path"], str((scale / "remaining_labels.bin").resolve()))
            verified = subprocess.run([
                ARGS.split_generator, "--verify", "-N", str(n), "-seed", "2025",
                "-initial_labels_path", str((scale / "initial_labels.bin").resolve()),
                "-remaining_labels_path", str((scale / "remaining_labels.bin").resolve()),
                "-sidecar_path", str(sidecar.resolve()),
            ], text=True, capture_output=True, check=False)
            self.assertEqual(verified.returncode, 0, verified.stderr)
            manifest = json.loads((scale / "scale_manifest.json").read_text())
            self.assertEqual(manifest["count"], n)
            self.assertEqual(
                manifest["artifacts"]["dynamic_split"]["sha256"],
                hashlib.sha256(sidecar.read_bytes()).hexdigest(),
            )

    def test_rejects_base_shorter_than_largest_scale(self) -> None:
        write_fvecs(self.fixture.base, self.fixture.base_rows[:11])
        completed = self.fixture.run()
        self.assertNotEqual(completed.returncode, 0)
        self.assertIn("required scale", completed.stderr)
        self.assertFalse(self.fixture.output.exists())

    def test_rejects_mixed_fvec_dimensions(self) -> None:
        write_fvecs(self.fixture.base, [*self.fixture.base_rows[:11], (1.0, 2.0, 3.0)])
        completed = self.fixture.run()
        self.assertNotEqual(completed.returncode, 0)
        self.assertIn("mixed dimensions", completed.stderr)
        self.assertFalse(self.fixture.output.exists())

    def test_rejects_step2_vector_mismatch(self) -> None:
        write_internal(self.fixture.step2_data, self.fixture.base_rows[1:5])
        completed = self.fixture.run()
        self.assertNotEqual(completed.returncode, 0)
        self.assertIn("Step 2 data", completed.stderr)
        self.assertFalse(self.fixture.output.exists())

    def test_rejects_step2_attribute_mismatch(self) -> None:
        payload = bytearray(self.fixture.step2_attributes.read_bytes())
        payload[-1] ^= 1
        self.fixture.step2_attributes.write_bytes(payload)
        completed = self.fixture.run()
        self.assertNotEqual(completed.returncode, 0)
        self.assertIn("Step 2 attributes", completed.stderr)
        self.assertFalse(self.fixture.output.exists())

    def test_refuses_existing_output_directory(self) -> None:
        self.fixture.output.mkdir()
        sentinel = self.fixture.output / "sentinel"
        sentinel.write_text("keep", encoding="utf-8")
        completed = self.fixture.run()
        self.assertNotEqual(completed.returncode, 0)
        self.assertIn("refusing overwrite", completed.stderr)
        self.assertEqual(sentinel.read_text(encoding="utf-8"), "keep")

    def test_rejects_invalid_sidecars_before_publication(self) -> None:
        mutations = {
            "unknown": lambda lines: lines.append("unknown=value"),
            "missing": lambda lines: lines.pop(),
            "duplicate": lambda lines: lines.insert(1, lines[0]),
            "reordered": lambda lines: lines.__setitem__(slice(0, 2), [lines[1], lines[0]]),
            "malformed": lambda lines: lines.__setitem__(2, "not-a-field"),
            "bad-value": lambda lines: lines.__setitem__(2, "N=999"),
        }
        for name, mutate in mutations.items():
            with self.subTest(name=name):
                module = load_preparer()
                original_run = module._run_split_generator
                module._run_split_generator = fake_split_generator(module, mutate)
                try:
                    with self.assertRaises(module.PreparationError):
                        module.prepare(preparation_args(self.fixture))
                finally:
                    module._run_split_generator = original_run
                self.assertFalse(self.fixture.output.exists())
                self.assertGreaterEqual(len(list(self.fixture.root.glob(".prepared = output.staging.*"))), 1)

    def test_concurrent_target_blocks_publish_and_preserves_sentinel(self) -> None:
        module = load_preparer()
        original_rename = module._atomic_noreplace_rename
        sentinel = self.fixture.output / "user-sentinel"

        def race(source: Path, destination: Path) -> None:
            if Path(destination).resolve() == self.fixture.output.resolve():
                self.fixture.output.mkdir()
                sentinel.write_text("preserve", encoding="utf-8")
            original_rename(source, destination)

        module._atomic_noreplace_rename = race
        try:
            with self.assertRaisesRegex(module.PreparationError, "refusing overwrite"):
                module.prepare(preparation_args(self.fixture))
        finally:
            module._atomic_noreplace_rename = original_rename
        self.assertEqual(sentinel.read_text(encoding="utf-8"), "preserve")

    def test_recreated_staging_path_and_sigint_are_preserved(self) -> None:
        module = load_preparer()
        original_rename = module._atomic_noreplace_rename
        recreated: list[Path] = []

        def interrupt_before_publish(source: Path, destination: Path) -> None:
            archived = Path(str(source) + ".archived")
            original_rename(source, archived)
            Path(source).mkdir()
            sentinel = Path(source) / "user-sentinel"
            sentinel.write_text("preserve", encoding="utf-8")
            recreated.append(sentinel)
            raise KeyboardInterrupt()

        module._atomic_noreplace_rename = interrupt_before_publish
        try:
            with self.assertRaises(KeyboardInterrupt):
                module.prepare(preparation_args(self.fixture))
        finally:
            module._atomic_noreplace_rename = original_rename
        self.assertEqual(recreated[0].read_text(encoding="utf-8"), "preserve")
        self.assertFalse(self.fixture.output.exists())

    @unittest.skipUnless(Path("/mnt/d").is_dir(), "requires WSL DrvFS")
    def test_drvfs_noreplace_publication_with_spaces_and_equals(self) -> None:
        module = load_preparer()
        with tempfile.TemporaryDirectory(prefix="dsg drvfs ", dir="/mnt/d") as root_text:
            root = Path(root_text)
            source = root / "source = staging"
            destination = root / "destination = output"
            source.mkdir()
            (source / "payload").write_text("published", encoding="utf-8")
            module._atomic_noreplace_rename(source, destination)
            self.assertFalse(source.exists())
            self.assertEqual((destination / "payload").read_text(encoding="utf-8"), "published")
            for name in ("empty", "nonempty"):
                blocked_source = root / f"source {name}"
                blocked_destination = root / f"destination {name}"
                blocked_source.mkdir()
                blocked_destination.mkdir()
                (blocked_source / "source-sentinel").write_text("source", encoding="utf-8")
                if name == "nonempty":
                    (blocked_destination / "destination-sentinel").write_text("destination", encoding="utf-8")
                with self.assertRaisesRegex(module.PreparationError, "refusing overwrite"):
                    module._atomic_noreplace_rename(blocked_source, blocked_destination)
                self.assertEqual((blocked_source / "source-sentinel").read_text(encoding="utf-8"), "source")
                if name == "nonempty":
                    self.assertEqual(
                        (blocked_destination / "destination-sentinel").read_text(encoding="utf-8"),
                        "destination",
                    )

    @unittest.skipUnless(Path("/mnt/d").is_dir(), "requires WSL DrvFS")
    def test_drvfs_full_preparer_uses_fallback_and_publishes_verified_sidecars(self) -> None:
        with tempfile.TemporaryDirectory(prefix="dsg full = ", dir="/mnt/d") as root_text:
            fixture = Fixture(Path(root_text))
            module = load_preparer()
            original_fallback = module._drvfs_noreplace_rename
            fallback_calls: list[tuple[Path, Path]] = []

            def observe_fallback(source: Path, destination: Path, error_number: int) -> None:
                fallback_calls.append((Path(source), Path(destination)))
                original_fallback(source, destination, error_number)

            module._drvfs_noreplace_rename = observe_fallback
            try:
                module.prepare(preparation_args(fixture))
            finally:
                module._drvfs_noreplace_rename = original_fallback

            self.assertEqual(len(fallback_calls), 1)
            self.assertTrue(fixture.output.is_dir())
            for n, slug in ((4, "4"), (6, "6"), (9, "9"), (12, "12")):
                scale = fixture.output / slug
                sidecar = scale / "dynamic_split.txt"
                fields = parse_sidecar(sidecar)
                self.assertEqual(fields["initial_path"], str((scale / "initial_labels.bin").resolve()))
                self.assertEqual(fields["remaining_path"], str((scale / "remaining_labels.bin").resolve()))
                manifest = json.loads((scale / "scale_manifest.json").read_text(encoding="utf-8"))
                self.assertEqual(
                    manifest["artifacts"]["dynamic_split"]["sha256"],
                    hashlib.sha256(sidecar.read_bytes()).hexdigest(),
                )
                verified = subprocess.run([
                    ARGS.split_generator, "--verify", "-N", str(n), "-seed", "2025",
                    "-initial_labels_path", str((scale / "initial_labels.bin").resolve()),
                    "-remaining_labels_path", str((scale / "remaining_labels.bin").resolve()),
                    "-sidecar_path", str(sidecar.resolve()),
                ], text=True, capture_output=True, check=False)
                self.assertEqual(verified.returncode, 0, verified.stderr)

    def test_reuses_streamed_base_sha_without_reopening_canonical_source(self) -> None:
        module = load_preparer()
        original_sha256_file = module.sha256_file
        source_hash_calls: list[Path] = []

        def observe_sha256(path: Path) -> str:
            if Path(path) == self.fixture.base:
                source_hash_calls.append(Path(path))
            return original_sha256_file(path)

        module.sha256_file = observe_sha256
        try:
            module.prepare(argparse.Namespace(
                base=self.fixture.base,
                query=self.fixture.query,
                step2_data=self.fixture.step2_data,
                step2_attributes=self.fixture.step2_attributes,
                split_generator=Path(ARGS.split_generator),
                output=self.fixture.output,
                scale_spec=SCALE_SPEC,
            ))
        finally:
            module.sha256_file = original_sha256_file

        self.assertEqual(source_hash_calls, [])
        expected_sha256 = hashlib.sha256(self.fixture.base.read_bytes()).hexdigest()
        audit = json.loads((self.fixture.output / "dataset_scale_audit.json").read_text())
        self.assertEqual(audit["source_sha256"], expected_sha256)
        for slug in ("4", "6", "9", "12"):
            manifest = json.loads((self.fixture.output / slug / "scale_manifest.json").read_text())
            self.assertEqual(manifest["source_sha256"], expected_sha256)

    def test_copies_vector_prefix_in_bounded_chunks(self) -> None:
        module = load_preparer()
        source = self.fixture.root / "internal-source.bin"
        module.scan_and_convert_fvecs(self.fixture.base, source, 12)
        target = self.fixture.root / "prefix.bin"
        original_read_exact = module._read_exact
        original_read_bytes = Path.read_bytes
        module.COPY_CHUNK_BYTES = 7

        def guard_reads(handle, size: int, context: str) -> bytes:
            if context == "internal vector payload":
                self.assertLessEqual(size, 7)
            return original_read_exact(handle, size, context)

        def reject_whole_file_header_read(path: Path) -> bytes:
            if path == source:
                raise AssertionError("internal vector header must not read the whole file")
            return original_read_bytes(path)

        module._read_exact = guard_reads
        Path.read_bytes = reject_whole_file_header_read
        try:
            module.write_vector_prefix(source, target, 9, 4)
        finally:
            module._read_exact = original_read_exact
            Path.read_bytes = original_read_bytes

        expected = struct.pack("<II", 9, 4) + b"".join(
            struct.pack("<4f", *row) for row in self.fixture.base_rows[:9]
        )
        self.assertEqual(target.read_bytes(), expected)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--preparer", required=True)
    parser.add_argument("--split-generator", required=True)
    parser.add_argument("--python", default="python3")
    return parser.parse_args()


if __name__ == "__main__":
    ARGS = parse_args()
    unittest.main(argv=[__file__])
