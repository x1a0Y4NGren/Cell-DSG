#!/usr/bin/env python3

import importlib.util
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest import mock


def generate(script: Path, output: Path, seed: int) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            str(script),
            "--N",
            "8",
            "--attr-dim",
            "3",
            "--seed",
            str(seed),
            "--value-max",
            "99",
            "--output",
            str(output),
        ],
        check=False,
        capture_output=True,
        text=True,
    )


def main() -> None:
    script = Path(sys.argv[1])
    module_spec = importlib.util.spec_from_file_location("generate_synthetic_attrs", script)
    assert module_spec is not None and module_spec.loader is not None
    generator_module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(generator_module)
    with tempfile.TemporaryDirectory() as temporary_directory:
        directory = Path(temporary_directory)
        first = directory / "first.bin"
        repeated = directory / "repeated.bin"
        other_seed = directory / "other_seed.bin"

        for output, seed in ((first, 2025), (repeated, 2025), (other_seed, 2026)):
            result = generate(script, output, seed)
            assert result.returncode == 0, result.stderr

        first_bytes = first.read_bytes()
        repeated_bytes = repeated.read_bytes()
        other_seed_bytes = other_seed.read_bytes()
        header = struct.unpack_from("<IIQI", first_bytes)
        values = struct.unpack_from("<24i", first_bytes, struct.calcsize("<IIQI"))
        rows = [values[offset : offset + 3] for offset in range(0, len(values), 3)]

        assert header == (0x41545452, 1, 8, 3)
        assert [rows[i][0] for i in range(8)] == list(range(8))
        assert first_bytes == repeated_bytes
        assert first_bytes != other_seed_bytes
        assert not list(directory.glob("first.bin.tmp.*"))

        fixed_temporary_sentinel = directory / "unique.bin.tmp"
        fixed_temporary_sentinel.write_bytes(b"do-not-touch")
        unique_output = directory / "unique.bin"
        result = generate(script, unique_output, 2025)
        assert result.returncode == 0, result.stderr
        assert fixed_temporary_sentinel.read_bytes() == b"do-not-touch"
        assert not list(directory.glob("unique.bin.tmp.*"))

        preserved_output = directory / "preserved.bin"
        preserved_output.write_bytes(b"old-final")
        with mock.patch.object(
            generator_module.os, "replace", side_effect=OSError("forced replace failure")
        ):
            try:
                generator_module.write_attributes(preserved_output, 8, 3, 2025, 99)
            except OSError as error:
                assert "forced replace failure" in str(error)
            else:
                raise AssertionError("forced publication failure did not propagate")
        assert preserved_output.read_bytes() == b"old-final"
        assert not list(directory.glob("preserved.bin.tmp.*"))

        invalid = subprocess.run(
            [
                sys.executable,
                str(script),
                "--N",
                "0",
                "--attr-dim",
                "3",
                "--seed",
                "2025",
                "--value-max",
                "99",
                "--output",
                str(directory / "missing" / "invalid.bin"),
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        assert invalid.returncode != 0
        assert not (directory / "missing").exists()
        assert not list(directory.rglob("invalid.bin.tmp*"))


if __name__ == "__main__":
    main()
