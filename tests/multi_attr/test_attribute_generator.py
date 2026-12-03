#!/usr/bin/env python3

import importlib.util
import hashlib
import json
import math
import statistics as statistics_module
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest import mock


def generate(
    script: Path,
    output: Path,
    seed: int,
    manifest: Path | None = None,
    *extra: str,
) -> subprocess.CompletedProcess[str]:
    command = [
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
        ]
    if manifest is not None:
        command.extend(["--manifest", str(manifest)])
    command.extend(extra)
    return subprocess.run(
        command,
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
        manifest = directory / "first.json"
        repeated_manifest = directory / "repeated.json"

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

        explicit_uniform = directory / "explicit-uniform.bin"
        result = generate(
            script, explicit_uniform, 2025, None, "--distribution", "uniform"
        )
        assert result.returncode == 0, result.stderr
        assert explicit_uniform.read_bytes() == first_bytes

        pmf = generator_module.finite_zipf_pmf(100, 1.5)
        assert len(pmf) == 100
        assert math.isclose(sum(pmf), 1.0, rel_tol=0.0, abs_tol=1e-15)
        assert all(left > right > 0.0 for left, right in zip(pmf, pmf[1:]))

        theta_zero_pmf = generator_module.finite_zipf_pmf(4, 0.0)
        assert theta_zero_pmf == [0.25, 0.25, 0.25, 0.25]

        moderate_paths = []
        moderate_concentrations = []
        for theta in (0.50, 0.75, 0.90):
            path = directory / f"zipf-theta-{theta}.bin"
            repeated_path = directory / f"zipf-theta-{theta}-repeat.bin"
            for output in (path, repeated_path):
                result = generate(
                    script,
                    output,
                    2025,
                    None,
                    "--distribution",
                    "zipf",
                    "--zipf-theta",
                    str(theta),
                )
                assert result.returncode == 0, result.stderr
            assert path.read_bytes() == repeated_path.read_bytes()
            moderate_paths.append(path)
            rows = list(
                generator_module.generate_zipf_rows(10_000, 3, 2025, 999, theta)
            )
            a1 = [row[1] for row in rows]
            a2 = [row[2] for row in rows]
            assert a1 != a2
            assert abs(statistics_module.correlation(a1, a2)) < 0.05
            assert a1.count(999) < 100
            moderate_concentrations.append(sum(value < 100 for value in a1))
        assert moderate_concentrations[0] < moderate_concentrations[1] < moderate_concentrations[2]

        zipf_paths = []
        concentrations = []
        for alpha in (1.2, 1.5, 2.0):
            path = directory / f"zipf-{alpha}.bin"
            result = generate(
                script,
                path,
                2025,
                None,
                "--distribution",
                "zipf",
                "--zipf-alpha",
                str(alpha),
            )
            assert result.returncode == 0, result.stderr
            zipf_paths.append(path)
            raw = path.read_bytes()
            flat = struct.unpack_from("<24i", raw, struct.calcsize("<IIQI"))
            zipf_rows = [flat[offset : offset + 3] for offset in range(0, 24, 3)]
            a1 = [row[1] for row in zipf_rows]
            a2 = [row[2] for row in zipf_rows]
            assert all(0 <= value <= 99 for value in a1 + a2)
            assert a1 != a2
            assert a1.count(99) <= a1.count(0)
            concentrations.append(a1.count(0))
        assert concentrations[0] <= concentrations[1] <= concentrations[2]

        large_concentrations = []
        for alpha in (1.2, 1.5, 2.0):
            large_rows = list(
                generator_module.generate_zipf_rows(10_000, 3, 2025, 999, alpha)
            )
            large_a1 = [row[1] for row in large_rows]
            large_a2 = [row[2] for row in large_rows]
            assert abs(statistics_module.correlation(large_a1, large_a2)) < 0.05
            assert large_a1.count(999) < 5
            large_concentrations.append(sum(value < 10 for value in large_a1))
        assert large_concentrations[0] < large_concentrations[1] < large_concentrations[2]
        assert generator_module.derive_stream_seed(2025, 1) != (
            generator_module.derive_stream_seed(2025, 2)
        )

        repeated_zipf = directory / "repeated-zipf.bin"
        zipf_manifest = directory / "zipf.json"
        for output, output_manifest in (
            (repeated_zipf, None),
            (directory / "manifest-zipf.bin", zipf_manifest),
        ):
            result = generate(
                script,
                output,
                2025,
                output_manifest,
                "--distribution",
                "zipf",
                "--zipf-alpha",
                "1.5",
            )
            assert result.returncode == 0, result.stderr
        assert repeated_zipf.read_bytes() == zipf_paths[1].read_bytes()
        zipf_document = json.loads(zipf_manifest.read_text(encoding="utf-8"))
        assert zipf_document["generator"]["distribution"] == "zipf"
        assert zipf_document["generator"]["zipf_alpha"] == 1.5
        assert zipf_document["generator"]["stream_derivation"] == (
            "sha256(seed, attribute_index)"
        )

        invalid_zipf = generate(
            script,
            directory / "invalid-zipf.bin",
            2025,
            None,
            "--distribution",
            "zipf",
            "--zipf-alpha",
            "-0.01",
        )
        assert invalid_zipf.returncode != 0
        assert "zipf-alpha" in invalid_zipf.stderr

        invalid_theta = generate(
            script,
            directory / "invalid-theta.bin",
            2025,
            None,
            "--distribution",
            "zipf",
            "--zipf-theta",
            "nan",
        )
        assert invalid_theta.returncode != 0
        assert "zipf-theta" in invalid_theta.stderr

        result = generate(script, first, 2025, manifest)
        assert result.returncode == 0, result.stderr
        result = generate(script, repeated, 2025, repeated_manifest)
        assert result.returncode == 0, result.stderr
        assert manifest.read_bytes() == repeated_manifest.read_bytes()
        statistics = json.loads(manifest.read_text(encoding="utf-8"))
        assert statistics["format_version"] == 1
        assert statistics["generator"] == {
            "N": 8,
            "attr_dim": 3,
            "seed": 2025,
            "value_max": 99,
        }
        assert statistics["artifact"] == {
            "bytes": len(first_bytes),
            "sha256": hashlib.sha256(first_bytes).hexdigest(),
        }
        assert statistics["attributes"][0] == {
            "distinct": 8,
            "max": 7,
            "mean": 3.5,
            "min": 0,
            "quantiles": {"p0": 0.0, "p25": 1.75, "p50": 3.5, "p75": 5.25, "p100": 7.0},
        }
        assert statistics["attributes"][1] == {
            "distinct": 7,
            "max": 82,
            "mean": 39.0,
            "min": 0,
            "quantiles": {"p0": 0.0, "p25": 19.5, "p50": 38.5, "p75": 53.75, "p100": 82.0},
        }
        assert statistics["attributes"][2] == {
            "distinct": 8,
            "max": 72,
            "mean": 40.125,
            "min": 5,
            "quantiles": {"p0": 5.0, "p25": 9.5, "p50": 49.0, "p75": 62.5, "p100": 72.0},
        }
        expected_correlation = [
            [1.0, -0.526458100416, -0.246266099868],
            [-0.526458100416, 1.0, 0.154303954866],
            [-0.246266099868, 0.154303954866, 1.0],
        ]
        assert statistics["correlation"] == expected_correlation
        assert "timestamp" not in statistics
        assert not list(directory.glob("*.json.tmp.*"))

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
