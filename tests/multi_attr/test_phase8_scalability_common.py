#!/usr/bin/env python3

import argparse
import importlib.util
import json
import sys
import tempfile
from pathlib import Path


def load_module(path: Path):
    spec = importlib.util.spec_from_file_location("phase8_scalability_common", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_direct_a0_mapping_uses_frozen_100k_denominator(module):
    assert module.map_a0_bound(0, 1_000_000) == 0
    assert module.map_a0_bound(99_999, 1_000_000) == 999_999
    assert module.map_a0_bound(50_000, 250_000) == 125_001


def test_safe_cap_uses_integer_bytes(module):
    mem_total = 27_313_496_064
    assert module.safe_child_rss_cap(mem_total) == 23_216_471_654
    assert module.safe_child_rss_cap(40 * 1024**3) == 28 * 1024**3


def test_stable_qualified_requires_five_of_five(module):
    assert module.stable_qualified([0.985] * 5)
    assert not module.stable_qualified([0.99, 0.99, 0.99, 0.99, 0.9849])
    try:
        module.stable_qualified([0.99] * 4)
    except ValueError as error:
        assert "exactly five" in str(error)
    else:
        raise AssertionError("expected exactly-five validation")


def test_scale_catalog_is_frozen_and_exact(module):
    assert module.SCALES == (
        module.ScaleConfig(100_000, "100k", 25_000, 5_000),
        module.ScaleConfig(250_000, "250k", 62_500, 12_500),
        module.ScaleConfig(500_000, "500k", 125_000, 25_000),
        module.ScaleConfig(1_000_000, "1m", 250_000, 50_000),
    )
    try:
        module.SCALES[0].n = 1
    except (AttributeError, TypeError):
        pass
    else:
        raise AssertionError("ScaleConfig must be immutable")


def test_checksum_catalog_uses_relative_posix_paths_and_validates(module):
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        (root / "nested").mkdir()
        (root / "alpha.bin").write_bytes(b"alpha")
        (root / "nested" / "beta.bin").write_bytes(b"beta")
        catalog = module.checksum_tree(root)
        assert set(catalog) == {"alpha.bin", "nested/beta.bin"}
        assert catalog["alpha.bin"]["size"] == 5
        assert set(catalog["alpha.bin"]) == {"size", "sha256"}
        module.validate_checksum_tree(root, catalog)
        (root / "nested" / "beta.bin").write_bytes(b"changed")
        try:
            module.validate_checksum_tree(root, catalog)
        except ValueError as error:
            assert "nested/beta.bin" in str(error)
        else:
            raise AssertionError("changed artifact was accepted")


def test_checksum_validation_rejects_symlink_ancestors_and_malformed_paths(module):
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        target = root / "target"
        target.mkdir()
        artifact = target / "artifact.bin"
        artifact.write_bytes(b"payload")
        (root / "linked").symlink_to(target, target_is_directory=True)
        metadata = {"size": artifact.stat().st_size, "sha256": module.sha256_file(artifact)}

        try:
            module.validate_checksum_tree(root, {"linked/artifact.bin": metadata})
        except ValueError as error:
            assert "symlink" in str(error)
        else:
            raise AssertionError("symlinked ancestor was accepted")

        for relative in ("../escape.bin", "/absolute.bin", "linked\\artifact.bin", ""):
            try:
                module.validate_checksum_tree(root, {relative: metadata})
            except ValueError as error:
                assert "path" in str(error) or "POSIX" in str(error)
            else:
                raise AssertionError(f"malformed catalog path was accepted: {relative!r}")


def test_atomic_json_round_trip_and_validate_tree_cli(module):
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        artifact = root / "artifact.bin"
        artifact.write_bytes(b"payload")
        catalog = module.checksum_tree(root)
        catalog_path = root / "catalog.json"
        module.atomic_json(catalog_path, catalog)
        assert json.loads(catalog_path.read_text(encoding="utf-8")) == catalog
        assert module.main(
            [
                "--root",
                str(root),
                "--catalog",
                str(catalog_path),
                "--catalog-sha256",
                module.sha256_file(catalog_path),
            ]
        ) == 0


def run_all(module):
    for test in (
        test_direct_a0_mapping_uses_frozen_100k_denominator,
        test_safe_cap_uses_integer_bytes,
        test_stable_qualified_requires_five_of_five,
        test_scale_catalog_is_frozen_and_exact,
        test_checksum_catalog_uses_relative_posix_paths_and_validates,
        test_checksum_validation_rejects_symlink_ancestors_and_malformed_paths,
        test_atomic_json_round_trip_and_validate_tree_cli,
    ):
        test(module)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--module", type=Path, required=True)
    args = parser.parse_args()
    run_all(load_module(args.module))


if __name__ == "__main__":
    main()
