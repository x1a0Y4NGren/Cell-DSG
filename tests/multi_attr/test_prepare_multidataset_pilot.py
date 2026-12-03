#!/usr/bin/env python3

import argparse
import hashlib
import json
import struct
import subprocess
import sys
import tempfile
from pathlib import Path


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_vectors(path: Path, count: int, dimension: int) -> None:
    values = [float(index) for index in range(count * dimension)]
    path.write_bytes(struct.pack("<II", count, dimension) + struct.pack(f"<{len(values)}f", *values))


def write_conversion(directory: Path, base_count: int, query_count: int, dimension: int) -> Path:
    data = directory / "data.bin"
    query = directory / "query.bin"
    write_vectors(data, base_count, dimension)
    write_vectors(query, query_count, dimension)
    manifest = {
        "format_version": 1,
        "dtype": "float32",
        "endianness": "little",
        "distance": "squared_l2",
        "base_limit": base_count,
        "base": {
            "output_file": "data.bin",
            "output_count": base_count,
            "dimension": dimension,
            "output_size_bytes": data.stat().st_size,
            "output_sha256": sha256(data),
        },
        "query": {
            "output_file": "query.bin",
            "output_count": query_count,
            "dimension": dimension,
            "output_size_bytes": query.stat().st_size,
            "output_sha256": sha256(query),
        },
    }
    path = directory / "conversion_manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return path


def run_preparer(
    args: argparse.Namespace,
    source: Path,
    output: Path,
    dataset: str,
    *,
    split_generator: Path | None = None,
) -> subprocess.CompletedProcess[str]:
    test_count, validation_count = ((10, 2) if dataset == "sift100k" else (9, 1))
    return subprocess.run(
        [
            args.python,
            str(args.preparer),
            "--dataset", dataset,
            "--data", str(source / "data.bin"),
            "--query", str(source / "query.bin"),
            "--conversion-manifest", str(source / "conversion_manifest.json"),
            "--build-dir", str(args.split_generator.parent.parent),
            "--attribute-generator", str(args.attribute_generator),
            "--split-generator", str(split_generator or args.split_generator),
            "--output-dir", str(output),
            "--manifest", str(output / "dataset_manifest.json"),
            "--mode", "toy",
            "--toy-base-count", "20",
            "--toy-dimension", "2",
            "--toy-test-query-count", str(test_count),
            "--toy-validation-query-count", str(validation_count),
            "--toy-initial-size", "5",
        ],
        check=False,
        capture_output=True,
        text=True,
    )


def write_fake_split(path: Path, mode: str) -> None:
    path.write_text(
        """#!/usr/bin/env python3
import hashlib, struct, sys
mode = %r
arguments = dict(zip(sys.argv[1::2], sys.argv[2::2]))
n = int(arguments['-N'])
initial_count = int(arguments['-initial_size'])
initial = list(range(initial_count))
remaining = list(range(initial_count, n))
if mode == 'duplicate':
    initial[1] = initial[0]
elif mode == 'overlap':
    remaining.insert(0, initial[-1])
def publish(path, role, labels):
    payload = struct.pack('<IIIIQQ', 0x4C505344, 1, role, 0, n, len(labels))
    payload += struct.pack('<%%dI' %% len(labels), *labels)
    open(path, 'wb').write(payload)
publish(arguments['-initial_labels_path'], 1, initial)
publish(arguments['-remaining_labels_path'], 2, remaining)
def digest(path):
    return hashlib.sha256(open(path, 'rb').read()).hexdigest()
seed = '2026' if mode == 'wrong_seed' else arguments['-seed']
initial_path = arguments['-initial_labels_path']
remaining_path = arguments['-remaining_labels_path']
fields = [
    ('format_version', '1'), ('generator_version', 'test'), ('N', str(n)),
    ('seed', seed), ('initial_size', str(initial_count)),
    ('initial_count', str(len(initial))), ('remaining_count', str(len(remaining))),
    ('initial_path', initial_path), ('remaining_path', remaining_path),
    ('initial_size_bytes', str(len(open(initial_path, 'rb').read()))),
    ('remaining_size_bytes', str(len(open(remaining_path, 'rb').read()))),
    ('initial_sha256', digest(initial_path)), ('remaining_sha256', digest(remaining_path)),
]
open(arguments['-sidecar_path'], 'w').write(''.join(k + '=' + v + '\\n' for k, v in fields))
""" % mode,
        encoding="utf-8",
    )
    path.chmod(0o755)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--preparer", type=Path, required=True)
    parser.add_argument("--attribute-generator", type=Path, required=True)
    parser.add_argument("--split-generator", type=Path, required=True)
    parser.add_argument("--python", required=True)
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        for dataset, query_count, expected_test, expected_validation in (
            ("sift100k", 12, list(range(10)), [10, 11]),
            ("gist100k", 10, list(range(9)), [9]),
        ):
            source = root / f"{dataset}-source"
            source.mkdir()
            write_conversion(source, 20, query_count, 2)
            output = root / f"{dataset}-pilot"
            result = run_preparer(args, source, output, dataset)
            assert result.returncode == 0, result.stderr
            manifest = json.loads((output / "dataset_manifest.json").read_text(encoding="utf-8"))
            assert manifest["format_version"] == 1
            assert manifest["dataset"] == dataset
            assert manifest["test_query_ids"] == expected_test
            assert manifest["validation_query_ids"] == expected_validation
            assert set(expected_test).isdisjoint(expected_validation)
            initial = manifest["split"]["initial_labels"]
            remaining = manifest["split"]["remaining_labels"]
            assert sorted(initial + remaining) == list(range(20))
            assert len(initial) == 5
            assert manifest["parameters"] == {
                "N": 20, "attr_dim": 3, "attribute_seed": 2025,
                "attribute_value_max": 99999, "initial_size": 5, "split_seed": 2025,
            }
            for artifact in manifest["artifacts"].values():
                assert len(artifact["sha256"]) == 64
                assert artifact["bytes"] > 0
            assert [entry["exit_code"] for entry in manifest["commands"]] == [0, 0]

        short = root / "short"
        short.mkdir()
        write_conversion(short, 20, 11, 2)
        result = run_preparer(args, short, root / "short-output", "sift100k")
        assert result.returncode != 0 and "query" in result.stderr.lower()
        assert not (root / "short-output").exists()

        mismatch = root / "mismatch"
        mismatch.mkdir()
        write_conversion(mismatch, 20, 12, 2)
        document = json.loads((mismatch / "conversion_manifest.json").read_text())
        document["base"]["output_sha256"] = "0" * 64
        (mismatch / "conversion_manifest.json").write_text(json.dumps(document))
        result = run_preparer(args, mismatch, root / "mismatch-output", "sift100k")
        assert result.returncode != 0 and "sha256" in result.stderr.lower()

        wrong_dimension = root / "wrong-dimension"
        wrong_dimension.mkdir()
        write_conversion(wrong_dimension, 20, 12, 3)
        result = run_preparer(args, wrong_dimension, root / "wrong-dimension-output", "sift100k")
        assert result.returncode != 0 and "dimension" in result.stderr.lower()

        preexisting_source = root / "preexisting-source"
        preexisting_source.mkdir()
        write_conversion(preexisting_source, 20, 12, 2)
        preexisting = root / "preexisting"
        preexisting.mkdir()
        sentinel = preexisting / "sentinel"
        sentinel.write_text("preserve")
        result = run_preparer(args, preexisting_source, preexisting, "sift100k")
        assert result.returncode != 0
        assert sentinel.read_text() == "preserve"

        for mode, expected_error in (
            ("duplicate", "duplicate"), ("overlap", "overlap"), ("wrong_seed", "seed")
        ):
            malicious_source = root / f"{mode}-source"
            malicious_source.mkdir()
            write_conversion(malicious_source, 20, 12, 2)
            fake = root / f"fake-{mode}.py"
            write_fake_split(fake, mode)
            malicious_output = root / f"{mode}-output"
            result = run_preparer(
                args, malicious_source, malicious_output, "sift100k", split_generator=fake
            )
            assert result.returncode != 0, result.stdout
            assert expected_error in result.stderr.lower(), result.stderr
            assert not malicious_output.exists()


if __name__ == "__main__":
    main()
