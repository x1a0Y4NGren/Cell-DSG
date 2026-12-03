#!/usr/bin/env python3

import argparse
import hashlib
import json
import os
import shutil
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path


def write_vectors(path: Path, count: int, dim: int) -> None:
    values = [float(row * 10 + col) for row in range(count) for col in range(dim)]
    path.write_bytes(
        struct.pack("<II", count, dim)
        + struct.pack(f"<{len(values)}f", *values)
    )


def read_ranges(path: Path) -> list[list[tuple[int, int]]]:
    raw = path.read_bytes()
    magic, version, count, dim = struct.unpack_from("<IIII", raw)
    assert (magic, version) == (0x4D415247, 1)
    values = struct.unpack_from(f"<{count * dim * 2}i", raw, 16)
    return [
        [tuple(values[(query * dim + dimension) * 2:(query * dim + dimension) * 2 + 2])
         for dimension in range(dim)]
        for query in range(count)
    ]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_executable(path: Path, source: str) -> None:
    path.write_text(source, encoding="utf-8")
    path.chmod(0o755)


class Phase61ExternalWorkloadTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.temporary = tempfile.TemporaryDirectory(
            prefix="phase61_external_workload_"
        )
        cls.root = Path(cls.temporary.name)
        cls.data = cls.root / "data.bin"
        cls.queries = cls.root / "queries.bin"
        cls.attrs = cls.root / "attrs.bin"
        cls.initial = cls.root / "initial.bin"
        cls.remaining = cls.root / "remaining.bin"
        cls.sidecar = cls.root / "split.config"
        cls.shared_workload = cls.root / "shared-workload"
        write_vectors(cls.data, 12, 2)
        write_vectors(cls.queries, 6, 2)
        subprocess.run(
            [
                ARGS.python,
                ARGS.attribute_generator,
                "--N", "12",
                "--attr-dim", "3",
                "--seed", "2025",
                "--value-max", "11",
                "--output", str(cls.attrs),
            ],
            check=True,
        )
        subprocess.run(
            [
                ARGS.split_generator,
                "-N", "12",
                "-seed", "2025",
                "-initial_size", "4",
                "-initial_labels_path", str(cls.initial),
                "-remaining_labels_path", str(cls.remaining),
                "-sidecar_path", str(cls.sidecar),
            ],
            check=True,
        )
        subprocess.run(
            [
                ARGS.generator,
                "-dataset", "toy",
                "-N", "12",
                "-dataset_path", str(cls.data),
                "-query_path", str(cls.queries),
                "-attrs_path", str(cls.attrs),
                "-attr_dim", "3",
                "-initial_labels_path", str(cls.initial),
                "-remaining_labels_path", str(cls.remaining),
                "-split_sidecar_path", str(cls.sidecar),
                "-range_reference_mode", "generate",
                "-output_dir", str(cls.shared_workload),
                "-query_num", "6",
                "-test_query_count", "4",
                "-validation_query_count", "2",
                "-query_k", "2",
                "-seed", "2025",
                "-initial_size", "4",
                "-batch_size", "4",
            ],
            check=True,
        )
        catalog = {}
        for artifact in sorted(cls.shared_workload.rglob("*")):
            if artifact.is_file():
                relative = artifact.relative_to(cls.shared_workload).as_posix()
                catalog[relative] = {
                    "size": artifact.stat().st_size,
                    "sha256": sha256_file(artifact),
                }
        cls.catalog_path = cls.shared_workload / "checksums.json"
        cls.catalog_path.write_text(
            json.dumps(catalog, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        cls.manifest_sha256 = sha256_file(
            cls.shared_workload / "workload_manifest.json"
        )
        cls.catalog_sha256 = sha256_file(cls.catalog_path)

        apps = cls.root / "stub-build" / "apps"
        apps.mkdir(parents=True)
        write_executable(
            apps / "generate_online_dynamic_workload",
            """#!/usr/bin/env python3
import os
from pathlib import Path

Path(os.environ["GENERATOR_CALLED_LOG"]).write_text("called\\n", encoding="utf-8")
raise SystemExit(91)
""",
        )
        for name, target, log_variable in (
            ("tune_online_dynamic_method", ARGS.tune_runner, "TUNE_WORKLOAD_LOG"),
            ("run_online_dynamic_method", ARGS.method_runner, "METHOD_WORKLOAD_LOG"),
        ):
            write_executable(
                apps / name,
                f"""#!/usr/bin/env python3
import os
import sys
import subprocess
from pathlib import Path

arguments = sys.argv[1:]
workload = arguments[arguments.index("-workload_dir") + 1]
with Path(os.environ[{log_variable!r}]).open("a", encoding="utf-8") as handle:
    handle.write(workload + "\\n")
with Path(os.environ["WORKLOAD_EVENT_LOG"]).open("a", encoding="utf-8") as handle:
    handle.write({name!r} + "\\n")
target = {str(target)!r}
completed = subprocess.run([target, *arguments])
if (
    completed.returncode == 0
    and os.environ.get("MUTATE_AFTER_EXECUTABLE") == {name!r}
):
    marker = Path(os.environ["MUTATION_MARKER"])
    if not marker.exists():
        with (Path(workload) / "query_split.json").open("ab") as handle:
            handle.write(b"\\n")
        marker.write_text("mutated\\n", encoding="utf-8")
raise SystemExit(completed.returncode)
""",
            )
        cls.build_dir = apps.parent
        common = Path(ARGS.unified_runner).with_name(
            "phase8_scalability_common.py"
        )
        cls.common_wrapper = cls.root / "record_scalability_common.py"
        write_executable(
            cls.common_wrapper,
            f"""#!/usr/bin/env python3
import os
import sys
import subprocess
from pathlib import Path

with Path(os.environ["WORKLOAD_EVENT_LOG"]).open("a", encoding="utf-8") as handle:
    handle.write("validate\\n")
target = {str(common)!r}
completed = subprocess.run([sys.executable, target, *sys.argv[1:]])
if completed.returncode == 0 and os.environ.get("MUTATE_AFTER_VALIDATION") == "1":
    marker = Path(os.environ["MUTATION_MARKER"])
    if not marker.exists():
        workload = Path(os.environ["PRECOMPUTED_WORKLOAD_DIR"])
        with (workload / "query_split.json").open("ab") as handle:
            handle.write(b"\\n")
        marker.write_text("mutated\\n", encoding="utf-8")
raise SystemExit(completed.returncode)
""",
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls.temporary.cleanup()

    def runner_environment(self, result_name: str) -> dict[str, str]:
        environment = dict(os.environ)
        result = self.root / result_name
        environment.update(
            {
                "MODE": "toy",
                "BUILD_DIR": str(self.build_dir),
                "RESULT_ROOT": str(result),
                "DATASET": "toy",
                "N": "12",
                "DATASET_PATH": str(self.data),
                "QUERY_PATH": str(self.queries),
                "ATTRS_PATH": str(self.attrs),
                "INITIAL_LABELS_PATH": str(self.initial),
                "REMAINING_LABELS_PATH": str(self.remaining),
                "SPLIT_SIDECAR_PATH": str(self.sidecar),
                "RANGE_REFERENCE_MODE": "generate",
                "ATTR_DIM": "3",
                "QUERY_NUM": "6",
                "TEST_QUERY_COUNT": "4",
                "VALIDATION_QUERY_COUNT": "2",
                "QUERY_K": "2",
                "INITIAL_SIZE": "4",
                "BATCH_SIZE": "4",
                "REPEAT_SEEDS": "2025",
                "RUN_METHODS": "cell",
                "FIXED_SEARCH_EF": "8",
                "FIXED_CANDIDATE_POOL_SIZE": "4",
                "WARMUP_QUERY_COUNT": "1",
                "SEGMENTS_PER_ATTR": "2",
                "MIN_CELL_SIZE": "64",
                "DSG_K": "4",
                "DSG_EF_CONSTRUCTION": "16",
                "DSG_EF_MAX": "32",
                "HNSW_M": "4",
                "HNSW_EF_CONSTRUCTION": "16",
                "WINFILTER_MIN_NODE_SIZE": "64",
                "MIN_DISK_FREE_GIB": "0",
                "GIT_COMMIT_OVERRIDE": "0123456789abcdef0123456789abcdef01234567",
                "SKIP_PLOTS": "1",
                "MAX_BATCHES": "0",
                "SKIP_TUNING": "0",
                "GENERATOR_CALLED_LOG": str(self.root / f"{result_name}.generator"),
                "TUNE_WORKLOAD_LOG": str(self.root / f"{result_name}.tune"),
                "METHOD_WORKLOAD_LOG": str(self.root / f"{result_name}.method"),
                "WORKLOAD_EVENT_LOG": str(self.root / f"{result_name}.events"),
                "MUTATION_MARKER": str(self.root / f"{result_name}.mutation"),
                "SCALABILITY_COMMON": str(self.common_wrapper),
            }
        )
        for variable in (
            "PRECOMPUTED_WORKLOAD_DIR",
            "PRECOMPUTED_WORKLOAD_MANIFEST_SHA256",
            "PRECOMPUTED_WORKLOAD_CHECKSUMS_SHA256",
        ):
            environment.pop(variable, None)
        return environment

    def external_environment(self, result_name: str) -> dict[str, str]:
        environment = self.runner_environment(result_name)
        environment.update(
            {
                "PRECOMPUTED_WORKLOAD_DIR": str(self.shared_workload),
                "PRECOMPUTED_WORKLOAD_MANIFEST_SHA256": self.manifest_sha256,
                "PRECOMPUTED_WORKLOAD_CHECKSUMS_SHA256": self.catalog_sha256,
            }
        )
        return environment

    def run_runner(self, environment: dict[str, str]) -> subprocess.CompletedProcess:
        return subprocess.run(
            ["bash", ARGS.unified_runner],
            env=environment,
            text=True,
            capture_output=True,
        )

    def test_precomputed_workload_skips_generation_and_is_referenced(self) -> None:
        result_name = "external-result"
        environment = self.external_environment(result_name)
        completed = self.run_runner(environment)
        self.assertEqual(
            completed.returncode,
            0,
            completed.stderr + "\nstdout:\n" + completed.stdout,
        )
        result = self.root / result_name
        reference = json.loads(
            (result / "workload_reference.json").read_text(encoding="utf-8")
        )
        source = str(self.shared_workload.resolve())
        self.assertEqual(reference["source"], source)
        self.assertEqual(
            reference["workload_manifest_sha256"], self.manifest_sha256
        )
        self.assertEqual(
            reference["groundtruth_sha256"],
            sha256_file(self.shared_workload / "online_groundtruth.odgt"),
        )
        self.assertEqual(
            reference["checksum_catalog_sha256"], self.catalog_sha256
        )
        self.assertFalse((result / "workload").exists())
        self.assertFalse(Path(environment["GENERATOR_CALLED_LOG"]).exists())
        self.assertEqual(
            Path(environment["TUNE_WORKLOAD_LOG"])
            .read_text(encoding="utf-8")
            .splitlines(),
            [source],
        )
        self.assertEqual(
            Path(environment["METHOD_WORKLOAD_LOG"])
            .read_text(encoding="utf-8")
            .splitlines(),
            [source],
        )
        self.assertEqual(
            Path(environment["WORKLOAD_EVENT_LOG"])
            .read_text(encoding="utf-8")
            .splitlines(),
            [
                "validate",
                "validate",
                "tune_online_dynamic_method",
                "validate",
                "run_online_dynamic_method",
                "validate",
            ],
        )

    def test_each_tuning_invocation_revalidates_external_workload(self) -> None:
        split = self.shared_workload / "query_split.json"
        original = split.read_bytes()
        environment = self.external_environment("tuning-revalidation")
        environment.update(
            {
                "RUN_METHODS": "cell hnsw",
                "MUTATE_AFTER_EXECUTABLE": "tune_online_dynamic_method",
            }
        )
        try:
            completed = self.run_runner(environment)
        finally:
            split.write_bytes(original)
        self.assertNotEqual(completed.returncode, 0)
        self.assertIn("mismatch for query_split.json", completed.stderr)
        self.assertEqual(
            Path(environment["TUNE_WORKLOAD_LOG"])
            .read_text(encoding="utf-8")
            .splitlines(),
            [str(self.shared_workload.resolve())],
        )

    def test_each_method_invocation_revalidates_external_workload(self) -> None:
        split = self.shared_workload / "query_split.json"
        original = split.read_bytes()
        environment = self.external_environment("method-revalidation")
        environment.update(
            {
                "RUN_METHODS": "cell hnsw",
                "SKIP_TUNING": "1",
                "MUTATE_AFTER_EXECUTABLE": "run_online_dynamic_method",
            }
        )
        try:
            completed = self.run_runner(environment)
        finally:
            split.write_bytes(original)
        self.assertNotEqual(completed.returncode, 0)
        self.assertIn("mismatch for query_split.json", completed.stderr)
        self.assertEqual(
            Path(environment["METHOD_WORKLOAD_LOG"])
            .read_text(encoding="utf-8")
            .splitlines(),
            [str(self.shared_workload.resolve())],
        )

    def test_missing_checksum_identity_is_rejected(self) -> None:
        environment = self.external_environment("missing-checksum")
        environment.pop("PRECOMPUTED_WORKLOAD_CHECKSUMS_SHA256")
        completed = self.run_runner(environment)
        self.assertNotEqual(completed.returncode, 0)
        self.assertIn(
            "PRECOMPUTED_WORKLOAD_CHECKSUMS_SHA256 is required",
            completed.stderr,
        )

    def test_workload_manifest_identity_mismatch_is_rejected(self) -> None:
        environment = self.external_environment("manifest-mismatch")
        environment["PRECOMPUTED_WORKLOAD_MANIFEST_SHA256"] = "0" * 64
        completed = self.run_runner(environment)
        self.assertNotEqual(completed.returncode, 0)
        self.assertIn("workload manifest SHA-256 mismatch", completed.stderr)

    def test_checksum_tree_mutation_is_rejected(self) -> None:
        split = self.shared_workload / "query_split.json"
        original = split.read_bytes()
        split.write_bytes(original + b"\n")
        try:
            completed = self.run_runner(
                self.external_environment("checksum-mutation")
            )
        finally:
            split.write_bytes(original)
        self.assertNotEqual(completed.returncode, 0)
        self.assertIn("mismatch for query_split.json", completed.stderr)

    def test_source_inside_child_result_is_rejected(self) -> None:
        result = self.root / "inside-result"
        nested_source = result / "workload"
        shutil.copytree(self.shared_workload, nested_source)
        environment = self.runner_environment("inside-result")
        environment.update(
            {
                "PRECOMPUTED_WORKLOAD_DIR": str(nested_source),
                "PRECOMPUTED_WORKLOAD_MANIFEST_SHA256": self.manifest_sha256,
                "PRECOMPUTED_WORKLOAD_CHECKSUMS_SHA256": self.catalog_sha256,
            }
        )
        completed = self.run_runner(environment)
        self.assertNotEqual(completed.returncode, 0)
        self.assertIn("inside child result directory", completed.stderr)

    def test_child_result_and_staging_inside_source_are_rejected(self) -> None:
        result = self.shared_workload / "nested-child-result"
        environment = self.external_environment("inverse-overlap")
        environment.update(
            {
                "RESULT_ROOT": str(result),
                "SKIP_TUNING": "1",
            }
        )
        try:
            completed = self.run_runner(environment)
        finally:
            if result.exists():
                shutil.rmtree(result)
            for artifact in self.shared_workload.glob(
                ".nested-child-result.*.*"
            ):
                if artifact.is_dir():
                    shutil.rmtree(artifact)
        self.assertNotEqual(completed.returncode, 0)
        self.assertIn("overlaps precomputed workload", completed.stderr)
        self.assertFalse(result.exists())

    def test_child_staging_inside_source_is_rejected(self) -> None:
        result_name = "forced-staging-overlap-result"
        result = self.root / result_name
        forced_staging = self.shared_workload / "forced-child-staging"
        stub_bin = self.root / "stub-bin"
        stub_bin.mkdir(exist_ok=True)
        write_executable(
            stub_bin / "mktemp",
            """#!/usr/bin/env python3
import os
from pathlib import Path

staging = Path(os.environ["FORCED_STAGING_DIR"])
staging.mkdir()
print(staging)
""",
        )
        environment = self.external_environment(result_name)
        environment.update(
            {
                "FORCED_STAGING_DIR": str(forced_staging),
                "PATH": str(stub_bin) + os.pathsep + environment["PATH"],
                "SKIP_TUNING": "1",
            }
        )
        try:
            completed = self.run_runner(environment)
        finally:
            if result.exists():
                shutil.rmtree(result)
            if forced_staging.exists():
                shutil.rmtree(forced_staging)
        self.assertNotEqual(completed.returncode, 0)
        self.assertIn(
            "staging directory overlaps precomputed workload",
            completed.stderr,
        )

    def test_invalid_external_workload_cannot_publish_resource_block(self) -> None:
        split = self.shared_workload / "query_split.json"
        original = split.read_bytes()
        result_name = "invalid-formal-resource-block"
        result = self.root / result_name
        environment = self.external_environment(result_name)
        environment.update(
            {
                "MODE": "formal",
                "MIN_DISK_FREE_GIB": "999999999",
            }
        )
        split.write_bytes(original + b"\n")
        try:
            completed = self.run_runner(environment)
        finally:
            split.write_bytes(original)
        self.assertNotEqual(completed.returncode, 0)
        self.assertIn("mismatch for query_split.json", completed.stderr)
        self.assertFalse(result.exists())

    def test_resource_block_revalidates_immediately_before_publication(self) -> None:
        split = self.shared_workload / "query_split.json"
        original = split.read_bytes()
        result_name = "resource-block-revalidation"
        result = self.root / result_name
        environment = self.external_environment(result_name)
        environment.update(
            {
                "MODE": "formal",
                "MIN_DISK_FREE_GIB": "999999999",
                "MUTATE_AFTER_VALIDATION": "1",
            }
        )
        try:
            completed = self.run_runner(environment)
        finally:
            split.write_bytes(original)
        self.assertNotEqual(completed.returncode, 0)
        self.assertIn("mismatch for query_split.json", completed.stderr)
        self.assertFalse(result.exists())

    def test_legacy_mode_calls_workload_generator(self) -> None:
        environment = self.runner_environment("legacy-generator")
        completed = self.run_runner(environment)
        self.assertEqual(completed.returncode, 91, completed.stderr)
        self.assertEqual(
            Path(environment["GENERATOR_CALLED_LOG"]).read_text(
                encoding="utf-8"
            ),
            "called\n",
        )


class Phase61WorkloadCliTest(unittest.TestCase):
    def test_build_and_query_prefix_validation(self) -> None:
        with tempfile.TemporaryDirectory(prefix="phase61_workload_cli_") as temp:
            root = Path(temp)
            data = root / "data.bin"
            queries = root / "queries.bin"
            short_queries = root / "short_queries.bin"
            attrs = root / "attrs.bin"
            initial = root / "initial.bin"
            remaining = root / "remaining.bin"
            sidecar = root / "split.config"
            reference = root / "reference"
            output = root / "online"
            write_vectors(data, 12, 2)
            write_vectors(queries, 6, 2)
            write_vectors(short_queries, 5, 2)

            subprocess.run(
                [
                    ARGS.python,
                    ARGS.attribute_generator,
                    "--N", "12",
                    "--attr-dim", "3",
                    "--seed", "2025",
                    "--value-max", "11",
                    "--output", str(attrs),
                ],
                check=True,
            )
            subprocess.run(
                [
                    ARGS.split_generator,
                    "-N", "12",
                    "-seed", "2025",
                    "-initial_size", "4",
                    "-initial_labels_path", str(initial),
                    "-remaining_labels_path", str(remaining),
                    "-sidecar_path", str(sidecar),
                ],
                check=True,
            )
            subprocess.run(
                [
                    ARGS.groundtruth_generator,
                    "-dataset", "toy",
                    "-N", "12",
                    "-dataset_path", str(data),
                    "-query_path", str(queries),
                    "-attrs_path", str(attrs),
                    "-attr_dim", "3",
                    "-query_num", "4",
                    "-query_k", "2",
                    "-groundtruth_root", str(reference),
                    "-seed", "2025",
                ],
                check=True,
            )

            command = [
                ARGS.generator,
                "-dataset", "toy",
                "-N", "12",
                "-dataset_path", str(data),
                "-query_path", str(queries),
                "-attrs_path", str(attrs),
                "-attr_dim", "3",
                "-initial_labels_path", str(initial),
                "-remaining_labels_path", str(remaining),
                "-split_sidecar_path", str(sidecar),
                "-range_reference_mode", "verify",
                "-reference_ranges_root", str(reference),
                "-output_dir", str(output),
                "-query_num", "6",
                "-test_query_count", "4",
                "-validation_query_count", "2",
                "-query_k", "2",
                "-seed", "2025",
                "-initial_size", "4",
                "-batch_size", "4",
            ]
            completed = subprocess.run(command, text=True, capture_output=True)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertIn("[Phase61Workload][Build]", completed.stdout)
            self.assertTrue((output / "online_groundtruth.odgt").is_file())
            self.assertTrue((output / "query_split.json").is_file())
            self.assertTrue((output / "workload_manifest.json").is_file())
            self.assertEqual(
                len(list((output / "ranges").glob("*_ranges.bin"))), 3
            )
            verified_manifest = json.loads(
                (output / "workload_manifest.json").read_text(encoding="utf-8")
            )
            self.assertEqual(verified_manifest["format_version"], 2)
            self.assertEqual(verified_manifest["range_reference_mode"], "verify")
            self.assertEqual(verified_manifest["test_query_ids"], [0, 1, 2, 3])
            self.assertEqual(verified_manifest["validation_query_ids"], [4, 5])
            self.assertEqual(set(verified_manifest["range_sha256"]), {"0.01", "0.08", "0.64"})
            self.assertTrue(all(len(value) == 64 for value in verified_manifest["range_sha256"].values()))

            generated_output = root / "online-generated"
            generated_command = list(command)
            mode_index = generated_command.index("verify")
            generated_command[mode_index] = "generate"
            root_index = generated_command.index("-reference_ranges_root")
            del generated_command[root_index:root_index + 2]
            generated_command[generated_command.index(str(output))] = str(generated_output)
            generated = subprocess.run(generated_command, text=True, capture_output=True)
            self.assertEqual(generated.returncode, 0, generated.stderr)
            generated_manifest = json.loads(
                (generated_output / "workload_manifest.json").read_text(encoding="utf-8")
            )
            self.assertEqual(generated_manifest["range_reference_mode"], "generate")
            self.assertEqual(generated_manifest["test_query_ids"], [0, 1, 2, 3])
            self.assertEqual(generated_manifest["validation_query_ids"], [4, 5])
            self.assertEqual(len(generated_manifest["range_sha256"]), 3)

            matched_output = root / "online-matched"
            matched_command = list(generated_command)
            matched_command.extend(["-range_generation_mode", "matched"])
            matched_command[matched_command.index(str(generated_output))] = str(
                matched_output
            )
            matched = subprocess.run(
                matched_command, text=True, capture_output=True
            )
            self.assertEqual(matched.returncode, 0, matched.stderr)
            matched_manifest = json.loads(
                (matched_output / "workload_manifest.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(matched_manifest["range_generation_mode"], "matched")
            self.assertEqual(
                matched_manifest["eligible_count_summary"]["0.64"],
                {"min": 8, "max": 8},
            )

            distribution_output = root / "online-distribution-matched"
            distribution_command = list(generated_command)
            distribution_command.extend(
                [
                    "-range_generation_mode", "distribution_matched",
                    "-frozen_ranges_root", str(generated_output / "ranges"),
                ]
            )
            distribution_command[
                distribution_command.index(str(generated_output))
            ] = str(distribution_output)
            distribution = subprocess.run(
                distribution_command, text=True, capture_output=True
            )
            self.assertEqual(distribution.returncode, 0, distribution.stderr)
            distribution_manifest = json.loads(
                (distribution_output / "workload_manifest.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(
                distribution_manifest["range_generation_mode"],
                "distribution_matched",
            )
            generated_ranges = sorted(
                (distribution_output / "ranges").glob("*_ranges.bin")
            )
            frozen_ranges = sorted(
                (generated_output / "ranges").glob("*_ranges.bin")
            )
            self.assertEqual(len(generated_ranges), 3)
            for generated_path, frozen_path in zip(generated_ranges, frozen_ranges):
                self.assertEqual(
                    generated_path.name,
                    frozen_path.name,
                    (generated_path, frozen_path),
                )
                actual = read_ranges(generated_path)
                frozen = read_ranges(frozen_path)
                self.assertEqual(
                    [query[0] for query in actual],
                    [query[0] for query in frozen],
                )

            root_in_generate = list(command)
            root_in_generate[root_in_generate.index("verify")] = "generate"
            root_in_generate[root_in_generate.index(str(output))] = str(root / "bad-generate")
            rejected_root = subprocess.run(root_in_generate, text=True, capture_output=True)
            self.assertNotEqual(rejected_root.returncode, 0)
            self.assertFalse((root / "bad-generate").exists())

            missing_root = list(command)
            missing_root_index = missing_root.index("-reference_ranges_root")
            del missing_root[missing_root_index:missing_root_index + 2]
            missing_root[missing_root.index(str(output))] = str(root / "bad-verify")
            rejected_missing = subprocess.run(missing_root, text=True, capture_output=True)
            self.assertNotEqual(rejected_missing.returncode, 0)
            self.assertFalse((root / "bad-verify").exists())

            reference_file = sorted(reference.rglob("*_ranges.bin"))[0]
            original_reference = reference_file.read_bytes()
            mutated_reference = bytearray(original_reference)
            mutated_reference[-1] ^= 1
            reference_file.write_bytes(mutated_reference)
            mutated_command = list(command)
            mutated_command[mutated_command.index(str(output))] = str(root / "mutated-reference")
            rejected_mutation = subprocess.run(mutated_command, text=True, capture_output=True)
            self.assertNotEqual(rejected_mutation.returncode, 0)
            self.assertIn("predicates differ", rejected_mutation.stderr)
            self.assertFalse((root / "mutated-reference").exists())
            reference_file.write_bytes(original_reference)
            partial_output = root / "online-partial"
            partial_command = command + ["-max_batches", "1"]
            partial_command[partial_command.index(str(output))] = str(
                partial_output
            )
            partial_completed = subprocess.run(
                partial_command, text=True, capture_output=True
            )
            self.assertEqual(
                partial_completed.returncode, 0, partial_completed.stderr
            )
            self.assertIn("PrefixCount=2", partial_completed.stdout)

            matched = root / "matched.csv"
            matched.write_text(
                "method,range_ratio,search_ef,candidate_pool_size,target_reached\n"
                + "".join(
                    f"{method},{ratio},8,4,true\n"
                    for method in ("cell", "hnsw", "primary", "winfilter")
                    for ratio in ("0.01", "0.08", "0.64")
                ),
                encoding="utf-8",
            )
            trial_budgets = root / "trial_budgets.csv"
            trial_budgets.write_text(
                "search_ef,candidate_pool_size\n4,4\n8,4\n",
                encoding="utf-8",
            )
            for method in ("cell", "hnsw", "primary", "winfilter"):
                trials = root / f"{method}_trials.csv"
                tune_command = [
                    ARGS.tune_runner,
                    "-method", method,
                    "-dataset", "toy",
                    "-N", "12",
                    "-dataset_path", str(data),
                    "-query_path", str(queries),
                    "-attrs_path", str(attrs),
                    "-attr_dim", "3",
                    "-workload_dir", str(output),
                    "-trials_path", str(trial_budgets),
                    "-output_csv", str(trials),
                    "-query_num", "6",
                    "-test_query_count", "4",
                    "-validation_query_count", "2",
                    "-query_k", "2",
                    "-seed", "2025",
                    "-warmup_query_count", "1",
                    "-segments_per_attr", "2",
                    "-min_cell_size", "64",
                    "-dsg_k", "4",
                    "-dsg_ef_construction", "16",
                    "-dsg_ef_max", "32",
                    "-dsg_alpha", "1.2",
                    "-hnsw_M", "4",
                    "-hnsw_ef_construction", "16",
                    "-winfilter_min_node_size", "64",
                ]
                tuned = subprocess.run(
                    tune_command, text=True, capture_output=True
                )
                self.assertEqual(tuned.returncode, 0, tuned.stderr)
                self.assertEqual(
                    len(trials.read_text(encoding="utf-8").splitlines()),
                    19,
                )
            for method in (
                "cell",
                "hnsw",
                "primary",
                "winfilter-p1",
                "winfilter-p3",
                "winfilter-p5",
            ):
                result = root / f"{method}.jsonl"
                method_command = [
                    ARGS.method_runner,
                    "-method", method,
                    "-dataset", "toy",
                    "-N", "12",
                    "-dataset_path", str(data),
                    "-query_path", str(queries),
                    "-attrs_path", str(attrs),
                    "-attr_dim", "3",
                    "-initial_labels_path", str(initial),
                    "-remaining_labels_path", str(remaining),
                    "-split_sidecar_path", str(sidecar),
                    "-workload_dir", str(output),
                    "-matched_params_path", str(matched),
                    "-output_jsonl", str(result),
                    "-query_num", "6",
                    "-test_query_count", "4",
                    "-validation_query_count", "2",
                    "-query_k", "2",
                    "-seed", "2025",
                    "-initial_size", "4",
                    "-batch_size", "4",
                    "-repeat", "1",
                    "-repeat_seed", "2025",
                    "-git_commit", "0123456789abcdef0123456789abcdef01234567",
                    "-fixed_search_ef", "8",
                    "-fixed_candidate_pool_size", "4",
                    "-warmup_query_count", "1",
                    "-segments_per_attr", "2",
                    "-min_cell_size", "64",
                    "-dsg_k", "4",
                    "-dsg_ef_construction", "16",
                    "-dsg_ef_max", "32",
                    "-dsg_alpha", "1.2",
                    "-hnsw_M", "4",
                    "-hnsw_ef_construction", "16",
                    "-winfilter_min_node_size", "64",
                ]
                ran = subprocess.run(
                    method_command, text=True, capture_output=True
                )
                self.assertEqual(ran.returncode, 0, ran.stderr)
                records = [
                    json.loads(line)
                    for line in result.read_text(encoding="utf-8").splitlines()
                ]
                self.assertTrue(all(
                    record["repeat_seed"] == 2025
                    and record["git_commit"] ==
                    "0123456789abcdef0123456789abcdef01234567"
                    for record in records
                ))
                self.assertEqual(
                    sum(r["record_type"] == "build" for r in records), 1
                )
                self.assertEqual(
                    sum(r["record_type"] == "maintenance" for r in records), 2
                )
                expected_queries = 36 if method in (
                    "winfilter-p3", "winfilter-p5"
                ) else 18
                self.assertEqual(
                    sum(r["record_type"] == "query" for r in records),
                    expected_queries,
                )
                diagnostics = [
                    record for record in records
                    if record["record_type"] == "cell_diagnostics"
                ]
                if method == "cell":
                    self.assertEqual(len(diagnostics), 3)
                    self.assertEqual(diagnostics[-1]["indexed_label_count"], 12)
                    self.assertEqual(
                        sum(cell["cell_size"] for cell in diagnostics[-1]["cell_occupancy"]),
                        12,
                    )
                else:
                    self.assertEqual(diagnostics, [])
                for query_record in (
                    record for record in records if record["record_type"] == "query"
                ):
                    self.assertGreaterEqual(
                        query_record["candidates_p90"], query_record["candidates_p50"]
                    )
                    if method == "cell":
                        self.assertIsNotNone(query_record["avg_touched_cells"])
                        self.assertGreaterEqual(
                            query_record["touched_cells_p90"],
                            query_record["touched_cells_p50"],
                        )
                    else:
                        self.assertIsNone(query_record["avg_touched_cells"])
                        self.assertIsNone(query_record["touched_cells_p50"])
                        self.assertIsNone(query_record["touched_cells_p90"])
                manifest = json.loads(
                    Path(str(result) + ".manifest.json").read_text(encoding="utf-8")
                )
                self.assertEqual(manifest["repeat_seed"], 2025)
                self.assertEqual(
                    manifest["git_commit"],
                    "0123456789abcdef0123456789abcdef01234567",
                )

            unified = root / "unified"
            environment = dict(os.environ)
            environment.update(
                {
                    "MODE": "toy",
                    "BUILD_DIR": str(Path(ARGS.method_runner).parent.parent),
                    "RESULT_ROOT": str(unified),
                    "DATASET": "toy",
                    "N": "12",
                    "DATASET_PATH": str(data),
                    "QUERY_PATH": str(queries),
                    "ATTRS_PATH": str(attrs),
                    "INITIAL_LABELS_PATH": str(initial),
                    "REMAINING_LABELS_PATH": str(remaining),
                    "SPLIT_SIDECAR_PATH": str(sidecar),
                    "REFERENCE_RANGES_ROOT": str(reference),
                    "ATTR_DIM": "3",
                    "QUERY_NUM": "6",
                    "TEST_QUERY_COUNT": "4",
                    "VALIDATION_QUERY_COUNT": "2",
                    "QUERY_K": "2",
                    "INITIAL_SIZE": "4",
                    "BATCH_SIZE": "4",
                    "REPEAT_SEEDS": "2025",
                    "FIXED_SEARCH_EF": "8",
                    "FIXED_CANDIDATE_POOL_SIZE": "4",
                    "WARMUP_QUERY_COUNT": "1",
                    "SEGMENTS_PER_ATTR": "2",
                    "MIN_CELL_SIZE": "64",
                    "DSG_K": "4",
                    "DSG_EF_CONSTRUCTION": "16",
                    "DSG_EF_MAX": "32",
                    "HNSW_M": "4",
                    "HNSW_EF_CONSTRUCTION": "16",
                    "WINFILTER_MIN_NODE_SIZE": "64",
                    "MIN_DISK_FREE_GIB": "0",
                    "GIT_COMMIT_OVERRIDE": "0123456789abcdef0123456789abcdef01234567",
                    "SKIP_PLOTS": "1",
                    "MAX_BATCHES": "1",
                    "SKIP_TUNING": "1",
                }
            )
            ran = subprocess.run(
                ["bash", ARGS.unified_runner],
                env=environment,
                text=True,
                capture_output=True,
            )
            failure_details = []
            if ran.returncode:
                for failed_root in root.glob("unified.failed.*"):
                    for log in failed_root.rglob("*.log"):
                        failure_details.append(
                            f"\n--- {log} ---\n"
                            + log.read_text(encoding="utf-8", errors="replace")
                        )
            self.assertEqual(
                ran.returncode, 0,
                ran.stderr + "\nstdout:\n" + ran.stdout
                + "".join(failure_details),
            )
            self.assertTrue(
                (unified / "raw" / "checkpoint_metrics.csv").is_file()
            )
            self.assertEqual(
                len(
                    (unified / "raw" / "checkpoint_metrics.csv")
                    .read_text(encoding="utf-8")
                    .splitlines()
                ),
                111,
            )
            run_config = json.loads(
                (unified / "run_config.json").read_text(encoding="utf-8")
            )
            self.assertEqual(run_config["final_size"], 8)
            self.assertEqual(run_config["format_version"], 2)
            self.assertEqual(
                run_config["methods"],
                ["cell", "hnsw", "primary", "winfilter-p1", "winfilter-p3", "winfilter-p5"],
            )

            subset = root / "unified-subset"
            subset_environment = dict(environment)
            subset_environment.update({
                "RESULT_ROOT": str(subset),
                "RUN_METHODS": "cell hnsw primary winfilter-p1",
                "RANGE_REFERENCE_MODE": "generate",
            })
            subset_environment.pop("REFERENCE_RANGES_ROOT")
            subset_run = subprocess.run(
                ["bash", ARGS.unified_runner], env=subset_environment,
                text=True, capture_output=True,
            )
            self.assertEqual(
                subset_run.returncode, 0,
                subset_run.stderr + "\nstdout:\n" + subset_run.stdout,
            )
            subset_config = json.loads(
                (subset / "run_config.json").read_text(encoding="utf-8")
            )
            self.assertEqual(
                subset_config["methods"],
                ["cell", "hnsw", "primary", "winfilter-p1"],
            )
            self.assertEqual(subset_config["dataset"], "toy")
            self.assertEqual(subset_config["result_schema_version"], "phase7-online-v1")
            self.assertEqual(len(subset_config["query_split_sha256"]), 64)
            self.assertEqual(len(subset_config["workload_manifest_sha256"]), 64)
            self.assertEqual(
                {path.stem for path in (subset / "raw" / "repeat_01").glob("*.jsonl")},
                {"cell", "hnsw", "primary", "winfilter-p1"},
            )
            self.assertEqual(
                len((subset / "raw" / "checkpoint_metrics.csv").read_text().splitlines()),
                59,
            )

            corrected = root / "unified-distribution-matched"
            corrected_environment = dict(environment)
            corrected_environment.update({
                "RESULT_ROOT": str(corrected),
                "RUN_METHODS": "cell",
                "RANGE_REFERENCE_MODE": "generate",
                "RANGE_GENERATION_MODE": "distribution_matched",
                "FROZEN_RANGES_ROOT": str(generated_output / "ranges"),
            })
            corrected_environment.pop("REFERENCE_RANGES_ROOT")
            corrected_run = subprocess.run(
                ["bash", ARGS.unified_runner], env=corrected_environment,
                text=True, capture_output=True,
            )
            corrected_failure_details = []
            if corrected_run.returncode:
                for failed_root in root.glob("unified-distribution-matched.failed.*"):
                    for log in failed_root.rglob("*.log"):
                        corrected_failure_details.append(
                            f"\n--- {log} ---\n"
                            + log.read_text(encoding="utf-8", errors="replace")
                        )
            self.assertEqual(
                corrected_run.returncode, 0,
                corrected_run.stderr + "\nstdout:\n" + corrected_run.stdout
                + "".join(corrected_failure_details),
            )
            corrected_manifest = json.loads(
                (corrected / "workload" / "workload_manifest.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(
                corrected_manifest["range_generation_mode"],
                "distribution_matched",
            )
            corrected_config = (corrected / "config.yaml").read_text(
                encoding="utf-8"
            )
            self.assertIn('range_generation_mode: "distribution_matched"', corrected_config)
            self.assertIn(
                f'frozen_ranges_root: "{generated_output / "ranges"}"',
                corrected_config,
            )

            single = root / "unified-single"
            single_environment = dict(environment)
            single_environment.update({
                "RESULT_ROOT": str(single),
                "RUN_METHODS": "cell",
                "RANGE_REFERENCE_MODE": "generate",
                "MAX_BATCHES": "0",
                "SKIP_TUNING": "0",
            })
            single_environment.pop("REFERENCE_RANGES_ROOT")
            single_run = subprocess.run(
                ["bash", ARGS.unified_runner], env=single_environment,
                text=True, capture_output=True,
            )
            self.assertEqual(
                single_run.returncode, 0,
                single_run.stderr + "\nstdout:\n" + single_run.stdout,
            )
            selected = (single / "tuning" / "selected_params.csv").read_text(
                encoding="utf-8"
            ).splitlines()
            self.assertEqual(len(selected), 4)
            self.assertTrue(all(line.startswith("cell,") for line in selected[1:]))
            self.assertEqual(
                {path.stem for path in (single / "raw" / "repeat_01").glob("*.jsonl")},
                {"cell"},
            )

            invalid_environment = dict(environment)
            invalid_environment.update({
                "RESULT_ROOT": str(root / "invalid-methods"),
                "RUN_METHODS": "cell cell",
            })
            invalid_run = subprocess.run(
                ["bash", ARGS.unified_runner], env=invalid_environment,
                text=True, capture_output=True,
            )
            self.assertNotEqual(invalid_run.returncode, 0)
            self.assertIn("duplicate", invalid_run.stderr.lower())

            short_command = list(command)
            short_command[short_command.index(str(queries))] = str(short_queries)
            short_command[short_command.index(str(output))] = str(
                root / "short-output"
            )
            failed = subprocess.run(
                short_command, text=True, capture_output=True
            )
            self.assertNotEqual(failed.returncode, 0)
            self.assertIn("vector shape", failed.stderr)
            self.assertFalse((root / "short-output").exists())


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--generator", required=True)
    parser.add_argument("--groundtruth-generator", required=True)
    parser.add_argument("--split-generator", required=True)
    parser.add_argument("--attribute-generator", required=True)
    parser.add_argument("--python", required=True)
    parser.add_argument("--method-runner", required=True)
    parser.add_argument("--tune-runner", required=True)
    parser.add_argument("--unified-runner", required=True)
    return parser.parse_args()


if __name__ == "__main__":
    ARGS = parse_args()
    unittest.main(argv=["test_phase61_workload_cli.py"])
