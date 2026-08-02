#!/usr/bin/env python3

import argparse
import json
import os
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
                self.assertTrue(Path(str(result) + ".manifest.json").is_file())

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
                    "GIT_COMMIT_OVERRIDE": "phase61-toy-test",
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
                109,
            )
            run_config = json.loads(
                (unified / "run_config.json").read_text(encoding="utf-8")
            )
            self.assertEqual(run_config["final_size"], 8)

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
