#!/usr/bin/env python3

import argparse
import csv
import importlib.util
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock
from pathlib import Path


RATIO_PCTS = (1, 2, 4, 8, 16, 32, 64)

LONG_COLUMNS = (
    "dataset", "N", "attr_dim", "seed", "query_num", "query_k",
    "segments_per_attr", "initial_ratio", "initial_size", "remaining_size",
    "range_ratio", "method", "candidate_pool_size", "search_ef",
    "build_time_ms", "insert_time_ms", "insert_qps", "inserted_count",
    "brute_to_dsg_transition_count", "query_recall", "query_qps",
    "query_latency_ms", "partial_index_size_bytes", "avg_touched_cells",
    "avg_candidate_count", "avg_returned_after_filter",
    "incomplete_query_count",
)

SUMMARY_BASE_COLUMNS = (
    "dataset", "N", "attr_dim", "seed", "query_num", "query_k", "method",
    "segments_per_attr", "initial_ratio", "initial_size", "remaining_size",
    "candidate_pool_size", "search_ef", "build_time_ms", "insert_time_ms",
    "insert_qps", "inserted_count", "brute_to_dsg_transition_count",
    "partial_index_size_bytes",
)
SUMMARY_COLUMNS = (
    *SUMMARY_BASE_COLUMNS,
    *(column for percent in RATIO_PCTS for column in (
        f"query_recall_{percent}pct", f"query_qps_{percent}pct",
        f"query_latency_ms_{percent}pct", f"incomplete_query_count_{percent}pct",
    )),
    "incomplete_query_count_total",
)


def header(segment: int, ratio: str) -> str:
    return (
        "[runner][config] method=Dynamic-Cell-DSG "
        f"segments_per_attr={segment} initial_ratio={ratio} "
        "search_ef=32 candidate_pool_size=16 query_k=3 "
        "min_cell_size=8 seed=2025"
    )


def build_record(initial: int, remaining: int, size: int) -> str:
    return (
        "[DynamicCellDSG][Build] BuildTimeMs=12.500000 "
        f"IndexSizeBytes={size} InitialSize={initial} "
        f"RemainingSize={remaining} TotalCells=4 NonEmptyCells=4 "
        "DsgCells=2 BruteCells=2 AvgCellSize=8.000000 "
        "MinCellSize=4 MaxCellSize=12"
    )


def insert_record(remaining: int) -> str:
    return (
        "[DynamicCellDSG][Insert] InsertTimeMs=3.500000 "
        f"InsertQPS=9142.857143 InsertedCount={remaining} "
        "BruteToDsgTransitionCount=2"
    )


def query_record(percent: int, size: int) -> str:
    return (
        f"[DynamicCellDSG][Query] RangeRatio={percent:.4f} "
        "QueryRecall=0.8750 QueryQPS=8000.000000 "
        "QueryLatencyMs=0.125000 "
        f"IndexSizeBytes={size} AvgTouchedCells=2.0000 "
        "AvgCandidateCount=12.0000 AvgReturnedAfterFilter=2.5000 "
        "IncompleteQueryCount=1"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--collector", required=True, type=Path)
    return parser.parse_args()


ARGS: argparse.Namespace


class CollectorFixture:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.log_dir = root / "logs"
        self.log_dir.mkdir(parents=True)
        self.config = root / "run_config.txt"
        self.long_csv = root / "dynamic_cell_dsg.csv"
        self.summary_csv = root / "dynamic_cell_dsg_summary.csv"
        self.write_config()
        self.write_logs()

    def write_config(self) -> None:
        values = {
            "git_commit": "0123456789abcdef",
            "git_branch": "codex/test",
            "build_dir": str(self.root / "build"),
            "dataset_path": str(self.root / "data.bin"),
            "query_path": str(self.root / "query.bin"),
            "attrs_path": str(self.root / "attrs.bin"),
            "gt_root": str(self.root / "groundtruth"),
            "result_dir": str(self.root),
            "index_root": str(self.root / "indexes"),
            "log_dir": str(self.log_dir),
            "remaining_root": str(self.root / "remaining"),
            "dataset": "toy",
            "n": "64",
            "attr_dim": "3",
            "seed": "2025",
            "query_num": "8",
            "query_k": "3",
            "search_ef": "32",
            "candidate_pool_size": "16",
            "segments_list": "2 4",
            "initial_ratios": "0.5",
            "configurations": "s2_r050 s4_r050",
            "min_cell_size": "8",
            "dsg_k": "8",
            "dsg_ef_construction": "32",
            "dsg_ef_max": "64",
            "dsg_alpha": "1.2",
            "force_rebuild": "0",
            "force_regenerate_workload": "0",
            "started_utc": "2026-07-17T00:00:00Z",
        }
        self.config.write_text(
            "".join(f"{key}={value}\n" for key, value in values.items()),
            encoding="utf-8",
        )

    def write_logs(self) -> None:
        for segment in (2, 4):
            name = f"s{segment}_r050"
            (self.log_dir / f"dynamic_cell_dsg_{name}_build.log").write_text(
                f"{header(segment, '0.5')}\n{build_record(32, 32, 4096)}\n",
                encoding="utf-8",
            )
            (self.log_dir / f"dynamic_cell_dsg_{name}_insert_query.log").write_text(
                "\n".join(
                    [
                        header(segment, "0.5"),
                        insert_record(32),
                        *(query_record(percent, 4096) for percent in RATIO_PCTS),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

    def path(self, name: str) -> Path:
        return self.log_dir / name

    def build_path(self, segment: int = 2) -> Path:
        return self.path(f"dynamic_cell_dsg_s{segment}_r050_build.log")

    def insert_query_path(self, segment: int = 2) -> Path:
        return self.path(f"dynamic_cell_dsg_s{segment}_r050_insert_query.log")

    def run(self) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [
                sys.executable,
                str(ARGS.collector),
                "--config",
                str(self.config),
                "--log-dir",
                str(self.log_dir),
                "--long-csv",
                str(self.long_csv),
                "--summary-csv",
                str(self.summary_csv),
            ],
            capture_output=True,
            text=True,
            check=False,
        )

    def run_without_arguments(self) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, str(ARGS.collector)],
            capture_output=True,
            text=True,
            check=False,
        )


class DynamicResultsCollectorTest(unittest.TestCase):
    def make_fixture(self) -> tuple[tempfile.TemporaryDirectory[str], CollectorFixture]:
        temporary = tempfile.TemporaryDirectory()
        return temporary, CollectorFixture(Path(temporary.name))

    def assert_failure(self, fixture: CollectorFixture, needle: str) -> None:
        old_long = b"old long CSV\n"
        old_summary = b"old summary CSV\n"
        fixture.long_csv.write_bytes(old_long)
        fixture.summary_csv.write_bytes(old_summary)
        result = fixture.run()
        output = result.stdout + result.stderr
        self.assertNotEqual(result.returncode, 0, output)
        self.assertIn("dynamic collector error:", output.lower())
        self.assertIn(needle.lower(), output.lower())
        self.assertEqual(fixture.long_csv.read_bytes(), old_long)
        self.assertEqual(fixture.summary_csv.read_bytes(), old_summary)

    def load_collector(self):
        spec = importlib.util.spec_from_file_location(
            "dynamic_results_collector_test_module", ARGS.collector
        )
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        return module

    def test_valid_logs_render_exact_long_and_summary_csv_schemas(self) -> None:
        temporary, fixture = self.make_fixture()
        with temporary:
            result = fixture.run()
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            with fixture.long_csv.open(newline="", encoding="utf-8") as stream:
                long_reader = csv.DictReader(stream)
                self.assertEqual(tuple(long_reader.fieldnames or ()), LONG_COLUMNS)
                long_rows = list(long_reader)
            with fixture.summary_csv.open(newline="", encoding="utf-8") as stream:
                wide_reader = csv.DictReader(stream)
                self.assertEqual(tuple(wide_reader.fieldnames or ()), SUMMARY_COLUMNS)
                wide_rows = list(wide_reader)

            self.assertEqual(len(long_rows), 14)
            self.assertEqual(len(wide_rows), 2)
            self.assertEqual(long_rows[0]["range_ratio"], "0.01")
            self.assertEqual(long_rows[6]["range_ratio"], "0.64")
            self.assertEqual(long_rows[0]["method"], "Dynamic-Cell-DSG")
            self.assertEqual(long_rows[0]["segments_per_attr"], "2")
            self.assertEqual(long_rows[0]["initial_ratio"], "0.5")
            self.assertEqual(long_rows[0]["partial_index_size_bytes"], "4096")
            self.assertEqual(wide_rows[0]["query_recall_64pct"], "0.875")
            self.assertEqual(wide_rows[0]["incomplete_query_count_total"], "7")
            self.assertNotIn("query_recall_mean", wide_rows[0])

    def test_initial_size_uses_cpp_double_floor_semantics(self) -> None:
        temporary, fixture = self.make_fixture()
        with temporary:
            config = fixture.config.read_text(encoding="utf-8")
            config = config.replace("n=64\n", "n=50\n")
            config = config.replace("initial_ratios=0.5\n", "initial_ratios=0.58\n")
            config = config.replace(
                "configurations=s2_r050 s4_r050\n",
                "configurations=s2_r058 s4_r058\n",
            )
            fixture.config.write_text(config, encoding="utf-8")
            for path in fixture.log_dir.iterdir():
                path.unlink()
            for segment in (2, 4):
                name = f"s{segment}_r058"
                fixture.path(f"dynamic_cell_dsg_{name}_build.log").write_text(
                    f"{header(segment, '0.58')}\n{build_record(28, 22, 4096)}\n",
                    encoding="utf-8",
                )
                fixture.path(
                    f"dynamic_cell_dsg_{name}_insert_query.log"
                ).write_text(
                    "\n".join(
                        [
                            header(segment, "0.58"),
                            insert_record(22),
                            *(
                                query_record(percent, 4096)
                                for percent in RATIO_PCTS
                            ),
                        ]
                    )
                    + "\n",
                    encoding="utf-8",
                )

            result = fixture.run()
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            with fixture.long_csv.open(newline="", encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(rows[0]["initial_ratio"], "0.58")
            self.assertEqual(rows[0]["initial_size"], "28")
            self.assertEqual(rows[0]["remaining_size"], "22")

    def test_non_applicable_row_value_serializes_as_empty_cell(self) -> None:
        temporary, fixture = self.make_fixture()
        with temporary:
            collector = self.load_collector()
            row = {column: "" for column in LONG_COLUMNS}
            row["dataset"] = "toy"
            temporary_csv = collector.write_csv_temp(
                fixture.long_csv, LONG_COLUMNS, [row]
            )
            with temporary_csv.open(newline="", encoding="utf-8") as stream:
                output = next(csv.DictReader(stream))
            self.assertEqual(output["partial_index_size_bytes"], "")
            self.assertNotEqual(output["partial_index_size_bytes"], "0")

    def test_publish_pair_restores_both_old_files_after_second_rename_failure(self) -> None:
        temporary, fixture = self.make_fixture()
        with temporary:
            collector = self.load_collector()
            old_long = b"old long CSV\n"
            old_summary = b"old summary CSV\n"
            fixture.long_csv.write_bytes(old_long)
            fixture.summary_csv.write_bytes(old_summary)
            long_temp = collector.write_csv_temp(
                fixture.long_csv, LONG_COLUMNS, [{column: "" for column in LONG_COLUMNS}]
            )
            summary_temp = collector.write_csv_temp(
                fixture.summary_csv, SUMMARY_COLUMNS,
                [{column: "" for column in SUMMARY_COLUMNS}],
            )

            def fail_between_renames() -> None:
                raise OSError("injected rename failure")

            with self.assertRaisesRegex(OSError, "injected rename failure"):
                collector.publish_pair(
                    long_temp,
                    summary_temp,
                    fixture.long_csv,
                    fixture.summary_csv,
                    after_first_rename=fail_between_renames,
                )
            self.assertEqual(fixture.long_csv.read_bytes(), old_long)
            self.assertEqual(fixture.summary_csv.read_bytes(), old_summary)

    def test_publish_pair_keeps_committed_files_when_backup_cleanup_fails(self) -> None:
        temporary, fixture = self.make_fixture()
        with temporary:
            collector = self.load_collector()
            fixture.long_csv.write_bytes(b"old long CSV\n")
            fixture.summary_csv.write_bytes(b"old summary CSV\n")
            long_temp = collector.write_csv_temp(
                fixture.long_csv, LONG_COLUMNS,
                [{column: "new" for column in LONG_COLUMNS}],
            )
            summary_temp = collector.write_csv_temp(
                fixture.summary_csv, SUMMARY_COLUMNS,
                [{column: "new" for column in SUMMARY_COLUMNS}],
            )
            original_unlink = Path.unlink

            def fail_backup_cleanup(path: Path, *args, **kwargs) -> None:
                if ".backup." in path.name and kwargs.get("missing_ok"):
                    raise OSError("injected backup cleanup failure")
                original_unlink(path, *args, **kwargs)

            with mock.patch.object(Path, "unlink", fail_backup_cleanup):
                collector.publish_pair(
                    long_temp, summary_temp, fixture.long_csv, fixture.summary_csv
                )

            self.assertIn("new", fixture.long_csv.read_text(encoding="utf-8"))
            self.assertIn("new", fixture.summary_csv.read_text(encoding="utf-8"))

    def test_missing_first_line_header_is_fatal(self) -> None:
        temporary, fixture = self.make_fixture()
        with temporary:
            path = fixture.build_path()
            path.write_text("not a configuration header\n" + "\n".join(path.read_text(encoding="utf-8").splitlines()[1:]) + "\n", encoding="utf-8")
            self.assert_failure(fixture, "configuration header")

    def test_duplicate_header_field_is_fatal(self) -> None:
        temporary, fixture = self.make_fixture()
        with temporary:
            path = fixture.build_path()
            path.write_text(path.read_text(encoding="utf-8").replace("seed=2025", "seed=2025 seed=2025", 1), encoding="utf-8")
            self.assert_failure(fixture, "duplicate header field")

    def test_unknown_header_field_is_fatal(self) -> None:
        temporary, fixture = self.make_fixture()
        with temporary:
            path = fixture.build_path()
            path.write_text(path.read_text(encoding="utf-8").replace("seed=2025", "seed=2025 unknown=value", 1), encoding="utf-8")
            self.assert_failure(fixture, "unknown header field")

    def test_header_setting_mismatch_is_fatal(self) -> None:
        temporary, fixture = self.make_fixture()
        with temporary:
            path = fixture.build_path()
            path.write_text(path.read_text(encoding="utf-8").replace("search_ef=32", "search_ef=31", 1), encoding="utf-8")
            self.assert_failure(fixture, "search_ef mismatch")

    def test_duplicate_run_config_key_is_fatal(self) -> None:
        temporary, fixture = self.make_fixture()
        with temporary:
            with fixture.config.open("a", encoding="utf-8") as stream:
                stream.write("seed=2025\n")
            self.assert_failure(fixture, "duplicate config key")

    def test_invalid_utf8_config_is_fatal(self) -> None:
        temporary, fixture = self.make_fixture()
        with temporary:
            fixture.config.write_bytes(b"\xff")
            self.assert_failure(fixture, "failed to read run config")

    def test_invalid_utf8_log_is_fatal(self) -> None:
        temporary, fixture = self.make_fixture()
        with temporary:
            fixture.build_path().write_bytes(b"\xff")
            self.assert_failure(fixture, "failed to read log")

    def test_cli_argument_error_uses_dynamic_prefix(self) -> None:
        temporary, fixture = self.make_fixture()
        with temporary:
            result = fixture.run_without_arguments()
            self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
            self.assertTrue(
                result.stderr.startswith("dynamic collector error:"), result.stderr
            )
            self.assertNotIn("Traceback", result.stderr)

    def test_missing_build_record_is_fatal(self) -> None:
        temporary, fixture = self.make_fixture()
        with temporary:
            path = fixture.build_path()
            path.write_text(header(2, "0.5") + "\n", encoding="utf-8")
            self.assert_failure(fixture, "build record")

    def test_duplicate_insert_record_is_fatal(self) -> None:
        temporary, fixture = self.make_fixture()
        with temporary:
            path = fixture.insert_query_path()
            lines = path.read_text(encoding="utf-8").splitlines()
            path.write_text("\n".join([*lines[:2], lines[1], *lines[2:]]) + "\n", encoding="utf-8")
            self.assert_failure(fixture, "duplicate insertion")

    def test_missing_ratio_is_fatal(self) -> None:
        temporary, fixture = self.make_fixture()
        with temporary:
            path = fixture.insert_query_path()
            lines = path.read_text(encoding="utf-8").splitlines()
            path.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")
            self.assert_failure(fixture, "missing query ratio")

    def test_duplicate_ratio_is_fatal(self) -> None:
        temporary, fixture = self.make_fixture()
        with temporary:
            path = fixture.insert_query_path()
            lines = path.read_text(encoding="utf-8").splitlines()
            path.write_text("\n".join([*lines, lines[2]]) + "\n", encoding="utf-8")
            self.assert_failure(fixture, "duplicate query ratio")

    def test_extra_ratio_is_fatal(self) -> None:
        temporary, fixture = self.make_fixture()
        with temporary:
            path = fixture.insert_query_path()
            with path.open("a", encoding="utf-8") as stream:
                stream.write(query_record(3, 4096) + "\n")
            self.assert_failure(fixture, "unexpected query ratio")

    def test_nonfinite_metric_is_fatal(self) -> None:
        temporary, fixture = self.make_fixture()
        with temporary:
            path = fixture.build_path()
            path.write_text(path.read_text(encoding="utf-8").replace("BuildTimeMs=12.500000", "BuildTimeMs=NaN", 1), encoding="utf-8")
            self.assert_failure(fixture, "finite numeric")

    def test_extreme_positive_decimal_exponent_is_rejected_without_replacing_csvs(self) -> None:
        temporary, fixture = self.make_fixture()
        with temporary:
            path = fixture.build_path()
            path.write_text(
                path.read_text(encoding="utf-8").replace(
                    "BuildTimeMs=12.500000", "BuildTimeMs=1e1000000", 1
                ),
                encoding="utf-8",
            )
            started = time.perf_counter()
            self.assert_failure(fixture, "numeric representation")
            self.assertLess(time.perf_counter() - started, 5.0)

    def test_extreme_negative_decimal_exponent_is_rejected_without_replacing_csvs(self) -> None:
        temporary, fixture = self.make_fixture()
        with temporary:
            path = fixture.build_path()
            path.write_text(
                path.read_text(encoding="utf-8").replace(
                    "BuildTimeMs=12.500000", "BuildTimeMs=1e-1000000", 1
                ),
                encoding="utf-8",
            )
            started = time.perf_counter()
            self.assert_failure(fixture, "numeric representation")
            self.assertLess(time.perf_counter() - started, 5.0)

    def test_fractional_count_is_fatal(self) -> None:
        temporary, fixture = self.make_fixture()
        with temporary:
            path = fixture.build_path()
            path.write_text(path.read_text(encoding="utf-8").replace("IndexSizeBytes=4096", "IndexSizeBytes=4096.5", 1), encoding="utf-8")
            self.assert_failure(fixture, "integer")

    def test_initial_remaining_mismatch_is_fatal(self) -> None:
        temporary, fixture = self.make_fixture()
        with temporary:
            path = fixture.build_path()
            path.write_text(path.read_text(encoding="utf-8").replace("InitialSize=32", "InitialSize=31", 1), encoding="utf-8")
            self.assert_failure(fixture, "initial_size + remaining_size")

    def test_inserted_remaining_mismatch_is_fatal(self) -> None:
        temporary, fixture = self.make_fixture()
        with temporary:
            path = fixture.insert_query_path()
            path.write_text(path.read_text(encoding="utf-8").replace("InsertedCount=32", "InsertedCount=31", 1), encoding="utf-8")
            self.assert_failure(fixture, "inserted_count")

    def test_query_index_size_mismatch_is_fatal(self) -> None:
        temporary, fixture = self.make_fixture()
        with temporary:
            path = fixture.insert_query_path()
            path.write_text(path.read_text(encoding="utf-8").replace("IndexSizeBytes=4096", "IndexSizeBytes=4097", 1), encoding="utf-8")
            self.assert_failure(fixture, "IndexSizeBytes")

    def test_recall_out_of_range_is_fatal(self) -> None:
        temporary, fixture = self.make_fixture()
        with temporary:
            path = fixture.insert_query_path()
            path.write_text(path.read_text(encoding="utf-8").replace("QueryRecall=0.8750", "QueryRecall=1.0001", 1), encoding="utf-8")
            self.assert_failure(fixture, "QueryRecall")

    def test_incomplete_exceeds_query_num_is_fatal(self) -> None:
        temporary, fixture = self.make_fixture()
        with temporary:
            path = fixture.insert_query_path()
            path.write_text(path.read_text(encoding="utf-8").replace("IncompleteQueryCount=1", "IncompleteQueryCount=9", 1), encoding="utf-8")
            self.assert_failure(fixture, "IncompleteQueryCount")

    def test_missing_configuration_is_fatal(self) -> None:
        temporary, fixture = self.make_fixture()
        with temporary:
            fixture.config.write_text(fixture.config.read_text(encoding="utf-8").replace("configurations=s2_r050 s4_r050", "configurations=s2_r050", 1), encoding="utf-8")
            self.assert_failure(fixture, "configuration set")


if __name__ == "__main__":
    ARGS = parse_args()
    unittest.main(argv=[sys.argv[0]])
