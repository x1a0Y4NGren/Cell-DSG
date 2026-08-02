#!/usr/bin/env python3
"""Tests for the strict Dynamic Cell-DSG result analyzer."""

from __future__ import annotations

import argparse
import csv
import importlib.util
import subprocess
import sys
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path
from unittest import mock


RATIOS = ("0.01", "0.02", "0.04", "0.08", "0.16", "0.32", "0.64")
LONG_COLUMNS = (
    "dataset", "N", "attr_dim", "seed", "query_num", "query_k",
    "segments_per_attr", "initial_ratio", "initial_size", "remaining_size",
    "range_ratio", "method", "candidate_pool_size", "search_ef",
    "build_time_ms", "insert_time_ms", "insert_qps", "inserted_count",
    "brute_to_dsg_transition_count", "query_recall", "query_qps",
    "query_latency_ms", "partial_index_size_bytes", "avg_touched_cells",
    "avg_candidate_count", "avg_returned_after_filter", "incomplete_query_count",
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
    *(field for percent in (1, 2, 4, 8, 16, 32, 64) for field in (
        f"query_recall_{percent}pct", f"query_qps_{percent}pct",
        f"query_latency_ms_{percent}pct", f"incomplete_query_count_{percent}pct",
    )),
    "incomplete_query_count_total",
)
ANALYSIS_COLUMNS = (
    "dataset", "N", "attr_dim", "seed", "query_num", "query_k",
    "segments_per_attr", "initial_ratio", "initial_size",
    "remaining_size", "candidate_pool_size", "search_ef",
    "build_time_ms", "insert_time_ms", "insert_qps",
    "brute_to_dsg_transition_count", "partial_index_size_bytes",
    "mean_recall", "min_recall", "mean_query_qps", "min_query_qps",
    "max_query_latency_ms", "max_avg_candidate_count",
    "max_candidate_multiplier", "total_incomplete_query_count",
    "incomplete_concentrated_in_low_selectivity",
    "candidate_warning_level",
)
SUBPROCESS_TIMEOUT_SECONDS = 30
ANALYZER = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--analyzer", type=Path, required=True)
    return parser.parse_args()


def load_analyzer(path: Path):
    spec = importlib.util.spec_from_file_location("dynamic_results_analyzer_test_module", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"unable to load analyzer: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class AnalyzerFixture:
    def __init__(self, root: Path) -> None:
        self.result_dir = root / "results"
        self.result_dir.mkdir()
        self.config = self.result_dir / "run_config.txt"
        self.long_csv = self.result_dir / "dynamic_cell_dsg.csv"
        self.summary_csv = self.result_dir / "dynamic_cell_dsg_summary.csv"
        self.write_complete_inputs()

    def write_complete_inputs(self) -> None:
        self.config.write_text(
            "\n".join((
                "dataset=toy", "n=100", "attr_dim=3", "seed=2025",
                "query_num=10", "query_k=5", "search_ef=32",
                "candidate_pool_size=16", "segments_list=2 4 8",
                "initial_ratios=0.5", "configurations=s2_r050 s4_r050 s8_r050",
            )) + "\n",
            encoding="utf-8",
        )
        long_rows: list[dict[str, str]] = []
        summary_rows: list[dict[str, str]] = []
        for segment, multiplier in ((2, "1"), (4, "2"), (8, "4")):
            base = {
                "dataset": "toy", "N": "100", "attr_dim": "3", "seed": "2025",
                "query_num": "10", "query_k": "5", "segments_per_attr": str(segment),
                "initial_ratio": "0.5", "initial_size": "50", "remaining_size": "50",
                "method": "Dynamic-Cell-DSG", "candidate_pool_size": "16",
                "search_ef": "32", "build_time_ms": "12.5", "insert_time_ms": "5",
                "insert_qps": "10", "inserted_count": "50",
                "brute_to_dsg_transition_count": "1", "partial_index_size_bytes": "4096",
            }
            for ratio in RATIOS:
                long_rows.append({
                    **base, "range_ratio": ratio, "query_recall": "0.9",
                    "query_qps": "100", "query_latency_ms": "1",
                    "avg_touched_cells": "2", "avg_candidate_count": str(Decimal(16) * Decimal(multiplier)),
                    "avg_returned_after_filter": "5", "incomplete_query_count": "0",
                })
            summary = {key: base[key] for key in SUMMARY_BASE_COLUMNS}
            for percent in (1, 2, 4, 8, 16, 32, 64):
                summary.update({
                    f"query_recall_{percent}pct": "0.9", f"query_qps_{percent}pct": "100",
                    f"query_latency_ms_{percent}pct": "1", f"incomplete_query_count_{percent}pct": "0",
                })
            summary["incomplete_query_count_total"] = "0"
            summary_rows.append(summary)
        self.write_csv(self.long_csv, LONG_COLUMNS, long_rows)
        self.write_csv(self.summary_csv, SUMMARY_COLUMNS, summary_rows)

    @staticmethod
    def write_csv(path: Path, columns: tuple[str, ...], rows: list[dict[str, str]]) -> None:
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)

    def run(self) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, str(ARGS.analyzer), "--result_dir", str(self.result_dir)],
            text=True,
            capture_output=True,
            check=False,
            timeout=SUBPROCESS_TIMEOUT_SECONDS,
        )

    @staticmethod
    def read_csv(path: Path) -> tuple[tuple[str, ...], list[dict[str, str]]]:
        with path.open(newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            return tuple(reader.fieldnames or ()), list(reader)

    def rewrite_csv(self, path: Path, mutate) -> None:
        columns, rows = self.read_csv(path)
        mutate(rows)
        self.write_csv(path, columns, rows)


class DynamicResultsAnalyzerTest(unittest.TestCase):
    def test_analyzer_path_is_an_existing_file(self) -> None:
        self.assertTrue(ARGS.analyzer.is_file(), ARGS.analyzer)

    def make_fixture(self) -> tuple[tempfile.TemporaryDirectory[str], AnalyzerFixture]:
        temporary = tempfile.TemporaryDirectory()
        return temporary, AnalyzerFixture(Path(temporary.name))

    def assert_missing_input(self, path_name: str) -> None:
        temporary, fixture = self.make_fixture()
        with temporary:
            (fixture.result_dir / path_name).unlink()
            result = fixture.run()
            self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn("dynamic analyzer error:", result.stderr.lower())
            self.assertIn(path_name, result.stderr)
            self.assertNotIn("Traceback", result.stderr)

    def assert_failure(self, fixture: AnalyzerFixture, needle: str) -> None:
        result = fixture.run()
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("dynamic analyzer error:", result.stderr.lower())
        self.assertIn(needle.lower(), result.stderr.lower())
        self.assertNotIn("Traceback", result.stderr)

    def aggregate_fixture(self, fixture: AnalyzerFixture):
        return ANALYZER.aggregate_configurations(ANALYZER.load_inputs(fixture.result_dir))

    def assert_no_publication_debris(self, result_dir: Path) -> None:
        debris = [
            path.name for path in result_dir.iterdir()
            if any(marker in path.name for marker in (
                ".tmp.", ".backup.", ".restore.", ".stage",
            ))
        ]
        self.assertEqual(debris, [])

    def aggregate_with_incomplete_counts(
        self, fixture: AnalyzerFixture, counts: tuple[int, ...]
    ):
        self.assertEqual(len(counts), len(RATIOS))

        def mutate(rows: list[dict[str, str]]) -> None:
            for index, count in enumerate(counts):
                rows[index] = {**rows[index], "incomplete_query_count": str(count)}

        fixture.rewrite_csv(fixture.long_csv, mutate)
        summary_columns, summary_rows = fixture.read_csv(fixture.summary_csv)
        del summary_columns
        for index, percent in enumerate((1, 2, 4, 8, 16, 32, 64)):
            summary_rows[0][f"incomplete_query_count_{percent}pct"] = str(counts[index])
        summary_rows[0]["incomplete_query_count_total"] = str(sum(counts))
        fixture.write_csv(fixture.summary_csv, SUMMARY_COLUMNS, summary_rows)
        return self.aggregate_fixture(fixture)[0]

    def test_valid_untouched_fixture_cli_succeeds_and_publishes_both_outputs(self) -> None:
        temporary, fixture = self.make_fixture()
        with temporary:
            result = fixture.run()
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertEqual(result.stderr, "")
            self.assertTrue(
                (fixture.result_dir / "dynamic_cell_dsg_analysis.md").is_file()
            )
            self.assertTrue(
                (fixture.result_dir / "dynamic_cell_dsg_analysis.csv").is_file()
            )

    def test_analysis_csv_has_exact_schema_and_declared_configuration_order(self) -> None:
        temporary, fixture = self.make_fixture()
        with temporary:
            result = fixture.run()
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            analysis_csv = fixture.result_dir / "dynamic_cell_dsg_analysis.csv"
            self.assertTrue(analysis_csv.is_file())
            columns, rows = fixture.read_csv(analysis_csv)
            self.assertEqual(columns, ANALYSIS_COLUMNS)
            self.assertEqual(len(rows), 3)
            self.assertEqual(
                [row["segments_per_attr"] for row in rows],
                ["2", "4", "8"],
            )
            self.assertEqual(
                [row["incomplete_concentrated_in_low_selectivity"] for row in rows],
                ["false", "false", "false"],
            )
            self.assertEqual(
                [row["candidate_warning_level"] for row in rows],
                ["none", "warning", "severe"],
            )

    def test_markdown_contains_required_sections_rules_and_selection(self) -> None:
        temporary, fixture = self.make_fixture()
        with temporary:
            result = fixture.run()
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            markdown = fixture.result_dir / "dynamic_cell_dsg_analysis.md"
            self.assertTrue(markdown.is_file())
            report = markdown.read_text(encoding="utf-8")
            for heading in (
                "# Dynamic Cell-DSG Result Analysis",
                "## Experiment Information",
                "## Configuration Base Metrics",
                "## Query Aggregate Metrics",
                "## Candidate Explosion Check",
                "## Incomplete Result Distribution",
                "## InsertQPS by Segments",
                "## InsertQPS by Initial Ratio",
                "## Balanced Configuration",
                "## Automatic Conclusions",
            ):
                with self.subTest(heading=heading):
                    self.assertIn(heading, report)
            self.assertIn("Selected configuration: `s2_r050`", report)
            self.assertIn("total incomplete count is zero", report.lower())
            self.assertIn("<= 1.5", report)
            self.assertIn("> 1.5 and <= 3.0", report)
            self.assertIn("> 3.0", report)
            self.assertIn("lexicographic", report.lower())

    def test_automatic_conclusions_use_computed_configuration_names(self) -> None:
        temporary, fixture = self.make_fixture()
        with temporary:
            fixture.config.write_text(
                fixture.config.read_text(encoding="utf-8")
                .replace("segments_list=2 4 8", "segments_list=3 5 9")
                .replace(
                    "configurations=s2_r050 s4_r050 s8_r050",
                    "configurations=s3_r050 s5_r050 s9_r050",
                ),
                encoding="utf-8",
            )
            segment_mapping = {"2": "3", "4": "5", "8": "9"}
            for path in (fixture.long_csv, fixture.summary_csv):
                columns, rows = fixture.read_csv(path)
                for row in rows:
                    row["segments_per_attr"] = segment_mapping[row["segments_per_attr"]]
                fixture.write_csv(path, columns, rows)

            result = fixture.run()
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            markdown = fixture.result_dir / "dynamic_cell_dsg_analysis.md"
            self.assertTrue(markdown.is_file())
            report = markdown.read_text(encoding="utf-8")
            conclusions = report.split("## Automatic Conclusions", 1)[1]
            self.assertIn("s3_r050", conclusions)
            self.assertNotIn("S=2", conclusions)
            self.assertNotIn("S=4", conclusions)
            self.assertNotIn("S=8", conclusions)

    def test_balanced_conclusion_reports_computed_selection_reasons(self) -> None:
        temporary, fixture = self.make_fixture()
        with temporary:
            result = fixture.run()
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            report = (
                fixture.result_dir / "dynamic_cell_dsg_analysis.md"
            ).read_text(encoding="utf-8")
            conclusions = report.split("## Automatic Conclusions", 1)[1]
            self.assertIn(
                "`s2_r050` was eligible with candidate level `none`, total "
                "incomplete query count 0, maximum candidate multiplier 1, "
                "mean recall 0.9, and mean query QPS 100",
                conclusions,
            )

    def test_markdown_uses_safe_code_span_for_dataset_containing_backtick(self) -> None:
        temporary, fixture = self.make_fixture()
        with temporary:
            fixture.config.write_text(
                fixture.config.read_text(encoding="utf-8").replace(
                    "dataset=toy", "dataset=toy`data"
                ),
                encoding="utf-8",
            )
            for path in (fixture.long_csv, fixture.summary_csv):
                columns, rows = fixture.read_csv(path)
                for row in rows:
                    row["dataset"] = "toy`data"
                fixture.write_csv(path, columns, rows)

            result = fixture.run()
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            report = (
                fixture.result_dir / "dynamic_cell_dsg_analysis.md"
            ).read_text(encoding="utf-8")
            self.assertIn("- Dataset: `` toy`data ``", report)

    def test_failed_analysis_preserves_existing_output_pair_byte_for_byte(self) -> None:
        temporary, fixture = self.make_fixture()
        with temporary:
            markdown_output = fixture.result_dir / "dynamic_cell_dsg_analysis.md"
            csv_output = fixture.result_dir / "dynamic_cell_dsg_analysis.csv"
            markdown_sentinel = b"old markdown sentinel\r\n"
            csv_sentinel = b"old,csv,sentinel\r\n"
            markdown_output.write_bytes(markdown_sentinel)
            csv_output.write_bytes(csv_sentinel)
            fixture.rewrite_csv(
                fixture.long_csv,
                lambda rows: rows.__setitem__(
                    0, {**rows[0], "query_qps": "corrupt-input"}
                ),
            )

            result = fixture.run()
            self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertEqual(markdown_output.read_bytes(), markdown_sentinel)
            self.assertEqual(csv_output.read_bytes(), csv_sentinel)

    def test_publish_pair_restores_both_existing_outputs_after_first_replacement(self) -> None:
        temporary, fixture = self.make_fixture()
        with temporary:
            markdown_output = fixture.result_dir / "dynamic_cell_dsg_analysis.md"
            csv_output = fixture.result_dir / "dynamic_cell_dsg_analysis.csv"
            markdown_stage = fixture.result_dir / "markdown.stage"
            csv_stage = fixture.result_dir / "csv.stage"
            markdown_output.write_text("old markdown", encoding="utf-8")
            csv_output.write_text("old csv", encoding="utf-8")
            markdown_stage.write_text("new markdown", encoding="utf-8")
            csv_stage.write_text("new csv", encoding="utf-8")

            def fail_between_replacements() -> None:
                raise OSError("injected replacement failure")

            self.assertTrue(hasattr(ANALYZER, "publish_pair"))
            with self.assertRaisesRegex(OSError, "injected replacement failure"):
                ANALYZER.publish_pair(
                    markdown_stage,
                    csv_stage,
                    markdown_output,
                    csv_output,
                    after_first_replace=fail_between_replacements,
                )
            self.assertEqual(markdown_output.read_text(encoding="utf-8"), "old markdown")
            self.assertEqual(csv_output.read_text(encoding="utf-8"), "old csv")
            self.assert_no_publication_debris(fixture.result_dir)

    def test_publish_pair_removes_both_outputs_after_first_replacement_without_priors(self) -> None:
        temporary, fixture = self.make_fixture()
        with temporary:
            markdown_output = fixture.result_dir / "dynamic_cell_dsg_analysis.md"
            csv_output = fixture.result_dir / "dynamic_cell_dsg_analysis.csv"
            markdown_stage = fixture.result_dir / "markdown.stage"
            csv_stage = fixture.result_dir / "csv.stage"
            markdown_stage.write_text("new markdown", encoding="utf-8")
            csv_stage.write_text("new csv", encoding="utf-8")

            def fail_between_replacements() -> None:
                raise OSError("injected replacement failure")

            self.assertTrue(hasattr(ANALYZER, "publish_pair"))
            with self.assertRaisesRegex(OSError, "injected replacement failure"):
                ANALYZER.publish_pair(
                    markdown_stage,
                    csv_stage,
                    markdown_output,
                    csv_output,
                    after_first_replace=fail_between_replacements,
                )
            self.assertFalse(markdown_output.exists())
            self.assertFalse(csv_output.exists())
            self.assert_no_publication_debris(fixture.result_dir)

    def test_publish_pair_restores_prior_pair_after_keyboard_interrupt(self) -> None:
        temporary, fixture = self.make_fixture()
        with temporary:
            markdown_output = fixture.result_dir / "dynamic_cell_dsg_analysis.md"
            csv_output = fixture.result_dir / "dynamic_cell_dsg_analysis.csv"
            markdown_stage = fixture.result_dir / "markdown.stage"
            csv_stage = fixture.result_dir / "csv.stage"
            markdown_output.write_text("old markdown", encoding="utf-8")
            csv_output.write_text("old csv", encoding="utf-8")
            markdown_stage.write_text("new markdown", encoding="utf-8")
            csv_stage.write_text("new csv", encoding="utf-8")

            def interrupt_between_replacements() -> None:
                raise KeyboardInterrupt

            with self.assertRaises(KeyboardInterrupt):
                ANALYZER.publish_pair(
                    markdown_stage,
                    csv_stage,
                    markdown_output,
                    csv_output,
                    after_first_replace=interrupt_between_replacements,
                )

            self.assertEqual(markdown_output.read_text(encoding="utf-8"), "old markdown")
            self.assertEqual(csv_output.read_text(encoding="utf-8"), "old csv")
            self.assert_no_publication_debris(fixture.result_dir)

    def test_publish_pair_removes_new_pair_after_keyboard_interrupt_without_priors(self) -> None:
        temporary, fixture = self.make_fixture()
        with temporary:
            markdown_output = fixture.result_dir / "dynamic_cell_dsg_analysis.md"
            csv_output = fixture.result_dir / "dynamic_cell_dsg_analysis.csv"
            markdown_stage = fixture.result_dir / "markdown.stage"
            csv_stage = fixture.result_dir / "csv.stage"
            markdown_stage.write_text("new markdown", encoding="utf-8")
            csv_stage.write_text("new csv", encoding="utf-8")

            def interrupt_between_replacements() -> None:
                raise KeyboardInterrupt

            with self.assertRaises(KeyboardInterrupt):
                ANALYZER.publish_pair(
                    markdown_stage,
                    csv_stage,
                    markdown_output,
                    csv_output,
                    after_first_replace=interrupt_between_replacements,
                )

            self.assertFalse(markdown_output.exists())
            self.assertFalse(csv_output.exists())
            self.assert_no_publication_debris(fixture.result_dir)

    def test_publish_pair_rolls_back_interrupt_after_completed_install_without_priors(self) -> None:
        temporary, fixture = self.make_fixture()
        with temporary:
            markdown_output = fixture.result_dir / "dynamic_cell_dsg_analysis.md"
            csv_output = fixture.result_dir / "dynamic_cell_dsg_analysis.csv"
            markdown_stage = fixture.result_dir / "markdown.stage"
            csv_stage = fixture.result_dir / "csv.stage"
            markdown_stage.write_text("new markdown", encoding="utf-8")
            csv_stage.write_text("new csv", encoding="utf-8")
            real_replace = ANALYZER.os.replace
            interrupted = False

            def interrupt_after_completed_install(source, destination) -> None:
                nonlocal interrupted
                real_replace(source, destination)
                if not interrupted and destination == markdown_output:
                    interrupted = True
                    raise KeyboardInterrupt

            with mock.patch.object(
                ANALYZER.os, "replace", interrupt_after_completed_install
            ):
                with self.assertRaises(KeyboardInterrupt):
                    ANALYZER.publish_pair(
                        markdown_stage,
                        csv_stage,
                        markdown_output,
                        csv_output,
                    )

            self.assertTrue(interrupted)
            self.assertFalse(markdown_output.exists())
            self.assertFalse(csv_output.exists())
            self.assert_no_publication_debris(fixture.result_dir)

    def test_publish_pair_rolls_back_interrupt_after_completed_backup_move(self) -> None:
        temporary, fixture = self.make_fixture()
        with temporary:
            markdown_output = fixture.result_dir / "dynamic_cell_dsg_analysis.md"
            csv_output = fixture.result_dir / "dynamic_cell_dsg_analysis.csv"
            markdown_stage = fixture.result_dir / "markdown.stage"
            csv_stage = fixture.result_dir / "csv.stage"
            markdown_output.write_text("old markdown", encoding="utf-8")
            csv_output.write_text("old csv", encoding="utf-8")
            markdown_stage.write_text("new markdown", encoding="utf-8")
            csv_stage.write_text("new csv", encoding="utf-8")
            real_replace = ANALYZER.os.replace
            interrupted = False

            def interrupt_after_completed_backup_move(source, destination) -> None:
                nonlocal interrupted
                source_path = Path(source)
                destination_path = Path(destination)
                real_replace(source, destination)
                if (
                    not interrupted
                    and source_path == markdown_output
                    and ".backup." in destination_path.name
                ):
                    interrupted = True
                    raise KeyboardInterrupt

            with mock.patch.object(
                ANALYZER.os, "replace", interrupt_after_completed_backup_move
            ):
                with self.assertRaises(KeyboardInterrupt):
                    ANALYZER.publish_pair(
                        markdown_stage,
                        csv_stage,
                        markdown_output,
                        csv_output,
                    )

            self.assertTrue(interrupted)
            self.assertTrue(markdown_output.exists())
            self.assertTrue(csv_output.exists())
            self.assertEqual(
                markdown_output.read_text(encoding="utf-8"), "old markdown"
            )
            self.assertEqual(csv_output.read_text(encoding="utf-8"), "old csv")
            self.assert_no_publication_debris(fixture.result_dir)

    def test_publish_pair_succeeds_without_debris_with_both_or_neither_prior_output(self) -> None:
        for prior_outputs in (False, True):
            with self.subTest(prior_outputs=prior_outputs):
                temporary, fixture = self.make_fixture()
                with temporary:
                    markdown_output = fixture.result_dir / "dynamic_cell_dsg_analysis.md"
                    csv_output = fixture.result_dir / "dynamic_cell_dsg_analysis.csv"
                    markdown_stage = fixture.result_dir / "markdown.stage"
                    csv_stage = fixture.result_dir / "csv.stage"
                    if prior_outputs:
                        markdown_output.write_text("old markdown", encoding="utf-8")
                        csv_output.write_text("old csv", encoding="utf-8")
                    markdown_stage.write_text("new markdown", encoding="utf-8")
                    csv_stage.write_text("new csv", encoding="utf-8")

                    ANALYZER.publish_pair(
                        markdown_stage,
                        csv_stage,
                        markdown_output,
                        csv_output,
                    )

                    self.assertEqual(
                        markdown_output.read_text(encoding="utf-8"), "new markdown"
                    )
                    self.assertEqual(csv_output.read_text(encoding="utf-8"), "new csv")
                    self.assert_no_publication_debris(fixture.result_dir)

    def test_publish_pair_rejects_mixed_preexisting_formal_state(self) -> None:
        for existing_name, missing_name in (
            ("dynamic_cell_dsg_analysis.md", "dynamic_cell_dsg_analysis.csv"),
            ("dynamic_cell_dsg_analysis.csv", "dynamic_cell_dsg_analysis.md"),
        ):
            with self.subTest(existing_name=existing_name):
                temporary, fixture = self.make_fixture()
                with temporary:
                    existing = fixture.result_dir / existing_name
                    missing = fixture.result_dir / missing_name
                    existing.write_text("only old output", encoding="utf-8")
                    markdown_stage = fixture.result_dir / "markdown.stage"
                    csv_stage = fixture.result_dir / "csv.stage"
                    markdown_stage.write_text("new markdown", encoding="utf-8")
                    csv_stage.write_text("new csv", encoding="utf-8")

                    with self.assertRaisesRegex(
                        ANALYZER.AnalyzerError, "mixed pre-existing formal state"
                    ):
                        ANALYZER.publish_pair(
                            markdown_stage,
                            csv_stage,
                            fixture.result_dir / "dynamic_cell_dsg_analysis.md",
                            fixture.result_dir / "dynamic_cell_dsg_analysis.csv",
                        )

                    self.assertEqual(
                        existing.read_text(encoding="utf-8"), "only old output"
                    )
                    self.assertFalse(missing.exists())
                    self.assertEqual(
                        list(fixture.result_dir.glob("*.backup.*")), []
                    )

    def test_publish_pair_retains_both_backups_and_avoids_mixed_pair_when_restore_fails(self) -> None:
        temporary, fixture = self.make_fixture()
        with temporary:
            markdown_output = fixture.result_dir / "dynamic_cell_dsg_analysis.md"
            csv_output = fixture.result_dir / "dynamic_cell_dsg_analysis.csv"
            markdown_stage = fixture.result_dir / "markdown.stage"
            csv_stage = fixture.result_dir / "csv.stage"
            markdown_output.write_text("old markdown", encoding="utf-8")
            csv_output.write_text("old csv", encoding="utf-8")
            markdown_stage.write_text("new markdown", encoding="utf-8")
            csv_stage.write_text("new csv", encoding="utf-8")
            real_replace = ANALYZER.os.replace

            def fail_csv_restore(source, destination) -> None:
                source_path = Path(source)
                if (
                    destination == csv_output
                    and any(marker in source_path.name for marker in (
                        ".backup.", ".restore.",
                    ))
                ):
                    raise OSError("injected rollback operation failure")
                real_replace(source, destination)

            def fail_between_replacements() -> None:
                raise OSError("injected replacement failure")

            with mock.patch.object(ANALYZER.os, "replace", fail_csv_restore):
                with self.assertRaisesRegex(
                    Exception,
                    "rollback failed.*backups retained",
                ):
                    ANALYZER.publish_pair(
                        markdown_stage,
                        csv_stage,
                        markdown_output,
                        csv_output,
                        after_first_replace=fail_between_replacements,
                    )

            self.assertFalse(markdown_output.exists())
            self.assertFalse(csv_output.exists())
            backups = list(fixture.result_dir.glob("*.backup.*"))
            self.assertEqual(len(backups), 2)
            self.assertEqual(
                {path.read_text(encoding="utf-8") for path in backups},
                {"old markdown", "old csv"},
            )
            self.assertEqual(list(fixture.result_dir.glob("*.restore.*")), [])
            self.assertFalse(markdown_stage.exists())
            self.assertFalse(csv_stage.exists())

    def test_publish_pair_surfaces_interrupt_during_restore_and_retains_backups(self) -> None:
        temporary, fixture = self.make_fixture()
        with temporary:
            markdown_output = fixture.result_dir / "dynamic_cell_dsg_analysis.md"
            csv_output = fixture.result_dir / "dynamic_cell_dsg_analysis.csv"
            markdown_stage = fixture.result_dir / "markdown.stage"
            csv_stage = fixture.result_dir / "csv.stage"
            markdown_output.write_text("old markdown", encoding="utf-8")
            csv_output.write_text("old csv", encoding="utf-8")
            markdown_stage.write_text("new markdown", encoding="utf-8")
            csv_stage.write_text("new csv", encoding="utf-8")
            real_replace = ANALYZER.os.replace

            def interrupt_csv_restore(source, destination) -> None:
                source_path = Path(source)
                if destination == csv_output and ".restore." in source_path.name:
                    raise KeyboardInterrupt
                real_replace(source, destination)

            def fail_between_replacements() -> None:
                raise OSError("injected replacement failure")

            raised: BaseException | None = None
            with mock.patch.object(ANALYZER.os, "replace", interrupt_csv_restore):
                try:
                    ANALYZER.publish_pair(
                        markdown_stage,
                        csv_stage,
                        markdown_output,
                        csv_output,
                        after_first_replace=fail_between_replacements,
                    )
                except BaseException as error:
                    raised = error

            self.assertIsInstance(raised, ANALYZER.AnalyzerError)
            self.assertRegex(
                str(raised),
                "rollback failed.*KeyboardInterrupt.*backups retained",
            )
            self.assertFalse(markdown_output.exists())
            self.assertFalse(csv_output.exists())
            backups = list(fixture.result_dir.glob("*.backup.*"))
            self.assertEqual(len(backups), 2)
            self.assertEqual(
                {path.read_text(encoding="utf-8") for path in backups},
                {"old markdown", "old csv"},
            )
            self.assertEqual(list(fixture.result_dir.glob("*.restore.*")), [])
            self.assertFalse(markdown_stage.exists())
            self.assertFalse(csv_stage.exists())

    def test_aggregate_classifies_candidate_multiplier_thresholds(self) -> None:
        temporary, fixture = self.make_fixture()
        with temporary:
            analyses = self.aggregate_fixture(fixture)
            self.assertEqual(
                [
                    ANALYZER.candidate_warning_level(analysis.max_candidate_multiplier)
                    for analysis in analyses
                ],
                ["none", "warning", "severe"],
            )
            self.assertEqual(
                [analysis.max_candidate_multiplier for analysis in analyses],
                [Decimal("1"), Decimal("2"), Decimal("4")],
            )

    def test_candidate_warning_level_uses_exact_decimal_boundaries(self) -> None:
        for multiplier, expected in (
            (Decimal("1"), "none"),
            (Decimal("1.5"), "none"),
            (Decimal("1.5001"), "warning"),
            (Decimal("2"), "warning"),
            (Decimal("3"), "warning"),
            (Decimal("3.0001"), "severe"),
            (Decimal("4"), "severe"),
        ):
            with self.subTest(multiplier=multiplier):
                self.assertEqual(ANALYZER.candidate_warning_level(multiplier), expected)

    def test_candidate_count_just_above_three_over_pool_two_is_warning(self) -> None:
        temporary, fixture = self.make_fixture()
        with temporary:
            fixture.config.write_text(
                fixture.config.read_text(encoding="utf-8").replace(
                    "candidate_pool_size=16", "candidate_pool_size=2"
                ),
                encoding="utf-8",
            )
            for path in (fixture.long_csv, fixture.summary_csv):
                columns, rows = fixture.read_csv(path)
                for row in rows:
                    row["candidate_pool_size"] = "2"
                fixture.write_csv(path, columns, rows)
            fixture.rewrite_csv(
                fixture.long_csv,
                lambda rows: rows.__setitem__(
                    slice(0, len(RATIOS)),
                    [
                        {
                            **row,
                            "avg_candidate_count":
                                "3.00000000000000000000000000001",
                        }
                        for row in rows[:len(RATIOS)]
                    ],
                ),
            )

            analysis = self.aggregate_fixture(fixture)[0]
            self.assertEqual(
                ANALYZER._analysis_csv_row(analysis)["candidate_warning_level"],
                "warning",
            )

    def test_aggregate_row_is_immutable(self) -> None:
        temporary, fixture = self.make_fixture()
        with temporary:
            analysis = self.aggregate_fixture(fixture)[0]
            with self.assertRaises(TypeError):
                analysis.row["dataset"] = "changed"
            self.assertEqual(analysis.row["dataset"], "toy")

    def test_aggregate_uses_all_seven_ratios(self) -> None:
        temporary, fixture = self.make_fixture()
        with temporary:
            def mutate(rows: list[dict[str, str]]) -> None:
                for index in range(len(RATIOS)):
                    value = Decimal(index + 1)
                    rows[index] = {
                        **rows[index],
                        "query_recall": str(value / Decimal(10)),
                        "query_qps": str(value * Decimal(10)),
                        "query_latency_ms": str(value),
                        "avg_candidate_count": str(value * Decimal(16)),
                        "incomplete_query_count": str(index),
                    }

            fixture.rewrite_csv(fixture.long_csv, mutate)
            summary_columns, summary_rows = fixture.read_csv(fixture.summary_csv)
            del summary_columns
            for index, percent in enumerate((1, 2, 4, 8, 16, 32, 64)):
                summary_rows[0].update({
                    f"query_recall_{percent}pct": str(Decimal(index + 1) / Decimal(10)),
                    f"query_qps_{percent}pct": str(Decimal(index + 1) * Decimal(10)),
                    f"query_latency_ms_{percent}pct": str(Decimal(index + 1)),
                    f"incomplete_query_count_{percent}pct": str(index),
                })
            summary_rows[0]["incomplete_query_count_total"] = str(sum(range(len(RATIOS))))
            fixture.write_csv(fixture.summary_csv, SUMMARY_COLUMNS, summary_rows)

            analysis = self.aggregate_fixture(fixture)[0]
            self.assertEqual(analysis.mean_recall, Decimal("0.4"))
            self.assertEqual(analysis.mean_query_qps, Decimal("40"))
            self.assertEqual(analysis.mean_query_latency_ms, Decimal("4"))
            self.assertEqual(analysis.mean_avg_candidate_count, Decimal("64"))
            self.assertEqual(analysis.max_candidate_multiplier, Decimal("7"))
            self.assertEqual(analysis.incomplete_by_ratio, {
                Decimal(ratio): index for index, ratio in enumerate(RATIOS)
            })
            self.assertEqual(analysis.total_incomplete_query_count, 21)

    def test_query_means_preserve_valid_high_precision_values(self) -> None:
        temporary, fixture = self.make_fixture()
        with temporary:
            recall = "0.50000000000000000000000000001"
            qps = "10000000000000000000000000001"

            def mutate(rows: list[dict[str, str]]) -> None:
                for index in range(len(RATIOS)):
                    rows[index] = {
                        **rows[index],
                        "query_recall": recall,
                        "query_qps": qps,
                    }

            fixture.rewrite_csv(fixture.long_csv, mutate)
            analysis = self.aggregate_fixture(fixture)[0]
            self.assertEqual(analysis.mean_recall, Decimal(recall))
            self.assertEqual(analysis.mean_query_qps, Decimal(qps))

    def test_insert_qps_group_mean_preserves_valid_high_precision_values(self) -> None:
        temporary, fixture = self.make_fixture()
        with temporary:
            insert_qps = "10000000000000000000000000001"
            for path in (fixture.long_csv, fixture.summary_csv):
                columns, rows = fixture.read_csv(path)
                for row in rows:
                    row["insert_qps"] = insert_qps
                fixture.write_csv(path, columns, rows)

            analyses = self.aggregate_fixture(fixture)
            means = ANALYZER._ordered_group_means(
                analyses, lambda analysis: analysis.key[1]
            )
            self.assertEqual(
                means,
                [(Decimal("0.5"), 3, Decimal(insert_qps))],
            )

    def test_aggregate_classifies_low_ratio_incomplete_concentration(self) -> None:
        for counts, expected in (
            ((1, 1, 0, 0, 2, 0, 0), True),
            ((1, 0, 0, 0, 2, 0, 0), False),
            ((0, 0, 0, 0, 0, 0, 0), False),
        ):
            with self.subTest(counts=counts):
                temporary, fixture = self.make_fixture()
                with temporary:
                    analysis = self.aggregate_with_incomplete_counts(fixture, counts)
                    self.assertEqual(analysis.low_ratio_incomplete_concentrated, expected)

    def test_balanced_selection_excludes_severe_when_non_severe_exists(self) -> None:
        temporary, fixture = self.make_fixture()
        with temporary:
            def mutate(rows: list[dict[str, str]]) -> None:
                for index in range(2 * len(RATIOS)):
                    rows[index] = {**rows[index], "incomplete_query_count": "1"}

            fixture.rewrite_csv(fixture.long_csv, mutate)
            summary_columns, summary_rows = fixture.read_csv(fixture.summary_csv)
            del summary_columns
            for row in summary_rows[:2]:
                for percent in (1, 2, 4, 8, 16, 32, 64):
                    row[f"incomplete_query_count_{percent}pct"] = "1"
                row["incomplete_query_count_total"] = "7"
            fixture.write_csv(fixture.summary_csv, SUMMARY_COLUMNS, summary_rows)

            analyses = self.aggregate_fixture(fixture)
            selected, all_severe = ANALYZER.select_balanced_configuration(analyses)
            self.assertFalse(all_severe)
            self.assertEqual(selected.key, (2, Decimal("0.5")))
            self.assertEqual(
                ANALYZER.balanced_selection_key(selected),
                (
                    7,
                    Decimal("1"),
                    Decimal("-0.9"),
                    Decimal("-100"),
                    0,
                ),
            )

    def test_balanced_selection_uses_best_effort_when_everything_is_severe(self) -> None:
        temporary, fixture = self.make_fixture()
        with temporary:
            def mutate(rows: list[dict[str, str]]) -> None:
                for index, row in enumerate(rows):
                    multiplier = Decimal(4 + index // len(RATIOS))
                    rows[index] = {**row, "avg_candidate_count": str(multiplier * Decimal(16))}

            fixture.rewrite_csv(fixture.long_csv, mutate)
            analyses = self.aggregate_fixture(fixture)
            selected, all_severe = ANALYZER.select_balanced_configuration(analyses)
            self.assertTrue(all_severe)
            self.assertEqual(selected.key, (2, Decimal("0.5")))

    def test_balanced_selection_compares_high_precision_candidate_ratios_exactly(self) -> None:
        temporary, fixture = self.make_fixture()
        with temporary:
            fixture.config.write_text(
                fixture.config.read_text(encoding="utf-8").replace(
                    "candidate_pool_size=16", "candidate_pool_size=2"
                ),
                encoding="utf-8",
            )
            for path in (fixture.long_csv, fixture.summary_csv):
                columns, rows = fixture.read_csv(path)
                for row in rows:
                    row["candidate_pool_size"] = "2"
                fixture.write_csv(path, columns, rows)

            def mutate(rows: list[dict[str, str]]) -> None:
                for index in range(len(RATIOS)):
                    rows[index] = {
                        **rows[index],
                        "avg_candidate_count":
                            "3.00000000000000000000000000002",
                    }
                    second = index + len(RATIOS)
                    rows[second] = {
                        **rows[second],
                        "avg_candidate_count":
                            "3.00000000000000000000000000001",
                    }

            fixture.rewrite_csv(fixture.long_csv, mutate)
            selected, all_severe = ANALYZER.select_balanced_configuration(
                self.aggregate_fixture(fixture)
            )
            self.assertFalse(all_severe)
            self.assertEqual(selected.key, (4, Decimal("0.5")))

    def test_balanced_selection_compares_high_precision_recall_sums_exactly(self) -> None:
        temporary, fixture = self.make_fixture()
        with temporary:
            lower_recall = "0.90000000000000000000000000001"
            higher_recall = "0.90000000000000000000000000002"

            def mutate(rows: list[dict[str, str]]) -> None:
                for index in range(len(RATIOS)):
                    rows[index] = {
                        **rows[index],
                        "query_recall": lower_recall,
                    }
                    second = index + len(RATIOS)
                    rows[second] = {
                        **rows[second],
                        "query_recall": higher_recall,
                        "avg_candidate_count": "16",
                    }

            fixture.rewrite_csv(fixture.long_csv, mutate)
            selected, all_severe = ANALYZER.select_balanced_configuration(
                self.aggregate_fixture(fixture)
            )
            self.assertFalse(all_severe)
            self.assertEqual(selected.key, (4, Decimal("0.5")))

    def test_missing_long_csv_is_fatal(self) -> None:
        self.assert_missing_input("dynamic_cell_dsg.csv")

    def test_missing_summary_csv_is_fatal(self) -> None:
        self.assert_missing_input("dynamic_cell_dsg_summary.csv")

    def test_missing_run_config_is_fatal(self) -> None:
        self.assert_missing_input("run_config.txt")

    def test_malformed_run_config_record_is_fatal(self) -> None:
        temporary, fixture = self.make_fixture()
        with temporary:
            fixture.config.write_text(
                fixture.config.read_text(encoding="utf-8") + "not-a-record\n",
                encoding="utf-8",
            )
            self.assert_failure(fixture, "malformed run config")

    def test_duplicate_run_config_record_is_fatal(self) -> None:
        temporary, fixture = self.make_fixture()
        with temporary:
            fixture.config.write_text(
                fixture.config.read_text(encoding="utf-8") + "seed=2025\n",
                encoding="utf-8",
            )
            self.assert_failure(fixture, "duplicate config key")

    def test_nonintegral_high_precision_initial_ratio_is_fatal(self) -> None:
        temporary, fixture = self.make_fixture()
        with temporary:
            fixture.config.write_text(
                fixture.config.read_text(encoding="utf-8").replace(
                    "initial_ratios=0.5",
                    "initial_ratios=0.50000000000000000000000000001",
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(
                ANALYZER.AnalyzerError, "initial_ratio must be an integral percentage"
            ):
                ANALYZER.load_run_config(fixture.config)

    def test_long_summary_configuration_set_mismatch_is_fatal(self) -> None:
        temporary, fixture = self.make_fixture()
        with temporary:
            fixture.rewrite_csv(
                fixture.summary_csv,
                lambda rows: rows.__setitem__(0, {**rows[0], "segments_per_attr": "16"}),
            )
            self.assert_failure(fixture, "configuration set")

    def test_missing_canonical_ratio_is_fatal(self) -> None:
        temporary, fixture = self.make_fixture()
        with temporary:
            fixture.rewrite_csv(fixture.long_csv, lambda rows: rows.pop(6))
            self.assert_failure(fixture, "missing range ratio")

    def test_duplicate_canonical_ratio_is_fatal(self) -> None:
        temporary, fixture = self.make_fixture()
        with temporary:
            fixture.rewrite_csv(
                fixture.long_csv,
                lambda rows: rows.__setitem__(6, {**rows[6], "range_ratio": "0.32"}),
            )
            self.assert_failure(fixture, "duplicate range ratio")

    def test_extra_ratio_is_fatal(self) -> None:
        temporary, fixture = self.make_fixture()
        with temporary:
            fixture.rewrite_csv(
                fixture.long_csv,
                lambda rows: rows.__setitem__(6, {**rows[6], "range_ratio": "0.5"}),
            )
            self.assert_failure(fixture, "invalid range ratio")

    def test_malformed_decimal_is_fatal(self) -> None:
        temporary, fixture = self.make_fixture()
        with temporary:
            fixture.rewrite_csv(
                fixture.long_csv,
                lambda rows: rows.__setitem__(0, {**rows[0], "query_qps": "not-a-decimal"}),
            )
            self.assert_failure(fixture, "query_qps")

    def test_nonfinite_decimal_is_fatal(self) -> None:
        temporary, fixture = self.make_fixture()
        with temporary:
            fixture.rewrite_csv(
                fixture.long_csv,
                lambda rows: rows.__setitem__(0, {**rows[0], "query_qps": "NaN"}),
            )
            self.assert_failure(fixture, "finite")

    def test_recall_below_zero_is_fatal(self) -> None:
        temporary, fixture = self.make_fixture()
        with temporary:
            fixture.rewrite_csv(
                fixture.long_csv,
                lambda rows: rows.__setitem__(0, {**rows[0], "query_recall": "-0.1"}),
            )
            self.assert_failure(fixture, "query_recall")

    def test_recall_above_one_is_fatal(self) -> None:
        temporary, fixture = self.make_fixture()
        with temporary:
            fixture.rewrite_csv(
                fixture.long_csv,
                lambda rows: rows.__setitem__(0, {**rows[0], "query_recall": "1.1"}),
            )
            self.assert_failure(fixture, "query_recall")

    def test_negative_count_time_qps_and_average_are_fatal(self) -> None:
        for field, value in (
            ("inserted_count", "-1"), ("build_time_ms", "-1"),
            ("query_qps", "-1"), ("avg_candidate_count", "-1"),
        ):
            with self.subTest(field=field):
                temporary, fixture = self.make_fixture()
                with temporary:
                    fixture.rewrite_csv(
                        fixture.long_csv,
                        lambda rows: rows.__setitem__(0, {**rows[0], field: value}),
                    )
                    self.assert_failure(fixture, field)

    def test_zero_candidate_pool_is_fatal(self) -> None:
        temporary, fixture = self.make_fixture()
        with temporary:
            fixture.config.write_text(
                fixture.config.read_text(encoding="utf-8").replace(
                    "candidate_pool_size=16", "candidate_pool_size=0"
                ),
                encoding="utf-8",
            )
            self.assert_failure(fixture, "candidate_pool_size")

    def test_repeated_long_base_field_conflict_is_fatal(self) -> None:
        temporary, fixture = self.make_fixture()
        with temporary:
            fixture.rewrite_csv(
                fixture.long_csv,
                lambda rows: rows.__setitem__(1, {**rows[1], "build_time_ms": "13"}),
            )
            self.assert_failure(fixture, "build_time_ms")

    def test_long_summary_base_field_conflict_is_fatal(self) -> None:
        temporary, fixture = self.make_fixture()
        with temporary:
            fixture.rewrite_csv(
                fixture.summary_csv,
                lambda rows: rows.__setitem__(0, {**rows[0], "insert_qps": "11"}),
            )
            self.assert_failure(fixture, "insert_qps")


if __name__ == "__main__":
    ARGS = parse_args()
    ANALYZER = load_analyzer(ARGS.analyzer)
    unittest.main(argv=[sys.argv[0]])
