#!/usr/bin/env python3

import argparse
import csv
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


RATIO_PCTS = (1, 2, 4, 8, 16, 32, 64)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--collector", required=True, type=Path)
    return parser.parse_args()


ARGS: argparse.Namespace


class CollectorFixture:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.logs = root / "logs"
        self.logs.mkdir(parents=True)
        self.config = root / "run_config.txt"
        self.long_csv = root / "static_all_methods.csv"
        self.summary_csv = root / "static_all_methods_summary.csv"
        self.write_config()
        self.write_logs()

    def write_config(self, **overrides: str) -> None:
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
            "dataset": "toy",
            "n": "64",
            "attr_dim": "3",
            "seed": "2025",
            "query_num": "8",
            "query_k": "3",
            "search_ef": "32",
            "candidate_pool_size": "16",
            "segments_list": "2 4",
            "min_cell_size": "8",
            "dsg_k": "8",
            "dsg_ef_construction": "32",
            "dsg_ef_max": "64",
            "dsg_alpha": "1.2",
            "hnsw_m": "8",
            "hnsw_ef_construction": "32",
            "winfilter_min_node_size": "8",
            "force_rebuild": "0",
            "force_regenerate_workload": "0",
            "started_utc": "2026-07-15T00:00:00Z",
        }
        values.update(overrides)
        self.config.write_text(
            "".join(f"{key}={value}\n" for key, value in values.items()),
            encoding="utf-8",
        )

    @staticmethod
    def _query_lines(kind: str, segment: int | None = None) -> str:
        lines: list[str] = []
        for ratio in RATIO_PCTS:
            recall = 1.0 if kind.startswith("prefilter") else 0.8 + ratio / 1000.0
            latency = 0.1 + ratio / 100.0
            qps = 1000.0 / latency
            if kind == "prefilter_scan":
                line = (
                    f"[MA-Prefilter][Range ratio {ratio:.4f}%] "
                    f"Recall={recall:.4f} Latency={latency:.6f} ms "
                    f"QPS={qps:.2f} AvgEligible={ratio + 3:.4f} "
                    "IncompleteQueryCount=0"
                )
            elif kind == "prefilter_indexed":
                line = (
                    f"[MA-Prefilter-Indexed][Range ratio {ratio:.4f}%] "
                    f"Recall={recall:.4f} Latency={latency:.6f} ms "
                    f"QPS={qps:.2f} AvgPrimaryCandidateCount={ratio + 5:.4f} "
                    f"AvgFinalCandidateCount={ratio + 3:.4f} "
                    "IncompleteQueryCount=0"
                )
            elif kind in ("hnsw", "primary"):
                prefix = "MA-Postfilter-HNSW" if kind == "hnsw" else "Primary-DSG"
                line = (
                    f"[{prefix}][search_ef 32][candidate_pool 16]"
                    f"[Range ratio {ratio:.4f}%] Recall={recall:.4f} "
                    f"Latency={latency:.6f} ms QPS={qps:.2f} "
                    "IndexSizeBytes=4096 IncompleteQueryCount=1 "
                    "AvgReturnedAfterFilter=2.5000"
                )
            elif kind == "winfilter":
                line = (
                    "[MA-WinFilter-style][search_ef 32][candidate_pool 16]"
                    f"[Range ratio {ratio:.4f}%] Recall={recall:.4f} "
                    f"Latency={latency:.6f} ms QPS={qps:.2f} "
                    "IndexSizeBytes=8192 AvgTouchedNodes=2.0000 "
                    "AvgCandidateCount=15.0000 "
                    "AvgReturnedAfterFilter=2.7500 IncompleteQueryCount=1"
                )
            elif kind == "cell":
                assert segment is not None
                line = (
                    f"[Cell-DSG][segments {segment}][search_ef 32]"
                    "[candidate_pool 16]"
                    f"[Range ratio {ratio:.4f}%] Recall={recall:.4f} "
                    f"Latency={latency:.6f} ms QPS={qps:.2f} "
                    f"IndexSizeBytes={10000 + segment} "
                    "AvgTouchedCells=2.0000 AvgCandidateCount=14.0000 "
                    "AvgReturnedAfterFilter=2.2500 IncompleteQueryCount=1"
                )
            else:
                raise AssertionError(kind)
            lines.append(line)
        return "\n".join(lines) + "\n"

    def write_logs(self) -> None:
        (self.logs / "prefilter_scan.log").write_text(
            self._query_lines("prefilter_scan"), encoding="utf-8"
        )
        (self.logs / "prefilter_indexed.log").write_text(
            self._query_lines("prefilter_indexed"), encoding="utf-8"
        )
        (self.logs / "hnsw_query.log").write_text(
            self._query_lines("hnsw"), encoding="utf-8"
        )
        (self.logs / "primary_dsg_query.log").write_text(
            self._query_lines("primary"), encoding="utf-8"
        )
        (self.logs / "winfilter_query.log").write_text(
            self._query_lines("winfilter"), encoding="utf-8"
        )
        for segment in (2, 4):
            (self.logs / f"cell_dsg_s{segment}_query.log").write_text(
                self._query_lines("cell", segment), encoding="utf-8"
            )

        (self.logs / "hnsw_build.log").write_text(
            "[MA-Postfilter-HNSW][build] BuildTimeMs=12.5 "
            "IndexSizeBytes=4096 PointCount=64 Dimension=4 M=8 "
            "EfConstruction=32 Seed=2025\n",
            encoding="utf-8",
        )
        (self.logs / "primary_dsg_build.log").write_text(
            "[DSG][static] Build finished in 0.025 seconds\n",
            encoding="utf-8",
        )
        (self.logs / "winfilter_build.log").write_text(
            "[MA-WinFilter-style][build] BuildTimeMs=21.5 "
            "IndexSizeBytes=8192 PointCount=64 Dimension=4 AttrDim=3 "
            "MinNodeSize=8 HnswNodeCount=3 LogicalNodeCount=127 "
            "M=8 EfConstruction=32 Seed=2025\n",
            encoding="utf-8",
        )
        for segment in (2, 4):
            (self.logs / f"cell_dsg_s{segment}_build.log").write_text(
                f"[Cell-DSG][build] BuildTimeMs={30 + segment}.5 "
                f"IndexSizeBytes={10000 + segment} TotalCells={segment ** 2} "
                f"NonEmptyCells={segment ** 2} DsgCells=2 BruteCells=2 "
                "AvgCellSize=16.0 MinCellSize=4 MaxCellSize=20 "
                f"SegmentsPerAttr={segment} AttrDim=3\n",
                encoding="utf-8",
            )

    def run(self) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [
                sys.executable,
                str(ARGS.collector),
                "--config",
                str(self.config),
                "--log-dir",
                str(self.logs),
                "--long-csv",
                str(self.long_csv),
                "--summary-csv",
                str(self.summary_csv),
            ],
            capture_output=True,
            text=True,
            check=False,
        )


class StaticResultsCollectorTest(unittest.TestCase):
    def make_fixture(self) -> tuple[tempfile.TemporaryDirectory[str], CollectorFixture]:
        temporary = tempfile.TemporaryDirectory()
        fixture = CollectorFixture(Path(temporary.name))
        return temporary, fixture

    def assert_failure(self, fixture: CollectorFixture, needle: str) -> None:
        result = fixture.run()
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn(needle.lower(), (result.stdout + result.stderr).lower())
        self.assertFalse(fixture.long_csv.exists())
        self.assertFalse(fixture.summary_csv.exists())

    def test_valid_logs_generate_long_and_wide_csv(self) -> None:
        temporary, fixture = self.make_fixture()
        with temporary:
            result = fixture.run()
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            with fixture.long_csv.open(newline="", encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 49)
            self.assertEqual(rows[0]["method"], "MA-Prefiltering-Scan")
            self.assertEqual(rows[0]["range_ratio"], "0.01")
            self.assertEqual(rows[0]["candidate_pool_size"], "")
            self.assertEqual(rows[0]["search_ef"], "")
            self.assertEqual(rows[0]["avg_candidate_count"], "4.0000")
            primary = next(
                row
                for row in rows
                if row["method"] == "Primary-DSG + Secondary Filtering"
                and row["range_ratio"] == "0.01"
            )
            self.assertEqual(primary["build_time_ms"], "25")
            with fixture.summary_csv.open(newline="", encoding="utf-8") as stream:
                summary = list(csv.DictReader(stream))
            self.assertEqual(len(summary), 7)
            cell_two = next(
                row
                for row in summary
                if row["method"] == "Cell-DSG"
                and row["segments_per_attr"] == "2"
            )
            self.assertEqual(cell_two["incomplete_query_count_total"], "7")
            self.assertIn("recall_64pct", cell_two)
            self.assertNotIn("recall_mean", cell_two)

    def test_missing_ratio_is_fatal(self) -> None:
        temporary, fixture = self.make_fixture()
        with temporary:
            path = fixture.logs / "hnsw_query.log"
            lines = path.read_text(encoding="utf-8").splitlines()
            path.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")
            self.assert_failure(fixture, "missing ratio")

    def test_missing_method_log_is_fatal(self) -> None:
        temporary, fixture = self.make_fixture()
        with temporary:
            (fixture.logs / "prefilter_indexed.log").unlink()
            self.assert_failure(fixture, "missing query log")

    def test_unexpected_cell_segment_log_is_fatal(self) -> None:
        temporary, fixture = self.make_fixture()
        with temporary:
            (fixture.logs / "cell_dsg_s8_query.log").write_text(
                fixture._query_lines("cell", 8), encoding="utf-8"
            )
            self.assert_failure(fixture, "unexpected cell-dsg")

    def test_duplicate_ratio_is_fatal(self) -> None:
        temporary, fixture = self.make_fixture()
        with temporary:
            path = fixture.logs / "primary_dsg_query.log"
            first = path.read_text(encoding="utf-8").splitlines()[0]
            with path.open("a", encoding="utf-8") as stream:
                stream.write(first + "\n")
            self.assert_failure(fixture, "duplicate")

    def test_malformed_numeric_value_is_fatal(self) -> None:
        temporary, fixture = self.make_fixture()
        with temporary:
            path = fixture.logs / "winfilter_query.log"
            path.write_text(
                path.read_text(encoding="utf-8").replace(
                    "Recall=0.8010", "Recall=nan", 1
                ),
                encoding="utf-8",
            )
            self.assert_failure(fixture, "numeric")

    def test_search_setting_mismatch_is_fatal(self) -> None:
        temporary, fixture = self.make_fixture()
        with temporary:
            path = fixture.logs / "hnsw_query.log"
            path.write_text(
                path.read_text(encoding="utf-8").replace("search_ef 32", "search_ef 31"),
                encoding="utf-8",
            )
            self.assert_failure(fixture, "search_ef")

    def test_wrong_cell_segment_is_fatal(self) -> None:
        temporary, fixture = self.make_fixture()
        with temporary:
            path = fixture.logs / "cell_dsg_s2_query.log"
            path.write_text(
                path.read_text(encoding="utf-8").replace("segments 2", "segments 3"),
                encoding="utf-8",
            )
            self.assert_failure(fixture, "segment")

    def test_failure_does_not_replace_existing_csv_pair(self) -> None:
        temporary, fixture = self.make_fixture()
        with temporary:
            fixture.long_csv.write_text("old-long\n", encoding="utf-8")
            fixture.summary_csv.write_text("old-summary\n", encoding="utf-8")
            path = fixture.logs / "prefilter_scan.log"
            path.write_text("broken\n", encoding="utf-8")
            result = fixture.run()
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(fixture.long_csv.read_text(encoding="utf-8"), "old-long\n")
            self.assertEqual(
                fixture.summary_csv.read_text(encoding="utf-8"), "old-summary\n"
            )

    def test_missing_reused_build_time_stays_blank(self) -> None:
        temporary, fixture = self.make_fixture()
        with temporary:
            (fixture.logs / "hnsw_build.log").write_text(
                "[runner][reuse] artifact=hnsw\n", encoding="utf-8"
            )
            result = fixture.run()
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            with fixture.long_csv.open(newline="", encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))
            hnsw = next(
                row
                for row in rows
                if row["method"] == "MA-PostFiltering-HNSW"
                and row["range_ratio"] == "0.01"
            )
            self.assertEqual(hnsw["build_time_ms"], "")
            self.assertEqual(hnsw["index_size_bytes"], "4096")


if __name__ == "__main__":
    ARGS = parse_args()
    unittest.main(argv=[sys.argv[0]])
