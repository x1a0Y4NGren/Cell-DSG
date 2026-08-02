#!/usr/bin/env python3

import argparse
import csv
import importlib.util
import pathlib
import subprocess
import sys
import tempfile
import unittest


METHODS = (
    ("Dynamic-Exact-Scan", "na", "exact", "membership"),
    ("Dynamic-Prefiltering-Indexed", "na", "prefilter", "incremental"),
    ("Dynamic-HNSW-PostFiltering", "na", "hnsw", "incremental"),
    ("Dynamic-Primary-DSG", "na", "primary", "incremental"),
    ("Rebuild-WinFilter-style", "na", "winfilter", "batch_rebuild"),
    ("Dynamic-Cell-DSG", "2", "cell_s2", "incremental"),
    ("Dynamic-Cell-DSG", "4", "cell_s4", "incremental"),
    ("Dynamic-Cell-DSG", "8", "cell_s8", "incremental"),
)
RATIOS = ("0.25", "0.5", "0.75")
PCTS = (1, 2, 4, 8, 16, 32, 64)
INITIAL_SHA = "a" * 64
REMAINING_SHA = "b" * 64


class DynamicAllMethodsCollectorTest(unittest.TestCase):
    collector: pathlib.Path

    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory(); self.root = pathlib.Path(self.temp.name)
        self.logs = self.root / "logs"; self.logs.mkdir(); self.config = self.root / "run_config.txt"
        self.long_csv = self.root / "long.csv"; self.wide_csv = self.root / "wide.csv"
        configurations = " ".join(f"{method}|{segment}|{ratio}|{key}_r{ratio.replace('.', '')}"
                                  for ratio in RATIOS for method, segment, key, _ in METHODS)
        self.config.write_text(
            "dataset=toy3\nN=64\nattr_dim=3\nseed=2025\nquery_num=8\nquery_k=3\n"
            "search_ef=32\ncandidate_pool_size=16\nmin_cell_size=8\ninitial_ratios=" + " ".join(RATIOS) +
            "\nsegments_list=2 4 8\nmethods=" + " ".join(dict.fromkeys(item[0] for item in METHODS)) +
            "\nconfigurations=" + configurations + "\n" + "".join(
                f"split_r{int(float(ratio)*100):03d}_ratio={ratio}\n"
                f"split_r{int(float(ratio)*100):03d}_initial_path=/splits/r{int(float(ratio)*100):03d}_initial.bin\n"
                f"split_r{int(float(ratio)*100):03d}_remaining_path=/splits/r{int(float(ratio)*100):03d}_remaining.bin\n"
                f"split_r{int(float(ratio)*100):03d}_initial_sha256={INITIAL_SHA}\n"
                f"split_r{int(float(ratio)*100):03d}_remaining_sha256={REMAINING_SHA}\n"
                f"split_r{int(float(ratio)*100):03d}_initial_count={int(float(ratio)*64)}\n"
                f"split_r{int(float(ratio)*100):03d}_remaining_count={64-int(float(ratio)*64)}\n"
                f"split_r{int(float(ratio)*100):03d}_initial_size_bytes=32\n"
                f"split_r{int(float(ratio)*100):03d}_remaining_size_bytes=32\n"
                for ratio in RATIOS), encoding="utf-8")
        for method, segment, key, mode in METHODS:
            for ratio in RATIOS: self.write_logs(method, segment, f"{key}_r{ratio.replace('.', '')}", mode, ratio)

    def tearDown(self) -> None: self.temp.cleanup()

    def header(self, method, segment, ratio, mode):
        approximate = method != "Dynamic-Exact-Scan"
        return (f"[runner][config] method={method} segments_per_attr={segment} initial_ratio={ratio} update_mode={mode} "
                f"search_ef={'32' if approximate else 'na'} candidate_pool_size={'16' if approximate else 'na'} "
                f"query_k=3 min_cell_size={'8' if method == 'Dynamic-Cell-DSG' else 'na'} seed=2025 "
                f"initial_sha256={INITIAL_SHA} remaining_sha256={REMAINING_SHA}")

    def write_logs(self, method, segment, key, mode, ratio):
        header = self.header(method, segment, ratio, mode)
        prefix, size_field, extra = "", "", ""
        if method == "Dynamic-Exact-Scan":
            build = "[DynamicExactScan][BuildContext] InitialSize=32 RemainingSize=32"; update = "[DynamicExactScan][Insert] InsertTimeMs=0.1 InsertQPS=320000 InsertedCount=32 UpdateTimeMs=0.1 UpdateQPS=320000 UpdatedCount=32"; prefix = "DynamicExactScan"
        elif method == "Dynamic-Prefiltering-Indexed":
            build = "[DynamicPrefilterIndexed][Build] BuildTimeMs=0.5 PartialIndexSizeBytes=900 InitialSize=32 RemainingSize=32"; update = "[DynamicPrefilterIndexed][Insert] InsertTimeMs=0.5 InsertQPS=64000 InsertedCount=32 UpdateTimeMs=0.5 UpdateQPS=64000 UpdatedCount=32"; prefix = "DynamicPrefilterIndexed"; size_field = " PartialIndexSizeBytes=900"
        elif method == "Dynamic-HNSW-PostFiltering":
            build = "[DynamicHNSW][Build] BuildTimeMs=1.1 PartialIndexSizeBytes=1000 InitialSize=32 RemainingSize=32 Capacity=64"; update = "[DynamicHNSW][Insert] InsertTimeMs=0.2 InsertQPS=160000 InsertedCount=32 UpdateTimeMs=0.2 UpdateQPS=160000 UpdatedCount=32"; prefix = "DynamicHNSW"; size_field = " PartialIndexSizeBytes=1000"
        elif method == "Dynamic-Primary-DSG":
            build = "[DynamicPrimaryDSG][Build] BuildTimeMs=1.2 PartialIndexSizeBytes=1100 InitialSize=32 RemainingSize=32"; update = "[DynamicPrimaryDSG][Insert] InsertTimeMs=0.25 InsertQPS=128000 InsertedCount=32 UpdateTimeMs=0.25 UpdateQPS=128000 UpdatedCount=32"; prefix = "DynamicPrimaryDSG"; size_field = " PartialIndexSizeBytes=1100"
        elif method == "Rebuild-WinFilter-style":
            build = "[RebuildWinFilterStyle][Build] InitialBuildTimeMs=1.3 PartialIndexSizeBytes=1200 InitialSize=32 RemainingSize=32"; update = "[RebuildWinFilterStyle][Update] RebuildTimeMs=0.8 UpdateQPS=40000 UpdatedCount=32 PartialIndexSizeBytes=1200 IndexSizeBytes=2400"; prefix = "RebuildWinFilterStyle"; size_field = " PartialIndexSizeBytes=1200 IndexSizeBytes=2400"; extra = " AvgTouchedNodes=2"
        else:
            total_cells = int(segment) ** 2
            build = f"[DynamicCellDSG][Build] BuildTimeMs=1.3 IndexSizeBytes=1200 InitialSize=32 RemainingSize=32 TotalCells={total_cells} NonEmptyCells=4 DsgCells=2 BruteCells=2 AvgCellSize=8 MinCellSize=4 MaxCellSize=12"; update = "[DynamicCellDSG][Insert] InsertTimeMs=0.4 InsertQPS=80000 InsertedCount=32 BruteToDsgTransitionCount=1 UpdateTimeMs=0.4 UpdateQPS=80000 UpdatedCount=32"; prefix = "DynamicCellDSG"; size_field = " IndexSizeBytes=1200"; extra = " AvgTouchedCells=2"
        initial = int(float(ratio) * 64); remaining = 64 - initial
        build = build.replace("InitialSize=32 RemainingSize=32", f"InitialSize={initial} RemainingSize={remaining}")
        if method == "Dynamic-Cell-DSG": build = build.replace("AvgCellSize=8", f"AvgCellSize={initial / 4:g}")
        update = update.replace("InsertedCount=32", f"InsertedCount={remaining}").replace("UpdatedCount=32", f"UpdatedCount={remaining}")
        time_match = __import__("re").search(r"(?:UpdateTimeMs|RebuildTimeMs)=([0-9.]+)", update)
        if time_match:
            qps = remaining * 1000 / float(time_match.group(1))
            update = __import__("re").sub(r"(InsertQPS|UpdateQPS)=[0-9.]+", lambda match: f"{match.group(1)}={qps:g}", update)
        queries = [f"[{prefix}][Query] RangeRatio={pct}.0000 QueryRecall=1.0000 QueryQPS=1000 QueryLatencyMs=1{size_field}{extra} AvgCandidateCount=16 AvgReturnedAfterFilter=3 IncompleteQueryCount=0" for pct in PCTS]
        (self.logs / f"{key}_build.log").write_text(header + "\n" + build + "\n", encoding="utf-8")
        (self.logs / f"{key}_insert_query.log").write_text(header + "\n" + update + "\n" + "\n".join(queries) + "\n", encoding="utf-8")

    def run_collector(self):
        return subprocess.run(["python3", str(self.collector), "--config", str(self.config), "--log-dir", str(self.logs), "--long-csv", str(self.long_csv), "--summary-csv", str(self.wide_csv)], text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)

    def test_valid_phase52_grid_writes_unified_csvs(self):
        result = self.run_collector(); self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        with self.long_csv.open(newline="", encoding="utf-8") as stream: rows = list(csv.DictReader(stream))
        with self.wide_csv.open(newline="", encoding="utf-8") as stream: summary = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 168); self.assertEqual(len(summary), 24)
        self.assertEqual({row["update_mode"] for row in rows}, {"membership", "incremental", "batch_rebuild"})
        for method, _, _, _ in METHODS:
            self.assertEqual({row["index_size_bytes"] for row in rows if row["method"] == method}, {"2400"} if method == "Rebuild-WinFilter-style" else {""})
            self.assertEqual({row["index_size_bytes"] for row in summary if row["method"] == method}, {"2400"} if method == "Rebuild-WinFilter-style" else {""})
        rebuild = next(row for row in rows if row["method"] == "Rebuild-WinFilter-style")
        self.assertEqual(rebuild["insert_time_ms"], ""); self.assertEqual(rebuild["update_time_ms"], "0.8"); self.assertEqual(rebuild["index_size_bytes"], "2400")
        self.assertEqual({row["brute_to_dsg_transition_count"] for row in rows if row["method"] == "Dynamic-Cell-DSG"}, {"1"})

    def test_split_paths_may_contain_equals_and_shell_metacharacters(self):
        text = self.config.read_text(encoding="utf-8")
        text = text.replace("/splits/", "/splits/a=b # [ &/")
        self.config.write_text(text, encoding="utf-8")
        result = self.run_collector()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_initial_count_keeps_approved_double_conversion_semantics(self):
        spec = importlib.util.spec_from_file_location("collector_count", self.collector)
        module = importlib.util.module_from_spec(spec); assert spec.loader is not None; sys.modules[spec.name] = module; spec.loader.exec_module(module)
        self.assertEqual(module.expected_initial_count(50, module.Decimal("0.58")), 28)

    def test_missing_new_method_is_rejected(self):
        text = self.config.read_text(encoding="utf-8").replace("Dynamic-Prefiltering-Indexed ", "")
        self.config.write_text(text, encoding="utf-8"); result = self.run_collector()
        self.assertNotEqual(result.returncode, 0); self.assertIn("method", result.stderr.lower())

    def test_missing_rebuild_method_is_rejected(self):
        text = self.config.read_text(encoding="utf-8").replace("Rebuild-WinFilter-style ", "")
        self.config.write_text(text, encoding="utf-8"); self.assertNotEqual(self.run_collector().returncode, 0)

    def test_wrong_update_mode_is_rejected(self):
        path = self.logs / "prefilter_r05_build.log"
        path.write_text(path.read_text(encoding="utf-8").replace("update_mode=incremental", "update_mode=membership"), encoding="utf-8")
        self.assertNotEqual(self.run_collector().returncode, 0)

    def test_incremental_update_mismatches_are_rejected(self):
        path = self.logs / "prefilter_r05_insert_query.log"; original = path.read_text(encoding="utf-8")
        for old, new in (("UpdateTimeMs=0.5", "UpdateTimeMs=0.6"), ("UpdateQPS=64000", "UpdateQPS=1"), ("UpdatedCount=32", "UpdatedCount=31")):
            path.write_text(original.replace(old, new, 1), encoding="utf-8")
            self.assertNotEqual(self.run_collector().returncode, 0, old)
            path.write_text(original, encoding="utf-8")

    def test_invalid_initial_ratios_are_rejected(self):
        original = self.config.read_text(encoding="utf-8")
        for ratio in ("0", "-0.1", "1", "1.1"):
            text = original.replace("initial_ratios=0.25 0.5 0.75", f"initial_ratios={ratio} 0.5 0.75")
            self.config.write_text(text, encoding="utf-8")
            self.assertNotEqual(self.run_collector().returncode, 0, ratio)
        self.config.write_text(original, encoding="utf-8")

    def test_invalid_header_initial_ratios_are_rejected(self):
        path = self.logs / "exact_r05_build.log"; original = path.read_text(encoding="utf-8")
        for ratio in ("0", "-0.1", "1", "1.1"):
            path.write_text(original.replace("initial_ratio=0.5", f"initial_ratio={ratio}", 1), encoding="utf-8")
            self.assertNotEqual(self.run_collector().returncode, 0, ratio)
            path.write_text(original, encoding="utf-8")

    def test_legacy_insert_records_and_headers_remain_accepted(self):
        path = self.logs / "prefilter_r05_insert_query.log"; original = path.read_text(encoding="utf-8")
        legacy = original.replace(" UpdateTimeMs=0.5 UpdateQPS=64000 UpdatedCount=32", "")
        legacy = legacy.replace(" update_mode=incremental", "")
        path.write_text(legacy, encoding="utf-8")
        build = self.logs / "prefilter_r05_build.log"; build_original = build.read_text(encoding="utf-8")
        build.write_text(build_original.replace(" update_mode=incremental", ""), encoding="utf-8")
        self.assertEqual(self.run_collector().returncode, 0)

    def test_invalid_update_records_fail_without_overwrite(self):
        path = self.logs / "prefilter_r05_insert_query.log"; original = path.read_text(encoding="utf-8")
        self.long_csv.write_text("old-long", encoding="utf-8"); self.wide_csv.write_text("old-wide", encoding="utf-8")
        for old, new in (("UpdateTimeMs=0.5", "UpdateTimeMs=0"), ("UpdateTimeMs=0.5", "UpdateTimeMs=-1"),
                         ("UpdateTimeMs=0.5", "UpdateTimeMs=NaN"), ("UpdateTimeMs=0.5", "UpdateTimeMs=Inf"),
                         ("UpdateQPS=64000", "UpdateQPS=0"), ("UpdateQPS=64000", "UpdateQPS=-1"),
                         ("UpdateQPS=64000", "UpdateQPS=NaN"), ("UpdateQPS=64000", "UpdateQPS=Inf"),
                         ("UpdateQPS=64000", "UpdateQPS=1"), ("UpdatedCount=32", "UpdatedCount=31")):
            path.write_text(original.replace(old, new, 1), encoding="utf-8")
            result = self.run_collector(); self.assertNotEqual(result.returncode, 0, new)
            self.assertEqual(self.long_csv.read_text(encoding="utf-8"), "old-long"); self.assertEqual(self.wide_csv.read_text(encoding="utf-8"), "old-wide")
            path.write_text(original, encoding="utf-8")

    def test_rebuild_nonempty_insert_fields_and_missing_full_size_fail(self):
        rebuild = self.logs / "winfilter_r05_insert_query.log"; original = rebuild.read_text(encoding="utf-8")
        lines = original.splitlines(); lines[1] += " InsertTimeMs=1"; nonempty_insert = "\n".join(lines) + "\n"
        for mutation in (original.replace(" IndexSizeBytes=2400", "", 1), nonempty_insert):
            rebuild.write_text(mutation, encoding="utf-8"); self.assertNotEqual(self.run_collector().returncode, 0)
            rebuild.write_text(original, encoding="utf-8")

    def test_prefilter_recall_outside_tolerance_fails(self):
        prefilter = self.logs / "prefilter_r05_insert_query.log"; text = prefilter.read_text(encoding="utf-8").replace("QueryRecall=1.0000", "QueryRecall=0.999", 1)
        prefilter.write_text(text, encoding="utf-8"); self.assertNotEqual(self.run_collector().returncode, 0)

    def test_split_sha_mismatch_fails(self):
        path = self.logs / "primary_r05_build.log"; original = path.read_text(encoding="utf-8"); path.write_text(original.replace(INITIAL_SHA, "c" * 64), encoding="utf-8")
        self.assertNotEqual(self.run_collector().returncode, 0)
        path.write_text(original, encoding="utf-8")

    def test_declared_split_identity_is_authoritative_and_schema_is_exact(self):
        original = self.config.read_text(encoding="utf-8")
        # The logs still agree with each other, so the old collector accepts
        # this fabricated declaration instead of binding to run_config.
        self.config.write_text(original.replace(
            "split_r050_initial_sha256=" + INITIAL_SHA,
            "split_r050_initial_sha256=" + "c" * 64), encoding="utf-8")
        self.assertNotEqual(self.run_collector().returncode, 0)
        self.config.write_text(original.replace("split_r050_initial_count=32\n", ""), encoding="utf-8")
        self.assertNotEqual(self.run_collector().returncode, 0)
        self.config.write_text(original + "split_r050_unknown=x\n", encoding="utf-8")
        self.assertNotEqual(self.run_collector().returncode, 0)

    def test_missing_and_duplicate_query_ratios_fail(self):
        path = self.logs / "hnsw_r05_insert_query.log"; original = path.read_text(encoding="utf-8"); lines = original.splitlines()
        path.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")
        self.assertNotEqual(self.run_collector().returncode, 0)
        path.write_text(original + lines[2] + "\n", encoding="utf-8")
        self.assertNotEqual(self.run_collector().returncode, 0)

    def test_missing_and_duplicate_configurations_fail(self):
        original = self.config.read_text(encoding="utf-8"); entry = "Dynamic-Exact-Scan|na|0.25|exact_r025"
        self.config.write_text(original.replace(entry + " ", "", 1), encoding="utf-8")
        self.assertNotEqual(self.run_collector().returncode, 0)
        self.config.write_text(original.replace(entry, entry + " " + entry, 1), encoding="utf-8")
        self.assertNotEqual(self.run_collector().returncode, 0)

    def test_all_size_fields_require_positive_integers(self):
        cases = (
            ("prefilter", "PartialIndexSizeBytes=900", "PartialIndexSizeBytes=bogus"),
            ("hnsw", "PartialIndexSizeBytes=1000", "PartialIndexSizeBytes=-1"),
            ("primary", "PartialIndexSizeBytes=1100", "PartialIndexSizeBytes=1.5"),
            ("winfilter", "IndexSizeBytes=2400", "IndexSizeBytes=NaN"),
            ("cell_s2", "IndexSizeBytes=1200", "IndexSizeBytes=0"),
        )
        for key, old, new in cases:
            build = self.logs / f"{key}_r05_build.log"; query = self.logs / f"{key}_r05_insert_query.log"
            build_original, query_original = build.read_text(encoding="utf-8"), query.read_text(encoding="utf-8")
            build.write_text(build_original.replace(old, new), encoding="utf-8")
            query.write_text(query_original.replace(old, new), encoding="utf-8")
            self.assertNotEqual(self.run_collector().returncode, 0, new)
            build.write_text(build_original, encoding="utf-8"); query.write_text(query_original, encoding="utf-8")

    def test_touched_and_candidate_fields_require_finite_nonnegative_decimals(self):
        cases = (
            ("cell_s2", "AvgTouchedCells=2", "AvgTouchedCells=NaN"),
            ("winfilter", "AvgTouchedNodes=2", "AvgTouchedNodes=-1"),
            ("prefilter", "AvgCandidateCount=16", "AvgCandidateCount=Inf"),
            ("hnsw", "AvgReturnedAfterFilter=3", "AvgReturnedAfterFilter=-1"),
        )
        for key, old, new in cases:
            path = self.logs / f"{key}_r05_insert_query.log"; original = path.read_text(encoding="utf-8")
            path.write_text(original.replace(old, new, 1), encoding="utf-8")
            self.assertNotEqual(self.run_collector().returncode, 0, new)
            path.write_text(original, encoding="utf-8")

    def test_size_records_must_agree_across_build_update_and_queries(self):
        path = self.logs / "winfilter_r05_insert_query.log"; original = path.read_text(encoding="utf-8")
        path.write_text(original.replace("IndexSizeBytes=2400", "IndexSizeBytes=2401", 1), encoding="utf-8")
        self.assertNotEqual(self.run_collector().returncode, 0)
        path.write_text(original, encoding="utf-8")
        path = self.logs / "cell_s2_r05_insert_query.log"; original = path.read_text(encoding="utf-8")
        path.write_text(original.replace("IndexSizeBytes=1200", "IndexSizeBytes=1201", 1), encoding="utf-8")
        self.assertNotEqual(self.run_collector().returncode, 0)

    def test_cell_build_and_transition_fields_are_strictly_validated(self):
        build = self.logs / "cell_s2_r05_build.log"; query = self.logs / "cell_s2_r05_insert_query.log"
        build_original, query_original = build.read_text(encoding="utf-8"), query.read_text(encoding="utf-8")
        for old, new in (("TotalCells=4", "TotalCells=bogus"), ("NonEmptyCells=4", "NonEmptyCells=-1"),
                         ("DsgCells=2", "DsgCells=1.5"), ("BruteCells=2", "BruteCells=NaN"),
                         ("AvgCellSize=8", "AvgCellSize=Inf"), ("MinCellSize=4", "MinCellSize=-1"),
                         ("MaxCellSize=12", "MaxCellSize=1.5"),
                         ("BruteToDsgTransitionCount=1", "BruteToDsgTransitionCount=-1")):
            target = query if "Transition" in old else build
            original = query_original if target == query else build_original
            target.write_text(original.replace(old, new, 1), encoding="utf-8")
            self.assertNotEqual(self.run_collector().returncode, 0, new)
            target.write_text(original, encoding="utf-8")

    def test_cell_partition_average_and_transition_semantics(self):
        build = self.logs / "cell_s2_r05_build.log"; query = self.logs / "cell_s2_r05_insert_query.log"
        build_original, query_original = build.read_text(encoding="utf-8"), query.read_text(encoding="utf-8")
        for old, new in (("TotalCells=4", "TotalCells=5"), ("AvgCellSize=8", "AvgCellSize=7")):
            build.write_text(build_original.replace(old, new, 1), encoding="utf-8")
            self.assertNotEqual(self.run_collector().returncode, 0, new)
            build.write_text(build_original, encoding="utf-8")
        query.write_text(query_original.replace("BruteToDsgTransitionCount=1", "BruteToDsgTransitionCount=3", 1), encoding="utf-8")
        self.assertNotEqual(self.run_collector().returncode, 0)
        query.write_text(query_original.replace("BruteToDsgTransitionCount=1", "BruteToDsgTransitionCount=2", 1), encoding="utf-8")
        self.assertEqual(self.run_collector().returncode, 0)
        for old, new in (("NonEmptyCells=4", "NonEmptyCells=5"), ("DsgCells=2", "DsgCells=3"),
                         ("AvgCellSize=8", "AvgCellSize=20"), ("BruteToDsgTransitionCount=1", "BruteToDsgTransitionCount=33")):
            target = query if "Transition" in old else build
            original = query_original if target == query else build_original
            target.write_text(original.replace(old, new, 1), encoding="utf-8")
            self.assertNotEqual(self.run_collector().returncode, 0, new)
            target.write_text(original, encoding="utf-8")

    def test_publish_pair_rolls_back_if_second_backup_fails(self):
        spec = importlib.util.spec_from_file_location("collector", self.collector)
        module = importlib.util.module_from_spec(spec); assert spec.loader is not None; sys.modules[spec.name] = module; spec.loader.exec_module(module)
        long_path, wide_path = self.root / "old-long.csv", self.root / "old-wide.csv"
        long_temp, wide_temp = self.root / "new-long.csv", self.root / "new-wide.csv"
        long_path.write_text("old-long", encoding="utf-8"); wide_path.write_text("old-wide", encoding="utf-8")
        long_temp.write_text("new-long", encoding="utf-8"); wide_temp.write_text("new-wide", encoding="utf-8")
        original_replace, calls = module.os.replace, 0
        def fail_second_backup(source, target):
            nonlocal calls
            calls += 1
            if calls == 2: raise OSError("second backup failure")
            return original_replace(source, target)
        module.os.replace = fail_second_backup
        try:
            with self.assertRaises(OSError): module.publish_pair(long_temp, wide_temp, long_path, wide_path)
        finally:
            module.os.replace = original_replace
        self.assertEqual(long_path.read_text(encoding="utf-8"), "old-long")
        self.assertEqual(wide_path.read_text(encoding="utf-8"), "old-wide")

    def test_decimal_tokens_are_bounded_and_preserve_old_outputs(self):
        path = self.logs / "prefilter_r05_insert_query.log"; original = path.read_text(encoding="utf-8")
        self.long_csv.write_text("old-long", encoding="utf-8"); self.wide_csv.write_text("old-wide", encoding="utf-8")
        for token in ("1e-5000", "1e5000", "1" * 65):
            path.write_text(original.replace("QueryQPS=1000", f"QueryQPS={token}", 1), encoding="utf-8")
            self.assertNotEqual(self.run_collector().returncode, 0, token)
            self.assertEqual(self.long_csv.read_text(encoding="utf-8"), "old-long")
            self.assertEqual(self.wide_csv.read_text(encoding="utf-8"), "old-wide")
            path.write_text(original, encoding="utf-8")

    def test_run_config_positive_integer_constraints(self):
        original = self.config.read_text(encoding="utf-8")
        for key in ("N", "query_num", "query_k", "search_ef", "min_cell_size"):
            self.config.write_text(original.replace(f"{key}=" + {"N": "64", "query_num": "8", "query_k": "3", "search_ef": "32", "min_cell_size": "8"}[key], f"{key}=0", 1), encoding="utf-8")
            self.assertNotEqual(self.run_collector().returncode, 0, key)
        self.config.write_text(original.replace("attr_dim=3", "attr_dim=1", 1), encoding="utf-8")
        self.assertNotEqual(self.run_collector().returncode, 0, "attr_dim")
        self.config.write_text(original, encoding="utf-8")

    def test_split_identity_includes_counts(self):
        path = self.logs / "hnsw_r05_build.log"; original = path.read_text(encoding="utf-8")
        path.write_text(original.replace("InitialSize=32 RemainingSize=32", "InitialSize=31 RemainingSize=33"), encoding="utf-8")
        query = self.logs / "hnsw_r05_insert_query.log"; query_original = query.read_text(encoding="utf-8")
        query.write_text(query_original.replace("InsertedCount=32", "InsertedCount=33").replace("UpdatedCount=32", "UpdatedCount=33"), encoding="utf-8")
        self.assertNotEqual(self.run_collector().returncode, 0)

    def test_query_metric_bounds_and_avg_touched_nodes_schema(self):
        cases = (("prefilter_r05_insert_query.log", "AvgCandidateCount=16", "AvgCandidateCount=65"),
                 ("hnsw_r05_insert_query.log", "AvgReturnedAfterFilter=3", "AvgReturnedAfterFilter=4"),
                 ("cell_s2_r05_insert_query.log", "AvgTouchedCells=2", "AvgTouchedCells=5"))
        for name, old, new in cases:
            path = self.logs / name; original = path.read_text(encoding="utf-8")
            path.write_text(original.replace(old, new, 1), encoding="utf-8"); self.assertNotEqual(self.run_collector().returncode, 0, new); path.write_text(original, encoding="utf-8")
        result = self.run_collector(); self.assertEqual(result.returncode, 0)
        with self.long_csv.open(newline="", encoding="utf-8") as stream: rows = list(csv.DictReader(stream))
        rebuild = next(row for row in rows if row["method"] == "Rebuild-WinFilter-style")
        self.assertEqual(rebuild["avg_touched_nodes"], "2")

    def test_canonical_output_and_unexpected_logs(self):
        path = self.logs / "winfilter_r05_insert_query.log"; original = path.read_text(encoding="utf-8")
        path.write_text(original.replace("AvgTouchedNodes=2", "AvgTouchedNodes=2e0", 1), encoding="utf-8")
        self.assertEqual(self.run_collector().returncode, 0)
        with self.long_csv.open(newline="", encoding="utf-8") as stream: rows = list(csv.DictReader(stream))
        self.assertEqual(next(row for row in rows if row["method"] == "Rebuild-WinFilter-style")["avg_touched_nodes"], "2")
        path.write_text(original, encoding="utf-8")
        (self.logs / "unexpected_build.log").write_text("junk", encoding="utf-8")
        self.assertNotEqual(self.run_collector().returncode, 0)

    def test_configuration_keys_and_symlink_logs_are_safe(self):
        original = self.config.read_text(encoding="utf-8")
        for key in ("../outside", "C:" + "\\outside", "/outside", "bad key"):
            self.config.write_text(original.replace("exact_r025", key, 1), encoding="utf-8")
            self.assertNotEqual(self.run_collector().returncode, 0, key)
        self.config.write_text(original, encoding="utf-8")
        source = self.logs / "exact_r025_build.log"; link = self.logs / "exact_r025_insert_query.log"
        if hasattr(pathlib.Path, "symlink_to"):
            original_link = link.read_text(encoding="utf-8"); link.unlink()
            try: link.symlink_to(source)
            except OSError as error:
                link.write_text(original_link, encoding="utf-8")
                if getattr(error, "winerror", None) == 1314 or error.errno in (1, 95): self.skipTest("symlink creation unavailable")
                raise
            self.assertNotEqual(self.run_collector().returncode, 0)
            link.unlink(); link.write_text(original_link, encoding="utf-8")

    def test_inventory_rejects_extra_directories_and_symlinks_without_overwrite(self):
        self.long_csv.write_text("old-long", encoding="utf-8"); self.wide_csv.write_text("old-wide", encoding="utf-8")
        extra = self.logs / "failed"; extra.mkdir()
        self.assertNotEqual(self.run_collector().returncode, 0)
        self.assertEqual(self.long_csv.read_text(encoding="utf-8"), "old-long"); self.assertEqual(self.wide_csv.read_text(encoding="utf-8"), "old-wide")
        extra.rmdir()
        dangling = self.logs / "dangling"
        try: dangling.symlink_to(self.logs / "missing-target")
        except OSError as error:
            if getattr(error, "winerror", None) == 1314 or error.errno in (1, 95): self.skipTest("symlink creation unavailable")
            raise
        self.assertNotEqual(self.run_collector().returncode, 0)
        self.assertEqual(self.long_csv.read_text(encoding="utf-8"), "old-long"); self.assertEqual(self.wide_csv.read_text(encoding="utf-8"), "old-wide")
        dangling.unlink()

    def test_shuffled_declarations_configs_and_queries_preserve_old_outputs(self):
        self.long_csv.write_text("old-long", encoding="utf-8"); self.wide_csv.write_text("old-wide", encoding="utf-8")
        original = self.config.read_text(encoding="utf-8")
        methods = "methods=Dynamic-Exact-Scan Dynamic-Prefiltering-Indexed Dynamic-HNSW-PostFiltering Dynamic-Primary-DSG Rebuild-WinFilter-style Dynamic-Cell-DSG"
        self.config.write_text(original.replace(methods, methods.replace("Dynamic-Exact-Scan Dynamic-Prefiltering-Indexed", "Dynamic-Prefiltering-Indexed Dynamic-Exact-Scan")), encoding="utf-8")
        self.assertNotEqual(self.run_collector().returncode, 0)
        self.config.write_text(original.replace("configurations=", "configurations=Dynamic-HNSW-PostFiltering|na|0.25|hnsw_r025 ", 1).replace(" Dynamic-HNSW-PostFiltering|na|0.25|hnsw_r025", "", 1), encoding="utf-8")
        self.assertNotEqual(self.run_collector().returncode, 0)
        self.config.write_text(original, encoding="utf-8")
        path = self.logs / "exact_r05_insert_query.log"; text = path.read_text(encoding="utf-8"); lines = text.splitlines(); lines[2], lines[3] = lines[3], lines[2]; path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        self.assertNotEqual(self.run_collector().returncode, 0)
        self.assertEqual(self.long_csv.read_text(encoding="utf-8"), "old-long"); self.assertEqual(self.wide_csv.read_text(encoding="utf-8"), "old-wide")

    def test_output_rows_follow_canonical_grid_order(self):
        self.assertEqual(self.run_collector().returncode, 0)
        with self.long_csv.open(newline="", encoding="utf-8") as stream: rows = list(csv.DictReader(stream))
        self.assertEqual([(row["initial_ratio"], row["method"], row["range_ratio"]) for row in rows[:8]], [("0.25", "Dynamic-Exact-Scan", "0.01"), ("0.25", "Dynamic-Exact-Scan", "0.02"), ("0.25", "Dynamic-Exact-Scan", "0.04"), ("0.25", "Dynamic-Exact-Scan", "0.08"), ("0.25", "Dynamic-Exact-Scan", "0.16"), ("0.25", "Dynamic-Exact-Scan", "0.32"), ("0.25", "Dynamic-Exact-Scan", "0.64"), ("0.25", "Dynamic-Prefiltering-Indexed", "0.01")])

    def test_identical_csv_destinations_preserve_old_content(self):
        self.long_csv.write_text("old", encoding="utf-8")
        result = subprocess.run(["python3", str(self.collector), "--config", str(self.config), "--log-dir", str(self.logs), "--long-csv", str(self.long_csv), "--summary-csv", str(self.long_csv)], text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(self.long_csv.read_text(encoding="utf-8"), "old")
        self.assertEqual(list(self.root.glob(self.long_csv.name + ".tmp.*")), [])


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--collector", required=True, type=pathlib.Path)
    args, unittest_args = parser.parse_known_args(); DynamicAllMethodsCollectorTest.collector = args.collector
    unittest.main(argv=[__file__, *unittest_args])

if __name__ == "__main__": main()
