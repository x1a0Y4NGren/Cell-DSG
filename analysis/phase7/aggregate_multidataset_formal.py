#!/usr/bin/env python3
"""Validate and aggregate the five-seed Phase 7 multidataset formal run."""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import statistics
import sys
from collections import defaultdict
from pathlib import Path


DATASETS = ("sift100k", "gist100k")
METHODS = ("cell", "hnsw", "primary", "winfilter-p1")
DISPLAY = {
    "cell": "Cell-DSG", "hnsw": "HNSW-PF",
    "primary": "Primary-DSG", "winfilter-p1": "WinFilter-P1",
}
SEEDS = (2025, 2026, 2027, 2028, 2029)
RATIOS = ("0.01", "0.08", "0.64")
TARGET_RECALL = 0.99
TEST_TOLERANCE = 0.005


def fail(message: str) -> None:
    raise ValueError(message)


def load_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        fail(f"JSON root is not an object: {path}")
    return value


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    if fields is None:
        if not rows:
            fail(f"cannot infer fields for empty CSV: {path}")
        fields = list(rows[0])
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def finite(row: dict[str, str], field: str) -> float:
    try:
        value = float(row[field])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"invalid {field}") from error
    if not math.isfinite(value):
        fail(f"non-finite {field}")
    return value


def truth(text: str) -> bool:
    normalized = str(text).strip().lower()
    if normalized not in ("true", "false"):
        fail(f"invalid boolean: {text}")
    return normalized == "true"


def ratio_text(value: str) -> str:
    parsed = float(value)
    for expected in RATIOS:
        if abs(parsed - float(expected)) < 1e-12:
            return expected
    fail(f"unexpected range ratio: {value}")
    raise AssertionError


def summary(values: list[float], prefix: str) -> dict[str, float | int]:
    if not values:
        fail(f"empty statistic: {prefix}")
    ordered = sorted(values)
    if len(ordered) == 1:
        q1 = q3 = ordered[0]
    else:
        q1, _, q3 = statistics.quantiles(ordered, n=4, method="inclusive")
    return {
        f"{prefix}Count": len(ordered),
        f"{prefix}Median": statistics.median(ordered),
        f"{prefix}Q1": q1,
        f"{prefix}Q3": q3,
        f"{prefix}IQR": q3 - q1,
        f"{prefix}Min": ordered[0],
        f"{prefix}Max": ordered[-1],
    }


def unique(rows: list[dict[str, str]], **criteria: str) -> dict[str, str]:
    matches = [
        row for row in rows
        if all(str(row.get(field)) == str(value) for field, value in criteria.items())
    ]
    if len(matches) != 1:
        fail(f"expected one row for {criteria}, observed {len(matches)}")
    return matches[0]


def selected_validation_recall(
    selected: dict[str, str], trials: list[dict[str, str]]
) -> float:
    matches = [
        finite(row, "recall") for row in trials
        if row["method"] == selected["method"]
        and ratio_text(row["range_ratio"]) == ratio_text(selected["range_ratio"])
        and row["search_ef"] == selected["search_ef"]
        and row["candidate_pool_size"] == selected["candidate_pool_size"]
    ]
    if len(matches) != 3:
        fail("selected validation budget does not have exactly three trials")
    return statistics.median(matches)


def verify_provenance_csv(path: Path, commit: str, seed: int) -> None:
    rows = load_csv(path)
    if not rows:
        fail(f"empty raw checkpoint metrics: {path}")
    for row in rows:
        if row.get("git_commit") != commit or row.get("repeat_seed") != str(seed):
            fail(f"raw record provenance mismatch: {path}")


def verify_jsonl_provenance(child: Path, method: str, commit: str, seed: int) -> None:
    paths = list((child / "raw").glob("repeat_*/*.jsonl"))
    for path in paths:
        with path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                record = json.loads(line)
                if (record.get("git_commit") != commit
                        or record.get("repeat_seed") != seed):
                    fail(f"raw JSONL provenance mismatch: {path}:{line_number}")
        manifest = load_json(Path(str(path) + ".manifest.json"))
        if (manifest.get("git_commit") != commit
                or manifest.get("repeat_seed") != seed):
            fail(f"raw manifest provenance mismatch: {path}")


def collect_child(
    root: Path, dataset: str, seed: int, method: str, commit: str,
    dataset_hashes: dict[str, str] | None,
    workload_identity: dict | None,
) -> tuple[list[dict], dict[str, str], dict]:
    child = root / dataset / "raw" / f"seed_{seed}" / method
    if not child.is_dir():
        fail(f"missing formal child result: {dataset}/{seed}/{method}")
    completion = load_json(child / "completion_status.json")
    if completion.get("completion_status") != "SUCCESS":
        fail(f"formal child is not successful: {dataset}/{seed}/{method}")
    config = load_json(child / "run_config.json")
    if (config.get("git_commit") != commit or config.get("dataset") != dataset
            or config.get("repeat_seeds") != [seed]
            or config.get("methods") != [method]):
        fail(f"frozen commit or child identity mismatch: {dataset}/{seed}/{method}")
    hash_fields = (
        "dataset_sha256", "query_sha256", "attrs_sha256", "initial_sha256",
        "remaining_sha256", "groundtruth_sha256", "query_split_sha256",
    )
    hashes = {field: config.get(field) for field in hash_fields}
    if any(not isinstance(value, str) or len(value) != 64 for value in hashes.values()):
        fail(f"invalid child artifact hashes: {dataset}/{seed}/{method}")
    if dataset_hashes is not None and hashes != dataset_hashes:
        fail(f"workload or dataset hashes differ across repeats: {dataset}")

    workload = load_json(child / "workload" / "workload_manifest.json")
    identity = {
        "seed": workload.get("seed"),
        "groundtruth_sha256": workload.get("groundtruth_sha256"),
        "range_sha256": workload.get("range_sha256"),
        "test_query_ids": workload.get("test_query_ids"),
        "validation_query_ids": workload.get("validation_query_ids"),
    }
    if identity["seed"] != 2025:
        fail("workload seed changed across formal repeats")
    if set(identity["test_query_ids"] or ()) & set(identity["validation_query_ids"] or ()):
        fail("validation/test query overlap")
    if workload_identity is not None and identity != workload_identity:
        fail(f"workload identity differs across repeats: {dataset}")

    raw_metrics = child / "raw" / "checkpoint_metrics.csv"
    verify_provenance_csv(raw_metrics, commit, seed)
    verify_jsonl_provenance(child, method, commit, seed)
    raw_rows = load_csv(raw_metrics)
    final_rows = load_csv(child / "aggregated" / "final_checkpoint_summary.csv")
    resources = unique(
        load_csv(child / "aggregated" / "resource_summary.csv"), method=method
    )
    costs = unique(load_csv(child / "aggregated" / "cost_summary.csv"), method=method)
    maintenance = unique(
        load_csv(child / "aggregated" / "cumulative_maintenance_summary.csv"),
        method=method, batch_index="15", current_size="100000",
    )
    selected_rows = load_csv(child / "tuning" / "selected_params.csv")
    trial_rows = load_csv(child / "tuning" / "all_trials.csv")
    insert_time = sum(
        finite(row, "insert_time_ms") for row in raw_rows
        if row.get("record_type") == "maintenance"
    )
    build = unique(raw_rows, record_type="build", method=method)
    index_size = finite(build, "initial_index_size_bytes")
    diagnostics = None
    if method == "cell":
        diagnostics = unique(
            load_csv(child / "aggregated" / "cell_diagnostics.csv"),
            method=method, batch_index="15", current_size="100000",
        )
        index_size = finite(diagnostics, "index_size_bytes_median")

    records = []
    tune_method = "winfilter" if method == "winfilter-p1" else method
    for ratio in RATIOS:
        fixed = unique(
            final_rows, method=method, batch_index="15", current_size="100000",
            range_ratio=ratio, budget_mode="fixed",
        )
        matched = unique(
            final_rows, method=method, batch_index="15", current_size="100000",
            range_ratio=ratio, budget_mode="recall_matched",
        )
        selected = unique(selected_rows, method=tune_method, range_ratio=ratio)
        if (matched["search_ef"] != selected["search_ef"]
                or matched["candidate_pool_size"] != selected["candidate_pool_size"]
                or truth(matched["target_reached"]) != truth(selected["target_reached"])):
            fail("test record does not use frozen validation-selected parameters")
        common = {
            "Dataset": dataset, "RepeatSeed": seed, "Method": DISPLAY[method],
            "RangeRatio": ratio,
            "BuildTimeMs": finite(costs, "build_time_ms_median"),
            "InsertTimeMs": insert_time,
            "MaintenanceTimeMs": finite(
                maintenance, "cumulative_maintenance_time_ms_median"
            ),
            "PeakRSSBytes": finite(resources, "peak_rss_kib_median") * 1024,
            "IndexSizeBytes": index_size,
            "AvgTouchedCells": (
                finite(fixed, "avg_touched_cells_median") if method == "cell" else ""
            ),
            "TouchedCellsP90": (
                finite(fixed, "touched_cells_p90_median") if method == "cell" else ""
            ),
            "AvgCandidates": finite(fixed, "avg_candidates_median"),
            "CandidatesP90": finite(fixed, "candidates_p90_median"),
            "FrozenExperimentCommit": commit,
        }
        records.append({
            **common, "Mode": "fixed", "Recall": finite(fixed, "current_state_recall_median"),
            "QueryQPS": finite(fixed, "query_qps_median"),
            "LatencyMs": 1000.0 / finite(fixed, "query_qps_median"),
            "IncompleteQueries": finite(fixed, "incomplete_query_count_median"),
        })
        achieved = finite(matched, "current_state_recall_median")
        records.append({
            **common, "Mode": "recall_matched", "TargetRecall": TARGET_RECALL,
            "Attainable": str(truth(selected["target_reached"])).lower(),
            "SelectedParameters": json.dumps({
                "search_ef": int(selected["search_ef"]),
                "candidate_pool_size": int(selected["candidate_pool_size"]),
            }, separators=(",", ":")),
            "ValidationRecall": selected_validation_recall(selected, trial_rows),
            "AchievedRecall": achieved, "TestRecallTolerance": TEST_TOLERANCE,
            "TestRecallQualified": str(
                achieved >= TARGET_RECALL - TEST_TOLERANCE
            ).lower(),
            "RecallGap": achieved - TARGET_RECALL,
            "QueryQPS": finite(matched, "query_qps_median"),
            "LatencyMs": 1000.0 / finite(matched, "query_qps_median"),
            "IncompleteQueries": finite(matched, "incomplete_query_count_median"),
        })
    if diagnostics is not None:
        records.append({
            "Mode": "diagnostic", "Dataset": dataset, "RepeatSeed": seed,
            "Method": DISPLAY[method], "Stage": "final",
            "NonEmptyCells": finite(diagnostics, "non_empty_cells_median"),
            "DsgCells": finite(diagnostics, "dsg_cells_median"),
            "ExactListCells": finite(diagnostics, "exact_list_cells_median"),
            "CellSizeP50": finite(diagnostics, "cell_size_p50_median"),
            "CellSizeP90": finite(diagnostics, "cell_size_p90_median"),
            "CellSizeP99": finite(diagnostics, "cell_size_p99_median"),
            "BruteToDsgTransitionCount": finite(
                diagnostics, "brute_to_dsg_transition_count_median"
            ),
        })
    return records, hashes, identity


def aggregate_metric_rows(
    rows: list[dict], matched: bool,
) -> list[dict]:
    output = []
    for dataset in DATASETS:
        for ratio in RATIOS:
            for method in (DISPLAY[value] for value in METHODS):
                group = [row for row in rows if row["Dataset"] == dataset
                         and row["RangeRatio"] == ratio and row["Method"] == method]
                if len(group) != 5:
                    fail(f"missing repeat group: {dataset}/{ratio}/{method}")
                item = {
                    "Dataset": dataset, "RangeRatio": ratio, "Method": method,
                    "RepeatCount": len(group),
                }
                if matched:
                    item.update({
                        "TargetRecall": TARGET_RECALL,
                        "AttainableCount": sum(row["Attainable"] == "true" for row in group),
                        "TestQualifiedCount": sum(
                            row["TestRecallQualified"] == "true" for row in group
                        ),
                        "TestRecallTolerance": TEST_TOLERANCE,
                        **summary([float(row["AchievedRecall"]) for row in group],
                                  "AchievedRecall"),
                        **summary([float(row["RecallGap"]) for row in group], "RecallGap"),
                        **summary([float(row["QueryQPS"]) for row in group], "QueryQPS"),
                        **summary([float(row["LatencyMs"]) for row in group], "Latency"),
                        **summary([float(row["MaintenanceTimeMs"]) for row in group],
                                  "MaintenanceTime"),
                        **summary([float(row["PeakRSSBytes"]) for row in group], "PeakRSS"),
                        **summary([float(row["BuildTimeMs"]) for row in group], "BuildTime"),
                        **summary([float(row["InsertTimeMs"]) for row in group], "InsertTime"),
                        **summary([float(row["IncompleteQueries"]) for row in group],
                                  "IncompleteQueries"),
                        "SelectedParametersPerSeed": json.dumps({
                            str(row["RepeatSeed"]): json.loads(row["SelectedParameters"])
                            for row in group
                        }, sort_keys=True, separators=(",", ":")),
                    })
                else:
                    item.update({
                        **summary([float(row["Recall"]) for row in group], "Recall"),
                        **summary([float(row["QueryQPS"]) for row in group], "QueryQPS"),
                        **summary([float(row["LatencyMs"]) for row in group], "Latency"),
                        **summary([float(row["IncompleteQueries"]) for row in group],
                                  "IncompleteQueries"),
                        **summary([float(row["MaintenanceTimeMs"]) for row in group],
                                  "MaintenanceTime"),
                        **summary([float(row["PeakRSSBytes"]) for row in group], "PeakRSS"),
                        **summary([float(row["IndexSizeBytes"]) for row in group],
                                  "IndexSize"),
                        **summary([float(row["BuildTimeMs"]) for row in group], "BuildTime"),
                        **summary([float(row["InsertTimeMs"]) for row in group], "InsertTime"),
                        **summary([float(row["AvgCandidates"]) for row in group],
                                  "AvgCandidates"),
                    })
                    touched = [float(row["AvgTouchedCells"]) for row in group
                               if row["AvgTouchedCells"] != ""]
                    item["AvgTouchedCellsMedian"] = (
                        statistics.median(touched) if touched else ""
                    )
                item["LatencyMedianMs"] = item["LatencyMedian"]
                item["MaintenanceTimeMedianMs"] = item["MaintenanceTimeMedian"]
                item["PeakRSSMedianBytes"] = item["PeakRSSMedian"]
                item["BuildTimeMedianMs"] = item["BuildTimeMedian"]
                item["InsertTimeMedianMs"] = item["InsertTimeMedian"]
                if not matched:
                    item["IndexSizeMedianBytes"] = item["IndexSizeMedian"]
                output.append(item)
    return output


def strict_rows(rows: list[dict]) -> list[dict]:
    counts = defaultdict(int)
    for row in rows:
        if row["TestRecallQualified"] == "true":
            counts[(row["Dataset"], row["RangeRatio"], row["Method"])] += 1
    output = []
    for dataset in DATASETS:
        for ratio in RATIOS:
            for seed in SEEDS:
                group = [row for row in rows if row["Dataset"] == dataset
                         and row["RangeRatio"] == ratio
                         and int(row["RepeatSeed"]) == seed]
                qualified = sorted(
                    (row for row in group if row["TestRecallQualified"] == "true"),
                    key=lambda row: float(row["QueryQPS"]), reverse=True,
                )
                ranks = {row["Method"]: index + 1 for index, row in enumerate(qualified)}
                stable = sorted(
                    (row for row in group
                     if counts[(dataset, ratio, row["Method"])] == 5),
                    key=lambda row: float(row["QueryQPS"]), reverse=True,
                )
                stable_ranks = {
                    row["Method"]: index + 1 for index, row in enumerate(stable)
                }
                for row in group:
                    count = counts[(dataset, ratio, row["Method"])]
                    output.append({
                        **row, "TestQualifiedCount": count,
                        "StableFiveOfFive": str(count == 5).lower(),
                        "StrictQPSRank": ranks.get(row["Method"], ""),
                        "StableMethodRank": stable_ranks.get(row["Method"], ""),
                    })
    return output


def diagnostic_summary(rows: list[dict], fixed_rows: list[dict]) -> list[dict]:
    output = []
    metrics = (
        "NonEmptyCells", "DsgCells", "ExactListCells", "CellSizeP50",
        "CellSizeP90", "CellSizeP99", "BruteToDsgTransitionCount",
    )
    for dataset in DATASETS:
        group = [row for row in rows if row["Dataset"] == dataset]
        if len(group) != 5:
            fail(f"Cell diagnostic repeat coverage mismatch: {dataset}")
        for ratio in RATIOS:
            query_group = [row for row in fixed_rows if row["Dataset"] == dataset
                           and row["RangeRatio"] == ratio
                           and row["Method"] == "Cell-DSG"]
            if len(query_group) != 5:
                fail(f"Cell query diagnostic coverage mismatch: {dataset}/{ratio}")
            item = {"Dataset": dataset, "RangeRatio": ratio,
                    "Stage": "final", "RepeatCount": 5}
            for metric in metrics:
                item.update(summary([float(row[metric]) for row in group], metric))
            for metric in (
                "AvgTouchedCells", "TouchedCellsP90", "AvgCandidates",
                "CandidatesP90",
            ):
                item.update(summary([float(row[metric]) for row in query_group], metric))
            output.append(item)
    return output


def failure_rows(matched_rows: list[dict], fixed_rows: list[dict]) -> list[dict]:
    output = []
    for row in matched_rows:
        if row["Attainable"] != "true":
            output.append({
                "Dataset": row["Dataset"], "RepeatSeed": row["RepeatSeed"],
                "Method": row["Method"], "RangeRatio": row["RangeRatio"],
                "FailureType": "validation_unattainable", "Status": "retained",
                "Details": "fixed validation grid did not reach target recall",
            })
        if row["TestRecallQualified"] != "true":
            output.append({
                "Dataset": row["Dataset"], "RepeatSeed": row["RepeatSeed"],
                "Method": row["Method"], "RangeRatio": row["RangeRatio"],
                "FailureType": "test_recall_qualification", "Status": "retained",
                "Details": f"RecallGap={row['RecallGap']}; tolerance={TEST_TOLERANCE}",
            })
    for row in fixed_rows + matched_rows:
        if float(row["IncompleteQueries"]) > 0:
            output.append({
                "Dataset": row["Dataset"], "RepeatSeed": row["RepeatSeed"],
                "Method": row["Method"], "RangeRatio": row["RangeRatio"],
                "FailureType": "incomplete_queries", "Status": "retained",
                "Details": f"Mode={row['Mode']}; count={row['IncompleteQueries']}",
            })
    return output


def dataset_characteristics(root: Path) -> list[dict]:
    output = []
    for dataset in DATASETS:
        manifest = load_json(root / "datasets" / f"{dataset}_manifest.json")
        test_ids = manifest["test_query_ids"]
        validation_ids = manifest["validation_query_ids"]
        if set(test_ids) & set(validation_ids):
            fail(f"manifest query split overlaps: {dataset}")
        output.append({
            "Dataset": dataset, "N": manifest["vectors"]["data"]["count"],
            "Dimension": manifest["vectors"]["data"]["dimension"],
            "AvailableQueries": manifest["vectors"]["query"]["count"],
            "ValidationQueries": len(validation_ids), "TestQueries": len(test_ids),
            "Distance": "squared L2", "AttributeSeed": 2025,
            "InitialSize": 25000, "BatchSize": 5000, "InsertionBatches": 15,
            "FinalSize": 100000,
        })
    return output


def write_dataset_exports(
    root: Path,
    fixed_rows: list[dict],
    matched_rows: list[dict],
    strict: list[dict],
    fixed_summary: list[dict],
    matched_summary: list[dict],
    diagnostics: list[dict],
    failures: list[dict],
    commit: str,
) -> None:
    """Materialize the documented per-dataset artifact layout.

    Raw child outputs remain canonical.  These compact indexes and filtered
    tables make tuning, logs, aggregates, and figures independently navigable
    without copying the much larger raw result trees.
    """
    failure_fields = [
        "Dataset", "RepeatSeed", "Method", "RangeRatio", "FailureType",
        "Status", "Details",
    ]
    for dataset in DATASETS:
        dataset_fixed = [row for row in fixed_rows if row["Dataset"] == dataset]
        dataset_matched = [
            row for row in matched_rows if row["Dataset"] == dataset
        ]
        dataset_strict = [row for row in strict if row["Dataset"] == dataset]
        dataset_fixed_summary = [
            row for row in fixed_summary if row["Dataset"] == dataset
        ]
        dataset_matched_summary = [
            row for row in matched_summary if row["Dataset"] == dataset
        ]
        dataset_diagnostics = [
            row for row in diagnostics if row["Dataset"] == dataset
        ]
        dataset_failures = [row for row in failures if row["Dataset"] == dataset]
        dataset_root = root / dataset

        selected = [{
            "Dataset": row["Dataset"],
            "RepeatSeed": row["RepeatSeed"],
            "Method": row["Method"],
            "RangeRatio": row["RangeRatio"],
            "Attainable": row["Attainable"],
            "SelectedParameters": row["SelectedParameters"],
            "ValidationRecall": row["ValidationRecall"],
            "FrozenExperimentCommit": row["FrozenExperimentCommit"],
        } for row in dataset_matched]
        write_csv(
            dataset_root / "tuning" / "selected_parameters_per_seed.csv",
            selected,
        )

        aggregated = dataset_root / "aggregated"
        write_csv(aggregated / "per_seed_fixed_budget.csv", dataset_fixed)
        write_csv(aggregated / "per_seed_recall_matched.csv", dataset_matched)
        write_csv(
            aggregated / "fixed_budget_median_iqr.csv", dataset_fixed_summary
        )
        write_csv(
            aggregated / "recall_matched_median_iqr.csv",
            dataset_matched_summary,
        )
        write_csv(aggregated / "diagnostics_median_iqr.csv", dataset_diagnostics)

        tables = dataset_root / "tables"
        write_csv(tables / "fixed_budget_median_iqr.csv", dataset_fixed_summary)
        write_csv(
            tables / "recall_matched_median_iqr.csv", dataset_matched_summary
        )
        write_csv(tables / "recall_matched_test_qualified.csv", dataset_strict)
        write_csv(
            tables / "failure_summary.csv", dataset_failures, failure_fields
        )

        child_index = [{
            "Dataset": dataset,
            "RepeatSeed": seed,
            "Method": method,
            "ResultPath": (
                Path("raw") / f"seed_{seed}" / method
            ).as_posix(),
            "CompletionStatus": "SUCCESS",
            "FrozenExperimentCommit": commit,
        } for seed in SEEDS for method in METHODS]
        write_csv(dataset_root / "logs" / "child_run_index.csv", child_index)


def write_reports(root: Path, fixed: list[dict], matched: list[dict],
                  strict: list[dict], diagnostics: list[dict]) -> None:
    paper = root / "paper_export"
    paper.mkdir(parents=True, exist_ok=True)
    write_csv(paper / "multidataset_fixed_budget.csv", fixed)
    write_csv(paper / "multidataset_recall_matched.csv", matched)
    write_csv(paper / "multidataset_strict_qualified.csv", strict)
    write_csv(paper / "multidataset_diagnostics.csv", diagnostics)
    table_lines = [
        r"\begin{tabular}{lllrr}",
        r"Dataset & Ratio & Method & Recall & QPS \\",
        r"\hline",
    ]
    for row in fixed:
        table_lines.append(
            f"{row['Dataset']} & {row['RangeRatio']} & {row['Method']} & "
            f"{float(row['RecallMedian']):.4f} & {float(row['QueryQPSMedian']):.1f} \\\\"
        )
    table_lines.append(r"\end{tabular}")
    (paper / "candidate_table.tex").write_text(
        "\n".join(table_lines) + "\n", encoding="utf-8"
    )
    phrase = (
        "These datasets evaluate multidataset query and maintenance behavior, "
        "but they do not activate the exact-list-to-DSG promotion mechanism "
        "because all cells exceed the promotion threshold at initial construction."
    )
    negative = []
    for row in fixed:
        peers = [candidate for candidate in fixed
                 if candidate["Dataset"] == row["Dataset"]
                 and candidate["RangeRatio"] == row["RangeRatio"]]
        if row["Method"] == "Cell-DSG" and float(row["QueryQPSMedian"]) < max(
            float(candidate["QueryQPSMedian"]) for candidate in peers
        ):
            negative.append(
                f"- Fixed budget {row['Dataset']} {row['RangeRatio']}: "
                "Cell-DSG is not the median-QPS leader."
            )
    qualification_failures = [row for row in strict
                              if row["TestRecallQualified"] == "false"]
    summary = f"""# Phase 7 paper integration summary

## Dataset description

- SIFT100K is a 100K subset of SIFT1M (128 dimensions); it uses 200 validation and 1000 test queries.
- GIST100K is a 100K subset of GIST1M (960 dimensions); it uses 100 validation and 900 test queries.
- Both use deterministic synthetic attributes (`a0=label`; `a1,a2` uniform integers), attribute/workload seed 2025, 25K initial points, and fifteen 5K insertion batches.

## Supported claims

Use the five-repeat median and IQR tables to discuss measured cross-dataset query, maintenance, memory, and candidate behavior. Treat the 1% results as cross-dataset evidence only when the strict test-qualified table supports the comparison.

## Unsupported claims

- No full SIFT1M or GIST1M scalability claim.
- No real-metadata claim, statistical-significance claim, state-of-the-art claim, or universal-superiority claim.
- {phrase}

## All negative results

{chr(10).join(negative) if negative else '- No fixed-budget Cell-DSG median-QPS loss was observed.'}
- Validation attainable and test-qualified are distinct; {len(qualification_failures)} per-seed rows fail the fixed 0.005 test tolerance and remain disclosed.
- Incomplete-query counts remain in the machine-readable tables and must not be omitted.

## Recommended paper presentation

Put the compact five-repeat fixed-budget and strict-qualified table plus one neutral candidate figure in the main text; move per-seed values, qualification failures, diagnostics, and resource details to the appendix/artifact. Keep P3/P5 and Periodic ablations on DEEP-100K only. P3/P5 are rebuild-frequency and freshness ablations evaluated on the primary DEEP-100K workload, whereas SIFT100K and GIST100K assess cross-dataset generalization with four representative methods.
"""
    (paper / "paper_integration_summary.md").write_text(summary, encoding="utf-8")
    report = f"""# Phase 7 multidataset formal experiment report

- Repeats: 5 (seeds 2025--2029)
- Test recall tolerance: {TEST_TOLERANCE}
- Full 1M experiments: not run
- Paper source: not modified
- Per-seed strict qualification failures: {len(qualification_failures)}

All raw observations, including unfavorable QPS, recall, incomplete-query, and qualification results, are retained under each dataset's `raw/` directory and the comparison CSV files.
"""
    (root / "formal_experiment_report.md").write_text(report, encoding="utf-8")


def run(root: Path) -> None:
    if (root / "comparison").exists() or (root / "paper_export").exists():
        fail("formal aggregate outputs exist; refusing overwrite")
    commit = (root / "frozen_commit.txt").read_text(encoding="utf-8").strip()
    config = load_json(root / "run_config.json")
    if (len(commit) != 40 or config.get("frozen_experiment_commit") != commit
            or tuple(config.get("repeat_seeds", ())) != SEEDS
            or tuple(config.get("datasets", ())) != DATASETS
            or tuple(config.get("methods", ())) != METHODS
            or float(config.get("test_recall_tolerance", -1)) != TEST_TOLERANCE):
        fail("formal top-level configuration mismatch")
    for dataset in DATASETS:
        seed_root = root / dataset / "raw"
        observed_seeds = {path.name for path in seed_root.iterdir() if path.is_dir()}
        expected_seeds = {f"seed_{seed}" for seed in SEEDS}
        if observed_seeds != expected_seeds:
            fail(f"missing or duplicate seed result: {dataset}")
        for seed in SEEDS:
            method_root = seed_root / f"seed_{seed}"
            observed_methods = {path.name for path in method_root.iterdir() if path.is_dir()}
            if observed_methods != set(METHODS):
                fail(f"missing or duplicate method result: {dataset}/{seed}")

    all_records = []
    hashes_by_dataset: dict[str, dict[str, str]] = {}
    workload_by_dataset: dict[str, dict] = {}
    for dataset in DATASETS:
        pilot = load_json(
            root / "datasets" / f"{dataset}_pilot_workload_manifest.json"
        )
        workload_by_dataset[dataset] = {
            "seed": pilot.get("seed"),
            "groundtruth_sha256": pilot.get("groundtruth_sha256"),
            "range_sha256": pilot.get("range_sha256"),
            "test_query_ids": pilot.get("test_query_ids"),
            "validation_query_ids": pilot.get("validation_query_ids"),
        }
    for dataset in DATASETS:
        for seed in SEEDS:
            for method in METHODS:
                records, hashes, workload = collect_child(
                    root, dataset, seed, method, commit,
                    hashes_by_dataset.get(dataset), workload_by_dataset.get(dataset),
                )
                hashes_by_dataset.setdefault(dataset, hashes)
                workload_by_dataset.setdefault(dataset, workload)
                all_records.extend(records)

    fixed_rows = [row for row in all_records if row["Mode"] == "fixed"]
    matched_rows = [row for row in all_records if row["Mode"] == "recall_matched"]
    diagnostic_rows = [row for row in all_records if row["Mode"] == "diagnostic"]
    if len(fixed_rows) != 120 or len(matched_rows) != 120:
        fail("formal per-seed result coverage mismatch")
    fixed_summary = aggregate_metric_rows(fixed_rows, False)
    matched_summary = aggregate_metric_rows(matched_rows, True)
    strict = strict_rows(matched_rows)
    diagnostics = diagnostic_summary(diagnostic_rows, fixed_rows)
    comparison = root / "comparison"
    write_csv(comparison / "per_seed_fixed_budget.csv", fixed_rows)
    write_csv(comparison / "per_seed_recall_matched.csv", matched_rows)
    write_csv(comparison / "fixed_budget_median_iqr.csv", fixed_summary)
    write_csv(comparison / "recall_matched_median_iqr.csv", matched_summary)
    write_csv(comparison / "recall_matched_all_results.csv", matched_rows)
    write_csv(comparison / "recall_matched_test_qualified.csv", strict)
    write_csv(comparison / "diagnostics_median_iqr.csv", diagnostics)
    failures = failure_rows(matched_rows, fixed_rows)
    write_csv(
        comparison / "failure_summary.csv", failures,
        ["Dataset", "RepeatSeed", "Method", "RangeRatio", "FailureType",
         "Status", "Details"],
    )
    write_csv(comparison / "dataset_characteristics.csv", dataset_characteristics(root))
    write_dataset_exports(
        root, fixed_rows, matched_rows, strict, fixed_summary, matched_summary,
        diagnostics, failures, commit,
    )
    write_reports(root, fixed_summary, matched_summary, strict, diagnostics)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-root", type=Path, required=True)
    args = parser.parse_args()
    try:
        run(args.result_root)
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
