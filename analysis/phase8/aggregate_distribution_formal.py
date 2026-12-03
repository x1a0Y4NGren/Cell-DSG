#!/usr/bin/env python3
"""Validate and aggregate Phase 8 controlled-distribution benchmark results."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import statistics
import struct
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np


DISTRIBUTIONS = ("Uniform", "Zipf-0.50", "Zipf-0.75", "Zipf-0.90")
SLUGS = {
    "Uniform": "uniform", "Zipf-0.50": "zipf-0.50",
    "Zipf-0.75": "zipf-0.75", "Zipf-0.90": "zipf-0.90",
}
THETA = {"Uniform": "", "Zipf-0.50": 0.50,
         "Zipf-0.75": 0.75, "Zipf-0.90": 0.90}
METHODS = ("cell", "hnsw", "primary", "winfilter-p1")
DISPLAY = {
    "cell": "Cell-DSG", "hnsw": "HNSW-PF",
    "primary": "Primary-DSG", "winfilter-p1": "WinFilter-P1",
}
SEEDS = (2025, 2026, 2027, 2028, 2029)
RATIOS = ("0.01", "0.08", "0.64")
TARGET_RECALL = 0.99
TEST_TOLERANCE = 0.005
ATTR_MAGIC = 0x41545452
RANGE_MAGIC = 0x4D415247


def load_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as source:
        value = json.load(source)
    if not isinstance(value, dict):
        raise ValueError(f"JSON root is not an object: {path}")
    return value


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as source:
        return list(csv.DictReader(source))


def write_csv(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        if not rows:
            raise ValueError(f"cannot infer empty CSV fields: {path}")
        fields = list(rows[0])
    with tempfile.NamedTemporaryFile(
        "w", newline="", encoding="utf-8", dir=path.parent, delete=False
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
        temporary = Path(handle.name)
    os.replace(temporary, path)


def atomic_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, delete=False
    ) as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
        temporary = Path(handle.name)
    os.replace(temporary, path)


def finite(row: dict, field: str) -> float:
    try:
        value = float(row[field])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"invalid {field}") from error
    if not math.isfinite(value):
        raise ValueError(f"non-finite {field}")
    return value


def boolean(value) -> bool:
    if isinstance(value, bool):
        return value
    normalized = str(value).strip().lower()
    if normalized not in ("true", "false"):
        raise ValueError(f"invalid boolean: {value}")
    return normalized == "true"


def unique(rows: list[dict], **criteria) -> dict:
    matches = [row for row in rows if all(
        str(row.get(key)) == str(value) for key, value in criteria.items()
    )]
    if len(matches) != 1:
        raise ValueError(
            f"expected one row for {criteria}, observed {len(matches)}"
        )
    return matches[0]


def quartile_summary(values, prefix: str = "") -> dict:
    ordered = sorted(float(value) for value in values)
    if not ordered or any(not math.isfinite(value) for value in ordered):
        raise ValueError(f"invalid summary values: {prefix}")
    if len(ordered) == 1:
        q1 = q3 = ordered[0]
    else:
        q1, _, q3 = statistics.quantiles(ordered, n=4, method="inclusive")
    return {
        f"{prefix}Count": len(ordered),
        f"{prefix}Min": ordered[0], f"{prefix}Q1": q1,
        f"{prefix}Median": statistics.median(ordered), f"{prefix}Q3": q3,
        f"{prefix}Max": ordered[-1], f"{prefix}Mean": statistics.mean(ordered),
        f"{prefix}IQR": q3 - q1,
    }


def reconstruct_promotion_events(records: list[dict]) -> list[dict]:
    diagnostics = {
        int(record["batch_index"]): record
        for record in records if record.get("record_type") == "cell_diagnostics"
    }
    maintenance = {
        int(record["batch_index"]): record
        for record in records if record.get("record_type") == "maintenance"
    }
    if not diagnostics:
        raise ValueError("promotion audit requires Cell diagnostics")
    batches = sorted(diagnostics)
    if batches != list(range(max(batches) + 1)):
        raise ValueError("promotion diagnostic batches are incomplete")
    events = []
    for batch in batches[1:]:
        before_record, after_record = diagnostics[batch - 1], diagnostics[batch]
        before = {int(cell["cell_id"]): cell for cell in before_record["cell_occupancy"]}
        after = {int(cell["cell_id"]): cell for cell in after_record["cell_occupancy"]}
        if set(before) != set(after):
            raise ValueError("promotion cell ID set changed")
        batch_events = []
        for cell_id in sorted(before):
            old, new = before[cell_id], after[cell_id]
            if old["representation"] == "dsg" and new["representation"] != "dsg":
                raise ValueError("Cell-DSG representation regressed")
            if old["representation"] == "exact_list" and new["representation"] == "dsg":
                batch_events.append({
                    "PromotionBatch": batch,
                    "PromotedCellId": cell_id,
                    "CellSizeBefore": int(old["cell_size"]),
                    "CellSizeAfter": int(new["cell_size"]),
                })
        delta = (
            int(after_record["brute_to_dsg_transition_count"])
            - int(before_record["brute_to_dsg_transition_count"])
        )
        reported = int(maintenance[batch]["brute_to_dsg_transition_count"])
        if len(batch_events) != delta or len(batch_events) != reported:
            raise ValueError(
                f"promotion event/count mismatch at batch {batch}: "
                f"events={len(batch_events)} diagnostic_delta={delta} "
                f"maintenance={reported}"
            )
        events.extend(batch_events)
    return events


def strict_winner(rows: list[dict]) -> dict:
    qualified = sorted(
        (row for row in rows if boolean(row["TestRecallQualified"])),
        key=lambda row: float(row["QueryQPS"]), reverse=True,
    )
    baselines = [row for row in qualified if row["Method"] != "Cell-DSG"]
    cell = next((row for row in qualified if row["Method"] == "Cell-DSG"), None)
    winner = qualified[0]["Method"] if qualified else ""
    baseline = baselines[0] if baselines else None
    speedup = (
        float(cell["QueryQPS"]) / float(baseline["QueryQPS"])
        if cell is not None and baseline is not None else ""
    )
    return {
        "strict_winner": winner,
        "strongest_qualified_baseline": baseline["Method"] if baseline else "",
        "CellDSG_speedup_vs_strongest_qualified_baseline": speedup,
    }


def selectivity_summary(rows: list[dict]) -> list[dict]:
    grouped = defaultdict(list)
    for row in rows:
        query_id = int(row["query_id"])
        split = "test" if query_id < 1000 else "validation"
        if query_id < 0 or query_id >= 1200:
            raise ValueError("formal selectivity query ID outside split")
        grouped[(row["distribution"], str(row["target_ratio"]), split)].append(row)
    output = []
    for (distribution, ratio, split), group in sorted(grouped.items()):
        expected = 1000 if split == "test" else 200
        if len(group) != expected:
            raise ValueError(
                f"selectivity split coverage mismatch: {distribution}/{ratio}/{split}"
            )
        stats = quartile_summary(
            [float(row["eligible_fraction"]) for row in group]
        )
        output.append({
            "distribution": distribution, "target_ratio": ratio,
            "split": split, "query_count": len(group),
            "min": stats["Min"], "q1": stats["Q1"],
            "median": stats["Median"], "q3": stats["Q3"],
            "max": stats["Max"], "mean": stats["Mean"],
            "exact_target_miss_count": sum(
                int(row["target_count"]) != int(row["actual_count"])
                for row in group
            ),
        })
    return output


def assert_recomputed_counts(rows: list[dict], observed: dict) -> None:
    for row in rows:
        query_id = int(row["query_id"])
        distribution = row.get("distribution")
        ratio = str(row.get("target_ratio"))
        candidates = (
            (distribution, ratio, query_id), (ratio, query_id), query_id
        )
        value = next((observed[key] for key in candidates if key in observed), None)
        if value is None or int(row["actual_count"]) != int(value):
            raise ValueError(
                f"CountEligible recomputation differs from recorded count: "
                f"{distribution}/{ratio}/{query_id}"
            )


def read_attributes(path: Path) -> np.ndarray:
    with path.open("rb") as source:
        header = source.read(struct.calcsize("<IIQI"))
    magic, version, count, dimension = struct.unpack("<IIQI", header)
    if magic != ATTR_MAGIC or version != 1:
        raise ValueError(f"invalid ATTR file: {path}")
    values = np.fromfile(path, dtype="<i4", offset=len(header))
    if values.size != count * dimension:
        raise ValueError(f"ATTR shape mismatch: {path}")
    return values.reshape((count, dimension))


def read_ranges(path: Path) -> np.ndarray:
    with path.open("rb") as source:
        header = source.read(16)
    magic, version, count, dimension = struct.unpack("<IIII", header)
    if magic != RANGE_MAGIC or version != 1:
        raise ValueError(f"invalid RANGE file: {path}")
    values = np.fromfile(path, dtype="<i4", offset=16)
    if values.size != count * dimension * 2:
        raise ValueError(f"RANGE shape mismatch: {path}")
    return values.reshape((count, dimension, 2))


def recompute_selectivity(audit_root: Path, rows: list[dict]) -> dict:
    observed = {}
    for distribution in DISTRIBUTIONS:
        slug = SLUGS[distribution]
        attributes = read_attributes(
            audit_root / "workloads" / slug / "attributes.bin"
        )
        for path in sorted((audit_root / "workloads" / slug / "ranges").glob("*.bin")):
            ratio = "0.01" if "01pct" in path.name else (
                "0.08" if "08pct" in path.name else "0.64"
            )
            predicates = read_ranges(path)
            for query_id, bounds in enumerate(predicates):
                mask = np.ones(attributes.shape[0], dtype=bool)
                for dimension in range(attributes.shape[1]):
                    mask &= attributes[:, dimension] >= bounds[dimension, 0]
                    mask &= attributes[:, dimension] <= bounds[dimension, 1]
                observed[(distribution, ratio, query_id)] = int(mask.sum())
    assert_recomputed_counts(rows, observed)
    return {"status": "PASS", "predicate_count": len(observed)}


def a0_equality_audit(audit_root: Path) -> dict:
    comparisons = []
    for ratio in RATIOS:
        token = f"{int(round(float(ratio) * 100)):02d}pct"
        frozen_path = next(
            (audit_root / "frozen_formal_ranges").glob(f"*{token}*.bin")
        )
        frozen = read_ranges(frozen_path)
        frozen_hash = hashlib.sha256(frozen_path.read_bytes()).hexdigest()
        for distribution in DISTRIBUTIONS:
            path = next(
                (audit_root / "workloads" / SLUGS[distribution] / "ranges")
                .glob(f"*{token}*.bin")
            )
            generated = read_ranges(path)
            equal = generated.shape == frozen.shape and np.array_equal(
                generated[:, 0, :], frozen[:, 0, :]
            )
            if not equal:
                raise ValueError(
                    f"formal generated a0 differs from frozen a0: "
                    f"{distribution}/{ratio}"
                )
            comparisons.append({
                "distribution": distribution, "ratio": ratio,
                "query_count": generated.shape[0], "a0_equal": True,
                "frozen_range_sha256": frozen_hash,
                "generated_range_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            })
    return {
        "status": "PASS", "comparison_count": len(comparisons),
        "predicate_count": sum(row["query_count"] for row in comparisons),
        "comparisons": comparisons,
    }


def parse_jsonl(path: Path) -> list[dict]:
    records = []
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"invalid JSONL {path}:{line_number}") from error
            records.append(record)
    return records


def selected_validation_recall(selected: dict, trials: list[dict]) -> float:
    matches = [
        float(row["recall"]) for row in trials
        if row["method"] == selected["method"]
        and abs(float(row["range_ratio"]) - float(selected["range_ratio"])) < 1e-12
        and row["search_ef"] == selected["search_ef"]
        and row["candidate_pool_size"] == selected["candidate_pool_size"]
    ]
    if len(matches) != 3:
        raise ValueError("selected validation parameter lacks three trials")
    return statistics.median(matches)


def collect_child(
    root: Path, distribution: str, seed: int, method: str, commit: str,
    workload_identity: dict | None,
) -> tuple[list[dict], dict, list[dict], dict]:
    child = (
        root / "child_runs" / SLUGS[distribution]
        / f"seed_{seed}" / method
    )
    monitor_path = root / "monitoring" / (
        f"{SLUGS[distribution]}_seed_{seed}_{method}.json"
    )
    config = load_json(child / "run_config.json")
    workload = load_json(child / "workload" / "workload_manifest.json")
    monitor = load_json(monitor_path)
    if load_json(child / "completion_status.json").get("completion_status") != "SUCCESS":
        raise ValueError(f"child unsuccessful: {distribution}/{seed}/{method}")
    if (
        config.get("git_commit") != commit or config.get("dataset") != "sift100k"
        or config.get("repeat_seeds") != [seed] or config.get("methods") != [method]
    ):
        raise ValueError(f"child provenance mismatch: {distribution}/{seed}/{method}")
    if (
        monitor.get("paper_result_valid") is not True
        or monitor.get("resource_violation") is not False
    ):
        raise ValueError(f"resource monitor invalid: {distribution}/{seed}/{method}")
    identity = {
        "attrs_sha256": config.get("attrs_sha256"),
        "groundtruth_sha256": config.get("groundtruth_sha256"),
        "range_sha256": workload.get("range_sha256"),
        "test_query_ids": workload.get("test_query_ids"),
        "validation_query_ids": workload.get("validation_query_ids"),
        "range_generation_mode": workload.get("range_generation_mode"),
    }
    if identity["range_generation_mode"] != "distribution_matched":
        raise ValueError("Uniform/Zipf child did not use corrected query protocol")
    if workload_identity is not None and identity != workload_identity:
        raise ValueError(f"workload changed across method/seed: {distribution}")

    raw_path = child / "raw" / "repeat_01" / f"{method}.jsonl"
    records = parse_jsonl(raw_path)
    if any(
        record.get("git_commit") != commit or record.get("repeat_seed") != seed
        for record in records
    ):
        raise ValueError(f"raw provenance mismatch: {distribution}/{seed}/{method}")
    final_rows = load_csv(child / "aggregated" / "final_checkpoint_summary.csv")
    resource = unique(
        load_csv(child / "aggregated" / "resource_summary.csv"), method=method
    )
    selected_rows = load_csv(child / "tuning" / "selected_params.csv")
    trials = load_csv(child / "tuning" / "all_trials.csv")
    maintenance = [record for record in records if record["record_type"] == "maintenance"]
    build = unique(
        [record for record in records if record["record_type"] == "build"],
        method=method,
    )
    maintenance_ms = sum(float(record["total_maintenance_time_ms"])
                         for record in maintenance)
    index_size = float(build["initial_index_size_bytes"])
    promotions = []
    if method == "cell":
        promotions = reconstruct_promotion_events(records)
        final_diagnostic = unique(
            [record for record in records if record["record_type"] == "cell_diagnostics"],
            batch_index=15,
        )
        index_size = float(final_diagnostic["index_size_bytes"])

    output = []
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
        if (int(fixed["search_ef"]), int(fixed["candidate_pool_size"])) != (200, 100):
            raise ValueError("fixed-budget semantics changed")
        if (
            matched["search_ef"] != selected["search_ef"]
            or matched["candidate_pool_size"] != selected["candidate_pool_size"]
            or boolean(matched["target_reached"]) != boolean(selected["target_reached"])
        ):
            raise ValueError("test did not use validation-frozen parameters")
        achieved = finite(matched, "current_state_recall_median")
        output.append({
            "Distribution": distribution, "Theta": THETA[distribution],
            "RepeatSeed": seed, "Method": DISPLAY[method], "RangeRatio": ratio,
            "FixedBudgetSearchEf": 200, "FixedBudgetCandidatePoolSize": 100,
            "FixedBudgetRecall": finite(fixed, "current_state_recall_median"),
            "FixedBudgetQPS": finite(fixed, "query_qps_median"),
            "RecallMatchedSearchEf": int(selected["search_ef"]),
            "RecallMatchedCandidatePoolSize": int(selected["candidate_pool_size"]),
            "ValidationTargetReached": boolean(selected["target_reached"]),
            "ValidationRecall": selected_validation_recall(selected, trials),
            "RecallMatchedQPS": finite(matched, "query_qps_median"),
            "TestAchievedRecall": achieved,
            "TestRecallQualified": achieved >= TARGET_RECALL - TEST_TOLERANCE,
            "PeakRSSBytes": finite(resource, "peak_rss_kib_median") * 1024,
            "WallTimeSeconds": finite(resource, "end_to_end_time_s_median"),
            "MaintenanceTimeMs": maintenance_ms,
            "IndexSizeBytes": index_size,
            "AverageTouchedCells": (
                finite(matched, "avg_touched_cells_median") if method == "cell" else ""
            ),
            "FrozenExperimentCommit": commit,
            "AttrsSha256": identity["attrs_sha256"],
            "GroundTruthSha256": identity["groundtruth_sha256"],
        })
    resource_row = {
        "Distribution": distribution, "RepeatSeed": seed,
        "Method": DISPLAY[method],
        "PeakRSSBytes": finite(resource, "peak_rss_kib_median") * 1024,
        "WallTimeSeconds": finite(resource, "end_to_end_time_s_median"),
        "MaximumProcessGroupRSSBytes": monitor["maximum_process_group_rss_bytes"],
        "MinimumAvailableMemoryBytes": monitor["minimum_available_memory_bytes"],
        "SwapInDeltaPages": monitor["swap_in_delta_pages"],
        "SwapOutDeltaPages": monitor["swap_out_delta_pages"],
        "OOMDetected": monitor["oom_detected"],
        "ResidualProcessDetected": monitor["surviving_descendants_detected"],
        "ExitCode": monitor["child_exit_status"],
        "PaperResultValid": monitor["paper_result_valid"],
    }
    promotion_rows = []
    count = len(promotions)
    if promotions:
        promotion_rows = [{
            "Distribution": distribution, "RepeatSeed": seed,
            "ObservedPromotionCount": count, **event,
        } for event in promotions]
    else:
        promotion_rows = [{
            "Distribution": distribution, "RepeatSeed": seed,
            "ObservedPromotionCount": 0, "PromotionBatch": "",
            "PromotedCellId": "", "CellSizeBefore": "", "CellSizeAfter": "",
        }]
    return output, identity, promotion_rows, resource_row


def aggregate_per_run(rows: list[dict], repeats: int) -> tuple[list[dict], list[dict]]:
    fixed, matched = [], []
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["Distribution"], row["Method"], row["RangeRatio"])].append(row)
    for (distribution, method, ratio), group in sorted(grouped.items()):
        if len(group) != repeats:
            raise ValueError(
                f"repeat coverage mismatch: {distribution}/{method}/{ratio}"
            )
        common = {
            "Distribution": distribution, "Theta": THETA[distribution],
            "Method": method, "RangeRatio": ratio, "RepeatCount": repeats,
        }
        fixed.append({
            **common,
            **quartile_summary([row["FixedBudgetRecall"] for row in group],
                               "FixedBudgetRecall"),
            **quartile_summary([row["FixedBudgetQPS"] for row in group],
                               "FixedBudgetQPS"),
            **quartile_summary([row["MaintenanceTimeMs"] for row in group],
                               "MaintenanceTimeMs"),
            **quartile_summary([row["IndexSizeBytes"] for row in group],
                               "IndexSizeBytes"),
        })
        matched.append({
            **common, "TargetRecall": TARGET_RECALL,
            "TestRecallTolerance": TEST_TOLERANCE,
            "TestQualifiedCount": sum(boolean(row["TestRecallQualified"])
                                      for row in group),
            **quartile_summary([row["RecallMatchedQPS"] for row in group],
                               "RecallMatchedQPS"),
            **quartile_summary([row["TestAchievedRecall"] for row in group],
                               "TestAchievedRecall"),
            **quartile_summary([row["PeakRSSBytes"] for row in group],
                               "PeakRSSBytes"),
            **quartile_summary([row["MaintenanceTimeMs"] for row in group],
                               "MaintenanceTimeMs"),
            **quartile_summary([row["IndexSizeBytes"] for row in group],
                               "IndexSizeBytes"),
            "SelectedParametersPerSeed": json.dumps({
                str(row["RepeatSeed"]): {
                    "search_ef": row["RecallMatchedSearchEf"],
                    "candidate_pool_size": row["RecallMatchedCandidatePoolSize"],
                } for row in group
            }, sort_keys=True, separators=(",", ":")),
        })
    return fixed, matched


def qualification_rows(per_run: list[dict], repeats: int) -> list[dict]:
    output = []
    observed_distributions = [
        distribution for distribution in DISTRIBUTIONS
        if any(row["Distribution"] == distribution for row in per_run)
    ]
    for distribution in observed_distributions:
        for ratio in RATIOS:
            median_rows = []
            for method in (DISPLAY[value] for value in METHODS):
                group = [row for row in per_run if (
                    row["Distribution"] == distribution
                    and row["RangeRatio"] == ratio and row["Method"] == method
                )]
                qualified_count = sum(boolean(row["TestRecallQualified"])
                                      for row in group)
                median_rows.append({
                    "Method": method,
                    "QueryQPS": statistics.median(
                        float(row["RecallMatchedQPS"]) for row in group
                    ),
                    "TestRecallQualified": qualified_count == repeats,
                    "TestQualifiedCount": qualified_count,
                })
            winner = strict_winner(median_rows)
            for row in median_rows:
                output.append({
                    "Distribution": distribution, "RangeRatio": ratio,
                    "Method": row["Method"], "RepeatCount": repeats,
                    "TestQualifiedCount": row["TestQualifiedCount"],
                    "StableQualified": row["TestRecallQualified"],
                    **winner,
                })
    return output


def workload_diagnostics(audit_root: Path) -> list[dict]:
    occupancy = [row for row in load_csv(
        audit_root / "cell_occupancy_summary.csv"
    ) if row["stage"] == "final_100k"]
    details = load_csv(audit_root / "query_selectivity_details.csv")
    grouped = defaultdict(list)
    for row in details:
        if int(row["query_id"]) < 1000:
            grouped[(row["distribution"], row["target_ratio"])].append(row)
    output = []
    for distribution in DISTRIBUTIONS:
        occupancy_row = unique(occupancy, distribution=distribution)
        for ratio in RATIOS:
            group = grouped[(distribution, ratio)]
            logical = quartile_summary(
                [float(row["logical_cells_intersected"]) for row in group]
            )
            nonempty = quartile_summary(
                [float(row["nonempty_cells_intersected"]) for row in group]
            )
            output.append({
                "distribution": distribution, "theta": THETA[distribution],
                "ratio": ratio,
                "largest_cell_share": occupancy_row["largest_cell_share"],
                "occupancy_cv": occupancy_row["coefficient_of_variation"],
                "gini": occupancy_row["gini"],
                "median_touched_logical_cells": logical["Median"],
                "median_touched_nonempty_cells": nonempty["Median"],
            })
    return output


def robustness_rows(
    fixed: list[dict], matched: list[dict], qualifications: list[dict],
    diagnostics: list[dict], promotion_rows: list[dict], repeats: int,
) -> list[dict]:
    output = []
    observed_distributions = [
        distribution for distribution in DISTRIBUTIONS
        if any(row["Distribution"] == distribution for row in matched)
    ]
    for distribution in observed_distributions:
        promotion_counts = [
            int(row["ObservedPromotionCount"]) for row in promotion_rows
            if row["Distribution"] == distribution
        ]
        promotion_count = max(promotion_counts) if promotion_counts else 0
        for ratio in RATIOS:
            diag = unique(diagnostics, distribution=distribution, ratio=ratio)
            methods = {
                row["Method"]: row for row in matched
                if row["Distribution"] == distribution and row["RangeRatio"] == ratio
            }
            cell_fixed = unique(
                fixed, Distribution=distribution, RangeRatio=ratio,
                Method="Cell-DSG",
            )
            qualification = unique(
                qualifications, Distribution=distribution, RangeRatio=ratio,
                Method="Cell-DSG",
            )
            output.append({
                "distribution": distribution, "theta": THETA[distribution],
                "largest_cell_share": diag["largest_cell_share"],
                "occupancy_cv": diag["occupancy_cv"], "gini": diag["gini"],
                "ratio": ratio,
                "Cell-DSG matched-QPS median": methods["Cell-DSG"]["RecallMatchedQPSMedian"],
                "Cell-DSG matched-QPS IQR": methods["Cell-DSG"]["RecallMatchedQPSIQR"],
                "HNSW-PF matched-QPS median": methods["HNSW-PF"]["RecallMatchedQPSMedian"],
                "Primary-DSG matched-QPS median": methods["Primary-DSG"]["RecallMatchedQPSMedian"],
                "WinFilter-P1 matched-QPS median": methods["WinFilter-P1"]["RecallMatchedQPSMedian"],
                "strongest qualified method": qualification["strict_winner"],
                "Cell-DSG speedup": qualification[
                    "CellDSG_speedup_vs_strongest_qualified_baseline"
                ],
                "Cell-DSG fixed recall": cell_fixed["FixedBudgetRecallMedian"],
                "touched_cells_median": diag["median_touched_logical_cells"],
                "touched_nonempty_cells_median": diag[
                    "median_touched_nonempty_cells"
                ],
                "ObservedPromotionCount": promotion_count,
                "RepeatCount": repeats,
            })
    return output


def checksum_tree(root: Path) -> dict[str, str]:
    result = {}
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.name not in ("checksums.json", "completion_status.json"):
            digest = hashlib.sha256()
            with path.open("rb") as source:
                for chunk in iter(lambda: source.read(1024 * 1024), b""):
                    digest.update(chunk)
            result[str(path.relative_to(root)).replace("\\", "/")] = digest.hexdigest()
    return result


def run(mode: str, root: Path) -> None:
    manifest = load_json(root / "manifest.json")
    commit = manifest["frozen_experiment_commit"]
    repeats = 1 if mode == "pilot" else 5
    distributions = ("Zipf-0.75",) if mode == "pilot" else DISTRIBUTIONS
    seeds = (2025,) if mode == "pilot" else SEEDS
    expected_children = len(distributions) * len(seeds) * len(METHODS)
    if manifest.get("expected_child_count") != expected_children:
        raise ValueError("top-level child count mismatch")
    audit_root = root / "workload_audit"
    split_audit = load_json(root / "query_split_audit.json")
    if split_audit.get("status") != "PASS":
        raise ValueError("query split leakage audit failed")
    selectivity_details = load_csv(audit_root / "query_selectivity_details.csv")
    selected_details = [
        row for row in selectivity_details if row["distribution"] in distributions
    ]
    selectivity = selectivity_summary(selected_details)
    recomputation = recompute_selectivity(
        audit_root,
        [row for row in selectivity_details if row["distribution"] in distributions],
    )
    a0_audit = a0_equality_audit(audit_root)

    per_run = []
    promotions = []
    resources = []
    workload_identity = {}
    for distribution in distributions:
        for seed in seeds:
            for method in METHODS:
                records, identity, promotion, resource = collect_child(
                    root, distribution, seed, method, commit,
                    workload_identity.get(distribution),
                )
                workload_identity.setdefault(distribution, identity)
                per_run.extend(records)
                resources.append(resource)
                if method == "cell":
                    promotions.extend(promotion)
    if len(per_run) != expected_children * 3:
        raise ValueError("per-run ratio coverage mismatch")
    fixed, matched = aggregate_per_run(per_run, repeats)
    qualifications = qualification_rows(per_run, repeats)
    diagnostics = [row for row in workload_diagnostics(audit_root)
                   if row["distribution"] in distributions]
    robustness = robustness_rows(
        fixed, matched, qualifications, diagnostics, promotions, repeats
    )
    resource_aggregate = []
    grouped_resources = defaultdict(list)
    for row in resources:
        grouped_resources[(row["Distribution"], row["Method"])].append(row)
    for (distribution, method), group in sorted(grouped_resources.items()):
        resource_aggregate.append({
            "Distribution": distribution, "Method": method,
            **quartile_summary([row["PeakRSSBytes"] for row in group], "PeakRSSBytes"),
            **quartile_summary([row["WallTimeSeconds"] for row in group], "WallTimeSeconds"),
            "SwapFailureCount": sum(
                int(row["SwapInDeltaPages"]) > 0 or int(row["SwapOutDeltaPages"]) > 0
                for row in group
            ),
            "OOMFailureCount": sum(boolean(row["OOMDetected"]) for row in group),
            "ResidualProcessFailureCount": sum(
                boolean(row["ResidualProcessDetected"]) for row in group
            ),
        })

    write_csv(root / "per_run_results.csv", per_run)
    write_csv(root / "fixed_budget_results.csv", fixed)
    write_csv(root / "recall_matched_results.csv", matched)
    write_csv(root / "aggregate_results.csv", [
        {"Protocol": "fixed", **row} for row in fixed
    ] + [
        {"Protocol": "recall_matched", **row} for row in matched
    ])
    write_csv(root / "qualification_summary.csv", qualifications)
    write_csv(root / "resource_summary.csv", resource_aggregate)
    write_csv(root / "resource_per_run.csv", resources)
    write_csv(root / "promotion_observed.csv", promotions)
    write_csv(root / "distribution_diagnostics.csv", diagnostics)
    write_csv(root / "query_selectivity_summary.csv", selectivity)
    write_csv(root / "distribution_robustness_summary.csv", robustness)
    atomic_json(root / "a0_equality_audit.json", a0_audit)
    atomic_json(root / "selectivity_recomputation_audit.json", recomputation)

    plotter = Path(__file__).with_name("plot_distribution_formal.py")
    completed = subprocess.run(
        [sys.executable, str(plotter), "--result-root", str(root)],
        check=False,
    )
    if completed.returncode:
        raise ValueError("Phase 8 diagnostic plot generation failed")
    (root / "README.md").write_text(
        "# Phase 8 controlled distribution benchmark\n\n"
        f"Completion scope: **{mode}**. Dataset: SIFT-100K. "
        f"Validated child runs: {expected_children}.\n\n"
        "Uniform and three controlled Zipfian synthetic attribute conditions "
        "use corrected distribution-matched contiguous predicates while "
        "preserving frozen formal-002 a0 bounds. Parameter selection uses only "
        "200 validation queries; reported test metrics use 1000 disjoint queries. "
        "Performance changes together with the induced occupancy and routing "
        "pattern; these results do not establish a sole causal mechanism and do "
        "not constitute real-metadata validation.\n",
        encoding="utf-8",
    )
    manifest.update({
        "actual_child_count": expected_children,
        "successful_child_count": expected_children,
        "failed_child_count": 0,
        "aggregate_status": "SUCCESS",
        "selectivity_recomputation_status": "PASS",
        "a0_equality_status": "PASS",
        "uniform_phase8_child_process_assertion": (
            "PASS" if mode == "formal" else "NOT_IN_PILOT_SCOPE"
        ),
    })
    atomic_json(root / "manifest.json", manifest)
    atomic_json(root / "checksums.json", checksum_tree(root))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("pilot", "formal"), required=True)
    parser.add_argument("--result-root", type=Path, required=True)
    args = parser.parse_args()
    try:
        run(args.mode, args.result_root)
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
