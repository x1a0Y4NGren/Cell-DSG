#!/usr/bin/env python3
"""Strict Phase 6.1 raw JSONL validator and atomic collector."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import tempfile
from decimal import Decimal, InvalidOperation
from pathlib import Path

ALL_METHODS = (
    "cell", "hnsw", "primary", "winfilter-p1", "winfilter-p3", "winfilter-p5"
)
RATIOS = (Decimal("0.01"), Decimal("0.08"), Decimal("0.64"))
BUDGETS = ("fixed", "recall_matched")

BUILD_FIELDS = {
    "record_type", "method", "repeat", "initial_size", "build_time_ms",
    "initial_index_size_bytes",
}
MAINTENANCE_FIELDS = {
    "record_type", "method", "repeat", "batch_index", "current_size",
    "inserted_count", "rebuilt", "insert_time_ms", "rebuild_time_ms",
    "delta_append_time_ms", "total_maintenance_time_ms",
    "brute_to_dsg_transition_count", "delta_buffer_size", "rebuild_count",
}
QUERY_FIELDS = {
    "record_type", "method", "repeat", "batch_index", "current_size",
    "last_rebuilt_size", "range_ratio", "budget_mode", "query_mode",
    "search_ef", "candidate_pool_size", "target_reached", "query_count",
    "query_time_ms", "query_qps", "current_state_recall",
    "snapshot_index_recall", "complete_query_ratio",
    "legacy_complete_query_ratio", "incomplete_query_count",
    "legacy_incomplete_query_count", "avg_candidate_count",
    "avg_returned_count", "visible_data_ratio", "freshness_loss",
    "current_gt_new_item_fraction", "new_item_hit_ratio",
    "delta_scanned_labels", "delta_scan_time_ms",
    "avg_candidates", "candidates_p50", "candidates_p90",
    "avg_touched_cells", "touched_cells_p50", "touched_cells_p90",
}
CELL_DIAGNOSTIC_FIELDS = {
    "record_type", "method", "repeat", "batch_index", "current_size",
    "total_cells", "non_empty_cells", "dsg_cells", "exact_list_cells",
    "average_cell_size", "minimum_cell_size", "maximum_cell_size",
    "cell_size_p50", "cell_size_p90", "cell_size_p99",
    "brute_to_dsg_transition_count", "index_size_bytes",
    "indexed_label_count", "cell_occupancy",
}
CELL_OCCUPANCY_FIELDS = {"cell_id", "cell_size", "representation"}
ALL_FIELDS = tuple(
    ["record_type", "method", "repeat", "repeat_seed", "git_commit",
     "batch_index", "current_size"]
    + sorted((BUILD_FIELDS | MAINTENANCE_FIELDS | QUERY_FIELDS |
              CELL_DIAGNOSTIC_FIELDS)
             - {"record_type", "method", "repeat", "batch_index", "current_size"})
)


def fail(message: str) -> None:
    raise ValueError(message)


def exact_keys(record: dict, expected: set[str], context: str) -> None:
    if set(record) != expected:
        fail(f"{context} fields mismatch")


def integer(value, name: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        fail(f"invalid {name}")
    return value


def number(value, name: str, minimum: Decimal | None = Decimal("0")) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        fail(f"invalid {name}")
    try:
        parsed = Decimal(str(value))
    except InvalidOperation:
        fail(f"malformed {name}")
    if not parsed.is_finite() or (minimum is not None and parsed < minimum):
        fail(f"invalid {name}")
    return parsed


def quality(value, name: str) -> Decimal:
    parsed = number(value, name)
    if parsed > 1:
        fail(f"{name} exceeds one")
    return parsed


def load_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        fail(f"JSON root is not an object: {path}")
    return value


def load_selected(
    path: Path, required_methods: tuple[str, ...]
) -> dict[tuple[str, Decimal], tuple[int, int, bool]]:
    result = {}
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        expected = (
            "method", "range_ratio", "search_ef",
            "candidate_pool_size", "target_reached",
        )
        if tuple(reader.fieldnames or ()) != expected:
            fail("selected parameter header mismatch")
        for row in reader:
            method = row["method"]
            ratio = Decimal(row["range_ratio"])
            target_text = row["target_reached"]
            if method not in required_methods:
                fail("unknown selected method")
            if ratio not in RATIOS or target_text not in ("true", "false"):
                fail("invalid selected parameter row")
            key = (method, ratio)
            if key in result:
                fail("duplicate selected parameter")
            result[key] = (
                int(row["search_ef"]),
                int(row["candidate_pool_size"]),
                target_text == "true",
            )
    expected = {
        (method, ratio) for method in required_methods for ratio in RATIOS
    }
    if set(result) != expected:
        fail("selected parameter grid is incomplete")
    return result


def base_method(method: str) -> str:
    return "winfilter" if method.startswith("winfilter-") else method


def expected_query_modes(method: str) -> tuple[str, ...]:
    if method in ("cell", "hnsw", "primary"):
        return ("current",)
    if method == "winfilter-p1":
        return ("fresh",)
    return ("stale", "delta")


def validate_methods(value) -> tuple[str, ...]:
    if not isinstance(value, list) or not value:
        fail("configured method list is empty or malformed")
    if any(not isinstance(method, str) or method not in ALL_METHODS for method in value):
        fail("configured method list contains an unsupported method")
    if len(set(value)) != len(value):
        fail("configured method list contains duplicates")
    return tuple(value)


def require_sha256(value, name: str) -> None:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        fail(f"invalid {name}")


def read_records(path: Path) -> list[dict]:
    records = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                fail(f"malformed JSON at {path}:{line_number}: {error}")
            if not isinstance(record, dict):
                fail(f"record is not an object at {path}:{line_number}")
            records.append(record)
    if not records:
        fail(f"empty method log: {path}")
    return records


def validate_cell_diagnostics(
    record: dict, method: str, repeat: int, checkpoints: tuple[int, ...],
    provenance_fields: set[str],
) -> tuple[int, int]:
    exact_keys(
        record, CELL_DIAGNOSTIC_FIELDS | provenance_fields, "cell diagnostics"
    )
    if method != "cell" or record["method"] != method or record["repeat"] != repeat:
        fail("cell diagnostics appeared on a non-Cell method or wrong repeat")
    batch = integer(record["batch_index"], "diagnostic batch")
    if batch >= len(checkpoints) or record["current_size"] != checkpoints[batch]:
        fail("cell diagnostic stage is outside checkpoint schedule")
    total = integer(record["total_cells"], "total_cells", 1)
    non_empty = integer(record["non_empty_cells"], "non_empty_cells")
    dsg = integer(record["dsg_cells"], "dsg_cells")
    exact = integer(record["exact_list_cells"], "exact_list_cells")
    if non_empty > total or dsg + exact != non_empty:
        fail("cell diagnostic representation counts are inconsistent")
    indexed = integer(record["indexed_label_count"], "indexed_label_count")
    if indexed != checkpoints[batch]:
        fail("cell diagnostic indexed count mismatch")
    minimum = integer(record["minimum_cell_size"], "minimum_cell_size")
    maximum = integer(record["maximum_cell_size"], "maximum_cell_size")
    average = number(record["average_cell_size"], "average_cell_size")
    p50 = number(record["cell_size_p50"], "cell_size_p50")
    p90 = number(record["cell_size_p90"], "cell_size_p90")
    p99 = number(record["cell_size_p99"], "cell_size_p99")
    if not (Decimal(minimum) <= p50 <= p90 <= p99 <= Decimal(maximum)):
        fail("cell diagnostic percentiles are not monotonic")
    integer(record["brute_to_dsg_transition_count"], "transition count")
    integer(record["index_size_bytes"], "index_size_bytes", 1)
    occupancy = record["cell_occupancy"]
    if not isinstance(occupancy, list) or len(occupancy) != total:
        fail("cell occupancy does not include every logical cell")
    sizes = []
    representations = {"empty": 0, "exact_list": 0, "dsg": 0}
    for expected_id, cell in enumerate(occupancy):
        if not isinstance(cell, dict):
            fail("cell occupancy entry is not an object")
        exact_keys(cell, CELL_OCCUPANCY_FIELDS, "cell occupancy")
        if integer(cell["cell_id"], "cell_id") != expected_id:
            fail("cell occupancy IDs are missing, duplicated, or unsorted")
        size = integer(cell["cell_size"], "cell_size")
        representation = cell["representation"]
        if representation not in representations:
            fail("unknown cell representation")
        if (size == 0) != (representation == "empty"):
            fail("empty cell representation disagrees with size")
        representations[representation] += 1
        sizes.append(size)
    if sum(sizes) != indexed:
        fail("cell occupancy sizes disagree with indexed count")
    if (
        representations["dsg"] != dsg
        or representations["exact_list"] != exact
        or representations["empty"] != total - non_empty
    ):
        fail("cell occupancy representations disagree with summary")
    if min(sizes) != minimum or max(sizes) != maximum:
        fail("cell occupancy extrema disagree with summary")
    expected_average = Decimal(indexed) / Decimal(total)
    if abs(average - expected_average) > Decimal("1e-9"):
        fail("cell occupancy average disagrees with indexed count")
    return batch, integer(
        record["brute_to_dsg_transition_count"], "transition count"
    )


def validate(config: dict, raw_dir: Path, selected_path: Path) -> list[dict]:
    expected_config_fields = {
        "format_version", "git_commit", "repeat_seeds", "methods",
        "result_schema_version", "dataset", "query_split_sha256",
        "workload_manifest_sha256",
        "initial_size", "batch_size", "final_size", "checkpoint_sizes",
        "range_ratios", "budget_modes", "test_query_count",
        "fixed_search_ef", "fixed_candidate_pool_size",
        "dataset_sha256", "query_sha256", "attrs_sha256",
        "initial_sha256", "remaining_sha256", "groundtruth_sha256",
    }
    provenance_config_fields = {
        "raw_record_git_commit", "raw_record_repeat_seeds"
    }
    configured_provenance = set(config) & provenance_config_fields
    if configured_provenance not in (set(), provenance_config_fields):
        fail("incomplete raw record provenance configuration")
    if (set(config) - configured_provenance != expected_config_fields
            or config["format_version"] != 2):
        fail("run_config fields or version mismatch")
    if config["result_schema_version"] != "phase7-online-v1":
        fail("result schema version mismatch")
    if not isinstance(config["dataset"], str) or not config["dataset"]:
        fail("dataset identity is empty")
    methods = validate_methods(config["methods"])
    provenance_fields: set[str] = set()
    if configured_provenance:
        expected_commit = config["raw_record_git_commit"]
        expected_repeat_seeds = config["raw_record_repeat_seeds"]
        if (not isinstance(expected_commit, str) or len(expected_commit) != 40
                or any(character not in "0123456789abcdef"
                       for character in expected_commit)):
            fail("invalid raw record git commit")
        if (not isinstance(expected_repeat_seeds, list)
                or not expected_repeat_seeds
                or any(isinstance(seed, bool) or not isinstance(seed, int)
                       or seed < 0 for seed in expected_repeat_seeds)):
            fail("invalid raw record repeat seeds")
        provenance_fields = {"git_commit", "repeat_seed"}
    repeat_seeds = config["repeat_seeds"]
    if not isinstance(repeat_seeds, list) or not repeat_seeds:
        fail("repeat seed list is empty")
    if any(not isinstance(seed, int) or seed < 0 for seed in repeat_seeds):
        fail("invalid repeat seed")
    initial = integer(config["initial_size"], "initial_size", 1)
    batch_size = integer(config["batch_size"], "batch_size", 1)
    final_size = integer(config["final_size"], "final_size", 1)
    checkpoints = tuple(config["checkpoint_sizes"])
    if checkpoints != tuple(range(initial, final_size + 1, batch_size)):
        fail("checkpoint schedule mismatch")
    if tuple(Decimal(str(value)) for value in config["range_ratios"]) != RATIOS:
        fail("range ratio grid mismatch")
    if tuple(config["budget_modes"]) != BUDGETS:
        fail("budget mode grid mismatch")
    query_count = integer(config["test_query_count"], "test_query_count", 1)
    fixed_ef = integer(config["fixed_search_ef"], "fixed_search_ef", 1)
    fixed_pool = integer(
        config["fixed_candidate_pool_size"],
        "fixed_candidate_pool_size", 1,
    )
    for field in (
        "dataset_sha256", "query_sha256", "attrs_sha256",
        "initial_sha256", "remaining_sha256", "groundtruth_sha256",
        "query_split_sha256", "workload_manifest_sha256",
    ):
        require_sha256(config[field], field)
    required_base_methods = tuple(dict.fromkeys(base_method(method) for method in methods))
    selected = load_selected(selected_path, required_base_methods)
    all_records: list[dict] = []

    if provenance_fields and expected_repeat_seeds != repeat_seeds:
        fail("raw record repeat seeds disagree with run repeats")
    for repeat, repeat_seed in enumerate(repeat_seeds, 1):
        repeat_dir = raw_dir / f"repeat_{repeat:02d}"
        observed_methods = {path.stem for path in repeat_dir.glob("*.jsonl")}
        if observed_methods != set(methods):
            fail("raw method coverage does not match configured methods")
        for method in methods:
            path = repeat_dir / f"{method}.jsonl"
            if not path.is_file():
                fail(f"missing method log: {path}")
            manifest_path = Path(str(path) + ".manifest.json")
            if not manifest_path.is_file():
                fail(f"missing method manifest: {manifest_path}")
            manifest = load_json(manifest_path)
            expected_manifest_fields = {
                "method", "repeat", "output_sha256", "dataset_sha256",
                "query_sha256", "attrs_sha256", "initial_sha256",
                "remaining_sha256", "groundtruth_sha256",
            } | provenance_fields
            if set(manifest) != expected_manifest_fields:
                fail("method manifest fields mismatch")
            if manifest.get("method") != method or manifest.get("repeat") != repeat:
                fail("method manifest identity mismatch")
            if provenance_fields and (
                manifest["git_commit"] != expected_commit
                or manifest["repeat_seed"] != repeat_seed
            ):
                fail("method manifest provenance mismatch")
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if manifest["output_sha256"] != digest:
                fail("method output SHA-256 mismatch")
            for field in (
                "dataset_sha256", "query_sha256", "attrs_sha256",
                "initial_sha256", "remaining_sha256", "groundtruth_sha256",
            ):
                if manifest[field] != config[field]:
                    fail(f"method manifest {field} mismatch")
            records = read_records(path)
            build_keys = set()
            maintenance_keys = set()
            query_keys = set()
            diagnostic_stages: dict[int, int] = {}
            rebuild_count = 1 if method.startswith("winfilter-") else 0
            last_rebuilt = initial
            for record in records:
                if provenance_fields and (
                    record.get("git_commit") != expected_commit
                    or record.get("repeat_seed") != repeat_seed
                ):
                    fail("raw record provenance mismatch")
                kind = record.get("record_type")
                if kind == "build":
                    exact_keys(record, BUILD_FIELDS | provenance_fields, "build")
                    key = (method, repeat)
                    if key in build_keys:
                        fail("duplicate build record")
                    build_keys.add(key)
                    if record["method"] != method or record["repeat"] != repeat:
                        fail("build identity mismatch")
                    if integer(record["initial_size"], "build initial") != initial:
                        fail("build initial size mismatch")
                    number(record["build_time_ms"], "build_time_ms")
                    integer(record["initial_index_size_bytes"], "index size")
                elif kind == "maintenance":
                    exact_keys(
                        record, MAINTENANCE_FIELDS | provenance_fields,
                        "maintenance",
                    )
                    batch = integer(record["batch_index"], "batch_index", 1)
                    if batch >= len(checkpoints):
                        fail("maintenance batch outside schedule")
                    key = (method, repeat, batch)
                    if key in maintenance_keys:
                        fail("duplicate maintenance record")
                    maintenance_keys.add(key)
                    current = checkpoints[batch]
                    if record["method"] != method or record["repeat"] != repeat:
                        fail("maintenance identity mismatch")
                    if record["current_size"] != current:
                        fail("maintenance current size mismatch")
                    if record["inserted_count"] != batch_size:
                        fail("maintenance inserted count mismatch")
                    for field in (
                        "insert_time_ms", "rebuild_time_ms",
                        "delta_append_time_ms", "total_maintenance_time_ms",
                    ):
                        number(record[field], field)
                    integer(record["brute_to_dsg_transition_count"], "transition")
                    delta_size = integer(record["delta_buffer_size"], "delta size")
                    observed_rebuild_count = integer(
                        record["rebuild_count"], "rebuild_count"
                    )
                    if method.startswith("winfilter-"):
                        period = int(method[-1])
                        should_rebuild = batch % period == 0
                        if record["rebuilt"] is not should_rebuild:
                            fail("WinFilter rebuild trigger mismatch")
                        if should_rebuild:
                            rebuild_count += 1
                            last_rebuilt = current
                        expected_delta = 0 if should_rebuild else current-last_rebuilt
                        if delta_size != expected_delta:
                            fail("WinFilter delta size mismatch")
                        if observed_rebuild_count != rebuild_count:
                            fail("WinFilter rebuild count mismatch")
                    elif record["rebuilt"] is not False or delta_size != 0:
                        fail("incremental maintenance semantics mismatch")
                elif kind == "query":
                    exact_keys(record, QUERY_FIELDS | provenance_fields, "query")
                    batch = integer(record["batch_index"], "query batch")
                    if batch >= len(checkpoints):
                        fail("query batch outside schedule")
                    current = checkpoints[batch]
                    ratio = Decimal(str(record["range_ratio"]))
                    budget = record["budget_mode"]
                    mode = record["query_mode"]
                    key = (method, repeat, batch, ratio, budget, mode)
                    if key in query_keys:
                        fail("duplicate query record")
                    query_keys.add(key)
                    if record["method"] != method or record["repeat"] != repeat:
                        fail("query identity mismatch")
                    if ratio not in RATIOS or budget not in BUDGETS:
                        fail("unexpected query ratio or budget")
                    if mode not in expected_query_modes(method):
                        fail("unexpected query mode")
                    if record["current_size"] != current:
                        fail("query current size mismatch")
                    if record["query_count"] != query_count:
                        fail("query count mismatch")
                    ef = integer(record["search_ef"], "query ef", 1)
                    pool = integer(record["candidate_pool_size"], "query pool", 1)
                    if budget == "fixed":
                        if (ef, pool) != (fixed_ef, fixed_pool):
                            fail("fixed budget mismatch")
                    else:
                        expected = selected[(base_method(method), ratio)]
                        if (ef, pool, record["target_reached"]) != expected:
                            fail("matched budget mismatch")
                    for field in (
                        "query_time_ms", "query_qps", "avg_candidate_count",
                        "avg_returned_count", "visible_data_ratio",
                        "current_gt_new_item_fraction", "delta_scan_time_ms",
                    ):
                        number(record[field], field)
                    for field in (
                        "current_state_recall", "snapshot_index_recall",
                        "complete_query_ratio", "legacy_complete_query_ratio",
                    ):
                        quality(record[field], field)
                    number(record["freshness_loss"], "freshness_loss", None)
                    new_hit = record["new_item_hit_ratio"]
                    if new_hit is not None:
                        quality(new_hit, "new_item_hit_ratio")
                    for field in (
                        "incomplete_query_count",
                        "legacy_incomplete_query_count",
                    ):
                        if integer(record[field], field) > query_count:
                            fail(f"{field} exceeds query count")
                    scanned = integer(
                        record["delta_scanned_labels"], "delta scanned labels"
                    )
                    if mode != "delta" and scanned != 0:
                        fail("non-delta query scanned delta labels")
                    candidate_average = number(
                        record["avg_candidates"], "avg_candidates"
                    )
                    if candidate_average != number(
                        record["avg_candidate_count"], "avg_candidate_count"
                    ):
                        fail("candidate averages disagree")
                    candidate_p50 = number(
                        record["candidates_p50"], "candidates_p50"
                    )
                    candidate_p90 = number(
                        record["candidates_p90"], "candidates_p90"
                    )
                    if candidate_p50 > candidate_p90:
                        fail("candidate percentiles are not monotonic")
                    touched = (
                        record["avg_touched_cells"],
                        record["touched_cells_p50"],
                        record["touched_cells_p90"],
                    )
                    if method == "cell":
                        if any(value is None for value in touched):
                            fail("Cell query is missing touched-cell metrics")
                        touched_average, touched_p50, touched_p90 = (
                            number(value, "touched-cell metric") for value in touched
                        )
                        if touched_p50 > touched_p90:
                            fail("touched-cell percentiles are not monotonic")
                        if touched_average < 0:
                            fail("invalid touched-cell average")
                    elif any(value is not None for value in touched):
                        fail("non-Cell query has touched-cell metrics")
                elif kind == "cell_diagnostics":
                    batch, transitions = validate_cell_diagnostics(
                        record, method, repeat, checkpoints, provenance_fields
                    )
                    if batch in diagnostic_stages:
                        fail("duplicate Cell diagnostic stage")
                    diagnostic_stages[batch] = transitions
                else:
                    fail("unknown record type")
            if len(build_keys) != 1:
                fail("method does not have exactly one build")
            if len(maintenance_keys) != len(checkpoints)-1:
                fail("maintenance grid is incomplete")
            expected_query_count = (
                len(checkpoints) * len(RATIOS) * len(BUDGETS)
                * len(expected_query_modes(method))
            )
            if len(query_keys) != expected_query_count:
                fail("query grid is incomplete")
            if method == "cell":
                if set(diagnostic_stages) != set(range(len(checkpoints))):
                    fail("Cell diagnostic stage coverage is incomplete")
                transition_counts = [
                    diagnostic_stages[batch] for batch in range(len(checkpoints))
                ]
                if transition_counts != sorted(transition_counts):
                    fail("Cell transition count decreased across stages")
            elif diagnostic_stages:
                fail("non-Cell method has diagnostics")
            all_records.extend(records)
    return all_records


def atomic_collect(records: list[dict], output_csv: Path, output_jsonl: Path) -> None:
    if output_csv.parent != output_jsonl.parent:
        fail("collector outputs must share one directory")
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    csv_fd, csv_name = tempfile.mkstemp(
        prefix=output_csv.name + ".tmp.", dir=output_csv.parent
    )
    json_fd, json_name = tempfile.mkstemp(
        prefix=output_jsonl.name + ".tmp.", dir=output_jsonl.parent
    )
    os.close(csv_fd)
    os.close(json_fd)
    csv_temp, json_temp = Path(csv_name), Path(json_name)
    try:
        with csv_temp.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=ALL_FIELDS)
            writer.writeheader()
            for record in records:
                writer.writerow(
                    {
                        field: (
                            json.dumps(record[field], separators=(",", ":"))
                            if isinstance(record.get(field), (dict, list))
                            else record.get(field, "")
                        )
                        for field in ALL_FIELDS
                    }
                )
        with json_temp.open("w", encoding="utf-8") as handle:
            for record in records:
                handle.write(
                    json.dumps(record, sort_keys=True, separators=(",", ":"))
                    + "\n"
                )
        os.replace(csv_temp, output_csv)
        os.replace(json_temp, output_jsonl)
    except Exception:
        csv_temp.unlink(missing_ok=True)
        json_temp.unlink(missing_ok=True)
        raise


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-config", type=Path, required=True)
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--selected-params", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--output-jsonl", type=Path, required=True)
    args = parser.parse_args()
    try:
        config = load_json(args.run_config)
        records = validate(config, args.raw_dir, args.selected_params)
        atomic_collect(records, args.output_csv, args.output_jsonl)
    except (OSError, ValueError, json.JSONDecodeError) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
