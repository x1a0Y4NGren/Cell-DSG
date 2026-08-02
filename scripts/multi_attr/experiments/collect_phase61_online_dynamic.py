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

METHODS = (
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
}
ALL_FIELDS = tuple(
    ["record_type", "method", "repeat", "batch_index", "current_size"]
    + sorted((BUILD_FIELDS | MAINTENANCE_FIELDS | QUERY_FIELDS)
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


def load_selected(path: Path) -> dict[tuple[str, Decimal], tuple[int, int, bool]]:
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
            if method not in ("cell", "hnsw", "primary", "winfilter"):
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
    if len(result) != 12:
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


def validate(config: dict, raw_dir: Path, selected_path: Path) -> list[dict]:
    expected_config_fields = {
        "format_version", "git_commit", "repeat_seeds", "methods",
        "initial_size", "batch_size", "final_size", "checkpoint_sizes",
        "range_ratios", "budget_modes", "test_query_count",
        "fixed_search_ef", "fixed_candidate_pool_size",
        "dataset_sha256", "query_sha256", "attrs_sha256",
        "initial_sha256", "remaining_sha256", "groundtruth_sha256",
    }
    if set(config) != expected_config_fields or config["format_version"] != 1:
        fail("run_config fields or version mismatch")
    methods = tuple(config["methods"])
    if methods != METHODS:
        fail("method order mismatch")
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
    selected = load_selected(selected_path)
    all_records: list[dict] = []

    for repeat, _seed in enumerate(repeat_seeds, 1):
        repeat_dir = raw_dir / f"repeat_{repeat:02d}"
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
            }
            if set(manifest) != expected_manifest_fields:
                fail("method manifest fields mismatch")
            if manifest.get("method") != method or manifest.get("repeat") != repeat:
                fail("method manifest identity mismatch")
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
            rebuild_count = 1 if method.startswith("winfilter-") else 0
            last_rebuilt = initial
            for record in records:
                kind = record.get("record_type")
                if kind == "build":
                    exact_keys(record, BUILD_FIELDS, "build")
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
                    exact_keys(record, MAINTENANCE_FIELDS, "maintenance")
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
                    exact_keys(record, QUERY_FIELDS, "query")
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
