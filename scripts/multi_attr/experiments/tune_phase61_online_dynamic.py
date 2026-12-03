#!/usr/bin/env python3
"""Strictly select recall-matched Phase 6.1 query budgets."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
import statistics
import tempfile
from collections import defaultdict
from decimal import Decimal, InvalidOperation
from pathlib import Path

METHODS = ("cell", "hnsw", "primary", "winfilter")
RATIOS = (Decimal("0.01"), Decimal("0.08"), Decimal("0.64"))
HEADER = (
    "method",
    "range_ratio",
    "search_ef",
    "candidate_pool_size",
    "trial_repeat",
    "recall",
    "complete_query_ratio",
    "query_qps",
    "query_time_ms",
)


def finite_decimal(text: str, name: str, positive: bool = False) -> Decimal:
    try:
        value = Decimal(text)
    except InvalidOperation as error:
        raise ValueError(f"malformed {name}") from error
    if not value.is_finite() or (positive and value <= 0) or value < 0:
        raise ValueError(f"invalid {name}")
    return value


def positive_int(text: str, name: str) -> int:
    if not text.isascii() or not text.isdigit() or int(text) <= 0:
        raise ValueError(f"invalid {name}")
    return int(text)


def load_rows(paths: list[Path]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    seen = set()
    for path in paths:
        with path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            if tuple(reader.fieldnames or ()) != HEADER:
                raise ValueError(f"trial header mismatch: {path}")
            for raw in reader:
                method = raw["method"]
                ratio = finite_decimal(raw["range_ratio"], "range_ratio")
                ef = positive_int(raw["search_ef"], "search_ef")
                pool = positive_int(
                    raw["candidate_pool_size"], "candidate_pool_size"
                )
                repeat = positive_int(raw["trial_repeat"], "trial_repeat")
                recall = finite_decimal(raw["recall"], "recall")
                complete = finite_decimal(
                    raw["complete_query_ratio"], "complete_query_ratio"
                )
                qps = finite_decimal(raw["query_qps"], "query_qps", True)
                time_ms = finite_decimal(
                    raw["query_time_ms"], "query_time_ms", True
                )
                if method not in METHODS or ratio not in RATIOS:
                    raise ValueError("unexpected method or range ratio")
                if ef < pool or ef > 6400 or pool > 10000:
                    raise ValueError("illegal query budget")
                if repeat not in (1, 2, 3):
                    raise ValueError("trial_repeat must be 1, 2, or 3")
                if recall > 1 or complete > 1:
                    raise ValueError("quality metric exceeds one")
                key = (method, ratio, ef, pool, repeat)
                if key in seen:
                    raise ValueError("duplicate tuning trial")
                seen.add(key)
                rows.append(
                    {
                        "method": method,
                        "ratio": ratio,
                        "ef": ef,
                        "pool": pool,
                        "repeat": repeat,
                        "recall": recall,
                        "complete": complete,
                        "qps": qps,
                        "time_ms": time_ms,
                    }
                )
    return rows


def select(
    rows: list[dict[str, object]], methods: tuple[str, ...] = METHODS
) -> list[dict[str, object]]:
    grouped: dict[tuple, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        grouped[(row["method"], row["ratio"], row["ef"], row["pool"])].append(
            row
        )
    candidates: dict[tuple, list[dict[str, object]]] = defaultdict(list)
    for key, trials in grouped.items():
        if sorted(int(row["repeat"]) for row in trials) != [1, 2, 3]:
            raise ValueError(f"budget does not have exactly three trials: {key}")
        candidate = {
            "method": key[0],
            "ratio": key[1],
            "ef": key[2],
            "pool": key[3],
            "median_recall": statistics.median(row["recall"] for row in trials),
            "median_complete": statistics.median(
                row["complete"] for row in trials
            ),
            "median_qps": statistics.median(row["qps"] for row in trials),
        }
        candidate["target_reached"] = (
            candidate["median_recall"] >= Decimal("0.99")
            and candidate["median_complete"] >= Decimal("0.99")
        )
        candidates[(key[0], key[1])].append(candidate)

    selected = []
    for method in methods:
        for ratio in RATIOS:
            choices = candidates.get((method, ratio), [])
            if not choices:
                raise ValueError(f"missing tuning key: {method}/{ratio}")
            reached = [row for row in choices if row["target_reached"]]
            if reached:
                best = max(
                    reached,
                    key=lambda row: (
                        row["median_qps"],
                        -row["pool"],
                        -row["ef"],
                    ),
                )
            else:
                best = max(
                    choices,
                    key=lambda row: (
                        row["median_recall"],
                        row["median_complete"],
                        row["median_qps"],
                        -row["pool"],
                        -row["ef"],
                    ),
                )
            selected.append(best)
    return selected


def format_decimal(value: Decimal) -> str:
    return format(value, "f")


def publish(
    paths: list[Path],
    output_dir: Path,
    methods: tuple[str, ...] = METHODS,
) -> None:
    if output_dir.exists():
        raise ValueError("output_dir exists; refusing overwrite")
    parent = output_dir.parent.resolve()
    parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=output_dir.name + ".tmp.", dir=parent))
    try:
        rows = load_rows(paths)
        chosen = select(rows, methods)
        with (staging / "all_trials.csv").open(
            "w", newline="", encoding="utf-8"
        ) as handle:
            writer = csv.writer(handle)
            writer.writerow(HEADER)
            for row in sorted(
                rows,
                key=lambda item: (
                    METHODS.index(str(item["method"])),
                    item["ratio"],
                    item["ef"],
                    item["pool"],
                    item["repeat"],
                ),
            ):
                writer.writerow(
                    [
                        row["method"],
                        format_decimal(row["ratio"]),
                        row["ef"],
                        row["pool"],
                        row["repeat"],
                        format_decimal(row["recall"]),
                        format_decimal(row["complete"]),
                        format_decimal(row["qps"]),
                        format_decimal(row["time_ms"]),
                    ]
                )
        with (staging / "selected_params.csv").open(
            "w", newline="", encoding="utf-8"
        ) as handle:
            writer = csv.writer(handle)
            writer.writerow(
                (
                    "method",
                    "range_ratio",
                    "search_ef",
                    "candidate_pool_size",
                    "target_reached",
                )
            )
            for row in chosen:
                writer.writerow(
                    [
                        row["method"],
                        format_decimal(row["ratio"]),
                        row["ef"],
                        row["pool"],
                        str(row["target_reached"]).lower(),
                    ]
                )
        serializable = [
            {
                key: (
                    format_decimal(value)
                    if isinstance(value, Decimal)
                    else value
                )
                for key, value in row.items()
            }
            for row in chosen
        ]
        (staging / "selected_params.json").write_text(
            json.dumps(serializable, indent=2) + "\n", encoding="utf-8"
        )
        lines = ["# Phase 6.1 tuning report", ""]
        for row in chosen:
            status = "reached" if row["target_reached"] else "NR"
            lines.append(
                f"- {row['method']} {row['ratio']}: ef={row['ef']}, "
                f"pool={row['pool']}, median recall={row['median_recall']}, "
                f"median complete={row['median_complete']}, "
                f"median QPS={row['median_qps']} ({status})"
            )
        (staging / "tuning_report.md").write_text(
            "\n".join(lines) + "\n", encoding="utf-8"
        )
        os.replace(staging, output_dir)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-csv", type=Path, nargs="+", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    args = parser.parse_args()
    try:
        publish(args.input_csv, args.output_dir, tuple(args.methods))
    except (OSError, ValueError) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
