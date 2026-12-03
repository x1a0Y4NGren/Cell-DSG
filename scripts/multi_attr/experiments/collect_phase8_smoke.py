#!/usr/bin/env python3

import argparse
import csv
import json
from pathlib import Path


def collect(distribution: str, directory: Path) -> dict:
    records = [
        json.loads(line)
        for line in (directory / "cell.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    query = next(
        row for row in records
        if row["record_type"] == "query"
        and row["batch_index"] == 1
        and row["range_ratio"] == 0.01
        and row["budget_mode"] == "fixed"
    )
    diagnostics = next(
        row for row in records
        if row["record_type"] == "cell_diagnostics" and row["batch_index"] == 1
    )
    resource = {}
    for line in (directory / "resource.txt").read_text(encoding="utf-8").splitlines():
        if ":" in line:
            key, value = line.strip().split(":", 1)
            resource[key] = value.strip()
    return {
        "distribution": distribution,
        "exit_code": int(resource["Exit status"]),
        "recall": query["current_state_recall"],
        "qps": query["query_qps"],
        "promotion_count": diagnostics["brute_to_dsg_transition_count"],
        "non_empty_cells": diagnostics["non_empty_cells"],
        "dsg_cells": diagnostics["dsg_cells"],
        "exact_list_cells": diagnostics["exact_list_cells"],
        "peak_rss_kib": int(resource["Maximum resident set size (kbytes)"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect Phase 8 smoke results")
    parser.add_argument("--smoke-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = [
        collect("Uniform", args.smoke_root / "uniform"),
        collect("Zipf-0.75", args.smoke_root / "zipf-0.75"),
    ]
    with args.output.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
