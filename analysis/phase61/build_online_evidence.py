#!/usr/bin/env python3
"""Build traceable Phase 6.1 tables and evidence from aggregates."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
from collections import defaultdict
from pathlib import Path


def read(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def fmt(value: str, digits: int = 3) -> str:
    return f"{float(value):.{digits}f}"


def latex_table(path: Path, columns: str, header: list[str], rows: list[list[str]]):
    lines = [
        rf"\begin{{tabular}}{{{columns}}}", r"\toprule",
        " & ".join(header) + r" \\",
        r"\midrule",
    ]
    lines.extend(" & ".join(row) + r" \\" for row in rows)
    lines.extend((r"\bottomrule", r"\end{tabular}"))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def csv_table(path: Path, header: list[str], rows: list[list[str]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def run(result_dir: Path) -> None:
    aggregated = result_dir / "aggregated"
    query = read(aggregated / "checkpoint_median_iqr.csv")
    maintenance = read(aggregated / "strategy_summary.csv")
    cumulative_maintenance = read(
        aggregated / "cumulative_maintenance_summary.csv"
    )
    resources = read(aggregated / "resource_summary.csv")
    final_size = max(int(row["current_size"]) for row in query)
    output = result_dir / "paper_assets"
    tables = result_dir / "tables"
    output.mkdir(exist_ok=False)
    tables.mkdir(exist_ok=False)
    for source in sorted((result_dir / "figures").iterdir()):
        if source.suffix in (".pdf", ".svg", ".png"):
            shutil.copy2(source, output / source.name)

    total_maintenance = {}
    maintenance_by_method = defaultdict(list)
    for row in maintenance:
        maintenance_by_method[row["method"]].append(row)
    for row in cumulative_maintenance:
        method = row["method"]
        if (
            method not in total_maintenance
            or int(row["current_size"]) > total_maintenance[method][0]
        ):
            total_maintenance[method] = (
                int(row["current_size"]),
                float(row["cumulative_maintenance_time_ms_median"]) / 1000,
            )
    rss = {
        row["method"]: float(row["peak_rss_kib_median"]) / 1024**2
        for row in resources
    }
    labels = {
        "cell": "Cell-DSG S=4", "hnsw": "HNSW PF",
        "primary": "Primary-DSG", "winfilter-p1": "WinFilter P1",
        "winfilter-p3": "WinFilter P3", "winfilter-p5": "WinFilter P5",
    }
    summary_rows = []
    for method in ("cell", "hnsw", "primary", "winfilter-p1"):
        record = next(
            row for row in query
            if row["method"] == method and int(row["current_size"]) == final_size
            and row["budget_mode"] == "fixed"
            and float(row["range_ratio"]) == 0.01
            and row["query_mode"] in ("current", "fresh")
        )
        summary_rows.append([
            labels[method],
            "incremental" if method != "winfilter-p1" else "full rebuild",
            fmt(record["current_state_recall_median"]),
            fmt(record["query_qps_median"], 1),
            fmt(str(total_maintenance[method][1]), 2),
            fmt(str(rss.get(method, 0)), 2) if method in rss else "--",
        ])
    latex_table(
        tables / "table_dynamic_summary.tex", "llrrrr",
        ["Method", "Update", "Recall@1\\%", "QPS", "Maint. (s)", "RSS (GiB)"],
        summary_rows,
    )
    csv_table(
        tables / "table_dynamic_summary.csv",
        ["Method", "Update", "Recall@1%", "QPS", "Maintenance_s", "RSS_GiB"],
        summary_rows,
    )

    matched_rows = []
    for method in ("cell", "hnsw", "primary", "winfilter-p1"):
        for ratio in (0.01, 0.08, 0.64):
            record = next(
                row for row in query
                if row["method"] == method and int(row["current_size"]) == final_size
                and row["budget_mode"] == "recall_matched"
                and float(row["range_ratio"]) == ratio
                and row["query_mode"] in ("current", "fresh")
            )
            reached = record["target_reached"] in ("True", "true")
            matched_rows.append([
                labels[method], f"{ratio:.0%}",
                f"{record['search_ef']}/{record['candidate_pool_size']}",
                fmt(record["current_state_recall_median"]),
                fmt(record["complete_query_ratio_median"]),
                fmt(record["query_qps_median"], 1) if reached else "NR",
                "yes" if reached else "no",
            ])
    latex_matched_rows = [
        [row[0], row[1].replace("%", r"\%"), *row[2:]]
        for row in matched_rows
    ]
    latex_table(
        tables / "table_recall_matched.tex", "llrrrrl",
        ["Method", "Range", "ef/pool", "Recall", "Complete", "QPS", "Target"],
        latex_matched_rows,
    )
    csv_table(
        tables / "table_recall_matched.csv",
        ["Method", "Range", "ef/pool", "Recall", "Complete", "QPS", "Target"],
        matched_rows,
    )

    periodic_rows = []
    rebuild_counts = {
        method: max(
            float(row["rebuild_count_median"])
            for row in values
        ) - 1.0
        for method, values in maintenance_by_method.items()
        if method.startswith("winfilter-")
    }
    for method in ("winfilter-p1", "winfilter-p3", "winfilter-p5"):
        for mode in (("fresh",) if method == "winfilter-p1" else ("stale", "delta")):
            record = next(
                row for row in query
                if row["method"] == method and int(row["current_size"]) == final_size
                and row["budget_mode"] == "fixed"
                and float(row["range_ratio"]) == 0.01
                and row["query_mode"] == mode
            )
            periodic_rows.append([
                f"{labels[method]} {mode}", f"{rebuild_counts[method]:.0f}",
                fmt(record["visible_data_ratio_median"]),
                fmt(record["current_state_recall_median"]),
                fmt(record["query_qps_median"], 1),
                fmt(str(total_maintenance[method][1]), 2),
            ])
    latex_table(
        tables / "table_periodic_winfilter.tex", "lrrrrr",
        ["Strategy", "Rebuilds", "Visible", "Recall", "QPS", "Maint. (s)"],
        periodic_rows,
    )
    csv_table(
        tables / "table_periodic_winfilter.csv",
        ["Strategy", "Rebuilds", "Visible", "Recall", "QPS", "Maintenance_s"],
        periodic_rows,
    )
    for table in tables.glob("*.tex"):
        shutil.copy2(table, output / table.name)

    (result_dir / "claims.md").write_text(
        "# Candidate claims\n\n"
        "## C1 - Incremental freshness\n\n"
        "**Claim:** Cell-DSG incrementally absorbs every inserted batch and "
        "queries the current indexed prefix.\n\n"
        "**Supporting metric:** `current_state_recall_median`, "
        "`visible_data_ratio_median`, and cumulative "
        "`total_maintenance_time_ms_median`.\n\n"
        "**Aggregation:** median over repeats; IQR is reported separately.\n\n"
        "**Exact filter:** `aggregated/checkpoint_median_iqr.csv` with "
        "`method=cell`, `budget_mode=fixed`, `query_mode=current`, and each "
        "`current_size`; maintenance comes from "
        "`aggregated/strategy_summary.csv` with `method=cell`.\n\n"
        "**Figure/table:** `figures/fig_dynamic_freshness_cost.*` and "
        "`tables/table_dynamic_summary.tex`.\n\n"
        "**Allowed wording:** \"Under the evaluated DEEP-100K sequential "
        "insertion workload, Cell-DSG maintained a current-prefix index after "
        "each batch.\"\n\n"
        "**Disallowed wording:** \"Cell-DSG is universally superior or "
        "supports arbitrary concurrent updates.\"\n\n"
        "## C2 - Periodic delta trade-off\n\n"
        "**Claim:** Periodic WinFilter delta mode makes post-rebuild points "
        "visible through an exact linear delta scan, whose measured query "
        "cost varies with the delta-buffer size.\n\n"
        "**Supporting metric:** `delta_scanned_labels_median`, "
        "`delta_scan_time_ms_median`, `current_state_recall_median`, and "
        "`query_qps_median`.\n\n"
        "**Aggregation:** median over repeats at each checkpoint and ratio.\n\n"
        "**Exact filter:** `aggregated/checkpoint_median_iqr.csv` with "
        "`method in {winfilter-p3,winfilter-p5}` and `query_mode=delta`.\n\n"
        "**Figure/table:** `figures/fig_winfilter_delta_cost.*` and "
        "`tables/table_periodic_winfilter.tex`.\n\n"
        "**Allowed wording:** \"The evaluated periodic rebuild plus exact "
        "delta-scan adaptation trades query work for freshness.\"\n\n"
        "**Disallowed wording:** \"WinFilter natively supports incremental "
        "updates.\"\n",
        encoding="utf-8",
    )
    (result_dir / "limitations.md").write_text(
        "# Limitations\n\n"
        "- One DEEP-100K vector workload; all three numeric attributes are "
        "synthetic, with attr0 fixed to label and attr1/attr2 generated using "
        "seed 2025.\n"
        "- Insertions only; no deletion, dynamic cell split/merge, or "
        "repartitioning.\n"
        "- Sequential update-then-query phases, not a concurrent service.\n"
        "- WinFilter-style is an adapted baseline; delta mode performs a "
        "linear exact scan.\n"
        "- Five repeats support descriptive median/IQR reporting, not "
        "statistical significance claims.\n",
        encoding="utf-8",
    )
    (result_dir / "experiment_section_facts.md").write_text(
        "# Experiment facts\n\n"
        "- Dynamic prefix and update schedule: see `run_config.json` and "
        "`workload/workload_manifest.json`.\n"
        "- Test/validation query IDs: see `workload/query_split.json`.\n"
        "- Exact checkpoint ground truth: "
        "`workload/online_groundtruth.odgt`; its SHA-256 is recorded in "
        "`run_config.json`.\n"
        "- Fixed and selected query budgets: `run_config.json` and "
        "`tuning/selected_params.csv`.\n"
        "- Query quality: `aggregated/checkpoint_median_iqr.csv`; maintenance: "
        "`aggregated/strategy_summary.csv`; resources: "
        "`aggregated/resource_summary.csv`; cost accounting: "
        "`aggregated/cost_summary.csv`.\n",
        encoding="utf-8",
    )
    (result_dir / "paper_asset_recommendation.md").write_text(
        "# Paper asset recommendation\n\n"
        "Use `fig_dynamic_freshness_cost` at double-column width and "
        "`fig_recall_matched_query_qps` at single-column width. Use "
        "`table_dynamic_summary.tex` as the compact main table. Keep delta "
        "and resource figures as supplementary evidence when page space is "
        "limited.\n\n"
        "**Suggested dynamic-figure caption:** Median over five runs; shaded "
        "or error ranges denote IQR. Panel (a) uses a logarithmic maintenance "
        "axis. Panel (b) reports current-state recall at the 1% range ratio.\n\n"
        "**Suggested matched-query caption:** Recall-matched Query QPS at "
        "1%, 8%, and 64%; NR denotes that the validation recall/completeness "
        "target was not reached within the frozen budget limits.\n\n"
        "Recommended experiment footprint: about 1.0--1.3 double-column "
        "pages, using two figures and one table in the main text.\n",
        encoding="utf-8",
    )
    (result_dir / "README.md").write_text(
        "# Phase 6.1 online dynamic evidence\n\n"
        "All tables and figures are generated from strict collected records. "
        "Values are medians over the recorded repeats; error ranges use IQR. "
        "A smoke-only run with skipped tuning is compatibility evidence only "
        "and must not be used for recall-matched paper claims.\n",
        encoding="utf-8",
    )
    run_config_path = result_dir / "run_config.json"
    if run_config_path.is_file() and not (result_dir / "config.yaml").exists():
        config = json.loads(run_config_path.read_text(encoding="utf-8"))
        lines = ["# Generated from run_config.json"]
        for key, value in config.items():
            lines.append(f"{key}: {json.dumps(value, separators=(',', ':'))}")
        (result_dir / "config.yaml").write_text(
            "\n".join(lines) + "\n", encoding="utf-8"
        )
    if not (result_dir / "failure_log.md").exists():
        (result_dir / "failure_log.md").write_text(
            "# Failure log\n\nNo method process failed in this published run.\n",
            encoding="utf-8",
        )
    manifest = {}
    for path in sorted(result_dir.rglob("*")):
        if path.is_file() and path.name != "manifest.json":
            manifest[str(path.relative_to(result_dir))] = hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
    (result_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-dir", type=Path, required=True)
    args = parser.parse_args()
    run(args.result_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
