#!/usr/bin/env python3
"""Create compact IEEE-oriented Phase 6.1 figures from aggregates."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from plot_metrics import delta_buffer_size


LABELS = {
    "cell": "Cell-DSG S=4", "hnsw": "HNSW PF", "primary": "Primary-DSG",
    "winfilter-p1": "WinFilter P1", "winfilter-p3": "WinFilter P3",
    "winfilter-p5": "WinFilter P5",
}
STYLES = {
    method: (color, marker)
    for method, color, marker in zip(
        LABELS, ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9"),
        ("o", "s", "^", "D", "P", "X"),
    )
}


def rows(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def save(fig, directory: Path, name: str) -> None:
    fig.tight_layout()
    for extension in ("pdf", "svg"):
        fig.savefig(directory / f"{name}.{extension}", bbox_inches="tight")
    fig.savefig(directory / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def series(query_rows, budget, ratio, mode_filter=None):
    grouped = defaultdict(list)
    for row in query_rows:
        if row["budget_mode"] != budget or float(row["range_ratio"]) != ratio:
            continue
        if mode_filter and row["query_mode"] not in mode_filter:
            continue
        grouped[(row["method"], row["query_mode"])].append(row)
    for key in grouped:
        grouped[key].sort(key=lambda row: int(row["current_size"]))
    return grouped


def run(result_dir: Path) -> None:
    aggregated = result_dir / "aggregated"
    query = rows(aggregated / "checkpoint_median_iqr.csv")
    maintenance = rows(aggregated / "cumulative_maintenance_summary.csv")
    resources = rows(aggregated / "resource_summary.csv")
    output = result_dir / "figures"
    output.mkdir(exist_ok=False)
    plt.rcParams.update({
        "font.size": 7, "axes.labelsize": 7, "legend.fontsize": 6,
        "xtick.labelsize": 6, "ytick.labelsize": 6, "lines.linewidth": 1.1,
    })

    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.35))
    by_method = defaultdict(list)
    for row in maintenance:
        by_method[row["method"]].append(row)
    for method, values in by_method.items():
        values.sort(key=lambda row: int(row["current_size"]))
        x = [int(row["current_size"])/1000 for row in values]
        cumulative = [
            float(row["cumulative_maintenance_time_ms_median"]) / 1000
            for row in values
        ]
        lower = [
            float(row["cumulative_maintenance_time_ms_q1"]) / 1000
            for row in values
        ]
        upper = [
            float(row["cumulative_maintenance_time_ms_q3"]) / 1000
            for row in values
        ]
        color, marker = STYLES[method]
        axes[0].plot(
            x, cumulative, label=LABELS[method], color=color,
            marker=marker, ms=3,
        )
        axes[0].fill_between(x, lower, upper, color=color, alpha=0.12)
    axes[0].set_xlabel("Indexed data size (K)")
    axes[0].set_ylabel("Cumulative maintenance (s)")
    axes[0].set_yscale("log")
    for (method, mode), values in series(
        query, "fixed", 0.01, {"current", "fresh", "stale", "delta"}
    ).items():
        color, marker = STYLES[method]
        label = LABELS[method] + (f" {mode}" if mode in ("stale", "delta") else "")
        x = [int(r["current_size"])/1000 for r in values]
        color, marker = STYLES[method]
        axes[1].plot(
            x, [float(r["current_state_recall_median"]) for r in values],
            label=label, color=color, marker=marker, ms=3,
            linestyle="--" if mode == "stale" else "-",
        )
        axes[1].fill_between(
            x,
            [float(r["current_state_recall_q1"]) for r in values],
            [float(r["current_state_recall_q3"]) for r in values],
            color=color, alpha=0.10,
        )
    axes[1].set_xlabel("Indexed data size (K)")
    axes[1].set_ylabel("Current-state recall (1%)")
    axes[1].set_ylim(0, 1.02)
    axes[1].legend(
        loc="upper center", bbox_to_anchor=(0.5, 1.31), ncol=3, frameon=False
    )
    save(fig, output, "fig_dynamic_freshness_cost")

    final = max(int(row["current_size"]) for row in query)
    points = []
    maintenance_final = {
        method: max(values, key=lambda row: int(row["current_size"]))
        for method, values in by_method.items()
    }
    maintenance_total = {
        method: float(row["cumulative_maintenance_time_ms_median"]) / 1000
        for method, row in maintenance_final.items()
    }
    for row in query:
        if (int(row["current_size"]) == final and row["budget_mode"] == "fixed"
                and float(row["range_ratio"]) == 0.01
                and row["query_mode"] in ("current", "fresh", "delta")):
            points.append(row)
    fig, ax = plt.subplots(figsize=(3.5, 2.55))
    annotation_offsets = {
        "cell": (8, 8),
        "hnsw": (5, 0),
        "primary": (5, 0),
        "winfilter-p1": (5, 0),
        "winfilter-p3": (-5, -12),
        "winfilter-p5": (8, -28),
    }
    for row in points:
        method = row["method"]; color, marker = STYLES[method]
        maintenance_record = maintenance_final[method]
        x_value = maintenance_total[method]
        y_value = float(row["current_state_recall_median"])
        ax.errorbar(
            x_value, y_value,
            xerr=[[
                x_value
                - float(maintenance_record[
                    "cumulative_maintenance_time_ms_q1"
                ]) / 1000
            ], [
                float(maintenance_record[
                    "cumulative_maintenance_time_ms_q3"
                ]) / 1000 - x_value
            ]],
            yerr=[[
                y_value - float(row["current_state_recall_q1"])
            ], [
                float(row["current_state_recall_q3"]) - y_value
            ]],
            color=color, marker=marker, linestyle="none", capsize=2,
        )
        offset = annotation_offsets[method]
        ax.annotate(
            LABELS[method],
            (maintenance_total[method],
             float(row["current_state_recall_median"])),
            xytext=offset,
            textcoords="offset points",
            ha="right" if method == "winfilter-p3" else "left",
            fontsize=6,
        )
    ax.set_xscale("log")
    ax.set_xlabel("Total online maintenance (s, log scale)")
    ax.set_ylabel("Current-state recall at 1%")
    ax.set_ylim(-0.05, 1.05)
    save(fig, output, "fig_maintenance_quality_tradeoff")

    fig, ax = plt.subplots(figsize=(3.5, 2.55))
    methods = ("cell", "hnsw", "primary", "winfilter-p1")
    width = 0.18
    not_reached = []
    reached_values = []
    for index, method in enumerate(methods):
        values, lower_errors, upper_errors = [], [], []
        for ratio in (0.01, 0.08, 0.64):
            found = next(
                (row for row in query if row["method"] == method
                 and int(row["current_size"]) == final
                 and row["budget_mode"] == "recall_matched"
                 and float(row["range_ratio"]) == ratio
                 and row["query_mode"] in ("current", "fresh")), None
            )
            reached = found and found["target_reached"] in ("True", "true")
            if reached:
                median = float(found["query_qps_median"])
                values.append(median)
                reached_values.append(median)
                lower_errors.append(median - float(found["query_qps_q1"]))
                upper_errors.append(float(found["query_qps_q3"]) - median)
            else:
                values.append(float("nan"))
                lower_errors.append(0.0)
                upper_errors.append(0.0)
                not_reached.append((index, len(values) - 1))
        positions = [x + (index-1.5)*width for x in range(3)]
        ax.bar(
            positions, values, width, label=LABELS[method],
            color=STYLES[method][0],
            yerr=[lower_errors, upper_errors], capsize=2,
        )
    nr_height = max(reached_values, default=1.0) * 0.025
    for method_index, ratio_index in not_reached:
        ax.text(
            ratio_index + (method_index - 1.5) * width,
            nr_height, "NR", rotation=90, ha="center", va="bottom", fontsize=6,
        )
    ax.set_xticks(range(3), ("1%", "8%", "64%"))
    ax.set_xlim(-0.5, 2.5)
    ax.set_ylabel("Recall-matched Query QPS")
    ax.legend(frameon=False, ncol=2)
    save(fig, output, "fig_recall_matched_query_qps")

    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.2), sharey=True)
    for axis, ratio in zip(axes, (0.01, 0.08, 0.64)):
        for (method, mode), values in series(query, "fixed", ratio, {"delta"}).items():
            axis.plot(
                [delta_buffer_size(r) for r in values],
                [float(r["query_qps_median"]) for r in values],
                label=LABELS[method], color=STYLES[method][0],
                marker=STYLES[method][1], ms=3,
            )
            axis.fill_between(
                [delta_buffer_size(r) for r in values],
                [float(r["query_qps_q1"]) for r in values],
                [float(r["query_qps_q3"]) for r in values],
                color=STYLES[method][0], alpha=0.12,
            )
        axis.set_title(f"{ratio:.0%}")
        axis.set_xlabel("Delta buffer size")
    axes[0].set_ylabel("Query QPS")
    axes[-1].legend(frameon=False)
    save(fig, output, "fig_winfilter_delta_cost")

    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    resource_map = {row["method"]: row for row in resources}
    selected = [m for m in ("cell", "hnsw", "primary", "winfilter-p1")
                if m in resource_map]
    medians = [float(resource_map[m]["peak_rss_kib_median"])/1024**2
               for m in selected]
    ax.bar(
        range(len(selected)),
        medians,
        color=[STYLES[m][0] for m in selected],
        yerr=[
            [
                median - float(resource_map[m]["peak_rss_kib_q1"])/1024**2
                for median, m in zip(medians, selected)
            ],
            [
                float(resource_map[m]["peak_rss_kib_q3"])/1024**2 - median
                for median, m in zip(medians, selected)
            ],
        ],
        capsize=2,
    )
    ax.set_xticks(range(len(selected)), [LABELS[m] for m in selected], rotation=20)
    ax.set_ylabel("Peak RSS (GiB)")
    save(fig, output, "fig_resource_cost")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-dir", type=Path, required=True)
    args = parser.parse_args()
    run(args.result_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
