#!/usr/bin/env python3
"""Create neutral SVG/PNG/PDF diagnostic plots for Phase 8."""

from __future__ import annotations

import argparse
import csv
import html
import subprocess
from collections import defaultdict
from pathlib import Path


COLORS = {
    "Cell-DSG": "#3b6fb6", "HNSW-PF": "#d27732",
    "Primary-DSG": "#4a9b72", "WinFilter-P1": "#8a63a8",
}
DISTRIBUTION_ORDER = ("Uniform", "Zipf-0.50", "Zipf-0.75", "Zipf-0.90")
METHOD_ORDER = ("Cell-DSG", "HNSW-PF", "Primary-DSG", "WinFilter-P1")


def rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as source:
        return list(csv.DictReader(source))


def line_plot(
    path: Path, series: dict[str, list[tuple[str, float]]], title: str,
    ylabel: str,
) -> None:
    width, height = 900, 560
    left, right, top, bottom = 85, 35, 60, 85
    values = [value for points in series.values() for _, value in points]
    maximum = max(values) if values else 1.0
    minimum = min(0.0, min(values) if values else 0.0)
    span = maximum - minimum or 1.0
    maximum += span * 0.08
    labels = next(iter(series.values())) if series else []
    xlabels = [label for label, _ in labels]
    xstep = (width - left - right) / max(1, len(xlabels) - 1)
    def x(index): return left + index * xstep
    def y(value):
        return top + (maximum - value) / (maximum - minimum) * (
            height - top - bottom
        )
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{width/2}" y="32" text-anchor="middle" font-family="sans-serif" font-size="20">{html.escape(title)}</text>',
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{height-bottom}" stroke="#333"/>',
        f'<line x1="{left}" y1="{height-bottom}" x2="{width-right}" y2="{height-bottom}" stroke="#333"/>',
    ]
    for tick in range(6):
        value = minimum + (maximum - minimum) * tick / 5
        yy = y(value)
        svg += [
            f'<line x1="{left}" y1="{yy:.2f}" x2="{width-right}" y2="{yy:.2f}" stroke="#ddd"/>',
            f'<text x="{left-8}" y="{yy+4:.2f}" text-anchor="end" font-family="sans-serif" font-size="12">{value:.3g}</text>',
        ]
    for index, label in enumerate(xlabels):
        svg.append(
            f'<text x="{x(index):.2f}" y="{height-bottom+25}" text-anchor="middle" font-family="sans-serif" font-size="13">{html.escape(label)}</text>'
        )
    svg.append(
        f'<text transform="translate(20 {height/2}) rotate(-90)" text-anchor="middle" font-family="sans-serif" font-size="14">{html.escape(ylabel)}</text>'
    )
    legend_x = left
    for position, (name, points) in enumerate(series.items()):
        color = COLORS.get(name, ("#3b6fb6", "#d27732", "#4a9b72", "#8a63a8")[position % 4])
        coords = " ".join(
            f"{x(index):.2f},{y(value):.2f}"
            for index, (_, value) in enumerate(points)
        )
        svg.append(f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="2.5"/>')
        for index, (_, value) in enumerate(points):
            svg.append(f'<circle cx="{x(index):.2f}" cy="{y(value):.2f}" r="4" fill="{color}"/>')
        lx = legend_x + position * 190
        svg.append(f'<line x1="{lx}" y1="{height-25}" x2="{lx+22}" y2="{height-25}" stroke="{color}" stroke-width="3"/>')
        svg.append(f'<text x="{lx+28}" y="{height-20}" font-family="sans-serif" font-size="13">{html.escape(name)}</text>')
    svg.append("</svg>")
    path.write_text("\n".join(svg) + "\n", encoding="utf-8")


def convert(svg: Path) -> None:
    for extension in ("png", "pdf"):
        target = svg.with_suffix("." + extension)
        completed = subprocess.run(
            ["convert", str(svg), str(target)], capture_output=True, check=False
        )
        if completed.returncode or not target.is_file() or target.stat().st_size == 0:
            raise ValueError(
                f"ImageMagick conversion failed for {target}: "
                + completed.stderr.decode(errors="replace")
            )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-root", type=Path, required=True)
    args = parser.parse_args()
    root = args.result_root
    matched = rows(root / "recall_matched_results.csv")
    fixed = rows(root / "fixed_budget_results.csv")
    diagnostics = rows(root / "distribution_diagnostics.csv")
    output = root / "plots"
    output.mkdir(exist_ok=True)
    distributions = [name for name in DISTRIBUTION_ORDER
                     if any(row["Distribution"] == name for row in matched)]
    methods = [name for name in METHOD_ORDER
               if any(row["Method"] == name for row in matched)]

    qps_1 = {}
    for method in methods:
        qps_1[method] = [
            (distribution, float(next(
                row["RecallMatchedQPSMedian"] for row in matched
                if row["Distribution"] == distribution
                and row["Method"] == method and row["RangeRatio"] == "0.01"
            ))) for distribution in distributions
        ]
    all_ratios = {}
    for method in methods:
        points = []
        for distribution in distributions:
            for ratio in ("0.01", "0.08", "0.64"):
                value = next(
                    row["RecallMatchedQPSMedian"] for row in matched
                    if row["Distribution"] == distribution
                    and row["Method"] == method and row["RangeRatio"] == ratio
                )
                points.append((f"{distribution}\n{ratio}", float(value)))
        all_ratios[method] = points
    recall = {}
    for method in methods:
        recall[method] = [
            (distribution, float(next(
                row["FixedBudgetRecallMedian"] for row in fixed
                if row["Distribution"] == distribution
                and row["Method"] == method and row["RangeRatio"] == "0.01"
            ))) for distribution in distributions
        ]
    occupancy = {
        "Largest-cell share": [
            (distribution, float(next(
                row["largest_cell_share"] for row in diagnostics
                if row["distribution"] == distribution and row["ratio"] == "0.01"
            ))) for distribution in distributions
        ],
        "Occupancy CV": [
            (distribution, float(next(
                row["occupancy_cv"] for row in diagnostics
                if row["distribution"] == distribution and row["ratio"] == "0.01"
            ))) for distribution in distributions
        ],
        "Gini": [
            (distribution, float(next(
                row["gini"] for row in diagnostics
                if row["distribution"] == distribution and row["ratio"] == "0.01"
            ))) for distribution in distributions
        ],
    }
    specifications = (
        ("diagnostic_distribution_1pct_qps.svg", qps_1,
         "1% recall-matched QPS", "QPS"),
        ("diagnostic_distribution_all_ratios.svg", all_ratios,
         "Recall-matched QPS across ratios", "QPS"),
        ("diagnostic_distribution_recall.svg", recall,
         "1% fixed-budget recall", "Recall"),
        ("diagnostic_occupancy_skew.svg", occupancy,
         "Deterministic occupancy skew diagnostics", "Diagnostic value"),
    )
    for filename, series, title, ylabel in specifications:
        path = output / filename
        line_plot(path, series, title, ylabel)
        convert(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
