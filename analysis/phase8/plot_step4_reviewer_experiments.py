#!/usr/bin/env python3
"""Create compact, dependency-free SVG diagnostics for Phase 8 Step 4."""

from __future__ import annotations

import argparse
import csv
import html
import math
import os
import statistics
import tempfile
from pathlib import Path
from typing import Sequence


SEGMENTS = (2, 4, 8)
MIN_CELL_SIZES = (32, 64, 128)


def _atomic_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent,
            prefix=f".{path.name}.", suffix=".tmp", delete=False,
        ) as handle:
            temporary = Path(handle.name)
            handle.write(value)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _rows(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as source:
        return list(csv.DictReader(source))


def _color(value: float, minimum: float, maximum: float) -> str:
    fraction = 0.5 if maximum == minimum else (value - minimum) / (maximum - minimum)
    fraction = min(1.0, max(0.0, fraction))
    red = round(247 - 191 * fraction)
    green = round(251 - 62 * fraction)
    blue = round(255 - 7 * fraction)
    return f"#{red:02x}{green:02x}{blue:02x}"


def heatmap(rows: Sequence[dict], field: str, title: str, unit: str) -> str:
    if len(rows) != 9:
        raise ValueError("sensitivity heatmap requires exactly nine configurations")
    indexed = {(int(row["SegmentsPerAttr"]), int(row["MinCellSize"])): row for row in rows}
    if set(indexed) != {(s, m) for s in SEGMENTS for m in MIN_CELL_SIZES}:
        raise ValueError("sensitivity heatmap grid is incomplete")
    finite = [float(row[field]) for row in rows if row[field] not in ("", "NA")]
    if not finite:
        raise ValueError(f"no finite values for {field}")
    pieces = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="760" height="570" viewBox="0 0 760 570">',
        '<rect width="760" height="570" fill="white"/>',
        f'<text x="380" y="42" text-anchor="middle" font-family="sans-serif" font-size="24">{html.escape(title)}</text>',
        '<text x="380" y="555" text-anchor="middle" font-family="sans-serif" font-size="17">min cell size m</text>',
        '<text x="25" y="290" text-anchor="middle" transform="rotate(-90 25 290)" font-family="sans-serif" font-size="17">segments per attribute S</text>',
    ]
    left, top, width, height = 130, 95, 180, 130
    for column, minimum_cell_size in enumerate(MIN_CELL_SIZES):
        pieces.append(f'<text x="{left + column * width + width / 2}" y="80" text-anchor="middle" font-family="sans-serif" font-size="17">{minimum_cell_size}</text>')
    for row_index, segments in enumerate(SEGMENTS):
        pieces.append(f'<text x="105" y="{top + row_index * height + height / 2 + 6}" text-anchor="middle" font-family="sans-serif" font-size="17">{segments}</text>')
        for column, minimum_cell_size in enumerate(MIN_CELL_SIZES):
            row = indexed[(segments, minimum_cell_size)]
            value_text = row[field]
            x, y = left + column * width, top + row_index * height
            if value_text in ("", "NA"):
                fill, label = "#eeeeee", "resource limit"
            else:
                value = float(value_text)
                fill = _color(value, min(finite), max(finite))
                label = f"{value:.4g}{unit}"
            stroke = "#111111" if (segments, minimum_cell_size) == (4, 64) else "#777777"
            stroke_width = 4 if (segments, minimum_cell_size) == (4, 64) else 1
            pieces.extend((
                f'<rect x="{x}" y="{y}" width="{width}" height="{height}" fill="{fill}" stroke="{stroke}" stroke-width="{stroke_width}"/>',
                f'<text x="{x + width / 2}" y="{y + height / 2}" text-anchor="middle" font-family="sans-serif" font-size="17">{html.escape(label)}</text>',
            ))
    pieces.append('<text x="670" y="530" text-anchor="end" font-family="sans-serif" font-size="13">outlined cell = frozen default S=4,m=64</text>')
    pieces.append('</svg>\n')
    return "\n".join(pieces)


def promotion_plot(rows: Sequence[dict]) -> str:
    by_size: dict[int, list[float]] = {}
    for row in rows:
        by_size.setdefault(int(row["CellSizeAfter"]), []).append(float(row["InsertionLatencyNs"]) / 1e6)
    if set(by_size) != set(range(61, 73)):
        raise ValueError("promotion plot requires the exact 60-to-72 insertion sequence")
    medians = {size: statistics.median(values) for size, values in by_size.items()}
    maximum = max(medians.values())
    pieces = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="820" height="520" viewBox="0 0 820 520">',
        '<rect width="820" height="520" fill="white"/>',
        '<text x="410" y="38" text-anchor="middle" font-family="sans-serif" font-size="24">Exact-list to DSG promotion latency</text>',
        '<line x1="85" y1="450" x2="785" y2="450" stroke="#222"/>',
        '<line x1="85" y1="70" x2="85" y2="450" stroke="#222"/>',
        '<text x="435" y="500" text-anchor="middle" font-family="sans-serif" font-size="16">cell size after insertion</text>',
        '<text x="22" y="260" text-anchor="middle" transform="rotate(-90 22 260)" font-family="sans-serif" font-size="16">median insertion latency (ms)</text>',
    ]
    points = []
    for index, size in enumerate(range(61, 73)):
        x = 100 + index * 60
        y = 440 - (medians[size] / maximum) * 350 if maximum else 440
        points.append(f"{x},{y:.2f}")
        pieces.append(f'<text x="{x}" y="472" text-anchor="middle" font-family="sans-serif" font-size="13">{size}</text>')
        fill = "#d73027" if size == 64 else "#2166ac"
        pieces.append(f'<circle cx="{x}" cy="{y:.2f}" r="6" fill="{fill}"/>')
    promotion_x = 100 + (64 - 61) * 60
    pieces.extend((
        f'<line x1="{promotion_x}" y1="70" x2="{promotion_x}" y2="450" stroke="#d73027" stroke-dasharray="8 5"/>',
        f'<polyline points="{" ".join(points)}" fill="none" stroke="#333" stroke-width="2"/>',
        f'<text x="{promotion_x + 8}" y="92" font-family="sans-serif" font-size="14" fill="#b2182b">production promotion 63→64</text>',
        '</svg>\n',
    ))
    return "\n".join(pieces)


def plot(result_root: Path) -> None:
    result_root = Path(result_root)
    summary = _rows(result_root / "sensitivity_summary.csv")
    plots = result_root / "plots"
    for filename, field, title, unit in (
        ("sensitivity_qps.svg", "QPSMedian", "S,m sensitivity: fixed-budget QPS", ""),
        ("sensitivity_recall.svg", "RecallAt10Median", "S,m sensitivity: Recall@10", ""),
        ("sensitivity_maintenance.svg", "MaintenanceTimeMsMedian", "S,m sensitivity: cumulative maintenance", " ms"),
        ("sensitivity_index_size.svg", "IndexSizeBytesMedian", "S,m sensitivity: final index size", " B"),
    ):
        _atomic_text(plots / filename, heatmap(summary, field, title, unit))
    promotion = _rows(result_root / "promotion_microbench.csv")
    _atomic_text(plots / "promotion_latency.svg", promotion_plot(promotion))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-root", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        plot(args.result_root)
        return 0
    except (OSError, ValueError) as error:
        print(f"Step 4 plot error: {error}", file=__import__("sys").stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
