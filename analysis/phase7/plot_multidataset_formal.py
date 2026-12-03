#!/usr/bin/env python3
"""Render neutral five-repeat Phase 7 formal figures with IQR error bars."""

from __future__ import annotations

import argparse
import binascii
import csv
import html
import json
import math
import shutil
import struct
import zlib
from pathlib import Path


COLORS = ("#4e79a7", "#f28e2b", "#e15759", "#76b7b2")


def rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def png_chunk(kind: bytes, payload: bytes) -> bytes:
    return (struct.pack(">I", len(payload)) + kind + payload
            + struct.pack(">I", binascii.crc32(kind + payload) & 0xFFFFFFFF))


def write_png(path: Path, values: list[float], description: str) -> None:
    width, height = 1400, 800
    pixels = bytearray([255] * (width * height * 3))

    def fill(left: int, top: int, right: int, bottom: int,
             colour: tuple[int, int, int]) -> None:
        for y in range(max(0, top), min(height, bottom)):
            for x in range(max(0, left), min(width, right)):
                offset = (y * width + x) * 3
                pixels[offset:offset + 3] = bytes(colour)

    fill(60, 40, 64, 700, (0, 0, 0))
    fill(60, 696, 1360, 700, (0, 0, 0))
    maximum = max(values, default=1.0) or 1.0
    width_per = max(5, 1260 // max(1, len(values)))
    palette = ((78, 121, 167), (242, 142, 43), (225, 87, 89), (118, 183, 178))
    for index, value in enumerate(values):
        height_value = int(610 * max(0.0, value) / maximum)
        left = 75 + index * width_per
        fill(left, 696 - height_value, left + max(3, width_per - 3), 696,
             palette[index % len(palette)])
    scanlines = bytearray()
    stride = width * 3
    for y in range(height):
        scanlines.append(0)
        scanlines.extend(pixels[y * stride:(y + 1) * stride])
    payload = (
        b"\x89PNG\r\n\x1a\n"
        + png_chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + png_chunk(b"tEXt", b"Description\x00" + description.encode("latin-1", "replace"))
        + png_chunk(b"IDAT", zlib.compress(bytes(scanlines), 6))
        + png_chunk(b"IEND", b"")
    )
    path.write_bytes(payload)


def write_svg(path: Path, title: str, points: list[dict]) -> None:
    width, height = 1400, 800
    left, top, right, bottom = 90, 80, 1360, 650
    maximum = max((point["high"] for point in points), default=1.0) or 1.0
    bar_width = max(4.0, (right - left) / max(1, len(points)) * 0.72)
    step = (right - left) / max(1, len(points))
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{width/2}" y="35" text-anchor="middle" font-family="sans-serif" font-size="22">{html.escape(title)}</text>',
        f'<line x1="{left}" y1="{bottom}" x2="{right}" y2="{bottom}" stroke="black"/>',
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{bottom}" stroke="black"/>',
    ]
    for tick in range(6):
        value = maximum * tick / 5
        y = bottom - (bottom - top) * tick / 5
        parts.append(f'<line x1="{left-5}" y1="{y:.2f}" x2="{right}" y2="{y:.2f}" stroke="#dddddd"/>')
        parts.append(f'<text x="{left-10}" y="{y+4:.2f}" text-anchor="end" font-family="sans-serif" font-size="11">{value:.3g}</text>')
    for index, point in enumerate(points):
        x = left + (index + 0.5) * step
        y = bottom - (bottom - top) * point["value"] / maximum
        y_low = bottom - (bottom - top) * point["low"] / maximum
        y_high = bottom - (bottom - top) * point["high"] / maximum
        colour = COLORS[index % len(COLORS)]
        parts.append(f'<rect x="{x-bar_width/2:.2f}" y="{y:.2f}" width="{bar_width:.2f}" height="{bottom-y:.2f}" fill="{colour}"/>')
        parts.append(f'<line x1="{x:.2f}" y1="{y_low:.2f}" x2="{x:.2f}" y2="{y_high:.2f}" stroke="black"/>')
        parts.append(f'<line x1="{x-4:.2f}" y1="{y_low:.2f}" x2="{x+4:.2f}" y2="{y_low:.2f}" stroke="black"/>')
        parts.append(f'<line x1="{x-4:.2f}" y1="{y_high:.2f}" x2="{x+4:.2f}" y2="{y_high:.2f}" stroke="black"/>')
        label = html.escape(point["label"])
        parts.append(f'<text transform="translate({x:.2f},{bottom+12}) rotate(65)" text-anchor="start" font-family="sans-serif" font-size="9">{label}</text>')
    parts.append('<text x="700" y="785" text-anchor="middle" font-family="sans-serif" font-size="12">median with IQR error bars; 5 repeats</text>')
    parts.append('</svg>')
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def write_vector_pdf(path: Path, title: str, points: list[dict]) -> None:
    width, height = 792, 612
    left, bottom, chart_height, chart_width = 50, 110, 430, 700
    maximum = max((point["high"] for point in points), default=1.0) or 1.0
    step = chart_width / max(1, len(points))
    commands = [
        "0 0 0 RG 1 w", f"{left} {bottom} m {left+chart_width} {bottom} l S",
        f"{left} {bottom} m {left} {bottom+chart_height} l S",
        "BT /F1 16 Tf 180 575 Td " + pdf_text(title) + " Tj ET",
        "BT /F1 8 Tf 250 25 Td " + pdf_text("median with IQR error bars; 5 repeats") + " Tj ET",
    ]
    for index, point in enumerate(points):
        x = left + (index + 0.5) * step
        value_height = chart_height * point["value"] / maximum
        low = bottom + chart_height * point["low"] / maximum
        high = bottom + chart_height * point["high"] / maximum
        commands.extend([
            f"0.31 0.47 0.65 rg {x-step*0.32:.2f} {bottom:.2f} {step*0.64:.2f} {value_height:.2f} re f",
            f"0 0 0 RG {x:.2f} {low:.2f} m {x:.2f} {high:.2f} l S",
            f"{x-3:.2f} {low:.2f} m {x+3:.2f} {low:.2f} l S",
            f"{x-3:.2f} {high:.2f} m {x+3:.2f} {high:.2f} l S",
            "BT /F1 5 Tf " + f"{x-step*0.4:.2f} 85 Td "
            + pdf_text(point["label"][:28]) + " Tj ET",
        ])
    content = "\n".join(commands).encode("latin-1", "replace")
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {width} {height}] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>".encode(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Length " + str(len(content)).encode() + b" >>\nstream\n" + content + b"\nendstream",
    ]
    payload = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for number, obj in enumerate(objects, 1):
        offsets.append(len(payload))
        payload.extend(f"{number} 0 obj\n".encode() + obj + b"\nendobj\n")
    xref = len(payload)
    payload.extend(f"xref\n0 {len(objects)+1}\n".encode())
    payload.extend(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        payload.extend(f"{offset:010d} 00000 n \n".encode())
    payload.extend(
        f"trailer\n<< /Size {len(objects)+1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    )
    path.write_bytes(payload)


def pdf_text(value: str) -> str:
    escaped = value.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    return f"({escaped})"


def point(row: dict[str, str], value: str, q1: str, q3: str,
          label_suffix: str = "") -> dict:
    return {
        "label": f"{row['Dataset']} {row['RangeRatio']} {row['Method']}{label_suffix}",
        "value": float(row[value]), "low": float(row[q1]), "high": float(row[q3]),
    }


def render(figures: Path, name: str, title: str, points: list[dict],
           failures: list[str]) -> None:
    write_svg(figures / f"{name}.svg", title, points)
    write_png(figures / f"{name}.png", [item["value"] for item in points], title)
    (figures / f"{name}.json").write_text(json.dumps({
        "label": "5 repeats", "error_bars": "IQR", "neutral_plotting": True,
        "renderer": "stdlib SVG/vector-PDF and PNG fallback",
        "all_methods_retained": True, "failure_annotations": failures,
        "points": points,
    }, indent=2) + "\n", encoding="utf-8")


def render_suite(figures: Path, fixed: list[dict[str, str]],
                 matched: list[dict[str, str]],
                 diagnostics: list[dict[str, str]],
                 strict: list[dict[str, str]]) -> list[dict]:
    figures.mkdir(parents=True, exist_ok=False)
    failures = [
        f"{row['Dataset']} {row['RangeRatio']} {row['Method']} seed {row['RepeatSeed']}: test recall not qualified"
        for row in strict if row["TestRecallQualified"] != "true"
    ]
    fixed_points = [
        point(row, "QueryQPSMedian", "QueryQPSQ1", "QueryQPSQ3",
              f" recall={float(row['RecallMedian']):.4f}")
        for row in fixed
    ]
    render(figures, "fixed_budget_recall_qps",
           "Fixed-budget QueryQPS (median recall in labels)", fixed_points, failures)
    render(figures, "validation_matched_qps", "Validation-selected recall-matched QueryQPS", [
        point(row, "QueryQPSMedian", "QueryQPSQ1", "QueryQPSQ3") for row in matched
    ], failures)
    strict_points = []
    for row in matched:
        stable = row["TestQualifiedCount"] == "5"
        strict_points.append({
            **point(row, "QueryQPSMedian", "QueryQPSQ1", "QueryQPSQ3",
                    "" if stable else " [not 5/5]"),
            **({} if stable else {"value": 0.0, "low": 0.0, "high": 0.0}),
        })
    render(figures, "strict_qualified_qps", "Strict test-qualified QueryQPS", strict_points, failures)
    ratio_one = [row for row in fixed if row["RangeRatio"] == "0.01"]
    for name, title, value, q1, q3 in (
        ("maintenance_time", "Cumulative maintenance time", "MaintenanceTimeMedian", "MaintenanceTimeQ1", "MaintenanceTimeQ3"),
        ("peak_rss", "Peak RSS", "PeakRSSMedian", "PeakRSSQ1", "PeakRSSQ3"),
        ("index_size", "Index size", "IndexSizeMedian", "IndexSizeQ1", "IndexSizeQ3"),
    ):
        render(figures, name, title, [point(row, value, q1, q3) for row in ratio_one], failures)
    render(figures, "achieved_test_recall", "Achieved test recall", [
        point(row, "AchievedRecallMedian", "AchievedRecallQ1", "AchievedRecallQ3")
        for row in matched
    ], failures)
    diagnostic_points = []
    for row in diagnostics:
        for metric in ("DsgCells", "ExactListCells", "CellSizeP50", "CellSizeP90",
                       "CellSizeP99", "BruteToDsgTransitionCount"):
            diagnostic_points.append({
                "label": f"{row['Dataset']} {metric}",
                "value": float(row[f"{metric}Median"]),
                "low": float(row[f"{metric}Q1"]),
                "high": float(row[f"{metric}Q3"]),
            })
    render(figures, "cell_diagnostics", "Cell-DSG final diagnostics", diagnostic_points, failures)
    return strict_points


def run(root: Path) -> None:
    comparison = root / "comparison"
    fixed = rows(comparison / "fixed_budget_median_iqr.csv")
    matched = rows(comparison / "recall_matched_median_iqr.csv")
    diagnostics = rows(comparison / "diagnostics_median_iqr.csv")
    strict = rows(comparison / "recall_matched_test_qualified.csv")
    figures = comparison / "figures"
    strict_points = render_suite(figures, fixed, matched, diagnostics, strict)

    for dataset in ("sift100k", "gist100k"):
        render_suite(
            root / dataset / "figures",
            [row for row in fixed if row["Dataset"] == dataset],
            [row for row in matched if row["Dataset"] == dataset],
            [row for row in diagnostics if row["Dataset"] == dataset],
            [row for row in strict if row["Dataset"] == dataset],
        )

    paper = root / "paper_export"
    shutil.copyfile(figures / "strict_qualified_qps.png", paper / "candidate_figure.png")
    shutil.copyfile(figures / "strict_qualified_qps.svg", paper / "candidate_figure.svg")
    write_vector_pdf(paper / "candidate_figure.pdf", "Strict test-qualified QueryQPS",
                     strict_points)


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
