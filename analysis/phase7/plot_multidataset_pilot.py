#!/usr/bin/env python3
"""Render neutral single-seed Phase 7 pilot figures."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def save(plt, figures: Path, name: str, failures: list[str]) -> None:
    plt.figtext(0.5, 0.005, "single-seed pilot", ha="center", fontsize=8)
    plt.tight_layout(rect=(0, 0.03, 1, 1))
    plt.savefig(figures / f"{name}.png", dpi=160)
    plt.close()
    (figures / f"{name}.json").write_text(json.dumps({
        "label": "single-seed pilot", "failure_annotations": failures,
        "neutral_plotting": True,
    }, indent=2) + "\n", encoding="utf-8")


def pillow_fallback(result_root: Path, figures: Path, failures: list[str]) -> None:
    import binascii
    import struct
    import zlib

    def png_chunk(kind: bytes, payload: bytes) -> bytes:
        return (
            struct.pack(">I", len(payload)) + kind + payload
            + struct.pack(">I", binascii.crc32(kind + payload) & 0xFFFFFFFF)
        )

    def write_bars(path: Path, values: list[float]) -> None:
        width, height = 1000, 600
        pixels = bytearray([255] * (width * height * 3))
        def fill(left: int, top: int, right: int, bottom: int, colour: tuple[int, int, int]):
            for y in range(max(0, top), min(height, bottom)):
                for x in range(max(0, left), min(width, right)):
                    offset = (y * width + x) * 3
                    pixels[offset:offset + 3] = bytes(colour)
        fill(68, 70, 72, 522, (0, 0, 0))
        fill(68, 518, 952, 522, (0, 0, 0))
        maximum = max(values) if values else 1.0
        bar_width = max(4, 820 // max(1, len(values)))
        for index, value in enumerate(values):
            bar_height = int(400 * value / maximum) if maximum else 0
            left = 80 + index * bar_width
            fill(left, 520 - bar_height, left + max(2, bar_width - 2), 520,
                 (79, 129, 189))
        scanlines = bytearray()
        stride = width * 3
        for y in range(height):
            scanlines.append(0)
            scanlines.extend(pixels[y * stride:(y + 1) * stride])
        payload = (
            b"\x89PNG\r\n\x1a\n"
            + png_chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
            + png_chunk(b"tEXt", b"Description\x00single-seed pilot")
            + png_chunk(b"IDAT", zlib.compress(bytes(scanlines), 6))
            + png_chunk(b"IEND", b"")
        )
        path.write_bytes(payload)

    comparison = result_root / "comparison"
    fixed = rows(comparison / "fixed_budget_summary.csv")
    diagnostics = rows(comparison / "diagnostic_summary.csv")
    data = {
        "recall_vs_qps": [float(row["QueryQPS"]) for row in fixed],
        "maintenance_time": [float(row["MaintenanceTimeMs"]) for row in fixed],
        "peak_rss": [float(row["PeakRSS"]) for row in fixed],
        "cell_size_distribution": [float(row["MaxCellSize"]) for row in diagnostics],
        "average_touched_cells": [float(row["AvgTouchedCells"]) for row in diagnostics if row["AvgTouchedCells"]],
        "average_candidates": [float(row["AvgCandidates"]) for row in diagnostics if row["AvgCandidates"]],
        "stage_cell_representation": [float(row["DsgCells"]) for row in diagnostics],
        "validation_tuning_curves": [float(row["Recall"]) for row in fixed],
    }
    for name, values in data.items():
        write_bars(figures / f"{name}.png", values)
        (figures / f"{name}.json").write_text(json.dumps({
            "label": "single-seed pilot", "failure_annotations": failures,
            "neutral_plotting": True, "renderer": "stdlib PNG fallback",
        }, indent=2) + "\n", encoding="utf-8")


def run(result_root: Path) -> None:
    comparison = result_root / "comparison"
    figures = comparison / "figures"
    figures.mkdir(exist_ok=False)
    fixed = rows(comparison / "fixed_budget_summary.csv")
    matched = rows(comparison / "recall_matched_summary.csv")
    diagnostics = rows(comparison / "diagnostic_summary.csv")
    resources = rows(comparison / "resource_estimates.csv")
    failures = [
        f"{row['Dataset']} {row['RangeRatio']} {row['Method']}: unattainable"
        for row in matched if row["Attainable"] != "true"
    ]
    try:
        import matplotlib.pyplot as plt
    except ModuleNotFoundError:
        pillow_fallback(result_root, figures, failures)
        return

    plt.figure(figsize=(8, 5))
    for key in sorted({(row["Dataset"], row["RangeRatio"]) for row in fixed}):
        selected = [row for row in fixed if (row["Dataset"], row["RangeRatio"]) == key]
        plt.scatter([float(row["Recall"]) for row in selected],
                    [float(row["QueryQPS"]) for row in selected], label=f"{key[0]} {key[1]}")
    plt.xlabel("Recall"); plt.ylabel("QueryQPS"); plt.title("Recall vs QueryQPS")
    plt.legend(fontsize=7)
    save(plt, figures, "recall_vs_qps", failures)

    for name, field, title, ylabel in (
        ("maintenance_time", "MaintenanceTimeMs", "Cumulative maintenance time", "ms"),
        ("peak_rss", "PeakRSS", "Peak RSS", "KiB"),
        ("average_touched_cells", "AvgTouchedCells", "Average touched cells", "cells"),
        ("average_candidates", "AvgCandidates", "Average candidates", "candidates"),
    ):
        plt.figure(figsize=(8, 4))
        selected = [row for row in fixed if row["RangeRatio"] == "0.01" and row[field] != ""]
        labels = [f"{row['Dataset']}\n{row['Method']}" for row in selected]
        plt.bar(labels, [float(row[field]) for row in selected])
        plt.xticks(rotation=35, ha="right", fontsize=7); plt.ylabel(ylabel); plt.title(title)
        save(plt, figures, name, failures)

    plt.figure(figsize=(8, 4))
    for dataset in ("sift100k", "gist100k"):
        occupancy_path = result_root / dataset / "aggregated" / "cell_occupancy.csv"
        occupancy = rows(occupancy_path)
        final = max(int(row["batch_index"]) for row in occupancy)
        sizes = [int(row["cell_size"]) for row in occupancy if int(row["batch_index"]) == final]
        plt.plot(sorted(sizes), label=dataset)
    plt.xlabel("sorted logical cell"); plt.ylabel("cell size"); plt.title("Final cell-size distribution")
    plt.legend()
    save(plt, figures, "cell_size_distribution", failures)

    plt.figure(figsize=(8, 4))
    for dataset in ("sift100k", "gist100k"):
        selected = [row for row in diagnostics if row["Dataset"] == dataset]
        stages = [int(row["Stage"]) for row in selected]
        plt.plot(stages, [float(row["DsgCells"]) for row in selected], marker="o", label=f"{dataset} DSG")
        plt.plot(stages, [float(row["ExactListCells"]) for row in selected], marker="x", label=f"{dataset} exact")
    plt.xlabel("stage"); plt.ylabel("cells"); plt.title("Cell representation by stage"); plt.legend(fontsize=7)
    save(plt, figures, "stage_cell_representation", failures)

    plt.figure(figsize=(8, 4))
    plotted = False
    for dataset in ("sift100k", "gist100k"):
        trials_path = result_root / dataset / "tuning" / "all_trials.csv"
        trials = rows(trials_path)
        for ratio in sorted({row["range_ratio"] for row in trials}):
            selected = [row for row in trials if row["range_ratio"] == ratio]
            if selected:
                plt.plot([float(row["recall"]) for row in selected],
                         [float(row["query_qps"]) for row in selected], marker="o",
                         label=f"{dataset} {ratio}")
                plotted = True
    if not plotted:
        plt.text(0.5, 0.5, "No completed tuning trials", ha="center")
    plt.xlabel("validation recall"); plt.ylabel("QueryQPS"); plt.title("Validation tuning curves")
    if plotted: plt.legend(fontsize=7)
    save(plt, figures, "validation_tuning_curves", failures)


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
