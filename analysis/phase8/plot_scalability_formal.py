#!/usr/bin/env python3
"""Generate neutral Phase 8 scalability diagnostics without zero imputation."""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import math
import os
import subprocess
import tempfile
from collections import OrderedDict
from pathlib import Path


SCALES = ((100_000, "100k"), (250_000, "250k"),
          (500_000, "500k"), (1_000_000, "1m"))
METHODS = ("Cell-DSG", "HNSW-PF", "Primary-DSG", "WinFilter-P1")
COLORS = {
    "Cell-DSG": "#3b6fb6", "HNSW-PF": "#d27732",
    "Primary-DSG": "#4a9b72", "WinFilter-P1": "#8a63a8",
}
DASHES = {"0.01": "", "0.08": "8 4", "0.64": "2 4"}
RESOURCE_STATUSES = {"RESOURCE_LIMIT_RSS", "NOT_ATTEMPTED_AFTER_RESOURCE_LIMIT"}


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no schema: {path}")
        return list(reader)


def _number(value: object) -> float | None:
    if value in (None, "", "NA"):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"invalid plot value: {value}") from error
    if not math.isfinite(result) or result < 0:
        raise ValueError(f"invalid plot value: {value}")
    return result


def _chunks(points: list[tuple[int, float | None]]) -> list[list[tuple[int, float]]]:
    chunks: list[list[tuple[int, float]]] = []
    current: list[tuple[int, float]] = []
    for scale, value in points:
        if value is None:
            if current:
                chunks.append(current)
                current = []
        else:
            current.append((scale, value))
    if current:
        chunks.append(current)
    return chunks


def _svg(path: Path, rows: list[dict[str, str]], metric: str, title: str,
         ylabel: str, cap_bytes: int | None = None, all_ratios: bool = False) -> None:
    width, height = 960, 580
    left, right, top, bottom = 100, 40, 65, 105
    scale_values = [scale for scale, _ in SCALES]
    by_coordinate = {(int(row["Scale"]), row["Method"], row["RangeRatio"]): row
                     for row in rows}
    expected_count = len(rows)
    if len(by_coordinate) != expected_count:
        raise ValueError("duplicate scalability plot coordinate")
    ratios = ("0.01", "0.08", "0.64") if all_ratios else ("0.01",)
    series = OrderedDict()
    resources = []
    for method in METHODS:
        for ratio in ratios:
            label = f"{method} {ratio}" if all_ratios else method
            points = []
            for scale in scale_values:
                row = by_coordinate.get((scale, method, ratio))
                if row is None:
                    points.append((scale, None))
                    continue
                status = row["Status"]
                if status == "SUCCESS":
                    value = _number(row.get(metric))
                    if value is None:
                        raise ValueError(f"successful plot row lacks {metric}")
                    points.append((scale, value))
                elif status in RESOURCE_STATUSES:
                    if _number(row.get(metric)) is not None:
                        raise ValueError("resource plot row contains performance value")
                    points.append((scale, None))
                    resources.append((scale, method, ratio, status))
                else:
                    raise ValueError(f"invalid plot terminal status: {status}")
            series[label] = (method, ratio, points)
    values = [value for _, _, points in series.values() for _, value in points
              if value is not None]
    if cap_bytes is not None:
        if cap_bytes <= 0:
            raise ValueError("RSS cap must be positive")
        values.append(float(cap_bytes))
    maximum = max(values) if values else 1.0
    upper = maximum * 1.08 if maximum else 1.0

    def x(scale: int) -> float:
        return left + scale_values.index(scale) * (width - left - right) / 3

    def y(value: float) -> float:
        return top + (upper - value) / upper * (height - top - bottom)

    output = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" data-missing-policy="discontinuity">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{width / 2}" y="34" text-anchor="middle" '
        f'font-family="sans-serif" font-size="20">{html.escape(title)}</text>',
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{height-bottom}" stroke="#333"/>',
        f'<line x1="{left}" y1="{height-bottom}" x2="{width-right}" '
        f'y2="{height-bottom}" stroke="#333"/>',
    ]
    for tick in range(6):
        value = upper * tick / 5
        yy = y(value)
        output.extend([
            f'<line x1="{left}" y1="{yy:.2f}" x2="{width-right}" y2="{yy:.2f}" '
            'stroke="#e1e1e1"/>',
            f'<text x="{left-8}" y="{yy+4:.2f}" text-anchor="end" '
            f'font-family="sans-serif" font-size="12">{value:.4g}</text>',
        ])
    for scale, label in SCALES:
        output.append(
            f'<text x="{x(scale):.2f}" y="{height-bottom+27}" text-anchor="middle" '
            f'font-family="sans-serif" font-size="13">{label}</text>'
        )
    output.append(
        f'<text transform="translate(24 {height/2}) rotate(-90)" text-anchor="middle" '
        f'font-family="sans-serif" font-size="14">{html.escape(ylabel)}</text>'
    )
    if cap_bytes is not None:
        yy = y(float(cap_bytes))
        output.extend([
            f'<line x1="{left}" y1="{yy:.2f}" x2="{width-right}" y2="{yy:.2f}" '
            f'stroke="#555" stroke-width="2" stroke-dasharray="10 5" '
            f'data-cap-bytes="{cap_bytes}"/>',
            f'<text x="{width-right-2}" y="{yy-7:.2f}" text-anchor="end" '
            f'font-family="sans-serif" font-size="12">Frozen RSS cap: {cap_bytes} bytes</text>',
        ])
    for index, (label, (method, ratio, points)) in enumerate(series.items()):
        color = COLORS[method]
        dash = f' stroke-dasharray="{DASHES[ratio]}"' if DASHES[ratio] else ""
        for chunk in _chunks(points):
            if len(chunk) > 1:
                coordinates = " ".join(f"{x(scale):.2f},{y(value):.2f}"
                                       for scale, value in chunk)
                output.append(
                    f'<polyline points="{coordinates}" fill="none" stroke="{color}" '
                    f'stroke-width="2.4"{dash} data-series="{html.escape(label)}"/>'
                )
            for scale, value in chunk:
                output.append(
                    f'<circle cx="{x(scale):.2f}" cy="{y(value):.2f}" r="4" '
                    f'fill="{color}" data-scale="{scale}" data-value="{value:.12g}"/>'
                )
        legend_column = index % 4
        legend_row = index // 4
        lx = left + legend_column * 205
        ly = height - 54 + legend_row * 18
        output.extend([
            f'<line x1="{lx}" y1="{ly}" x2="{lx+22}" y2="{ly}" '
            f'stroke="{color}" stroke-width="3"{dash}/>',
            f'<text x="{lx+28}" y="{ly+4}" font-family="sans-serif" '
            f'font-size="11">{html.escape(label)}</text>',
        ])
    marker_y = height - bottom - 13
    seen_markers = set()
    for scale, method, ratio, status in resources:
        identity = (scale, method)
        if identity in seen_markers:
            continue
        seen_markers.add(identity)
        xx = x(scale)
        color = COLORS[method]
        output.extend([
            f'<g data-status="{status}" data-scale="{scale}" '
            f'data-method="{html.escape(method)}">',
            f'<path d="M {xx-5:.2f} {marker_y-5:.2f} L {xx+5:.2f} {marker_y+5:.2f} '
            f'M {xx+5:.2f} {marker_y-5:.2f} L {xx-5:.2f} {marker_y+5:.2f}" '
            f'stroke="{color}" stroke-width="2.5"/>',
            f'<text x="{xx:.2f}" y="{marker_y-9:.2f}" text-anchor="middle" '
            f'font-family="sans-serif" font-size="11" fill="{color}">RL</text>',
            '</g>',
        ])
    output.append("</svg>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(output) + "\n", encoding="utf-8")


def generate_svgs(root: Path, cap_bytes: int) -> list[Path]:
    root = Path(root)
    data = _rows(root / "scalability_summary.csv")
    coordinates = {
        (int(row["Scale"]), row["Method"], row["RangeRatio"]) for row in data
    }
    expected = {
        (scale, method, ratio) for scale, _slug in SCALES
        for method in METHODS for ratio in ("0.01", "0.08", "0.64")
    }
    if len(data) != 48 or coordinates != expected:
        raise ValueError(
            f"scalability plot summary requires exact 48 coordinates; "
            f"observed {len(data)} rows/{len(coordinates)} unique"
        )
    output = root / "plots"
    specifications = (
        ("diagnostic_scalability_qps", "RecallMatchedQPSMedian",
         "Recall-matched query throughput by scale", "QPS", None, True),
        ("diagnostic_scalability_rss", "PeakRSSBytesMedian",
         "Authoritative peak process-tree RSS by scale", "Bytes", cap_bytes, False),
        ("diagnostic_scalability_index", "IndexSizeBytesMedian",
         "Persisted index bytes by scale", "Bytes", None, False),
        ("diagnostic_scalability_maintenance", "CumulativeMaintenanceTimeMsMedian",
         "Cumulative maintenance time by scale", "Milliseconds", None, False),
    )
    paths = []
    for stem, metric, title, ylabel, cap, all_ratios in specifications:
        path = output / f"{stem}.svg"
        _svg(path, data, metric, title, ylabel, cap, all_ratios)
        paths.append(path)
    return paths


def convert_svg(svg: Path, converter: str = "convert") -> list[Path]:
    targets = []
    for extension in ("png", "pdf"):
        target = svg.with_suffix(f".{extension}")
        completed = subprocess.run(
            [converter, str(svg), str(target)], capture_output=True, check=False
        )
        if completed.returncode or not target.is_file() or target.stat().st_size == 0:
            raise ValueError(
                f"ImageMagick conversion failed for {target}: "
                + completed.stderr.decode(errors="replace")
            )
        targets.append(target)
    return targets


def _refresh_checksums(root: Path) -> None:
    catalog = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"refusing symlink in result tree: {path.relative_to(root)}")
        if not path.is_file():
            continue
        relative = path.relative_to(root).as_posix()
        if relative in {"checksums.json", "completion_status.json"}:
            continue
        data = path.read_bytes()
        catalog[relative] = {
            "size": len(data), "sha256": hashlib.sha256(data).hexdigest(),
        }
    destination = root / "checksums.json"
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=root, prefix=".checksums.", suffix=".tmp",
        delete=False,
    ) as output:
        json.dump(catalog, output, indent=2, sort_keys=True)
        output.write("\n")
        temporary = Path(output.name)
    os.replace(temporary, destination)


def run(root: Path, converter: str = "convert") -> None:
    root = Path(root)
    with (root / "manifest.json").open(encoding="utf-8") as source:
        manifest = json.load(source)
    cap = manifest.get("safe_child_rss_cap_bytes")
    if isinstance(cap, bool) or not isinstance(cap, int) or cap <= 0:
        raise ValueError("manifest safe_child_rss_cap_bytes is invalid")
    for svg in generate_svgs(root, cap):
        convert_svg(svg, converter)
    _refresh_checksums(root)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-root", type=Path, required=True)
    parser.add_argument("--converter", default="convert")
    args = parser.parse_args()
    try:
        run(args.result_root, args.converter)
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
