#!/usr/bin/env python3

import argparse
import csv
import hashlib
import json
import math
import shutil
import struct
import subprocess
from pathlib import Path

import numpy as np


ATTR_MAGIC = 0x41545452
RANGE_MAGIC = 0x4D415247


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_attributes(path: Path) -> np.ndarray:
    with path.open("rb") as source:
        header = source.read(struct.calcsize("<IIQI"))
    if len(header) != struct.calcsize("<IIQI"):
        raise ValueError(f"truncated ATTR header: {path}")
    magic, version, count, dimension = struct.unpack("<IIQI", header)
    if magic != ATTR_MAGIC or version != 1 or count == 0 or dimension == 0:
        raise ValueError(f"invalid ATTR header: {path}")
    expected = len(header) + count * dimension * 4
    if path.stat().st_size != expected:
        raise ValueError(f"ATTR size mismatch: {path}")
    values = np.fromfile(path, dtype="<i4", offset=len(header))
    return values.reshape((count, dimension))


def read_ranges(path: Path) -> np.ndarray:
    with path.open("rb") as source:
        header = source.read(16)
    if len(header) != 16:
        raise ValueError(f"truncated RANGE header: {path}")
    magic, version, count, dimension = struct.unpack("<IIII", header)
    if magic != RANGE_MAGIC or version != 1 or dimension == 0:
        raise ValueError(f"invalid RANGE header: {path}")
    expected = 16 + count * dimension * 2 * 4
    if path.stat().st_size != expected:
        raise ValueError(f"RANGE size mismatch: {path}")
    values = np.fromfile(path, dtype="<i4", offset=16)
    return values.reshape((count, dimension, 2))


def write_ranges(path: Path, predicates: np.ndarray) -> None:
    if predicates.ndim != 3 or predicates.shape[2] != 2:
        raise ValueError("RANGE predicates must have shape (Q, A, 2)")
    path.parent.mkdir(parents=True, exist_ok=True)
    header = struct.pack(
        "<IIII", RANGE_MAGIC, 1, predicates.shape[0], predicates.shape[1]
    )
    path.write_bytes(header + predicates.astype("<i4", copy=False).tobytes())


def eligible_counts(attributes: np.ndarray, predicates: np.ndarray) -> np.ndarray:
    if predicates.shape[1] != attributes.shape[1]:
        raise ValueError("predicate and attribute dimensions differ")
    counts = np.empty(predicates.shape[0], dtype=np.int64)
    for index, bounds in enumerate(predicates):
        mask = np.ones(attributes.shape[0], dtype=bool)
        for dimension in range(attributes.shape[1]):
            mask &= attributes[:, dimension] >= bounds[dimension, 0]
            mask &= attributes[:, dimension] <= bounds[dimension, 1]
        counts[index] = int(mask.sum())
    return counts


def assert_identical_a0(
    ranges_by_distribution: dict[str, np.ndarray],
) -> None:
    if not ranges_by_distribution:
        raise RuntimeError("a0 equality check requires distributions")
    reference_name, reference = next(iter(ranges_by_distribution.items()))
    reference_a0 = reference[:, 0, :]
    for name, predicates in ranges_by_distribution.items():
        if predicates.shape != reference.shape or not np.array_equal(
            predicates[:, 0, :], reference_a0
        ):
            raise RuntimeError(
                f"a0 bounds differ between {reference_name} and {name}"
            )


def summarize(values) -> dict[str, float]:
    data = np.asarray(list(values), dtype=np.float64)
    if data.size == 0:
        raise ValueError("cannot summarize empty values")
    q1, median, q3 = np.quantile(data, [0.25, 0.5, 0.75])
    return {
        "min": float(data.min()),
        "q1": float(q1),
        "median": float(median),
        "q3": float(q3),
        "max": float(data.max()),
        "mean": float(data.mean()),
        "std": float(data.std()),
    }


def range_width_summary_rows(rows: list[dict]) -> list[dict]:
    groups: dict[tuple[str, str], list[dict]] = {}
    for row in rows:
        groups.setdefault(
            (row["distribution"], str(row["target_ratio"])), []
        ).append(row)
    output = []
    for (distribution, ratio), group in sorted(groups.items()):
        result = {"distribution": distribution, "target_ratio": ratio}
        a0 = summarize(float(row["a0_width"]) for row in group)
        result.update({
            "a0_width_min": a0["min"],
            "a0_width_median": a0["median"],
            "a0_width_max": a0["max"],
            "a0_width_mean": a0["mean"],
        })
        for dimension in ("a1", "a2"):
            width = summarize(float(row[f"{dimension}_width"]) for row in group)
            coverage = summarize(
                float(row[f"{dimension}_marginal_coverage"]) for row in group
            )
            for field in ("min", "q1", "median", "q3", "max", "mean"):
                result[f"{dimension}_width_{field}"] = width[field]
                result[f"{dimension}_coverage_{field}"] = coverage[field]
        output.append(result)
    return output


def touched_cell_summary_rows(rows: list[dict]) -> list[dict]:
    groups: dict[tuple[str, str], list[dict]] = {}
    for row in rows:
        groups.setdefault(
            (row["distribution"], str(row["target_ratio"])), []
        ).append(row)
    output = []
    for (distribution, ratio), group in sorted(groups.items()):
        result = {"distribution": distribution, "target_ratio": ratio}
        for name, source in (
            ("logical", "logical_cells_intersected"),
            ("nonempty", "nonempty_cells_intersected"),
        ):
            stats = summarize(float(row[source]) for row in group)
            for field in ("min", "q1", "median", "q3", "max", "mean"):
                result[f"{name}_{field}"] = stats[field]
        output.append(result)
    return output


def run(command: list[str]) -> subprocess.CompletedProcess[str]:
    completed = subprocess.run(command, text=True, capture_output=True, check=False)
    if completed.returncode != 0:
        raise RuntimeError(
            f"command failed ({completed.returncode}): {' '.join(command)}\n"
            f"stdout:\n{completed.stdout}\nstderr:\n{completed.stderr}"
        )
    return completed


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as source:
        return list(csv.DictReader(source))


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def occupancy_summary(distribution: str, stage: str, values: list[int]) -> dict:
    nonempty = [value for value in values if value > 0]
    stats = summarize(nonempty)
    logical_stats = summarize(values)
    total = sum(nonempty)
    mean = stats["mean"]
    absolute = sum(abs(left - right) for left in values for right in values)
    gini = absolute / (2.0 * len(values) * total) if total else 0.0
    return {
        "distribution": distribution,
        "stage": stage,
        "non_empty_cells": len(nonempty),
        "min_occupancy": stats["min"],
        "q1": stats["q1"],
        "median": stats["median"],
        "q3": stats["q3"],
        "max_occupancy": stats["max"],
        "mean": mean,
        "std": stats["std"],
        "coefficient_of_variation": (
            logical_stats["std"] / logical_stats["mean"]
            if logical_stats["mean"]
            else 0.0
        ),
        "largest_cell_share": max(nonempty) / total,
        "smallest_nonempty_cell_share": min(nonempty) / total,
        "gini": gini,
        "cells_lt_64": sum(value < 64 for value in values),
        "cells_eq_64": sum(value == 64 for value in values),
        "cells_gt_64": sum(value > 64 for value in values),
    }


def distribution_statistics(name: str, attributes: np.ndarray) -> dict:
    a1 = attributes[:, 1].astype(np.float64)
    a2 = attributes[:, 2].astype(np.float64)
    correlation = float(np.corrcoef(a1, a2)[0, 1])
    def row(attribute: str, values: np.ndarray) -> dict:
        histogram, _ = np.histogram(values, bins=10)
        q1, q3 = np.quantile(values, [0.25, 0.75])
        return {
            "distribution": name,
            "attribute": attribute,
            "min": int(values.min()),
            "max": int(values.max()),
            "mean": float(values.mean()),
            "q1": float(q1),
            "median": float(np.median(values)),
            "q3": float(q3),
            "unique_count": int(np.unique(values).size),
            "zero_count": int(np.count_nonzero(values == 0)),
            "maximum_count": int(np.count_nonzero(values == values.max())),
            "histogram_10_counts": json.dumps(
                histogram.tolist(), separators=(",", ":")
            ),
            "corr_a1_a2": correlation,
        }
    return row("a1", a1), row("a2", a2)


def promotion_summary_rows(distribution: str, candidates: list[dict]) -> list[dict]:
    count = len(candidates)
    if not candidates:
        return [{
            "distribution": distribution,
            "potential_promotion_cells": 0,
            "cell_id": "",
            "initial_occupancy": "",
            "final_occupancy": "",
            "estimated_crossing_batch": "",
        }]
    return [
        {
            "distribution": distribution,
            "potential_promotion_cells": count,
            **candidate,
        }
        for candidate in candidates
    ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Phase 8 distribution preflight")
    parser.add_argument("--attribute-generator", type=Path, required=True)
    parser.add_argument("--auditor", type=Path, required=True)
    parser.add_argument("--python", required=True)
    parser.add_argument("--uniform-attrs", type=Path, required=True)
    parser.add_argument("--initial-labels", type=Path, required=True)
    parser.add_argument("--remaining-labels", type=Path, required=True)
    parser.add_argument("--legacy-ranges", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--query-count", type=int, default=200)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise SystemExit(f"output exists; refusing overwrite: {args.output}")
    args.output.mkdir(parents=True)
    workloads = args.output / "workloads"
    workloads.mkdir()
    definitions = [
        ("Uniform", None),
        ("Zipf-0.50", 0.50),
        ("Zipf-0.75", 0.75),
        ("Zipf-0.90", 0.90),
    ]
    frozen_ranges_dir = args.output / "frozen_formal_ranges"
    frozen_ranges_dir.mkdir()
    frozen_by_ratio = {}
    for source in sorted(args.legacy_ranges.glob("*_ranges.bin")):
        ratio = (
            0.01 if "01pct" in source.name
            else 0.08 if "08pct" in source.name
            else 0.64
        )
        predicates = read_ranges(source)
        if predicates.shape[0] < args.query_count:
            raise RuntimeError(f"frozen RANGE has too few queries: {source}")
        predicates = predicates[:args.query_count].copy()
        destination = frozen_ranges_dir / (
            f"range_{int(round(ratio * 100)):02d}pct_top10_"
            f"q{args.query_count}_N100000_A3_ranges.bin"
        )
        write_ranges(destination, predicates)
        frozen_by_ratio[f"{ratio:.2f}"] = predicates
    if set(frozen_by_ratio) != {"0.01", "0.08", "0.64"}:
        raise RuntimeError("frozen formal RANGE set is incomplete")
    attribute_rows = []
    occupancy_rows = []
    promotion_rows = []
    selectivity_rows = []
    generated_ranges_by_ratio: dict[str, dict[str, np.ndarray]] = {
        ratio: {} for ratio in frozen_by_ratio
    }
    checksums = {}
    for name, theta in definitions:
        directory = workloads / name.lower()
        directory.mkdir()
        attrs = directory / "attributes.bin"
        manifest = directory / "attribute_manifest.json"
        if theta is None:
            shutil.copyfile(args.uniform_attrs, attrs)
            checksums[name] = {"attributes": sha256_file(attrs)}
        else:
            run(
                [
                    args.python,
                    str(args.attribute_generator),
                    "--N", "100000",
                    "--attr-dim", "3",
                    "--seed", "2025",
                    "--value-max", "99999",
                    "--distribution", "zipf",
                    "--zipf-theta", str(theta),
                    "--output", str(attrs),
                    "--manifest", str(manifest),
                ]
            )
            checksums[name] = {
                "attributes": sha256_file(attrs),
                "attribute_manifest": sha256_file(manifest),
            }
        values = read_attributes(attrs)
        if not np.array_equal(values[:, 0], np.arange(100000, dtype=np.int32)):
            raise RuntimeError(f"{name}: a0 is not label")
        attribute_rows.extend(distribution_statistics(name, values))
        occupancy = directory / "cell_occupancy.csv"
        promotions = directory / "promotion_potential.csv"
        selectivity = directory / "query_selectivity.csv"
        ranges = directory / "ranges"
        run(
            [
                str(args.auditor),
                "-attrs_path", str(attrs),
                "-initial_labels_path", str(args.initial_labels),
                "-remaining_labels_path", str(args.remaining_labels),
                "-segments", "4",
                "-threshold", "64",
                "-batch_size", "5000",
                "-query_count", str(args.query_count),
                "-query_k", "10",
                "-seed", "2025",
                "-occupancy_output", str(occupancy),
                "-promotion_output", str(promotions),
                "-selectivity_output", str(selectivity),
                "-ranges_dir", str(ranges),
                "-frozen_ranges_dir", str(frozen_ranges_dir),
            ]
        )
        cells = read_csv(occupancy)
        occupancy_rows.append(
            occupancy_summary(name, "initial_25k", [int(row["initial_occupancy"]) for row in cells])
        )
        occupancy_rows.append(
            occupancy_summary(name, "final_100k", [int(row["final_occupancy"]) for row in cells])
        )
        promotion_rows.extend(promotion_summary_rows(name, read_csv(promotions)))
        for row in read_csv(selectivity):
            row["distribution"] = name
            row["generator"] = "distribution_matched_frozen_a0"
            selectivity_rows.append(row)
        for range_path in sorted(ranges.glob("*.bin")):
            ratio = (
                "0.01" if "01pct" in range_path.name
                else "0.08" if "08pct" in range_path.name
                else "0.64"
            )
            generated_ranges_by_ratio[ratio][name] = read_ranges(range_path)
        checksums[name]["ranges"] = {
            path.name: sha256_file(path) for path in sorted(ranges.glob("*.bin"))
        }
    for ratio, ranges_by_distribution in generated_ranges_by_ratio.items():
        assert_identical_a0(ranges_by_distribution)
        if not np.array_equal(
            next(iter(ranges_by_distribution.values()))[:, 0, :],
            frozen_by_ratio[ratio][:, 0, :],
        ):
            raise RuntimeError(f"generated a0 differs from frozen formal a0: {ratio}")
    write_csv(
        args.output / "attribute_distribution_summary.csv",
        ["distribution", "attribute", "min", "max", "mean", "q1", "median", "q3", "unique_count", "zero_count", "maximum_count", "histogram_10_counts", "corr_a1_a2"],
        attribute_rows,
    )
    write_csv(
        args.output / "cell_occupancy_summary.csv",
        list(occupancy_rows[0]),
        occupancy_rows,
    )
    write_csv(
        args.output / "promotion_potential.csv",
        ["distribution", "potential_promotion_cells", "cell_id", "initial_occupancy", "final_occupancy", "estimated_crossing_batch"],
        promotion_rows,
    )
    write_csv(
        args.output / "query_selectivity_details.csv",
        ["distribution", "generator", "target_ratio", "query_id",
         "target_count", "actual_count", "absolute_error", "relative_error",
         "eligible_fraction", "a0_lower", "a0_upper", "a0_width",
         "a1_lower", "a1_upper", "a1_width", "a1_marginal_coverage",
         "a2_lower", "a2_upper", "a2_width", "a2_marginal_coverage",
         "logical_cells_intersected", "nonempty_cells_intersected"],
        selectivity_rows,
    )
    summary_rows = []
    groups = {}
    for row in selectivity_rows:
        key = (row["distribution"], row["generator"], str(row["target_ratio"]))
        groups.setdefault(key, []).append(float(row["eligible_fraction"]))
    tolerance = {
        "0.01": (0.009, 0.011),
        "0.08": (0.077, 0.083),
        "0.64": (0.637, 0.643),
    }
    grouped_detail = {}
    for row in selectivity_rows:
        key = (row["distribution"], row["generator"], str(row["target_ratio"]))
        grouped_detail.setdefault(key, []).append(row)
    for (distribution, generator, ratio), fractions in sorted(groups.items()):
        row = {"distribution": distribution, "generator": generator, "target_ratio": ratio}
        row.update(summarize(fractions))
        detail = grouped_detail[(distribution, generator, ratio)]
        lower, upper = tolerance[ratio]
        row["exact_target_miss_count"] = sum(
            int(item["actual_count"] if "actual_count" in item else item["eligible_count"])
            != int(item["target_count"])
            for item in detail
        )
        row["diagnostic_tolerance_miss_count"] = sum(
            not (lower <= float(item["eligible_fraction"]) <= upper)
            for item in detail
        )
        summary_rows.append(row)
    write_csv(
        args.output / "query_selectivity_summary.csv",
        ["distribution", "generator", "target_ratio", "min", "q1", "median", "q3", "max", "mean", "std", "exact_target_miss_count", "diagnostic_tolerance_miss_count"],
        summary_rows,
    )
    width_rows = range_width_summary_rows(selectivity_rows)
    write_csv(
        args.output / "query_range_width_summary.csv",
        list(width_rows[0]),
        width_rows,
    )
    touched_rows = touched_cell_summary_rows(selectivity_rows)
    write_csv(
        args.output / "query_touched_cells_summary.csv",
        list(touched_rows[0]),
        touched_rows,
    )
    checksums["frozen_formal_ranges"] = {
        path.name: sha256_file(path)
        for path in sorted(frozen_ranges_dir.glob("*.bin"))
    }
    (args.output / "checksums.json").write_text(
        json.dumps(checksums, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (args.output / "smoke_results.csv").write_text(
        "distribution,exit_code,recall,qps,promotion_count,non_empty_cells,dsg_cells,exact_list_cells,peak_rss_kib\n",
        encoding="utf-8",
    )
    print(f"[Phase8Preflight] Output={args.output}")


if __name__ == "__main__":
    main()
