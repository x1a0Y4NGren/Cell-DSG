#!/usr/bin/env python3

import argparse
import csv
import struct
import subprocess
import tempfile
from pathlib import Path


def run(command: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(command, text=True, capture_output=True, check=False)


def write_frozen_ranges(path: Path, query_count: int, ratio: float) -> None:
    bounds = []
    for query in range(query_count):
        lower = query % 5
        bounds.extend((lower, 99 - lower, 0, 99, 0, 99))
    path.write_bytes(
        struct.pack("<IIII", 0x4D415247, 1, query_count, 3)
        + struct.pack(f"<{len(bounds)}i", *bounds)
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--auditor", type=Path, required=True)
    parser.add_argument("--attribute-generator", type=Path, required=True)
    parser.add_argument("--split-generator", type=Path, required=True)
    parser.add_argument("--python", required=True)
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        attrs = root / "attrs.bin"
        initial = root / "initial.bin"
        remaining = root / "remaining.bin"
        sidecar = root / "split.txt"
        occupancy = root / "occupancy.csv"
        promotions = root / "promotions.csv"
        selectivity = root / "selectivity.csv"
        ranges = root / "ranges"
        frozen = root / "frozen"
        frozen.mkdir()
        for token, ratio in (("01", 0.01), ("08", 0.08), ("64", 0.64)):
            write_frozen_ranges(
                frozen / f"range_{token}pct_top10_q20_N100_A3_ranges.bin",
                20,
                ratio,
            )

        generated = run(
            [
                args.python,
                str(args.attribute_generator),
                "--N",
                "100",
                "--attr-dim",
                "3",
                "--seed",
                "2025",
                "--value-max",
                "99",
                "--output",
                str(attrs),
            ]
        )
        assert generated.returncode == 0, generated.stderr
        split = run(
            [
                str(args.split_generator),
                "-N",
                "100",
                "-seed",
                "2025",
                "-initial_size",
                "25",
                "-initial_labels_path",
                str(initial),
                "-remaining_labels_path",
                str(remaining),
                "-sidecar_path",
                str(sidecar),
            ]
        )
        assert split.returncode == 0, split.stderr
        audited = run(
            [
                str(args.auditor),
                "-attrs_path",
                str(attrs),
                "-initial_labels_path",
                str(initial),
                "-remaining_labels_path",
                str(remaining),
                "-segments",
                "4",
                "-threshold",
                "6",
                "-batch_size",
                "10",
                "-query_count",
                "20",
                "-seed",
                "2025",
                "-occupancy_output",
                str(occupancy),
                "-promotion_output",
                str(promotions),
                "-selectivity_output",
                str(selectivity),
                "-ranges_dir",
                str(ranges),
                "-frozen_ranges_dir",
                str(frozen),
            ]
        )
        assert audited.returncode == 0, audited.stderr
        assert "[Phase8Audit]" in audited.stdout

        with occupancy.open(newline="", encoding="utf-8") as source:
            occupancy_rows = list(csv.DictReader(source))
        assert len(occupancy_rows) == 16
        assert sum(int(row["initial_occupancy"]) for row in occupancy_rows) == 25
        assert sum(int(row["final_occupancy"]) for row in occupancy_rows) == 100

        with promotions.open(newline="", encoding="utf-8") as source:
            promotion_rows = list(csv.DictReader(source))
        for row in promotion_rows:
            assert int(row["initial_occupancy"]) < 6
            assert int(row["final_occupancy"]) > 6
            assert int(row["estimated_crossing_batch"]) >= 1

        with selectivity.open(newline="", encoding="utf-8") as source:
            selectivity_rows = list(csv.DictReader(source))
        assert len(selectivity_rows) == 60
        expected = {"0.01": 1, "0.08": 8, "0.64": 64}
        for row in selectivity_rows:
            assert int(row["actual_count"]) == expected[row["target_ratio"]]
            query = int(row["query_id"])
            assert (int(row["a0_lower"]), int(row["a0_upper"])) == (
                query % 5,
                99 - query % 5,
            )
            assert int(row["logical_cells_intersected"]) >= int(
                row["nonempty_cells_intersected"]
            )
            assert float(row["a1_marginal_coverage"]) > 0.0
            assert float(row["a2_marginal_coverage"]) > 0.0
        assert len(list(ranges.glob("*_ranges.bin"))) == 3


if __name__ == "__main__":
    main()
