#!/usr/bin/env python3

import argparse
from pathlib import Path

from run_phase8_distribution_preflight import (
    distribution_statistics,
    promotion_summary_rows,
    read_attributes,
    read_csv,
    write_csv,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Refresh Phase 8 aggregate CSVs")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    definitions = [
        ("Uniform", "uniform"),
        ("Zipf-1.2", "zipf-1.2"),
        ("Zipf-1.5", "zipf-1.5"),
        ("Zipf-2.0", "zipf-2.0"),
    ]
    attribute_rows = []
    promotion_rows = []
    for name, slug in definitions:
        directory = args.output / "workloads" / slug
        attribute_rows.extend(
            distribution_statistics(name, read_attributes(directory / "attributes.bin"))
        )
        promotion_rows.extend(
            promotion_summary_rows(
                name, read_csv(directory / "promotion_potential.csv")
            )
        )
    write_csv(
        args.output / "attribute_distribution_summary.csv",
        [
            "distribution", "attribute", "min", "max", "mean", "q1",
            "median", "q3", "unique_count", "zero_count", "maximum_count",
            "histogram_10_counts", "corr_a1_a2",
        ],
        attribute_rows,
    )
    write_csv(
        args.output / "promotion_potential.csv",
        [
            "distribution", "potential_promotion_cells", "cell_id",
            "initial_occupancy", "final_occupancy",
            "estimated_crossing_batch",
        ],
        promotion_rows,
    )


if __name__ == "__main__":
    main()
