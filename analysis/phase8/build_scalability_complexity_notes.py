#!/usr/bin/env python3
"""Build a local descriptive note from measured scalability summaries."""

from __future__ import annotations

import argparse
import csv
import math
import os
import re
import tempfile
from pathlib import Path


SOURCE_FACTS = (
    (
        "include/multi_attr/cell_dsg_metadata.h",
        ("segments_per_attr", "total_cells", "std::vector<CellRecord> cells"),
        "Persisted metadata records the partition resolution, logical-cell count, "
        "and non-empty cell records.",
    ),
    (
        "src/multi_attr/cell_dsg.cc",
        ("result.cell_id = impl_->partition->cellId", "impl_->partition->intersects"),
        "Insertion routes each label to one partition cell; query execution enumerates "
        "stored cells whose partition regions intersect the predicate.",
    ),
)
FORBIDDEN = re.compile(
    r"\b(asymptotic(?:ally)?|theorem|big[- ]?o|omega bound|proves?|guarantees?|"
    r"linear complexity|quadratic complexity|optimal complexity)\b|[ΘΩ]\s*\(",
    re.IGNORECASE,
)
MEASURED_FIELDS = (
    "RecallMatchedQPSMedian", "PeakRSSBytesMedian", "IndexSizeBytesMedian",
    "IndexSizeBytesPerObjectMedian", "CumulativeMaintenanceTimeMsMedian",
    "AverageTouchedCellsMedian", "TotalCellsMedian", "NonEmptyCellsMedian",
    "IndexedLabelCountMedian",
)


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames is None or not set(MEASURED_FIELDS).issubset(reader.fieldnames):
            raise ValueError("scalability summary lacks measured note fields")
        rows = list(reader)
    if not rows:
        raise ValueError("scalability summary is empty")
    return rows


def _measured(value: object, field: str, status: str) -> str:
    if value in (None, "", "NA"):
        if status == "SUCCESS" and field not in {
            "AverageTouchedCellsMedian", "TotalCellsMedian", "NonEmptyCellsMedian",
            "IndexedLabelCountMedian",
        }:
            raise ValueError(f"successful summary lacks measured {field}")
        return "NA"
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"invalid measured {field}") from error
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"invalid measured {field}")
    return format(number, ".12g")


def _source_facts(source_root: Path) -> list[str]:
    facts = []
    for relative, tokens, statement in SOURCE_FACTS:
        path = source_root / relative
        text = path.read_text(encoding="utf-8")
        if any(token not in text for token in tokens):
            raise ValueError(f"source-structure fact no longer matches {relative}")
        facts.append(f"- `{relative}`: {statement}")
    return facts


def build_note(result_root: Path, source_root: Path, output: Path) -> None:
    result_root, source_root, output = Path(result_root), Path(source_root), Path(output)
    rows = _rows(result_root / "scalability_summary.csv")
    source_facts = _source_facts(source_root)
    lines = [
        "# Measured scaling and source-structure notes",
        "",
        "This local note is descriptive. Numeric entries below are copied from "
        "`scalability_summary.csv`; resource-terminal entries remain `NA`.",
        "",
        "## Source-structure observations",
        "",
        *source_facts,
        "",
        "The insertion statement identifies cell routing only. The measured "
        "`AverageTouchedCellsMedian` field records query-side touched cells. The "
        "study does not record a batch-level insertion touched-cell count.",
        "",
        "## Measured rows",
        "",
        "| Scale | Method | Ratio | Status | RecallMatchedQPSMedian | "
        "PeakRSSBytesMedian | IndexSizeBytesMedian | "
        "IndexSizeBytesPerObjectMedian | CumulativeMaintenanceTimeMsMedian | "
        "AverageTouchedCellsMedian | TotalCellsMedian | NonEmptyCellsMedian | "
        "IndexedLabelCountMedian |",
        "| ---: | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | "
        "---: | ---: | ---: |",
    ]
    for row in sorted(rows, key=lambda item: (
        int(item["Scale"]), item["Method"], float(item["RangeRatio"])
    )):
        status = row["Status"]
        values = [_measured(row.get(field), field, status) for field in MEASURED_FIELDS]
        lines.append(
            f"| {int(row['Scale'])} | {row['Method']} | {row['RangeRatio']} | "
            f"{status} | " + " | ".join(values) + " |"
        )
    lines.extend([
        "",
        "`TotalCellsMedian`, `NonEmptyCellsMedian`, and "
        "`IndexedLabelCountMedian` report partition and local-index object volume "
        "for Cell-DSG rows. `IndexSizeBytesPerObjectMedian` reports persisted bytes "
        "per indexed object. `PeakRSSBytesMedian`, "
        "`CumulativeMaintenanceTimeMsMedian`, and `RecallMatchedQPSMedian` are "
        "measured resource, maintenance, and query-throughput summaries.",
        "",
        "These observations are limited to the frozen inputs, parameter grid, "
        "successful five-seed groups, and explicitly marked resource terminals.",
        "",
    ])
    text = "\n".join(lines)
    if FORBIDDEN.search(text):
        raise ValueError("generated note contains forbidden unmeasured claim language")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", dir=output.parent, prefix=f".{output.name}.",
            suffix=".tmp", delete=False,
        ) as handle:
            temporary = Path(handle.name)
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, output)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-root", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument(
        "--output", type=Path,
        default=Path(__file__).with_name("scalability_complexity_notes.md"),
    )
    args = parser.parse_args()
    try:
        build_note(args.result_root, args.source_root, args.output)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
