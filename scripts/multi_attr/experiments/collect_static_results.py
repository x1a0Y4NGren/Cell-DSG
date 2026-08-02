#!/usr/bin/env python3
"""Strictly collect Phase 3.5 static multi-attribute experiment logs."""

from __future__ import annotations

import argparse
import csv
import os
import re
import sys
import tempfile
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Iterable


RATIOS = (
    Decimal("0.01"),
    Decimal("0.02"),
    Decimal("0.04"),
    Decimal("0.08"),
    Decimal("0.16"),
    Decimal("0.32"),
    Decimal("0.64"),
)
RATIO_SET = frozenset(RATIOS)
NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"

LONG_COLUMNS = (
    "dataset",
    "N",
    "attr_dim",
    "seed",
    "query_num",
    "query_k",
    "range_ratio",
    "method",
    "segments_per_attr",
    "candidate_pool_size",
    "search_ef",
    "recall",
    "qps",
    "latency_ms",
    "index_size_bytes",
    "build_time_ms",
    "avg_touched_cells",
    "avg_touched_nodes",
    "avg_candidate_count",
    "avg_returned_after_filter",
    "incomplete_query_count",
)

SUMMARY_BASE_COLUMNS = (
    "dataset",
    "N",
    "attr_dim",
    "seed",
    "query_num",
    "query_k",
    "method",
    "segments_per_attr",
    "candidate_pool_size",
    "search_ef",
    "index_size_bytes",
    "build_time_ms",
)


class CollectionError(RuntimeError):
    pass


@dataclass(frozen=True)
class Config:
    values: dict[str, str]
    dataset: str
    n: int
    attr_dim: int
    seed: int
    query_num: int
    query_k: int
    search_ef: int
    candidate_pool_size: int
    segments: tuple[int, ...]


@dataclass(frozen=True)
class MethodSpec:
    name: str
    query_log: str
    prefix: str
    pattern: re.Pattern[str]
    approximate: bool
    build_log: str | None = None
    build_kind: str | None = None
    segment: int | None = None


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Collect strict long and wide static multi-attribute results."
    )
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--log-dir", required=True, type=Path)
    parser.add_argument("--long-csv", required=True, type=Path)
    parser.add_argument("--summary-csv", required=True, type=Path)
    return parser.parse_args()


def parse_nonnegative_integer(text: str, description: str) -> int:
    if not re.fullmatch(r"\d+", text):
        raise CollectionError(f"{description} must be a non-negative integer")
    return int(text)


def parse_positive_integer(text: str, description: str) -> int:
    value = parse_nonnegative_integer(text, description)
    if value == 0:
        raise CollectionError(f"{description} must be positive")
    return value


def validate_number(text: str, description: str) -> str:
    try:
        value = Decimal(text)
    except InvalidOperation as error:
        raise CollectionError(f"malformed numeric {description}: {text}") from error
    if not value.is_finite():
        raise CollectionError(f"numeric {description} must be finite: {text}")
    return text


def canonical_decimal(value: Decimal) -> str:
    if value == value.to_integral():
        return str(value.quantize(Decimal(1)))
    return format(value.normalize(), "f")


def load_config(path: Path) -> Config:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as error:
        raise CollectionError(f"failed to read run config {path}: {error}") from error
    values: dict[str, str] = {}
    for line_number, line in enumerate(lines, 1):
        if not line:
            continue
        if "=" not in line:
            raise CollectionError(
                f"malformed run config line {line_number}: expected key=value"
            )
        key, value = line.split("=", 1)
        if not key or key.strip() != key:
            raise CollectionError(f"malformed run config key on line {line_number}")
        if key in values:
            raise CollectionError(f"duplicate run config key: {key}")
        values[key] = value

    required = (
        "dataset",
        "n",
        "attr_dim",
        "seed",
        "query_num",
        "query_k",
        "search_ef",
        "candidate_pool_size",
        "segments_list",
    )
    missing = [key for key in required if key not in values]
    if missing:
        raise CollectionError(f"missing run config keys: {', '.join(missing)}")
    if not values["dataset"]:
        raise CollectionError("dataset must not be empty")

    segments_text = values["segments_list"].split()
    if not segments_text:
        raise CollectionError("segments_list must not be empty")
    segments = tuple(
        parse_positive_integer(item, "segments_list entry") for item in segments_text
    )
    if len(set(segments)) != len(segments):
        raise CollectionError("segments_list contains a duplicate segment")

    n = parse_positive_integer(values["n"], "n")
    attr_dim = parse_positive_integer(values["attr_dim"], "attr_dim")
    seed = parse_nonnegative_integer(values["seed"], "seed")
    query_num = parse_positive_integer(values["query_num"], "query_num")
    query_k = parse_positive_integer(values["query_k"], "query_k")
    search_ef = parse_positive_integer(values["search_ef"], "search_ef")
    candidate_pool = parse_positive_integer(
        values["candidate_pool_size"], "candidate_pool_size"
    )
    if attr_dim < 2:
        raise CollectionError("attr_dim must be at least 2")
    if query_k > candidate_pool or candidate_pool > n:
        raise CollectionError("query_k <= candidate_pool_size <= n is required")
    return Config(
        values=values,
        dataset=values["dataset"],
        n=n,
        attr_dim=attr_dim,
        seed=seed,
        query_num=query_num,
        query_k=query_k,
        search_ef=search_ef,
        candidate_pool_size=candidate_pool,
        segments=segments,
    )


def compile_pattern(expression: str) -> re.Pattern[str]:
    return re.compile("^" + expression + "$")


def method_specs(config: Config) -> list[MethodSpec]:
    scan = compile_pattern(
        rf"\[MA-Prefilter\]\[Range ratio (?P<ratio>{NUMBER})%\] "
        rf"Recall=(?P<recall>{NUMBER}) Latency=(?P<latency_ms>{NUMBER}) ms "
        rf"QPS=(?P<qps>{NUMBER}) AvgEligible=(?P<avg_candidate_count>{NUMBER}) "
        r"IncompleteQueryCount=(?P<incomplete_query_count>\d+)"
    )
    indexed = compile_pattern(
        rf"\[MA-Prefilter-Indexed\]\[Range ratio (?P<ratio>{NUMBER})%\] "
        rf"Recall=(?P<recall>{NUMBER}) Latency=(?P<latency_ms>{NUMBER}) ms "
        rf"QPS=(?P<qps>{NUMBER}) "
        rf"AvgPrimaryCandidateCount=(?P<avg_primary_candidate_count>{NUMBER}) "
        rf"AvgFinalCandidateCount=(?P<avg_candidate_count>{NUMBER}) "
        r"IncompleteQueryCount=(?P<incomplete_query_count>\d+)"
    )

    def postfilter(prefix: str) -> re.Pattern[str]:
        return compile_pattern(
            rf"\[{re.escape(prefix)}\]\[search_ef (?P<search_ef>\d+)\]"
            r"\[candidate_pool (?P<candidate_pool_size>\d+)\]"
            rf"\[Range ratio (?P<ratio>{NUMBER})%\] "
            rf"Recall=(?P<recall>{NUMBER}) Latency=(?P<latency_ms>{NUMBER}) ms "
            rf"QPS=(?P<qps>{NUMBER}) IndexSizeBytes=(?P<index_size_bytes>\d+) "
            r"IncompleteQueryCount=(?P<incomplete_query_count>\d+) "
            rf"AvgReturnedAfterFilter=(?P<avg_returned_after_filter>{NUMBER})"
        )

    winfilter = compile_pattern(
        r"\[MA-WinFilter-style\]\[search_ef (?P<search_ef>\d+)\]"
        r"\[candidate_pool (?P<candidate_pool_size>\d+)\]"
        rf"\[Range ratio (?P<ratio>{NUMBER})%\] "
        rf"Recall=(?P<recall>{NUMBER}) Latency=(?P<latency_ms>{NUMBER}) ms "
        rf"QPS=(?P<qps>{NUMBER}) IndexSizeBytes=(?P<index_size_bytes>\d+) "
        rf"AvgTouchedNodes=(?P<avg_touched_nodes>{NUMBER}) "
        rf"AvgCandidateCount=(?P<avg_candidate_count>{NUMBER}) "
        rf"AvgReturnedAfterFilter=(?P<avg_returned_after_filter>{NUMBER}) "
        r"IncompleteQueryCount=(?P<incomplete_query_count>\d+)"
    )
    specs = [
        MethodSpec(
            "MA-Prefiltering-Scan",
            "prefilter_scan.log",
            "[MA-Prefilter][Range ratio ",
            scan,
            False,
        ),
        MethodSpec(
            "MA-Prefiltering-Indexed",
            "prefilter_indexed.log",
            "[MA-Prefilter-Indexed][Range ratio ",
            indexed,
            False,
        ),
        MethodSpec(
            "MA-PostFiltering-HNSW",
            "hnsw_query.log",
            "[MA-Postfilter-HNSW][search_ef ",
            postfilter("MA-Postfilter-HNSW"),
            True,
            "hnsw_build.log",
            "hnsw",
        ),
        MethodSpec(
            "Primary-DSG + Secondary Filtering",
            "primary_dsg_query.log",
            "[Primary-DSG][search_ef ",
            postfilter("Primary-DSG"),
            True,
            "primary_dsg_build.log",
            "dsg",
        ),
        MethodSpec(
            "MA-WinFilter-style",
            "winfilter_query.log",
            "[MA-WinFilter-style][search_ef ",
            winfilter,
            True,
            "winfilter_build.log",
            "winfilter",
        ),
    ]
    for segment in sorted(config.segments):
        cell_pattern = compile_pattern(
            r"\[Cell-DSG\]\[segments (?P<segment>\d+)\]"
            r"\[search_ef (?P<search_ef>\d+)\]"
            r"\[candidate_pool (?P<candidate_pool_size>\d+)\]"
            rf"\[Range ratio (?P<ratio>{NUMBER})%\] "
            rf"Recall=(?P<recall>{NUMBER}) Latency=(?P<latency_ms>{NUMBER}) ms "
            rf"QPS=(?P<qps>{NUMBER}) IndexSizeBytes=(?P<index_size_bytes>\d+) "
            rf"AvgTouchedCells=(?P<avg_touched_cells>{NUMBER}) "
            rf"AvgCandidateCount=(?P<avg_candidate_count>{NUMBER}) "
            rf"AvgReturnedAfterFilter=(?P<avg_returned_after_filter>{NUMBER}) "
            r"IncompleteQueryCount=(?P<incomplete_query_count>\d+)"
        )
        specs.append(
            MethodSpec(
                "Cell-DSG",
                f"cell_dsg_s{segment}_query.log",
                "[Cell-DSG][segments ",
                cell_pattern,
                True,
                f"cell_dsg_s{segment}_build.log",
                "cell",
                segment,
            )
        )
    return specs


def parse_ratio(percent_text: str, path: Path) -> Decimal:
    validate_number(percent_text, f"range ratio in {path}")
    ratio = Decimal(percent_text) / Decimal(100)
    if ratio not in RATIO_SET:
        raise CollectionError(f"unexpected range ratio {percent_text}% in {path}")
    return ratio


def parse_query_log(
    path: Path, spec: MethodSpec, config: Config
) -> dict[Decimal, dict[str, str]]:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as error:
        raise CollectionError(f"missing query log {path}: {error}") from error
    records: dict[Decimal, dict[str, str]] = {}
    for line_number, line in enumerate(lines, 1):
        if not line.startswith(spec.prefix):
            continue
        match = spec.pattern.fullmatch(line)
        if match is None:
            raise CollectionError(
                f"malformed numeric or metric line in {path}:{line_number}"
            )
        values = match.groupdict()
        ratio = parse_ratio(values.pop("ratio"), path)
        if ratio in records:
            raise CollectionError(
                f"duplicate range ratio {canonical_decimal(ratio)} in {path}"
            )
        for key in (
            "recall",
            "latency_ms",
            "qps",
            "avg_primary_candidate_count",
            "avg_touched_cells",
            "avg_touched_nodes",
            "avg_candidate_count",
            "avg_returned_after_filter",
        ):
            if values.get(key) is not None:
                validate_number(values[key], f"{key} in {path}:{line_number}")
        for key in (
            "search_ef",
            "candidate_pool_size",
            "index_size_bytes",
            "incomplete_query_count",
            "segment",
        ):
            if values.get(key) is not None:
                parse_nonnegative_integer(values[key], f"{key} in {path}:{line_number}")
        if spec.approximate:
            if int(values["search_ef"]) != config.search_ef:
                raise CollectionError(
                    f"search_ef mismatch in {path}: expected {config.search_ef}, "
                    f"got {values['search_ef']}"
                )
            if int(values["candidate_pool_size"]) != config.candidate_pool_size:
                raise CollectionError(
                    f"candidate_pool_size mismatch in {path}: expected "
                    f"{config.candidate_pool_size}, got {values['candidate_pool_size']}"
                )
        if spec.segment is not None and int(values["segment"]) != spec.segment:
            raise CollectionError(
                f"segment mismatch in {path}: expected {spec.segment}, "
                f"got {values['segment']}"
            )
        records[ratio] = values
    missing = [canonical_decimal(ratio) for ratio in RATIOS if ratio not in records]
    if missing:
        raise CollectionError(
            f"missing ratio records for {spec.name} in {path}: {', '.join(missing)}"
        )
    return records


def parse_build_log(path: Path, kind: str, segment: int | None) -> dict[str, str]:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as error:
        raise CollectionError(f"missing build log {path}: {error}") from error
    if kind == "dsg":
        pattern = re.compile(
            rf"^\[DSG\]\[static\] Build finished in (?P<seconds>{NUMBER}) seconds$"
        )
    else:
        prefixes = {
            "hnsw": "MA-Postfilter-HNSW",
            "winfilter": "MA-WinFilter-style",
            "cell": "Cell-DSG",
        }
        prefix = prefixes[kind]
        pattern = re.compile(
            rf"^\[{re.escape(prefix)}\]\[build\] "
            rf"BuildTimeMs=(?P<build_time_ms>{NUMBER}) "
            r"IndexSizeBytes=(?P<index_size_bytes>\d+)\b.*$"
        )
    found: dict[str, str] | None = None
    for line_number, line in enumerate(lines, 1):
        match = pattern.fullmatch(line)
        if match is None:
            continue
        if found is not None:
            raise CollectionError(f"duplicate build metric in {path}")
        found = match.groupdict()
        if kind == "dsg":
            validate_number(found["seconds"], f"build seconds in {path}")
            milliseconds = Decimal(found["seconds"]) * Decimal(1000)
            found = {"build_time_ms": canonical_decimal(milliseconds)}
        else:
            validate_number(found["build_time_ms"], f"build_time_ms in {path}")
            parse_nonnegative_integer(found["index_size_bytes"], f"index size in {path}")
            if kind == "cell":
                segment_match = re.search(r"\bSegmentsPerAttr=(\d+)\b", line)
                if segment_match is None:
                    raise CollectionError(f"missing segment metric in {path}:{line_number}")
                actual = int(segment_match.group(1))
                if actual != segment:
                    raise CollectionError(
                        f"segment mismatch in {path}: expected {segment}, got {actual}"
                    )
    if found is not None:
        return found
    if any(line.startswith("[runner][reuse]") for line in lines):
        return {"build_time_ms": "", "index_size_bytes": ""}
    raise CollectionError(f"missing build metric or reuse marker in {path}")


def reject_unexpected_cell_logs(log_dir: Path, segments: Iterable[int]) -> None:
    expected = {f"cell_dsg_s{segment}_query.log" for segment in segments}
    actual = {path.name for path in log_dir.glob("cell_dsg_s*_query.log")}
    unexpected = sorted(actual - expected)
    if unexpected:
        raise CollectionError(
            "unexpected Cell-DSG segment query logs: " + ", ".join(unexpected)
        )


def collect_rows(config: Config, log_dir: Path) -> list[dict[str, str]]:
    if not log_dir.is_dir():
        raise CollectionError(f"log directory does not exist: {log_dir}")
    reject_unexpected_cell_logs(log_dir, config.segments)
    rows: list[dict[str, str]] = []
    for spec in method_specs(config):
        query_records = parse_query_log(log_dir / spec.query_log, spec, config)
        build = (
            parse_build_log(log_dir / spec.build_log, spec.build_kind, spec.segment)
            if spec.build_log is not None and spec.build_kind is not None
            else {}
        )
        query_index_sizes = {
            values.get("index_size_bytes", "")
            for values in query_records.values()
            if values.get("index_size_bytes", "")
        }
        if len(query_index_sizes) > 1:
            raise CollectionError(f"inconsistent index size in {spec.query_log}")
        query_index_size = next(iter(query_index_sizes), "")
        build_index_size = build.get("index_size_bytes", "")
        if build_index_size and query_index_size and build_index_size != query_index_size:
            raise CollectionError(
                f"build/query index size mismatch for {spec.name}: "
                f"{build_index_size} versus {query_index_size}"
            )
        index_size = query_index_size or build_index_size
        for ratio in RATIOS:
            metrics = query_records[ratio]
            row = {column: "" for column in LONG_COLUMNS}
            row.update(
                {
                    "dataset": config.dataset,
                    "N": str(config.n),
                    "attr_dim": str(config.attr_dim),
                    "seed": str(config.seed),
                    "query_num": str(config.query_num),
                    "query_k": str(config.query_k),
                    "range_ratio": canonical_decimal(ratio),
                    "method": spec.name,
                    "segments_per_attr": "" if spec.segment is None else str(spec.segment),
                    "candidate_pool_size": (
                        str(config.candidate_pool_size) if spec.approximate else ""
                    ),
                    "search_ef": str(config.search_ef) if spec.approximate else "",
                    "recall": metrics["recall"],
                    "qps": metrics["qps"],
                    "latency_ms": metrics["latency_ms"],
                    "index_size_bytes": index_size,
                    "build_time_ms": build.get("build_time_ms", ""),
                    "avg_touched_cells": metrics.get("avg_touched_cells") or "",
                    "avg_touched_nodes": metrics.get("avg_touched_nodes") or "",
                    "avg_candidate_count": metrics.get("avg_candidate_count") or "",
                    "avg_returned_after_filter": (
                        metrics.get("avg_returned_after_filter") or ""
                    ),
                    "incomplete_query_count": metrics["incomplete_query_count"],
                }
            )
            rows.append(row)
    return rows


def summary_columns() -> tuple[str, ...]:
    columns = list(SUMMARY_BASE_COLUMNS)
    for ratio in RATIOS:
        percent = int(ratio * 100)
        columns.extend(
            (
                f"recall_{percent}pct",
                f"qps_{percent}pct",
                f"latency_ms_{percent}pct",
                f"incomplete_query_count_{percent}pct",
            )
        )
    columns.append("incomplete_query_count_total")
    return tuple(columns)


def build_summary(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    result: list[dict[str, str]] = []
    group: list[dict[str, str]] = []
    current_key: tuple[str, str] | None = None

    def finish(items: list[dict[str, str]]) -> None:
        if not items:
            return
        first = items[0]
        row = {column: "" for column in summary_columns()}
        for column in SUMMARY_BASE_COLUMNS:
            row[column] = first[column]
        incomplete_total = 0
        for item in items:
            percent = int(Decimal(item["range_ratio"]) * 100)
            row[f"recall_{percent}pct"] = item["recall"]
            row[f"qps_{percent}pct"] = item["qps"]
            row[f"latency_ms_{percent}pct"] = item["latency_ms"]
            row[f"incomplete_query_count_{percent}pct"] = item[
                "incomplete_query_count"
            ]
            incomplete_total += int(item["incomplete_query_count"])
        row["incomplete_query_count_total"] = str(incomplete_total)
        result.append(row)

    for row in rows:
        key = (row["method"], row["segments_per_attr"])
        if current_key is not None and key != current_key:
            finish(group)
            group = []
        current_key = key
        group.append(row)
    finish(group)
    return result


def write_csv_temp(
    destination: Path, columns: tuple[str, ...], rows: list[dict[str, str]]
) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=destination.name + ".tmp.", dir=destination.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="raise")
            writer.writeheader()
            writer.writerows(rows)
            stream.flush()
            os.fsync(stream.fileno())
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return temporary


def publish_pair(
    long_path: Path,
    long_rows: list[dict[str, str]],
    summary_path: Path,
    summary_rows: list[dict[str, str]],
) -> None:
    if long_path.resolve() == summary_path.resolve():
        raise CollectionError("long and summary CSV paths must differ")
    long_temp = write_csv_temp(long_path, LONG_COLUMNS, long_rows)
    try:
        summary_temp = write_csv_temp(summary_path, summary_columns(), summary_rows)
    except BaseException:
        long_temp.unlink(missing_ok=True)
        raise

    destinations = (long_path, summary_path)
    temporaries = (long_temp, summary_temp)
    backups: list[Path | None] = [None, None]
    installed = [False, False]
    try:
        for index, destination in enumerate(destinations):
            if destination.exists():
                descriptor, name = tempfile.mkstemp(
                    prefix=destination.name + ".backup.", dir=destination.parent
                )
                os.close(descriptor)
                backup = Path(name)
                backup.unlink()
                os.replace(destination, backup)
                backups[index] = backup
        for index, (temporary, destination) in enumerate(
            zip(temporaries, destinations)
        ):
            os.replace(temporary, destination)
            installed[index] = True
    except BaseException:
        for index in range(1, -1, -1):
            if installed[index]:
                destinations[index].unlink(missing_ok=True)
            backup = backups[index]
            if backup is not None and backup.exists():
                os.replace(backup, destinations[index])
        for temporary in temporaries:
            temporary.unlink(missing_ok=True)
        raise
    for backup in backups:
        if backup is not None:
            backup.unlink(missing_ok=True)


def run(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    rows = collect_rows(config, args.log_dir)
    expected = (5 + len(config.segments)) * len(RATIOS)
    if len(rows) != expected:
        raise CollectionError(
            f"internal row-count mismatch: expected {expected}, got {len(rows)}"
        )
    summary = build_summary(rows)
    publish_pair(args.long_csv, rows, args.summary_csv, summary)


def main() -> int:
    try:
        run(parse_arguments())
    except (CollectionError, OSError, csv.Error) as error:
        print(f"collection error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
