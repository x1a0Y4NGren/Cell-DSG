#!/usr/bin/env python3
"""Strictly validate Dynamic Cell-DSG experiment logs."""

from __future__ import annotations

import argparse
import csv
import math
import os
import re
import sys
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path


RATIO_PCTS = (1, 2, 4, 8, 16, 32, 64)
RATIO_FRACTIONS = tuple(Decimal(value) / Decimal(100) for value in RATIO_PCTS)
METHOD = "Dynamic-Cell-DSG"
LONG_COLUMNS = (
    "dataset",
    "N",
    "attr_dim",
    "seed",
    "query_num",
    "query_k",
    "segments_per_attr",
    "initial_ratio",
    "initial_size",
    "remaining_size",
    "range_ratio",
    "method",
    "candidate_pool_size",
    "search_ef",
    "build_time_ms",
    "insert_time_ms",
    "insert_qps",
    "inserted_count",
    "brute_to_dsg_transition_count",
    "query_recall",
    "query_qps",
    "query_latency_ms",
    "partial_index_size_bytes",
    "avg_touched_cells",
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
    "initial_ratio",
    "initial_size",
    "remaining_size",
    "candidate_pool_size",
    "search_ef",
    "build_time_ms",
    "insert_time_ms",
    "insert_qps",
    "inserted_count",
    "brute_to_dsg_transition_count",
    "partial_index_size_bytes",
)
HEADER_FIELDS = (
    "method", "segments_per_attr", "initial_ratio", "search_ef",
    "candidate_pool_size", "query_k", "min_cell_size", "seed",
)

CONFIGURATION_PATH_KEYS = (
    "build_dir", "dataset_path", "query_path", "attrs_path", "gt_root",
    "result_dir", "index_root", "log_dir", "remaining_root",
)
CONFIGURATION_KEYS = (
    "git_commit", "git_branch", *CONFIGURATION_PATH_KEYS, "dataset", "n",
    "attr_dim", "seed", "query_num", "query_k", "search_ef",
    "candidate_pool_size", "segments_list", "initial_ratios", "configurations",
    "min_cell_size", "dsg_k", "dsg_ef_construction", "dsg_ef_max",
    "dsg_alpha", "force_rebuild", "force_regenerate_workload", "started_utc",
)
CONFIGURATION_KEY_SET = frozenset(CONFIGURATION_KEYS)

TOKEN = r"(?P<{name}>[^\s]+)"
BUILD_PATTERN = re.compile(
    r"^\[DynamicCellDSG\]\[Build\] "
    + " ".join(
        f"{field}=" + TOKEN.format(name=name)
        for field, name in (
            ("BuildTimeMs", "build_time_ms"),
            ("IndexSizeBytes", "index_size_bytes"),
            ("InitialSize", "initial_size"),
            ("RemainingSize", "remaining_size"),
            ("TotalCells", "total_cells"),
            ("NonEmptyCells", "non_empty_cells"),
            ("DsgCells", "dsg_cells"),
            ("BruteCells", "brute_cells"),
            ("AvgCellSize", "avg_cell_size"),
            ("MinCellSize", "min_cell_size"),
            ("MaxCellSize", "max_cell_size"),
        )
    )
    + r"$"
)
INSERT_PATTERN = re.compile(
    r"^\[DynamicCellDSG\]\[Insert\] "
    + " ".join(
        f"{field}=" + TOKEN.format(name=name)
        for field, name in (
            ("InsertTimeMs", "insert_time_ms"),
            ("InsertQPS", "insert_qps"),
            ("InsertedCount", "inserted_count"),
            ("BruteToDsgTransitionCount", "transition_count"),
        )
    )
    + r"$"
)
QUERY_PATTERN = re.compile(
    r"^\[DynamicCellDSG\]\[Query\] "
    + " ".join(
        f"{field}=" + TOKEN.format(name=name)
        for field, name in (
            ("RangeRatio", "percent"),
            ("QueryRecall", "recall"),
            ("QueryQPS", "qps"),
            ("QueryLatencyMs", "latency_ms"),
            ("IndexSizeBytes", "index_size_bytes"),
            ("AvgTouchedCells", "avg_touched_cells"),
            ("AvgCandidateCount", "avg_candidate_count"),
            ("AvgReturnedAfterFilter", "avg_returned_after_filter"),
            ("IncompleteQueryCount", "incomplete_query_count"),
        )
    )
    + r"$"
)

DECIMAL_TOKEN_PATTERN = re.compile(
    r"^[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?$"
)
MAX_DECIMAL_TOKEN_LENGTH = 256
MAX_DECIMAL_SIGNIFICANT_DIGITS = 64
MAX_DECIMAL_ADJUSTED_EXPONENT = 1024
MAX_FIXED_DECIMAL_LENGTH = 4096


class CollectionError(RuntimeError):
    pass


@dataclass(frozen=True)
class Configuration:
    segments_per_attr: int
    initial_ratio: Decimal
    name: str


@dataclass(frozen=True)
class RunConfig:
    values: dict[str, str]
    dataset: str
    n: int
    attr_dim: int
    seed: int
    query_num: int
    query_k: int
    search_ef: int
    candidate_pool_size: int
    min_cell_size: int
    configurations: Sequence[Configuration]


@dataclass(frozen=True)
class BuildMetrics:
    build_time_ms: str
    index_size_bytes: int
    initial_size: int
    remaining_size: int


@dataclass(frozen=True)
class InsertMetrics:
    insert_time_ms: str
    insert_qps: str
    inserted_count: int
    transition_count: int


@dataclass(frozen=True)
class QueryMetrics:
    percent: int
    recall: str
    qps: str
    latency_ms: str
    index_size_bytes: int
    avg_touched_cells: str
    avg_candidate_count: str
    avg_returned_after_filter: str
    incomplete_query_count: int


def parse_decimal(text: str, description: str) -> Decimal:
    if len(text) > MAX_DECIMAL_TOKEN_LENGTH:
        raise CollectionError(f"{description} has an unsupported numeric representation")
    try:
        value = Decimal(text)
    except InvalidOperation as error:
        raise CollectionError(f"{description} is not a valid decimal") from error
    if not value.is_finite():
        raise CollectionError(f"{description} must be a finite numeric value")
    if DECIMAL_TOKEN_PATTERN.fullmatch(text) is None:
        raise CollectionError(f"{description} has an unsupported numeric representation")
    decimal_tuple = value.as_tuple()
    digit_count = len(decimal_tuple.digits)
    if digit_count > MAX_DECIMAL_SIGNIFICANT_DIGITS:
        raise CollectionError(f"{description} has an unsupported numeric representation")
    adjusted_exponent = value.adjusted() if value else 0
    if abs(adjusted_exponent) > MAX_DECIMAL_ADJUSTED_EXPONENT:
        raise CollectionError(f"{description} has an unsupported numeric representation")
    exponent = decimal_tuple.exponent
    if not isinstance(exponent, int):
        raise CollectionError(f"{description} has an unsupported numeric representation")
    decimal_position = digit_count + exponent
    if exponent >= 0:
        predicted_length = digit_count + exponent
    elif decimal_position > 0:
        predicted_length = digit_count + 1
    else:
        predicted_length = 2 - decimal_position + digit_count
    predicted_length += bool(decimal_tuple.sign)
    if predicted_length > MAX_FIXED_DECIMAL_LENGTH:
        raise CollectionError(f"{description} has an unsupported numeric representation")
    return value


def canonical_decimal(value: Decimal) -> str:
    text = format(value, "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text or "0"


def parse_integer(text: str, description: str) -> int:
    if not re.fullmatch(r"[0-9]+", text):
        raise CollectionError(f"{description} must be a non-negative integer")
    return int(text)


def parse_positive_integer(text: str, description: str) -> int:
    value = parse_integer(text, description)
    if value == 0:
        raise CollectionError(f"{description} must be a positive integer")
    return value


def parse_nonnegative_decimal(text: str, description: str) -> str:
    value = parse_decimal(text, description)
    if value < 0:
        raise CollectionError(f"{description} must be non-negative")
    return canonical_decimal(value)


def ratio_name(segment: int, ratio: Decimal) -> str:
    if not Decimal(0) < ratio < Decimal(1):
        raise CollectionError("initial_ratio must be in (0, 1)")
    percent = ratio * Decimal(100)
    if percent != percent.to_integral_value():
        raise CollectionError("initial_ratio must be an integral percentage")
    return f"s{segment}_r{int(percent):03d}"


def configuration_name(segment: int, ratio: Decimal) -> str:
    return ratio_name(segment, ratio)


def _read_config_values(path: Path) -> dict[str, str]:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError) as error:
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
            raise CollectionError(f"duplicate config key: {key}")
        if key not in CONFIGURATION_KEY_SET:
            raise CollectionError(f"unknown config key: {key}")
        values[key] = value
    missing = [key for key in CONFIGURATION_KEYS if key not in values]
    if missing:
        raise CollectionError(f"missing run config keys: {', '.join(missing)}")
    return values


def _parse_segments(text: str) -> tuple[int, ...]:
    values = text.split()
    if not values:
        raise CollectionError("segments_list must not be empty")
    segments = tuple(parse_positive_integer(value, "segments_list entry") for value in values)
    if len(set(segments)) != len(segments):
        raise CollectionError("segments_list contains a duplicate segment")
    return segments


def _parse_ratios(text: str) -> tuple[Decimal, ...]:
    values = text.split()
    if not values:
        raise CollectionError("initial_ratios must not be empty")
    ratios = tuple(parse_decimal(value, "initial_ratio") for value in values)
    normalized = tuple(ratio_name(1, ratio).split("_", 1)[1] for ratio in ratios)
    if len(set(normalized)) != len(normalized):
        raise CollectionError("initial_ratios contains a duplicate normalized ratio")
    return ratios


def load_config(path: Path) -> RunConfig:
    values = _read_config_values(path)
    for key in ("git_commit", "git_branch", "dataset", "started_utc"):
        if not values[key]:
            raise CollectionError(f"{key} must not be empty")
    for key in CONFIGURATION_PATH_KEYS:
        if (not values[key] or any(ord(char) < 32 or ord(char) == 127 for char in values[key])
                or not Path(values[key]).is_absolute()):
            raise CollectionError(f"{key} must be an absolute path")
    n = parse_positive_integer(values["n"], "n")
    attr_dim = parse_positive_integer(values["attr_dim"], "attr_dim")
    if attr_dim < 2:
        raise CollectionError("attr_dim must be at least 2")
    seed = parse_integer(values["seed"], "seed")
    query_num = parse_positive_integer(values["query_num"], "query_num")
    query_k = parse_positive_integer(values["query_k"], "query_k")
    search_ef = parse_positive_integer(values["search_ef"], "search_ef")
    candidate_pool_size = parse_positive_integer(
        values["candidate_pool_size"], "candidate_pool_size"
    )
    min_cell_size = parse_positive_integer(values["min_cell_size"], "min_cell_size")
    if query_k > candidate_pool_size or candidate_pool_size > n:
        raise CollectionError("query_k, candidate_pool_size, and n are inconsistent")
    for key in ("dsg_k", "dsg_ef_construction", "dsg_ef_max"):
        parse_positive_integer(values[key], key)
    alpha = parse_decimal(values["dsg_alpha"], "dsg_alpha")
    if alpha <= 0:
        raise CollectionError("dsg_alpha must be positive")
    for key in ("force_rebuild", "force_regenerate_workload"):
        if values[key] not in ("0", "1"):
            raise CollectionError(f"{key} must be 0 or 1")

    segments = _parse_segments(values["segments_list"])
    ratios = _parse_ratios(values["initial_ratios"])
    configurations = tuple(
        Configuration(segment, ratio, configuration_name(segment, ratio))
        for segment in segments
        for ratio in ratios
    )
    declared = values["configurations"].split()
    expected_names = [configuration.name for configuration in configurations]
    if declared != expected_names:
        raise CollectionError("configuration set does not match the Cartesian product")
    return RunConfig(
        values=values,
        dataset=values["dataset"],
        n=n,
        attr_dim=attr_dim,
        seed=seed,
        query_num=query_num,
        query_k=query_k,
        search_ef=search_ef,
        candidate_pool_size=candidate_pool_size,
        min_cell_size=min_cell_size,
        configurations=configurations,
    )


def _read_log(path: Path) -> list[str]:
    try:
        return path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError) as error:
        raise CollectionError(f"failed to read log {path}: {error}") from error


def _parse_header(line: str, expected: Configuration, config: RunConfig) -> None:
    prefix = "[runner][config]"
    if not line.startswith(prefix + " "):
        raise CollectionError("missing configuration header")
    tokens = line[len(prefix) + 1 :].split(" ")
    if not tokens or any(not token or token.count("=") != 1 for token in tokens):
        raise CollectionError("malformed configuration header")
    fields: dict[str, str] = {}
    for token in tokens:
        key, value = token.split("=", 1)
        if key in fields:
            raise CollectionError(f"duplicate header field: {key}")
        if key not in HEADER_FIELDS:
            raise CollectionError(f"unknown header field: {key}")
        fields[key] = value
    missing = [key for key in HEADER_FIELDS if key not in fields]
    if missing:
        raise CollectionError(
            f"configuration header is missing fields: {', '.join(missing)}"
        )

    if fields["method"] != METHOD:
        raise CollectionError("method mismatch in configuration header")
    comparisons = (
        ("segments_per_attr", parse_positive_integer(fields["segments_per_attr"], "segments_per_attr"), expected.segments_per_attr),
        ("initial_ratio", parse_decimal(fields["initial_ratio"], "initial_ratio"), expected.initial_ratio),
        ("search_ef", parse_positive_integer(fields["search_ef"], "search_ef"), config.search_ef),
        ("candidate_pool_size", parse_positive_integer(fields["candidate_pool_size"], "candidate_pool_size"), config.candidate_pool_size),
        ("query_k", parse_positive_integer(fields["query_k"], "query_k"), config.query_k),
        ("min_cell_size", parse_positive_integer(fields["min_cell_size"], "min_cell_size"), config.min_cell_size),
        ("seed", parse_integer(fields["seed"], "seed"), config.seed),
    )
    for key, actual, wanted in comparisons:
        if actual != wanted:
            raise CollectionError(f"{key} mismatch in configuration header")


def _parse_build(match: re.Match[str]) -> BuildMetrics:
    fields = match.groupdict()
    build_time_ms = parse_nonnegative_decimal(fields["build_time_ms"], "BuildTimeMs")
    index_size_bytes = parse_integer(fields["index_size_bytes"], "IndexSizeBytes")
    initial_size = parse_integer(fields["initial_size"], "InitialSize")
    remaining_size = parse_integer(fields["remaining_size"], "RemainingSize")
    for key, label in (
        ("total_cells", "TotalCells"), ("non_empty_cells", "NonEmptyCells"),
        ("dsg_cells", "DsgCells"), ("brute_cells", "BruteCells"),
        ("min_cell_size", "MinCellSize"), ("max_cell_size", "MaxCellSize"),
    ):
        parse_integer(fields[key], label)
    parse_nonnegative_decimal(fields["avg_cell_size"], "AvgCellSize")
    return BuildMetrics(build_time_ms, index_size_bytes, initial_size, remaining_size)


def parse_build_log(path: Path, expected: Configuration, config: RunConfig) -> BuildMetrics:
    lines = _read_log(path)
    if not lines:
        raise CollectionError("missing configuration header")
    _parse_header(lines[0], expected, config)
    result: BuildMetrics | None = None
    for line in lines[1:]:
        if not line:
            continue
        match = BUILD_PATTERN.fullmatch(line)
        if match is None:
            raise CollectionError(f"unexpected nonempty build log line: {line}")
        if result is not None:
            raise CollectionError("duplicate build record")
        result = _parse_build(match)
    if result is None:
        raise CollectionError("missing build record")
    return result


def _parse_query(match: re.Match[str]) -> QueryMetrics:
    fields = match.groupdict()
    percent_decimal = parse_decimal(fields["percent"], "RangeRatio")
    if percent_decimal != percent_decimal.to_integral_value():
        raise CollectionError("RangeRatio must be an integer percentage")
    percent = int(percent_decimal)
    recall_decimal = parse_decimal(fields["recall"], "QueryRecall")
    if not Decimal(0) <= recall_decimal <= Decimal(1):
        raise CollectionError("QueryRecall must be in [0, 1]")
    return QueryMetrics(
        percent=percent,
        recall=canonical_decimal(recall_decimal),
        qps=parse_nonnegative_decimal(fields["qps"], "QueryQPS"),
        latency_ms=parse_nonnegative_decimal(fields["latency_ms"], "QueryLatencyMs"),
        index_size_bytes=parse_integer(fields["index_size_bytes"], "IndexSizeBytes"),
        avg_touched_cells=parse_nonnegative_decimal(
            fields["avg_touched_cells"], "AvgTouchedCells"
        ),
        avg_candidate_count=parse_nonnegative_decimal(
            fields["avg_candidate_count"], "AvgCandidateCount"
        ),
        avg_returned_after_filter=parse_nonnegative_decimal(
            fields["avg_returned_after_filter"], "AvgReturnedAfterFilter"
        ),
        incomplete_query_count=parse_integer(
            fields["incomplete_query_count"], "IncompleteQueryCount"
        ),
    )


def _parse_insert(match: re.Match[str]) -> InsertMetrics:
    fields = match.groupdict()
    return InsertMetrics(
        insert_time_ms=parse_nonnegative_decimal(fields["insert_time_ms"], "InsertTimeMs"),
        insert_qps=parse_nonnegative_decimal(fields["insert_qps"], "InsertQPS"),
        inserted_count=parse_integer(fields["inserted_count"], "InsertedCount"),
        transition_count=parse_integer(
            fields["transition_count"], "BruteToDsgTransitionCount"
        ),
    )


def parse_insert_query_log(
    path: Path, expected: Configuration, config: RunConfig
) -> tuple[InsertMetrics, dict[int, QueryMetrics]]:
    lines = _read_log(path)
    if not lines:
        raise CollectionError("missing configuration header")
    _parse_header(lines[0], expected, config)
    insert: InsertMetrics | None = None
    queries: dict[int, QueryMetrics] = {}
    for line in lines[1:]:
        if not line:
            continue
        insert_match = INSERT_PATTERN.fullmatch(line)
        if insert_match is not None:
            if insert is not None:
                raise CollectionError("duplicate insertion record")
            insert = _parse_insert(insert_match)
            continue
        query_match = QUERY_PATTERN.fullmatch(line)
        if query_match is None:
            raise CollectionError(f"unexpected nonempty insert/query log line: {line}")
        query = _parse_query(query_match)
        if query.percent not in RATIO_PCTS:
            raise CollectionError(f"unexpected query ratio: {query.percent}")
        if query.percent in queries:
            raise CollectionError(f"duplicate query ratio: {query.percent}")
        queries[query.percent] = query
    if insert is None:
        raise CollectionError("missing insertion record")
    missing = [str(percent) for percent in RATIO_PCTS if percent not in queries]
    if missing:
        raise CollectionError(f"missing query ratio: {', '.join(missing)}")
    return insert, queries


def validate_configuration_metrics(
    config: RunConfig,
    expected: Configuration,
    build: BuildMetrics,
    insert: InsertMetrics,
    queries: dict[int, QueryMetrics],
) -> None:
    if build.initial_size + build.remaining_size != config.n:
        raise CollectionError("initial_size + remaining_size must equal n")
    expected_initial = math.floor(float(expected.initial_ratio) * config.n)
    if build.initial_size != expected_initial:
        raise CollectionError("initial_size does not match initial_ratio")
    if insert.inserted_count != build.remaining_size:
        raise CollectionError("inserted_count must equal remaining_size")
    for percent in RATIO_PCTS:
        if percent not in queries:
            raise CollectionError(f"missing query ratio: {percent}")
        query = queries[percent]
        if query.index_size_bytes != build.index_size_bytes:
            raise CollectionError("query IndexSizeBytes must match build IndexSizeBytes")
        if query.incomplete_query_count > config.query_num:
            raise CollectionError("IncompleteQueryCount must not exceed query_num")


def summary_columns() -> tuple[str, ...]:
    columns = list(SUMMARY_BASE_COLUMNS)
    for percent in RATIO_PCTS:
        columns.extend(
            (
                f"query_recall_{percent}pct",
                f"query_qps_{percent}pct",
                f"query_latency_ms_{percent}pct",
                f"incomplete_query_count_{percent}pct",
            )
        )
    columns.append("incomplete_query_count_total")
    return tuple(columns)


SUMMARY_COLUMNS = summary_columns()


def make_long_row(
    config: RunConfig,
    expected: Configuration,
    build: BuildMetrics,
    insert: InsertMetrics,
    query: QueryMetrics,
) -> dict[str, str]:
    return {
        "dataset": config.dataset,
        "N": str(config.n),
        "attr_dim": str(config.attr_dim),
        "seed": str(config.seed),
        "query_num": str(config.query_num),
        "query_k": str(config.query_k),
        "segments_per_attr": str(expected.segments_per_attr),
        "initial_ratio": canonical_decimal(expected.initial_ratio),
        "initial_size": str(build.initial_size),
        "remaining_size": str(build.remaining_size),
        "range_ratio": canonical_decimal(Decimal(query.percent) / Decimal(100)),
        "method": METHOD,
        "candidate_pool_size": str(config.candidate_pool_size),
        "search_ef": str(config.search_ef),
        "build_time_ms": build.build_time_ms,
        "insert_time_ms": insert.insert_time_ms,
        "insert_qps": insert.insert_qps,
        "inserted_count": str(insert.inserted_count),
        "brute_to_dsg_transition_count": str(insert.transition_count),
        "query_recall": query.recall,
        "query_qps": query.qps,
        "query_latency_ms": query.latency_ms,
        "partial_index_size_bytes": str(build.index_size_bytes),
        "avg_touched_cells": query.avg_touched_cells,
        "avg_candidate_count": query.avg_candidate_count,
        "avg_returned_after_filter": query.avg_returned_after_filter,
        "incomplete_query_count": str(query.incomplete_query_count),
    }


def collect_rows(config: RunConfig, log_dir: Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for expected in config.configurations:
        build = parse_build_log(
            log_dir / f"dynamic_cell_dsg_{expected.name}_build.log", expected, config
        )
        insert, queries = parse_insert_query_log(
            log_dir / f"dynamic_cell_dsg_{expected.name}_insert_query.log",
            expected,
            config,
        )
        validate_configuration_metrics(config, expected, build, insert, queries)
        for percent in RATIO_PCTS:
            rows.append(make_long_row(config, expected, build, insert, queries[percent]))
    return rows


def build_summary(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    grouped: dict[tuple[str, str], list[dict[str, str]]] = {}
    order: list[tuple[str, str]] = []
    for row in rows:
        key = (row["segments_per_attr"], row["initial_ratio"])
        if key not in grouped:
            grouped[key] = []
            order.append(key)
        grouped[key].append(row)

    summary: list[dict[str, str]] = []
    expected_ratios = {canonical_decimal(value) for value in RATIO_FRACTIONS}
    for key in order:
        group = grouped[key]
        if len(group) != len(RATIO_PCTS):
            raise CollectionError(f"configuration {key} does not have seven rows")
        by_ratio = {row["range_ratio"]: row for row in group}
        if len(by_ratio) != len(group) or set(by_ratio) != expected_ratios:
            raise CollectionError(f"configuration {key} has an invalid ratio set")
        first = group[0]
        output = {column: first[column] for column in SUMMARY_BASE_COLUMNS}
        incomplete_total = 0
        for percent, fraction in zip(RATIO_PCTS, RATIO_FRACTIONS):
            row = by_ratio[canonical_decimal(fraction)]
            output[f"query_recall_{percent}pct"] = row["query_recall"]
            output[f"query_qps_{percent}pct"] = row["query_qps"]
            output[f"query_latency_ms_{percent}pct"] = row["query_latency_ms"]
            output[f"incomplete_query_count_{percent}pct"] = row[
                "incomplete_query_count"
            ]
            incomplete_total += int(row["incomplete_query_count"])
        output["incomplete_query_count_total"] = str(incomplete_total)
        summary.append(output)
    return summary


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


def validate_csv(path: Path, columns: tuple[str, ...], expected_rows: int) -> None:
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != columns:
            raise CollectionError(f"CSV schema mismatch: {path}")
        if len(list(reader)) != expected_rows:
            raise CollectionError(f"CSV row-count mismatch: {path}")


def publish_pair(
    long_temp: Path,
    summary_temp: Path,
    long_final: Path,
    summary_final: Path,
    *,
    after_first_rename: Callable[[], None] | None = None,
) -> None:
    if long_final.resolve() == summary_final.resolve():
        raise CollectionError("long and summary CSV paths must differ")
    destinations = (long_final, summary_final)
    temporaries = (long_temp, summary_temp)
    backups: list[Path | None] = [None, None]
    installed = [False, False]
    try:
        for index, destination in enumerate(destinations):
            if destination.exists():
                descriptor, backup_name = tempfile.mkstemp(
                    prefix=destination.name + ".backup.", dir=destination.parent
                )
                os.close(descriptor)
                backup = Path(backup_name)
                backup.unlink()
                os.replace(destination, backup)
                backups[index] = backup
        for index, (temporary, destination) in enumerate(zip(temporaries, destinations)):
            os.replace(temporary, destination)
            installed[index] = True
            if index == 0 and after_first_rename is not None:
                after_first_rename()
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
            try:
                backup.unlink(missing_ok=True)
            except OSError:
                pass


class CollectorArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        self.exit(2, f"dynamic collector error: {message}\n")


def parse_arguments() -> argparse.Namespace:
    parser = CollectorArgumentParser(description="Validate dynamic experiment logs.")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--log-dir", required=True, type=Path)
    parser.add_argument("--long-csv", required=True, type=Path)
    parser.add_argument("--summary-csv", required=True, type=Path)
    return parser.parse_args()


def run(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    rows = collect_rows(config, args.log_dir)
    expected_long_rows = len(config.configurations) * len(RATIO_PCTS)
    if len(rows) != expected_long_rows:
        raise CollectionError(
            f"internal row-count mismatch: expected {expected_long_rows}, got {len(rows)}"
        )
    summary = build_summary(rows)
    if len(summary) != len(config.configurations):
        raise CollectionError(
            "internal summary row-count mismatch: "
            f"expected {len(config.configurations)}, got {len(summary)}"
        )

    long_temp = write_csv_temp(args.long_csv, LONG_COLUMNS, rows)
    try:
        summary_temp = write_csv_temp(args.summary_csv, SUMMARY_COLUMNS, summary)
        try:
            validate_csv(long_temp, LONG_COLUMNS, len(rows))
            validate_csv(summary_temp, SUMMARY_COLUMNS, len(summary))
        except BaseException:
            summary_temp.unlink(missing_ok=True)
            raise
    except BaseException:
        long_temp.unlink(missing_ok=True)
        raise
    publish_pair(long_temp, summary_temp, args.long_csv, args.summary_csv)


def main() -> int:
    try:
        run(parse_arguments())
    except (CollectionError, OSError, csv.Error) as error:
        print(f"dynamic collector error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
