#!/usr/bin/env python3
"""Strictly validate Dynamic Cell-DSG experiment result artifacts."""

from __future__ import annotations

import argparse
import csv
import os
import re
import shutil
import sys
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation, localcontext
from functools import cmp_to_key
from pathlib import Path
from types import MappingProxyType


LONG_NAME = "dynamic_cell_dsg.csv"
SUMMARY_NAME = "dynamic_cell_dsg_summary.csv"
CONFIG_NAME = "run_config.txt"
MARKDOWN_NAME = "dynamic_cell_dsg_analysis.md"
ANALYSIS_CSV_NAME = "dynamic_cell_dsg_analysis.csv"
ANALYSIS_COLUMNS = (
    "dataset", "N", "attr_dim", "seed", "query_num", "query_k",
    "segments_per_attr", "initial_ratio", "initial_size",
    "remaining_size", "candidate_pool_size", "search_ef",
    "build_time_ms", "insert_time_ms", "insert_qps",
    "brute_to_dsg_transition_count", "partial_index_size_bytes",
    "mean_recall", "min_recall", "mean_query_qps", "min_query_qps",
    "max_query_latency_ms", "max_avg_candidate_count",
    "max_candidate_multiplier", "total_incomplete_query_count",
    "incomplete_concentrated_in_low_selectivity",
    "candidate_warning_level",
)
RATIOS = tuple(Decimal(value) for value in
               ("0.01", "0.02", "0.04", "0.08", "0.16", "0.32", "0.64"))
LOW_SELECTIVITY_RATIOS = frozenset(RATIOS[:4])
METHOD = "Dynamic-Cell-DSG"
ConfigurationKey = tuple[int, Decimal]
REQUIRED_CONFIG_KEYS = (
    "dataset", "n", "attr_dim", "seed", "query_num", "query_k",
    "search_ef", "candidate_pool_size", "segments_list",
    "initial_ratios", "configurations",
)

LONG_COLUMNS = (
    "dataset", "N", "attr_dim", "seed", "query_num", "query_k",
    "segments_per_attr", "initial_ratio", "initial_size", "remaining_size",
    "range_ratio", "method", "candidate_pool_size", "search_ef",
    "build_time_ms", "insert_time_ms", "insert_qps", "inserted_count",
    "brute_to_dsg_transition_count", "query_recall", "query_qps",
    "query_latency_ms", "partial_index_size_bytes", "avg_touched_cells",
    "avg_candidate_count", "avg_returned_after_filter", "incomplete_query_count",
)
SUMMARY_BASE_COLUMNS = (
    "dataset", "N", "attr_dim", "seed", "query_num", "query_k", "method",
    "segments_per_attr", "initial_ratio", "initial_size", "remaining_size",
    "candidate_pool_size", "search_ef", "build_time_ms", "insert_time_ms",
    "insert_qps", "inserted_count", "brute_to_dsg_transition_count",
    "partial_index_size_bytes",
)
SUMMARY_COLUMNS = (
    *SUMMARY_BASE_COLUMNS,
    *(field for percent in (1, 2, 4, 8, 16, 32, 64) for field in (
        f"query_recall_{percent}pct", f"query_qps_{percent}pct",
        f"query_latency_ms_{percent}pct", f"incomplete_query_count_{percent}pct",
    )),
    "incomplete_query_count_total",
)
BASE_FIELDS = SUMMARY_BASE_COLUMNS
DECIMAL_TOKEN_PATTERN = re.compile(
    r"^[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?$"
)
MAX_DECIMAL_TOKEN_LENGTH = 256
MAX_DECIMAL_SIGNIFICANT_DIGITS = 64
MAX_DECIMAL_ADJUSTED_EXPONENT = 1024
MAX_FIXED_DECIMAL_LENGTH = 4096
DECIMAL_DIVISION_GUARD_DIGITS = 16


class AnalyzerError(RuntimeError):
    pass


@dataclass(frozen=True)
class RunConfig:
    dataset: str
    n: int
    attr_dim: int
    seed: int
    query_num: int
    query_k: int
    search_ef: int
    candidate_pool_size: int
    configurations: tuple[ConfigurationKey, ...]


@dataclass(frozen=True)
class LongRow:
    key: ConfigurationKey
    range_ratio: Decimal
    metrics: QueryMetrics
    base: dict[str, object]


@dataclass(frozen=True)
class SummaryRow:
    key: ConfigurationKey
    row: dict[str, str]
    base: dict[str, object]


@dataclass(frozen=True)
class Inputs:
    run_config: RunConfig
    long_rows: tuple[LongRow, ...]
    summary_rows: tuple[SummaryRow, ...]


@dataclass(frozen=True)
class QueryMetrics:
    range_ratio: Decimal
    recall: Decimal
    qps: Decimal
    latency_ms: Decimal
    avg_candidate_count: Decimal
    incomplete_query_count: int


@dataclass(frozen=True)
class ConfigurationAnalysis:
    key: ConfigurationKey
    declared_order: int
    row: Mapping[str, str]
    incomplete_by_ratio: Mapping[Decimal, int]
    query_metrics_by_ratio: Mapping[Decimal, QueryMetrics]
    recall_sum: Decimal
    query_qps_sum: Decimal
    max_avg_candidate_count: Decimal
    candidate_pool_size: int
    mean_recall: Decimal
    mean_query_qps: Decimal
    mean_query_latency_ms: Decimal
    mean_avg_candidate_count: Decimal
    max_candidate_multiplier: Decimal
    total_incomplete_query_count: int
    low_ratio_incomplete_concentrated: bool


def candidate_warning_level(multiplier: Decimal) -> str:
    if multiplier > Decimal("3"):
        return "severe"
    if multiplier > Decimal("1.5"):
        return "warning"
    return "none"


def _exact_decimal_sum(values: Sequence[Decimal]) -> Decimal:
    if not values:
        return Decimal(0)
    exponents = tuple(value.as_tuple().exponent for value in values)
    if not all(isinstance(exponent, int) for exponent in exponents):
        raise AnalyzerError("cannot sum a non-finite decimal")
    minimum_exponent = min(exponents)
    aligned_digits = max(
        len(value.as_tuple().digits) + exponent - minimum_exponent
        for value, exponent in zip(values, exponents)
    )
    with localcontext() as context:
        context.prec = max(
            1,
            aligned_digits + len(str(len(values))) + 1,
        )
        return sum(values, Decimal(0))


def _reported_decimal_quotient(numerator: Decimal, denominator: int) -> Decimal:
    if denominator <= 0:
        raise AnalyzerError("decimal quotient denominator must be positive")
    numerator_digits = len(numerator.as_tuple().digits)
    denominator_digits = len(str(denominator))
    with localcontext() as context:
        context.prec = max(
            MAX_DECIMAL_SIGNIFICANT_DIGITS + DECIMAL_DIVISION_GUARD_DIGITS,
            numerator_digits + denominator_digits + DECIMAL_DIVISION_GUARD_DIGITS,
        )
        return numerator / Decimal(denominator)


def _decimal_mean(values: Sequence[Decimal]) -> Decimal:
    if not values:
        raise AnalyzerError("cannot calculate the mean of an empty sequence")
    return _reported_decimal_quotient(_exact_decimal_sum(values), len(values))


def _compare_decimal_ratios(
    left_numerator: Decimal,
    left_denominator: int,
    right_numerator: Decimal,
    right_denominator: int,
) -> int:
    if left_denominator <= 0 or right_denominator <= 0:
        raise AnalyzerError("decimal ratio denominator must be positive")
    left_integer, left_scale = left_numerator.as_integer_ratio()
    right_integer, right_scale = right_numerator.as_integer_ratio()
    left_cross_product = left_integer * right_scale * right_denominator
    right_cross_product = right_integer * left_scale * left_denominator
    return (left_cross_product > right_cross_product) - (
        left_cross_product < right_cross_product
    )


def _analysis_candidate_warning_level(analysis: ConfigurationAnalysis) -> str:
    if _compare_decimal_ratios(
        analysis.max_avg_candidate_count,
        analysis.candidate_pool_size,
        Decimal("3"),
        1,
    ) > 0:
        return "severe"
    if _compare_decimal_ratios(
        analysis.max_avg_candidate_count,
        analysis.candidate_pool_size,
        Decimal("1.5"),
        1,
    ) > 0:
        return "warning"
    return "none"


def balanced_selection_key(
    analysis: ConfigurationAnalysis,
) -> tuple[int, Decimal, Decimal, Decimal, int]:
    return (
        analysis.total_incomplete_query_count,
        analysis.max_candidate_multiplier,
        analysis.mean_recall.copy_negate(),
        analysis.mean_query_qps.copy_negate(),
        analysis.declared_order,
    )


def _compare_balanced_configurations(
    left: ConfigurationAnalysis,
    right: ConfigurationAnalysis,
) -> int:
    if left.total_incomplete_query_count != right.total_incomplete_query_count:
        return -1 if (
            left.total_incomplete_query_count < right.total_incomplete_query_count
        ) else 1
    candidate_comparison = _compare_decimal_ratios(
        left.max_avg_candidate_count,
        left.candidate_pool_size,
        right.max_avg_candidate_count,
        right.candidate_pool_size,
    )
    if candidate_comparison:
        return candidate_comparison
    if left.recall_sum != right.recall_sum:
        return -1 if left.recall_sum > right.recall_sum else 1
    if left.query_qps_sum != right.query_qps_sum:
        return -1 if left.query_qps_sum > right.query_qps_sum else 1
    return (left.declared_order > right.declared_order) - (
        left.declared_order < right.declared_order
    )


def select_balanced_configuration(
    analyses: Sequence[ConfigurationAnalysis],
) -> tuple[ConfigurationAnalysis, bool]:
    if not analyses:
        raise AnalyzerError("cannot select from an empty configuration set")
    non_severe = [
        analysis for analysis in analyses
        if _analysis_candidate_warning_level(analysis) != "severe"
    ]
    all_severe = not non_severe
    return min(
        non_severe or analyses,
        key=cmp_to_key(_compare_balanced_configurations),
    ), all_severe


def parse_decimal(text: str, description: str = "decimal") -> Decimal:
    if len(text) > MAX_DECIMAL_TOKEN_LENGTH:
        raise AnalyzerError(f"{description} has an unsupported numeric representation")
    try:
        value = Decimal(text)
    except InvalidOperation as error:
        raise AnalyzerError(f"{description} is not a valid decimal") from error
    if not value.is_finite():
        raise AnalyzerError(f"{description} must be a finite numeric value")
    if DECIMAL_TOKEN_PATTERN.fullmatch(text) is None:
        raise AnalyzerError(f"{description} has an unsupported numeric representation")
    digit_count = len(value.as_tuple().digits)
    if digit_count > MAX_DECIMAL_SIGNIFICANT_DIGITS:
        raise AnalyzerError(f"{description} has an unsupported numeric representation")
    adjusted = value.adjusted() if value else 0
    if abs(adjusted) > MAX_DECIMAL_ADJUSTED_EXPONENT:
        raise AnalyzerError(f"{description} has an unsupported numeric representation")
    exponent = value.as_tuple().exponent
    if not isinstance(exponent, int):
        raise AnalyzerError(f"{description} has an unsupported numeric representation")
    position = digit_count + exponent
    rendered_length = (
        digit_count + exponent if exponent >= 0
        else digit_count + 1 if position > 0
        else 2 - position + digit_count
    ) + int(value.is_signed())
    if rendered_length > MAX_FIXED_DECIMAL_LENGTH:
        raise AnalyzerError(f"{description} has an unsupported numeric representation")
    return value


def canonical_decimal(value: Decimal) -> str:
    if value == 0:
        return "0"
    rendered = format(value, "f")
    if "." not in rendered:
        return rendered
    return rendered.rstrip("0").rstrip(".")


def parse_nonnegative_integer(text: str, description: str = "integer") -> int:
    if re.fullmatch(r"[0-9]+", text) is None:
        raise AnalyzerError(f"{description} must be a non-negative integer")
    try:
        return int(text)
    except ValueError as error:
        raise AnalyzerError(f"{description} must be a non-negative integer") from error


def parse_nonnegative_decimal(text: str, description: str) -> Decimal:
    value = parse_decimal(text, description)
    if value < 0:
        raise AnalyzerError(f"{description} must be non-negative")
    return value


def _parse_positive_integer(text: str, description: str) -> int:
    value = parse_nonnegative_integer(text, description)
    if value == 0:
        raise AnalyzerError(f"{description} must be a positive integer")
    return value


def _parse_ratio(text: str, description: str) -> Decimal:
    value = parse_decimal(text, description)
    if not Decimal(0) < value < Decimal(1):
        raise AnalyzerError(f"{description} must be in (0, 1)")
    return value


def _configuration_name(segment: int, ratio: Decimal) -> str:
    numerator, denominator = ratio.as_integer_ratio()
    percent, remainder = divmod(numerator * 100, denominator)
    if remainder:
        raise AnalyzerError("initial_ratio must be an integral percentage")
    return f"s{segment}_r{percent:03d}"


def load_run_config(path: Path) -> RunConfig:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError) as error:
        raise AnalyzerError(f"failed to read run config {path}: {error}") from error
    values: dict[str, str] = {}
    for line_number, line in enumerate(lines, 1):
        if not line:
            continue
        if line.count("=") != 1:
            raise AnalyzerError(f"malformed run config line {line_number}: expected key=value")
        key, value = line.split("=", 1)
        if not key or key.strip() != key:
            raise AnalyzerError(f"malformed run config key on line {line_number}")
        if key in values:
            raise AnalyzerError(f"duplicate config key: {key}")
        values[key] = value
    missing = [key for key in REQUIRED_CONFIG_KEYS if key not in values]
    if missing:
        raise AnalyzerError(f"missing run config keys: {', '.join(missing)}")
    if not values["dataset"]:
        raise AnalyzerError("dataset must not be empty")
    n = _parse_positive_integer(values["n"], "n")
    attr_dim = _parse_positive_integer(values["attr_dim"], "attr_dim")
    seed = parse_nonnegative_integer(values["seed"], "seed")
    query_num = _parse_positive_integer(values["query_num"], "query_num")
    query_k = _parse_positive_integer(values["query_k"], "query_k")
    search_ef = _parse_positive_integer(values["search_ef"], "search_ef")
    candidate_pool_size = _parse_positive_integer(values["candidate_pool_size"], "candidate_pool_size")
    segment_tokens = values["segments_list"].split()
    if not segment_tokens:
        raise AnalyzerError("segments_list must not be empty")
    segments = tuple(_parse_positive_integer(token, "segments_list entry") for token in segment_tokens)
    if len(set(segments)) != len(segments):
        raise AnalyzerError("segments_list contains a duplicate segment")
    ratio_tokens = values["initial_ratios"].split()
    if not ratio_tokens:
        raise AnalyzerError("initial_ratios must not be empty")
    ratios = tuple(_parse_ratio(token, "initial_ratio") for token in ratio_tokens)
    if len(set(ratios)) != len(ratios):
        raise AnalyzerError("initial_ratios contains a duplicate normalized ratio")
    configurations = tuple((segment, ratio) for segment in segments for ratio in ratios)
    expected_names = [_configuration_name(segment, ratio) for segment, ratio in configurations]
    if values["configurations"].split() != expected_names:
        raise AnalyzerError("configuration set does not match the Cartesian product")
    return RunConfig(
        dataset=values["dataset"], n=n, attr_dim=attr_dim, seed=seed,
        query_num=query_num, query_k=query_k, search_ef=search_ef,
        candidate_pool_size=candidate_pool_size, configurations=configurations,
    )


def _read_csv(path: Path, required_columns: tuple[str, ...], kind: str) -> list[dict[str, str]]:
    try:
        with path.open(newline="", encoding="utf-8") as stream:
            reader = csv.reader(stream, strict=True)
            try:
                headers = next(reader)
            except StopIteration:
                raise AnalyzerError(f"{kind} CSV is missing a header")
            if len(headers) != len(set(headers)):
                raise AnalyzerError(f"{kind} CSV has duplicate headers")
            missing = [name for name in required_columns if name not in headers]
            if missing:
                raise AnalyzerError(f"{kind} CSV is missing required headers: {', '.join(missing)}")
            rows: list[dict[str, str]] = []
            for row_number, row in enumerate(reader, 2):
                if len(row) != len(headers):
                    raise AnalyzerError(f"{kind} CSV has malformed row width on row {row_number}")
                values = dict(zip(headers, row))
                empty = [name for name in required_columns if values[name] == ""]
                if empty:
                    raise AnalyzerError(f"{kind} CSV has empty required cells on row {row_number}: {', '.join(empty)}")
                rows.append(values)
    except (OSError, UnicodeDecodeError, csv.Error) as error:
        raise AnalyzerError(f"failed to read {kind} CSV {path}: {error}") from error
    return rows


def _parse_base(row: dict[str, str], *, source: str) -> tuple[ConfigurationKey, dict[str, object]]:
    try:
        method = row["method"]
    except KeyError as error:  # Kept separate for direct API callers.
        raise AnalyzerError(f"{source} CSV is missing required headers") from error
    if method != METHOD:
        raise AnalyzerError(f"{source} method must be {METHOD}")
    key = (
        _parse_positive_integer(row["segments_per_attr"], "segments_per_attr"),
        _parse_ratio(row["initial_ratio"], "initial_ratio"),
    )
    base: dict[str, object] = {
        "dataset": row["dataset"],
        "N": _parse_positive_integer(row["N"], "N"),
        "attr_dim": _parse_positive_integer(row["attr_dim"], "attr_dim"),
        "seed": parse_nonnegative_integer(row["seed"], "seed"),
        "query_num": _parse_positive_integer(row["query_num"], "query_num"),
        "query_k": _parse_positive_integer(row["query_k"], "query_k"),
        "method": method,
        "segments_per_attr": key[0],
        "initial_ratio": key[1],
        "initial_size": parse_nonnegative_integer(row["initial_size"], "initial_size"),
        "remaining_size": parse_nonnegative_integer(row["remaining_size"], "remaining_size"),
        "candidate_pool_size": _parse_positive_integer(row["candidate_pool_size"], "candidate_pool_size"),
        "search_ef": _parse_positive_integer(row["search_ef"], "search_ef"),
        "build_time_ms": parse_nonnegative_decimal(row["build_time_ms"], "build_time_ms"),
        "insert_time_ms": parse_nonnegative_decimal(row["insert_time_ms"], "insert_time_ms"),
        "insert_qps": parse_nonnegative_decimal(row["insert_qps"], "insert_qps"),
        "inserted_count": parse_nonnegative_integer(row["inserted_count"], "inserted_count"),
        "brute_to_dsg_transition_count": parse_nonnegative_integer(
            row["brute_to_dsg_transition_count"], "brute_to_dsg_transition_count"
        ),
        "partial_index_size_bytes": parse_nonnegative_integer(
            row["partial_index_size_bytes"], "partial_index_size_bytes"
        ),
    }
    if not base["dataset"]:
        raise AnalyzerError("dataset must not be empty")
    return key, base


def load_long_rows(path: Path) -> tuple[LongRow, ...]:
    records: list[LongRow] = []
    seen: set[tuple[ConfigurationKey, Decimal]] = set()
    for row in _read_csv(path, LONG_COLUMNS, "long"):
        key, base = _parse_base(row, source="long")
        ratio = parse_decimal(row["range_ratio"], "range_ratio")
        if ratio not in RATIOS:
            raise AnalyzerError(f"invalid range ratio: {row['range_ratio']}")
        recall = parse_decimal(row["query_recall"], "query_recall")
        if not Decimal(0) <= recall <= Decimal(1):
            raise AnalyzerError("query_recall must be in [0, 1]")
        qps = parse_nonnegative_decimal(row["query_qps"], "query_qps")
        latency_ms = parse_nonnegative_decimal(row["query_latency_ms"], "query_latency_ms")
        parse_nonnegative_decimal(row["avg_touched_cells"], "avg_touched_cells")
        avg_candidate_count = parse_nonnegative_decimal(
            row["avg_candidate_count"], "avg_candidate_count"
        )
        parse_nonnegative_decimal(row["avg_returned_after_filter"], "avg_returned_after_filter")
        incomplete = parse_nonnegative_integer(row["incomplete_query_count"], "incomplete_query_count")
        if incomplete > base["query_num"]:
            raise AnalyzerError("incomplete_query_count must not exceed query_num")
        if (key, ratio) in seen:
            raise AnalyzerError(f"duplicate range ratio for configuration {key}")
        seen.add((key, ratio))
        records.append(LongRow(
            key,
            ratio,
            QueryMetrics(ratio, recall, qps, latency_ms, avg_candidate_count, incomplete),
            base,
        ))
    return tuple(records)


def load_summary_rows(path: Path) -> tuple[SummaryRow, ...]:
    records: list[SummaryRow] = []
    seen: set[ConfigurationKey] = set()
    for row in _read_csv(path, SUMMARY_COLUMNS, "summary"):
        key, base = _parse_base(row, source="summary")
        incomplete_total = 0
        for percent in (1, 2, 4, 8, 16, 32, 64):
            recall = parse_decimal(row[f"query_recall_{percent}pct"], f"query_recall_{percent}pct")
            if not Decimal(0) <= recall <= Decimal(1):
                raise AnalyzerError(f"query_recall_{percent}pct must be in [0, 1]")
            parse_nonnegative_decimal(row[f"query_qps_{percent}pct"], f"query_qps_{percent}pct")
            parse_nonnegative_decimal(row[f"query_latency_ms_{percent}pct"], f"query_latency_ms_{percent}pct")
            incomplete = parse_nonnegative_integer(
                row[f"incomplete_query_count_{percent}pct"], f"incomplete_query_count_{percent}pct"
            )
            if incomplete > base["query_num"]:
                raise AnalyzerError(f"incomplete_query_count_{percent}pct must not exceed query_num")
            incomplete_total += incomplete
        if parse_nonnegative_integer(row["incomplete_query_count_total"], "incomplete_query_count_total") != incomplete_total:
            raise AnalyzerError("incomplete_query_count_total does not match per-ratio counts")
        if key in seen:
            raise AnalyzerError(f"duplicate summary configuration: {key}")
        seen.add(key)
        records.append(SummaryRow(key, row, base))
    return tuple(records)


def _validate_run_config_fields(base: dict[str, object], config: RunConfig) -> None:
    expected = {
        "dataset": config.dataset, "N": config.n, "attr_dim": config.attr_dim,
        "seed": config.seed, "query_num": config.query_num, "query_k": config.query_k,
        "candidate_pool_size": config.candidate_pool_size, "search_ef": config.search_ef,
    }
    for field, value in expected.items():
        if base[field] != value:
            raise AnalyzerError(f"{field} conflicts with run_config")
    if base["initial_size"] + base["remaining_size"] != base["N"]:
        raise AnalyzerError("initial_size + remaining_size must equal N")
    if base["inserted_count"] != base["remaining_size"]:
        raise AnalyzerError("inserted_count must equal remaining_size")


def _validate_cross_file(config: RunConfig, long_rows: tuple[LongRow, ...], summary_rows: tuple[SummaryRow, ...]) -> None:
    long_by_key: dict[ConfigurationKey, dict[Decimal, LongRow]] = {}
    for row in long_rows:
        _validate_run_config_fields(row.base, config)
        by_ratio = long_by_key.setdefault(row.key, {})
        if row.range_ratio in by_ratio:
            raise AnalyzerError(f"duplicate range ratio for configuration {row.key}")
        by_ratio[row.range_ratio] = row
    summary_by_key: dict[ConfigurationKey, SummaryRow] = {}
    for row in summary_rows:
        _validate_run_config_fields(row.base, config)
        if row.key in summary_by_key:
            raise AnalyzerError(f"duplicate summary configuration: {row.key}")
        summary_by_key[row.key] = row
    long_set = set(long_by_key)
    summary_set = set(summary_by_key)
    config_set = set(config.configurations)
    if long_set != summary_set or long_set != config_set:
        raise AnalyzerError("long/summary/run-config configuration set mismatch")
    for key in config.configurations:
        rows = long_by_key[key]
        ratios = set(rows)
        missing = set(RATIOS) - ratios
        if missing:
            raise AnalyzerError(f"missing range ratio for configuration {key}")
        extra = ratios - set(RATIOS)
        if extra:
            raise AnalyzerError(f"invalid range ratio for configuration {key}")
        first_base = next(iter(rows.values())).base
        for row in rows.values():
            for field in BASE_FIELDS:
                if row.base[field] != first_base[field]:
                    raise AnalyzerError(f"long base-field conflict: {field}")
        summary_base = summary_by_key[key].base
        for field in BASE_FIELDS:
            if first_base[field] != summary_base[field]:
                raise AnalyzerError(f"long/summary base-field conflict: {field}")


def load_inputs(result_dir: Path) -> Inputs:
    if not result_dir.is_dir():
        raise AnalyzerError(f"result directory is not an existing directory: {result_dir}")
    paths: dict[str, Path] = {}
    for name in (CONFIG_NAME, LONG_NAME, SUMMARY_NAME):
        path = result_dir / name
        if not path.is_file():
            raise AnalyzerError(f"required input is missing or is not a file: {path}")
        try:
            with path.open("rb"):
                pass
        except OSError as error:
            raise AnalyzerError(f"required input is unreadable: {path}: {error}") from error
        paths[name] = path
    config = load_run_config(paths[CONFIG_NAME])
    long_rows = load_long_rows(paths[LONG_NAME])
    summary_rows = load_summary_rows(paths[SUMMARY_NAME])
    _validate_cross_file(config, long_rows, summary_rows)
    return Inputs(config, long_rows, summary_rows)


def aggregate_configurations(inputs: Inputs) -> tuple[ConfigurationAnalysis, ...]:
    long_by_key: dict[ConfigurationKey, dict[Decimal, LongRow]] = {}
    for row in inputs.long_rows:
        long_by_key.setdefault(row.key, {})[row.range_ratio] = row
    summary_by_key = {row.key: row for row in inputs.summary_rows}
    analyses: list[ConfigurationAnalysis] = []
    for declared_order, key in enumerate(inputs.run_config.configurations):
        rows = long_by_key[key]
        metrics_by_ratio = {ratio: rows[ratio].metrics for ratio in RATIOS}
        metrics = tuple(metrics_by_ratio.values())
        incomplete_by_ratio = {
            ratio: metric.incomplete_query_count
            for ratio, metric in metrics_by_ratio.items()
        }
        total_incomplete = sum(incomplete_by_ratio.values())
        low_incomplete = sum(
            incomplete_by_ratio[ratio]
            for ratio in LOW_SELECTIVITY_RATIOS
        )
        recalls = tuple(metric.recall for metric in metrics)
        query_qps_values = tuple(metric.qps for metric in metrics)
        query_latency_values = tuple(metric.latency_ms for metric in metrics)
        candidate_counts = tuple(
            metric.avg_candidate_count for metric in metrics
        )
        recall_sum = _exact_decimal_sum(recalls)
        query_qps_sum = _exact_decimal_sum(query_qps_values)
        max_avg_candidate_count = max(candidate_counts)
        candidate_pool_size = inputs.run_config.candidate_pool_size
        analyses.append(ConfigurationAnalysis(
            key=key,
            declared_order=declared_order,
            row=MappingProxyType(dict(summary_by_key[key].row)),
            incomplete_by_ratio=MappingProxyType(incomplete_by_ratio),
            query_metrics_by_ratio=MappingProxyType(metrics_by_ratio),
            recall_sum=recall_sum,
            query_qps_sum=query_qps_sum,
            max_avg_candidate_count=max_avg_candidate_count,
            candidate_pool_size=candidate_pool_size,
            mean_recall=_reported_decimal_quotient(
                recall_sum, len(metrics)
            ),
            mean_query_qps=_reported_decimal_quotient(
                query_qps_sum, len(metrics)
            ),
            mean_query_latency_ms=_decimal_mean(query_latency_values),
            mean_avg_candidate_count=_decimal_mean(candidate_counts),
            max_candidate_multiplier=_reported_decimal_quotient(
                max_avg_candidate_count, candidate_pool_size
            ),
            total_incomplete_query_count=total_incomplete,
            low_ratio_incomplete_concentrated=(
                total_incomplete > 0 and low_incomplete * 2 >= total_incomplete
            ),
        ))
    return tuple(analyses)


def _canonical_row_integer(analysis: ConfigurationAnalysis, field: str) -> str:
    return str(parse_nonnegative_integer(analysis.row[field], field))


def _canonical_row_decimal(analysis: ConfigurationAnalysis, field: str) -> str:
    return canonical_decimal(parse_nonnegative_decimal(analysis.row[field], field))


def _analysis_csv_row(analysis: ConfigurationAnalysis) -> dict[str, str]:
    metrics = tuple(analysis.query_metrics_by_ratio[ratio] for ratio in RATIOS)
    return {
        "dataset": analysis.row["dataset"],
        "N": _canonical_row_integer(analysis, "N"),
        "attr_dim": _canonical_row_integer(analysis, "attr_dim"),
        "seed": _canonical_row_integer(analysis, "seed"),
        "query_num": _canonical_row_integer(analysis, "query_num"),
        "query_k": _canonical_row_integer(analysis, "query_k"),
        "segments_per_attr": str(analysis.key[0]),
        "initial_ratio": canonical_decimal(analysis.key[1]),
        "initial_size": _canonical_row_integer(analysis, "initial_size"),
        "remaining_size": _canonical_row_integer(analysis, "remaining_size"),
        "candidate_pool_size": _canonical_row_integer(analysis, "candidate_pool_size"),
        "search_ef": _canonical_row_integer(analysis, "search_ef"),
        "build_time_ms": _canonical_row_decimal(analysis, "build_time_ms"),
        "insert_time_ms": _canonical_row_decimal(analysis, "insert_time_ms"),
        "insert_qps": _canonical_row_decimal(analysis, "insert_qps"),
        "brute_to_dsg_transition_count": _canonical_row_integer(
            analysis, "brute_to_dsg_transition_count"
        ),
        "partial_index_size_bytes": _canonical_row_integer(
            analysis, "partial_index_size_bytes"
        ),
        "mean_recall": canonical_decimal(analysis.mean_recall),
        "min_recall": canonical_decimal(min(metric.recall for metric in metrics)),
        "mean_query_qps": canonical_decimal(analysis.mean_query_qps),
        "min_query_qps": canonical_decimal(min(metric.qps for metric in metrics)),
        "max_query_latency_ms": canonical_decimal(
            max(metric.latency_ms for metric in metrics)
        ),
        "max_avg_candidate_count": canonical_decimal(
            analysis.max_avg_candidate_count
        ),
        "max_candidate_multiplier": canonical_decimal(
            analysis.max_candidate_multiplier
        ),
        "total_incomplete_query_count": str(
            analysis.total_incomplete_query_count
        ),
        "incomplete_concentrated_in_low_selectivity": (
            "true" if analysis.low_ratio_incomplete_concentrated else "false"
        ),
        "candidate_warning_level": _analysis_candidate_warning_level(analysis),
    }


def render_analysis_csv(
    analyses: Sequence[ConfigurationAnalysis], destination: Path
) -> Path:
    rows = [_analysis_csv_row(analysis) for analysis in analyses]
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=destination.name + ".tmp.", dir=destination.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(
                stream, fieldnames=ANALYSIS_COLUMNS, extrasaction="raise"
            )
            writer.writeheader()
            writer.writerows(rows)
            stream.flush()
            os.fsync(stream.fileno())
        with temporary.open(newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream, strict=True)
            if tuple(reader.fieldnames or ()) != ANALYSIS_COLUMNS:
                raise AnalyzerError("analysis CSV schema validation failed")
            if len(list(reader)) != len(rows):
                raise AnalyzerError("analysis CSV row-count validation failed")
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return temporary


def _configuration_label(analysis: ConfigurationAnalysis) -> str:
    return _configuration_name(*analysis.key)


def _markdown_code_span(value: str) -> str:
    runs = [len(match.group()) for match in re.finditer(r"`+", value)]
    if not runs:
        return f"`{value}`"
    delimiter = "`" * (max(runs) + 1)
    return f"{delimiter} {value} {delimiter}"


def _ordered_group_totals(
    analyses: Sequence[ConfigurationAnalysis], key
) -> list[tuple[object, int, Decimal]]:
    grouped: dict[object, list[Decimal]] = {}
    for analysis in analyses:
        grouped.setdefault(key(analysis), []).append(
            parse_nonnegative_decimal(analysis.row["insert_qps"], "insert_qps")
        )
    return [
        (group, len(values), _exact_decimal_sum(values))
        for group, values in grouped.items()
    ]


def _ordered_group_means(
    analyses: Sequence[ConfigurationAnalysis], key
) -> list[tuple[object, int, Decimal]]:
    return [
        (group, count, _reported_decimal_quotient(total, count))
        for group, count, total in _ordered_group_totals(analyses, key)
    ]


def render_markdown(analyses: Sequence[ConfigurationAnalysis]) -> str:
    if not analyses:
        raise AnalyzerError("cannot render an empty analysis")
    first = analyses[0]
    segment_groups = _ordered_group_means(analyses, lambda item: item.key[0])
    ratio_groups = _ordered_group_means(analyses, lambda item: item.key[1])
    selected, all_severe = select_balanced_configuration(analyses)
    segments = list(dict.fromkeys(analysis.key[0] for analysis in analyses))
    initial_ratios = list(dict.fromkeys(analysis.key[1] for analysis in analyses))

    lines = [
        "# Dynamic Cell-DSG Result Analysis",
        "",
        "## Experiment Information",
        "",
        f"- Dataset: {_markdown_code_span(first.row['dataset'])}",
        f"- N: `{_canonical_row_integer(first, 'N')}`",
        f"- Attribute dimension: `{_canonical_row_integer(first, 'attr_dim')}`",
        f"- Seed: `{_canonical_row_integer(first, 'seed')}`",
        (
            f"- Queries / top-k: `{_canonical_row_integer(first, 'query_num')}` / "
            f"`{_canonical_row_integer(first, 'query_k')}`"
        ),
        f"- Candidate pool size: `{_canonical_row_integer(first, 'candidate_pool_size')}`",
        f"- Search ef: `{_canonical_row_integer(first, 'search_ef')}`",
        f"- Segments per attribute: `{', '.join(str(value) for value in segments)}`",
        (
            "- Initial ratios: `"
            + ", ".join(canonical_decimal(value) for value in initial_ratios)
            + "`"
        ),
        "",
        "## Configuration Base Metrics",
        "",
        "| Configuration | Segments | Initial ratio | Initial size | Remaining size | Build ms | Insert ms | InsertQPS | Transitions | Partial index bytes |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for analysis in analyses:
        lines.append(
            f"| `{_configuration_label(analysis)}` | {analysis.key[0]} | "
            f"{canonical_decimal(analysis.key[1])} | "
            f"{_canonical_row_integer(analysis, 'initial_size')} | "
            f"{_canonical_row_integer(analysis, 'remaining_size')} | "
            f"{_canonical_row_decimal(analysis, 'build_time_ms')} | "
            f"{_canonical_row_decimal(analysis, 'insert_time_ms')} | "
            f"{_canonical_row_decimal(analysis, 'insert_qps')} | "
            f"{_canonical_row_integer(analysis, 'brute_to_dsg_transition_count')} | "
            f"{_canonical_row_integer(analysis, 'partial_index_size_bytes')} |"
        )

    lines.extend((
        "",
        "## Query Aggregate Metrics",
        "",
        "| Configuration | Mean recall | Min recall | Mean QPS | Min QPS | Max latency ms | Max candidates |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ))
    for analysis in analyses:
        output = _analysis_csv_row(analysis)
        lines.append(
            f"| `{_configuration_label(analysis)}` | {output['mean_recall']} | "
            f"{output['min_recall']} | {output['mean_query_qps']} | "
            f"{output['min_query_qps']} | {output['max_query_latency_ms']} | "
            f"{output['max_avg_candidate_count']} |"
        )

    lines.extend((
        "",
        "## Candidate Explosion Check",
        "",
        "Thresholds: multiplier <= 1.5 is `none`; > 1.5 and <= 3.0 is `warning`; > 3.0 is `severe`.",
        "",
        "| Configuration | Max candidates | Candidate pool | Multiplier | Level |",
        "|---|---:|---:|---:|---|",
    ))
    for analysis in analyses:
        output = _analysis_csv_row(analysis)
        lines.append(
            f"| `{_configuration_label(analysis)}` | "
            f"{output['max_avg_candidate_count']} | "
            f"{output['candidate_pool_size']} | "
            f"{output['max_candidate_multiplier']} | "
            f"`{output['candidate_warning_level']}` |"
        )

    lines.extend((
        "",
        "## Incomplete Result Distribution",
        "",
        "Low selectivity is defined as ratios 0.01, 0.02, 0.04, and 0.08. Concentration is true when those ratios contain at least 50% of a positive total. When the total incomplete count is zero, concentration is false.",
        "",
        "| Configuration | 0.01 | 0.02 | 0.04 | 0.08 | 0.16 | 0.32 | 0.64 | Total | Concentrated low |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ))
    for analysis in analyses:
        counts = [str(analysis.incomplete_by_ratio[ratio]) for ratio in RATIOS]
        concentrated = (
            "true" if analysis.low_ratio_incomplete_concentrated else "false"
        )
        lines.append(
            f"| `{_configuration_label(analysis)}` | {' | '.join(counts)} | "
            f"{analysis.total_incomplete_query_count} | {concentrated} |"
        )

    lines.extend((
        "",
        "## InsertQPS by Segments",
        "",
        "Each configuration contributes exactly once to these means.",
        "",
        "| Segments | Configurations | Mean InsertQPS |",
        "|---:|---:|---:|",
    ))
    for group, count, mean in segment_groups:
        lines.append(f"| {group} | {count} | {canonical_decimal(mean)} |")

    lines.extend((
        "",
        "## InsertQPS by Initial Ratio",
        "",
        "Each configuration contributes exactly once to these means.",
        "",
        "| Initial ratio | Configurations | Mean InsertQPS |",
        "|---:|---:|---:|",
    ))
    for group, count, mean in ratio_groups:
        lines.append(
            f"| {canonical_decimal(group)} | {count} | {canonical_decimal(mean)} |"
        )

    lines.extend((
        "",
        "## Balanced Configuration",
        "",
        "Severe configurations are excluded when any non-severe configuration exists. The remaining configurations use this explicit lexicographic ordering:",
        "",
        "1. total incomplete query count ascending;",
        "2. maximum candidate multiplier ascending;",
        "3. mean recall descending;",
        "4. mean query QPS descending; and",
        "5. declared configuration order ascending as the final tie-break.",
        "",
    ))
    if all_severe:
        lines.extend(("**All configurations have severe candidate expansion.**", ""))
    lines.append(f"Selected configuration: `{_configuration_label(selected)}`")

    lines.extend(("", "## Automatic Conclusions", ""))
    for analysis in analyses:
        label = _configuration_label(analysis)
        level = _analysis_candidate_warning_level(analysis)
        multiplier = canonical_decimal(analysis.max_candidate_multiplier)
        if level == "none":
            lines.append(
                f"- `{label}` kept its candidate budget controlled "
                f"(maximum multiplier {multiplier}, level `none`)."
            )
        else:
            lines.append(
                f"- `{label}` reached a measured maximum candidate multiplier of "
                f"{multiplier}, classified as `{level}`."
            )
        if analysis.total_incomplete_query_count == 0:
            lines.append(f"- `{label}` had no incomplete queries.")
        elif analysis.low_ratio_incomplete_concentrated:
            lines.append(
                f"- `{label}` had {analysis.total_incomplete_query_count} incomplete "
                "queries concentrated in low-selectivity ratios."
            )
        else:
            lines.append(
                f"- `{label}` had {analysis.total_incomplete_query_count} incomplete "
                "queries without low-selectivity concentration."
            )
    segment_group_totals = _ordered_group_totals(
        analyses, lambda item: item.key[0]
    )
    _, maximum_segment_count, maximum_segment_total = segment_group_totals[0]
    for _, count, total in segment_group_totals[1:]:
        if _compare_decimal_ratios(
            total,
            count,
            maximum_segment_total,
            maximum_segment_count,
        ) > 0:
            maximum_segment_count = count
            maximum_segment_total = total
    fastest_segments = [
        str(group) for group, count, total in segment_group_totals
        if _compare_decimal_ratios(
            total,
            count,
            maximum_segment_total,
            maximum_segment_count,
        ) == 0
    ]
    maximum_segment_mean = _reported_decimal_quotient(
        maximum_segment_total, maximum_segment_count
    )
    lines.append(
        "- Segment group(s) `"
        + "`, `".join(fastest_segments)
        + "` had the maximum measured mean InsertQPS of "
        + canonical_decimal(maximum_segment_mean)
        + "."
    )
    selected_output = _analysis_csv_row(selected)
    lines.append(
        f"- `{_configuration_label(selected)}` was eligible with candidate "
        f"level `{selected_output['candidate_warning_level']}`, total incomplete "
        f"query count {selected_output['total_incomplete_query_count']}, maximum "
        f"candidate multiplier {selected_output['max_candidate_multiplier']}, "
        f"mean recall {selected_output['mean_recall']}, and mean query QPS "
        f"{selected_output['mean_query_qps']}; these computed values won the "
        "declared balanced lexicographic ordering for this experiment, not as a "
        "universal optimum."
    )
    return "\n".join(lines) + "\n"


def write_text_temp(destination: Path, text: str) -> Path:
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=destination.name + ".tmp.", dir=destination.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        if not temporary.read_text(encoding="utf-8"):
            raise AnalyzerError("Markdown validation failed: output is empty")
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return temporary


def _copy_to_unique_path(source: Path, marker: str) -> Path:
    descriptor, copy_name = tempfile.mkstemp(
        prefix=source.name + marker, dir=source.parent
    )
    os.close(descriptor)
    copy = Path(copy_name)
    try:
        shutil.copyfile(source, copy)
    except BaseException:
        _best_effort_unlink(copy)
        raise
    return copy


def _restore_from_backup(backup: Path, destination: Path) -> None:
    restore = _copy_to_unique_path(backup, ".restore.")
    try:
        os.replace(restore, destination)
    finally:
        _best_effort_unlink(restore)


def _best_effort_unlink(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass


def _exception_text(error: BaseException) -> str:
    return str(error) or type(error).__name__


def publish_pair(
    markdown_temp: Path,
    csv_temp: Path,
    markdown_final: Path,
    csv_final: Path,
    *,
    after_first_replace: Callable[[], None] | None = None,
) -> None:
    if markdown_final.resolve() == csv_final.resolve():
        raise AnalyzerError("Markdown and analysis CSV paths must differ")
    destinations = (markdown_final, csv_final)
    temporaries = (markdown_temp, csv_temp)
    prior_exists = tuple(destination.exists() for destination in destinations)
    if prior_exists[0] != prior_exists[1]:
        raise AnalyzerError("mixed pre-existing formal state")
    had_prior_pair = all(prior_exists)
    backups: list[Path | None] = [None, None]
    formal_mutation_attempted = False
    try:
        if had_prior_pair:
            for index, destination in enumerate(destinations):
                backups[index] = _copy_to_unique_path(destination, ".backup.")
            for destination, backup in zip(destinations, backups):
                if backup is None:
                    raise AnalyzerError(f"missing backup for {destination}")
                formal_mutation_attempted = True
                os.replace(destination, backup)
        for index, (temporary, destination) in enumerate(
            zip(temporaries, destinations)
        ):
            formal_mutation_attempted = True
            os.replace(temporary, destination)
            if index == 0 and after_first_replace is not None:
                after_first_replace()
    except BaseException as publication_error:
        rollback_errors: list[str] = []
        if formal_mutation_attempted and had_prior_pair:
            for backup, destination in zip(backups, destinations):
                if backup is None:
                    rollback_errors.append(f"missing backup for {destination}")
                    continue
                try:
                    _restore_from_backup(backup, destination)
                except BaseException as error:
                    rollback_errors.append(
                        f"restore {destination}: {_exception_text(error)}"
                    )
        elif formal_mutation_attempted:
            for destination in destinations:
                try:
                    destination.unlink(missing_ok=True)
                except BaseException as error:
                    rollback_errors.append(
                        f"remove {destination}: {_exception_text(error)}"
                    )

        if rollback_errors:
            convergence_errors: list[str] = []
            for destination in destinations:
                try:
                    destination.unlink(missing_ok=True)
                except BaseException as error:
                    convergence_errors.append(
                        f"remove {destination}: {_exception_text(error)}"
                    )
            for temporary in temporaries:
                try:
                    temporary.unlink(missing_ok=True)
                except BaseException as error:
                    convergence_errors.append(
                        f"remove staged {temporary}: {_exception_text(error)}"
                    )
            retained = ", ".join(
                str(path) for path in backups
                if path is not None
            )
            details = "; ".join((*rollback_errors, *convergence_errors))
            raise AnalyzerError(
                f"publication failed: {_exception_text(publication_error)}; "
                "rollback failed: "
                f"{details}; backups retained: {retained or 'none'}"
            ) from publication_error

        for path in temporaries:
            try:
                path.unlink(missing_ok=True)
            except BaseException:
                pass
        for backup in backups:
            if backup is not None:
                try:
                    backup.unlink(missing_ok=True)
                except BaseException:
                    pass
        raise
    for path in (*temporaries, *(path for path in backups if path is not None)):
        _best_effort_unlink(path)


class AnalyzerArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        self.exit(2, f"dynamic analyzer error: {message}\n")


def main(argv: Sequence[str] | None = None) -> int:
    parser = AnalyzerArgumentParser()
    parser.add_argument("--result_dir", type=Path, required=True)
    args = parser.parse_args(argv)
    inputs = load_inputs(args.result_dir)
    analyses = aggregate_configurations(inputs)
    markdown_final = args.result_dir / MARKDOWN_NAME
    csv_final = args.result_dir / ANALYSIS_CSV_NAME
    markdown_temp: Path | None = None
    csv_temp: Path | None = None
    try:
        csv_temp = render_analysis_csv(analyses, csv_final)
        markdown = render_markdown(analyses)
        markdown_temp = write_text_temp(markdown_final, markdown)
        publish_pair(markdown_temp, csv_temp, markdown_final, csv_final)
    except AnalyzerError:
        raise
    except OSError as error:
        raise AnalyzerError(f"failed to publish analysis outputs: {error}") from error
    finally:
        if markdown_temp is not None:
            _best_effort_unlink(markdown_temp)
        if csv_temp is not None:
            _best_effort_unlink(csv_temp)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except AnalyzerError as error:
        print(f"dynamic analyzer error: {error}", file=sys.stderr)
        raise SystemExit(2)
