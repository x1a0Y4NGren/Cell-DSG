#!/usr/bin/env python3
"""Strict collector for Phase 5.2 dynamic multi-attribute experiments."""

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


PCTS = (1, 2, 4, 8, 16, 32, 64)
DECIMAL_TOKEN_PATTERN = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$")
MAX_DECIMAL_TOKEN_LENGTH = 256
MAX_DECIMAL_SIGNIFICANT_DIGITS = 64
MAX_DECIMAL_ADJUSTED_EXPONENT = 1024
MAX_FIXED_DECIMAL_LENGTH = 4096
MAX_INTEGER_TOKEN_LENGTH = 64
METHODS = {
    "Dynamic-Exact-Scan", "Dynamic-Prefiltering-Indexed",
    "Dynamic-HNSW-PostFiltering", "Dynamic-Primary-DSG",
    "Rebuild-WinFilter-style", "Dynamic-Cell-DSG",
}
METHOD_ORDER = ("Dynamic-Exact-Scan", "Dynamic-Prefiltering-Indexed", "Dynamic-HNSW-PostFiltering", "Dynamic-Primary-DSG", "Rebuild-WinFilter-style", "Dynamic-Cell-DSG")
UPDATE_MODES = {
    "Dynamic-Exact-Scan": "membership",
    "Dynamic-Prefiltering-Indexed": "incremental",
    "Dynamic-HNSW-PostFiltering": "incremental",
    "Dynamic-Primary-DSG": "incremental",
    "Rebuild-WinFilter-style": "batch_rebuild",
    "Dynamic-Cell-DSG": "incremental",
}
CONFIG_KEYS = {
    "dataset", "N", "attr_dim", "seed", "query_num", "query_k",
    "search_ef", "candidate_pool_size", "min_cell_size", "initial_ratios",
    "segments_list", "methods", "configurations",
}
OPTIONAL_CONFIG_KEYS = {
    "git_commit", "build_dir", "dataset_path", "query_path", "attrs_path",
    "gt_root", "result_dir", "allow_synthetic_attrs", "attribute_source",
    "force_regenerate_split", "force_rebuild", "dsg_k",
    "dsg_ef_construction", "dsg_ef_max", "dsg_alpha", "hnsw_m",
    "hnsw_ef_construction", "winfilter_min_node_size", "winfilter_M",
    "winfilter_ef_construction", "executables",
}
HEADER_FIELDS = (
    "method", "segments_per_attr", "initial_ratio", "update_mode", "search_ef",
    "candidate_pool_size", "query_k", "min_cell_size", "seed",
    "initial_sha256", "remaining_sha256",
)
LEGACY_HEADER_FIELDS = tuple(field for field in HEADER_FIELDS if field != "update_mode")
LONG_COLUMNS = (
    "dataset", "N", "attr_dim", "seed", "query_num", "query_k", "method",
    "segments_per_attr", "initial_ratio", "initial_size", "remaining_size",
    "range_ratio", "candidate_pool_size", "search_ef", "initial_sha256",
    "remaining_sha256", "build_time_ms", "update_mode", "update_time_ms",
    "update_qps", "updated_count", "insert_time_ms", "insert_qps",
    "inserted_count", "brute_to_dsg_transition_count", "index_size_bytes",
    "partial_index_size_bytes", "query_recall", "query_qps",
    "query_latency_ms", "avg_touched_cells", "avg_candidate_count",
    "avg_touched_nodes", "avg_returned_after_filter", "incomplete_query_count",
)
SUMMARY_BASE = tuple(column for column in LONG_COLUMNS if column not in {
    "range_ratio", "query_recall", "query_qps", "query_latency_ms",
    "avg_touched_cells", "avg_touched_nodes", "avg_candidate_count", "avg_returned_after_filter",
    "incomplete_query_count",
})


class CollectionError(RuntimeError):
    pass


@dataclass(frozen=True)
class Configuration:
    method: str
    segment: str
    ratio: Decimal
    key: str


def decimal(text: str, description: str, *, nonnegative: bool = False) -> Decimal:
    if len(text) > MAX_DECIMAL_TOKEN_LENGTH or DECIMAL_TOKEN_PATTERN.fullmatch(text) is None:
        raise CollectionError(f"malformed number for {description}")
    try:
        value = Decimal(text)
    except InvalidOperation as error:
        raise CollectionError(f"malformed number for {description}") from error
    if not value.is_finite():
        raise CollectionError(f"invalid value for {description}")
    digits = len(value.as_tuple().digits)
    exponent = value.as_tuple().exponent
    adjusted = value.adjusted() if value else 0
    if (digits > MAX_DECIMAL_SIGNIFICANT_DIGITS or not isinstance(exponent, int) or
            abs(adjusted) > MAX_DECIMAL_ADJUSTED_EXPONENT):
        raise CollectionError(f"unsupported numeric representation for {description}")
    position = digits + exponent
    fixed_length = digits + exponent if exponent >= 0 else digits + 1 if position > 0 else 2 - position + digits
    if fixed_length + bool(value.as_tuple().sign) > MAX_FIXED_DECIMAL_LENGTH:
        raise CollectionError(f"unsupported numeric representation for {description}")
    if nonnegative and value < 0:
        raise CollectionError(f"invalid value for {description}")
    return value


def integer(text: str, description: str) -> int:
    if len(text) > MAX_INTEGER_TOKEN_LENGTH or not re.fullmatch(r"\d+", text):
        raise CollectionError(f"invalid non-negative integer for {description}")
    return int(text)


def positive_integer(text: str, description: str) -> int:
    value = integer(text, description)
    if value <= 0:
        raise CollectionError(f"{description} must be positive")
    return value


def canonical(value: Decimal) -> str:
    result = format(value, "f")
    return result.rstrip("0").rstrip(".") if "." in result else result


def initial_ratio(text: str, description: str = "initial_ratio") -> Decimal:
    value = decimal(text, description)
    if not Decimal(0) < value < Decimal(1):
        raise CollectionError("initial_ratio must be in (0,1)")
    return value


def split_tag(ratio: Decimal) -> str:
    percent = ratio * Decimal(100)
    if percent != percent.to_integral_value():
        raise CollectionError("initial_ratio does not have an integral percent split tag")
    return f"r{int(percent):03d}"


def expected_initial_count(n: int, ratio: Decimal) -> int:
    # Match the C++/approved-runner double conversion exactly.  In particular,
    # the approved N=50, ratio=0.58 regression intentionally yields 28.
    return int(float(ratio) * n)


def declared_split(config: dict[str, str], ratio: Decimal) -> dict[str, str]:
    tag = split_tag(ratio)
    return {name: config[f"split_{tag}_{name}"] for name in (
        "ratio", "initial_path", "remaining_path", "initial_sha256",
        "remaining_sha256", "initial_count", "remaining_count",
        "initial_size_bytes", "remaining_size_bytes",
    )}


def load_config(path: Path) -> tuple[dict[str, str], list[Configuration]]:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as error:
        raise CollectionError(f"failed to read run config: {error}") from error
    values: dict[str, str] = {}
    for line in lines:
        if "=" not in line:
            raise CollectionError("malformed run config line")
        key, value = line.split("=", 1)
        allowed = key in CONFIG_KEYS or key in OPTIONAL_CONFIG_KEYS or key.startswith("split_")
        if not allowed or key in values:
            raise CollectionError("unknown or duplicate run config key")
        values[key] = value
    if not CONFIG_KEYS.issubset(values):
        raise CollectionError("missing run config key")
    for key in ("build_dir", "dataset_path", "query_path", "attrs_path", "gt_root", "result_dir"):
        if key in values and (not values[key] or any(ord(char) < 32 or ord(char) == 127 for char in values[key])
                              or not Path(values[key]).is_absolute()):
            raise CollectionError(f"{key} must be a safe absolute path")
    n = positive_integer(values["N"], "N")
    attr_dim = integer(values["attr_dim"], "attr_dim")
    if attr_dim < 2:
        raise CollectionError("attr_dim must be at least 2")
    integer(values["seed"], "seed")
    query_num = positive_integer(values["query_num"], "query_num")
    query_k = positive_integer(values["query_k"], "query_k")
    search_ef = positive_integer(values["search_ef"], "search_ef")
    candidate_pool = positive_integer(values["candidate_pool_size"], "candidate_pool_size")
    min_cell_size = positive_integer(values["min_cell_size"], "min_cell_size")
    if query_k > n or candidate_pool > n or query_k > candidate_pool:
        raise CollectionError("query_k, candidate_pool_size, and N are inconsistent")
    declared_methods = values["methods"].split()
    if tuple(declared_methods) != METHOD_ORDER:
        raise CollectionError("method set mismatch")
    configurations: list[Configuration] = []
    seen: set[tuple[str, str, Decimal]] = set()
    for token in values["configurations"].split():
        parts = token.split("|")
        if len(parts) != 4:
            raise CollectionError("malformed configuration entry")
        method, segment, ratio_text, key = parts
        ratio = initial_ratio(ratio_text)
        identity = (method, segment, ratio)
        if method not in METHODS or identity in seen or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", key) is None:
            raise CollectionError("invalid or duplicate configuration")
        if (method == "Dynamic-Cell-DSG") != (segment != "na"):
            raise CollectionError("segments_per_attr applicability mismatch")
        seen.add(identity)
        configurations.append(Configuration(method, segment, ratio, key))
    ratios = [initial_ratio(value) for value in values["initial_ratios"].split()]
    if len(set(ratios)) != len(ratios) or not ratios:
        raise CollectionError("invalid initial ratios")
    segments = values["segments_list"].split()
    if not segments or len(set(segments)) != len(segments):
        raise CollectionError("invalid segments list")
    for segment in segments:
        if integer(segment, "segments_list") == 0:
            raise CollectionError("segments must be positive")
    expected_split_keys = {
        f"split_{split_tag(ratio)}_{field}"
        for ratio in ratios
        for field in ("ratio", "initial_path", "remaining_path", "initial_sha256",
                      "remaining_sha256", "initial_count", "remaining_count",
                      "initial_size_bytes", "remaining_size_bytes")
    }
    actual_split_keys = {key for key in values if key.startswith("split_")}
    if actual_split_keys != expected_split_keys:
        raise CollectionError("split declaration schema mismatch")
    for ratio in ratios:
        declared = declared_split(values, ratio)
        if initial_ratio(declared["ratio"], "split ratio") != ratio:
            raise CollectionError("split declaration ratio mismatch")
        if not declared["initial_path"] or not declared["remaining_path"]:
            raise CollectionError("split declaration path is empty")
        if any(any(ord(char) < 32 or ord(char) == 127 for char in value)
               for value in (declared["initial_path"], declared["remaining_path"])):
            raise CollectionError("split declaration path is unsafe")
        if any(re.fullmatch(r"[0-9a-f]{64}", declared[field]) is None
               for field in ("initial_sha256", "remaining_sha256")):
            raise CollectionError("invalid split declaration SHA-256")
        initial_count = integer(declared["initial_count"], "split initial_count")
        remaining_count = integer(declared["remaining_count"], "split remaining_count")
        if (positive_integer(declared["initial_size_bytes"], "split initial_size_bytes") <= 0 or
                positive_integer(declared["remaining_size_bytes"], "split remaining_size_bytes") <= 0):
            raise CollectionError("split declaration byte size mismatch")
        if initial_count != expected_initial_count(n, ratio) or remaining_count != n - initial_count:
            raise CollectionError("split declaration count mismatch")
    expected_identities = [(method, "na" if method != "Dynamic-Cell-DSG" else segment, ratio)
                           for ratio in ratios for method in METHOD_ORDER
                           for segment in (segments if method == "Dynamic-Cell-DSG" else ["na"])]
    if [(item.method, item.segment, item.ratio) for item in configurations] != expected_identities:
        raise CollectionError("configuration grid size mismatch")
    return values, configurations


def parse_tokens(line: str, prefix: str, fields: tuple[str, ...]) -> dict[str, str]:
    if not line.startswith(prefix + " "):
        raise CollectionError(f"unexpected record, expected {prefix}")
    tokens = line[len(prefix) + 1:].split()
    if len(tokens) != len(fields):
        raise CollectionError(f"wrong field count for {prefix}")
    result: dict[str, str] = {}
    for token, field in zip(tokens, fields):
        if token.count("=") != 1:
            raise CollectionError(f"malformed field in {prefix}")
        key, value = token.split("=", 1)
        if key != field or not value or key in result:
            raise CollectionError(f"missing, duplicate, or unknown field in {prefix}")
        result[key] = value
    return result


def parse_incremental_update(line: str, prefix: str, fields: tuple[str, ...]) -> dict[str, str]:
    extras = ("UpdateTimeMs", "UpdateQPS", "UpdatedCount")
    count = len(line[len(prefix) + 1:].split()) if line.startswith(prefix + " ") else 0
    if count == len(fields):
        record = parse_tokens(line, prefix, fields)
        return {**record, "UpdateTimeMs": record["InsertTimeMs"],
                "UpdateQPS": record["InsertQPS"], "UpdatedCount": record["InsertedCount"]}
    return parse_tokens(line, prefix, fields + extras)


def parse_header(line: str, expected: Configuration, config: dict[str, str]) -> dict[str, str]:
    prefix = "[runner][config]"
    token_count = len(line[len(prefix) + 1:].split()) if line.startswith(prefix + " ") else 0
    if token_count == len(LEGACY_HEADER_FIELDS):
        fields = parse_tokens(line, prefix, LEGACY_HEADER_FIELDS)
        fields["update_mode"] = UPDATE_MODES[expected.method]
    else:
        fields = parse_tokens(line, prefix, HEADER_FIELDS)
    approximate = expected.method != "Dynamic-Exact-Scan"
    wanted = {
        "method": expected.method,
        "segments_per_attr": expected.segment,
        "initial_ratio": canonical(expected.ratio), "update_mode": UPDATE_MODES[expected.method],
        "search_ef": config["search_ef"] if approximate else "na",
        "candidate_pool_size": config["candidate_pool_size"] if approximate else "na",
        "query_k": config["query_k"],
        "min_cell_size": config["min_cell_size"] if expected.method == "Dynamic-Cell-DSG" else "na",
        "seed": config["seed"],
    }
    for key, value in wanted.items():
        actual = fields[key]
        if key == "initial_ratio":
            if initial_ratio(actual, key) != expected.ratio:
                raise CollectionError("configuration header mismatch")
        elif actual != value:
            raise CollectionError("configuration header mismatch")
    for key in ("initial_sha256", "remaining_sha256"):
        if not re.fullmatch(r"[0-9a-f]{64}", fields[key]):
            raise CollectionError("invalid split SHA-256")
    declared = declared_split(config, expected.ratio)
    if (fields["initial_sha256"] != declared["initial_sha256"] or
            fields["remaining_sha256"] != declared["remaining_sha256"]):
        raise CollectionError("log split identity does not match run config")
    return fields


def nonnegative_fields(record: dict[str, str], names: tuple[str, ...]) -> None:
    for name in names:
        decimal(record[name], name, nonnegative=True)


def positive(value: str, description: str) -> Decimal:
    parsed = decimal(value, description)
    if parsed <= 0:
        raise CollectionError(f"{description} must be positive")
    return parsed


def close_decimal(actual: Decimal, expected: Decimal) -> bool:
    return abs(actual - expected) <= max(Decimal("1e-9"), Decimal("1e-6") * abs(expected))


def parse_logs(config: dict[str, str], expected: Configuration, log_dir: Path) -> tuple[dict[str, str], dict[str, str], list[dict[str, str]]]:
    try:
        root = log_dir.resolve(strict=True)
        def read_log(suffix: str) -> list[str]:
            path = log_dir / f"{expected.key}_{suffix}.log"
            resolved = path.resolve(strict=True)
            if resolved.parent != root or path.is_symlink() or not resolved.is_file():
                raise CollectionError("unsafe or non-regular log path")
            return resolved.read_text(encoding="utf-8").splitlines()
        build_lines = read_log("build")
        query_lines = read_log("insert_query")
    except OSError as error:
        raise CollectionError(f"missing log: {error}") from error
    if len(build_lines) != 2 or len(query_lines) < 2:
        raise CollectionError("each configuration requires one build and one insert record")
    build_header = parse_header(build_lines[0], expected, config)
    query_header = parse_header(query_lines[0], expected, config)
    if build_header != query_header:
        raise CollectionError("build/query split header mismatch")
    method = expected.method
    if method == "Dynamic-Exact-Scan":
        build = parse_tokens(build_lines[1], "[DynamicExactScan][BuildContext]", ("InitialSize", "RemainingSize"))
        insert = parse_incremental_update(query_lines[1], "[DynamicExactScan][Insert]", ("InsertTimeMs", "InsertQPS", "InsertedCount"))
        query_prefix = "[DynamicExactScan][Query]"
        query_fields = ("RangeRatio", "QueryRecall", "QueryQPS", "QueryLatencyMs", "AvgCandidateCount", "AvgReturnedAfterFilter", "IncompleteQueryCount")
    elif method == "Dynamic-Prefiltering-Indexed":
        build = parse_tokens(build_lines[1], "[DynamicPrefilterIndexed][Build]", ("BuildTimeMs", "PartialIndexSizeBytes", "InitialSize", "RemainingSize"))
        insert = parse_incremental_update(query_lines[1], "[DynamicPrefilterIndexed][Insert]", ("InsertTimeMs", "InsertQPS", "InsertedCount"))
        query_prefix = "[DynamicPrefilterIndexed][Query]"
        query_fields = ("RangeRatio", "QueryRecall", "QueryQPS", "QueryLatencyMs", "PartialIndexSizeBytes", "AvgCandidateCount", "AvgReturnedAfterFilter", "IncompleteQueryCount")
    elif method == "Dynamic-HNSW-PostFiltering":
        build = parse_tokens(build_lines[1], "[DynamicHNSW][Build]", ("BuildTimeMs", "PartialIndexSizeBytes", "InitialSize", "RemainingSize", "Capacity"))
        insert = parse_incremental_update(query_lines[1], "[DynamicHNSW][Insert]", ("InsertTimeMs", "InsertQPS", "InsertedCount"))
        query_prefix = "[DynamicHNSW][Query]"
        query_fields = ("RangeRatio", "QueryRecall", "QueryQPS", "QueryLatencyMs", "PartialIndexSizeBytes", "AvgCandidateCount", "AvgReturnedAfterFilter", "IncompleteQueryCount")
        if integer(build["Capacity"], "Capacity") != integer(config["N"], "N"):
            raise CollectionError("HNSW capacity mismatch")
    elif method == "Dynamic-Primary-DSG":
        build = parse_tokens(build_lines[1], "[DynamicPrimaryDSG][Build]", ("BuildTimeMs", "PartialIndexSizeBytes", "InitialSize", "RemainingSize"))
        insert = parse_incremental_update(query_lines[1], "[DynamicPrimaryDSG][Insert]", ("InsertTimeMs", "InsertQPS", "InsertedCount"))
        query_prefix = "[DynamicPrimaryDSG][Query]"
        query_fields = ("RangeRatio", "QueryRecall", "QueryQPS", "QueryLatencyMs", "PartialIndexSizeBytes", "AvgCandidateCount", "AvgReturnedAfterFilter", "IncompleteQueryCount")
    elif method == "Rebuild-WinFilter-style":
        build = parse_tokens(build_lines[1], "[RebuildWinFilterStyle][Build]", ("InitialBuildTimeMs", "PartialIndexSizeBytes", "InitialSize", "RemainingSize"))
        insert = parse_tokens(query_lines[1], "[RebuildWinFilterStyle][Update]", ("RebuildTimeMs", "UpdateQPS", "UpdatedCount", "PartialIndexSizeBytes", "IndexSizeBytes"))
        query_prefix = "[RebuildWinFilterStyle][Query]"
        query_fields = ("RangeRatio", "QueryRecall", "QueryQPS", "QueryLatencyMs", "PartialIndexSizeBytes", "IndexSizeBytes", "AvgTouchedNodes", "AvgCandidateCount", "AvgReturnedAfterFilter", "IncompleteQueryCount")
    else:
        build = parse_tokens(build_lines[1], "[DynamicCellDSG][Build]", ("BuildTimeMs", "IndexSizeBytes", "InitialSize", "RemainingSize", "TotalCells", "NonEmptyCells", "DsgCells", "BruteCells", "AvgCellSize", "MinCellSize", "MaxCellSize"))
        insert = parse_incremental_update(query_lines[1], "[DynamicCellDSG][Insert]", ("InsertTimeMs", "InsertQPS", "InsertedCount", "BruteToDsgTransitionCount"))
        query_prefix = "[DynamicCellDSG][Query]"
        query_fields = ("RangeRatio", "QueryRecall", "QueryQPS", "QueryLatencyMs", "IndexSizeBytes", "AvgTouchedCells", "AvgCandidateCount", "AvgReturnedAfterFilter", "IncompleteQueryCount")
    initial = integer(build["InitialSize"], "InitialSize")
    remaining = integer(build["RemainingSize"], "RemainingSize")
    n = positive_integer(config["N"], "N")
    expected_initial = expected_initial_count(n, expected.ratio)
    if initial < 1 or initial >= n or remaining != n - initial or initial != expected_initial:
        raise CollectionError("split sizes do not match initial_ratio")
    if initial + remaining != n:
        raise CollectionError("initial_size + remaining_size mismatch")
    declared = declared_split(config, expected.ratio)
    if (initial != integer(declared["initial_count"], "split initial_count") or
            remaining != integer(declared["remaining_count"], "split remaining_count")):
        raise CollectionError("log split sizes do not match run config")
    if method == "Dynamic-Cell-DSG":
        total = positive_integer(build["TotalCells"], "TotalCells")
        nonempty = integer(build["NonEmptyCells"], "NonEmptyCells")
        dsg = integer(build["DsgCells"], "DsgCells")
        brute = integer(build["BruteCells"], "BruteCells")
        average = decimal(build["AvgCellSize"], "AvgCellSize", nonnegative=True)
        minimum = integer(build["MinCellSize"], "MinCellSize")
        maximum = integer(build["MaxCellSize"], "MaxCellSize")
        attr_dim = integer(config["attr_dim"], "attr_dim")
        if attr_dim < 2:
            raise CollectionError("Cell DSG requires attr_dim >= 2")
        segment_count = positive_integer(expected.segment, "segments_per_attr")
        expected_total = 1
        maximum_cells = (1 << 64) - 1
        for _ in range(attr_dim - 1):
            if expected_total > maximum_cells // segment_count:
                raise CollectionError("cell partition cardinality overflow")
            expected_total *= segment_count
        if total != expected_total:
            raise CollectionError("TotalCells does not match partition cardinality")
        if nonempty > total or dsg + brute != nonempty:
            raise CollectionError("inconsistent cell counts")
        if nonempty:
            expected_average = Decimal(initial) / Decimal(nonempty)
            if (minimum <= 0 or maximum <= 0 or minimum > maximum or
                    not Decimal(minimum) <= average <= Decimal(maximum) or
                    not close_decimal(average, expected_average) or
                    initial < nonempty * minimum or initial > nonempty * maximum):
                raise CollectionError("inconsistent cell size metrics")
        elif initial or minimum or maximum or average:
            raise CollectionError("empty cell metrics must be zero")
    for name in ("PartialIndexSizeBytes", "IndexSizeBytes"):
        if name in build:
            positive_integer(build[name], name)
    count_name = "UpdatedCount"
    if integer(insert[count_name], count_name) != remaining:
        raise CollectionError("updated_count mismatch")
    if method == "Dynamic-Cell-DSG":
        transition_count = integer(insert["BruteToDsgTransitionCount"], "BruteToDsgTransitionCount")
        if transition_count > remaining or transition_count > total - dsg:
            raise CollectionError("BruteToDsgTransitionCount exceeds updated count")
    time_name = "RebuildTimeMs" if method == "Rebuild-WinFilter-style" else "UpdateTimeMs"
    qps_name = "UpdateQPS"
    update_time, update_qps = positive(insert[time_name], time_name), positive(insert[qps_name], qps_name)
    expected_qps = Decimal(remaining) * Decimal(1000) / update_time
    if not close_decimal(update_qps, expected_qps):
        raise CollectionError("update throughput mismatch")
    if method == "Rebuild-WinFilter-style":
        positive_integer(insert["PartialIndexSizeBytes"], "PartialIndexSizeBytes")
        positive_integer(insert["IndexSizeBytes"], "IndexSizeBytes")
        if insert["PartialIndexSizeBytes"] != build["PartialIndexSizeBytes"]:
            raise CollectionError("Rebuild partial index size mismatch")
    if "BuildTimeMs" in build:
        nonnegative_fields(build, ("BuildTimeMs",))
    if "InitialBuildTimeMs" in build:
        nonnegative_fields(build, ("InitialBuildTimeMs",))
    queries: list[dict[str, str]] = []
    observed: list[int] = []
    for line in query_lines[2:]:
        query = parse_tokens(line, query_prefix, query_fields)
        pct_value = decimal(query["RangeRatio"], "RangeRatio")
        if pct_value != pct_value.to_integral_value() or int(pct_value) not in PCTS or int(pct_value) in observed:
            raise CollectionError("duplicate or unexpected query ratio")
        observed.append(int(pct_value))
        recall = decimal(query["QueryRecall"], "QueryRecall")
        if not Decimal(0) <= recall <= Decimal(1):
            raise CollectionError("QueryRecall must be in [0,1]")
        if method == "Dynamic-Prefiltering-Indexed" and abs(recall - Decimal(1)) > Decimal("1e-9"):
            raise CollectionError("Prefilter recall must be exact")
        nonnegative_fields(query, ("QueryQPS", "QueryLatencyMs", "AvgCandidateCount", "AvgReturnedAfterFilter"))
        if decimal(query["AvgCandidateCount"], "AvgCandidateCount") > Decimal(config["N"]):
            raise CollectionError("AvgCandidateCount exceeds N")
        if decimal(query["AvgReturnedAfterFilter"], "AvgReturnedAfterFilter") > Decimal(config["query_k"]):
            raise CollectionError("AvgReturnedAfterFilter exceeds query_k")
        for name in ("AvgTouchedCells", "AvgTouchedNodes"):
            if name in query:
                decimal(query[name], name, nonnegative=True)
        if method == "Dynamic-Cell-DSG" and decimal(query["AvgTouchedCells"], "AvgTouchedCells") > Decimal(total):
            raise CollectionError("AvgTouchedCells exceeds TotalCells")
        if "AvgTouchedNodes" in query and decimal(query["AvgTouchedNodes"], "AvgTouchedNodes") > Decimal(n):
            raise CollectionError("AvgTouchedNodes exceeds N")
        for name in ("PartialIndexSizeBytes", "IndexSizeBytes"):
            if name in query:
                positive_integer(query[name], name)
        incomplete = integer(query["IncompleteQueryCount"], "IncompleteQueryCount")
        if incomplete > integer(config["query_num"], "query_num"):
            raise CollectionError("IncompleteQueryCount exceeds query_num")
        build_size = build.get("PartialIndexSizeBytes", build.get("IndexSizeBytes", ""))
        query_size = query.get("PartialIndexSizeBytes", query.get("IndexSizeBytes", ""))
        if build_size != query_size:
            raise CollectionError("partial index size mismatch")
        if method == "Rebuild-WinFilter-style" and query["IndexSizeBytes"] != insert["IndexSizeBytes"]:
            raise CollectionError("full index size mismatch")
        queries.append(query)
    if tuple(observed) != PCTS:
        raise CollectionError("query ratios are not in canonical order")
    base = {**build, **insert, "UpdateTimeMs": insert[time_name], "UpdateQPS": insert[qps_name], "UpdatedCount": insert[count_name]}
    if method != "Rebuild-WinFilter-style":
        if (not close_decimal(decimal(base["InsertTimeMs"], "InsertTimeMs"), decimal(base["UpdateTimeMs"], "UpdateTimeMs")) or
                not close_decimal(decimal(base["InsertQPS"], "InsertQPS"), decimal(base["UpdateQPS"], "UpdateQPS")) or
                integer(base["InsertedCount"], "InsertedCount") != integer(base["UpdatedCount"], "UpdatedCount")):
            raise CollectionError("incremental insert/update mismatch")
    return build_header, base, queries


def make_rows(config: dict[str, str], configurations: list[Configuration], log_dir: Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    expected_files = {f"{item.key}_{suffix}.log" for item in configurations for suffix in ("build", "insert_query")}
    for path in log_dir.iterdir():
        if path.name not in expected_files or path.is_symlink() or not path.is_file():
            raise CollectionError("unexpected experiment log")
    split_by_ratio: dict[Decimal, tuple[str, str, str, str]] = {}
    for expected in configurations:
        header, base, queries = parse_logs(config, expected, log_dir)
        pair = (header["initial_sha256"], header["remaining_sha256"], base["InitialSize"], base["RemainingSize"])
        if expected.ratio in split_by_ratio and split_by_ratio[expected.ratio] != pair:
            raise CollectionError("split SHA-256 mismatch across methods")
        split_by_ratio[expected.ratio] = pair
        for query in queries:
            pct = int(decimal(query["RangeRatio"], "RangeRatio"))
            partial = base.get("PartialIndexSizeBytes", base.get("IndexSizeBytes", ""))
            row = {
                "dataset": config["dataset"], "N": config["N"],
                "attr_dim": config["attr_dim"], "seed": config["seed"],
                "query_num": config["query_num"], "query_k": config["query_k"],
                "method": expected.method,
                "segments_per_attr": "" if expected.segment == "na" else expected.segment,
                "initial_ratio": canonical(expected.ratio),
                "initial_size": base["InitialSize"], "remaining_size": base["RemainingSize"],
                "range_ratio": canonical(Decimal(pct) / Decimal(100)),
                "candidate_pool_size": "" if expected.method == "Dynamic-Exact-Scan" else config["candidate_pool_size"],
                "search_ef": "" if expected.method == "Dynamic-Exact-Scan" else config["search_ef"],
                "initial_sha256": pair[0], "remaining_sha256": pair[1],
                "build_time_ms": canonical(decimal(base.get("BuildTimeMs", base.get("InitialBuildTimeMs", "0")), "BuildTimeMs")) if ("BuildTimeMs" in base or "InitialBuildTimeMs" in base) else "",
                "update_mode": UPDATE_MODES[expected.method],
                "update_time_ms": canonical(decimal(base["UpdateTimeMs"], "UpdateTimeMs")),
                "update_qps": canonical(decimal(base["UpdateQPS"], "UpdateQPS")),
                "updated_count": base["UpdatedCount"],
                "insert_time_ms": canonical(decimal(base["InsertTimeMs"], "InsertTimeMs")) if "InsertTimeMs" in base else "",
                "insert_qps": canonical(decimal(base["InsertQPS"], "InsertQPS")) if "InsertQPS" in base else "",
                "inserted_count": base.get("InsertedCount", ""),
                "brute_to_dsg_transition_count": base.get("BruteToDsgTransitionCount", ""),
                "index_size_bytes": base.get("IndexSizeBytes", "") if expected.method == "Rebuild-WinFilter-style" else "",
                "partial_index_size_bytes": partial,
                "query_recall": canonical(decimal(query["QueryRecall"], "QueryRecall")),
                "query_qps": canonical(decimal(query["QueryQPS"], "QueryQPS")),
                "query_latency_ms": canonical(decimal(query["QueryLatencyMs"], "QueryLatencyMs")),
                "avg_touched_cells": query.get("AvgTouchedCells", ""),
                "avg_touched_nodes": canonical(decimal(query["AvgTouchedNodes"], "AvgTouchedNodes")) if "AvgTouchedNodes" in query else "",
                "avg_candidate_count": canonical(decimal(query["AvgCandidateCount"], "AvgCandidateCount")),
                "avg_returned_after_filter": canonical(decimal(query["AvgReturnedAfterFilter"], "AvgReturnedAfterFilter")),
                "incomplete_query_count": query["IncompleteQueryCount"],
            }
            integer_columns = ("N", "attr_dim", "seed", "query_num", "query_k", "segments_per_attr", "initial_size", "remaining_size", "candidate_pool_size", "search_ef", "updated_count", "inserted_count", "brute_to_dsg_transition_count", "index_size_bytes", "partial_index_size_bytes", "incomplete_query_count")
            decimal_columns = ("initial_ratio", "range_ratio", "build_time_ms", "update_time_ms", "update_qps", "insert_time_ms", "insert_qps", "query_recall", "query_qps", "query_latency_ms", "avg_touched_cells", "avg_touched_nodes", "avg_candidate_count", "avg_returned_after_filter")
            for name in integer_columns:
                if row[name] != "": row[name] = str(integer(row[name], name))
            for name in decimal_columns:
                if row[name] != "": row[name] = canonical(decimal(row[name], name))
            rows.append(row)
    return rows


def summary_columns() -> tuple[str, ...]:
    result = list(SUMMARY_BASE)
    for pct in PCTS:
        for metric in ("query_recall", "query_qps", "query_latency_ms", "avg_touched_cells", "avg_touched_nodes", "avg_candidate_count", "avg_returned_after_filter", "incomplete_query_count"):
            result.append(f"{metric}_{pct}pct")
    result.append("incomplete_query_count_total")
    return tuple(result)


SUMMARY_COLUMNS = summary_columns()


def make_summary(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    grouped: dict[tuple[str, str, str], list[dict[str, str]]] = {}
    for row in rows:
        grouped.setdefault((row["method"], row["segments_per_attr"], row["initial_ratio"]), []).append(row)
    result = []
    for group in grouped.values():
        if len(group) != 7:
            raise CollectionError("summary group does not have seven ratios")
        first = group[0]
        output = {key: first[key] for key in SUMMARY_BASE}
        total = 0
        by_ratio = {row["range_ratio"]: row for row in group}
        for pct in PCTS:
            row = by_ratio[canonical(Decimal(pct) / Decimal(100))]
            for metric in ("query_recall", "query_qps", "query_latency_ms", "avg_touched_cells", "avg_touched_nodes", "avg_candidate_count", "avg_returned_after_filter", "incomplete_query_count"):
                output[f"{metric}_{pct}pct"] = row[metric]
            total += int(row["incomplete_query_count"])
        output["incomplete_query_count_total"] = str(total)
        result.append(output)
    return result


def write_temp(path: Path, columns: tuple[str, ...], rows: list[dict[str, str]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix=path.name + ".tmp.", dir=path.parent)
    with os.fdopen(descriptor, "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="raise")
        writer.writeheader(); writer.writerows(rows); stream.flush(); os.fsync(stream.fileno())
    return Path(name)


def publish_pair(long_temp: Path, wide_temp: Path, long_path: Path, wide_path: Path) -> None:
    backups: list[tuple[Path, Path]] = []
    installed: list[Path] = []
    def backup_path(target: Path) -> Path:
        descriptor, name = tempfile.mkstemp(prefix=target.name + ".backup.", dir=target.parent)
        os.close(descriptor)
        path = Path(name); path.unlink()
        return path
    try:
        for target in (long_path, wide_path):
            if target.exists():
                backup = backup_path(target)
                os.replace(target, backup); backups.append((target, backup))
        os.replace(long_temp, long_path); installed.append(long_path)
        os.replace(wide_temp, wide_path); installed.append(wide_path)
    except BaseException:
        for target in installed:
            target.unlink(missing_ok=True)
        for target, backup in reversed(backups):
            if backup.exists(): os.replace(backup, target)
        long_temp.unlink(missing_ok=True); wide_temp.unlink(missing_ok=True)
        raise
    for _, backup in backups: backup.unlink(missing_ok=True)


def run(args: argparse.Namespace) -> None:
    long_identity = args.long_csv.resolve(strict=False)
    summary_identity = args.summary_csv.resolve(strict=False)
    if long_identity == summary_identity:
        raise CollectionError("long and summary CSV paths must differ")
    config, configurations = load_config(args.config)
    rows = make_rows(config, configurations, args.log_dir)
    summary = make_summary(rows)
    long_temp = write_temp(args.long_csv, LONG_COLUMNS, rows)
    try:
        wide_temp = write_temp(args.summary_csv, SUMMARY_COLUMNS, summary)
    except BaseException:
        long_temp.unlink(missing_ok=True); raise
    publish_pair(long_temp, wide_temp, args.long_csv, args.summary_csv)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--log-dir", required=True, type=Path)
    parser.add_argument("--long-csv", required=True, type=Path)
    parser.add_argument("--summary-csv", required=True, type=Path)
    try:
        run(parser.parse_args())
    except (CollectionError, OSError, csv.Error, KeyError) as error:
        print(f"dynamic all-methods collector error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
