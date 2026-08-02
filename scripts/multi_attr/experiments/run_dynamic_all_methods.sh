#!/usr/bin/env bash
# Complete Phase 5.2 dynamic baseline grid.  Logs are staged per attempt so a
# failed attempt can never become collector input.
set -euo pipefail

SCRIPT_DIR="$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

die() { echo "dynamic all-methods runner error: $*" >&2; exit 1; }
require_file() { [[ -f "$1" ]] || die "missing file: $1"; }
require_dir() { [[ -d "$1" ]] || die "missing directory: $1"; }
require_exe() { [[ -x "$1" ]] || die "missing executable: $1"; }
positive_integer() { [[ "$2" =~ ^[1-9][0-9]*$ ]] || die "$1 must be a positive integer"; }
flag() { [[ "$2" == 0 || "$2" == 1 ]] || die "$1 must be 0 or 1"; }
sha256_file() { sha256sum -- "$1" | awk '{print $1}'; }
file_signature() { local path size sha; path="$(realpath -- "$1")" || return 1; size="$(stat -c %s -- "$1")" || return 1; sha="$(sha256_file "$1")" || return 1; printf '%s|%s|%s' "$path" "$size" "$sha"; }
logical_file_signature() { local size sha; size="$(stat -c %s -- "$1")" || return 1; sha="$(sha256_file "$1")" || return 1; printf '%s|%s|%s' "$2" "$size" "$sha"; }

BUILD_DIR="${BUILD_DIR:-build-phase52}"
RESULT_ROOT="${RESULT_ROOT:-results/phase52-dynamic-baselines}"
DATASET="${DATASET:-toy}"; N="${N:-10000}"; ATTR_DIM="${ATTR_DIM:-3}"; SEED="${SEED:-2025}"
QUERY_NUM="${QUERY_NUM:-100}"; QUERY_K="${QUERY_K:-10}"
DATASET_PATH="${DATASET_PATH:-}"; QUERY_PATH="${QUERY_PATH:-}"; ATTRS="${ATTRS:-}"; GT_ROOT="${GT_ROOT:-}"
SEARCH_EF="${SEARCH_EF:-200}"; CANDIDATE_POOL_SIZE="${CANDIDATE_POOL_SIZE:-100}"
INITIAL_RATIOS="${INITIAL_RATIOS:-0.25 0.5 0.75}"; SEGMENTS_LIST="${SEGMENTS_LIST:-2 4 8}"
MIN_CELL_SIZE="${MIN_CELL_SIZE:-64}"; DSG_K="${DSG_K:-16}"; DSG_EF_CONSTRUCTION="${DSG_EF_CONSTRUCTION:-200}"; DSG_EF_MAX="${DSG_EF_MAX:-500}"; DSG_ALPHA="${DSG_ALPHA:-1.2}"
HNSW_M="${HNSW_M:-16}"; HNSW_EF_CONSTRUCTION="${HNSW_EF_CONSTRUCTION:-200}"
WINFILTER_MIN_NODE_SIZE="${WINFILTER_MIN_NODE_SIZE:-64}"; WINFILTER_M="${WINFILTER_M:-16}"; WINFILTER_EF_CONSTRUCTION="${WINFILTER_EF_CONSTRUCTION:-200}"
ALLOW_SYNTHETIC_ATTRS="${ALLOW_SYNTHETIC_ATTRS:-0}"; FORCE_REGENERATE_SPLIT="${FORCE_REGENERATE_SPLIT:-0}"; FORCE_REBUILD="${FORCE_REBUILD:-0}"

[[ "$DATASET" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ && "$DATASET" != . && "$DATASET" != .. ]] || die "DATASET must be a safe single path component"
[[ -n "$DATASET_PATH" && -n "$QUERY_PATH" && -n "$ATTRS" && -n "$GT_ROOT" ]] || die "DATASET_PATH, QUERY_PATH, ATTRS, and GT_ROOT are required"
python3 - "$BUILD_DIR" "$RESULT_ROOT" "$DATASET_PATH" "$QUERY_PATH" "$ATTRS" "$GT_ROOT" <<'PY' || die "paths must not contain control characters"
import sys
if any(any(ord(char) < 32 or ord(char) == 127 for char in value) for value in sys.argv[1:]):
    raise SystemExit(1)
PY
require_file "$DATASET_PATH"; require_file "$QUERY_PATH"
if [[ ! -f "$ATTRS" || ! -d "$GT_ROOT" ]]; then die "multi-attribute dynamic baselines require an existing ATTR/MARG/MANN workload; this runner will not synthesize attributes unless explicitly enabled."; fi
if [[ "$ALLOW_SYNTHETIC_ATTRS" != 0 ]]; then die "Phase 5.2 requires existing ATTR/MARG/MANN workload artifacts"; fi
for pair in "N:$N" "ATTR_DIM:$ATTR_DIM" "SEED:$SEED" "QUERY_NUM:$QUERY_NUM" "QUERY_K:$QUERY_K" "SEARCH_EF:$SEARCH_EF" "CANDIDATE_POOL_SIZE:$CANDIDATE_POOL_SIZE" "MIN_CELL_SIZE:$MIN_CELL_SIZE" "DSG_K:$DSG_K" "DSG_EF_CONSTRUCTION:$DSG_EF_CONSTRUCTION" "DSG_EF_MAX:$DSG_EF_MAX" "HNSW_M:$HNSW_M" "HNSW_EF_CONSTRUCTION:$HNSW_EF_CONSTRUCTION" "WINFILTER_MIN_NODE_SIZE:$WINFILTER_MIN_NODE_SIZE" "WINFILTER_M:$WINFILTER_M" "WINFILTER_EF_CONSTRUCTION:$WINFILTER_EF_CONSTRUCTION"; do positive_integer "${pair%%:*}" "${pair#*:}"; done
(( ATTR_DIM >= 2 )) || die "ATTR_DIM must be at least 2"
(( QUERY_K <= N && CANDIDATE_POOL_SIZE <= N && QUERY_K <= CANDIDATE_POOL_SIZE )) || die "QUERY_K, CANDIDATE_POOL_SIZE, and N are inconsistent"
flag ALLOW_SYNTHETIC_ATTRS "$ALLOW_SYNTHETIC_ATTRS"; flag FORCE_REGENERATE_SPLIT "$FORCE_REGENERATE_SPLIT"; flag FORCE_REBUILD "$FORCE_REBUILD"

normalize_grid() {
  python3 - "$INITIAL_RATIOS" "$SEGMENTS_LIST" <<'PY'
from decimal import Decimal, InvalidOperation
import re, sys
try:
    ratios=[]
    for token in sys.argv[1].split():
        value=Decimal(token)
        if not value.is_finite() or not Decimal(0)<value<Decimal(1) or value*100 != (value*100).to_integral_value(): raise ValueError
        text=format(value,'f').rstrip('0').rstrip('.')
        if text in ratios: raise ValueError
        ratios.append(text)
    segments=sys.argv[2].split()
    if not ratios or not segments or any(not re.fullmatch(r'[1-9][0-9]*',x) for x in segments) or len(set(segments)) != len(segments): raise ValueError
except (InvalidOperation, ValueError): raise SystemExit(2)
print(' '.join(ratios)); print(' '.join(segments))
PY
}
GRID_TEXT="$(normalize_grid)" || die "invalid INITIAL_RATIOS or SEGMENTS_LIST"
mapfile -t GRID <<<"$GRID_TEXT"
INITIAL_RATIOS="${GRID[0]}"; SEGMENTS_LIST="${GRID[1]}"; read -r -a RATIOS <<<"$INITIAL_RATIOS"; read -r -a SEGMENTS <<<"$SEGMENTS_LIST"

APP="$BUILD_DIR/apps"; SPLIT_GENERATOR="$APP/generate_dynamic_label_split"; EXACT="$APP/insert_and_query_dynamic_exact_scan"
PREFILTER_BUILD="$APP/build_dynamic_prefilter_indexed"; PREFILTER_QUERY="$APP/insert_and_query_dynamic_prefilter_indexed"
HNSW_BUILD="$APP/build_dynamic_hnsw_baseline"; HNSW_QUERY="$APP/insert_and_query_dynamic_hnsw_postfilter"
PRIMARY_BUILD="$APP/build_dynamic_primary_dsg_baseline"; PRIMARY_QUERY="$APP/insert_and_query_dynamic_primary_dsg"
WINFILTER_BUILD="$APP/build_rebuild_winfilter_style_baseline"; WINFILTER_QUERY="$APP/rebuild_and_query_winfilter_style_baseline"
CELL_BUILD="$APP/build_dynamic_cell_dsg_index"; CELL_QUERY="$APP/insert_and_query_dynamic_cell_dsg_index"
COLLECTOR="$SCRIPT_DIR/collect_dynamic_all_methods_results.py"
for executable in "$SPLIT_GENERATOR" "$EXACT" "$PREFILTER_BUILD" "$PREFILTER_QUERY" "$HNSW_BUILD" "$HNSW_QUERY" "$PRIMARY_BUILD" "$PRIMARY_QUERY" "$WINFILTER_BUILD" "$WINFILTER_QUERY" "$CELL_BUILD" "$CELL_QUERY"; do require_exe "$executable"; done
require_file "$COLLECTOR"
EXECUTABLE_IDENTITIES=
for executable in "$SPLIT_GENERATOR" "$EXACT" "$PREFILTER_BUILD" "$PREFILTER_QUERY" "$HNSW_BUILD" "$HNSW_QUERY" "$PRIMARY_BUILD" "$PRIMARY_QUERY" "$WINFILTER_BUILD" "$WINFILTER_QUERY" "$CELL_BUILD" "$CELL_QUERY"; do
  executable_name="$(basename "$executable")" || die "failed to identify executable"
  executable_path="$(realpath "$executable")" || die "failed to resolve executable"
  executable_sha="$(sha256_file "$executable")" || die "failed to hash executable"
  EXECUTABLE_IDENTITIES+="${executable_name}:${executable_path}:${executable_sha},"
done
EXECUTABLE_IDENTITIES="${EXECUTABLE_IDENTITIES%,}"

RESULT_ROOT_ABS="$(realpath -m -- "$RESULT_ROOT")"
RESULT_DIR="$(realpath -m -- "$RESULT_ROOT_ABS/${DATASET}_N${N}_A${ATTR_DIM}_seed${SEED}")"
[[ "$RESULT_DIR" == "$RESULT_ROOT_ABS/"* ]] || die "RESULT_DIR escapes RESULT_ROOT"
LOG_DIR="$RESULT_DIR/logs"; SPLIT_DIR="$RESULT_DIR/splits"; INDEX_DIR="$RESULT_DIR/indexes"
mkdir -p "$RESULT_DIR"
LOCK_DIR="$RESULT_DIR/.run.lock"
mkdir -- "$LOCK_DIR" 2>/dev/null || die "result directory is locked by another active run; remove a stale .run.lock only after confirming no runner is active"
mkdir -p "$LOG_DIR" "$SPLIT_DIR" "$INDEX_DIR"
RUN_ID="$$.$RANDOM"; ATTEMPT_LOG_DIR="$RESULT_DIR/.logs.staging.$RUN_ID"; mkdir -p "$ATTEMPT_LOG_DIR"
cleanup() { rm -rf -- "$ATTEMPT_LOG_DIR"; rm -f -- "${CONFIG_TMP:-}" "${LONG_TMP:-}" "${WIDE_TMP:-}"; rmdir -- "$LOCK_DIR" 2>/dev/null || true; }
trap cleanup EXIT
trap 'exit 1' HUP INT TERM

ratio_tag() { python3 - "$1" <<'PY'
from decimal import Decimal
import sys
print(f'r{int(Decimal(sys.argv[1])*100):03d}')
PY
}
update_mode() { case "$1" in Dynamic-Exact-Scan) echo membership;; Rebuild-WinFilter-style) echo batch_rebuild;; *) echo incremental;; esac; }
header() {
  local method="$1" segment="$2" ratio="$3" initial_sha="$4" remaining_sha="$5" ef="$SEARCH_EF" pool="$CANDIDATE_POOL_SIZE" cell=na
  [[ "$method" == Dynamic-Exact-Scan ]] && ef=na && pool=na
  [[ "$method" == Dynamic-Cell-DSG ]] && cell="$MIN_CELL_SIZE"
  printf '[runner][config] method=%s segments_per_attr=%s initial_ratio=%s update_mode=%s search_ef=%s candidate_pool_size=%s query_k=%s min_cell_size=%s seed=%s initial_sha256=%s remaining_sha256=%s\n' "$method" "$segment" "$ratio" "$(update_mode "$method")" "$ef" "$pool" "$QUERY_K" "$cell" "$SEED" "$initial_sha" "$remaining_sha"
}
failed_log() { local stage="$1" final="$2"; [[ -f "$stage" ]] || return 0; mkdir -p "$LOG_DIR/failed/$RUN_ID"; mv -- "$stage" "$LOG_DIR/failed/$RUN_ID/$(basename "$final")"; }
stage_log() { local output="$1" final="$2" method="$3" segment="$4" ratio="$5" initial_sha="$6" remaining_sha="$7"; { header "$method" "$segment" "$ratio" "$initial_sha" "$remaining_sha"; cat -- "$output"; } >"$output.with_header"; mv -- "$output.with_header" "$output"; }
publish_log() { local stage="$1" final="$2"; mv -f -- "$stage" "$final"; cp -- "$final" "$ATTEMPT_LOG_DIR/$(basename "$final")"; }
manifest_matches() { local path="$1" expected="$2"; [[ -f "$path" ]] && printf '%s\n' "$expected" | cmp -s - "$path"; }
directory_manifest() {
  local physical="$1" logical="$2"
  [[ -d "$physical" && ! -L "$physical" ]] || return 1
  python3 - "$physical" "$logical" <<'PY'
import hashlib, os, stat, sys
root, logical = sys.argv[1:]
records = []
for current, dirs, files in os.walk(root, topdown=True, followlinks=False):
    for name in dirs:
        path = os.path.join(current, name)
        if not stat.S_ISDIR(os.lstat(path).st_mode):
            raise SystemExit(1)
    for name in files:
        path = os.path.join(current, name)
        if not stat.S_ISREG(os.lstat(path).st_mode):
            raise SystemExit(1)
        rel = os.path.relpath(path, root).replace(os.sep, "/")
        with open(path, "rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        records.append((rel, os.lstat(path).st_size, digest))
if not records:
    raise SystemExit(1)
for rel, size, digest in sorted(records):
    print(f"{logical}/{rel}|{size}|{digest}")
PY
}
artifact_signature() {
  local physical="$1" logical="$2" manifest digest signature
  if [[ -d "$physical" && ! -L "$physical" ]]; then
    manifest="$(directory_manifest "$physical" "$logical")" || return 1
    digest="$(printf '%s\n' "$manifest" | sha256sum | awk '{print $1}')" || return 1
    printf 'directory|%s' "$digest"
  elif [[ -f "$physical" && ! -L "$physical" ]]; then
    signature="$(logical_file_signature "$physical" "$logical")" || return 1
    printf 'file|%s' "$signature"
  else
    return 1
  fi
}
validate_app_sidecar() {
  local app="$1" index="$2" method="$3" app_initial_sha app_remaining_sha
  app_initial_sha="$(sha256_file "$initial")" || return 1
  app_remaining_sha="$(sha256_file "$remaining")" || return 1
  python3 - "$app" "$index" "$method" "$DATASET_PATH" "$ATTRS" "$N" "$ATTR_DIM" "$SEED" "$initial_count" "$remaining_count" "$app_initial_sha" "$app_remaining_sha" "$HNSW_M" "$HNSW_EF_CONSTRUCTION" "$WINFILTER_MIN_NODE_SIZE" "$WINFILTER_M" "$WINFILTER_EF_CONSTRUCTION" <<'PY'
import hashlib, os, pathlib, stat, sys
(app_text, index_text, method, dataset, attrs, n, attr_dim, seed, initial_count,
 remaining_count, initial_sha, remaining_sha, hnsw_m, hnsw_ef, win_min,
 win_m, win_ef) = sys.argv[1:]
app, index = pathlib.Path(app_text), pathlib.Path(index_text)
def sha(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()
def parse():
    result = {}
    lines = app.read_text(encoding="utf-8").splitlines()
    for line in lines:
        if "=" not in line:
            raise ValueError
        key, value = line.split("=", 1)
        if not key or key in result:
            raise ValueError
        result[key] = value
    return result
try:
    actual = parse()
    common = {"format_version": "1", "method": method, "N": n, "seed": seed,
              "initial_count": initial_count, "remaining_count": remaining_count,
              "initial_sha256": initial_sha, "remaining_sha256": remaining_sha}
    if method == "Dynamic-Cell-DSG":
        expected = {"format_version": "1", "method": method}
    elif method == "Dynamic-HNSW-PostFiltering":
        expected = common | {"M": hnsw_m, "ef_construction": hnsw_ef,
                             "index_size_bytes": str(index.stat().st_size),
                             "index_sha256": sha(index)}
    elif method == "Dynamic-Primary-DSG":
        expected = common | {"index_size_bytes": str(index.stat().st_size),
                             "index_sha256": sha(index)}
    elif method == "Dynamic-Prefiltering-Indexed":
        members = sorted(p.name for p in index.iterdir())
        if members != ["entries.bin", "meta.bin"] or any(p.is_symlink() or not p.is_file() for p in index.iterdir()):
            raise ValueError
        expected = common | {"attr_dim": attr_dim, "dataset_sha256": sha(dataset),
            "attr_sha256": sha(attrs),
            "snapshot_size_bytes": str(sum((index / name).stat().st_size for name in members)),
            "meta_sha256": sha(index / "meta.bin"), "entries_sha256": sha(index / "entries.bin")}
    elif method == "Rebuild-WinFilter-style":
        records, total = [], 0
        members = list(index.iterdir())
        if any(path.is_symlink() or not path.is_file() for path in members):
            raise ValueError
        for path in members:
            info = os.lstat(path)
            records.append(f"{path.name}\n{info.st_size}\n{sha(path)}\n")
            total += info.st_size
        if not records:
            raise ValueError
        manifest_sha = hashlib.sha256("".join(sorted(records)).encode()).hexdigest()
        expected = {"format_version": "1", "method": method,
            "dataset_sha256": sha(dataset), "attr_sha256": sha(attrs),
            "initial_sha256": initial_sha, "remaining_sha256": remaining_sha,
            "N": n, "attr_dim": attr_dim, "seed": seed, "min_node_size": win_min,
            "M": win_m, "ef_construction": win_ef, "initial_count": initial_count,
            "remaining_count": remaining_count, "partial_size_bytes": str(total),
            "partial_file_count": str(len(records)), "partial_manifest_sha256": manifest_sha}
    else:
        raise ValueError
    if actual != expected:
        raise ValueError
except (OSError, UnicodeError, ValueError):
    raise SystemExit(1)
PY
}
validate_build_log() {
  local path="$1" index="$2" app="$3" method="$4" segment="$5" ratio="$6" initial_sha="$7" remaining_sha="$8" expected_header
  [[ -f "$path" && ! -L "$path" ]] || return 1
  expected_header="$(header "$method" "$segment" "$ratio" "$initial_sha" "$remaining_sha")" || return 1
  python3 - "$path" "$index" "$app" "$expected_header" "$method" "$N" "$ATTR_DIM" "$segment" "$initial_count" "$remaining_count" "$MIN_CELL_SIZE" "$DSG_K" "$DSG_EF_CONSTRUCTION" "$DSG_EF_MAX" "$DSG_ALPHA" "$SEED" <<'PY'
from decimal import Decimal, InvalidOperation
import os, pathlib, re, struct, sys
(path_text, index_text, app_text, expected_header, method, n_text, attr_dim_text,
 segment_text, initial_text, remaining_text, min_cell_text, dsg_k_text,
 dsg_ef_text, dsg_ef_max_text, alpha_text, seed_text) = sys.argv[1:]
path, index, app = pathlib.Path(path_text), pathlib.Path(index_text), pathlib.Path(app_text)
specs = {
  "Dynamic-Prefiltering-Indexed": ("[DynamicPrefilterIndexed][Build]", ("BuildTimeMs", "PartialIndexSizeBytes", "InitialSize", "RemainingSize")),
  "Dynamic-HNSW-PostFiltering": ("[DynamicHNSW][Build]", ("BuildTimeMs", "PartialIndexSizeBytes", "InitialSize", "RemainingSize", "Capacity")),
  "Dynamic-Primary-DSG": ("[DynamicPrimaryDSG][Build]", ("BuildTimeMs", "PartialIndexSizeBytes", "InitialSize", "RemainingSize")),
  "Rebuild-WinFilter-style": ("[RebuildWinFilterStyle][Build]", ("InitialBuildTimeMs", "PartialIndexSizeBytes", "InitialSize", "RemainingSize")),
  "Dynamic-Cell-DSG": ("[DynamicCellDSG][Build]", ("BuildTimeMs", "IndexSizeBytes", "InitialSize", "RemainingSize", "TotalCells", "NonEmptyCells", "DsgCells", "BruteCells", "AvgCellSize", "MinCellSize", "MaxCellSize")),
}
def integer(text, *, positive=False):
    if len(text) > 20 or re.fullmatch(r"0|[1-9][0-9]*", text) is None:
        raise ValueError
    value = int(text)
    if value > 2**64 - 1 or (positive and value == 0):
        raise ValueError
    return value
def decimal(text, *, positive=False):
    if len(text) > 64 or re.fullmatch(r"(?:0|[1-9][0-9]*)(?:\.[0-9]+)?", text) is None:
        raise ValueError
    try:
        value = Decimal(text)
    except InvalidOperation:
        raise ValueError
    if not value.is_finite() or (positive and value <= 0):
        raise ValueError
    return value
def app_values():
    result = {}
    for line in app.read_text(encoding="utf-8").splitlines():
        if "=" not in line:
            raise ValueError
        key, value = line.split("=", 1)
        if not key or key in result:
            raise ValueError
        result[key] = value
    return result
def artifact_size():
    if index.is_file() and not index.is_symlink():
        return index.stat().st_size
    total, count = 0, 0
    for current, dirs, files in os.walk(index, topdown=True, followlinks=False):
        if any(pathlib.Path(current, name).is_symlink() for name in dirs):
            raise ValueError
        for name in files:
            member = pathlib.Path(current, name)
            if member.is_symlink() or not member.is_file():
                raise ValueError
            total += member.stat().st_size
            count += 1
    if count == 0:
        raise ValueError
    return total
def cell_metadata():
    data = (index / "meta.bin").read_bytes()
    prefix = "<IIQQIIIQQIIIfIQ"
    prefix_size = struct.calcsize(prefix)
    if len(data) < prefix_size:
        raise ValueError
    (magic, version, point_count, indexed_count, vector_dim, attr_dim, segments,
     total_cells, min_cell, dsg_k, ef_construction, ef_max, alpha, seed,
     fingerprint) = struct.unpack_from(prefix, data)
    if magic != 0x43445347 or version != 2:
        raise ValueError
    offset = prefix_size + (attr_dim - 1) * (8 + segments * 9)
    if offset + 8 > len(data):
        raise ValueError
    cell_count = struct.unpack_from("<Q", data, offset)[0]
    offset += 8
    records = []
    for _ in range(cell_count):
        if offset + 25 > len(data):
            raise ValueError
        cell_id, label_offset, label_count, backend = struct.unpack_from("<QQQB", data, offset)
        offset += 25
        records.append((cell_id, label_offset, label_count, backend))
    if offset != len(data):
        raise ValueError
    return {"point_count": point_count, "indexed_count": indexed_count,
            "attr_dim": attr_dim, "segments": segments, "total_cells": total_cells,
            "min_cell": min_cell, "dsg_k": dsg_k, "ef_construction": ef_construction,
            "ef_max": ef_max, "alpha": alpha, "seed": seed, "records": records}
try:
    lines = path.read_text(encoding="utf-8").splitlines()
    if len(lines) != 2 or lines[0] != expected_header:
        raise ValueError
    prefix, names = specs[method]
    if not lines[1].startswith(prefix + " "):
        raise ValueError
    tokens = lines[1][len(prefix)+1:].split()
    if len(tokens) != len(names):
        raise ValueError
    values = {}
    for token, name in zip(tokens, names):
        if token.count("=") != 1:
            raise ValueError
        key, value = token.split("=", 1)
        if key != name or not value or key in values:
            raise ValueError
        values[key] = value
    time_name = "InitialBuildTimeMs" if method == "Rebuild-WinFilter-style" else "BuildTimeMs"
    decimal(values[time_name], positive=True)
    size_name = "IndexSizeBytes" if method == "Dynamic-Cell-DSG" else "PartialIndexSizeBytes"
    logged_size = integer(values[size_name], positive=True)
    actual_size = artifact_size()
    if logged_size != actual_size:
        raise ValueError
    sidecar = app_values()
    declared_size_name = {
        "Dynamic-Prefiltering-Indexed": "snapshot_size_bytes",
        "Dynamic-HNSW-PostFiltering": "index_size_bytes",
        "Dynamic-Primary-DSG": "index_size_bytes",
        "Rebuild-WinFilter-style": "partial_size_bytes",
    }.get(method)
    if declared_size_name is not None and integer(sidecar[declared_size_name], positive=True) != logged_size:
        raise ValueError
    initial, remaining, n = integer(values["InitialSize"]), integer(values["RemainingSize"]), integer(n_text, positive=True)
    if initial != integer(initial_text) or remaining != integer(remaining_text) or initial + remaining != n:
        raise ValueError
    if method == "Dynamic-HNSW-PostFiltering" and integer(values["Capacity"], positive=True) != n:
        raise ValueError
    if method == "Dynamic-Cell-DSG":
        total = integer(values["TotalCells"], positive=True)
        nonempty, dsg, brute = (integer(values[name]) for name in ("NonEmptyCells", "DsgCells", "BruteCells"))
        average = decimal(values["AvgCellSize"])
        minimum, maximum = integer(values["MinCellSize"]), integer(values["MaxCellSize"])
        attr_dim, segment = integer(attr_dim_text, positive=True), integer(segment_text, positive=True)
        if total != segment ** (attr_dim - 1) or nonempty > total or dsg + brute != nonempty:
            raise ValueError
        if nonempty:
            expected_average = Decimal(initial) / Decimal(nonempty)
            tolerance = max(Decimal("1e-9"), Decimal("1e-6") * abs(expected_average))
            if (minimum <= 0 or maximum <= 0 or minimum > maximum or
                    not Decimal(minimum) <= average <= Decimal(maximum) or
                    abs(average - expected_average) > tolerance or
                    initial < nonempty * minimum or initial > nonempty * maximum):
                raise ValueError
        elif initial or minimum or maximum or average:
            raise ValueError
        metadata = cell_metadata()
        records = metadata["records"]
        counts = [record[2] for record in records]
        metadata_dsg = sum(record[3] == 1 for record in records)
        metadata_brute = sum(record[3] == 2 for record in records)
        expected_offset = 0
        for cell_id, label_offset, label_count, backend in records:
            if (cell_id >= total or label_offset != expected_offset or
                    (backend == 1) != (label_count >= integer(min_cell_text, positive=True))):
                raise ValueError
            expected_offset += label_count
        expected_alpha = struct.unpack("<f", struct.pack("<f", float(alpha_text)))[0]
        if (metadata["point_count"] != n or metadata["indexed_count"] != initial or
                metadata["attr_dim"] != attr_dim or metadata["segments"] != segment or
                metadata["total_cells"] != total or metadata["min_cell"] != integer(min_cell_text, positive=True) or
                metadata["dsg_k"] != integer(dsg_k_text, positive=True) or
                metadata["ef_construction"] != integer(dsg_ef_text, positive=True) or
                metadata["ef_max"] != integer(dsg_ef_max_text, positive=True) or metadata["alpha"] != expected_alpha or
                metadata["seed"] != integer(seed_text) or len(records) != nonempty or
                metadata_dsg != dsg or metadata_brute != brute or
                expected_offset != initial or len({record[0] for record in records}) != len(records) or
                min(counts) != minimum or max(counts) != maximum):
            raise ValueError
        if any(backend not in (1, 2) for _, _, _, backend in records):
            raise ValueError
except (KeyError, OSError, UnicodeError, ValueError):
    raise SystemExit(1)
PY
}
validate_staged_group() {
  local index="$1" app="$2" log="$3" method="$4" segment="$5" ratio="$6" initial_sha="$7" remaining_sha="$8"
  [[ -e "$index" && ! -L "$index" && -f "$app" && ! -L "$app" && -s "$app" ]] || return 1
  if [[ -d "$index" ]]; then directory_manifest "$index" "$index" >/dev/null || return 1; else [[ -f "$index" && ! -L "$index" && -s "$index" ]] || return 1; fi
  validate_app_sidecar "$app" "$index" "$method" || return 1
  validate_build_log "$log" "$index" "$app" "$method" "$segment" "$ratio" "$initial_sha" "$remaining_sha"
}
partial_manifest() {
  local kind="$1" method="$2" index_physical="$3" index_logical="$4" app_physical="$5" app_logical="$6" log_physical="$7" log_logical="$8" initial="$9" remaining="${10}" params="${11}" artifact data_sig attrs_sig initial_sig remaining_sig app_sig log_sig
  artifact="$(artifact_signature "$index_physical" "$index_logical")" || return 1
  data_sig="$(file_signature "$DATASET_PATH")" || return 1
  attrs_sig="$(file_signature "$ATTRS")" || return 1
  initial_sig="$(file_signature "$initial")" || return 1
  remaining_sig="$(file_signature "$remaining")" || return 1
  app_sig="$(logical_file_signature "$app_physical" "$app_logical")" || return 1
  log_sig="$(logical_file_signature "$log_physical" "$log_logical")" || return 1
  printf 'format_version=2\nkind=%s\nmethod=%s\ndata=%s\nattrs=%s\ninitial=%s\nremaining=%s\ninitial_ratio=%s\ninitial_count=%s\nremaining_count=%s\nn=%s\nattr_dim=%s\nseed=%s\n%s\napp_sidecar=%s\nartifact=%s\nbuild_log=%s\n' \
    "$kind" "$method" "$data_sig" "$attrs_sig" "$initial_sig" "$remaining_sig" "$ratio" "$initial_count" "$remaining_count" "$N" "$ATTR_DIM" "$SEED" "$params" "$app_sig" "$artifact" "$log_sig"
}
publish_partial_group() {
  local stage_index="$1" final_index="$2" stage_app="$3" final_app="$4" stage_log="$5" final_log="$6" manifest="$7" final_runner="$8"
  local stage_runner="${final_runner}.stage.$RUN_ID"; printf '%s\n' "$manifest" >"$stage_runner"
  publish_group "$stage_index" "$final_index" "$stage_app" "$final_app" "$stage_log" "$final_log" "$stage_runner" "$final_runner" || return 1
  cp -- "$final_log" "$ATTEMPT_LOG_DIR/$(basename "$final_log")"
}
publish_group() {
  # Arguments are (staged final) pairs.  A member is never removed unless this
  # invocation installed it; an untouched existing final is therefore safe if
  # backing up another member fails.
  local -a stages=() finals=() backups=() states=(); local i=1 status=0 restore_status=0
  (( $# > 0 && $# % 2 == 0 )) || return 2
  while (( i <= $# )); do stages+=("${!i}"); ((i++)); finals+=("${!i}"); ((i++)); done
  for i in "${!finals[@]}"; do states[$i]=untouched; backups[$i]="${finals[$i]}.backup.$RUN_ID"; done
  for i in "${!finals[@]}"; do
    if [[ -e "${finals[$i]}" ]]; then
      if mv -- "${finals[$i]}" "${backups[$i]}"; then states[$i]=backed_up; else status=1; break; fi
    fi
  done
  if (( status == 0 )); then
    for i in "${!finals[@]}"; do
      if mv -- "${stages[$i]}" "${finals[$i]}"; then states[$i]=newly_installed; else status=1; break; fi
    done
  fi
  if (( status == 0 )); then
    for i in "${!finals[@]}"; do [[ "${states[$i]}" == newly_installed || "${states[$i]}" == backed_up ]] && rm -rf -- "${backups[$i]}"; done
    return 0
  fi
  for i in "${!finals[@]}"; do
    if [[ "${states[$i]}" == newly_installed ]]; then rm -rf -- "${finals[$i]}"; fi
  done
  for i in "${!finals[@]}"; do
    if [[ "${states[$i]}" == backed_up && -e "${backups[$i]}" ]]; then
      if ! mv -- "${backups[$i]}" "${finals[$i]}"; then restore_status=1; fi
    fi
  done
  for i in "${!stages[@]}"; do rm -rf -- "${stages[$i]}"; done
  (( restore_status == 0 )) || echo "dynamic all-methods runner error: publication rollback retained backup artifact" >&2
  return 1
}
rewrite_split_sidecar_paths() {
  # Generation targets staged files so the split can be published as a unit.
  # Bind the verified manifest to the final paths before that publication.
  python3 - "$1" "$2" "$3" "$4" "$5" <<'PY'
import os
import pathlib
import sys

sidecar, staged_initial, final_initial, staged_remaining, final_remaining = sys.argv[1:]
expected = {
    "initial_path": (os.path.realpath(staged_initial), os.path.realpath(final_initial)),
    "remaining_path": (os.path.realpath(staged_remaining), os.path.realpath(final_remaining)),
}
path = pathlib.Path(sidecar)
found = {key: 0 for key in expected}
rewritten = []
for line in path.read_text(encoding="utf-8").splitlines():
    key, separator, value = line.partition("=")
    if key not in expected:
        rewritten.append(line)
        continue
    if not separator or value != expected[key][0]:
        raise SystemExit(f"invalid staged split sidecar {key}")
    found[key] += 1
    rewritten.append(f"{key}={expected[key][1]}")
if any(count != 1 for count in found.values()):
    raise SystemExit("invalid staged split sidecar path fields")
temporary = path.with_name(path.name + ".paths")
temporary.write_text("\n".join(rewritten) + "\n", encoding="utf-8")
os.replace(temporary, path)
PY
}
validate_or_build_partial() {
  local kind="$1" method="$2" key="$3" builder="$4" initial="$5" remaining="$6" split_sidecar="$7" initial_sha="$8" remaining_sha="$9"; shift 9
  local final_index="$INDEX_DIR/${key}.index" final_app="$INDEX_DIR/${key}.app.config" final_log="$LOG_DIR/${key}_build.log" final_runner="$INDEX_DIR/${key}.runner.config" params="$1"; shift
  local expected
  if [[ "$FORCE_REBUILD" == 0 && ( -e "$final_index" || -e "$final_app" || -e "$final_log" || -e "$final_runner" ) ]]; then
    [[ -d "$final_index" && ! -L "$final_index" && -f "$final_app" && ! -L "$final_app" && -f "$final_log" && ! -L "$final_log" && -f "$final_runner" && ! -L "$final_runner" ]] || die "$method partial artifact is incomplete; set FORCE_REBUILD=1"
    validate_app_sidecar "$final_app" "$final_index" "$method" || die "$method app sidecar is malformed; set FORCE_REBUILD=1"
    if ! expected="$(partial_manifest "$kind" "$method" "$final_index" "$final_index" "$final_app" "$final_app" "$final_log" "$final_log" "$initial" "$remaining" "$params")"; then die "$method artifact topology is unsafe; set FORCE_REBUILD=1"; fi
    manifest_matches "$final_runner" "$expected" || die "$method partial artifact sidecar mismatch; set FORCE_REBUILD=1"
    validate_build_log "$final_log" "$final_index" "$final_app" "$method" na "$ratio" "$initial_sha" "$remaining_sha" || die "$method build log is malformed; set FORCE_REBUILD=1"
    cp -- "$final_log" "$ATTEMPT_LOG_DIR/$(basename "$final_log")"; return
  fi
  local stage_index="${final_index}.staging.$RUN_ID" stage_app="${final_app}.staging.$RUN_ID" raw="${final_log}.staging.$RUN_ID"
  rm -rf -- "$stage_index"; rm -f -- "$stage_app" "$raw"
  if ! "$builder" -dataset "$DATASET" -N "$N" -dataset_path "$DATASET_PATH" -attrs_path "$ATTRS" -attr_dim "$ATTR_DIM" -initial_labels_path "$initial" -remaining_labels_path "$remaining" -split_sidecar_path "$split_sidecar" -index_dir "$stage_index" -sidecar_path "$stage_app" "$@" -seed "$SEED" >"$raw"; then failed_log "$raw" "$final_log"; rm -rf -- "$stage_index"; rm -f -- "$stage_app"; die "$method build failed"; fi
  [[ -d "$stage_index" && ! -L "$stage_index" && -f "$stage_app" && ! -L "$stage_app" ]] || { failed_log "$raw" "$final_log"; rm -rf -- "$stage_index"; rm -f -- "$stage_app"; die "$method builder produced incomplete artifact"; }
  stage_log "$raw" "$final_log" "$method" na "$ratio" "$initial_sha" "$remaining_sha"
  validate_staged_group "$stage_index" "$stage_app" "$raw" "$method" na "$ratio" "$initial_sha" "$remaining_sha" || { failed_log "$raw" "$final_log"; rm -rf -- "$stage_index"; rm -f -- "$stage_app"; die "$method builder produced malformed artifact or build log"; }
  if ! expected="$(partial_manifest "$kind" "$method" "$stage_index" "$final_index" "$stage_app" "$final_app" "$raw" "$final_log" "$initial" "$remaining" "$params")"; then failed_log "$raw" "$final_log"; rm -rf -- "$stage_index"; rm -f -- "$stage_app"; die "$method staged artifact topology is unsafe"; fi
  publish_partial_group "$stage_index" "$final_index" "$stage_app" "$final_app" "$raw" "$final_log" "$expected" "$final_runner" || die "failed to publish $method partial artifact group"
}
publish_result_triplet() {
  publish_group "$CONFIG_TMP" "$RESULT_DIR/run_config.txt" "$LONG_TMP" "$RESULT_DIR/dynamic_all_methods.csv" "$WIDE_TMP" "$RESULT_DIR/dynamic_all_methods_summary.csv"
}
validate_or_build_cell() {
  local key="$1" segment="$2" initial="$3" remaining="$4" initial_sha="$5" remaining_sha="$6"
  local final_index="$INDEX_DIR/${key}" final_app="$INDEX_DIR/${key}.app.config" final_log="$LOG_DIR/${key}_build.log" final_runner="$INDEX_DIR/${key}.runner.config"
  local params expected stage_index stage_app raw
  params=$(printf 'segments_per_attr=%s\nk=%s\nef_construction=%s\nef_max=%s\nalpha=%s\nmin_cell_size=%s' "$segment" "$DSG_K" "$DSG_EF_CONSTRUCTION" "$DSG_EF_MAX" "$DSG_ALPHA" "$MIN_CELL_SIZE")
  if [[ "$FORCE_REBUILD" == 0 && ( -e "$final_index" || -e "$final_app" || -e "$final_log" || -e "$final_runner" ) ]]; then
    [[ -d "$final_index" && ! -L "$final_index" && -f "$final_app" && ! -L "$final_app" && -f "$final_log" && ! -L "$final_log" && -f "$final_runner" && ! -L "$final_runner" ]] || die "Dynamic-Cell-DSG partial artifact is incomplete; set FORCE_REBUILD=1"
    validate_app_sidecar "$final_app" "$final_index" Dynamic-Cell-DSG || die "Dynamic-Cell-DSG app sidecar is malformed; set FORCE_REBUILD=1"
    if ! expected="$(partial_manifest cell_dsg_partial Dynamic-Cell-DSG "$final_index" "$final_index" "$final_app" "$final_app" "$final_log" "$final_log" "$initial" "$remaining" "$params")"; then die "Dynamic-Cell-DSG artifact topology is unsafe; set FORCE_REBUILD=1"; fi
    manifest_matches "$final_runner" "$expected" || die "Dynamic-Cell-DSG partial artifact sidecar mismatch; set FORCE_REBUILD=1"
    validate_build_log "$final_log" "$final_index" "$final_app" Dynamic-Cell-DSG "$segment" "$ratio" "$initial_sha" "$remaining_sha" || die "Dynamic-Cell-DSG build log is malformed; set FORCE_REBUILD=1"
    cp -- "$final_log" "$ATTEMPT_LOG_DIR/$(basename "$final_log")"; return 0
  fi
  stage_index="${final_index}.staging.$RUN_ID"; stage_app="${final_app}.staging.$RUN_ID"; raw="${final_log}.staging.$RUN_ID"; rm -rf -- "$stage_index"; rm -f -- "$stage_app" "$raw"
  if ! "$CELL_BUILD" -dataset "$DATASET" -N "$N" -dataset_path "$DATASET_PATH" -attrs_path "$ATTRS" -attr_dim "$ATTR_DIM" -segments_per_attr "$segment" -index_dir "$stage_index" -initial_labels_path "$initial" -remaining_labels_path "$remaining" -k "$DSG_K" -ef_construction "$DSG_EF_CONSTRUCTION" -ef_max "$DSG_EF_MAX" -alpha "$DSG_ALPHA" -min_cell_size "$MIN_CELL_SIZE" -seed "$SEED" >"$raw"; then failed_log "$raw" "$final_log"; rm -rf -- "$stage_index"; die "Cell-DSG build failed"; fi
  [[ -d "$stage_index" && ! -L "$stage_index" ]] || { failed_log "$raw" "$final_log"; die "Cell-DSG builder produced incomplete artifact"; }
  printf 'format_version=1\nmethod=Dynamic-Cell-DSG\n' >"$stage_app"
  stage_log "$raw" "$final_log" Dynamic-Cell-DSG "$segment" "$ratio" "$initial_sha" "$remaining_sha"; validate_staged_group "$stage_index" "$stage_app" "$raw" Dynamic-Cell-DSG "$segment" "$ratio" "$initial_sha" "$remaining_sha" || { failed_log "$raw" "$final_log"; rm -rf -- "$stage_index"; rm -f -- "$stage_app"; die "Cell-DSG builder produced malformed artifact or build log"; }
  if ! expected="$(partial_manifest cell_dsg_partial Dynamic-Cell-DSG "$stage_index" "$final_index" "$stage_app" "$final_app" "$raw" "$final_log" "$initial" "$remaining" "$params")"; then failed_log "$raw" "$final_log"; rm -rf -- "$stage_index"; rm -f -- "$stage_app"; die "Cell-DSG staged artifact topology is unsafe"; fi
  publish_partial_group "$stage_index" "$final_index" "$stage_app" "$final_app" "$raw" "$final_log" "$expected" "$final_runner" || die "failed to publish Cell-DSG partial artifact group"
}
run_query() {
  local method="$1" key="$2" initial="$3" remaining="$4" split_sidecar="$5" initial_sha="$6" remaining_sha="$7" executable="$8"; shift 8
  local final raw
  final="$LOG_DIR/${key}_insert_query.log"; raw="${final}.staging.$RUN_ID"
  if ! "$executable" "$@" >"$raw"; then failed_log "$raw" "$final"; die "$method insert/query failed"; fi
  stage_log "$raw" "$final" "$method" na "$ratio" "$initial_sha" "$remaining_sha"; publish_log "$raw" "$final"
}

CONFIG_ENTRIES=(); CONFIG_EXTRA=()
for ratio in "${RATIOS[@]}"; do
  tag="$(ratio_tag "$ratio")"; initial="$SPLIT_DIR/${tag}_initial_labels.bin"; remaining="$SPLIT_DIR/${tag}_remaining_labels.bin"; split_sidecar="$SPLIT_DIR/${tag}.phase51.config"
  if [[ "$FORCE_REGENERATE_SPLIT" == 1 || ( ! -e "$initial" && ! -e "$remaining" && ! -e "$split_sidecar" ) ]]; then
    initial_stage="${initial}.staging.$RUN_ID"; remaining_stage="${remaining}.staging.$RUN_ID"; sidecar_stage="${split_sidecar}.staging.$RUN_ID"
    rm -f -- "$initial_stage" "$remaining_stage" "$sidecar_stage"
    if ! "$SPLIT_GENERATOR" -N "$N" -seed "$SEED" -initial_ratio "$ratio" -initial_labels_path "$initial_stage" -remaining_labels_path "$remaining_stage" -sidecar_path "$sidecar_stage" >/dev/null; then rm -f -- "$initial_stage" "$remaining_stage" "$sidecar_stage"; die "canonical split generation failed for $tag"; fi
    [[ -f "$initial_stage" && ! -L "$initial_stage" && -f "$remaining_stage" && ! -L "$remaining_stage" && -f "$sidecar_stage" && ! -L "$sidecar_stage" ]] || { rm -f -- "$initial_stage" "$remaining_stage" "$sidecar_stage"; die "canonical split generator produced unsafe artifacts for $tag"; }
    if ! "$SPLIT_GENERATOR" --verify -N "$N" -seed "$SEED" -initial_labels_path "$initial_stage" -remaining_labels_path "$remaining_stage" -sidecar_path "$sidecar_stage" >/dev/null; then rm -f -- "$initial_stage" "$remaining_stage" "$sidecar_stage"; die "generated canonical split validation failed for $tag"; fi
    rewrite_split_sidecar_paths "$sidecar_stage" "$initial_stage" "$initial" "$remaining_stage" "$remaining" || { rm -f -- "$initial_stage" "$remaining_stage" "$sidecar_stage"; die "generated canonical split sidecar could not be rebound to final paths for $tag"; }
    publish_group "$initial_stage" "$initial" "$remaining_stage" "$remaining" "$sidecar_stage" "$split_sidecar" || die "failed to publish canonical split triplet for $tag"
    "$SPLIT_GENERATOR" --verify -N "$N" -seed "$SEED" -initial_labels_path "$initial" -remaining_labels_path "$remaining" -sidecar_path "$split_sidecar" >/dev/null || die "published canonical split validation failed for $tag"
  elif [[ -f "$initial" && ! -L "$initial" && -f "$remaining" && ! -L "$remaining" && -f "$split_sidecar" && ! -L "$split_sidecar" ]]; then "$SPLIT_GENERATOR" --verify -N "$N" -seed "$SEED" -initial_labels_path "$initial" -remaining_labels_path "$remaining" -sidecar_path "$split_sidecar" >/dev/null
  else die "incomplete canonical split artifact for $tag"; fi
  initial_sha="$(sha256_file "$initial")"; remaining_sha="$(sha256_file "$remaining")"
  counts="$(python3 - "$N" "$ratio" <<'PY'
import sys
n = int(sys.argv[1]); initial = int(float(sys.argv[2]) * n)
print(initial, n - initial)
PY
)" || die "failed to calculate split counts for $tag"
  read -r initial_count remaining_count <<<"$counts"
  initial_path="$(realpath "$initial")" || die "failed to resolve canonical split"
  remaining_path="$(realpath "$remaining")" || die "failed to resolve canonical split"
  initial_size="$(stat -c %s -- "$initial")" || die "failed to stat canonical split"
  remaining_size="$(stat -c %s -- "$remaining")" || die "failed to stat canonical split"
  CONFIG_EXTRA+=("split_${tag}_ratio=$ratio" "split_${tag}_initial_path=$initial_path" "split_${tag}_remaining_path=$remaining_path" "split_${tag}_initial_sha256=$initial_sha" "split_${tag}_remaining_sha256=$remaining_sha" "split_${tag}_initial_count=$initial_count" "split_${tag}_remaining_count=$remaining_count" "split_${tag}_initial_size_bytes=$initial_size" "split_${tag}_remaining_size_bytes=$remaining_size")

  key="exact_$tag"; raw="$LOG_DIR/${key}.staging.$RUN_ID"
  if ! "$EXACT" -dataset "$DATASET" -N "$N" -dataset_path "$DATASET_PATH" -query_path "$QUERY_PATH" -attrs_path "$ATTRS" -attr_dim "$ATTR_DIM" -initial_labels_path "$initial" -remaining_labels_path "$remaining" -groundtruth_root "$GT_ROOT" -query_num "$QUERY_NUM" -query_k "$QUERY_K" >"$raw"; then failed_log "$raw" "$LOG_DIR/${key}_insert_query.log"; die "Exact Scan failed"; fi
  build="$LOG_DIR/${key}_build.log.staging.$RUN_ID"; query="$LOG_DIR/${key}_insert_query.log.staging.$RUN_ID"; { header Dynamic-Exact-Scan na "$ratio" "$initial_sha" "$remaining_sha"; head -n 1 "$raw"; } >"$build"; { header Dynamic-Exact-Scan na "$ratio" "$initial_sha" "$remaining_sha"; tail -n +2 "$raw"; } >"$query"; rm -f -- "$raw"; publish_log "$build" "$LOG_DIR/${key}_build.log"; publish_log "$query" "$LOG_DIR/${key}_insert_query.log"; CONFIG_ENTRIES+=("Dynamic-Exact-Scan|na|$ratio|$key")

  key="prefilter_$tag"; validate_or_build_partial dynamic_prefilter Dynamic-Prefiltering-Indexed "$key" "$PREFILTER_BUILD" "$initial" "$remaining" "$split_sidecar" "$initial_sha" "$remaining_sha" ""
  run_query Dynamic-Prefiltering-Indexed "$key" "$initial" "$remaining" "$split_sidecar" "$initial_sha" "$remaining_sha" "$PREFILTER_QUERY" -dataset "$DATASET" -N "$N" -dataset_path "$DATASET_PATH" -query_path "$QUERY_PATH" -attrs_path "$ATTRS" -attr_dim "$ATTR_DIM" -initial_labels_path "$initial" -remaining_labels_path "$remaining" -split_sidecar_path "$split_sidecar" -index_dir "$INDEX_DIR/${key}.index" -sidecar_path "$INDEX_DIR/${key}.app.config" -groundtruth_root "$GT_ROOT" -query_num "$QUERY_NUM" -query_k "$QUERY_K" -seed "$SEED"; CONFIG_ENTRIES+=("Dynamic-Prefiltering-Indexed|na|$ratio|$key")

  # Existing Phase 5.1 graph baselines retain their artifact format; their
  # update/query logs are nevertheless always freshly produced.
  for simple in hnsw primary; do
    if [[ "$simple" == hnsw ]]; then method=Dynamic-HNSW-PostFiltering; builder="$HNSW_BUILD"; queryexe="$HNSW_QUERY"; index="$INDEX_DIR/hnsw_$tag.index"; side="$INDEX_DIR/hnsw_$tag.phase51.config"; bargs=(-M "$HNSW_M" -ef_construction "$HNSW_EF_CONSTRUCTION"); else method=Dynamic-Primary-DSG; builder="$PRIMARY_BUILD"; queryexe="$PRIMARY_QUERY"; index="$INDEX_DIR/primary_$tag.index"; side="$INDEX_DIR/primary_$tag.phase51.config"; bargs=(-k "$DSG_K" -ef_construction "$DSG_EF_CONSTRUCTION" -ef_max "$DSG_EF_MAX" -alpha "$DSG_ALPHA"); fi
    key="${simple}_$tag"; blog="$LOG_DIR/${key}_build.log"; runner_side="$INDEX_DIR/${key}.runner.config"
    if [[ "$simple" == hnsw ]]; then simple_params=$(printf 'M=%s\nef_construction=%s' "$HNSW_M" "$HNSW_EF_CONSTRUCTION"); else simple_params=$(printf 'k=%s\nef_construction=%s\nef_max=%s\nalpha=%s' "$DSG_K" "$DSG_EF_CONSTRUCTION" "$DSG_EF_MAX" "$DSG_ALPHA"); fi
    if [[ "$FORCE_REBUILD" == 0 && ( -e "$index" || -e "$side" || -e "$blog" || -e "$runner_side" ) ]]; then
      [[ -f "$index" && ! -L "$index" && -f "$side" && ! -L "$side" && -f "$blog" && ! -L "$blog" && -f "$runner_side" && ! -L "$runner_side" ]] || die "$method partial artifact is incomplete; set FORCE_REBUILD=1"
      validate_app_sidecar "$side" "$index" "$method" || die "$method app sidecar is malformed; set FORCE_REBUILD=1"
      if ! expected="$(partial_manifest "${simple}_partial" "$method" "$index" "$index" "$side" "$side" "$blog" "$blog" "$initial" "$remaining" "$simple_params")"; then die "$method artifact topology is unsafe; set FORCE_REBUILD=1"; fi
      manifest_matches "$runner_side" "$expected" || die "$method partial artifact sidecar mismatch; set FORCE_REBUILD=1"
      validate_build_log "$blog" "$index" "$side" "$method" na "$ratio" "$initial_sha" "$remaining_sha" || die "$method build log is malformed; set FORCE_REBUILD=1"
      cp -- "$blog" "$ATTEMPT_LOG_DIR/$(basename "$blog")"
    else
      stage_index="${index}.staging.$RUN_ID"; stage_side="${side}.staging.$RUN_ID"; raw="${blog}.staging.$RUN_ID"; rm -f -- "$stage_index" "$stage_side" "$raw"
      if [[ "$simple" == hnsw ]]; then
        if ! "$builder" -N "$N" -dataset_path "$DATASET_PATH" -initial_labels_path "$initial" -remaining_labels_path "$remaining" -split_sidecar_path "$split_sidecar" -index_path "$stage_index" -sidecar_path "$stage_side" "${bargs[@]}" -seed "$SEED" >"$raw"; then failed_log "$raw" "$blog"; rm -f -- "$stage_index" "$stage_side"; die "$method build failed"; fi
      elif ! "$builder" -dataset "$DATASET" -N "$N" -dataset_path "$DATASET_PATH" -attrs_path "$ATTRS" -attr_dim "$ATTR_DIM" -initial_labels_path "$initial" -remaining_labels_path "$remaining" -split_sidecar_path "$split_sidecar" -index_path "$stage_index" -sidecar_path "$stage_side" "${bargs[@]}" -seed "$SEED" >"$raw"; then
        failed_log "$raw" "$blog"; rm -f -- "$stage_index" "$stage_side"; die "$method build failed"
      fi
      [[ -f "$stage_index" && ! -L "$stage_index" && -f "$stage_side" && ! -L "$stage_side" ]] || { failed_log "$raw" "$blog"; rm -f -- "$stage_index" "$stage_side"; die "$method builder produced incomplete artifact"; }
      stage_log "$raw" "$blog" "$method" na "$ratio" "$initial_sha" "$remaining_sha"; validate_staged_group "$stage_index" "$stage_side" "$raw" "$method" na "$ratio" "$initial_sha" "$remaining_sha" || { failed_log "$raw" "$blog"; rm -f -- "$stage_index" "$stage_side"; die "$method builder produced malformed artifact or build log"; }
      if ! expected="$(partial_manifest "${simple}_partial" "$method" "$stage_index" "$index" "$stage_side" "$side" "$raw" "$blog" "$initial" "$remaining" "$simple_params")"; then failed_log "$raw" "$blog"; rm -f -- "$stage_index" "$stage_side"; die "$method staged artifact topology is unsafe"; fi
      publish_partial_group "$stage_index" "$index" "$stage_side" "$side" "$raw" "$blog" "$expected" "$runner_side" || die "failed to publish $method partial artifact group"
    fi
    run_query "$method" "$key" "$initial" "$remaining" "$split_sidecar" "$initial_sha" "$remaining_sha" "$queryexe" -dataset "$DATASET" -N "$N" -dataset_path "$DATASET_PATH" -query_path "$QUERY_PATH" -attrs_path "$ATTRS" -attr_dim "$ATTR_DIM" -initial_labels_path "$initial" -remaining_labels_path "$remaining" -split_sidecar_path "$split_sidecar" -index_path "$index" -sidecar_path "$side" -groundtruth_root "$GT_ROOT" -query_num "$QUERY_NUM" -query_k "$QUERY_K" -search_ef "$SEARCH_EF" -candidate_pool_size "$CANDIDATE_POOL_SIZE" -seed "$SEED"; CONFIG_ENTRIES+=("$method|na|$ratio|$key")
  done

  key="winfilter_$tag"; winfilter_params=$(printf 'min_node_size=%s\nM=%s\nef_construction=%s' "$WINFILTER_MIN_NODE_SIZE" "$WINFILTER_M" "$WINFILTER_EF_CONSTRUCTION"); validate_or_build_partial rebuild_winfilter Rebuild-WinFilter-style "$key" "$WINFILTER_BUILD" "$initial" "$remaining" "$split_sidecar" "$initial_sha" "$remaining_sha" "$winfilter_params" -min_node_size "$WINFILTER_MIN_NODE_SIZE" -M "$WINFILTER_M" -ef_construction "$WINFILTER_EF_CONSTRUCTION"
  full="$INDEX_DIR/${key}_full"; full_stage="${full}.staging.$RUN_ID"; raw="$LOG_DIR/${key}_insert_query.log.staging.$RUN_ID"; rm -rf -- "$full_stage"
  if ! "$WINFILTER_QUERY" -dataset "$DATASET" -N "$N" -dataset_path "$DATASET_PATH" -query_path "$QUERY_PATH" -attrs_path "$ATTRS" -attr_dim "$ATTR_DIM" -initial_labels_path "$initial" -remaining_labels_path "$remaining" -split_sidecar_path "$split_sidecar" -partial_index_dir "$INDEX_DIR/${key}.index" -sidecar_path "$INDEX_DIR/${key}.app.config" -full_index_dir "$full_stage" -groundtruth_root "$GT_ROOT" -query_num "$QUERY_NUM" -query_k "$QUERY_K" -search_ef "$SEARCH_EF" -candidate_pool_size "$CANDIDATE_POOL_SIZE" -min_node_size "$WINFILTER_MIN_NODE_SIZE" -M "$WINFILTER_M" -ef_construction "$WINFILTER_EF_CONSTRUCTION" -seed "$SEED" >"$raw"; then failed_log "$raw" "$LOG_DIR/${key}_insert_query.log"; rm -rf -- "$full_stage"; die "Rebuild-WinFilter-style rebuild/query failed"; fi
  [[ -d "$full_stage" && ! -L "$full_stage" ]] && directory_manifest "$full_stage" "$full" >/dev/null || { failed_log "$raw" "$LOG_DIR/${key}_insert_query.log"; rm -rf -- "$full_stage"; die "Rebuild-WinFilter-style did not publish a safe staged full index"; }
  stage_log "$raw" "$LOG_DIR/${key}_insert_query.log" Rebuild-WinFilter-style na "$ratio" "$initial_sha" "$remaining_sha"
  publish_group "$full_stage" "$full" "$raw" "$LOG_DIR/${key}_insert_query.log" || die "failed to publish Rebuild-WinFilter-style full result"
  cp -- "$LOG_DIR/${key}_insert_query.log" "$ATTEMPT_LOG_DIR/${key}_insert_query.log"; CONFIG_ENTRIES+=("Rebuild-WinFilter-style|na|$ratio|$key")

  for segment in "${SEGMENTS[@]}"; do
    key="cell_s${segment}_$tag"; index="$INDEX_DIR/${key}"
    validate_or_build_cell "$key" "$segment" "$initial" "$remaining" "$initial_sha" "$remaining_sha"
    final="$LOG_DIR/${key}_insert_query.log"; raw="${final}.staging.$RUN_ID"
    if ! "$CELL_QUERY" -dataset "$DATASET" -N "$N" -dataset_path "$DATASET_PATH" -query_path "$QUERY_PATH" -attrs_path "$ATTRS" -attr_dim "$ATTR_DIM" -segments_per_attr "$segment" -index_dir "$index" -initial_labels_path "$initial" -remaining_labels_path "$remaining" -groundtruth_root "$GT_ROOT" -query_num "$QUERY_NUM" -query_k "$QUERY_K" -search_ef "$SEARCH_EF" -candidate_pool_size "$CANDIDATE_POOL_SIZE" >"$raw"; then failed_log "$raw" "$final"; die "Cell-DSG query failed"; fi
    stage_log "$raw" "$final" Dynamic-Cell-DSG "$segment" "$ratio" "$initial_sha" "$remaining_sha"; publish_log "$raw" "$final"; CONFIG_ENTRIES+=("Dynamic-Cell-DSG|$segment|$ratio|$key")
  done
done

CONFIG_TMP="$RESULT_DIR/.run_config.$RUN_ID"; LONG_TMP="$RESULT_DIR/.dynamic_all_methods.$RUN_ID.csv"; WIDE_TMP="$RESULT_DIR/.dynamic_all_methods_summary.$RUN_ID.csv"
if [[ -n "${GIT_COMMIT_OVERRIDE:-}" ]]; then
  git_commit="$GIT_COMMIT_OVERRIDE"
else
  git_commit="$(git rev-parse HEAD)" || die "failed to identify git commit"
fi
build_dir_config="$(realpath "$BUILD_DIR")" || die "failed to resolve build directory"
dataset_path_config="$(realpath "$DATASET_PATH")" || die "failed to resolve dataset"
query_path_config="$(realpath "$QUERY_PATH")" || die "failed to resolve queries"
attrs_path_config="$(realpath "$ATTRS")" || die "failed to resolve attributes"
gt_root_config="$(realpath "$GT_ROOT")" || die "failed to resolve ground truth"
result_dir_config="$(realpath "$RESULT_DIR")" || die "failed to resolve result directory"
{
  printf 'dataset=%s\nN=%s\nattr_dim=%s\nseed=%s\nquery_num=%s\nquery_k=%s\nsearch_ef=%s\ncandidate_pool_size=%s\nmin_cell_size=%s\ninitial_ratios=%s\nsegments_list=%s\n' "$DATASET" "$N" "$ATTR_DIM" "$SEED" "$QUERY_NUM" "$QUERY_K" "$SEARCH_EF" "$CANDIDATE_POOL_SIZE" "$MIN_CELL_SIZE" "$INITIAL_RATIOS" "$SEGMENTS_LIST"
  printf 'methods=Dynamic-Exact-Scan Dynamic-Prefiltering-Indexed Dynamic-HNSW-PostFiltering Dynamic-Primary-DSG Rebuild-WinFilter-style Dynamic-Cell-DSG\nconfigurations=%s\n' "${CONFIG_ENTRIES[*]}"
  printf 'git_commit=%s\nbuild_dir=%s\ndataset_path=%s\nquery_path=%s\nattrs_path=%s\ngt_root=%s\nresult_dir=%s\nallow_synthetic_attrs=%s\nattribute_source=existing\nforce_regenerate_split=%s\nforce_rebuild=%s\ndsg_k=%s\ndsg_ef_construction=%s\ndsg_ef_max=%s\ndsg_alpha=%s\nhnsw_m=%s\nhnsw_ef_construction=%s\nwinfilter_min_node_size=%s\nwinfilter_M=%s\nwinfilter_ef_construction=%s\nexecutables=%s\n' "$git_commit" "$build_dir_config" "$dataset_path_config" "$query_path_config" "$attrs_path_config" "$gt_root_config" "$result_dir_config" "$ALLOW_SYNTHETIC_ATTRS" "$FORCE_REGENERATE_SPLIT" "$FORCE_REBUILD" "$DSG_K" "$DSG_EF_CONSTRUCTION" "$DSG_EF_MAX" "$DSG_ALPHA" "$HNSW_M" "$HNSW_EF_CONSTRUCTION" "$WINFILTER_MIN_NODE_SIZE" "$WINFILTER_M" "$WINFILTER_EF_CONSTRUCTION" "$EXECUTABLE_IDENTITIES"
  printf '%s\n' "${CONFIG_EXTRA[@]}"
} >"$CONFIG_TMP"
python3 "$COLLECTOR" --config "$CONFIG_TMP" --log-dir "$ATTEMPT_LOG_DIR" --long-csv "$LONG_TMP" --summary-csv "$WIDE_TMP" || die "collector failed"
# Collector atomically pairs its CSVs; this runner makes run_config the third
# generation member only after both staged CSVs have been accepted.
publish_result_triplet || die "failed to publish run-config/CSV result triplet"
trap - EXIT; rm -rf -- "$ATTEMPT_LOG_DIR"; rmdir -- "$LOCK_DIR" || die "failed to release result lock"
echo "Dynamic all-method experiment complete: $RESULT_DIR"
