#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
PYTHON="${PYTHON:-python3}"
COLLECTOR="${COLLECTOR:-$ROOT/scripts/multi_attr/experiments/collect_static_results.py}"
ATTR_GENERATOR="${ATTR_GENERATOR:-$ROOT/scripts/multi_attr/generate_synthetic_attrs.py}"

DATASET="${DATASET:-toy}"
N="${N:-64}"
ATTR_DIM="${ATTR_DIM:-3}"
SEED="${SEED:-2025}"
QUERY_NUM="${QUERY_NUM:-8}"
QUERY_K="${QUERY_K:-3}"
DATASET_PATH="${DATASET_PATH:-$ROOT/data/toy/data.bin}"
QUERY_PATH="${QUERY_PATH:-$ROOT/data/toy/query.bin}"
BUILD_DIR="${BUILD_DIR:-$ROOT/build-phase35}"
RESULT_ROOT="${RESULT_ROOT:-$ROOT/results/multi_attr}"
SEARCH_EF="${SEARCH_EF:-32}"
CANDIDATE_POOL_SIZE="${CANDIDATE_POOL_SIZE:-16}"
SEGMENTS_LIST="${SEGMENTS_LIST:-2 4 8}"
MIN_CELL_SIZE="${MIN_CELL_SIZE:-64}"
DSG_K="${DSG_K:-8}"
DSG_EF_CONSTRUCTION="${DSG_EF_CONSTRUCTION:-32}"
DSG_EF_MAX="${DSG_EF_MAX:-64}"
DSG_ALPHA="${DSG_ALPHA:-1.2}"
HNSW_M="${HNSW_M:-8}"
HNSW_EF_CONSTRUCTION="${HNSW_EF_CONSTRUCTION:-32}"
WINFILTER_MIN_NODE_SIZE="${WINFILTER_MIN_NODE_SIZE:-64}"
FORCE_REBUILD="${FORCE_REBUILD:-0}"
FORCE_REGENERATE_WORKLOAD="${FORCE_REGENERATE_WORKLOAD:-0}"

die() {
  echo "static experiment runner error: $*" >&2
  exit 1
}

require_positive_integer() {
  local name="$1" value="$2"
  [[ "$value" =~ ^[1-9][0-9]*$ ]] || die "$name must be a positive integer"
}

require_nonnegative_integer() {
  local name="$1" value="$2"
  [[ "$value" =~ ^[0-9]+$ ]] || die "$name must be a non-negative integer"
}

require_positive_float() {
  local name="$1" value="$2"
  "$PYTHON_EXECUTABLE" - "$name" "$value" <<'PY' || exit 1
import math
import sys
name, text = sys.argv[1:]
try:
    value = float(text)
except ValueError:
    raise SystemExit(f"static experiment runner error: {name} must be numeric")
if not math.isfinite(value) or value <= 0:
    raise SystemExit(f"static experiment runner error: {name} must be finite and positive")
PY
}

for name in N ATTR_DIM QUERY_NUM QUERY_K SEARCH_EF CANDIDATE_POOL_SIZE \
  MIN_CELL_SIZE DSG_K DSG_EF_CONSTRUCTION DSG_EF_MAX HNSW_M \
  HNSW_EF_CONSTRUCTION WINFILTER_MIN_NODE_SIZE; do
  require_positive_integer "$name" "${!name}"
done
require_nonnegative_integer SEED "$SEED"
for name in FORCE_REBUILD FORCE_REGENERATE_WORKLOAD; do
  value="${!name}"
  [[ "$value" == "0" || "$value" == "1" ]] || die "$name must be 0 or 1"
done
((ATTR_DIM >= 2)) || die "ATTR_DIM must be at least 2"
((QUERY_K <= CANDIDATE_POOL_SIZE && CANDIDATE_POOL_SIZE <= N)) || \
  die "QUERY_K must be at most CANDIDATE_POOL_SIZE, which must be at most N"
((DSG_EF_CONSTRUCTION >= DSG_K)) || die "DSG_EF_CONSTRUCTION must be at least DSG_K"
((DSG_EF_MAX >= DSG_K)) || die "DSG_EF_MAX must be at least DSG_K"
((HNSW_M >= 2)) || die "HNSW_M must be at least 2"
((HNSW_EF_CONSTRUCTION >= HNSW_M)) || \
  die "HNSW_EF_CONSTRUCTION must be at least HNSW_M"

command -v "$PYTHON" >/dev/null 2>&1 || die "Python interpreter not found: $PYTHON"
PYTHON_EXECUTABLE="$(command -v "$PYTHON")"
require_positive_float DSG_ALPHA "$DSG_ALPHA"

[[ "$DATASET" =~ ^[A-Za-z0-9_.-]+$ && "$DATASET" != "." && "$DATASET" != ".." ]] || \
  die "DATASET must be one safe path component"
read -r -a SEGMENTS <<<"$SEGMENTS_LIST"
((${#SEGMENTS[@]} > 0)) || die "SEGMENTS_LIST must not be empty"
declare -A SEEN_SEGMENTS=()
for segment in "${SEGMENTS[@]}"; do
  require_positive_integer "SEGMENTS_LIST entry" "$segment"
  [[ -z "${SEEN_SEGMENTS[$segment]+x}" ]] || \
    die "SEGMENTS_LIST contains duplicate segment: $segment"
  SEEN_SEGMENTS[$segment]=1
done
IFS=$'\n' SEGMENTS=($(printf '%s\n' "${SEGMENTS[@]}" | sort -n))
unset IFS
SEGMENTS_LIST="${SEGMENTS[*]}"

normalize_path() {
  "$PYTHON_EXECUTABLE" - "$1" <<'PY'
import os
import sys
path = sys.argv[1]
if "\n" in path or "\r" in path:
    raise SystemExit("static experiment runner error: paths must not contain newlines")
print(os.path.realpath(os.path.abspath(path)))
PY
}

DATASET_PATH="$(normalize_path "$DATASET_PATH")"
QUERY_PATH="$(normalize_path "$QUERY_PATH")"
BUILD_DIR="$(normalize_path "$BUILD_DIR")"
RESULT_ROOT="$(normalize_path "$RESULT_ROOT")"
COLLECTOR="$(normalize_path "$COLLECTOR")"
ATTR_GENERATOR="$(normalize_path "$ATTR_GENERATOR")"
RESULT_DIR="$(normalize_path "$RESULT_ROOT/${DATASET}_N${N}_A${ATTR_DIM}_seed${SEED}")"
ATTRS="$(normalize_path "${ATTRS:-$RESULT_DIR/workload/attributes/${DATASET}_N${N}_A${ATTR_DIM}_seed${SEED}.bin}")"
GT_ROOT="$(normalize_path "${GT_ROOT:-$RESULT_DIR/workload/groundtruth}")"
INDEX_ROOT="$(normalize_path "${INDEX_ROOT:-$RESULT_DIR/indexes}")"
LOG_DIR="$RESULT_DIR/logs"
RUN_CONFIG="$RESULT_DIR/run_config.txt"
LONG_CSV="$RESULT_DIR/static_all_methods.csv"
SUMMARY_CSV="$RESULT_DIR/static_all_methods_summary.csv"

[[ -f "$DATASET_PATH" ]] || die "dataset file is missing: $DATASET_PATH"
[[ -f "$QUERY_PATH" ]] || die "query file is missing: $QUERY_PATH"
[[ -f "$ATTR_GENERATOR" ]] || die "attribute generator is missing: $ATTR_GENERATOR"
[[ -f "$COLLECTOR" ]] || die "result collector is missing: $COLLECTOR"

resolve_app() {
  local name="$1" candidate
  for candidate in "$BUILD_DIR/apps/$name" "$BUILD_DIR/apps/$name.exe" \
    "$BUILD_DIR/$name" "$BUILD_DIR/$name.exe"; do
    if [[ -x "$candidate" ]]; then
      printf '%s\n' "$candidate"
      return 0
    fi
  done
  die "required executable is missing or not executable: $name under $BUILD_DIR"
}

GENERATE_GT="$(resolve_app generate_groundtruth_multi_attr)"
PREFILTER_SCAN="$(resolve_app query_multi_attr_prefilter)"
PREFILTER_INDEXED="$(resolve_app query_multi_attr_prefilter_indexed)"
BUILD_DSG="$(resolve_app build_static_index)"
QUERY_PRIMARY_DSG="$(resolve_app query_multi_attr_primary_dsg)"
BUILD_HNSW="$(resolve_app build_multi_attr_hnsw_index)"
QUERY_HNSW="$(resolve_app query_multi_attr_postfilter_hnsw)"
BUILD_WINFILTER="$(resolve_app build_winfilter_style_index)"
QUERY_WINFILTER="$(resolve_app query_winfilter_style_index)"
BUILD_CELL_DSG="$(resolve_app build_cell_dsg_index)"
QUERY_CELL_DSG="$(resolve_app query_cell_dsg_index)"

PREFLIGHT="$($PYTHON_EXECUTABLE - "$DATASET_PATH" "$QUERY_PATH" "$RESULT_DIR" \
  "$ATTRS" "$GT_ROOT" "$INDEX_ROOT" "$N" "$QUERY_NUM" <<'PY'
import os
import struct
import sys

dataset, query, result, attrs, gt_root, index_root, n_text, query_num_text = sys.argv[1:]

def inspect(path, role):
    try:
        with open(path, "rb") as stream:
            header = stream.read(8)
    except OSError as error:
        raise SystemExit(f"static experiment runner error: failed to inspect {role}: {error}")
    if len(header) != 8:
        raise SystemExit(f"static experiment runner error: invalid {role} vector header")
    count, dimension = struct.unpack("<II", header)
    if count == 0 or dimension == 0:
        raise SystemExit(f"static experiment runner error: {role} shape must be positive")
    expected = 8 + count * dimension * 4
    if os.path.getsize(path) != expected:
        raise SystemExit(f"static experiment runner error: {role} vector payload is invalid")
    return count, dimension

point_count, point_dim = inspect(dataset, "dataset")
query_count, query_dim = inspect(query, "query")
n = int(n_text)
query_num = int(query_num_text)
if n > point_count:
    raise SystemExit(f"static experiment runner error: N exceeds dataset count {point_count}")
if query_num > query_count:
    raise SystemExit(f"static experiment runner error: QUERY_NUM exceeds query count {query_count}")
if point_dim != query_dim:
    raise SystemExit("static experiment runner error: point/query dimension mismatch")

inputs = [os.path.realpath(dataset), os.path.realpath(query)]
outputs = [os.path.realpath(path) for path in (result, attrs, gt_root, index_root)]
for source in inputs:
    for output in outputs:
        try:
            common = os.path.commonpath((source, output))
        except ValueError:
            continue
        if common == source or common == output:
            raise SystemExit(
                f"static experiment runner error: unsafe input/output path overlap: {source} and {output}"
            )
print(point_count)
print(point_dim)
PY
)" || exit 1
mapfile -t PREFLIGHT_VALUES <<<"$PREFLIGHT"
((${#PREFLIGHT_VALUES[@]} == 2)) || die "internal vector preflight error"
SOURCE_POINT_COUNT="${PREFLIGHT_VALUES[0]}"
POINT_DIM="${PREFLIGHT_VALUES[1]}"

mkdir -p "$RESULT_DIR" "$LOG_DIR" "$INDEX_ROOT" "$(dirname "$ATTRS")" "$GT_ROOT"
rm -f -- "$LONG_CSV" "$SUMMARY_CSV"

if ((N < SOURCE_POINT_COUNT)); then
  EFFECTIVE_DATASET_PATH="$RESULT_DIR/workload/data/${DATASET}_N${N}.bin"
else
  EFFECTIVE_DATASET_PATH="$DATASET_PATH"
fi
mkdir -p "$(dirname "$EFFECTIVE_DATASET_PATH")"

GIT_COMMIT="$(git -C "$ROOT" rev-parse HEAD 2>/dev/null || printf unknown)"
GIT_BRANCH="$(git -C "$ROOT" branch --show-current 2>/dev/null || printf unknown)"
STARTED_UTC="$($PYTHON_EXECUTABLE - <<'PY'
from datetime import datetime, timezone
print(datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
PY
)"

write_run_config() {
  local temporary="$RUN_CONFIG.tmp.$$"
  {
    printf 'git_commit=%s\n' "$GIT_COMMIT"
    printf 'git_branch=%s\n' "$GIT_BRANCH"
    printf 'build_dir=%s\n' "$BUILD_DIR"
    printf 'source_dataset_path=%s\n' "$DATASET_PATH"
    printf 'dataset_path=%s\n' "$EFFECTIVE_DATASET_PATH"
    printf 'query_path=%s\n' "$QUERY_PATH"
    printf 'attrs_path=%s\n' "$ATTRS"
    printf 'gt_root=%s\n' "$GT_ROOT"
    printf 'result_dir=%s\n' "$RESULT_DIR"
    printf 'index_root=%s\n' "$INDEX_ROOT"
    printf 'dataset=%s\n' "$DATASET"
    printf 'n=%s\n' "$N"
    printf 'attr_dim=%s\n' "$ATTR_DIM"
    printf 'seed=%s\n' "$SEED"
    printf 'query_num=%s\n' "$QUERY_NUM"
    printf 'query_k=%s\n' "$QUERY_K"
    printf 'search_ef=%s\n' "$SEARCH_EF"
    printf 'candidate_pool_size=%s\n' "$CANDIDATE_POOL_SIZE"
    printf 'segments_list=%s\n' "$SEGMENTS_LIST"
    printf 'min_cell_size=%s\n' "$MIN_CELL_SIZE"
    printf 'dsg_k=%s\n' "$DSG_K"
    printf 'dsg_ef_construction=%s\n' "$DSG_EF_CONSTRUCTION"
    printf 'dsg_ef_max=%s\n' "$DSG_EF_MAX"
    printf 'dsg_alpha=%s\n' "$DSG_ALPHA"
    printf 'hnsw_m=%s\n' "$HNSW_M"
    printf 'hnsw_ef_construction=%s\n' "$HNSW_EF_CONSTRUCTION"
    printf 'winfilter_min_node_size=%s\n' "$WINFILTER_MIN_NODE_SIZE"
    printf 'force_rebuild=%s\n' "$FORCE_REBUILD"
    printf 'force_regenerate_workload=%s\n' "$FORCE_REGENERATE_WORKLOAD"
    printf 'started_utc=%s\n' "$STARTED_UTC"
  } >"$temporary"
  mv -f -- "$temporary" "$RUN_CONFIG"
}
write_run_config

run_logged() {
  local log="$1"
  shift
  mkdir -p "$(dirname "$log")"
  printf '[runner][command]'
  printf ' %q' "$@"
  printf '\n'
  set +e
  "$@" 2>&1 | tee "$log"
  local status=${PIPESTATUS[0]}
  set -e
  if ((status != 0)); then
    echo "static experiment runner error: command failed with status $status; log: $log" >&2
    return "$status"
  fi
}

file_signature() {
  "$PYTHON_EXECUTABLE" - "$1" <<'PY'
import hashlib
import os
import sys
path = sys.argv[1]
digest = hashlib.sha256()
with open(path, "rb") as stream:
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(block)
stat = os.stat(path)
print(f"{os.path.realpath(path)}|{stat.st_size}|{digest.hexdigest()}")
PY
}

manifest_matches() {
  local manifest="$1" expected="$2"
  [[ -f "$manifest" ]] || return 1
  [[ "$(cat "$manifest")" == "$expected" ]]
}

publish_artifact() {
  local stage="$1" final="$2" manifest_text="$3"
  local sidecar="${final}.phase35.config"
  local side_stage="${sidecar}.tmp.$$.$RANDOM"
  local artifact_backup="${final}.backup.$$.$RANDOM"
  local side_backup="${sidecar}.backup.$$.$RANDOM"
  printf '%s\n' "$manifest_text" >"$side_stage"
  local had_artifact=0 had_side=0
  if [[ -e "$final" ]]; then mv -- "$final" "$artifact_backup"; had_artifact=1; fi
  if [[ -e "$sidecar" ]]; then mv -- "$sidecar" "$side_backup"; had_side=1; fi
  if mv -- "$stage" "$final" && mv -- "$side_stage" "$sidecar"; then
    ((had_artifact == 0)) || rm -rf -- "$artifact_backup"
    ((had_side == 0)) || rm -f -- "$side_backup"
    return 0
  fi
  rm -rf -- "$final" "$stage"
  rm -f -- "$sidecar" "$side_stage"
  ((had_artifact == 0)) || mv -- "$artifact_backup" "$final"
  ((had_side == 0)) || mv -- "$side_backup" "$sidecar"
  die "failed to publish artifact: $final"
}

ensure_compatible_or_rebuild() {
  local final="$1" manifest_text="$2" force="$3" description="$4"
  local sidecar="${final}.phase35.config"
  if [[ -e "$final" ]] && manifest_matches "$sidecar" "$manifest_text" && [[ "$force" == "0" ]]; then
    return 0
  fi
  if [[ -e "$final" && "$force" == "0" ]]; then
    die "$description exists without a matching Phase 3.5 sidecar; set the corresponding FORCE flag to rebuild: $final"
  fi
  return 1
}

SOURCE_SIGNATURE="$(file_signature "$DATASET_PATH")"
QUERY_SIGNATURE="$(file_signature "$QUERY_PATH")"

if [[ "$EFFECTIVE_DATASET_PATH" != "$DATASET_PATH" ]]; then
  DERIVED_MANIFEST=$(printf 'kind=derived_dataset\nsource=%s\nn=%s' "$SOURCE_SIGNATURE" "$N")
  if ! ensure_compatible_or_rebuild "$EFFECTIVE_DATASET_PATH" "$DERIVED_MANIFEST" \
      "$FORCE_REGENERATE_WORKLOAD" "derived dataset"; then
    stage="${EFFECTIVE_DATASET_PATH}.runner-tmp.$$.$RANDOM"
    "$PYTHON_EXECUTABLE" - "$DATASET_PATH" "$stage" "$N" <<'PY'
import os
import struct
import sys
source, output, n_text = sys.argv[1:]
n = int(n_text)
with open(source, "rb") as stream:
    count, dimension = struct.unpack("<II", stream.read(8))
    payload = stream.read(n * dimension * 4)
if len(payload) != n * dimension * 4:
    raise SystemExit("source dataset is truncated")
with open(output, "wb") as stream:
    stream.write(struct.pack("<II", n, dimension))
    stream.write(payload)
    stream.flush()
    os.fsync(stream.fileno())
PY
    publish_artifact "$stage" "$EFFECTIVE_DATASET_PATH" "$DERIVED_MANIFEST"
  fi
fi
DATA_SIGNATURE="$(file_signature "$EFFECTIVE_DATASET_PATH")"

ATTR_MANIFEST=$(printf 'kind=attributes\ndata=%s\nn=%s\nattr_dim=%s\nseed=%s\nvalue_max=%s' \
  "$DATA_SIGNATURE" "$N" "$ATTR_DIM" "$SEED" "$((N - 1))")
if ! ensure_compatible_or_rebuild "$ATTRS" "$ATTR_MANIFEST" \
    "$FORCE_REGENERATE_WORKLOAD" "ATTR artifact"; then
  stage="${ATTRS}.runner-tmp.$$.$RANDOM"
  "$PYTHON_EXECUTABLE" "$ATTR_GENERATOR" --N "$N" --attr-dim "$ATTR_DIM" \
    --seed "$SEED" --value-max "$((N - 1))" --output "$stage"
  publish_artifact "$stage" "$ATTRS" "$ATTR_MANIFEST"
fi
ATTR_SIGNATURE="$(file_signature "$ATTRS")"

GT_LEAF="$GT_ROOT/$DATASET/A${ATTR_DIM}"
GT_MANIFEST=$(printf 'kind=groundtruth\ndata=%s\nquery=%s\nattrs=%s\nn=%s\nattr_dim=%s\nseed=%s\nquery_num=%s\nquery_k=%s' \
  "$DATA_SIGNATURE" "$QUERY_SIGNATURE" "$ATTR_SIGNATURE" "$N" "$ATTR_DIM" \
  "$SEED" "$QUERY_NUM" "$QUERY_K")
validate_gt_leaf() {
  local leaf="$1"
  [[ -d "$leaf" ]] || return 1
  local ranges neighbors
  ranges=$(find "$leaf" -maxdepth 1 -type f -name '*_ranges.bin' | wc -l)
  neighbors=$(find "$leaf" -maxdepth 1 -type f -name '*_neighbors.bin' | wc -l)
  [[ "$ranges" -eq 7 && "$neighbors" -eq 7 ]]
}
if ensure_compatible_or_rebuild "$GT_LEAF" "$GT_MANIFEST" \
    "$FORCE_REGENERATE_WORKLOAD" "MARG/MANN workload"; then
  validate_gt_leaf "$GT_LEAF" || die "reused workload is incomplete: $GT_LEAF"
else
  gt_stage_root="${GT_ROOT}.runner-tmp.$$.$RANDOM"
  rm -rf -- "$gt_stage_root"
  mkdir -p "$gt_stage_root"
  run_logged "$LOG_DIR/groundtruth_build.log" "$GENERATE_GT" \
    -dataset "$DATASET" -N "$N" -dataset_path "$EFFECTIVE_DATASET_PATH" \
    -query_path "$QUERY_PATH" -attrs_path "$ATTRS" -attr_dim "$ATTR_DIM" \
    -query_num "$QUERY_NUM" -query_k "$QUERY_K" \
    -groundtruth_root "$gt_stage_root" -seed "$SEED"
  gt_stage_leaf="$gt_stage_root/$DATASET/A${ATTR_DIM}"
  validate_gt_leaf "$gt_stage_leaf" || die "groundtruth generator produced an incomplete workload"
  mkdir -p "$(dirname "$GT_LEAF")"
  publish_artifact "$gt_stage_leaf" "$GT_LEAF" "$GT_MANIFEST"
  rm -rf -- "$gt_stage_root"
fi

build_file_index() {
  local final="$1" log="$2" manifest="$3" description="$4"
  shift 4
  if ensure_compatible_or_rebuild "$final" "$manifest" "$FORCE_REBUILD" "$description"; then
    printf '[runner][reuse] artifact=%s path=%s\n' "$description" "$final" | tee "$log"
    return
  fi
  local stage="${final}.runner-tmp.$$.$RANDOM"
  local command=("$@")
  local index replaced=0
  for index in "${!command[@]}"; do
    if [[ "${command[index]}" == "__OUTPUT__" ]]; then
      command[index]="$stage"
      replaced=1
    fi
  done
  ((replaced == 1)) || die "internal error: missing file-index output placeholder"
  rm -f -- "$stage"
  run_logged "$log" "${command[@]}"
  [[ -f "$stage" ]] || die "$description builder did not create $stage"
  publish_artifact "$stage" "$final" "$manifest"
}

build_directory_index() {
  local final="$1" log="$2" manifest="$3" description="$4"
  shift 4
  if ensure_compatible_or_rebuild "$final" "$manifest" "$FORCE_REBUILD" "$description"; then
    printf '[runner][reuse] artifact=%s path=%s\n' "$description" "$final" | tee "$log"
    return
  fi
  local stage="${final}.runner-tmp.$$.$RANDOM"
  local command=("$@")
  local index replaced=0
  for index in "${!command[@]}"; do
    if [[ "${command[index]}" == "__OUTPUT__" ]]; then
      command[index]="$stage"
      replaced=1
    fi
  done
  ((replaced == 1)) || die "internal error: missing directory-index output placeholder"
  rm -rf -- "$stage"
  run_logged "$log" "${command[@]}"
  [[ -d "$stage" ]] || die "$description builder did not create $stage"
  publish_artifact "$stage" "$final" "$manifest"
}

DSG_INDEX="$INDEX_ROOT/primary_dsg.index"
HNSW_INDEX="$INDEX_ROOT/hnsw.index"
WINFILTER_INDEX="$INDEX_ROOT/winfilter_style"
DSG_MANIFEST=$(printf 'kind=primary_dsg\ndata=%s\nn=%s\nk=%s\nef_construction=%s\nef_max=%s\nalpha=%s\nseed=%s' \
  "$DATA_SIGNATURE" "$N" "$DSG_K" "$DSG_EF_CONSTRUCTION" "$DSG_EF_MAX" "$DSG_ALPHA" "$SEED")
HNSW_MANIFEST=$(printf 'kind=hnsw\ndata=%s\nn=%s\nM=%s\nef_construction=%s\nseed=%s' \
  "$DATA_SIGNATURE" "$N" "$HNSW_M" "$HNSW_EF_CONSTRUCTION" "$SEED")
WINFILTER_MANIFEST=$(printf 'kind=winfilter\ndata=%s\nattrs=%s\nn=%s\nattr_dim=%s\nmin_node_size=%s\nM=%s\nef_construction=%s\nseed=%s' \
  "$DATA_SIGNATURE" "$ATTR_SIGNATURE" "$N" "$ATTR_DIM" "$WINFILTER_MIN_NODE_SIZE" \
  "$HNSW_M" "$HNSW_EF_CONSTRUCTION" "$SEED")

build_file_index "$DSG_INDEX" "$LOG_DIR/primary_dsg_build.log" "$DSG_MANIFEST" \
  primary_dsg "$BUILD_DSG" -dataset "$DATASET" -N "$N" \
  -dataset_path "$EFFECTIVE_DATASET_PATH" -query_path "$QUERY_PATH" \
  -index_path __OUTPUT__ -query_num "$QUERY_NUM" -query_k "$QUERY_K" -k "$DSG_K" \
  -ef_construction "$DSG_EF_CONSTRUCTION" -ef_max "$DSG_EF_MAX" \
  -alpha "$DSG_ALPHA" -seed "$SEED"

build_file_index "$HNSW_INDEX" "$LOG_DIR/hnsw_build.log" "$HNSW_MANIFEST" \
  hnsw "$BUILD_HNSW" -dataset_path "$EFFECTIVE_DATASET_PATH" -N "$N" \
  -index_path __OUTPUT__ -M "$HNSW_M" -ef_construction "$HNSW_EF_CONSTRUCTION" -seed "$SEED"

build_directory_index "$WINFILTER_INDEX" "$LOG_DIR/winfilter_build.log" \
  "$WINFILTER_MANIFEST" winfilter "$BUILD_WINFILTER" \
  -dataset_path "$EFFECTIVE_DATASET_PATH" -N "$N" -attrs_path "$ATTRS" \
  -attr_dim "$ATTR_DIM" -index_dir __OUTPUT__ -min_node_size "$WINFILTER_MIN_NODE_SIZE" \
  -M "$HNSW_M" -ef_construction "$HNSW_EF_CONSTRUCTION" -seed "$SEED"

for segment in "${SEGMENTS[@]}"; do
  final="$INDEX_ROOT/cell_dsg_s${segment}"
  manifest=$(printf 'kind=cell_dsg\ndata=%s\nattrs=%s\nn=%s\nattr_dim=%s\nsegments=%s\nmin_cell_size=%s\nk=%s\nef_construction=%s\nef_max=%s\nalpha=%s\nseed=%s' \
    "$DATA_SIGNATURE" "$ATTR_SIGNATURE" "$N" "$ATTR_DIM" "$segment" \
    "$MIN_CELL_SIZE" "$DSG_K" "$DSG_EF_CONSTRUCTION" "$DSG_EF_MAX" \
    "$DSG_ALPHA" "$SEED")
  build_directory_index "$final" "$LOG_DIR/cell_dsg_s${segment}_build.log" \
    "$manifest" "cell_dsg_s${segment}" "$BUILD_CELL_DSG" \
    -dataset "$DATASET" -N "$N" -dataset_path "$EFFECTIVE_DATASET_PATH" \
    -query_path "$QUERY_PATH" -attrs_path "$ATTRS" -attr_dim "$ATTR_DIM" \
    -segments_per_attr "$segment" -index_dir __OUTPUT__ -k "$DSG_K" \
    -ef_construction "$DSG_EF_CONSTRUCTION" -ef_max "$DSG_EF_MAX" \
    -alpha "$DSG_ALPHA" -min_cell_size "$MIN_CELL_SIZE" -seed "$SEED"
done

COMMON_QUERY_ARGS=(
  -dataset "$DATASET" -N "$N" -dataset_path "$EFFECTIVE_DATASET_PATH"
  -query_path "$QUERY_PATH" -attrs_path "$ATTRS" -attr_dim "$ATTR_DIM"
  -groundtruth_root "$GT_ROOT" -query_num "$QUERY_NUM" -query_k "$QUERY_K"
)
APPROX_QUERY_ARGS=(-search_ef "$SEARCH_EF" -candidate_pool_size "$CANDIDATE_POOL_SIZE")

run_logged "$LOG_DIR/prefilter_scan.log" "$PREFILTER_SCAN" "${COMMON_QUERY_ARGS[@]}"
run_logged "$LOG_DIR/prefilter_indexed.log" "$PREFILTER_INDEXED" "${COMMON_QUERY_ARGS[@]}"
run_logged "$LOG_DIR/hnsw_query.log" "$QUERY_HNSW" "${COMMON_QUERY_ARGS[@]}" \
  -index_path "$HNSW_INDEX" "${APPROX_QUERY_ARGS[@]}"
run_logged "$LOG_DIR/primary_dsg_query.log" "$QUERY_PRIMARY_DSG" \
  "${COMMON_QUERY_ARGS[@]}" -index_path "$DSG_INDEX" "${APPROX_QUERY_ARGS[@]}"
run_logged "$LOG_DIR/winfilter_query.log" "$QUERY_WINFILTER" \
  "${COMMON_QUERY_ARGS[@]}" -index_dir "$WINFILTER_INDEX" "${APPROX_QUERY_ARGS[@]}"
for segment in "${SEGMENTS[@]}"; do
  run_logged "$LOG_DIR/cell_dsg_s${segment}_query.log" "$QUERY_CELL_DSG" \
    "${COMMON_QUERY_ARGS[@]}" -segments_per_attr "$segment" \
    -index_dir "$INDEX_ROOT/cell_dsg_s${segment}" "${APPROX_QUERY_ARGS[@]}"
done

"$PYTHON_EXECUTABLE" "$COLLECTOR" --config "$RUN_CONFIG" --log-dir "$LOG_DIR" \
  --long-csv "$LONG_CSV" --summary-csv "$SUMMARY_CSV"
echo "Static multi-attribute experiment complete: $RESULT_DIR"
