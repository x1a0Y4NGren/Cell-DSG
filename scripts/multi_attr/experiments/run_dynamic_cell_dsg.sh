#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
PYTHON="${PYTHON:-python3}"
COLLECTOR="${COLLECTOR:-$ROOT/scripts/multi_attr/experiments/collect_dynamic_results.py}"
ATTR_GENERATOR="${ATTR_GENERATOR:-$ROOT/scripts/multi_attr/generate_synthetic_attrs.py}"

DATASET="${DATASET:-toy}"
N="${N:-64}"
ATTR_DIM="${ATTR_DIM:-3}"
SEED="${SEED:-2025}"
QUERY_NUM="${QUERY_NUM:-8}"
QUERY_K="${QUERY_K:-3}"
SEARCH_EF="${SEARCH_EF:-32}"
CANDIDATE_POOL_SIZE="${CANDIDATE_POOL_SIZE:-16}"
SEGMENTS_LIST="${SEGMENTS_LIST:-2 4}"
INITIAL_RATIOS="${INITIAL_RATIOS:-0.5}"
MIN_CELL_SIZE="${MIN_CELL_SIZE:-8}"
DSG_K="${DSG_K:-8}"
DSG_EF_CONSTRUCTION="${DSG_EF_CONSTRUCTION:-32}"
DSG_EF_MAX="${DSG_EF_MAX:-64}"
DSG_ALPHA="${DSG_ALPHA:-1.2}"
FORCE_REBUILD="${FORCE_REBUILD:-0}"
FORCE_REGENERATE_WORKLOAD="${FORCE_REGENERATE_WORKLOAD:-0}"
PHASE45_RUNNER_TEST_PAIR_PUBLISH_HOOK="${PHASE45_RUNNER_TEST_PAIR_PUBLISH_HOOK:-}"
PHASE45_RUNNER_TEST_TRIPLET_PUBLISH_HOOK="${PHASE45_RUNNER_TEST_TRIPLET_PUBLISH_HOOK:-}"

DATASET_PATH="${DATASET_PATH:-$ROOT/data/toy/data.bin}"
QUERY_PATH="${QUERY_PATH:-$ROOT/data/toy/query.bin}"
BUILD_DIR="${BUILD_DIR:-$ROOT/build-phase4}"
RESULT_ROOT="${RESULT_ROOT:-$ROOT/results/multi_attr_dynamic}"

die() {
  echo "dynamic experiment runner error: $*" >&2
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

command -v "$PYTHON" >/dev/null 2>&1 || die "Python interpreter not found: $PYTHON"
PYTHON_EXECUTABLE="$(command -v "$PYTHON")"

normalize_path() {
  "$PYTHON_EXECUTABLE" - "$1" <<'PY'
import os
import sys

path = sys.argv[1]
if "\n" in path or "\r" in path:
    raise SystemExit("dynamic experiment runner error: paths must not contain newlines")
print(os.path.realpath(os.path.abspath(path)))
PY
}
PYTHON_EXECUTABLE="$(normalize_path "$PYTHON_EXECUTABLE")"

resolve_app() {
  local name="$1" candidate
  for candidate in "$BUILD_DIR/apps/$name" "$BUILD_DIR/apps/$name.exe"; do
    if [[ -x "$candidate" ]]; then
      printf '%s\n' "$candidate"
      return 0
    fi
  done
  die "required executable is missing or not executable: $name under $BUILD_DIR/apps"
}

normalize_initial_ratios() {
  "$PYTHON_EXECUTABLE" - "$1" <<'PY'
from decimal import Decimal, InvalidOperation
import sys

tokens = sys.argv[1].split()
if not tokens:
    raise SystemExit("dynamic experiment runner error: INITIAL_RATIOS must not be empty")
seen = set()
for token in tokens:
    try:
        ratio = Decimal(token)
    except InvalidOperation:
        raise SystemExit(
            f"dynamic experiment runner error: initial ratio is not a valid decimal: {token}"
        )
    if not ratio.is_finite():
        raise SystemExit("dynamic experiment runner error: initial ratio must be finite")
    if not Decimal(0) < ratio < Decimal(1):
        raise SystemExit("dynamic experiment runner error: initial ratio must be in (0, 1)")
    percent = ratio * Decimal(100)
    if percent != percent.to_integral_value():
        raise SystemExit(
            "dynamic experiment runner error: initial ratio must be an integral percentage"
        )
    percent_value = int(percent)
    if percent_value in seen:
        raise SystemExit(
            "dynamic experiment runner error: INITIAL_RATIOS contains a duplicate normalized ratio"
        )
    seen.add(percent_value)
    canonical = format(ratio, "f")
    if "." in canonical:
        canonical = canonical.rstrip("0").rstrip(".")
    print(f"{canonical}\tr{percent_value:03d}")
PY
}

for name in N ATTR_DIM QUERY_NUM QUERY_K SEARCH_EF CANDIDATE_POOL_SIZE \
  MIN_CELL_SIZE DSG_K DSG_EF_CONSTRUCTION DSG_EF_MAX; do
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
[[ "$DATASET" =~ ^[A-Za-z0-9_.-]+$ && "$DATASET" != "." && "$DATASET" != ".." ]] || \
  die "DATASET must be one safe path component"

"$PYTHON_EXECUTABLE" - "$DSG_ALPHA" <<'PY' || exit 1
from decimal import Decimal, InvalidOperation
import sys

try:
    value = Decimal(sys.argv[1])
except InvalidOperation:
    raise SystemExit("dynamic experiment runner error: DSG_ALPHA must be numeric")
if not value.is_finite() or value <= 0:
    raise SystemExit("dynamic experiment runner error: DSG_ALPHA must be finite and positive")
PY

SEGMENT_ROWS="$($PYTHON_EXECUTABLE - "$SEGMENTS_LIST" <<'PY'
import re
import sys

tokens = sys.argv[1].split()
if not tokens:
    raise SystemExit("dynamic experiment runner error: SEGMENTS_LIST must not be empty")
seen = set()
for token in tokens:
    if re.fullmatch(r"[0-9]+", token) is None or int(token) == 0:
        raise SystemExit(
            "dynamic experiment runner error: SEGMENTS_LIST entry must be a positive integer"
        )
    value = int(token)
    if value in seen:
        raise SystemExit(
            "dynamic experiment runner error: SEGMENTS_LIST contains a duplicate segment"
        )
    seen.add(value)
    print(value)
PY
)" || exit 1
mapfile -t SEGMENTS <<<"$SEGMENT_ROWS"
SEGMENTS_LIST="${SEGMENTS[*]}"

RATIO_ROWS="$(normalize_initial_ratios "$INITIAL_RATIOS")" || exit 1
declare -a RATIOS=() RATIO_NAMES=()
while IFS=$'\t' read -r ratio ratio_name; do
  RATIOS+=("$ratio")
  RATIO_NAMES+=("$ratio_name")
done <<<"$RATIO_ROWS"
INITIAL_RATIOS="${RATIOS[*]}"

declare -a CONFIG_NAMES=()
for segment in "${SEGMENTS[@]}"; do
  for ratio_name in "${RATIO_NAMES[@]}"; do
    CONFIG_NAMES+=("s${segment}_${ratio_name}")
  done
done
CONFIGURATION_LIST="${CONFIG_NAMES[*]}"

DATASET_PATH="$(normalize_path "$DATASET_PATH")"
QUERY_PATH="$(normalize_path "$QUERY_PATH")"
BUILD_DIR="$(normalize_path "$BUILD_DIR")"
RESULT_ROOT="$(normalize_path "$RESULT_ROOT")"
COLLECTOR="$(normalize_path "$COLLECTOR")"
ATTR_GENERATOR="$(normalize_path "$ATTR_GENERATOR")"
RUNNER_SCRIPT="$(normalize_path "${BASH_SOURCE[0]}")"
SCRIPT_SOURCE_ROOT="$(normalize_path "$ROOT/scripts")"
RESULT_DIR="$(normalize_path "$RESULT_ROOT/${DATASET}_N${N}_A${ATTR_DIM}_seed${SEED}")"
ATTRS="$(normalize_path "${ATTRS:-$RESULT_DIR/workload/attributes/${DATASET}_N${N}_A${ATTR_DIM}_seed${SEED}.bin}")"
GT_ROOT="$(normalize_path "${GT_ROOT:-$RESULT_DIR/workload/groundtruth}")"
INDEX_ROOT="$(normalize_path "${INDEX_ROOT:-$RESULT_DIR/indexes}")"
LOG_DIR="$(normalize_path "$RESULT_DIR/logs")"
REMAINING_ROOT="$(normalize_path "$RESULT_DIR/remaining")"
RUN_CONFIG="$RESULT_DIR/run_config.txt"
LONG_CSV="$RESULT_DIR/dynamic_cell_dsg.csv"
SUMMARY_CSV="$RESULT_DIR/dynamic_cell_dsg_summary.csv"

[[ -f "$DATASET_PATH" ]] || die "dataset file is missing: $DATASET_PATH"
[[ -f "$QUERY_PATH" ]] || die "query file is missing: $QUERY_PATH"
[[ -f "$ATTR_GENERATOR" ]] || die "attribute generator is missing: $ATTR_GENERATOR"
[[ -f "$COLLECTOR" ]] || die "result collector is missing: $COLLECTOR"

GENERATE_GT="$(resolve_app generate_groundtruth_multi_attr)"
BUILD_DYNAMIC="$(resolve_app build_dynamic_cell_dsg_index)"
INSERT_QUERY_DYNAMIC="$(resolve_app insert_and_query_dynamic_cell_dsg_index)"

PREFLIGHT="$($PYTHON_EXECUTABLE - "$DATASET_PATH" "$QUERY_PATH" "$RESULT_DIR" \
  "$ATTRS" "$GT_ROOT" "$INDEX_ROOT" "$LOG_DIR" "$REMAINING_ROOT" \
  "$N" "$QUERY_NUM" <<'PY'
import os
import struct
import sys

dataset, query, *rest = sys.argv[1:]
outputs = rest[:6]
n = int(rest[6])
query_num = int(rest[7])

def inspect(path, role):
    try:
        with open(path, "rb") as stream:
            header = stream.read(8)
    except OSError as error:
        raise SystemExit(
            f"dynamic experiment runner error: failed to inspect {role}: {error}"
        )
    if len(header) != 8:
        raise SystemExit(f"dynamic experiment runner error: invalid {role} vector header")
    count, dimension = struct.unpack("<II", header)
    if count == 0 or dimension == 0:
        raise SystemExit(
            f"dynamic experiment runner error: {role} shape must be positive"
        )
    if os.path.getsize(path) != 8 + count * dimension * 4:
        raise SystemExit(
            f"dynamic experiment runner error: {role} vector payload is invalid"
        )
    return count, dimension

point_count, point_dim = inspect(dataset, "dataset")
query_count, query_dim = inspect(query, "query")
if n > point_count:
    raise SystemExit(
        f"dynamic experiment runner error: N exceeds dataset count {point_count}"
    )
if query_num > query_count:
    raise SystemExit(
        f"dynamic experiment runner error: QUERY_NUM exceeds query count {query_count}"
    )
if point_dim != query_dim:
    raise SystemExit("dynamic experiment runner error: point/query dimension mismatch")

for source in (os.path.realpath(dataset), os.path.realpath(query)):
    for output in map(os.path.realpath, outputs):
        try:
            common = os.path.commonpath((source, output))
        except ValueError:
            continue
        if common == source or common == output:
            raise SystemExit(
                "dynamic experiment runner error: unsafe input/output path overlap: "
                f"{source} and {output}"
            )
print(point_count)
print(point_dim)
PY
)" || exit 1
mapfile -t PREFLIGHT_VALUES <<<"$PREFLIGHT"
((${#PREFLIGHT_VALUES[@]} == 2)) || die "internal vector preflight error"
SOURCE_POINT_COUNT="${PREFLIGHT_VALUES[0]}"
POINT_DIM="${PREFLIGHT_VALUES[1]}"

if ((N < SOURCE_POINT_COUNT)); then
  EFFECTIVE_DATASET_PATH="$(normalize_path "$RESULT_DIR/workload/data/${DATASET}_N${N}.bin")"
else
  EFFECTIVE_DATASET_PATH="$DATASET_PATH"
fi

GIT_COMMIT="$(git -C "$ROOT" rev-parse HEAD 2>/dev/null || printf unknown)"
GIT_BRANCH="$(git -C "$ROOT" branch --show-current 2>/dev/null || printf unknown)"
[[ -n "$GIT_BRANCH" ]] || GIT_BRANCH=unknown
STARTED_UTC="$($PYTHON_EXECUTABLE - <<'PY'
from datetime import datetime, timezone
print(datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
PY
)"
RUN_ID="$($PYTHON_EXECUTABLE - "$$" "$RANDOM" <<'PY'
from datetime import datetime, timezone
import sys
print(f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{sys.argv[1]}-{sys.argv[2]}")
PY
)"

ATTEMPT_DIR="$RESULT_DIR/.attempt-$RUN_ID"
RUN_CONFIG_STAGE="$ATTEMPT_DIR/run_config.txt"
LONG_CSV_STAGE="$ATTEMPT_DIR/dynamic_cell_dsg.csv"
SUMMARY_CSV_STAGE="$ATTEMPT_DIR/dynamic_cell_dsg_summary.csv"
RUN_CONFIG_VALUES=(
  git_commit "$GIT_COMMIT"
  git_branch "$GIT_BRANCH"
  build_dir "$BUILD_DIR"
  dataset_path "$EFFECTIVE_DATASET_PATH"
  query_path "$QUERY_PATH"
  attrs_path "$ATTRS"
  gt_root "$GT_ROOT"
  result_dir "$RESULT_DIR"
  index_root "$INDEX_ROOT"
  log_dir "$LOG_DIR"
  remaining_root "$REMAINING_ROOT"
  dataset "$DATASET"
  n "$N"
  attr_dim "$ATTR_DIM"
  seed "$SEED"
  query_num "$QUERY_NUM"
  query_k "$QUERY_K"
  search_ef "$SEARCH_EF"
  candidate_pool_size "$CANDIDATE_POOL_SIZE"
  segments_list "$SEGMENTS_LIST"
  initial_ratios "$INITIAL_RATIOS"
  configurations "$CONFIGURATION_LIST"
  min_cell_size "$MIN_CELL_SIZE"
  dsg_k "$DSG_K"
  dsg_ef_construction "$DSG_EF_CONSTRUCTION"
  dsg_ef_max "$DSG_EF_MAX"
  dsg_alpha "$DSG_ALPHA"
  force_rebuild "$FORCE_REBUILD"
  force_regenerate_workload "$FORCE_REGENERATE_WORKLOAD"
  started_utc "$STARTED_UTC"
)
for ((value_index = 0; value_index < ${#RUN_CONFIG_VALUES[@]}; value_index += 2)); do
  config_key="${RUN_CONFIG_VALUES[$value_index]}"
  config_value="${RUN_CONFIG_VALUES[$((value_index + 1))]}"
  [[ "$config_value" != *"="* ]] || \
    die "run config value cannot contain '=': $config_key"
  [[ "$config_value" != *$'\n'* && "$config_value" != *$'\r'* ]] || \
    die "run config value cannot contain a newline: $config_key"
done

GT_LEAF="$GT_ROOT/$DATASET/A${ATTR_DIM}"
OUTPUT_ROLES=(
  result_dir "$RESULT_DIR"
  attrs_file "$ATTRS"
  attrs_sidecar "${ATTRS}.phase45.config"
  gt_root "$GT_ROOT"
  gt_leaf "$GT_LEAF"
  gt_sidecar "${GT_LEAF}.phase45.config"
  index_root "$INDEX_ROOT"
  remaining_root "$REMAINING_ROOT"
  log_dir "$LOG_DIR"
  run_config "$RUN_CONFIG"
  run_config_attempt "$RUN_CONFIG_STAGE"
  long_csv "$LONG_CSV"
  long_csv_attempt "$LONG_CSV_STAGE"
  summary_csv "$SUMMARY_CSV"
  summary_csv_attempt "$SUMMARY_CSV_STAGE"
)
if [[ "$EFFECTIVE_DATASET_PATH" != "$DATASET_PATH" ]]; then
  OUTPUT_ROLES+=(
    derived_dataset "$EFFECTIVE_DATASET_PATH"
    derived_sidecar "${EFFECTIVE_DATASET_PATH}.phase45.config"
  )
fi
for name in "${CONFIG_NAMES[@]}"; do
  OUTPUT_ROLES+=(
    "index_dir:$name" "$INDEX_ROOT/cell_dsg_${name}"
    "index_sidecar:$name" "$INDEX_ROOT/cell_dsg_${name}.phase45.config"
    "remaining_file:$name" "$REMAINING_ROOT/cell_dsg_${name}_remaining_labels.bin"
    "remaining_sidecar:$name" "$REMAINING_ROOT/cell_dsg_${name}_remaining_labels.bin.phase45.config"
    "build_log:$name" "$LOG_DIR/dynamic_cell_dsg_${name}_build.log"
    "query_log:$name" "$LOG_DIR/dynamic_cell_dsg_${name}_insert_query.log"
  )
done
READ_ONLY_DEPENDENCIES=(
  python_executable "$PYTHON_EXECUTABLE"
  collector "$COLLECTOR"
  attribute_generator "$ATTR_GENERATOR"
  groundtruth_generator "$GENERATE_GT"
  dynamic_builder "$BUILD_DYNAMIC"
  dynamic_insert_query "$INSERT_QUERY_DYNAMIC"
  runner_script "$RUNNER_SCRIPT"
  build_dir "$BUILD_DIR"
  script_source_root "$SCRIPT_SOURCE_ROOT"
)
"$PYTHON_EXECUTABLE" - "${OUTPUT_ROLES[@]}" --read-only-dependencies \
  "${READ_ONLY_DEPENDENCIES[@]}" <<'PY' || exit 1
import os
import sys

arguments = sys.argv[1:]
try:
    separator = arguments.index("--read-only-dependencies")
except ValueError:
    raise SystemExit("dynamic experiment runner error: internal dependency preflight error")
output_arguments = arguments[:separator]
dependency_arguments = arguments[separator + 1:]
if len(output_arguments) % 2 or len(dependency_arguments) % 2:
    raise SystemExit("dynamic experiment runner error: internal output-role preflight error")
roles = list(
    zip(output_arguments[::2], map(os.path.realpath, output_arguments[1::2]))
)
dependencies = list(
    zip(
        dependency_arguments[::2],
        map(os.path.realpath, dependency_arguments[1::2]),
    )
)

def is_ancestor(parent, child):
    try:
        return parent != child and os.path.commonpath((parent, child)) == parent
    except ValueError:
        return False

def allowed_nesting(parent_role, child_role):
    if parent_role == "result_dir":
        return True
    if parent_role == "gt_root" and child_role == "gt_leaf":
        return True
    if parent_role == "gt_root" and child_role == "gt_sidecar":
        return True
    if parent_role == "index_root" and (
        child_role.startswith("index_dir:")
        or child_role.startswith("index_sidecar:")
    ):
        return True
    if parent_role == "remaining_root" and (
        child_role.startswith("remaining_file:")
        or child_role.startswith("remaining_sidecar:")
    ):
        return True
    if parent_role == "log_dir" and (
        child_role.startswith("build_log:") or child_role.startswith("query_log:")
    ):
        return True
    return False

for index, (left_role, left_path) in enumerate(roles):
    for right_role, right_path in roles[index + 1:]:
        if left_path == right_path:
            raise SystemExit(
                "dynamic experiment runner error: output role collision: "
                f"{left_role} and {right_role} resolve to {left_path}"
            )
        if is_ancestor(left_path, right_path):
            parent_role, parent_path = left_role, left_path
            child_role, child_path = right_role, right_path
        elif is_ancestor(right_path, left_path):
            parent_role, parent_path = right_role, right_path
            child_role, child_path = left_role, left_path
        else:
            continue
        if not allowed_nesting(parent_role, child_role):
            raise SystemExit(
                "dynamic experiment runner error: output role collision: "
                f"{parent_role} path {parent_path} contains {child_role} path {child_path}"
            )

for output_role, output_path in roles:
    for dependency_role, dependency_path in dependencies:
        if (
            output_path == dependency_path
            or is_ancestor(output_path, dependency_path)
            or is_ancestor(dependency_path, output_path)
        ):
            raise SystemExit(
                "dynamic experiment runner error: read-only dependency collision: "
                f"output {output_role} path {output_path} conflicts with "
                f"{dependency_role} path {dependency_path}"
            )
PY

mkdir -p "$RESULT_DIR" "$LOG_DIR" "$INDEX_ROOT" "$REMAINING_ROOT" \
  "$ATTEMPT_DIR" \
  "$(dirname "$ATTRS")" "$GT_ROOT" "$(dirname "$EFFECTIVE_DATASET_PATH")"

cleanup_attempt() {
  rm -rf -- "$ATTEMPT_DIR"
}
trap cleanup_attempt EXIT

write_run_config() {
  {
    printf 'git_commit=%s\n' "$GIT_COMMIT"
    printf 'git_branch=%s\n' "$GIT_BRANCH"
    printf 'build_dir=%s\n' "$BUILD_DIR"
    printf 'dataset_path=%s\n' "$EFFECTIVE_DATASET_PATH"
    printf 'query_path=%s\n' "$QUERY_PATH"
    printf 'attrs_path=%s\n' "$ATTRS"
    printf 'gt_root=%s\n' "$GT_ROOT"
    printf 'result_dir=%s\n' "$RESULT_DIR"
    printf 'index_root=%s\n' "$INDEX_ROOT"
    printf 'log_dir=%s\n' "$LOG_DIR"
    printf 'remaining_root=%s\n' "$REMAINING_ROOT"
    printf 'dataset=%s\n' "$DATASET"
    printf 'n=%s\n' "$N"
    printf 'attr_dim=%s\n' "$ATTR_DIM"
    printf 'seed=%s\n' "$SEED"
    printf 'query_num=%s\n' "$QUERY_NUM"
    printf 'query_k=%s\n' "$QUERY_K"
    printf 'search_ef=%s\n' "$SEARCH_EF"
    printf 'candidate_pool_size=%s\n' "$CANDIDATE_POOL_SIZE"
    printf 'segments_list=%s\n' "$SEGMENTS_LIST"
    printf 'initial_ratios=%s\n' "$INITIAL_RATIOS"
    printf 'configurations=%s\n' "$CONFIGURATION_LIST"
    printf 'min_cell_size=%s\n' "$MIN_CELL_SIZE"
    printf 'dsg_k=%s\n' "$DSG_K"
    printf 'dsg_ef_construction=%s\n' "$DSG_EF_CONSTRUCTION"
    printf 'dsg_ef_max=%s\n' "$DSG_EF_MAX"
    printf 'dsg_alpha=%s\n' "$DSG_ALPHA"
    printf 'force_rebuild=%s\n' "$FORCE_REBUILD"
    printf 'force_regenerate_workload=%s\n' "$FORCE_REGENERATE_WORKLOAD"
    printf 'started_utc=%s\n' "$STARTED_UTC"
  } >"$RUN_CONFIG_STAGE"
}
write_run_config

configuration_header() {
  local segment="$1" ratio="$2"
  printf '[runner][config] method=Dynamic-Cell-DSG segments_per_attr=%s initial_ratio=%s search_ef=%s candidate_pool_size=%s query_k=%s min_cell_size=%s seed=%s\n' \
    "$segment" "$ratio" "$SEARCH_EF" "$CANDIDATE_POOL_SIZE" \
    "$QUERY_K" "$MIN_CELL_SIZE" "$SEED"
}

retain_failed_log() {
  local stage_log="$1" formal_log="$2"
  local failed_dir="$LOG_DIR/failed/$RUN_ID"
  mkdir -p "$failed_dir"
  if [[ -f "$stage_log" ]]; then
    mv -- "$stage_log" "$failed_dir/$(basename "$formal_log")"
  fi
}

run_logged_to_stage() {
  local stage_log="$1" formal_log="$2" segment="$3" ratio="$4"
  shift 4
  mkdir -p "$(dirname "$stage_log")"
  configuration_header "$segment" "$ratio" >"$stage_log"
  set +e
  "$@" >>"$stage_log" 2>&1
  local status=$?
  set -e
  if ((status != 0)); then
    retain_failed_log "$stage_log" "$formal_log"
    echo "dynamic experiment runner error: command failed with status $status; failed log: $LOG_DIR/failed/$RUN_ID/$(basename "$formal_log")" >&2
    return "$status"
  fi
}

file_signature() {
  "$PYTHON_EXECUTABLE" - "$1" <<'PY'
import hashlib, os, sys
path = sys.argv[1]
digest = hashlib.sha256()
with open(path, "rb") as stream:
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(block)
stat = os.stat(path)
print(f"{os.path.realpath(path)}|{stat.st_size}|{digest.hexdigest()}")
PY
}

artifact_signature() {
  "$PYTHON_EXECUTABLE" - "$1" "$2" <<'PY'
import hashlib, os, sys
physical_path, logical_path = sys.argv[1:]
digest = hashlib.sha256()
with open(physical_path, "rb") as stream:
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(block)
stat = os.stat(physical_path)
print(f"{os.path.realpath(logical_path)}|{stat.st_size}|{digest.hexdigest()}")
PY
}

directory_content_manifest() {
  "$PYTHON_EXECUTABLE" - "$1" "$2" "$3" <<'PY'
import hashlib
from pathlib import Path
import sys

physical_root = Path(sys.argv[1])
logical_root = Path(sys.argv[2])
key = sys.argv[3]
if not physical_root.is_dir():
    raise SystemExit(1)
entries = []
for path in physical_root.rglob("*"):
    if not path.is_file():
        continue
    relative = path.relative_to(physical_root).as_posix()
    name = path.name
    if (
        name.endswith(".phase45.config")
        or ".runner-tmp." in name
        or ".backup." in name
    ):
        continue
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    logical_path = (logical_root / Path(relative)).resolve()
    entries.append((relative, logical_path.as_posix(), path.stat().st_size, digest.hexdigest()))
for _, logical_path, size, digest in sorted(entries):
    print(f"{key}={logical_path}|{size}|{digest}")
PY
}

manifest_matches() {
  local sidecar="$1" expected="$2"
  [[ -f "$sidecar" ]] || return 1
  printf '%s\n' "$expected" | cmp -s - "$sidecar"
}

publish_artifact_with_sidecar() {
  local stage="$1" final="$2" manifest_text="$3"
  local sidecar="${final}.phase45.config"
  local side_stage="${sidecar}.runner-tmp.$$.$RANDOM"
  local artifact_backup="${final}.backup.$$.$RANDOM"
  local side_backup="${sidecar}.backup.$$.$RANDOM"
  local had_artifact=0 had_sidecar=0

  mkdir -p "$(dirname "$final")"
  printf '%s\n' "$manifest_text" >"$side_stage"
  if [[ -e "$final" ]]; then
    if ! mv -- "$final" "$artifact_backup"; then
      rm -f -- "$side_stage"
      die "failed to back up workload artifact before publication: $final"
    fi
    had_artifact=1
  fi
  if [[ -e "$sidecar" ]]; then
    if ! mv -- "$sidecar" "$side_backup"; then
      ((had_artifact == 0)) || mv -- "$artifact_backup" "$final"
      rm -f -- "$side_stage"
      die "failed to back up workload sidecar before publication: $sidecar"
    fi
    had_sidecar=1
  fi

  if mv -- "$stage" "$final" && mv -- "$side_stage" "$sidecar"; then
    ((had_artifact == 0)) || rm -rf -- "$artifact_backup"
    ((had_sidecar == 0)) || rm -f -- "$side_backup"
    return 0
  fi

  rm -rf -- "$final" "$stage"
  rm -f -- "$sidecar" "$side_stage"
  ((had_artifact == 0)) || mv -- "$artifact_backup" "$final"
  ((had_sidecar == 0)) || mv -- "$side_backup" "$sidecar"
  die "failed to publish workload artifact and sidecar: $final"
}

validate_vector_artifact() {
  "$PYTHON_EXECUTABLE" - "$1" "$2" "$3" <<'PY'
import os
import struct
import sys

path, count_text, dimension_text = sys.argv[1:]
expected = (int(count_text), int(dimension_text))
try:
    with open(path, "rb") as stream:
        header = stream.read(8)
except OSError:
    raise SystemExit(1)
if len(header) != 8 or struct.unpack("<II", header) != expected:
    raise SystemExit(1)
if os.path.getsize(path) != 8 + expected[0] * expected[1] * 4:
    raise SystemExit(1)
PY
}

validate_attr_artifact() {
  "$PYTHON_EXECUTABLE" - "$1" "$2" "$3" <<'PY'
import os
import struct
import sys

path, n_text, attr_dim_text = sys.argv[1:]
n, attr_dim = int(n_text), int(attr_dim_text)
try:
    with open(path, "rb") as stream:
        header = stream.read(20)
except OSError:
    raise SystemExit(1)
if len(header) != 20:
    raise SystemExit(1)
magic, version, count, dimension = struct.unpack("<IIQI", header)
if (magic, version, count, dimension) != (0x41545452, 1, n, attr_dim):
    raise SystemExit(1)
if os.path.getsize(path) != 20 + n * attr_dim * 4:
    raise SystemExit(1)
PY
}

validate_groundtruth_artifact() {
  "$PYTHON_EXECUTABLE" - "$1" "$2" "$3" "$4" "$5" <<'PY'
import os
import struct
import sys
from pathlib import Path

leaf = Path(sys.argv[1])
n, attr_dim, query_num, query_k = map(int, sys.argv[2:])
if not leaf.is_dir():
    raise SystemExit(1)
expected_names = set()
for percent in (1, 2, 4, 8, 16, 32, 64):
    prefix = f"range_{percent:02d}pct_top{query_k}_q{query_num}_N{n}_A{attr_dim}"
    files = (
        (leaf / f"{prefix}_ranges.bin", 0x4D415247, attr_dim, query_num * attr_dim * 2),
        (leaf / f"{prefix}_neighbors.bin", 0x4D414E4E, query_k, query_num * query_k),
    )
    for path, magic, dimension, value_count in files:
        expected_names.add(path.name)
        try:
            with path.open("rb") as stream:
                header = stream.read(16)
        except OSError:
            raise SystemExit(1)
        if len(header) != 16:
            raise SystemExit(1)
        if struct.unpack("<IIII", header) != (magic, 1, query_num, dimension):
            raise SystemExit(1)
        if os.path.getsize(path) != 16 + value_count * 4:
            raise SystemExit(1)
actual_names = {path.name for path in leaf.iterdir() if path.is_file()}
if actual_names != expected_names:
    raise SystemExit(1)
PY
}

validate_partial_index() {
  [[ -d "$1" && -f "$1/meta.bin" && -f "$1/cell_labels.bin" ]]
}

validate_remaining_labels() {
  "$PYTHON_EXECUTABLE" - "$1" "$2" "$3" <<'PY'
import os
import struct
import sys

path, n_text, count_text = sys.argv[1:]
n, expected_count = int(n_text), int(count_text)
try:
    with open(path, "rb") as stream:
        header = stream.read(16)
        payload = stream.read()
except OSError:
    raise SystemExit(1)
if len(header) != 16:
    raise SystemExit(1)
magic, version, count = struct.unpack("<IIQ", header)
if (magic, version, count) != (0x4C424753, 1, expected_count):
    raise SystemExit(1)
if len(payload) != expected_count * 4:
    raise SystemExit(1)
labels = struct.unpack(f"<{expected_count}I", payload) if expected_count else ()
if len(set(labels)) != expected_count or any(label >= n for label in labels):
    raise SystemExit(1)
PY
}

validate_build_log() {
  "$PYTHON_EXECUTABLE" - "$1" "$2" "$3" "$4" "$5" <<'PY'
from decimal import Decimal, InvalidOperation
import math
from pathlib import Path
import re
import sys

log_path, index_path, expected_header, n_text, ratio_text = sys.argv[1:]
try:
    lines = Path(log_path).read_text(encoding="utf-8").splitlines()
except (OSError, UnicodeDecodeError):
    raise SystemExit(1)
if not lines or lines[0] != expected_header:
    raise SystemExit(1)
records = [line for line in lines[1:] if line]
pattern = re.compile(
    r"^\[DynamicCellDSG\]\[Build\] "
    r"BuildTimeMs=(\S+) IndexSizeBytes=(\S+) InitialSize=(\S+) "
    r"RemainingSize=(\S+) TotalCells=(\S+) NonEmptyCells=(\S+) "
    r"DsgCells=(\S+) BruteCells=(\S+) AvgCellSize=(\S+) "
    r"MinCellSize=(\S+) MaxCellSize=(\S+)$"
)
if len(records) != 1:
    raise SystemExit(1)
match = pattern.fullmatch(records[0])
if match is None:
    raise SystemExit(1)
values = match.groups()
try:
    build_time = Decimal(values[0])
    average = Decimal(values[8])
except InvalidOperation:
    raise SystemExit(1)
if not build_time.is_finite() or build_time < 0 or not average.is_finite() or average < 0:
    raise SystemExit(1)
integers = values[1:8] + values[9:11]
if any(re.fullmatch(r"[0-9]+", value) is None for value in integers):
    raise SystemExit(1)
(
    index_size, initial, remaining, total_cells, nonempty_cells,
    dsg_cells, brute_cells, minimum, maximum,
) = map(int, integers)
n = int(n_text)
expected_initial = math.floor(float(Decimal(ratio_text)) * n)
actual_size = sum(path.stat().st_size for path in Path(index_path).rglob("*") if path.is_file())
if index_size != actual_size or initial != expected_initial or remaining != n - expected_initial:
    raise SystemExit(1)
if nonempty_cells > total_cells or dsg_cells + brute_cells != nonempty_cells:
    raise SystemExit(1)
if minimum > maximum:
    raise SystemExit(1)
PY
}

validate_insert_query_log() {
  "$PYTHON_EXECUTABLE" - "$1" "$2" <<'PY'
from decimal import Decimal, InvalidOperation
from pathlib import Path
import re
import sys

log_path, expected_header = sys.argv[1:]
try:
    lines = Path(log_path).read_text(encoding="utf-8").splitlines()
except (OSError, UnicodeDecodeError):
    raise SystemExit(1)
if not lines or lines[0] != expected_header:
    raise SystemExit(1)
records = [line for line in lines[1:] if line]
insert_records = [
    line for line in records if line.startswith("[DynamicCellDSG][Insert] ")
]
query_records = [
    line for line in records if line.startswith("[DynamicCellDSG][Query] ")
]
if len(insert_records) != 1 or len(query_records) != 7:
    raise SystemExit(1)
if len(records) != 8:
    raise SystemExit(1)
ratios = []
for line in query_records:
    match = re.search(r"(?:^| )RangeRatio=([^ ]+)(?: |$)", line)
    if match is None:
        raise SystemExit(1)
    try:
        ratio = Decimal(match.group(1))
    except InvalidOperation:
        raise SystemExit(1)
    if not ratio.is_finite() or ratio != ratio.to_integral_value():
        raise SystemExit(1)
    ratios.append(int(ratio))
if ratios != [1, 2, 4, 8, 16, 32, 64]:
    raise SystemExit(1)
PY
}

validate_result_csv_pair() {
  "$PYTHON_EXECUTABLE" - "$1" "$2" "$3" <<'PY'
import csv
from pathlib import Path
import sys

long_path, wide_path, configuration_count_text = sys.argv[1:]
configuration_count = int(configuration_count_text)
long_columns = (
    "dataset", "N", "attr_dim", "seed", "query_num", "query_k",
    "segments_per_attr", "initial_ratio", "initial_size", "remaining_size",
    "range_ratio", "method", "candidate_pool_size", "search_ef",
    "build_time_ms", "insert_time_ms", "insert_qps", "inserted_count",
    "brute_to_dsg_transition_count", "query_recall", "query_qps",
    "query_latency_ms", "partial_index_size_bytes", "avg_touched_cells",
    "avg_candidate_count", "avg_returned_after_filter",
    "incomplete_query_count",
)
summary_base = (
    "dataset", "N", "attr_dim", "seed", "query_num", "query_k", "method",
    "segments_per_attr", "initial_ratio", "initial_size", "remaining_size",
    "candidate_pool_size", "search_ef", "build_time_ms", "insert_time_ms",
    "insert_qps", "inserted_count", "brute_to_dsg_transition_count",
    "partial_index_size_bytes",
)
summary_columns = summary_base + tuple(
    column
    for percent in (1, 2, 4, 8, 16, 32, 64)
    for column in (
        f"query_recall_{percent}pct", f"query_qps_{percent}pct",
        f"query_latency_ms_{percent}pct", f"incomplete_query_count_{percent}pct",
    )
) + ("incomplete_query_count_total",)

def validate(path_text, expected_columns, expected_rows):
    try:
        with Path(path_text).open(newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            if tuple(reader.fieldnames or ()) != expected_columns:
                raise SystemExit(1)
            if len(list(reader)) != expected_rows:
                raise SystemExit(1)
    except (OSError, UnicodeDecodeError, csv.Error):
        raise SystemExit(1)

validate(long_path, long_columns, configuration_count * 7)
validate(wide_path, summary_columns, configuration_count)
PY
}

publish_result_triplet() {
  local stages=("$RUN_CONFIG_STAGE" "$LONG_CSV_STAGE" "$SUMMARY_CSV_STAGE")
  local finals=("$RUN_CONFIG" "$LONG_CSV" "$SUMMARY_CSV")
  local backups=(
    "$RESULT_DIR/.run_config.backup-$RUN_ID"
    "$RESULT_DIR/.dynamic_cell_dsg.backup-$RUN_ID.csv"
    "$RESULT_DIR/.dynamic_cell_dsg_summary.backup-$RUN_ID.csv"
  )
  local had=(0 0 0) installed=(0 0 0)
  local index status=0

  for index in 0 1 2; do
    if [[ -e "${finals[$index]}" ]]; then
      if mv -- "${finals[$index]}" "${backups[$index]}"; then
        had[$index]=1
      else
        status=$?
        break
      fi
    fi
  done

  if ((status == 0)); then
    for index in 0 1 2; do
      if mv -- "${stages[$index]}" "${finals[$index]}"; then
        installed[$index]=1
      else
        status=$?
        break
      fi
      if ((index == 0)) && [[ -n "$PHASE45_RUNNER_TEST_TRIPLET_PUBLISH_HOOK" ]]; then
        if "$PHASE45_RUNNER_TEST_TRIPLET_PUBLISH_HOOK"; then
          :
        else
          status=$?
          break
        fi
      fi
    done
  fi

  if ((status == 0)); then
    for index in 0 1 2; do
      ((had[$index] == 0)) || rm -f -- "${backups[$index]}"
    done
    return 0
  fi

  for index in 2 1 0; do
    ((installed[$index] == 0)) || rm -f -- "${finals[$index]}"
    if ((had[$index] == 1)) && [[ -e "${backups[$index]}" ]]; then
      mv -- "${backups[$index]}" "${finals[$index]}" || true
    fi
  done
  return "$status"
}

publish_partial_artifact_group() {
  local stage_index="$1" final_index="$2" stage_remaining="$3" final_remaining="$4"
  local stage_log="$5" final_log="$6" manifest_text="$7"
  local index_sidecar="${final_index}.phase45.config"
  local remaining_sidecar="${final_remaining}.phase45.config"
  local index_side_stage="${index_sidecar}.runner-tmp.$$.$RANDOM"
  local remaining_side_stage="${remaining_sidecar}.runner-tmp.$$.$RANDOM"
  local index_backup="${final_index}.backup.$$.$RANDOM"
  local remaining_backup="${final_remaining}.backup.$$.$RANDOM"
  local index_side_backup="${index_sidecar}.backup.$$.$RANDOM"
  local remaining_side_backup="${remaining_sidecar}.backup.$$.$RANDOM"
  local log_backup="${final_log}.backup.$$.$RANDOM"
  local had_index=0 had_remaining=0 had_index_side=0 had_remaining_side=0 had_log=0
  local status=0 publication_started=0 log_published=0

  printf '%s\n' "$manifest_text" >"$index_side_stage"
  printf '%s\n' "$manifest_text" >"$remaining_side_stage"

  if [[ -e "$final_index" ]]; then
    if mv -- "$final_index" "$index_backup"; then had_index=1; else status=$?; fi
  fi
  if ((status == 0)) && [[ -e "$final_remaining" ]]; then
    if mv -- "$final_remaining" "$remaining_backup"; then had_remaining=1; else status=$?; fi
  fi
  if ((status == 0)) && [[ -e "$index_sidecar" ]]; then
    if mv -- "$index_sidecar" "$index_side_backup"; then had_index_side=1; else status=$?; fi
  fi
  if ((status == 0)) && [[ -e "$remaining_sidecar" ]]; then
    if mv -- "$remaining_sidecar" "$remaining_side_backup"; then had_remaining_side=1; else status=$?; fi
  fi
  if ((status == 0)) && [[ -e "$final_log" ]]; then
    if mv -- "$final_log" "$log_backup"; then had_log=1; else status=$?; fi
  fi

  if ((status == 0)); then
    publication_started=1
    if mv -- "$stage_index" "$final_index"; then :; else status=$?; fi
  fi
  if ((status == 0)); then
    if mv -- "$index_side_stage" "$index_sidecar"; then :; else status=$?; fi
  fi
  if ((status == 0)) && [[ -n "$PHASE45_RUNNER_TEST_PAIR_PUBLISH_HOOK" ]]; then
    if "$PHASE45_RUNNER_TEST_PAIR_PUBLISH_HOOK" "$final_index" "$final_remaining"; then
      :
    else
      status=$?
    fi
  fi
  if ((status == 0)); then
    if mv -- "$stage_remaining" "$final_remaining"; then :; else status=$?; fi
  fi
  if ((status == 0)); then
    if mv -- "$remaining_side_stage" "$remaining_sidecar"; then :; else status=$?; fi
  fi
  if ((status == 0)); then
    if mv -- "$stage_log" "$final_log"; then log_published=1; else status=$?; fi
  fi

  if ((status == 0)); then
    ((had_index == 0)) || rm -rf -- "$index_backup"
    ((had_remaining == 0)) || rm -f -- "$remaining_backup"
    ((had_index_side == 0)) || rm -f -- "$index_side_backup"
    ((had_remaining_side == 0)) || rm -f -- "$remaining_side_backup"
    ((had_log == 0)) || rm -f -- "$log_backup"
    return 0
  fi

  local failed_dir="$LOG_DIR/failed/$RUN_ID"
  mkdir -p "$failed_dir"
  if ((log_published == 1)); then
    mv -- "$final_log" "$failed_dir/$(basename "$final_log")" || true
  elif [[ -f "$stage_log" ]]; then
    mv -- "$stage_log" "$failed_dir/$(basename "$final_log")" || true
  fi
  if ((publication_started == 1)); then
    rm -rf -- "$final_index"
    rm -f -- "$final_remaining" "$index_sidecar" "$remaining_sidecar" "$final_log"
  fi
  rm -rf -- "$stage_index"
  rm -f -- "$stage_remaining" "$index_side_stage" "$remaining_side_stage"
  ((had_index == 0)) || mv -- "$index_backup" "$final_index"
  ((had_remaining == 0)) || mv -- "$remaining_backup" "$final_remaining"
  ((had_index_side == 0)) || mv -- "$index_side_backup" "$index_sidecar"
  ((had_remaining_side == 0)) || mv -- "$remaining_side_backup" "$remaining_sidecar"
  ((had_log == 0)) || mv -- "$log_backup" "$final_log"
  return 1
}

SOURCE_SIGNATURE="$(file_signature "$DATASET_PATH")"
QUERY_SIGNATURE="$(file_signature "$QUERY_PATH")"

if [[ "$EFFECTIVE_DATASET_PATH" != "$DATASET_PATH" ]]; then
  if [[ "$FORCE_REGENERATE_WORKLOAD" == "0" ]]; then
    [[ -f "$EFFECTIVE_DATASET_PATH" ]] || \
      die "derived dataset workload is missing; set FORCE_REGENERATE_WORKLOAD=1"
    [[ -f "${EFFECTIVE_DATASET_PATH}.phase45.config" ]] || \
      die "derived dataset workload sidecar is missing; set FORCE_REGENERATE_WORKLOAD=1"
    validate_vector_artifact "$EFFECTIVE_DATASET_PATH" "$N" "$POINT_DIM" || \
      die "derived dataset workload is incomplete; set FORCE_REGENERATE_WORKLOAD=1"
    DERIVED_MANIFEST=$(printf 'kind=derived_dataset\nsource=%s\nn=%s\nversion=vector_prefix_v1\nartifact=%s' \
      "$SOURCE_SIGNATURE" "$N" \
      "$(artifact_signature "$EFFECTIVE_DATASET_PATH" "$EFFECTIVE_DATASET_PATH")")
    manifest_matches "${EFFECTIVE_DATASET_PATH}.phase45.config" "$DERIVED_MANIFEST" || \
      die "derived dataset workload sidecar does not match; set FORCE_REGENERATE_WORKLOAD=1"
  else
    derived_stage="${EFFECTIVE_DATASET_PATH}.runner-tmp.$$.$RANDOM"
    "$PYTHON_EXECUTABLE" - "$DATASET_PATH" "$derived_stage" "$N" <<'PY'
import os
import struct
import sys

source, output, n_text = sys.argv[1:]
n = int(n_text)
with open(source, "rb") as stream:
    _, dimension = struct.unpack("<II", stream.read(8))
    payload = stream.read(n * dimension * 4)
if len(payload) != n * dimension * 4:
    raise SystemExit("source dataset is truncated")
with open(output, "wb") as stream:
    stream.write(struct.pack("<II", n, dimension))
    stream.write(payload)
    stream.flush()
    os.fsync(stream.fileno())
PY
    validate_vector_artifact "$derived_stage" "$N" "$POINT_DIM" || \
      die "generated derived dataset workload is incomplete"
    DERIVED_MANIFEST=$(printf 'kind=derived_dataset\nsource=%s\nn=%s\nversion=vector_prefix_v1\nartifact=%s' \
      "$SOURCE_SIGNATURE" "$N" \
      "$(artifact_signature "$derived_stage" "$EFFECTIVE_DATASET_PATH")")
    publish_artifact_with_sidecar "$derived_stage" "$EFFECTIVE_DATASET_PATH" \
      "$DERIVED_MANIFEST"
  fi
fi

DATA_SIGNATURE="$(file_signature "$EFFECTIVE_DATASET_PATH")"
if [[ "$FORCE_REGENERATE_WORKLOAD" == "0" ]]; then
  [[ -f "$ATTRS" ]] || die "ATTR workload is missing; set FORCE_REGENERATE_WORKLOAD=1"
  [[ -f "${ATTRS}.phase45.config" ]] || \
    die "ATTR workload sidecar is missing; set FORCE_REGENERATE_WORKLOAD=1"
  validate_attr_artifact "$ATTRS" "$N" "$ATTR_DIM" || \
    die "ATTR workload is incomplete; set FORCE_REGENERATE_WORKLOAD=1"
  ATTR_MANIFEST=$(printf 'kind=attributes\ndata=%s\nn=%s\nattr_dim=%s\nseed=%s\nvalue_max=%s\nversion=generate_synthetic_attrs_v1\nartifact=%s' \
    "$DATA_SIGNATURE" "$N" "$ATTR_DIM" "$SEED" "$((N - 1))" \
    "$(artifact_signature "$ATTRS" "$ATTRS")")
  manifest_matches "${ATTRS}.phase45.config" "$ATTR_MANIFEST" || \
    die "ATTR workload sidecar does not match; set FORCE_REGENERATE_WORKLOAD=1"
else
  attr_stage="${ATTRS}.runner-tmp.$$.$RANDOM"
  "$PYTHON_EXECUTABLE" "$ATTR_GENERATOR" --N "$N" --attr-dim "$ATTR_DIM" \
    --seed "$SEED" --value-max "$((N - 1))" --output "$attr_stage"
  validate_attr_artifact "$attr_stage" "$N" "$ATTR_DIM" || \
    die "generated ATTR workload is incomplete"
  ATTR_MANIFEST=$(printf 'kind=attributes\ndata=%s\nn=%s\nattr_dim=%s\nseed=%s\nvalue_max=%s\nversion=generate_synthetic_attrs_v1\nartifact=%s' \
    "$DATA_SIGNATURE" "$N" "$ATTR_DIM" "$SEED" "$((N - 1))" \
    "$(artifact_signature "$attr_stage" "$ATTRS")")
  publish_artifact_with_sidecar "$attr_stage" "$ATTRS" "$ATTR_MANIFEST"
fi

ATTR_SIGNATURE="$(file_signature "$ATTRS")"
if [[ "$FORCE_REGENERATE_WORKLOAD" == "0" ]]; then
  [[ -d "$GT_LEAF" ]] || die "MARG/MANN workload is missing; set FORCE_REGENERATE_WORKLOAD=1"
  [[ -f "${GT_LEAF}.phase45.config" ]] || \
    die "MARG/MANN workload sidecar is missing; set FORCE_REGENERATE_WORKLOAD=1"
  validate_groundtruth_artifact "$GT_LEAF" "$N" "$ATTR_DIM" "$QUERY_NUM" "$QUERY_K" || \
    die "MARG/MANN workload is incomplete; set FORCE_REGENERATE_WORKLOAD=1"
  GT_MANIFEST=$(printf 'kind=groundtruth\ndata=%s\nquery=%s\nattrs=%s\nn=%s\nattr_dim=%s\nseed=%s\nquery_num=%s\nquery_k=%s\nratios=0.01,0.02,0.04,0.08,0.16,0.32,0.64\nversion=multi_attribute_groundtruth_v1\n%s' \
    "$DATA_SIGNATURE" "$QUERY_SIGNATURE" "$ATTR_SIGNATURE" "$N" "$ATTR_DIM" \
    "$SEED" "$QUERY_NUM" "$QUERY_K" \
    "$(directory_content_manifest "$GT_LEAF" "$GT_LEAF" artifact_file)")
  manifest_matches "${GT_LEAF}.phase45.config" "$GT_MANIFEST" || \
    die "MARG/MANN workload sidecar does not match; set FORCE_REGENERATE_WORKLOAD=1"
else
  gt_stage_root="${GT_ROOT}.runner-tmp.$$.$RANDOM"
  rm -rf -- "$gt_stage_root"
  mkdir -p "$gt_stage_root"
  "$GENERATE_GT" -dataset "$DATASET" -N "$N" \
    -dataset_path "$EFFECTIVE_DATASET_PATH" -query_path "$QUERY_PATH" \
    -attrs_path "$ATTRS" -attr_dim "$ATTR_DIM" -query_num "$QUERY_NUM" \
    -query_k "$QUERY_K" -groundtruth_root "$gt_stage_root" -seed "$SEED"
  gt_stage_leaf="$gt_stage_root/$DATASET/A${ATTR_DIM}"
  validate_groundtruth_artifact "$gt_stage_leaf" "$N" "$ATTR_DIM" "$QUERY_NUM" "$QUERY_K" || \
    die "generated MARG/MANN workload is incomplete"
  GT_MANIFEST=$(printf 'kind=groundtruth\ndata=%s\nquery=%s\nattrs=%s\nn=%s\nattr_dim=%s\nseed=%s\nquery_num=%s\nquery_k=%s\nratios=0.01,0.02,0.04,0.08,0.16,0.32,0.64\nversion=multi_attribute_groundtruth_v1\n%s' \
    "$DATA_SIGNATURE" "$QUERY_SIGNATURE" "$ATTR_SIGNATURE" "$N" "$ATTR_DIM" \
    "$SEED" "$QUERY_NUM" "$QUERY_K" \
    "$(directory_content_manifest "$gt_stage_leaf" "$GT_LEAF" artifact_file)")
  publish_artifact_with_sidecar "$gt_stage_leaf" "$GT_LEAF" "$GT_MANIFEST"
  rm -rf -- "$gt_stage_root"
fi

for segment_index in "${!SEGMENTS[@]}"; do
  segment="${SEGMENTS[$segment_index]}"
  for ratio_index in "${!RATIOS[@]}"; do
    ratio="${RATIOS[$ratio_index]}"
    name="s${segment}_${RATIO_NAMES[$ratio_index]}"
    index_dir="$INDEX_ROOT/cell_dsg_${name}"
    remaining_path="$REMAINING_ROOT/cell_dsg_${name}_remaining_labels.bin"
    build_log="$LOG_DIR/dynamic_cell_dsg_${name}_build.log"
    query_log="$LOG_DIR/dynamic_cell_dsg_${name}_insert_query.log"
    build_stage="${build_log}.runner-tmp.$$.$RANDOM"
    query_stage="${query_log}.runner-tmp.$$.$RANDOM"
    index_sidecar="${index_dir}.phase45.config"
    remaining_sidecar="${remaining_path}.phase45.config"
    expected_header="$(configuration_header "$segment" "$ratio")"
    expected_initial="$($PYTHON_EXECUTABLE - "$N" "$ratio" <<'PY'
from decimal import Decimal
import math
import sys
print(math.floor(float(Decimal(sys.argv[2])) * int(sys.argv[1])))
PY
)"
    expected_remaining=$((N - expected_initial))
    PARTIAL_MANIFEST_BASE=$(printf 'kind=dynamic_cell_dsg_partial\ndata=%s\nattrs=%s\nn=%s\nattr_dim=%s\nseed=%s\nconfiguration=%s\nsegments_per_attr=%s\ninitial_ratio=%s\nmin_cell_size=%s\ndsg_k=%s\ndsg_ef_construction=%s\ndsg_ef_max=%s\ndsg_alpha=%s\nmetadata_version=2\ncell_labels_version=1\nremaining_labels_version=1' \
      "$DATA_SIGNATURE" "$ATTR_SIGNATURE" "$N" "$ATTR_DIM" "$SEED" "$name" \
      "$segment" "$ratio" "$MIN_CELL_SIZE" "$DSG_K" "$DSG_EF_CONSTRUCTION" \
      "$DSG_EF_MAX" "$DSG_ALPHA")

    if [[ "$FORCE_REBUILD" == "0" ]]; then
      [[ -d "$index_dir" && -f "$remaining_path" ]] || \
        die "partial index/remaining pair is incomplete; set FORCE_REBUILD=1"
      [[ -f "$index_sidecar" && -f "$remaining_sidecar" ]] || \
        die "partial index/remaining pair sidecar is missing; set FORCE_REBUILD=1"
      cmp -s -- "$index_sidecar" "$remaining_sidecar" || \
        die "partial index/remaining pair sidecars are not identical; set FORCE_REBUILD=1"
      [[ -f "$build_log" ]] || die "partial index build log is missing; set FORCE_REBUILD=1"
      validate_partial_index "$index_dir" || \
        die "partial index structure is incomplete; set FORCE_REBUILD=1"
      validate_remaining_labels "$remaining_path" "$N" "$expected_remaining" || \
        die "remaining-label artifact is malformed; set FORCE_REBUILD=1"
      validate_build_log "$build_log" "$index_dir" "$expected_header" "$N" "$ratio" || \
        die "partial index build log is malformed or mismatched; set FORCE_REBUILD=1"
      PARTIAL_MANIFEST=$(printf '%s\n%s\nremaining=%s\nbuild_log=%s' \
        "$PARTIAL_MANIFEST_BASE" \
        "$(directory_content_manifest "$index_dir" "$index_dir" index_file)" \
        "$(artifact_signature "$remaining_path" "$remaining_path")" \
        "$(artifact_signature "$build_log" "$build_log")")
      manifest_matches "$index_sidecar" "$PARTIAL_MANIFEST" || \
        die "partial index/remaining pair sidecar does not match; set FORCE_REBUILD=1"
    else
      index_stage="${index_dir}.runner-tmp.$$.$RANDOM"
      remaining_stage="${remaining_path}.runner-tmp.$$.$RANDOM"
      rm -rf -- "$index_stage"
      rm -f -- "$remaining_stage" "$build_stage"
      run_logged_to_stage "$build_stage" "$build_log" "$segment" "$ratio" "$BUILD_DYNAMIC" \
        -dataset "$DATASET" -N "$N" -dataset_path "$EFFECTIVE_DATASET_PATH" \
        -query_path "$QUERY_PATH" -attrs_path "$ATTRS" -attr_dim "$ATTR_DIM" \
        -segments_per_attr "$segment" -index_dir "$index_stage" \
        -remaining_labels_path "$remaining_stage" -initial_ratio "$ratio" \
        -k "$DSG_K" -ef_construction "$DSG_EF_CONSTRUCTION" \
        -ef_max "$DSG_EF_MAX" -alpha "$DSG_ALPHA" \
        -min_cell_size "$MIN_CELL_SIZE" -seed "$SEED"
      if ! validate_partial_index "$index_stage"; then
        retain_failed_log "$build_stage" "$build_log"
        rm -rf -- "$index_stage"
        rm -f -- "$remaining_stage"
        die "builder produced an incomplete partial index"
      fi
      if ! validate_remaining_labels "$remaining_stage" "$N" "$expected_remaining"; then
        retain_failed_log "$build_stage" "$build_log"
        rm -rf -- "$index_stage"
        rm -f -- "$remaining_stage"
        die "builder produced malformed remaining labels"
      fi
      if ! validate_build_log "$build_stage" "$index_stage" "$expected_header" "$N" "$ratio"; then
        retain_failed_log "$build_stage" "$build_log"
        rm -rf -- "$index_stage"
        rm -f -- "$remaining_stage"
        die "builder produced a malformed build log"
      fi
      PARTIAL_MANIFEST=$(printf '%s\n%s\nremaining=%s\nbuild_log=%s' \
        "$PARTIAL_MANIFEST_BASE" \
        "$(directory_content_manifest "$index_stage" "$index_dir" index_file)" \
        "$(artifact_signature "$remaining_stage" "$remaining_path")" \
        "$(artifact_signature "$build_stage" "$build_log")")
      if ! publish_partial_artifact_group \
          "$index_stage" "$index_dir" "$remaining_stage" "$remaining_path" \
          "$build_stage" "$build_log" "$PARTIAL_MANIFEST"; then
        die "failed to publish partial index/remaining artifact group"
      fi
    fi

    run_logged_to_stage "$query_stage" "$query_log" "$segment" "$ratio" \
      "$INSERT_QUERY_DYNAMIC" -dataset "$DATASET" -N "$N" \
      -dataset_path "$EFFECTIVE_DATASET_PATH" -query_path "$QUERY_PATH" \
      -attrs_path "$ATTRS" -attr_dim "$ATTR_DIM" \
      -segments_per_attr "$segment" -index_dir "$index_dir" \
      -remaining_labels_path "$remaining_path" -groundtruth_root "$GT_ROOT" \
      -query_num "$QUERY_NUM" -query_k "$QUERY_K" -search_ef "$SEARCH_EF" \
      -candidate_pool_size "$CANDIDATE_POOL_SIZE"
    if ! validate_insert_query_log "$query_stage" "$expected_header"; then
      retain_failed_log "$query_stage" "$query_log"
      die "insert/query command produced a malformed log; failed log: $LOG_DIR/failed/$RUN_ID/$(basename "$query_log")"
    fi
    mv -f -- "$query_stage" "$query_log"
  done
done

set +e
"$PYTHON_EXECUTABLE" "$COLLECTOR" --config "$RUN_CONFIG_STAGE" \
  --log-dir "$LOG_DIR" --long-csv "$LONG_CSV_STAGE" \
  --summary-csv "$SUMMARY_CSV_STAGE"
collector_status=$?
set -e
if ((collector_status != 0)); then
  die "collector failed with status $collector_status; formal result triplet was not changed"
fi
validate_result_csv_pair "$LONG_CSV_STAGE" "$SUMMARY_CSV_STAGE" \
  "${#CONFIG_NAMES[@]}" || die "collector produced malformed staged CSV output"
publish_result_triplet || die "failed to publish run config and CSV result triplet"
trap - EXIT
rm -rf -- "$ATTEMPT_DIR"
echo "Dynamic Cell-DSG experiment complete: $RESULT_DIR"
