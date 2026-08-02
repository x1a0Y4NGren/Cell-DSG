#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BUILD_DIR="${BUILD_DIR:-$ROOT/build-phase3}"
PYTHON="${PYTHON:-python3}"
N="${N:-64}"
ATTR_DIM="${ATTR_DIM:-3}"
SEED="${SEED:-2025}"
QUERY_NUM="${QUERY_NUM:-8}"
QUERY_K="${QUERY_K:-3}"
SEARCH_EF="${SEARCH_EF:-32}"
CANDIDATE_POOL_SIZE="${CANDIDATE_POOL_SIZE:-16}"
SEGMENTS_LIST="${SEGMENTS_LIST:-2 4}"
MIN_CELL_SIZE="${MIN_CELL_SIZE:-8}"
DSG_K="${DSG_K:-8}"
EF_CONSTRUCTION="${EF_CONSTRUCTION:-32}"
EF_MAX="${EF_MAX:-64}"
ALPHA="${ALPHA:-1.2}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$ROOT/groundtruth/multi_attr/phase3_seed${SEED}}"

if [[ -z "${SOURCE_DATA+x}" ]]; then
  SOURCE_DATA="$ROOT/data/toy/data.bin"
fi
if [[ -z "${QUERY_PATH+x}" ]]; then
  QUERY_PATH="$ROOT/data/toy/query.bin"
fi

DERIVED_DATA="${DERIVED_DATA:-$OUTPUT_ROOT/data/toy_N${N}_data.bin}"
ATTRS="${ATTRS:-$OUTPUT_ROOT/attributes/toy_N${N}_A${ATTR_DIM}_seed${SEED}.bin}"
GT_ROOT="${GT_ROOT:-$OUTPUT_ROOT/groundtruth}"
INDEX_ROOT="${INDEX_ROOT:-$OUTPUT_ROOT/indexes}"

require_positive_integer() {
  local name="$1"
  local value="$2"
  if [[ ! "$value" =~ ^[1-9][0-9]*$ ]]; then
    echo "$name must be a positive integer" >&2
    exit 1
  fi
}

for numeric in N ATTR_DIM QUERY_NUM QUERY_K SEARCH_EF CANDIDATE_POOL_SIZE \
  MIN_CELL_SIZE DSG_K EF_CONSTRUCTION EF_MAX; do
  require_positive_integer "$numeric" "${!numeric}"
done
if [[ ! "$SEED" =~ ^[0-9]+$ ]]; then
  echo "SEED must be a non-negative integer" >&2
  exit 1
fi
if [[ "$ATTR_DIM" -lt 2 ]]; then
  echo "ATTR_DIM must be at least 2" >&2
  exit 1
fi
if ((QUERY_K > CANDIDATE_POOL_SIZE || CANDIDATE_POOL_SIZE > N)); then
  echo "QUERY_K must be at most CANDIDATE_POOL_SIZE, which must be at most N" >&2
  exit 1
fi

read -r -a SEGMENTS <<<"$SEGMENTS_LIST"
if ((${#SEGMENTS[@]} == 0)); then
  echo "SEGMENTS_LIST must contain at least one segment count" >&2
  exit 1
fi
declare -A SEEN_SEGMENTS=()
for segments in "${SEGMENTS[@]}"; do
  require_positive_integer "segment count" "$segments"
  if [[ -n "${SEEN_SEGMENTS[$segments]+x}" ]]; then
    echo "SEGMENTS_LIST contains duplicate segment count: $segments" >&2
    exit 1
  fi
  SEEN_SEGMENTS[$segments]=1
done

if ! command -v "$PYTHON" >/dev/null 2>&1; then
  echo "Python interpreter not found: $PYTHON" >&2
  exit 1
fi
PYTHON_EXECUTABLE="$(command -v "$PYTHON")"
ATTR_GENERATOR="$ROOT/scripts/multi_attr/generate_synthetic_attrs.py"
GENERATE_GT="$BUILD_DIR/generate_groundtruth_multi_attr"
BUILD_CELL_DSG="$BUILD_DIR/build_cell_dsg_index"
QUERY_CELL_DSG="$BUILD_DIR/query_cell_dsg_index"
if [[ -x "$BUILD_DIR/apps/generate_groundtruth_multi_attr" ]]; then
  GENERATE_GT="$BUILD_DIR/apps/generate_groundtruth_multi_attr"
  BUILD_CELL_DSG="$BUILD_DIR/apps/build_cell_dsg_index"
  QUERY_CELL_DSG="$BUILD_DIR/apps/query_cell_dsg_index"
fi
for path in "$SOURCE_DATA" "$QUERY_PATH" "$ATTR_GENERATOR"; do
  if [[ ! -f "$path" ]]; then
    echo "required input file is missing: $path" >&2
    exit 1
  fi
done
for executable in "$GENERATE_GT" "$BUILD_CELL_DSG" "$QUERY_CELL_DSG"; do
  if [[ ! -x "$executable" ]]; then
    echo "required executable is missing or not executable: $executable" >&2
    exit 1
  fi
done

INDEX_DIRS=()
for segments in "${SEGMENTS[@]}"; do
  INDEX_DIRS+=("$INDEX_ROOT/cell_dsg_s${segments}")
done

PREFLIGHT_ARGS=(
  "$SOURCE_DATA" "$QUERY_PATH" "$OUTPUT_ROOT" "$DERIVED_DATA" "$ATTRS" "$GT_ROOT"
  "$N" "$QUERY_NUM" "${INDEX_DIRS[@]}"
)
NORMALIZED="$("$PYTHON_EXECUTABLE" - "${PREFLIGHT_ARGS[@]}" <<'PY'
import os
import struct
import sys

source, query, output_root, derived, attrs, gt_root, n_text, query_num_text, *indexes = sys.argv[1:]


def normalize(path):
    if "\n" in path or "\r" in path:
        raise SystemExit("runner paths must not contain newlines")
    return os.path.realpath(os.path.abspath(path))


def inspect(path, role):
    try:
        with open(path, "rb") as stream:
            header = stream.read(8)
    except OSError as error:
        raise SystemExit(f"failed to inspect {role} vector file: {error}")
    if len(header) != 8:
        raise SystemExit(f"invalid {role} vector header")
    count, dimension = struct.unpack("<II", header)
    if count == 0 or dimension == 0:
        raise SystemExit(f"{role} vector shape must be positive")
    if os.path.getsize(path) != 8 + count * dimension * 4:
        raise SystemExit(f"{role} vector payload does not match its shape")
    return count, dimension


def overlaps(left, right):
    try:
        common = os.path.commonpath((left, right))
    except ValueError:
        return False
    return common == left or common == right


source, query, output_root, derived, attrs, gt_root, *indexes = map(
    normalize, (source, query, output_root, derived, attrs, gt_root, *indexes)
)
point_count, point_dim = inspect(source, "point")
query_count, query_dim = inspect(query, "query")
n = int(n_text)
query_num = int(query_num_text)
if n > point_count:
    raise SystemExit(f"N exceeds point vector count {point_count}")
if query_num > query_count:
    raise SystemExit(f"QUERY_NUM exceeds query vector count {query_count}")
if point_dim != query_dim:
    raise SystemExit("point/query vector dimension mismatch")

inputs = {"SOURCE_DATA": source, "QUERY_PATH": query}
outputs = {
    "OUTPUT_ROOT": output_root,
    "DERIVED_DATA": derived,
    "ATTRS": attrs,
    "GT_ROOT": gt_root,
}
outputs.update({f"INDEX_{i}": path for i, path in enumerate(indexes)})
for input_name, input_path in inputs.items():
    for output_name, output_path in outputs.items():
        if overlaps(input_path, output_path):
            raise SystemExit(
                f"path collision: {input_name} and {output_name} overlap"
            )
items = [(name, path) for name, path in outputs.items() if name != "OUTPUT_ROOT"]
for i, (left_name, left_path) in enumerate(items):
    for right_name, right_path in items[i + 1:]:
        if overlaps(left_path, right_path):
            raise SystemExit(
                f"path collision: {left_name} and {right_name} overlap"
            )
for path in (source, query, output_root, derived, attrs, gt_root, *indexes):
    print(path)
PY
)"
mapfile -t NORMALIZED_PATHS <<<"$NORMALIZED"
EXPECTED_PATHS=$((6 + ${#SEGMENTS[@]}))
if ((${#NORMALIZED_PATHS[@]} != EXPECTED_PATHS)); then
  echo "internal error: runner path preflight returned unexpected output" >&2
  exit 1
fi
SOURCE_DATA="${NORMALIZED_PATHS[0]}"
QUERY_PATH="${NORMALIZED_PATHS[1]}"
OUTPUT_ROOT="${NORMALIZED_PATHS[2]}"
DERIVED_DATA="${NORMALIZED_PATHS[3]}"
ATTRS="${NORMALIZED_PATHS[4]}"
GT_ROOT="${NORMALIZED_PATHS[5]}"
INDEX_DIRS=("${NORMALIZED_PATHS[@]:6}")

CREATED_DIRS=()
EARLY_STAGE_PATHS=()
early_cleanup() {
  local i stage
  set +e
  for stage in "${EARLY_STAGE_PATHS[@]}"; do
    [[ -e "$stage" ]] && rm -rf -- "$stage"
  done
  for ((i = ${#CREATED_DIRS[@]} - 1; i >= 0; --i)); do
    rmdir -- "${CREATED_DIRS[i]}" 2>/dev/null || true
  done
}
trap early_cleanup EXIT
trap 'exit 130' HUP INT TERM

ensure_parent() {
  local directory cursor parent i
  local missing=()
  directory="$(dirname "$1")"
  cursor="$directory"
  while [[ ! -e "$cursor" ]]; do
    missing+=("$cursor")
    parent="$(dirname "$cursor")"
    [[ "$parent" != "$cursor" ]] || break
    cursor="$parent"
  done
  if [[ ! -d "$cursor" ]]; then
    echo "output parent path is not a directory: $cursor" >&2
    exit 1
  fi
  for ((i = ${#missing[@]} - 1; i >= 0; --i)); do
    mkdir -- "${missing[i]}"
    CREATED_DIRS+=("${missing[i]}")
  done
}
ensure_parent "$DERIVED_DATA"
ensure_parent "$ATTRS"
ensure_parent "$GT_ROOT"
for index_dir in "${INDEX_DIRS[@]}"; do
  ensure_parent "$index_dir"
done

DERIVED_STAGE="$(mktemp "${DERIVED_DATA}.runner-tmp.XXXXXX")"
EARLY_STAGE_PATHS+=("$DERIVED_STAGE")
ATTRS_STAGE="$(mktemp "${ATTRS}.runner-tmp.XXXXXX")"
EARLY_STAGE_PATHS+=("$ATTRS_STAGE")
GT_STAGE="$(mktemp -d "${GT_ROOT}.runner-tmp.XXXXXX")"
EARLY_STAGE_PATHS+=("$GT_STAGE")
INDEX_STAGES=()
for index_dir in "${INDEX_DIRS[@]}"; do
  stage="$(mktemp -d "${index_dir}.runner-tmp.XXXXXX")"
  rmdir -- "$stage"
  INDEX_STAGES+=("$stage")
  EARLY_STAGE_PATHS+=("$stage")
done

FINAL_TARGETS=("$DERIVED_DATA" "$ATTRS" "$GT_ROOT" "${INDEX_DIRS[@]}")
STAGE_TARGETS=("$DERIVED_STAGE" "$ATTRS_STAGE" "$GT_STAGE" "${INDEX_STAGES[@]}")
BACKUPS=()
INSTALLED=()
PUBLISHING=0
COMMITTED=0

cleanup() {
  local i final backup stage rollback_failed=0
  set +e
  if ((PUBLISHING)); then
    for ((i = ${#FINAL_TARGETS[@]} - 1; i >= 0; --i)); do
      final="${FINAL_TARGETS[i]}"
      backup="${BACKUPS[i]:-}"
      if [[ "${INSTALLED[i]:-0}" == "1" && -e "$final" ]]; then
        if ! rm -rf -- "$final"; then
          echo "rollback failed to remove staged publication: $final" >&2
          rollback_failed=1
          continue
        fi
      fi
      if [[ -n "$backup" && -e "$backup" ]]; then
        if ! mv -- "$backup" "$final"; then
          echo "rollback failed; old artifact remains at: $backup" >&2
          rollback_failed=1
        fi
      fi
    done
  fi
  for stage in "${STAGE_TARGETS[@]}"; do
    [[ -e "$stage" ]] && rm -rf -- "$stage"
  done
  if ((COMMITTED == 0)); then
    for ((i = ${#CREATED_DIRS[@]} - 1; i >= 0; --i)); do
      rmdir -- "${CREATED_DIRS[i]}" 2>/dev/null || true
    done
  fi
  if ((rollback_failed)); then
    echo "runner publication rollback was incomplete" >&2
    return 1
  fi
}
trap cleanup EXIT
trap 'exit 130' HUP INT TERM

"$PYTHON_EXECUTABLE" - "$SOURCE_DATA" "$DERIVED_STAGE" "$N" <<'PY'
import os
import struct
import sys

source, output, requested_text = sys.argv[1:]
requested = int(requested_text)
with open(source, "rb") as stream:
    count, dimension = struct.unpack("<II", stream.read(8))
    payload = stream.read(requested * dimension * 4)
if len(payload) != requested * dimension * 4:
    raise SystemExit("source point payload is truncated")
with open(output, "wb") as stream:
    stream.write(struct.pack("<II", requested, dimension))
    stream.write(payload)
    stream.flush()
    os.fsync(stream.fileno())
PY

"$PYTHON_EXECUTABLE" "$ATTR_GENERATOR" \
  --N "$N" --attr-dim "$ATTR_DIM" --seed "$SEED" --value-max "$((N - 1))" \
  --output "$ATTRS_STAGE"

"$GENERATE_GT" \
  -dataset toy -N "$N" -dataset_path "$DERIVED_STAGE" \
  -query_path "$QUERY_PATH" -attrs_path "$ATTRS_STAGE" -attr_dim "$ATTR_DIM" \
  -query_num "$QUERY_NUM" -query_k "$QUERY_K" \
  -groundtruth_root "$GT_STAGE" -seed "$SEED"

for ((i = 0; i < ${#SEGMENTS[@]}; ++i)); do
  segments="${SEGMENTS[i]}"
  index_stage="${INDEX_STAGES[i]}"
  "$BUILD_CELL_DSG" \
    -dataset toy -N "$N" -dataset_path "$DERIVED_STAGE" \
    -query_path "$QUERY_PATH" -attrs_path "$ATTRS_STAGE" -attr_dim "$ATTR_DIM" \
    -segments_per_attr "$segments" -index_dir "$index_stage" \
    -k "$DSG_K" -ef_construction "$EF_CONSTRUCTION" -ef_max "$EF_MAX" \
    -alpha "$ALPHA" -min_cell_size "$MIN_CELL_SIZE" -seed "$SEED"
  "$QUERY_CELL_DSG" \
    -dataset toy -N "$N" -dataset_path "$DERIVED_STAGE" \
    -query_path "$QUERY_PATH" -attrs_path "$ATTRS_STAGE" -attr_dim "$ATTR_DIM" \
    -segments_per_attr "$segments" -index_dir "$index_stage" \
    -groundtruth_root "$GT_STAGE" -query_num "$QUERY_NUM" -query_k "$QUERY_K" \
    -search_ef "$SEARCH_EF" -candidate_pool_size "$CANDIDATE_POOL_SIZE"
done

for ((i = 0; i < ${#FINAL_TARGETS[@]}; ++i)); do
  final="${FINAL_TARGETS[i]}"
  backup=""
  if [[ -e "$final" ]]; then
    backup="${final}.runner-backup.$$"
    if [[ -e "$backup" ]]; then
      echo "publication backup path already exists: $backup" >&2
      exit 1
    fi
  fi
  BACKUPS[i]="$backup"
  INSTALLED[i]=0
done
PUBLISHING=1
for ((i = 0; i < ${#FINAL_TARGETS[@]}; ++i)); do
  if [[ -n "${BACKUPS[i]}" ]]; then
    mv -- "${FINAL_TARGETS[i]}" "${BACKUPS[i]}"
  fi
done
for ((i = 0; i < ${#FINAL_TARGETS[@]}; ++i)); do
  mv -- "${STAGE_TARGETS[i]}" "${FINAL_TARGETS[i]}"
  INSTALLED[i]=1
done

# Commit point. Backup deletion below is garbage collection, not publication:
# failure leaves the complete new publication active, identifies the residual
# backup path as possibly partial, and cannot turn the invocation nonzero.
PUBLISHING=0
COMMITTED=1
trap '' HUP INT TERM

for backup in "${BACKUPS[@]}"; do
  if [[ -n "$backup" ]] && ! rm -rf -- "$backup"; then
    echo "backup garbage collection failed; complete new publication remains active; residual backup may be partial: $backup" >&2
  fi
done
trap - EXIT HUP INT TERM
