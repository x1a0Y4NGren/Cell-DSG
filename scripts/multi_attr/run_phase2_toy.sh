#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BUILD_DIR="${BUILD_DIR:-$ROOT/build-phase2}"
PYTHON="${PYTHON:-python3}"
N="${N:-10000}"
ATTR_DIM="${ATTR_DIM:-3}"
SEED="${SEED:-2025}"
QUERY_NUM="${QUERY_NUM:-1000}"
QUERY_K="${QUERY_K:-10}"
SEARCH_EF="${SEARCH_EF:-200}"
CANDIDATE_POOL_SIZE="${CANDIDATE_POOL_SIZE:-100}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$ROOT/groundtruth/multi_attr/phase2_seed${SEED}}"

if [[ -z "${SOURCE_DATA+x}" ]]; then
  SOURCE_DATA="$ROOT/data/toy/data.bin"
  COMMON_ROOT="$(cd "$ROOT/../.." && pwd)"
  if [[ ! -f "$SOURCE_DATA" && -f "$COMMON_ROOT/data/toy/data.bin" ]]; then
    SOURCE_DATA="$COMMON_ROOT/data/toy/data.bin"
  fi
fi
if [[ -z "${QUERY_PATH+x}" ]]; then
  QUERY_PATH="$ROOT/data/toy/query.bin"
  COMMON_ROOT="$(cd "$ROOT/../.." && pwd)"
  if [[ ! -f "$QUERY_PATH" && -f "$COMMON_ROOT/data/toy/query.bin" ]]; then
    QUERY_PATH="$COMMON_ROOT/data/toy/query.bin"
  fi
fi
DERIVED_DATA="$OUTPUT_ROOT/data/toy_N${N}_data.bin"
ATTRS="${ATTRS:-$OUTPUT_ROOT/attributes/toy_N${N}_A${ATTR_DIM}_seed${SEED}.bin}"
GT_ROOT="${GT_ROOT:-$OUTPUT_ROOT/groundtruth}"
DSG_INDEX_PATH="${DSG_INDEX_PATH:-$OUTPUT_ROOT/indexes/toy_N${N}.dsg}"
HNSW_INDEX_PATH="${HNSW_INDEX_PATH:-$OUTPUT_ROOT/indexes/toy_N${N}.hnsw}"

require_positive_integer() {
  local name="$1"
  local value="$2"
  if [[ ! "$value" =~ ^[1-9][0-9]*$ ]]; then
    echo "$name must be a positive integer" >&2
    exit 1
  fi
}

require_positive_integer N "$N"
require_positive_integer ATTR_DIM "$ATTR_DIM"
require_positive_integer QUERY_NUM "$QUERY_NUM"
require_positive_integer QUERY_K "$QUERY_K"
require_positive_integer SEARCH_EF "$SEARCH_EF"
require_positive_integer CANDIDATE_POOL_SIZE "$CANDIDATE_POOL_SIZE"
if [[ ! "$SEED" =~ ^[0-9]+$ ]]; then
  echo "SEED must be a non-negative integer" >&2
  exit 1
fi
if ((N < QUERY_K)); then
  echo "N must be at least QUERY_K" >&2
  exit 1
fi
if ((QUERY_K > CANDIDATE_POOL_SIZE || CANDIDATE_POOL_SIZE > N)); then
  echo "QUERY_K must be at most CANDIDATE_POOL_SIZE, which must be at most N" >&2
  exit 1
fi

if ! command -v "$PYTHON" >/dev/null 2>&1; then
  echo "Python interpreter not found: $PYTHON" >&2
  exit 1
fi
PYTHON_EXECUTABLE="$(command -v "$PYTHON")"
if [[ ! -f "$SOURCE_DATA" ]]; then
  echo "point vector file is missing: $SOURCE_DATA" >&2
  exit 1
fi
if [[ ! -f "$QUERY_PATH" ]]; then
  echo "query vector file is missing: $QUERY_PATH" >&2
  exit 1
fi
RUNNER_SCRIPT="${BASH_SOURCE[0]}"
ATTR_GENERATOR="$ROOT/scripts/multi_attr/generate_synthetic_attrs.py"
if [[ ! -f "$ATTR_GENERATOR" ]]; then
  echo "synthetic attribute generator is missing" >&2
  exit 1
fi

GENERATE_GT="$BUILD_DIR/apps/generate_groundtruth_multi_attr"
BUILD_DSG="$BUILD_DIR/apps/build_static_index"
QUERY_PRIMARY="$BUILD_DIR/apps/query_multi_attr_primary_dsg"
BUILD_HNSW="$BUILD_DIR/apps/build_multi_attr_hnsw_index"
QUERY_HNSW="$BUILD_DIR/apps/query_multi_attr_postfilter_hnsw"
for executable in \
  "$GENERATE_GT" "$BUILD_DSG" "$QUERY_PRIMARY" "$BUILD_HNSW" "$QUERY_HNSW"; do
  if [[ ! -x "$executable" ]]; then
    echo "required executable is missing or not executable: $executable" >&2
    exit 1
  fi
done

NORMALIZED_PATHS_TEXT="$("$PYTHON_EXECUTABLE" - \
  "$SOURCE_DATA" "$QUERY_PATH" "$DERIVED_DATA" "$ATTRS" "$GT_ROOT" \
  "$DSG_INDEX_PATH" "$HNSW_INDEX_PATH" \
  "$RUNNER_SCRIPT" "$ATTR_GENERATOR" "$PYTHON_EXECUTABLE" \
  "$GENERATE_GT" "$BUILD_DSG" "$QUERY_PRIMARY" "$BUILD_HNSW" "$QUERY_HNSW" \
  "$N" "$QUERY_NUM" <<'PY'
import os
import struct
import sys

(
    source,
    query,
    derived,
    attrs,
    gt_root,
    dsg_index,
    hnsw_index,
 ) = sys.argv[1:8]
protected_path_values = sys.argv[8:16]
requested_text, query_num_text = sys.argv[16:]


def normalize(path):
    if "\n" in path or "\r" in path:
        raise SystemExit("runner paths must not contain newlines")
    return os.path.realpath(os.path.abspath(path))


def inspect_vectors(path, role):
    try:
        with open(path, "rb") as stream:
            header = stream.read(8)
    except OSError as error:
        raise SystemExit(f"failed to inspect {role} vector file {path}: {error}")
    if len(header) != 8:
        raise SystemExit(f"invalid {role} vector header: {path}")
    count, dimension = struct.unpack("<II", header)
    if count == 0 or dimension == 0:
        raise SystemExit(f"{role} vector shape must be positive")
    expected_size = 8 + count * dimension * 4
    if os.path.getsize(path) != expected_size:
        raise SystemExit(f"{role} vector payload does not match its shape")
    return count, dimension


paths = [
    normalize(path)
    for path in (source, query, derived, attrs, gt_root, dsg_index, hnsw_index)
]
source, query, derived, attrs, gt_root, dsg_index, hnsw_index = paths
protected_path_names = (
    "RUNNER_SCRIPT",
    "ATTR_GENERATOR",
    "PYTHON_EXECUTABLE",
    "GENERATE_GT",
    "BUILD_DSG",
    "QUERY_PRIMARY",
    "BUILD_HNSW",
    "QUERY_HNSW",
)
protected_paths = {
    name: normalize(path)
    for name, path in zip(protected_path_names, protected_path_values)
}
for name, path in protected_paths.items():
    if not os.path.isfile(path):
        raise SystemExit(f"protected input is not a file: {name}={path}")
point_count, point_dim = inspect_vectors(source, "point")
query_count, query_dim = inspect_vectors(query, "query")
requested = int(requested_text)
query_num = int(query_num_text)
if requested > point_count:
    raise SystemExit(f"N exceeds point vector count {point_count}")
if query_num > query_count:
    raise SystemExit(f"QUERY_NUM exceeds query vector count {query_count}")
if point_dim != query_dim:
    raise SystemExit(
        f"point/query vector dimension mismatch: {point_dim} versus {query_dim}"
    )

file_outputs = {
    "DERIVED_DATA": derived,
    "ATTRS": attrs,
    "DSG_INDEX_PATH": dsg_index,
    "HNSW_INDEX_PATH": hnsw_index,
}
for name, path in file_outputs.items():
    if os.path.exists(path) and not os.path.isfile(path):
        raise SystemExit(f"{name} must name a file: {path}")
if os.path.exists(gt_root) and not os.path.isdir(gt_root):
    raise SystemExit(f"GT_ROOT must name a directory: {gt_root}")


def related(left, right):
    try:
        common = os.path.commonpath((left, right))
    except ValueError:
        return False
    return common == left or common == right


def collides(left, right):
    if os.path.exists(left) and os.path.exists(right):
        try:
            if os.path.samefile(left, right):
                return True
        except OSError:
            pass
    return related(left, right)


inputs = {
    "SOURCE_DATA": source,
    "QUERY_PATH": query,
    **protected_paths,
}
outputs = {**file_outputs, "GT_ROOT": gt_root}
for input_name, input_path in inputs.items():
    for output_name, output_path in outputs.items():
        if collides(input_path, output_path):
            raise SystemExit(
                f"path collision: protected input collision between "
                f"{input_name} and {output_name}"
            )
output_items = list(outputs.items())
for index, (left_name, left_path) in enumerate(output_items):
    for right_name, right_path in output_items[index + 1:]:
        if collides(left_path, right_path):
            raise SystemExit(
                f"path collision: {left_name} and {right_name} overlap"
            )

for path in paths:
    print(path)
print("1" if requested < point_count else "0")
PY
)"
mapfile -t NORMALIZED_PATHS <<<"$NORMALIZED_PATHS_TEXT"
if ((${#NORMALIZED_PATHS[@]} != 8)); then
  echo "internal error: runner path preflight returned unexpected output" >&2
  exit 1
fi
SOURCE_DATA="${NORMALIZED_PATHS[0]}"
QUERY_PATH="${NORMALIZED_PATHS[1]}"
DERIVED_DATA="${NORMALIZED_PATHS[2]}"
ATTRS="${NORMALIZED_PATHS[3]}"
GT_ROOT="${NORMALIZED_PATHS[4]}"
DSG_INDEX_PATH="${NORMALIZED_PATHS[5]}"
HNSW_INDEX_PATH="${NORMALIZED_PATHS[6]}"
NEEDS_SUBSET="${NORMALIZED_PATHS[7]}"

DERIVED_STAGE=""
ATTRS_STAGE=""
GT_STAGE=""
DSG_INDEX_STAGE=""
HNSW_INDEX_STAGE=""
FINAL_TARGETS=()
STAGED_TARGETS=()
TARGET_TYPES=()
BACKUP_TARGETS=()
TARGET_EXISTED=()
TARGET_INSTALLED=()
PERSISTENT_DIRECTORY_CANDIDATES=()
CREATED_PERSISTENT_DIRECTORIES=()
PENDING_SIGNAL_EXIT_CODE=0
PERSISTENT_COMMITTED=0
PUBLISH_ACTIVE=0

append_persistent_directory_candidate() {
  local candidate="$1"
  local existing
  for existing in "${PERSISTENT_DIRECTORY_CANDIDATES[@]}"; do
    if [[ "$existing" == "$candidate" ]]; then
      return
    fi
  done
  PERSISTENT_DIRECTORY_CANDIDATES+=("$candidate")
}

collect_missing_directory_chain() {
  local directory="$1"
  local cursor="$directory"
  local parent
  local missing=()
  local index

  while [[ ! -e "$cursor" ]]; do
    missing+=("$cursor")
    parent="$(dirname "$cursor")"
    if [[ "$parent" == "$cursor" ]]; then
      break
    fi
    cursor="$parent"
  done

  for ((index = ${#missing[@]} - 1; index >= 0; index--)); do
    append_persistent_directory_candidate "${missing[index]}"
  done
}

create_persistent_directories() {
  local directory
  local mkdir_failed=0

  trap 'PENDING_SIGNAL_EXIT_CODE=130' HUP INT TERM
  for directory in "${PERSISTENT_DIRECTORY_CANDIDATES[@]}"; do
    if [[ -d "$directory" ]]; then
      continue
    fi
    if mkdir -- "$directory"; then
      CREATED_PERSISTENT_DIRECTORIES+=("$directory")
    elif [[ ! -d "$directory" ]]; then
      echo "failed to create output directory: $directory" >&2
      mkdir_failed=1
      break
    fi
  done
  trap 'exit 130' HUP INT TERM
  if ((PENDING_SIGNAL_EXIT_CODE != 0)); then
    exit "$PENDING_SIGNAL_EXIT_CODE"
  fi
  if ((mkdir_failed != 0)); then
    return 1
  fi
}

rollback_publication() {
  local rollback_failed=0
  local index final backup target_type
  for ((index = ${#FINAL_TARGETS[@]} - 1; index >= 0; index--)); do
    final="${FINAL_TARGETS[index]}"
    backup="${BACKUP_TARGETS[index]}"
    target_type="${TARGET_TYPES[index]}"
    if [[ "${TARGET_INSTALLED[index]}" == "1" && -e "$final" ]]; then
      if [[ "$target_type" == "directory" ]]; then
        if ! rm -rf -- "$final"; then
          echo "rollback failed to remove new directory: $final" >&2
          rollback_failed=1
          continue
        fi
      elif ! rm -f -- "$final"; then
        echo "rollback failed to remove new file: $final" >&2
        rollback_failed=1
        continue
      fi
    fi
    if [[ "${TARGET_EXISTED[index]}" == "1" ]]; then
      if [[ -n "$backup" && -e "$backup" ]]; then
        if ! mv -- "$backup" "$final"; then
          echo "rollback failed; old output preserved at backup: $backup" >&2
          rollback_failed=1
        fi
      elif [[ "${TARGET_INSTALLED[index]}" == "1" || ! -e "$final" ]]; then
        echo "rollback failed because the old backup is unavailable: $backup" >&2
        rollback_failed=1
      fi
    fi
  done
  if ((rollback_failed != 0)); then
    echo "runner publication rollback was incomplete" >&2
    return 1
  fi
  PUBLISH_ACTIVE=0
}

cleanup_staging() {
  local index directory
  set +e
  if ((PUBLISH_ACTIVE != 0)); then
    rollback_publication || true
  fi
  [[ -n "$DERIVED_STAGE" ]] && rm -f -- "$DERIVED_STAGE"
  [[ -n "$ATTRS_STAGE" ]] && rm -f -- "$ATTRS_STAGE"
  [[ -n "$DSG_INDEX_STAGE" ]] && rm -f -- "$DSG_INDEX_STAGE"
  [[ -n "$HNSW_INDEX_STAGE" ]] && rm -f -- "$HNSW_INDEX_STAGE"
  [[ -n "$GT_STAGE" ]] && rm -rf -- "$GT_STAGE"
  if ((PERSISTENT_COMMITTED == 0)); then
    for ((index = ${#CREATED_PERSISTENT_DIRECTORIES[@]} - 1;
          index >= 0;
          index--)); do
      directory="${CREATED_PERSISTENT_DIRECTORIES[index]}"
      rmdir -- "$directory" 2>/dev/null || true
    done
  fi
}
trap cleanup_staging EXIT
trap 'exit 130' HUP INT TERM

FINAL_GT_LEAF="$GT_ROOT/toy/A${ATTR_DIM}"
collect_missing_directory_chain "$(dirname "$ATTRS")"
collect_missing_directory_chain "$(dirname "$GT_ROOT")"
collect_missing_directory_chain "$(dirname "$DSG_INDEX_PATH")"
collect_missing_directory_chain "$(dirname "$HNSW_INDEX_PATH")"
if [[ "$NEEDS_SUBSET" == "1" ]]; then
  collect_missing_directory_chain "$(dirname "$DERIVED_DATA")"
fi
collect_missing_directory_chain "$(dirname "$FINAL_GT_LEAF")"
create_persistent_directories

ATTRS_STAGE="$(mktemp "${ATTRS}.runner-tmp.XXXXXX")"
GT_STAGE="$(mktemp -d "${GT_ROOT}.runner-tmp.XXXXXX")"
DSG_INDEX_STAGE="$(mktemp "${DSG_INDEX_PATH}.runner-tmp.XXXXXX")"
HNSW_INDEX_STAGE="$(mktemp "${HNSW_INDEX_PATH}.runner-tmp.XXXXXX")"

if [[ "$NEEDS_SUBSET" == "1" ]]; then
  DERIVED_STAGE="$(mktemp "${DERIVED_DATA}.runner-tmp.XXXXXX")"
  "$PYTHON_EXECUTABLE" - "$SOURCE_DATA" "$DERIVED_STAGE" "$N" <<'PY'
import os
import struct
import sys
import tempfile

source, output, requested_text = sys.argv[1:]
requested = int(requested_text)
with open(source, "rb") as stream:
    point_count, dimension = struct.unpack("<II", stream.read(8))
    payload = stream.read(requested * dimension * 4)

parent = os.path.dirname(output)
descriptor, temporary = tempfile.mkstemp(
    prefix=os.path.basename(output) + ".tmp.", dir=parent
)
try:
    with os.fdopen(descriptor, "wb") as stream:
        stream.write(struct.pack("<II", requested, dimension))
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, output)
except BaseException:
    try:
        os.unlink(temporary)
    except FileNotFoundError:
        pass
    raise
PY
  DATASET_PATH="$DERIVED_STAGE"
else
  DATASET_PATH="$SOURCE_DATA"
fi

"$PYTHON_EXECUTABLE" "$ATTR_GENERATOR" \
  --N "$N" --attr-dim "$ATTR_DIM" --seed "$SEED" --value-max "$((N - 1))" \
  --output "$ATTRS_STAGE"

"$GENERATE_GT" \
  -dataset toy -N "$N" \
  -dataset_path "$DATASET_PATH" \
  -query_path "$QUERY_PATH" \
  -attrs_path "$ATTRS_STAGE" -attr_dim "$ATTR_DIM" \
  -query_num "$QUERY_NUM" -query_k "$QUERY_K" \
  -groundtruth_root "$GT_STAGE" -seed "$SEED"

EF_MAX=64
if ((CANDIDATE_POOL_SIZE > EF_MAX)); then
  EF_MAX="$CANDIDATE_POOL_SIZE"
fi

"$BUILD_DSG" \
  -dataset toy -N "$N" \
  -dataset_path "$DATASET_PATH" \
  -query_path "$QUERY_PATH" \
  -index_path "$DSG_INDEX_STAGE" \
  -query_num "$QUERY_NUM" -query_k "$QUERY_K" \
  -k 8 -ef_construction 32 -ef_max "$EF_MAX" -seed "$SEED"

"$QUERY_PRIMARY" \
  -dataset toy -N "$N" \
  -dataset_path "$DATASET_PATH" \
  -query_path "$QUERY_PATH" \
  -attrs_path "$ATTRS_STAGE" -attr_dim "$ATTR_DIM" \
  -index_path "$DSG_INDEX_STAGE" -groundtruth_root "$GT_STAGE" \
  -query_num "$QUERY_NUM" -query_k "$QUERY_K" \
  -search_ef "$SEARCH_EF" -candidate_pool_size "$CANDIDATE_POOL_SIZE"

"$BUILD_HNSW" \
  -dataset_path "$DATASET_PATH" -N "$N" \
  -index_path "$HNSW_INDEX_STAGE" \
  -M 8 -ef_construction 32 -seed "$SEED"

"$QUERY_HNSW" \
  -dataset toy -N "$N" \
  -dataset_path "$DATASET_PATH" \
  -query_path "$QUERY_PATH" \
  -attrs_path "$ATTRS_STAGE" -attr_dim "$ATTR_DIM" \
  -index_path "$HNSW_INDEX_STAGE" -groundtruth_root "$GT_STAGE" \
  -query_num "$QUERY_NUM" -query_k "$QUERY_K" \
  -search_ef "$SEARCH_EF" -candidate_pool_size "$CANDIDATE_POOL_SIZE"

STAGED_GT_LEAF="$GT_STAGE/toy/A${ATTR_DIM}"
if [[ ! -d "$STAGED_GT_LEAF" ]]; then
  echo "groundtruth generator did not create the expected toy workload directory" >&2
  exit 1
fi
if [[ "$NEEDS_SUBSET" == "1" ]]; then
  FINAL_TARGETS+=("$DERIVED_DATA")
  STAGED_TARGETS+=("$DERIVED_STAGE")
  TARGET_TYPES+=("file")
fi
FINAL_TARGETS+=("$ATTRS" "$FINAL_GT_LEAF" "$DSG_INDEX_PATH" "$HNSW_INDEX_PATH")
STAGED_TARGETS+=(
  "$ATTRS_STAGE" "$STAGED_GT_LEAF" "$DSG_INDEX_STAGE" "$HNSW_INDEX_STAGE"
)
TARGET_TYPES+=("file" "directory" "file" "file")

for ((index = 0; index < ${#FINAL_TARGETS[@]}; index++)); do
  BACKUP_TARGETS[index]=""
  TARGET_EXISTED[index]="0"
  TARGET_INSTALLED[index]="0"
done
PUBLISH_ACTIVE=1

for ((index = 0; index < ${#FINAL_TARGETS[@]}; index++)); do
  final="${FINAL_TARGETS[index]}"
  if [[ -e "$final" ]]; then
    backup="${final}.runner-backup.$$"
    if [[ -e "$backup" ]]; then
      echo "publication backup path already exists: $backup" >&2
      exit 1
    fi
    TARGET_EXISTED[index]="1"
    BACKUP_TARGETS[index]="$backup"
    mv -- "$final" "$backup"
  fi
done

for ((index = 0; index < ${#FINAL_TARGETS[@]}; index++)); do
  TARGET_INSTALLED[index]="1"
  mv -- "${STAGED_TARGETS[index]}" "${FINAL_TARGETS[index]}"
done

PUBLISH_ACTIVE=0
PERSISTENT_COMMITTED=1
for ((index = 0; index < ${#BACKUP_TARGETS[@]}; index++)); do
  backup="${BACKUP_TARGETS[index]}"
  if [[ -n "$backup" ]]; then
    if [[ "${TARGET_TYPES[index]}" == "directory" ]]; then
      if ! rm -rf -- "$backup"; then
        echo "committed output; old backup retained at: $backup" >&2
      fi
    else
      if ! rm -f -- "$backup"; then
        echo "committed output; old backup retained at: $backup" >&2
      fi
    fi
    BACKUP_TARGETS[index]=""
  fi
done

DERIVED_STAGE=""
ATTRS_STAGE=""
DSG_INDEX_STAGE=""
HNSW_INDEX_STAGE=""
