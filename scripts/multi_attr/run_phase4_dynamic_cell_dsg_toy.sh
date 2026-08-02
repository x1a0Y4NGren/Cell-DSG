#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RUNNER_PATH="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"
BUILD_DIR="${BUILD_DIR:-build-phase4}"
OUTPUT_ROOT="${OUTPUT_ROOT:-results/phase4-toy}"
SOURCE_DATA="${SOURCE_DATA:-data/toy/data.bin}"
QUERY_PATH="${QUERY_PATH:-data/toy/query.bin}"
N="${N:-64}"
ATTR_DIM="${ATTR_DIM:-3}"
SEED="${SEED:-2025}"
QUERY_NUM="${QUERY_NUM:-8}"
QUERY_K="${QUERY_K:-3}"
INITIAL_RATIO="${INITIAL_RATIO:-0.5}"
SEGMENTS_PER_ATTR="${SEGMENTS_PER_ATTR:-2}"
MIN_CELL_SIZE="${MIN_CELL_SIZE:-8}"
SEARCH_EF="${SEARCH_EF:-32}"
CANDIDATE_POOL_SIZE="${CANDIDATE_POOL_SIZE:-16}"

die() {
  echo "Phase 4 toy runner error: $*" >&2
  exit 1
}

require_positive_integer() {
  local name="$1" value="$2"
  [[ "$value" =~ ^[1-9][0-9]*$ ]] || die "$name must be a positive integer"
}

for name in N ATTR_DIM QUERY_NUM QUERY_K SEGMENTS_PER_ATTR MIN_CELL_SIZE \
  SEARCH_EF CANDIDATE_POOL_SIZE; do
  require_positive_integer "$name" "${!name}"
done
[[ "$SEED" =~ ^[0-9]+$ ]] || die "SEED must be a non-negative integer"
((N >= 2)) || die "N must be at least 2"
((ATTR_DIM >= 2)) || die "ATTR_DIM must be at least 2"
((QUERY_K <= CANDIDATE_POOL_SIZE && CANDIDATE_POOL_SIZE <= N)) || \
  die "QUERY_K must be at most CANDIDATE_POOL_SIZE, which must be at most N"

command -v python3 >/dev/null 2>&1 || die "required executable is missing: python3"
PYTHON="$(command -v python3)"
"$PYTHON" - "$INITIAL_RATIO" <<'PY' || exit 1
import math
import sys

text = sys.argv[1]
try:
    value = float(text)
except ValueError:
    raise SystemExit("Phase 4 toy runner error: INITIAL_RATIO must be numeric")
if not math.isfinite(value) or not 0.0 < value < 1.0:
    raise SystemExit("Phase 4 toy runner error: INITIAL_RATIO must be finite and in (0, 1)")
PY

normalize_path() {
  "$PYTHON" - "$1" <<'PY'
import os
import sys

path = sys.argv[1]
if "\n" in path or "\r" in path:
    raise SystemExit("Phase 4 toy runner error: paths must not contain newlines")
print(os.path.realpath(os.path.abspath(path)))
PY
}

REQUESTED_OUTPUT_ROOT="$("$PYTHON" - "$OUTPUT_ROOT" <<'PY'
import os
import sys

path = sys.argv[1]
if "\n" in path or "\r" in path:
    raise SystemExit("Phase 4 toy runner error: paths must not contain newlines")
print(os.path.abspath(path))
PY
)"
"$PYTHON" - "$REQUESTED_OUTPUT_ROOT" <<'PY'
import os
import sys

path = sys.argv[1]
if os.path.lexists(path):
    raise SystemExit(
        "Phase 4 toy runner error: OUTPUT_ROOT already exists (path collision); "
        "choose a new OUTPUT_ROOT"
    )
PY

AFTER_OUTPUT_PREFLIGHT_HOOK="${PHASE4_RUNNER_TEST_AFTER_OUTPUT_PREFLIGHT_HOOK:-}"
if [[ -n "$AFTER_OUTPUT_PREFLIGHT_HOOK" ]]; then
  AFTER_OUTPUT_PREFLIGHT_HOOK="$(normalize_path "$AFTER_OUTPUT_PREFLIGHT_HOOK")"
  [[ -x "$AFTER_OUTPUT_PREFLIGHT_HOOK" ]] || \
    die "test publication hook is missing or not executable: $AFTER_OUTPUT_PREFLIGHT_HOOK"
  "$AFTER_OUTPUT_PREFLIGHT_HOOK" "$REQUESTED_OUTPUT_ROOT"
fi

BUILD_DIR="$(normalize_path "$BUILD_DIR")"
REQUESTED_OUTPUT_PARENT="$(dirname -- "$REQUESTED_OUTPUT_ROOT")"
REQUESTED_OUTPUT_BASENAME="$(basename -- "$REQUESTED_OUTPUT_ROOT")"
OUTPUT_PARENT="$(normalize_path "$REQUESTED_OUTPUT_PARENT")"
OUTPUT_ROOT="$OUTPUT_PARENT/$REQUESTED_OUTPUT_BASENAME"
SOURCE_DATA="$(normalize_path "$SOURCE_DATA")"
QUERY_PATH="$(normalize_path "$QUERY_PATH")"
RUNNER_PATH="$(normalize_path "$RUNNER_PATH")"
ATTR_GENERATOR="$(normalize_path "${ATTR_GENERATOR:-$ROOT/scripts/multi_attr/generate_synthetic_attrs.py}")"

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

if [[ -n "${GROUNDTRUTH_GENERATOR:-}" ]]; then
  GROUNDTRUTH_GENERATOR="$(normalize_path "$GROUNDTRUTH_GENERATOR")"
  [[ -x "$GROUNDTRUTH_GENERATOR" ]] || \
    die "required executable is missing or not executable: $GROUNDTRUTH_GENERATOR"
else
  GROUNDTRUTH_GENERATOR="$(resolve_app generate_groundtruth_multi_attr)"
fi
BUILDER="$(resolve_app build_dynamic_cell_dsg_index)"
INSERT_AND_QUERY="$(resolve_app insert_and_query_dynamic_cell_dsg_index)"
BEFORE_PUBLISH_HOOK="${PHASE4_RUNNER_TEST_BEFORE_PUBLISH_HOOK:-}"
AFTER_PUBLISH_HOOK="${PHASE4_RUNNER_TEST_AFTER_PUBLISH_HOOK:-}"
BEFORE_COMMIT_HOOK="${PHASE4_RUNNER_TEST_BEFORE_COMMIT_HOOK:-}"
for hook_name in BEFORE_PUBLISH_HOOK AFTER_PUBLISH_HOOK BEFORE_COMMIT_HOOK; do
  if [[ -n "${!hook_name}" ]]; then
    hook_path="$(normalize_path "${!hook_name}")"
    [[ -x "$hook_path" ]] || \
      die "test publication hook is missing or not executable: $hook_path"
    printf -v "$hook_name" '%s' "$hook_path"
  fi
done

[[ -f "$SOURCE_DATA" ]] || die "required input file is missing: $SOURCE_DATA"
[[ -f "$QUERY_PATH" ]] || die "required input file is missing: $QUERY_PATH"
[[ -f "$ATTR_GENERATOR" ]] || die "required input file is missing: $ATTR_GENERATOR"

"$PYTHON" - "$SOURCE_DATA" "$QUERY_PATH" "$OUTPUT_ROOT" "$ROOT" \
  "$N" "$QUERY_NUM" \
  BUILD_DIR "$BUILD_DIR" \
  RUNNER_PATH "$RUNNER_PATH" \
  ATTR_GENERATOR "$ATTR_GENERATOR" \
  GROUNDTRUTH_GENERATOR "$GROUNDTRUTH_GENERATOR" \
  BUILDER "$BUILDER" \
  INSERT_AND_QUERY "$INSERT_AND_QUERY" \
  SCRIPTS_TREE "$ROOT/scripts" \
  APPS_SOURCE_TREE "$ROOT/apps" \
  INCLUDE_SOURCE_TREE "$ROOT/include" \
  SRC_SOURCE_TREE "$ROOT/src" \
  TEST_SOURCE_TREE "$ROOT/tests" \
  DOCS_SOURCE_TREE "$ROOT/docs" \
  GIT_TREE "$ROOT/.git" \
  TASK_TREE "$ROOT/.superpowers" \
  AFTER_OUTPUT_PREFLIGHT_HOOK "${AFTER_OUTPUT_PREFLIGHT_HOOK:-$RUNNER_PATH}" \
  BEFORE_PUBLISH_HOOK "${BEFORE_PUBLISH_HOOK:-$RUNNER_PATH}" \
  AFTER_PUBLISH_HOOK "${AFTER_PUBLISH_HOOK:-$RUNNER_PATH}" \
  BEFORE_COMMIT_HOOK "${BEFORE_COMMIT_HOOK:-$RUNNER_PATH}" <<'PY'
import os
import struct
import sys

source, query, output, root, n_text, query_num_text, *protected_args = sys.argv[1:]


def inspect(path, role):
    try:
        with open(path, "rb") as stream:
            header = stream.read(8)
    except OSError as error:
        raise SystemExit(f"Phase 4 toy runner error: failed to inspect {role}: {error}")
    if len(header) != 8:
        raise SystemExit(f"Phase 4 toy runner error: invalid {role} vector header")
    count, dimension = struct.unpack("<II", header)
    expected = 8 + count * dimension * 4
    if count == 0 or dimension == 0 or os.path.getsize(path) != expected:
        raise SystemExit(f"Phase 4 toy runner error: invalid {role} vector payload")
    return count, dimension


def overlaps(left, right):
    try:
        common = os.path.commonpath((left, right))
    except ValueError:
        return False
    return common == left or common == right


def identity_path(path):
    """Resolve existing components to their real directory-entry identity.

    A case variant is normalized only when the variant actually resolves on
    this filesystem and the enumerated entry is the same file. Therefore a
    POSIX case-sensitive filesystem keeps a non-existent case variant distinct.
    """
    absolute = os.path.abspath(path)
    drive, tail = os.path.splitdrive(absolute)
    if tail.startswith(os.sep):
        current = drive + os.sep
        parts = [part for part in tail.split(os.sep) if part]
    else:
        current = drive
        parts = [part for part in tail.split(os.sep) if part]

    for index, component in enumerate(parts):
        if not os.path.isdir(current):
            return os.path.normpath(os.path.join(current, *parts[index:]))
        candidate = os.path.join(current, component)
        if not os.path.lexists(candidate):
            return os.path.normpath(os.path.join(current, *parts[index:]))

        try:
            entries = list(os.scandir(current))
        except OSError as error:
            raise SystemExit(
                f"Phase 4 toy runner error: cannot inspect path component {current}: {error}"
            )
        exact = next((entry for entry in entries if entry.name == component), None)
        if exact is not None:
            selected = exact.path
        else:
            matches = []
            for entry in entries:
                if entry.name.casefold() != component.casefold():
                    continue
                try:
                    if os.path.samefile(entry.path, candidate):
                        matches.append(entry.path)
                except OSError:
                    continue
            if len(matches) != 1:
                raise SystemExit(
                    "Phase 4 toy runner error: cannot recover the filesystem "
                    f"identity of path component {candidate}"
                )
            selected = matches[0]
        current = os.path.realpath(selected)
    return os.path.normpath(current)


source = identity_path(source)
query = identity_path(query)
output_parent, output_basename = os.path.split(output)
output = os.path.join(identity_path(output_parent), output_basename)
root = identity_path(root)
source_count, source_dim = inspect(source, "source")
query_count, query_dim = inspect(query, "query")
if int(n_text) > source_count:
    raise SystemExit(f"Phase 4 toy runner error: N exceeds source count {source_count}")
if int(query_num_text) > query_count:
    raise SystemExit(f"Phase 4 toy runner error: QUERY_NUM exceeds query count {query_count}")
if source_dim != query_dim:
    raise SystemExit("Phase 4 toy runner error: source/query vector dimension mismatch")
protected = [("SOURCE_DATA", source), ("QUERY_PATH", query)]
if len(protected_args) % 2 != 0:
    raise SystemExit("Phase 4 toy runner error: internal protected path list is invalid")
protected.extend(
    (protected_args[index], identity_path(protected_args[index + 1]))
    for index in range(0, len(protected_args), 2)
)
if output == root:
    raise SystemExit("Phase 4 toy runner error: OUTPUT_ROOT is a protected path: repository root")
for name, path in protected:
    if overlaps(path, output):
        raise SystemExit(
            f"Phase 4 toy runner error: path collision; OUTPUT_ROOT overlaps protected path {name}: {path}"
        )
PY

mkdir -p "$OUTPUT_PARENT"
[[ -d "$OUTPUT_PARENT" ]] || die "output parent is not a directory: $OUTPUT_PARENT"
STAGE_ROOT="$(mktemp -d "$OUTPUT_ROOT.runner-generation.XXXXXX")"
GENERATION_MARKER=".phase4-runner-generation"
GENERATION_ID="$$.$RANDOM.$RANDOM"
EXPECTED_POINTER_TARGET="$(basename "$STAGE_ROOT")"
printf '%s\n' "$GENERATION_ID" > "$STAGE_ROOT/$GENERATION_MARKER"
COMMITTED=0
INTERRUPTED=0
POINTER_PUBLISHED=0

owns_generation() {
  local root="$1" observed
  [[ -f "$root/$GENERATION_MARKER" ]] || return 1
  IFS= read -r observed < "$root/$GENERATION_MARKER" || return 2
  [[ "$observed" == "$GENERATION_ID" ]]
}

cleanup() {
  local original_status=$? cleanup_failed=0 observed_target="" ownership_status=0
  set +e
  if ((COMMITTED == 0 || INTERRUPTED)); then
    if [[ -L "$OUTPUT_ROOT" ]]; then
      if ! observed_target="$(readlink -- "$OUTPUT_ROOT")"; then
        echo "Phase 4 toy runner error: cleanup failed to read OUTPUT_ROOT pointer: $OUTPUT_ROOT" >&2
        cleanup_failed=1
      elif [[ "$observed_target" == "$EXPECTED_POINTER_TARGET" ]]; then
        if ! unlink -- "$OUTPUT_ROOT"; then
          echo "Phase 4 toy runner error: cleanup failed to unlink OUTPUT_ROOT pointer: $OUTPUT_ROOT" >&2
          cleanup_failed=1
        fi
      elif ((POINTER_PUBLISHED)); then
        echo "Phase 4 toy runner error: cleanup refused to unlink unexpected OUTPUT_ROOT pointer target: $observed_target" >&2
        cleanup_failed=1
      fi
    elif [[ -e "$OUTPUT_ROOT" ]] && ((POINTER_PUBLISHED)); then
      echo "Phase 4 toy runner error: cleanup refused to unlink unexpected non-symbolic OUTPUT_ROOT: $OUTPUT_ROOT" >&2
      cleanup_failed=1
    fi
  fi
  if [[ -n "$STAGE_ROOT" && -e "$STAGE_ROOT" ]]; then
    if owns_generation "$STAGE_ROOT"; then
      if ! rm -rf -- "$STAGE_ROOT"; then
        echo "Phase 4 toy runner error: cleanup failed to remove staging generation: $STAGE_ROOT" >&2
        cleanup_failed=1
      fi
    else
      ownership_status=$?
      if ((ownership_status == 2)); then
        echo "Phase 4 toy runner error: cleanup failed to read staging generation marker: $STAGE_ROOT/$GENERATION_MARKER" >&2
      else
        echo "Phase 4 toy runner error: cleanup refused to remove unowned staging generation: $STAGE_ROOT" >&2
      fi
      cleanup_failed=1
    fi
  fi
  if ((cleanup_failed)); then
    return 1
  fi
  return "$original_status"
}

on_signal() {
  local name="$1" status="$2"
  INTERRUPTED=1
  echo "Phase 4 toy runner interrupted by $name" >&2
  exit "$status"
}
trap cleanup EXIT
trap 'on_signal HUP 129' HUP
trap 'on_signal INT 130' INT
trap 'on_signal TERM 143' TERM

DERIVED_DATA="$STAGE_ROOT/data/toy_N${N}_data.bin"
ATTRS="$STAGE_ROOT/attributes/toy_N${N}_A${ATTR_DIM}_seed${SEED}.bin"
GT_ROOT="$STAGE_ROOT/groundtruth"
INDEX_DIR="$STAGE_ROOT/index"
REMAINING_LABELS="$STAGE_ROOT/remaining_labels.bin"
mkdir -p "$(dirname "$DERIVED_DATA")" "$(dirname "$ATTRS")" "$GT_ROOT"

"$PYTHON" - "$SOURCE_DATA" "$DERIVED_DATA" "$N" <<'PY'
import os
import struct
import sys

source, output, requested_text = sys.argv[1:]
requested = int(requested_text)
with open(source, "rb") as stream:
    count, dimension = struct.unpack("<II", stream.read(8))
    payload = stream.read(requested * dimension * 4)
if requested > count or len(payload) != requested * dimension * 4:
    raise SystemExit("Phase 4 toy runner error: source point payload is truncated")
with open(output, "wb") as stream:
    stream.write(struct.pack("<II", requested, dimension))
    stream.write(payload)
    stream.flush()
    os.fsync(stream.fileno())
PY

"$PYTHON" "$ATTR_GENERATOR" \
  --N "$N" --attr-dim "$ATTR_DIM" --seed "$SEED" --value-max "$((N - 1))" \
  --output "$ATTRS"

"$GROUNDTRUTH_GENERATOR" \
  -dataset toy -N "$N" -dataset_path "$DERIVED_DATA" \
  -query_path "$QUERY_PATH" -attrs_path "$ATTRS" -attr_dim "$ATTR_DIM" \
  -query_num "$QUERY_NUM" -query_k "$QUERY_K" \
  -groundtruth_root "$GT_ROOT" -seed "$SEED"

"$BUILDER" \
  -dataset toy -N "$N" -dataset_path "$DERIVED_DATA" \
  -attrs_path "$ATTRS" -attr_dim "$ATTR_DIM" \
  -segments_per_attr "$SEGMENTS_PER_ATTR" -index_dir "$INDEX_DIR" \
  -remaining_labels_path "$REMAINING_LABELS" -initial_ratio "$INITIAL_RATIO" \
  -k 8 -ef_construction 32 -ef_max 64 -alpha 1.2 \
  -min_cell_size "$MIN_CELL_SIZE" -seed "$SEED"

"$INSERT_AND_QUERY" \
  -dataset toy -N "$N" -dataset_path "$DERIVED_DATA" \
  -query_path "$QUERY_PATH" -attrs_path "$ATTRS" -attr_dim "$ATTR_DIM" \
  -segments_per_attr "$SEGMENTS_PER_ATTR" -index_dir "$INDEX_DIR" \
  -remaining_labels_path "$REMAINING_LABELS" -groundtruth_root "$GT_ROOT" \
  -query_num "$QUERY_NUM" -query_k "$QUERY_K" -search_ef "$SEARCH_EF" \
  -candidate_pool_size "$CANDIDATE_POOL_SIZE"

if [[ -n "$BEFORE_PUBLISH_HOOK" ]]; then
  "$BEFORE_PUBLISH_HOOK" "$OUTPUT_ROOT"
fi

"$PYTHON" - "$STAGE_ROOT" "$OUTPUT_ROOT" <<'PY'
import errno
import os
import sys

source, destination = map(os.path.abspath, sys.argv[1:])
source_parent = os.path.dirname(source)
destination_parent = os.path.dirname(destination)
try:
    same_parent = os.path.samefile(source_parent, destination_parent)
except OSError as error:
    raise SystemExit(
        f"Phase 4 toy runner error: cannot validate publication parent: {error}"
    )
if not same_parent:
    raise SystemExit(
        "Phase 4 toy runner error: generation and OUTPUT_ROOT must have the same parent"
    )

try:
    os.symlink(
        os.path.basename(source), destination, target_is_directory=True
    )
except FileExistsError:
    raise SystemExit(
        "Phase 4 toy runner error: publication refused because "
        "OUTPUT_ROOT appeared concurrently"
    )
except OSError as error:
    unsupported = {errno.ENOSYS, errno.EINVAL, errno.EPERM}
    if hasattr(errno, "EOPNOTSUPP"):
        unsupported.add(errno.EOPNOTSUPP)
    if error.errno in unsupported:
        raise SystemExit(
            "Phase 4 toy runner error: atomic no-replace symlink publication "
            f"is unsupported by this platform or filesystem: {error}"
        )
    raise SystemExit(
        "Phase 4 toy runner error: atomic no-replace symlink publication "
        f"failed: {error}"
    )
PY
POINTER_PUBLISHED=1

if [[ -n "$AFTER_PUBLISH_HOOK" ]]; then
  "$AFTER_PUBLISH_HOOK" "$OUTPUT_ROOT"
fi

if [[ ! -L "$OUTPUT_ROOT" || ! -d "$OUTPUT_ROOT" ]]; then
  die "publication refused because OUTPUT_ROOT appeared concurrently: $OUTPUT_ROOT"
fi
if ! owns_generation "$OUTPUT_ROOT"; then
  die "published output generation marker is missing or invalid: $OUTPUT_ROOT"
fi

if [[ -n "$BEFORE_COMMIT_HOOK" ]]; then
  "$BEFORE_COMMIT_HOOK" "$OUTPUT_ROOT"
fi

trap '' HUP INT TERM
COMMITTED=1
STAGE_ROOT=""
trap - EXIT
exit 0
