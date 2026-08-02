#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  cat <<'EOF'
Usage: scripts/run_smoke_test.sh

Generate deterministic toy vectors in a temporary directory, build a partial
Cell-DSG index, query before insertion, insert the remaining vectors, and query
the updated index. The script removes the temporary directory on exit and
prints CELL_DSG_SMOKE_OK only after the complete workflow succeeds.

Environment variables:
  BUILD_DIR  CMake build directory (default: <repository>/build)
  PYTHON     Python 3 interpreter (default: python3)
EOF
  exit 0
fi

if (($# != 0)); then
  echo "smoke test error: unexpected argument: $1" >&2
  exit 2
fi

BUILD_DIR="${BUILD_DIR:-$ROOT/build}"
PYTHON="${PYTHON:-python3}"

command -v "$PYTHON" >/dev/null 2>&1 || {
  echo "smoke test error: Python interpreter not found: $PYTHON" >&2
  exit 1
}

resolve_app() {
  local name="$1" candidate
  for candidate in \
    "$BUILD_DIR/apps/$name" \
    "$BUILD_DIR/apps/$name.exe" \
    "$BUILD_DIR/apps/Release/$name" \
    "$BUILD_DIR/apps/Release/$name.exe"; do
    if [[ -x "$candidate" ]]; then
      printf '%s\n' "$candidate"
      return 0
    fi
  done
  echo "smoke test error: missing executable '$name' under $BUILD_DIR" >&2
  return 1
}

GROUNDTRUTH_GENERATOR="$(resolve_app generate_groundtruth_multi_attr)"
BUILDER="$(resolve_app build_dynamic_cell_dsg_index)"
QUERY="$(resolve_app query_cell_dsg_index)"
INSERT_AND_QUERY="$(resolve_app insert_and_query_dynamic_cell_dsg_index)"

WORK_DIR="$(mktemp -d "${TMPDIR:-/tmp}/cell-dsg-smoke.XXXXXX")"
cleanup() {
  rm -rf -- "$WORK_DIR"
}
trap cleanup EXIT HUP INT TERM

VECTOR_DIR="$WORK_DIR/vectors"
ATTRS="$WORK_DIR/attributes.bin"
GROUNDTRUTH_ROOT="$WORK_DIR/groundtruth"
INDEX_DIR="$WORK_DIR/index"
REMAINING_LABELS="$WORK_DIR/remaining_labels.bin"

"$PYTHON" "$ROOT/scripts/generate_toy_data.py" \
  --output-dir "$VECTOR_DIR" --points 64 --queries 8 \
  --dimension 16 --seed 2025
"$PYTHON" "$ROOT/scripts/multi_attr/generate_synthetic_attrs.py" \
  --N 64 --attr-dim 3 --seed 2025 --value-max 63 --output "$ATTRS"

"$GROUNDTRUTH_GENERATOR" \
  -dataset toy -N 64 -dataset_path "$VECTOR_DIR/data.bin" \
  -query_path "$VECTOR_DIR/query.bin" -attrs_path "$ATTRS" -attr_dim 3 \
  -query_num 8 -query_k 3 -groundtruth_root "$GROUNDTRUTH_ROOT" \
  -seed 2025

"$BUILDER" \
  -dataset toy -N 64 -dataset_path "$VECTOR_DIR/data.bin" \
  -attrs_path "$ATTRS" -attr_dim 3 -segments_per_attr 2 \
  -index_dir "$INDEX_DIR" -remaining_labels_path "$REMAINING_LABELS" \
  -initial_size 32 -k 8 -ef_construction 32 -ef_max 64 -alpha 1.2 \
  -min_cell_size 8 -seed 2025

echo "[smoke] query before insertion"
"$QUERY" \
  -dataset toy -N 64 -dataset_path "$VECTOR_DIR/data.bin" \
  -query_path "$VECTOR_DIR/query.bin" -attrs_path "$ATTRS" -attr_dim 3 \
  -segments_per_attr 2 -index_dir "$INDEX_DIR" \
  -groundtruth_root "$GROUNDTRUTH_ROOT" -query_num 8 -query_k 3 \
  -search_ef 32 -candidate_pool_size 16

echo "[smoke] insert remaining vectors and query updated index"
"$INSERT_AND_QUERY" \
  -dataset toy -N 64 -dataset_path "$VECTOR_DIR/data.bin" \
  -query_path "$VECTOR_DIR/query.bin" -attrs_path "$ATTRS" -attr_dim 3 \
  -segments_per_attr 2 -index_dir "$INDEX_DIR" \
  -remaining_labels_path "$REMAINING_LABELS" \
  -groundtruth_root "$GROUNDTRUTH_ROOT" -query_num 8 -query_k 3 \
  -search_ef 32 -candidate_pool_size 16

echo "CELL_DSG_SMOKE_OK"

