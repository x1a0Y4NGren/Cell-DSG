#!/usr/bin/env bash
# Keep shell syntax portable across Windows checkouts via .gitattributes.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BUILD_DIR="${BUILD_DIR:-$ROOT/build-phase1}"
PYTHON="${PYTHON:-python3}"
N="${N:-10000}"
ATTR_DIM="${ATTR_DIM:-3}"
SEED="${SEED:-2025}"
ATTRS="$ROOT/attributes/toy_N${N}_A${ATTR_DIM}_seed${SEED}.bin"
GT_ROOT="${GT_ROOT:-$ROOT/groundtruth/multi_attr/seed${SEED}}"
SOURCE_DATA="$ROOT/data/toy/data.bin"
DERIVED_DATA="$ROOT/groundtruth/multi_attr/derived_data/toy_N${N}_data.bin"

if [[ ! "$N" =~ ^[1-9][0-9]*$ ]] || ((${#N} == 1)); then
  echo "N must be an integer from 10 through the bundled toy point count" >&2
  exit 1
fi

DATASET_PATH="$("$PYTHON" - "$SOURCE_DATA" "$DERIVED_DATA" "$N" <<'PY'
import os
import struct
import sys
import tempfile

source, output, requested_text = sys.argv[1:]
requested = int(requested_text)
with open(source, "rb") as stream:
    header = stream.read(8)
    if len(header) != 8:
        raise SystemExit(f"invalid bundled toy vector header: {source}")
    point_count, dimension = struct.unpack("<II", header)
    expected_size = 8 + point_count * dimension * 4
    if os.path.getsize(source) != expected_size:
        raise SystemExit(f"invalid bundled toy vector payload: {source}")
    if requested > point_count:
        raise SystemExit(
            f"N={requested} exceeds bundled toy point count {point_count}"
        )
    if requested == point_count:
        print(source)
        raise SystemExit(0)
    payload = stream.read(requested * dimension * 4)

parent = os.path.dirname(output)
os.makedirs(parent, exist_ok=True)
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
print(output)
PY
)"

"$PYTHON" "$ROOT/scripts/multi_attr/generate_synthetic_attrs.py" \
  --N "$N" --attr-dim "$ATTR_DIM" --seed "$SEED" --value-max "$((N - 1))" \
  --output "$ATTRS"

"$BUILD_DIR/apps/generate_groundtruth_multi_attr" \
  -dataset toy -N "$N" \
  -dataset_path "$DATASET_PATH" \
  -query_path "$ROOT/data/toy/query.bin" \
  -attrs_path "$ATTRS" -attr_dim "$ATTR_DIM" \
  -query_num 1000 -query_k 10 -groundtruth_root "$GT_ROOT" -seed "$SEED"

"$BUILD_DIR/apps/query_multi_attr_prefilter" \
  -dataset toy -N "$N" \
  -dataset_path "$DATASET_PATH" \
  -query_path "$ROOT/data/toy/query.bin" \
  -attrs_path "$ATTRS" -attr_dim "$ATTR_DIM" \
  -query_num 1000 -query_k 10 -groundtruth_root "$GT_ROOT"
