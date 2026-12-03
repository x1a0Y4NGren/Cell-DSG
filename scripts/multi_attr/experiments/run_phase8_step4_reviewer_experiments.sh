#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 2 ]]; then
  echo "usage: $0 preflight|dry-run|run|status|certify RESULT_ROOT" >&2
  exit 2
fi

mode=$1
result_root=$2
script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo=${STEP4_REPO:-$(cd "$script_dir/../../.." && pwd)}
runner=$script_dir/run_phase8_step4_reviewer_experiments.py

if [[ "$mode" == status ]]; then
  exec python3 "$runner" --mode status --result-root "$result_root"
fi

step2_root="${STEP4_STEP2_ROOT:?set STEP4_STEP2_ROOT to the certified distribution results directory}"
shared_workload_root="${STEP4_SHARED_WORKLOAD_ROOT:?set STEP4_SHARED_WORKLOAD_ROOT to the shared SIFT-100K workload directory}"
scale_root="${STEP4_SCALE_ROOT:?set STEP4_SCALE_ROOT to the prepared SIFT scalability directory}"
for input_root in "$step2_root" "$shared_workload_root" "$scale_root"; do
  if [[ ! -d "$input_root" ]]; then
    echo "Step 4 input directory does not exist: $input_root" >&2
    exit 2
  fi
done

if [[ -n "${STEP4_FROZEN_COMMIT:-}" ]]; then
  frozen_commit=$STEP4_FROZEN_COMMIT
elif git -C "$repo" rev-parse HEAD >/dev/null 2>&1; then
  frozen_commit=$(git -C "$repo" rev-parse HEAD)
elif command -v git.exe >/dev/null 2>&1 && command -v wslpath >/dev/null 2>&1; then
  frozen_commit=$(git.exe -C "$(wslpath -w "$repo")" rev-parse HEAD | tr -d '\r')
else
  echo "cannot resolve Step 4 frozen commit; set STEP4_FROZEN_COMMIT" >&2
  exit 2
fi

args=(
  --mode "$mode"
  --result-root "$result_root"
  --repo "$repo"
  --build-dir "${STEP4_BUILD_DIR:-$repo/build}"
  --step2-root "$step2_root"
  --shared-workload-root "$shared_workload_root"
  --scale-root "$scale_root"
  --frozen-commit "$frozen_commit"
  --step2-frozen-commit "${STEP4_STEP2_FROZEN_COMMIT:-b34a251ede8354fb2aba7d3e5c491c3146888fe7}"
  --step2-catalog-sha256 "${STEP4_STEP2_CATALOG_SHA256:-cf52ac0df0a90f965e39d32abd4685abef9a607d3de121af34dc892fd0ee00c0}"
)

exec python3 "$runner" "${args[@]}"

