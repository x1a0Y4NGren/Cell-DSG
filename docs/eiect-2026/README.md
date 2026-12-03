# EIECT 2026 experiments

This guide accompanies *Efficient Indexing for Multi-Attribute Range-Filtered Approximate Nearest Neighbor Search*, EIECT 2026 ([DOI](https://doi.org/10.1109/EIECT71327.2026.11771819)). The CSVs contain archived measurements. A new run records its checkout and produces new timings.

| Paper item | Workload | Archived summary |
| --- | --- | --- |
| Table I | Recall-matched QPS at the 100K checkpoint on DEEP, SIFT, and GIST | [Table I CSV](table-1.csv) |
| Figure 2a | SIFT-100K with uniform and controlled Zipf attributes | [Figure 2 CSV](figure-2.csv) |
| Figure 2b | SIFT at 100K, 250K, 500K, and 1M vectors | [Figure 2 CSV](figure-2.csv) |
| Figure 2c | One-time promotion from an exact list to a DSG | [Figure 2 CSV](figure-2.csv) |
| Figure 2d | Sensitivity to segments per attribute and the promotion threshold | [Figure 2 CSV](figure-2.csv) |

[Sources and checksums](sources.md) identifies each historical run and the available evidence. The archived summaries cover the table and all four panels. The original SIFT/GIST formal run and the distribution and scalability result trees are missing at their recorded locations. Only run the commands below if you want to generate new measurements.

## Setup

Use Linux or WSL with a C++17 compiler, OpenMP, CMake, Bash, Python 3.9+, and GNU time. The commands below assume the repository root and a clean Git checkout. NumPy is used for distribution and shared-workload tools. Install Matplotlib for plotting. Set `BUILD_DIR` to the absolute path to a Release build from the checkout. Use separate directories for external data and experiment outputs. Keep sufficient disk and memory for the selected workload. The formal runners enforce their configured resource checks.

```bash
export BUILD_DIR="$PWD/build"
export DATA_ROOT=/path/to/cell-dsg-data
export EXP_ROOT=/path/to/cell-dsg-experiments
mkdir -p "$EXP_ROOT"
cmake -S . -B "$BUILD_DIR" -DCMAKE_BUILD_TYPE=Release
cmake --build "$BUILD_DIR" -j
ctest --test-dir "$BUILD_DIR" --output-on-failure
bash scripts/run_smoke_test.sh
```

The smoke test uses 64 synthetic points. Table I uses squared L2 distance, three integer attributes, an initial 25,000 points, and fifteen batches of 5,000. It evaluates `k=10` at range ratios 1%, 8%, and 64%. The validation split selects parameters once per repeat, and the held-out test split determines qualification. DEEP and SIFT use 200 validation and 1,000 test queries. GIST uses 100 validation and 900 test queries. The five repeat seeds are 2025 through 2029. See [seed semantics](../experiments/phase7-formal-seed-semantics.md).

## Table I

### DEEP-100K

Obtain the DEEP vectors from the [dataset provider](https://research.yandex.com/blog/benchmarks-for-billion-scale-similarity-search). The historical run used the first 100,000 rows of `base.10M.fbin` and the original `query.public.10K.fbin`. Both use the [binary vector format](../data-formats.md). Set the copied template's `DATASET_PATH` to the prepared prefix and `QUERY_PATH` to the query file. This command prepares the base prefix without loading the rest of the file.

```bash
python3 - /path/to/base.10M.fbin /path/to/deep-100k.fbin <<'PY'
import struct
import sys

with open(sys.argv[1], "rb") as source:
    count, dimensions = struct.unpack("<II", source.read(8))
    if count < 100000 or dimensions != 96:
        raise ValueError("expected a DEEP base with at least 100,000 96D vectors")
    byte_count = 100000 * dimensions * 4
    vectors = source.read(byte_count)
    if len(vectors) != byte_count:
        raise ValueError("truncated DEEP base")
with open(sys.argv[2], "xb") as prefix:
    prefix.write(struct.pack("<II", 100000, dimensions))
    prefix.write(vectors)
PY
```

Verify both files against the [historical input hashes](sources.md#table-i).

Copy [the DEEP template](../../configs/paper_deep100k.env.example) to `$EXP_ROOT/deep.env`. Fill in its data, query, attribute, split, ground-truth and output paths. `RESULT_ROOT` must be a new path. Load the template and prepare the remaining inputs as follows.

```bash
set -a
source "$EXP_ROOT/deep.env"
set +a
mkdir -p "$(dirname "$ATTRS_PATH")" "$(dirname "$INITIAL_LABELS_PATH")" \
  "$(dirname "$REMAINING_LABELS_PATH")" "$(dirname "$SPLIT_SIDECAR_PATH")" \
  "$REFERENCE_RANGES_ROOT"
python3 scripts/multi_attr/generate_synthetic_attrs.py \
  --N "$N" --attr-dim "$ATTR_DIM" --seed "$WORKLOAD_SEED" \
  --value-max "$((N - 1))" --output "$ATTRS_PATH"
"$BUILD_DIR/apps/generate_dynamic_label_split" \
  -N "$N" -seed "$WORKLOAD_SEED" -initial_size "$INITIAL_SIZE" \
  -initial_labels_path "$INITIAL_LABELS_PATH" \
  -remaining_labels_path "$REMAINING_LABELS_PATH" -sidecar_path "$SPLIT_SIDECAR_PATH"
"$BUILD_DIR/apps/generate_groundtruth_multi_attr" \
  -dataset "$DATASET" -N "$N" -dataset_path "$DATASET_PATH" -query_path "$QUERY_PATH" \
  -attrs_path "$ATTRS_PATH" -attr_dim "$ATTR_DIM" -query_num "$REFERENCE_QUERY_COUNT" \
  -query_k "$QUERY_K" -groundtruth_root "$REFERENCE_RANGES_ROOT" -seed "$WORKLOAD_SEED"
bash scripts/multi_attr/experiments/run_phase61_online_dynamic.sh
```

The runner checks the generated test-range prefixes against the ground-truth references. Table I uses the four comparison methods at the final checkpoint in `aggregated/final_checkpoint_summary.csv` with test qualification checked against `raw/checkpoint_metrics.csv`. If `$BUILD_DIR` points to a different directory, update `BUILD_DIR` in the copied template as well.

### SIFT-100K and GIST-100K

Follow [data acquisition and pilot setup](../datasets/sift-gist-pilot.md) to verify and prepare the TEXMEX archives and run the resource pilot. Use `$EXP_ROOT/phase7-pilot` as its output root. The formal runner reads both pilot workload manifests and uses the original download and conversion manifests to check the data.

```bash
export SIFT_CONFIG=configs/formal_sift100k.env.example
export GIST_CONFIG=configs/formal_gist100k.env.example
export PHASE7_PILOT_RESULT_ROOT="$EXP_ROOT/phase7-pilot"
export FROZEN_EXPERIMENT_COMMIT="$(git rev-parse HEAD)"
export THREAD_COUNT=8
export RESULT_ROOT="$EXP_ROOT/phase7-formal"
bash scripts/multi_attr/experiments/run_phase7_multidataset_formal.sh
```

Read `comparison/recall_matched_median_iqr.csv` and `comparison/recall_matched_test_qualified.csv` under the formal result root. `DRY_RUN=1` validates configuration and input manifests without launching the five-repeat evaluation.

## Figure 2

### (a) Attribute distribution

Use the matched-predicate [distribution template](../../configs/formal_phase8_distribution.env.example), the completed SIFT/GIST resource pilot, and the SIFT-100K Cell-DSG workload from the formal run.

```bash
export DISTRIBUTION_ROOT="$EXP_ROOT/phase8-distribution"
python3 scripts/multi_attr/experiments/run_phase8_distribution_formal.py \
  --mode formal --config configs/formal_phase8_distribution.env.example \
  --frozen-commit "$(git rev-parse HEAD)" --result-root "$DISTRIBUTION_ROOT" \
  --formal-reference-root "$EXP_ROOT/phase7-formal/sift100k/raw/seed_2025/cell" \
  --pilot-resource-root "$EXP_ROOT/phase7-pilot"
```

Panel (a) takes 1% recall-matched QPS and qualification from `recall_matched_results.csv` and `qualification_summary.csv` for uniform and Zipf exponents 0.50, 0.75, and 0.90.

### (b) SIFT scalability

Prepare all four SIFT scales from the verified source vectors. The preparation validates the 100K prefix against the distribution workload. Shared workload generation takes the uniform 100K reference ranges.

```bash
export SCALE_ROOT="$DATA_ROOT/sift1m/scalability"
export SHARED_ROOT="$EXP_ROOT/phase8-shared-workloads"
export SCALABILITY_ROOT="$EXP_ROOT/phase8-scalability"
python3 scripts/datasets/prepare_sift_scalability.py \
  --base "$DATA_ROOT/sift1m/raw/sift_base.fvecs" --query "$DATA_ROOT/sift1m/raw/sift_query.fvecs" \
  --step2-data "$DATA_ROOT/sift1m/prepared/data.bin" \
  --step2-attributes "$DATA_ROOT/sift1m/pilot100k/attributes.bin" \
  --split-generator "$BUILD_DIR/apps/generate_dynamic_label_split" --output "$SCALE_ROOT"
python3 scripts/multi_attr/experiments/prepare_phase8_scalability_workloads.py \
  --dataset-root "$SCALE_ROOT" \
  --frozen-ranges-root "$DISTRIBUTION_ROOT/child_runs/uniform/seed_2025/cell/workload/ranges" \
  --auditor "$BUILD_DIR/apps/audit_distribution_preflight" \
  --generator "$BUILD_DIR/apps/generate_online_dynamic_workload" --output "$SHARED_ROOT"
```

Copy [the scalability template](../../configs/formal_phase8_scalability.env.example) to `$EXP_ROOT/scalability.env`. Set `BUILD_DIR` and `STEP2_FROZEN_COMMIT` to the absolute build path and the Git commit recorded by the distribution run. Set `STEP2_CHECKSUMS_SHA256` to the first field printed by `sha256sum "$DISTRIBUTION_ROOT/checksums.json"`. Keep the other settings for the paper protocol.

```bash
python3 scripts/multi_attr/experiments/run_phase8_scalability_formal.py \
  --mode preflight --config "$EXP_ROOT/scalability.env" \
  --frozen-commit "$(git rev-parse HEAD)" --result-root "$SCALABILITY_ROOT" \
  --scale-root "$SCALE_ROOT" --shared-workload-root "$SHARED_ROOT" \
  --step2-result-root "$DISTRIBUTION_ROOT"
```

For a new formal evaluation, the orchestrator also requires a pilot (`--mode pilot`) and binds the formal checkout to the pilot source and its immediate child commit before accepting `--mode formal` with the same result root. The public snapshot carries the tooling and provenance for the paper run. The historical pilot checkout and its result tree are needed to resume that run. Panel (b) draws from `scalability_summary.csv` and the per-run status records. Resource-limited or unattempted coordinates have no numeric QPS.

### (c–d) Promotion and parameter sensitivity

Copy [the promotion and sensitivity template](../../configs/phase8_step4_reviewer_experiments.env.example) to `$EXP_ROOT/promotion-sensitivity.env`. Set `STEP4_STEP2_ROOT` to the certified distribution root, `STEP4_SHARED_WORKLOAD_ROOT` to the shared `100k` subdirectory, and `STEP4_SCALE_ROOT` to the SIFT scale root. Set `STEP4_STEP2_FROZEN_COMMIT` and `STEP4_STEP2_CATALOG_SHA256` from that distribution run. The wrapper takes `HEAD` from the clean checkout and uses its `build/` unless `STEP4_BUILD_DIR` is supplied.

```bash
set -a
source "$EXP_ROOT/promotion-sensitivity.env"
set +a
result_root="$PWD/results/phase8-step4-reviewer-experiments-001"
bash scripts/multi_attr/experiments/run_phase8_step4_reviewer_experiments.sh dry-run "$result_root"
```

The runner requires the designated result root shown above. After the input check, use `run` and then `certify` with the same root for a new experiment. Historical repair modes bind to the original commits and attempt manifests. Panel (c) uses `promotion_summary.csv` and the promotion microbenchmark. Panel (d) uses `sensitivity_summary.csv`, normalizing QPS to `S=4, m=64`.
