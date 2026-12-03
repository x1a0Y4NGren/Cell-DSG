# SIFT100K and GIST100K multidataset pilot

The pilot reuses the sequential update-then-query engine. It runs SIFT-100K
first and GIST-100K second with a fixed thread count and seed 2025. It checks
data preparation and measures the resources needed for the five-repeat runs.

Run these commands from the repository root in Ubuntu or WSL. Set `DATA_ROOT`
to a writable directory outside the repository and `BUILD_DIR` to the directory
containing your Release build. The [source record](sift-gist-sources.md) gives the
upstream dataset locations and checksums.

```bash
export DATA_ROOT=/path/to/datasets
export BUILD_DIR="$PWD/build"

python3 scripts/datasets/download_texmex_dataset.py \
  --dataset sift1m --download-dir "$DATA_ROOT/downloads" \
  --raw-dir "$DATA_ROOT/sift1m/raw"
python3 scripts/datasets/prepare_texmex_dataset.py \
  --base "$DATA_ROOT/sift1m/raw/sift_base.fvecs" \
  --query "$DATA_ROOT/sift1m/raw/sift_query.fvecs" \
  --output-dir "$DATA_ROOT/sift1m/prepared" --base-limit 100000
python3 scripts/datasets/prepare_multidataset_pilot.py \
  --dataset sift100k --data "$DATA_ROOT/sift1m/prepared/data.bin" \
  --query "$DATA_ROOT/sift1m/prepared/query.bin" \
  --conversion-manifest "$DATA_ROOT/sift1m/prepared/conversion_manifest.json" \
  --build-dir "$BUILD_DIR" \
  --attribute-generator scripts/multi_attr/generate_synthetic_attrs.py \
  --split-generator "$BUILD_DIR/apps/generate_dynamic_label_split" \
  --output-dir "$DATA_ROOT/sift1m/pilot100k" \
  --manifest "$DATA_ROOT/sift1m/pilot100k/dataset_manifest.json"

python3 scripts/datasets/download_texmex_dataset.py \
  --dataset gist1m --download-dir "$DATA_ROOT/downloads" \
  --raw-dir "$DATA_ROOT/gist1m/raw"
python3 scripts/datasets/prepare_texmex_dataset.py \
  --base "$DATA_ROOT/gist1m/raw/gist_base.fvecs" \
  --query "$DATA_ROOT/gist1m/raw/gist_query.fvecs" \
  --output-dir "$DATA_ROOT/gist1m/prepared" --base-limit 100000
python3 scripts/datasets/prepare_multidataset_pilot.py \
  --dataset gist100k --data "$DATA_ROOT/gist1m/prepared/data.bin" \
  --query "$DATA_ROOT/gist1m/prepared/query.bin" \
  --conversion-manifest "$DATA_ROOT/gist1m/prepared/conversion_manifest.json" \
  --build-dir "$BUILD_DIR" \
  --attribute-generator scripts/multi_attr/generate_synthetic_attrs.py \
  --split-generator "$BUILD_DIR/apps/generate_dynamic_label_split" \
  --output-dir "$DATA_ROOT/gist1m/pilot100k" \
  --manifest "$DATA_ROOT/gist1m/pilot100k/dataset_manifest.json"
```

After inspecting the manifests, launch the serial pilot into a new output
directory.

```bash
export RESULT_ROOT="$PWD/results/phase7-multidataset-pilot-001"
export SIFT_CONFIG=configs/pilot_sift100k.env.example
export GIST_CONFIG=configs/pilot_gist100k.env.example
export THREAD_COUNT=8
bash scripts/multi_attr/experiments/run_phase7_multidataset_pilot.sh
```

Both datasets use 100,000 points, three attributes, initial size 25,000,
5,000-point batches, 15 insertion stages, range ratios 1%, 8%, and 64%, and
`query_k=10`. The four methods are Cell-DSG, HNSW-PF, Primary-DSG, and
WinFilter-P1. Fixed search settings are `search_ef=200` and
`candidate_pool_size=100`; Cell-DSG uses `S=4`, `min_cell_size=64`, `dsg_k=16`,
`dsg_ef_construction=200`, `dsg_ef_max=500`, and `dsg_alpha=1.2`. Recall
matching tunes on validation queries and evaluates the frozen choice on the
disjoint test split.

The result root contains `sift100k/`, `gist100k/`, copied dataset manifests,
cross-dataset `comparison/` tables and figures, `environment.json`,
`commands.sh`, `pilot_decision.md`, and a completion marker. Existing result
roots are never overwritten; failed staging trees are preserved with a
`.failed.<UTC timestamp>` suffix.

