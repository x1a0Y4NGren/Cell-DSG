# Cell-DSG

Cell-DSG is a research implementation for incremental multi-attribute range-filtered approximate nearest-neighbor search (RFANNS). It partitions the secondary-attribute space into fixed equal-width cells. Each non-empty cell is materialized as either a local Dynamic Segment Graph (DSG) or a small exact list. Queries route to intersecting cells, allocate local candidate budgets, merge and deduplicate candidates, apply the complete attribute predicate, and rerank by exact vector distance. An insertion updates one cell and can promote an exact list to a local DSG.

This implementation is **insertion-only**. It does not provide deletion, concurrent query/update guarantees, dynamic cell split/merge, adaptive repartitioning, or cross-cell graph edges. The paper workload performs updates and queries sequentially.

## Method

For three attributes `(a_0, a_1, a_2)`, Cell-DSG uses `a_0` as the ordered primary attribute inside each local DSG and partitions `(a_1, a_2)` into `S x S` logical cells. Cell IDs use mixed-radix encoding; only non-empty cells are stored. Small cells remain exact lists until an insertion reaches `min_cell_size`, when that cell is promoted once to a DSG. Metadata records the logical layout, non-empty cells, per-cell representation, and `indexed_label_count` needed for static and dynamic loading.

## Repository structure

- `include/`, `src/`: DSG, Cell-DSG, workload, metadata, baseline, and utility libraries.
- `apps/`: static, dynamic, baseline, ground-truth, tuning, and unified online-dynamic CLIs.
- `scripts/`: deterministic toy data, build/smoke helpers, experiment runners, and collectors.
- `analysis/phase61/`: formal online-dynamic aggregation and plotting scripts.
- `configs/`: reproducibility configuration templates with no machine-local paths.
- `tests/`: C++ unit tests and Python CLI/runner/collector tests.
- `third_party/hnswlib/`: embedded hnswlib-derived headers and Apache-2.0 license.

## Requirements

- A C++17 compiler with OpenMP support.
- CMake 3.16 or newer.
- Python 3.8 or newer (standard library for the smoke test).
- Bash for runners and the smoke workflow.
- `/usr/bin/time` for the formal online-dynamic runner.
- Matplotlib only when formal plot generation is enabled.

### WSL / Ubuntu

```bash
sudo apt update
sudo apt install -y build-essential cmake python3 time
```

### Native Windows

Use an MSYS2 UCRT64 shell because inherited DSG applications use POSIX interfaces. Install `mingw-w64-ucrt-x86_64-toolchain`, `mingw-w64-ucrt-x86_64-cmake`, `make`, and `python`, then run the same CMake commands below from that shell. WSL is the reference environment used for the release verification.

## Build

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

The equivalent helper is:

```bash
bash scripts/build.sh
```

## Quick start

After building, run:

```bash
bash scripts/run_smoke_test.sh
```

The script creates deterministic 64-point data in a temporary directory, generates attributes and exact ground truth, builds a 32-point dynamic Cell-DSG, runs a query before insertion, inserts the remaining 32 points, and queries the updated index. It prints build/query metrics followed by:

```text
CELL_DSG_SMOKE_OK
```

The temporary data and indexes are removed automatically. This workflow validates the program chain only; it is not paper-scale evidence.

## Data format

Datasets are not bundled. Binary vectors begin with little-endian `uint32 count` and `uint32 dimension`, followed by row-major IEEE-754 `float32` values. Attribute, range, ground-truth, split, and online-workload formats are described in [docs/data-formats.md](docs/data-formats.md).

The default convention for local inputs is:

```text
data/
└── deep100k/
    ├── data.bin
    ├── query.bin
    ├── attributes.bin
    ├── initial_labels.bin
    ├── remaining_labels.bin
    ├── split.json
    └── reference_groundtruth/
```

All runners accept paths through CLI flags or environment variables; this layout is not hard-coded.

## Running Cell-DSG

The principal standalone programs are:

```bash
build/apps/build_cell_dsg_index --help
build/apps/query_cell_dsg_index --help
build/apps/build_dynamic_cell_dsg_index --help
build/apps/insert_and_query_dynamic_cell_dsg_index --help
build/apps/run_online_dynamic_method --help
```

Use the static all-methods runner for a shared workload:

```bash
DATASET_PATH=/path/to/data.bin \
QUERY_PATH=/path/to/query.bin \
BUILD_DIR=build \
bash scripts/multi_attr/experiments/run_static_all_methods.sh
```

Use the dynamic all-methods runner for the earlier dynamic comparison harness:

```bash
DATASET_PATH=/path/to/data.bin \
QUERY_PATH=/path/to/query.bin \
ATTRS=/path/to/attributes.bin \
GT_ROOT=/path/to/reference_groundtruth \
BUILD_DIR=build \
bash scripts/multi_attr/experiments/run_dynamic_all_methods.sh
```

## Running baselines

The repository includes these comparison implementations:

- **HNSW-PF:** ordinary vector-only hnswlib search followed by the complete attribute predicate. Incremental insertion comes from hnswlib; predicate-aware traversal is not claimed.
- **Primary-DSG:** an adapted baseline that indexes only `a_0` with DSG and post-filters the secondary attributes.
- **Exact and indexed prefilter:** project baselines that prefilter eligible labels before exact vector reranking.
- **WinFilter-style:** a project adaptation of the published window-filter design. It is not a source copy or a faithful claim of every upstream WinFilter detail.
- **WinFilter-P1/P3/P5:** batch-rebuild dynamic adaptations. P1 rebuilds after every batch. P3 and P5 rebuild every three or five batches; between rebuilds, Periodic-Stale queries the snapshot, while Periodic-Delta additionally exact-scans the pending labels.

These dynamic adaptations are project additions; they are not native incremental capabilities of the published WinFilter method.

## Dynamic update-then-query evaluation

The unified formal entry point is:

```bash
set -a
source configs/paper_deep100k.env.example
set +a
bash scripts/multi_attr/experiments/run_phase61_online_dynamic.sh
```

Copy the environment template and replace only its `/path/to/...` inputs and output directory. The runner refuses to overwrite an existing result root, validates inputs and split manifests, uses disjoint validation/test query partitions for recall-matched selection, runs each method, collects strict JSONL records, aggregates CSV summaries, and optionally renders plots.

## Reproducing paper experiments

The audited formal setup uses:

- DEEP-100K: the first 100,000 96-dimensional float vectors from the DEEP descriptor benchmark associated with Babenko and Lempitsky, *Efficient Indexing of Billion-Scale Datasets of Deep Descriptors* (CVPR 2016, DOI `10.1109/CVPR.2016.226`). Obtain the dataset from its provider; redistribution is not included here.
- 10,000 available query vectors, with 1,200 used by the workload: 200 validation and 1,000 test queries.
- Three integer attributes: `a_0` is the primary attribute and `a_1,a_2` are secondary attributes.
- Synthetic-attribute rule: `a_0 = label`; each secondary value is drawn independently and uniformly as an integer in `[0, N-1]` using Python `random.Random(seed)` and seed 2025.
- Initial size 25,000; insertion batches of 5,000; final size 100,000; 15 insertion stages.
- `S=4`, `min_cell_size=64`, `dsg_k=16`, `dsg_ef_construction=200`, `dsg_ef_max=500`, and `dsg_alpha=1.2`.
- Range ratios 1%, 8%, and 64%; `query_k=10`.
- Fixed budget: `search_ef=200`, `candidate_pool_size=100`.
- Recall-matched mode: parameters selected on validation queries, frozen, then evaluated on disjoint test queries.
- Cell-DSG, HNSW-PF, Primary-DSG, WinFilter-P1, WinFilter-P3, and WinFilter-P5.
- Repeat seeds 2025 through 2029 in the recorded formal run.

Prepare attributes and the deterministic initial/remaining split:

```bash
python3 scripts/multi_attr/generate_synthetic_attrs.py \
  --N 100000 --attr-dim 3 --seed 2025 --value-max 99999 \
  --output data/deep100k/attributes.bin

build/apps/generate_dynamic_label_split \
  -N 100000 -seed 2025 -initial_size 25000 \
  -initial_labels_path data/deep100k/initial_labels.bin \
  -remaining_labels_path data/deep100k/remaining_labels.bin \
  -sidecar_path data/deep100k/split.json
```

Generate the exact reference predicates/ground truth with `generate_groundtruth_multi_attr --help`, then point `REFERENCE_RANGES_ROOT` at the resulting root. The formal runner regenerates the 1%/8%/64% predicates and refuses to proceed unless the first 1,000 test predicates exactly match those references. See the environment template for all audited parameters.

Main outputs are written under the chosen result root:

```text
raw/                    strict per-repeat JSONL and collected checkpoint records
tuning/                 selected recall-matched parameters and trial summaries
aggregated/             median/IQR, quality, maintenance, resource, and strategy CSVs
tables/                  compact table CSVs
figures/                 optional generated plots
run_config.json          immutable run configuration and input hashes
workload/                generated ranges and online ground truth
```

Use the retained collector and aggregator directly when needed:

```bash
python3 scripts/multi_attr/experiments/collect_phase61_online_dynamic.py --help
python3 analysis/phase61/aggregate_online_dynamic.py --help
```

## Output metrics

- **Recall:** top-k overlap with exact ground truth.
- **QueryQPS:** measured queries per second for the reported query phase.
- **BuildTimeMs:** initial index construction time in milliseconds.
- **InsertTimeMs:** time spent incorporating an insertion batch.
- **MaintenanceTimeMs:** cumulative index-maintenance time; for rebuild baselines this includes rebuild work.
- **IndexSizeBytes:** serialized or measured index bytes under the method's output contract.
- **Peak RSS:** maximum resident-set size reported by `/usr/bin/time -v`.
- **rebuild count:** number of full WinFilter-style builds; formal totals include the initial construction, while insertion-phase counts exclude it when explicitly labeled.

## Limitations

- Sequential insertion only; no deletion or concurrent update/query guarantee.
- Fixed cell boundaries; no online split, merge, or repartitioning.
- No cross-cell graph edges.
- The formal evaluation is one controlled DEEP-100K workload and does not establish universal behavior.
- WinFilter-style results describe this repository's adaptations, not native upstream dynamic support.
- The smoke workflow checks compatibility, not research performance.

## Third-party components

Cell-DSG builds on the MIT-licensed Rutgers Dynamic Segment Graph implementation. Embedded hnswlib-derived headers are Apache-2.0 licensed and isolated under `third_party/hnswlib/`. See [NOTICE](NOTICE) and [docs/release-audit.md](docs/release-audit.md).

## Citation

The source code and reproducibility artifact are publicly available at:

https://github.com/x1a0Y4NGren/Cell-DSG

The repository metadata identifies **Chengde Yang** as the software author.
A formal paper citation will be added after publication. For reproducibility,
please cite the release or exact commit used in an experiment.

## License

Project and Dynamic Segment Graph-derived code is distributed under the root [MIT license](LICENSE). The embedded hnswlib-derived component remains under its [Apache License 2.0](third_party/hnswlib/LICENSE).
