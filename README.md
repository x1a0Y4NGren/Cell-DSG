# Cell-DSG

Cell-DSG is a research implementation for incremental multi-attribute range-filtered approximate nearest-neighbor search (RFANNS). It partitions the secondary-attribute space into fixed equal-width cells. Each non-empty cell is materialized as either a local Dynamic Segment Graph (DSG) or a small exact list. Queries route to intersecting cells, allocate local candidate budgets, merge and deduplicate candidates, apply the complete attribute predicate, and rerank by exact vector distance. An insertion updates one cell and can promote an exact list to a local DSG.

This implementation is **insertion-only**. It does not provide deletion, concurrent query/update guarantees, dynamic cell split/merge, adaptive repartitioning, or cross-cell graph edges. The paper workload performs updates and queries sequentially.

**EIECT 2026 paper:** [Efficient Indexing for Multi-Attribute Range-Filtered Approximate Nearest Neighbor Search](https://doi.org/10.1109/EIECT71327.2026.11771819), Chengde Yang, Wenjian Xu, and Lei Zhang, pp. 1217–1220. See the [experiment guide](docs/eiect-2026/README.md) for the paper's workloads, commands, and archived result summaries.

## Method

For three attributes `(a_0, a_1, a_2)`, Cell-DSG uses `a_0` as the ordered primary attribute inside each local DSG and partitions `(a_1, a_2)` into `S x S` logical cells. Cell IDs use mixed-radix encoding; only non-empty cells are stored. Small cells remain exact lists until an insertion reaches `min_cell_size`, when that cell is promoted once to a DSG. Metadata records the logical layout, non-empty cells, per-cell representation, and `indexed_label_count` needed for static and dynamic loading.

## Repository structure

- `include/`, `src/`: DSG, Cell-DSG, workload, metadata, baseline, and utility libraries.
- `apps/`: static, dynamic, baseline, ground-truth, tuning, and unified online-dynamic CLIs.
- `scripts/`: deterministic toy data, build/smoke helpers, experiment runners, and collectors.
- `analysis/`: aggregation and plotting scripts for the paper workloads.
- `configs/`: reproducibility configuration templates with no machine-local paths.
- `tests/`: C++ unit tests and Python CLI/runner/collector tests.
- `third_party/hnswlib/`: embedded hnswlib-derived headers and Apache-2.0 license.

## Requirements

- A C++17 compiler with OpenMP support.
- CMake 3.16 or newer.
- Python 3.9 or newer. The smoke test uses the standard library.
- Bash for runners and the smoke workflow.
- `/usr/bin/time` for the formal online-dynamic runner.
- NumPy for the distribution and shared-workload tooling. Matplotlib is used to generate experiment plots.

### WSL / Ubuntu

```bash
sudo apt update
sudo apt install -y build-essential cmake python3 time
```

### Native Windows

Use an MSYS2 UCRT64 shell because inherited DSG applications use POSIX interfaces. Install `mingw-w64-ucrt-x86_64-toolchain`, `mingw-w64-ucrt-x86_64-cmake`, `make`, and `python`, then run the same CMake commands below from that shell. Use Linux or WSL for the formal runners that monitor Linux process resources.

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

## Paper experiments

The paper evaluates sequential insertion and range-filtered queries on DEEP-100K, SIFT-100K, and GIST-100K. It also studies attribute skew, SIFT scalability through one million vectors, list-to-DSG promotion, and sensitivity to the cell partition and promotion threshold.

The [EIECT 2026 experiment guide](docs/eiect-2026/README.md) maps Table I and Figure 2 to the inputs, configurations, runners, and surviving results. The archived summaries are available as [Table I CSV](docs/eiect-2026/table-1.csv) and [Figure 2 CSV](docs/eiect-2026/figure-2.csv).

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
- The benchmark vectors are paired with synthetic attributes. QPS and resource-limit outcomes depend on the workload and machine.
- WinFilter-style results describe this repository's adaptations, not native upstream dynamic support.
- The smoke workflow checks compatibility, not research performance.

## Third-party components

Cell-DSG builds on the MIT-licensed Rutgers Dynamic Segment Graph implementation. Embedded hnswlib-derived headers are Apache-2.0 licensed and isolated under `third_party/hnswlib/`. See [NOTICE](NOTICE) and [docs/release-audit.md](docs/release-audit.md).

## Citation

Chengde Yang, Wenjian Xu, and Lei Zhang. [Efficient Indexing for Multi-Attribute Range-Filtered Approximate Nearest Neighbor Search](https://doi.org/10.1109/EIECT71327.2026.11771819). 2026 6th International Conference on Electronic Information Engineering and Computer Technology (EIECT), IEEE, pp. 1217–1220.

Use [CITATION.cff](CITATION.cff) or GitHub's **Cite this repository** menu to export the paper citation. When using the software, include the exact commit used for the experiment.

## License

Project and Dynamic Segment Graph-derived code is distributed under the root [MIT license](LICENSE). The embedded hnswlib-derived component remains under its [Apache License 2.0](third_party/hnswlib/LICENSE).
