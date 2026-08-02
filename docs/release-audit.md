# Public release audit

## Read-only inputs

- Development source commit: `d25d94d29ebbc79cf257b7f48bfcac2bceda8cf8`.
- Formal experiment configuration commit: `a7f95441aa6c9918b0753811fa617e387139db6a`.
- The formal result directory and paper project were inspected read-only.
- An unrelated uncommitted paper-asset generator change was present in the source worktree and was excluded.

## Retained manifest

- DSG core and utilities required by Cell-DSG.
- Cell partitioning, metadata, static and dynamic Cell-DSG, online workload, online backends, and result metrics.
- HNSW-PF, Primary-DSG, exact prefilter, indexed prefilter, WinFilter-style, Periodic-Stale, and Periodic-Delta comparison implementations used by retained experiments.
- Static, dynamic, and online-dynamic CLI applications.
- Synthetic-attribute, toy, static-all-methods, dynamic-all-methods, formal online-dynamic, tuning, collection, aggregation, and plotting scripts.
- C++ unit tests and Python CLI/runner/collector tests relevant to the public artifact.

## Excluded manifest

- `.git`, source worktrees, build directories, temporary directories, caches, IDE files, compiled binaries, libraries, logs, and profiler outputs.
- DEEP and toy data files, ground truth, split files, materialized indexes, `cell_*.dsg`, and full raw experiment results.
- `DSG.pdf`, the paper/Overleaf project, phase 6.2 paper-asset code and tests, generated figures, historical phase plans/specifications, and obsolete benchmarks.
- Local path configuration, GitHub Desktop state, remote repository configuration, and credentials.

## License evidence

- The upstream Rutgers Dynamic Segment Graph repository redirects to `rutgers-db/Dynamic-Range-Filtering-ANNS` and declares the MIT license; the retained root license text matches that grant.
- Embedded hnswlib-derived headers come from the `nmslib/hnswlib` Apache-2.0 project and are distributed with its full license under `third_party/hnswlib/`.
- WinFilter-style code in this repository is a local adapted implementation based on the published method description. It is not copied from an upstream WinFilter codebase and is not presented as native incremental WinFilter functionality.
