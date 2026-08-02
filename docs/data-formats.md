# Data formats

All multibyte numeric fields are little-endian. Files are binary unless stated otherwise.

## Vectors

```text
uint32 count
uint32 dimension
float32 values[count][dimension]
```

The payload is row-major. Dataset and query files use the same format. The DEEP workload uses dimension 96.

## Attributes (`ATTR`, version 1)

```text
uint32 magic = 0x41545452
uint32 version = 1
uint64 point_count
uint32 attr_dim
int32 values[point_count][attr_dim]
```

For the controlled paper workload, `attr_dim=3`, `values[label][0]=label`, and the two secondary values are independent uniform integers in `[0, point_count-1]` produced by `random.Random(2025)`.

## Multi-attribute ranges (`MARG`, version 1)

```text
uint32 magic = 0x4D415247
uint32 version = 1
uint32 query_count
uint32 attr_dim
int32 bounds[query_count][attr_dim][2]
```

Each lower/upper pair is inclusive.

## Static exact ground truth (`MANN`, version 1)

```text
uint32 magic = 0x4D414E4E
uint32 version = 1
uint32 query_count
uint32 topk
int32 labels[query_count][topk]
```

Ground-truth labels are ordered by squared L2 distance with deterministic label tie-breaking. A sentinel is used when fewer than `topk` eligible labels exist; consumers validate this condition rather than inventing neighbors.

## Dynamic split artifacts

`generate_dynamic_label_split` writes versioned binary initial-label and remaining-label files plus a UTF-8 sidecar. The sidecar binds `N`, seed, initial-size or ratio semantics, file sizes, and SHA-256 digests. Online runners validate the sidecar before reading either label sequence.

## Cell-DSG indexes

A Cell-DSG directory contains versioned `meta.bin`, `cell_labels.bin`, and one `cell_<id>.dsg` file for each DSG-backed non-empty cell. Exact-list cells are represented by metadata/label records rather than a graph file. Metadata includes `indexed_label_count`, partition bounds, cell representation, and build parameters. These are generated artifacts and are ignored by Git.

## Online dynamic workload and output

The Phase 6.1 workload stores versioned ranges, query splits, and `online_groundtruth.odgt`. Method results are strict JSONL records. The collector verifies schema, configuration identity, method/checkpoint coverage, and manifests before producing CSV. Stable metric field names include `Recall`, `QueryQPS`, `BuildTimeMs`, `InsertTimeMs`, `MaintenanceTimeMs`, `IndexSizeBytes`, peak RSS fields from the resource logs, and `rebuild_count`.

