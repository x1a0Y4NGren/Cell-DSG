# Phase 7 formal seed semantics

This record freezes the seed interpretation for the five-repeat SIFT100K and
GIST100K formal evaluation. It is part of the experiment protocol, not a paper
claim.

## Dataset generation seed

The prepared base/query vectors are deterministic prefixes of the verified
TEXMEX SIFT1M and GIST1M artifacts. Synthetic attributes use seed `2025`:

- `a0 = label`;
- `a1, a2 ~ UniformInteger[0, 99999]`.

The attribute artifact is generated once per dataset and is shared byte for
byte by all methods and all repeats.

## Workload seed

The workload seed remains `2025`. It controls the fixed dynamic label split,
insertion order, generated range predicates, validation/test query IDs, and
exact filtered ground truth. Base vectors, query vectors, attributes, initial
labels, remaining labels, insertion order, ranges, and filtered ground truth
must have identical SHA-256 values in every formal child run and must match the
validated single-seed Pilot artifacts.

The workload is not regenerated with a repeat seed. Validation and test query
sets remain disjoint. GIST queries are never duplicated.

## Repeat seed

The formal repeats use `2025`, `2026`, `2027`, `2028`, and `2029`. A repeat
seed is passed to every method in the corresponding repeat and affects only
method-internal randomized construction/search state. The repeat seed is
written into every method raw JSONL record and its manifest.

Unlike the original Phase 6.1 runner, which selected one validation budget per
dataset and reused it across repeats, Phase 7 formal runs validation tuning
independently for every dataset/method/repeat. The selected parameters are then
frozen and evaluated once on the test queries. Test recall and test QPS never
participate in parameter selection.

## Method-specific seed

There is no separate, privately chosen method seed. The method-specific seed
passed to Cell-DSG, HNSW-PF, Primary-DSG, and WinFilter-P1 equals the repeat
seed. All four methods therefore receive the same seed within a repeat. Tuning
for a method uses that same repeat seed; its three timing trials reuse the
already constructed validation index and measure the fixed parameter grid.

## Recall qualification

`Attainable` retains its historical validation-only meaning: the fixed grid
contains a configuration whose validation recall reaches the target. Formal
test qualification is separate:

```text
TestRecallTolerance = 0.005
RecallGap = TestAchievedRecall - TargetRecall
TestRecallQualified = TestAchievedRecall >= TargetRecall - 0.005
```

A failed test qualification does not change `Attainable`, trigger retuning, or
remove the observed recall, QPS, incomplete-query count, or selected parameters.
