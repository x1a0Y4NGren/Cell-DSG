# EIECT 2026 result sources

[Table I](table-1.csv) and [Figure 2](figure-2.csv) contain the measurements used for the paper. They were exported from the archived experiment summaries. The paths below are logical paths within those historical archives. The commits identify the source of the original measurements.

| Evidence | Historical experiment | Source commit | Original result availability |
| --- | --- | --- | --- |
| Table I, DEEP-100K | `phase61-online-dynamic-002` | `a7f95441aa6c9918b0753811fa617e387139db6a` | Original final-checkpoint and per-repeat CSVs verified |
| Table I, SIFT-100K and GIST-100K | `phase7-multidataset-formal-002` | `0aba9629c0bd4ffa6e31078db450876552dbb9a7` | Archived derived metrics available. Original result tree missing at recorded location |
| Figure 2a | `phase8-distribution-formal-001` | `b34a251ede8354fb2aba7d3e5c491c3146888fe7` | Archived summaries available. Original result tree missing at recorded location |
| Figure 2b | `phase8-scalability-formal-001-v2` | `bb7ba0671459ba202c9b60adc80377a102426406` | Archived summaries available. Original result tree missing at recorded location |
| Figure 2c–d | `phase8-step4-reviewer-experiments-001` | `263617c4c1417bb5267bc90501217470ac9ff27e` | Archived summaries and underlying promotion and sensitivity output available |

## Table I

The source is `phase7_derived_metrics.json`. The `source_selector` column identifies its experiment, dataset, range ratio, and method. The CSV preserves full-precision median QPS and quartiles, the value displayed in the paper, median test recall, and qualification over five repeats. The displayed QPS, qualification markers, and winners were compared with the accepted LaTeX table. DEEP rows were also checked against the original final-checkpoint and per-repeat data.

| Historical file | SHA-256 |
| --- | --- |
| `phase7_derived_metrics.json` | `c29ec1c0c2c6b57dd5f4cbf8a0e76b34e2f8f45337a26f1b1002cabf44b0674b` |
| `phase7_source_manifest.json` | `7bef558d7112da5c6356eec0a0c0862ba2a32517c694cbcf9a5d6750edaf912f` |
| `tables/table_multidataset_query.tex` | `1e3a32024f8411867717da20b1cdc2375e751aa29701208a8771a5d3aa890c26` |
| `phase61-online-dynamic-002/aggregated/final_checkpoint_summary.csv` | `6e9b513f154cf8abc2de6479ff47eb698e3f0d4b46ec68855424ba744325d36b` |
| `phase61-online-dynamic-002/raw/checkpoint_metrics.csv` | `ac3835afe6365fe013a42ae5f67b89b99883d1773df969f09605851b5633812c` |
| `phase7-multidataset-formal-002/comparison/recall_matched_median_iqr.csv` | `e6a821919f0dc691a7f25629854b2828671c21e68c105d9b8220384ab160caa3` |
| DEEP-100K `data.bin` | `b86cd8d91c9ec613a3147b5082ffeb4164e6fbe1f0670706447b640d0eeb00e4` |
| DEEP `query.bin` | `8438fc763f14e0f9741fda15b3e11215aef089ce17d1ad47d53b52a7c9fda5bb` |

## Figure 2

The figure export follows `figure_v4_data_manifest.json`, which documents the values used to produce the exact figure in the accepted manuscript. The 44 records were compared with `paper_ready_numbers.csv` by their `source_selector`. Panel (c) converts latency from nanoseconds to microseconds. Panel (d) retains the normalized QPS with `S=4, m=64` as the baseline. Blank fields indicate inapplicable or unavailable measurements. Resource-limit and unattempted rows retain their original status.

| Historical file | SHA-256 |
| --- | --- |
| `paper_ready_numbers.csv` | `e3f1b685491e17823890582d715f0493639920ff032dae6520a810e9517132b6` |
| `figure_v4_data_manifest.json` | `76a23a309669ac416111fe29b29300ae20073ab99395385e5ab90fdb43e7746e` |
| `figures/fig_revision_evidence.pdf` | `66e24e6d479ea6a5d31d64505b75d24f61d5f665075982f237d66044f6345695` |
| `phase8-distribution-formal-001/checksums.json` | `cf52ac0df0a90f965e39d32abd4685abef9a607d3de121af34dc892fd0ee00c0` |
| `phase8-scalability-formal-001-v2/checksums.json` | `067e238e80502f9f0f1d28a0790668496cc0d3810d837a41d041edbc55ca2d8f` |
| `phase8-step4-reviewer-experiments-001/checksums.json` | `8675f866abbdaa1f1d73b6fd39d7dffb151d975c180b2e86fb65421f5f690783` |

Return to the [experiment guide](README.md) for the exact workflows and published result files.
