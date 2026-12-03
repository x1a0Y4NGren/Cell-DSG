# SIFT1M and GIST1M source record

The acquisition catalogue points to the canonical TEXMEX archives hosted by
IRISA. Cell-DSG does not redistribute either archive or its extracted members.
The upstream download location does not include an explicit redistribution
licence, so users must obtain the files from the provider and assess permitted
use for their own setting.

| Dataset | Source archive | Selected members | Expected source shape |
|---|---|---|---|
| SIFT1M | `ftp://ftp.irisa.fr/local/texmex/corpus/sift.tar.gz` | `sift/sift_base.fvecs`, `sift/sift_query.fvecs` | 1,000,000 base and 10,000 query vectors, dimension 128 |
| GIST1M | `ftp://ftp.irisa.fr/local/texmex/corpus/gist.tar.gz` | `gist/gist_base.fvecs`, `gist/gist_query.fvecs` | 1,000,000 base and 1,000 query vectors, dimension 960 |

The counts and dimensions above are catalogue expectations, not claims about
an uninspected download. The streaming parser verifies every record and writes
the observed counts, dimensions, byte sizes, and SHA-256 values to
`conversion_manifest.json`. `download_manifest.json` records the acquisition
timestamp, archive size and SHA-256, selected member sizes and SHA-256 values,
source URL, and source-catalog hash. Those manifests are the authoritative
place for measured acquisition facts; this document deliberately contains no
invented hashes or sizes.

IRISA also publishes `MD5SUM` in the same canonical directory. Its official
archive checks are `b23d1b3b2ee8469d819b61ca900ef0ed` for SIFT and
`31185e0f00854f74d27e8ad8d52628a9` for GIST. If the canonical FTP transport is
unusably slow, the downloader accepts an explicit `--download-url` only when
the catalogue contains this official check. The acquisition manifest records
both URLs and both the verified official MD5 and locally calculated SHA-256.

## Phase 7 measured acquisition facts

The approved single-seed 100K pilot acquired both archives on 2026-08-04. The
canonical FTP endpoint was too slow for the local experiment window, so the
archives were transported from the following Hugging Face dataset mirror and
accepted only after their MD5 values matched IRISA's official `MD5SUM`:

- SIFT: `https://huggingface.co/datasets/zjd2000/ANN_SIFT/resolve/main/sift.tar.gz?download=true`
- GIST: `https://huggingface.co/datasets/zjd2000/ANN_SIFT/resolve/main/gist.tar.gz?download=true`

| Dataset | Archive bytes | Archive SHA-256 | Raw base/query bytes | Prepared 100K base SHA-256 | Prepared query SHA-256 |
|---|---:|---|---:|---|---|
| SIFT1M | 168,280,445 | `92f1270c5e3a0cb46b89983e72b0511e4df065c31a9fa0276d8c9b1fca5bc81a` | 516,000,000 / 5,160,000 | `e50ff1bc34bcc6d1c97dd001023c09a666971cde64605cc06671ed8a8ff1ed12` | `9b0082b67d0ac55b4c7d42216560344567ad87ce3e75a9d5214a0762f1c15d65` |
| GIST1M | 2,740,172,684 | `01469a7f1c3768853525e543d537e2dfa1adece927616405e360952e3f67df73` | 3,844,000,000 / 3,844,000 | `bb8eab9f99a951ad51c5e1f2e8dcfd0fad80641905303de855676153ebbd45b4` | `220465f0ab851de6890d87ab1dd5081f526da8d214aa7a3849e738e63cad6775` |

These values are a convenience record of this acquisition. The external
`download_manifest.json` and `conversion_manifest.json` files remain the
machine-readable authority and include member-level hashes and timestamps.

TEXMEX `.fvecs` store each vector as a little-endian signed 32-bit dimension
followed by that many little-endian IEEE-754 float32 values. The benchmark
distance convention used here is squared L2. The pilot converts all available
queries and only the first 100,000 base records into Cell-DSG's counted binary
format. It does not execute a one-million-point experiment.

The catalogue cites H. Jegou, M. Douze, and C. Schmid, “Product Quantization
for Nearest Neighbor Search,” IEEE TPAMI, 2011. Provenance and citation do not
imply a redistribution grant.
