# TMDL v2 — lossless sparse/compressed weights (ship candidate)

**Status: ship candidate 2026-12-15.** Kotlin `ModelFormat.kt` reads v1+v2 (Inflater), v2 assets generated and roundtrip-identical, complete candidate assets 730,781 B via `size_manifest.py`. Release assets/checksums update pending push/release gate; Store v7 not promoted (blind-eval gate).

## Result

Both heads of each model are stored as one feature-major sparse matrix
(intent rows first, then category rows): a per-feature bitmap of which
rows are non-zero, plus the non-zero int8 values in (feature, row)
order, each stream zlib-deflated separately. Rationale: the heads are
75.9% (personal) / 88.3% (store) zeros, and non-zero patterns correlate
across classes for the same feature — 49,744 of 106,496 personal feature
columns and 90,265 of 122,880 store columns are all-zero, and common
columns are dense across many classes. Feature-major order lets deflate
exploit that; row-major order does not.

| Model | v1 bytes | v2 bytes | ratio | whole-file zlib9 | sparse, no deflate |
|---|---:|---:|---:|---:|---:|
| personal_v5 (dim 106,496, 4+17 rows, nnz 539,910) | 2,236,628 | **420,413** | 5.32× | 581,731 | 859,634 |
| store_v3 (dim 122,880, 7+15 rows, nnz 316,938) | 2,703,582 | **216,310** | 12.50× | 435,199 | 685,824 |
| **Weights total** | **4,940,210** | **636,723** | **7.76×** | 1,016,930 | 1,545,458 |

V2 is 37.4% smaller than simply deflating the v1 files, and below the
~0.79 MB order-0 entropy figure in `SIZE-BUDGET.md` — that figure
assumes independent weights; cross-class column correlation is real
structure deflate can use, so it was never a true lower bound.

Complete-assets projection (labels/lexicon/taxonomy unchanged at
57,585 B; decoder code **not** counted — compiled Kotlin/DEX size is
still unknown, same caveat as `size_manifest.py`):

| | Bytes | Headroom vs 5,000,000 |
|---|---:|---:|
| Complete assets, v1 (shipped, measured) | 4,997,795 | 2,205 |
| Complete assets, v2 weights (projected) | 694,308 | 4,305,692 |

Design alternatives measured on the same weights (zlib level 9,
exploration numbers): row-major bitmap+values deflated per head
≈507,853 B personal / ≈348,133 B store; feature-major per head (heads
kept separate) ≈433,392 / ≈228,665 B. Joint-head feature-major won by
≈25.3 KB over per-head and ≈220 KB over row-major, at the cost of
coupling the two heads into one section — acceptable because inference
always scores both heads jointly, but it means one head cannot be
replaced or loaded without the other. If that ever matters, per-head
sections cost only the ≈25.3 KB.

## Losslessness (transaction gate: no accuracy change)

V2 is a transcoding, not a requantisation: no weight is pruned,
rounded, or changed in value. Proof, not assertion:

- `decode_v2(encode_v1(blob)) == blob` byte-for-byte for both shipped
  files; decoded sha256 equals `CHECKSUMS.sha256`
  (`b3bf6051…` personal, `e2e5bb82…` store). Asserted in tests.
- The v1 header (except version), compat bitmap, scales and biases are
  copied verbatim, never re-serialised — float bit patterns, flags and
  even the reserved header byte survive (tested with reserved=0xAB).
- The v2 section header records the original v1 length and body CRC32;
  the decoder refuses to return bytes that do not reproduce both, on
  top of the v2 file's own trailing CRC32.
- Score parity is asserted numerically: identical scores (exact float
  equality) from v1 vs decoded weights on 50 deterministic random
  sparse feature vectors per model. Since the bytes are identical, any
  downstream prediction is identical by construction; this test just
  makes the gate explicit.
- Synthetic round-trips cover all-zero, incompressible dense (encoder
  falls back to raw, ≤ v1 + 28 B), corner non-zeros, row counts not
  divisible by 8 (bitmap padding), and densities 0–100%. Corruption
  tests cover truncation, trailing bytes, bit flips, and crafted files
  with recomputed CRCs (padding bit set, wrong nnz, wrong orig CRC,
  unknown encoding, non-zero reserved) — all rejected.

## Format

All little-endian. Header/compat/scales/biases are the v1 layout
(`kotlin/tools/export_weights.py`) with version u16 = 2, then:

| Field | Size | Meaning |
|---|---|---|
| section header `<B3sIIIII` | 24 B | encoding u8, reserved 3 B (zero), nnz u32, stream1_len u32, stream2_len u32, orig_len u32, orig_crc32 u32 |
| stream1, stream2 | variable | per encoding, below |
| crc32 | 4 B | zlib.crc32 of every preceding v2 byte (as v1) |

Encodings: `0` raw (stream1 = intent_Q then cat_Q exactly as v1,
stream2 empty), `1` sparse-raw (stream1 = bitmap, stream2 = values),
`2` sparse-deflate (each stream zlib-wrapped deflate, level 9 at
encode time; any level decodes). The encoder picks the smallest, ties
toward the simpler encoding, so v2 never expands a model by more than
28 B. Bitmap: `dim * ceil(rows/8)` B; feature `j`, row `r` is byte
`j*row_bytes + r//8`, bit `r%8` (LSB first); padding bits beyond the
last row must be zero. Values: nnz int8 bytes, feature-major (j, then
r). Decoder validation: magic/version/mode/dims, exact lengths (no
trailing bytes), both CRCs, padding bits zero, bitmap popcount == nnz
== values length, inflated lengths exact and bounded before allocation
(zip-bomb guard; `orig_len` sanity cap 64 MiB), rebuilt v1 length/CRC
match. Labels stay in `labels.json`, as in v1.

## Cost / honest limits

- **Runtime RAM is unchanged if decoded to dense** v1-style
  `ByteArray`s (2.24 / 2.70 MB). Transient decode memory adds the
  inflated bitmap+values (859,398 B personal / 685,578 B store) until
  scattered. Sparse-direct inference (score from bitmap+values without
  expanding) is possible in principle — feature-major layout suits it,
  since a sparse input touches few columns — but is **not** implemented
  or measured here; do not claim it.
- **Download/APK:** v1 assets deflate inside an APK to ~1.02 MB; v2 is
  already deflated, so APK compression adds little on top of its
  636,723 B. The win is real but smaller than the raw-size win.
- **Speed:** Python reference on this VM, single run: encode ≈2.6–2.7 s
  per model (offline only), decode ≈0.8 s personal / ≈1.3 s store
  (pure-Python scatter loop). Kotlin decoder (`ModelFormat.kt`,
  `java.util.zip.Inflater` + scatter, decode-to-dense, no rebuilt-v1
  allocation): warm-JVM parse median-of-5 on this VM 18.0 ms personal /
  20.4 ms store for v2 vs 101.8 / 117.6 ms for v1 (v1 pays a pure-Kotlin
  bit-by-bit CRC over 2.2–2.7 MB; v2 CRCs are native `java.util.zip.CRC32`
  and the file is 5–12× smaller to read). Cold first-parse in a fresh JVM
  on this noisy shared VM was hundreds of ms for both versions
  (class-load/JIT dominated). **No on-device number has been measured** —
  do not quote phone latency from this; parse once, off the main thread.
- **Decoder code counts against the budget** and adds a parity surface
  (bitmap bit order, inflate bounds, CRC), covered by contract tests
  mirroring `tests/test_tmdl_v2.py`
  (`kotlin/src/test/kotlin/tinymodel/TmdlV2ContractTest.kt`: synthetic
  all-encoding fixtures embedded, shipped-model fixtures generated by
  `kotlin/run_tests.sh`; weights/scores/predictions exact vs v1,
  corruption rejected). The headroom makes the size cost trivial; the
  risk is correctness, which the byte-identical contract mitigates.
- Encoded `.tmdl2` files are build artefacts: generate them, don't
  commit them (`.gitignore` covers `*.bin`, not `*.tmdl2` — packaging
  must handle this if v2 ships).

## Reproduce

```sh
python3 tools/tmdl_v2.py measure            # table above + projection
python3 tools/tmdl_v2.py verify kotlin/assets/model/personal_v5.bin
python3 tools/tmdl_v2.py encode kotlin/assets/model/store_v3.bin /tmp/store_v3.tmdl2
python3 tools/tmdl_v2.py decode /tmp/store_v3.tmdl2 /tmp/store_v3.bin
cmp kotlin/assets/model/store_v3.bin /tmp/store_v3.bin
python3 -m unittest tests.test_tmdl_v2 -v   # 15 tests
```

## Open decisions (owner)

1. Ship v2 at all? Only needed if raw size / headroom for new heads
   matters; v1 already fits by 2,205 B and deflates in-APK. V2 buys
   ~4.3 MB headroom for shared heads/tables at decoder-parity cost.
2. If shipping: Kotlin decoder + contract tests, `size_manifest.py` /
   `CHECKSUMS.sha256` / labels format_version updates, `.gitignore`
   for `*.tmdl2`, and a format freeze (any layout change = v3).
3. Sparse-direct inference vs decode-to-dense (RAM/latency trade-off,
   needs on-device measurement).
