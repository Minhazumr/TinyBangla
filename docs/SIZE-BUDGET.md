# 5 MB budget — complete artifact (specialist D, 2026-12-14; minified same day)

**Update: JSON assets minified. Complete assets = 4,997,795 B, under
5 MB decimal by 2,205 B.** Reproduce: `python3 size_manifest.py`.
Headroom is only 2,205 B — any new shipped head/table must displace
or compress existing assets. Reference-only Python (normalisation/
extraction/calibration, 87,564 B source) and compiled Kotlin/DEX are
not in the number yet. Historical pre-minify table below retained.

Measured file sizes; reproduce via
`python3 -m experiments.eval_normalisation_calibration`
(size section in `results_normalisation_calibration.json`).

## Verdict

**The complete artifact already exceeds 5 MB decimal before code.**
It passes 5 MiB, and passes easily as a compressed download. Which
budget is meant must be stated wherever "5 MB" is claimed — the README
figure (4.94 MB weights + ~50 KB lexicon ≈ 4.99 MB) omits labels.json
and taxonomy.json, both of which the shipped system needs.

| Component | Bytes |
|---|---:|
| personal_v5.bin (int8) | 2,236,628 |
| store_v3.bin (int8) | 2,703,582 |
| **Weights subtotal** | **4,940,210** |
| labels.json | 3,548 |
| lexicon.json (177 entries) | 50,231 |
| taxonomy.json (26 categories) | 16,886 |
| **Complete assets** | **5,010,875** |
| Budget 5 MB (10^6) | 5,000,000 → **over by 10,875** |
| Budget 5 MiB (2^20) | 5,242,880 → under by 232,005 |
| + v2 normalisation Python (normalisation.py 15,258 + tables 18,368 + amount_parser.py 6,636) + calibration.py 9,423 | 5,060,560 |
| + Kotlin source (kotlin + kotlin-extras main, source not compiled) | 5,095,605 |

Compiled Kotlin/DEX size is **unknown** (no JDK on this VM; contract
tests not yet compiled). Personal-learning user state is additional
on-device storage, bounded by config caps (20,000 delta features/head,
5,000 lexicon tokens): worst-case export ≈1.9 MB personal
(20k×(4+4×4) intent + 20k×(4+4×17) category + lexicon), not counted in
the artifact budget but real on a low-end phone. Community queue state
is a stub (no storage format yet).

## Compression (measured)

Weights are mostly zeros: zero fraction personal intent 74.6% /
category 76.2%, store intent 86.9% / category 88.9%. Order-0 entropy
0.92–1.77 bits/weight; entropy bound for both heads ≈0.79 MB.

| Form | Bytes |
|---|---:|
| ZIP deflate (level 9), both .bin | 1,017,146 |
| ZIP deflate, complete assets (bins+labels+lexicon+taxonomy) | 1,031,875 |
| gzip personal_v5.bin / store_v3.bin | 581,743 / 435,211 |
| Minified JSON: labels / lexicon / taxonomy | 2,663 / 39,203 / 15,716 |

Minifying the three JSON assets saves 13,083 bytes and alone brings
complete assets to **4,997,792 — under 5 MB decimal by 2,208 bytes**
(before code/tables). An APK/AAB with deflated assets downloads at
~1.03 MB for the model payload, but raw in-memory/extracted size is
still 4.94 MB of weights; do not quote the compressed number as the
runtime footprint.

## Latency / memory (Python reference, this VM — not a phone)

Single-text path (normalise + features + sparse dot), personal dev
sample n=300: p50 none 6.86 ms, explicit 6.98 ms, v1 7.13 ms,
v2 safe 7.15 ms, v2 full 7.16 ms; p95 ≈35–36 ms for all arms
(single-row scipy overhead dominates; arm differences are noise).
Batch-amortised: 0.841 ms/row explicit vs 0.843 ms/row v2-full —
**normalisation v2 is latency-neutral at batch scale**. Normaliser-only
worst case (20 unknown tokens): v1 0.07 ms, v2-full 0.18 ms.
Feature nnz: mean 208, p95 281, max 306 (personal dev sample), so
inference is ~21×208 ≈ 4.4k multiply-adds personal, ~22×208 ≈ 4.6k
store, plus ~200 MD5 hashes of char n-grams — trivial for Kotlin,
but **no on-device latency has been measured**; do not claim phone
numbers from this table.
Memory: int8 weights 4.94 MB both modes (Kotlin keeps ByteArray);
Python dequantised float32 is 8,945,664 B personal + 10,813,440 B
store = 19,759,104 B if both are loaded — load one mode at a time.
Eval-process RSS (430 MB) includes both dequantised models, datasets
and hash caches; it is not the artifact footprint.

## Fixes, ranked

1. **Minify JSON assets** (-13,083 B): complete assets under 5 MB
   decimal. Zero risk; do before any "under 5 MB" claim.
2. **Embed labels in code / drop labels.json** (-2,663 B minified):
   label lists are already needed as Kotlin lists.
3. **State the budget precisely** everywhere: "4.94 MB raw int8
   weights; 5.01 MB complete assets (4.998 MB minified); ~1.03 MB
   deflated in APK; under 5 MiB, over 5 MB decimal before minify."
4. **Ship deflated assets** and decompress on first run if download
   size is the constraint; keep raw size for RAM/storage claims.
5. **Entropy/sparse weight format (TMDL v2)** if raw size must shrink
   materially: deflate already reaches 1.02 MB; a sparse/entropy
   format could approach the ~0.79 MB bound but adds decoder code
   and a parity surface — only worth it if the budget is raw bytes.
6. **Reduce hash dim on retrain** only with accuracy re-measurement;
   earlier sweep showed dim cuts cost ~0.3pt, but that was v0.1 data.
7. Count v2 normalisation tables (~18 KB data + logic) and compiled
   code in the budget once ported to Kotlin; today they are Python
   reference only and not in the shipped artifact.
