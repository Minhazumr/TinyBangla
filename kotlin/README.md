# 🪶 TinyBangla — Kotlin inference core

Pure Kotlin (no Android, no JSON, no `java.security` dependency in `src/main`).
Loads exported int8 weights, joint intent+category decode with
alpha/temperature/compatibility, confidence, and on-device personal learning
from explicit corrections only.

## Layout

```
tools/export_weights.py   personal v5 + store v3 .npz -> assets/model/*.bin + labels.json
tools/parity_test.py      .bin vs .npz parity (executed; see Status)
assets/model/             personal_v5.bin, store_v3.bin, labels.json
src/main/kotlin/tinymodel/
  Md5.kt                  pure-Kotlin MD5 for feature hashing
  Features.kt             feature hashing (see Feature spec)
  Spelling.kt             simplified explicit-map spelling normalization
  ModelFormat.kt          TMDL v1+v2 parser + CRC32, dequantized head scoring
  TinyModel.kt            joint decode, confidence/margin
  PersonalLearning.kt     explicit-correction online update + lexicon + state
  Normalisation.kt        normalisation v2 tiers (opt-in; + NormalisationTables.kt)
  AmountParser.kt         amount-word parsing (opt-in)
  Extraction*.kt          deterministic extraction (opt-in; brand lexicon host-injected)
  Calibration.kt          calibration metrics + abstention state machine (opt-in)
src/test/kotlin/tinymodel/ContractTest.kt   main()-based contract tests, no JUnit
ANDROID_ADAPTER.md        how an Android app wires this up (notes only)
run_tests.sh              parity test + Kotlin contract test if kotlinc exists
```

## Models exported

| file | source | dim | alpha | temp | spelling | bytes |
|---|---|---|---|---|---|---|
| `personal_v5.bin` | `personal_model_v5_int8.npz` | 106496 | 0.8 (npz) | 0.35 | simplified map | 2,236,628 |
| `store_v3.bin` | `store_model_v3_int8.npz` | 122880 | 2.6 (npz) | 0.3 (npz) | none | 2,703,582 |

Personal temperature is **not in the npz**; `train_v5.py` hard-codes
`temp=0.35` in its `evaluate()` calls, so the exporter uses 0.35 and records
that provenance in `labels.json` (`temperature_source`). Store texts were
trained with a `[MODE=STORE] ` prefix; the core prepends it when absent
(flag in the .bin). Personal v5 was trained with the full
`spelling/normalize.py`; store v3 with no spelling normalization — the
per-model flags encode that difference rather than changing store inference.

## Binary format (TMDL v1 + v2)

Little-endian: header `<4sHBBIHHffI` (magic `TMDL`, version, mode,
reserved, dim, nIntents, nCategories, alpha, temperature, flags), compat
bitmask (per intent, LSB-first bits over categories), intent scale/bias,
category scale/bias (f32), intent int8 weights row-major, category int8
weights row-major, CRC32 trailer over all preceding bytes. Dequantization:
`W[c][j] = Q[c][j] * scale[c]`. Labels live in `labels.json` and are passed
to `ModelFormat.parse(bytes, intents, categories)` by the host, so the core
needs no JSON parser. Parse validates magic/version/counts/CRC and throws on
corruption instead of scoring garbage.

V2 (version=2, `docs/TMDL-V2.md`, encoder `tools/tmdl_v2.py`) is a lossless
transcoding of v1: same header/compat/scales/biases, then a 24 B section
header and the weights as raw, sparse-raw (feature-major bitmap + non-zero
values), or sparse-deflate (each stream zlib-wrapped, inflated with
`java.util.zip.Inflater` -- platform API on JVM/Android, no new dependency).
`ModelFormat.parse` accepts both versions and decodes v2 to the identical
dense weights; `ModelWeights.crc32` is the original v1 CRC either way, so
personal-learning state survives an encoding switch. Validation mirrors the
Python decoder (structure/caps/both CRCs before inflating, exact bounded
inflate, padding bits, popcount == nnz, rebuilt-v1 CRC). Parity is tested in
`src/test/kotlin/tinymodel/TmdlV2ContractTest.kt` against Python-generated
fixtures (`run_tests.sh` encodes the shipped v1 weights into a temp dir).

## Feature spec — read this before "fixing" it

The exported weights were **not** trained with base `train.py:features`.
`train_v3.py` overrides it with `features_v3`, and `train_v4.py`/`train_v5.py`
reuse that. `Features.kt` therefore implements `features_v3` exactly:
lowercase, whitespace collapse, amount mask `[0-9০-৯,]+ -> #`, char 2–6
grams over space-padded text, word uni/bi-grams, **plus** `suf3=/suf4=/pre3=`
for words of length ≥ 4, `shape=bn`/`shape=lat`, `first=`/`last=`, hash
`int(md5(utf8).hexdigest()[:8],16) % dim`, counts, L2 norm. Dropping the
v3 additions to match base `train.py` would silently change every score.
`parity_test.py` checks feature ids/values against the imported
`train_v3.features_v3`.

Cross-language edges: Python `str.lower()/isalpha()/\s` and code-point
slicing vs Kotlin `lowercase()/Char.isLetter()/isWhitespace()` and the
code-point handling in `Features.kt` agree for English/Bangla/Banglish;
exotic code points may differ. Amounts are masked in features;
amount/date/entity values come from the opt-in `Extraction*.kt` APIs,
not from `TinyModel.predict`.

## Spelling normalization (simplified, documented subset)

`Spelling.kt` is only the explicit variant→canonical map (168 entries,
exactly `spelling/normalize.py`'s `EXPLICIT` dict; parity test re-derives
and compares the table). The full Python normalizer's phonetic-fold,
consonant-skeleton, edit-distance-1 and mixed-script correction are **not**
ported *into `predict`* (the opt-in `Normalisation.kt` v2 port is not
wired into it): unknown misspellings pass through uncorrected there. On the 12 personal
parity samples, simplified vs full normalization gave identical predictions
(12/12, informational only — not an accuracy measurement).

## Decoding / confidence

`joint[i][c] = alpha*logSoftmax(intent)[i] + logSoftmax(category)[c]` over
compatible pairs only (compat from the training scripts: personal
expense/income/transfer/query category groups; store product categories
allow sell/purchase/stock_out/return, expense categories store_expense,
`due_account`→due, `payment_account`→payment_received).
`confidence = softmax(joint/temperature)[best]`, plus margin over the
runner-up pair. Confidence is a gating/ranking signal; calibration on real
user text is unmeasured.

## Personal learning

- Only `ExplicitCorrection(userConfirmed = true)` updates anything; there
  is no learn-from-prediction API. Unconfirmed or incompatible corrections
  throw.
- Sparse delta overlay per head (one SGD step on softmax cross-entropy,
  L2 decay, clipping, bounded feature count) + personal lexicon (content
  tokens of corrected texts, capped log-count joint-score boost). Base
  weights are never mutated.
- `stateVersion` (mutation counter), `correctionCount`, `reset()`,
  `exportState()/importState()` (TPS1 binary, CRC32, bound to
  mode+dim+weights-CRC — importing state from other weights throws), and a
  `PersonalStateStore` interface with an in-memory implementation. The host
  owns persistence; see `ANDROID_ADAPTER.md`.
- Effect size is configuration, unmeasured on real corrections. Mutators
  are synchronized; concurrent predict+learn is not guaranteed consistent.

## Status / verification (honest)

- `tools/parity_test.py`: **executed, all checks pass** — .bin weights are
  byte-identical to the npz int8 weights, labels/sha256/CRC match, and
  bin-vs-npz predictions + confidences match on 12 personal + 9 store
  samples under the documented preprocessing. Feature ids match imported
  `train_v3.features_v3`; `Spelling.kt` table matches the derived map.
- Kotlin compile/run: **executed** via `run_tests.sh` (JDK 17 +
  embeddable kotlinc 2.2.21 from the workspace toolchain): core + extras
  + `ContractTest.kt` compile, contract tests **216 PASS, FAILURES: 0**,
  parity **30 PASS**. See `../docs/KOTLIN-PARITY.md` for the exact
  status and remaining gaps (brand lexicon host-injected, opt-in APIs
  not wired into `predict`, JVM only — no physical-device claim).
- No accuracy claim is made here; see `../EVAL.md` for model evaluation.
  Store category predictions on invented short samples were weak in parity
  output (e.g. `bikri chal 5000 taka -> sell/general_goods`, conf 0.33) —
  that is the v3 model's behavior on off-distribution phrasing, preserved
  faithfully, not fixed by this port.
