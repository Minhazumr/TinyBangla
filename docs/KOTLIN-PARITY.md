# Kotlin ↔ Python parity — exact status (audit 2026-12-14; v2 port 2026-12-15; agentic port 2026-12-16)

No weights were changed, retrained, or re-exported in this audit.
"Verified" below means executed on this VM on 2026-12-14, not read.

## Port landed (2026-12-15, TinyBangla chunk C)

Normalisation v2, deterministic extraction and calibration/abstention
are now ported to the Kotlin core as **additive, opt-in APIs**.
`TinyModel.predict` is unchanged (joint decode, Spelling-only personal
preprocessing, store prefix) — transaction behaviour cannot regress
from this port; the host wires personal=FULL / store=SAFE when it
chooses. No weights changed.

New core files (all ≤400 lines): `NormalisationTables.kt` (generated
verbatim from `normalisation_tables.py`; `tests/test_kotlin_parity_v2.py`
parses it and asserts equality with Python), `Normalisation.kt`
(FULL/SAFE/EXPLICIT tiers, diagnostics/flags; EXPLICIT delegates to
`Spelling.normalize`), `AmountParser.kt`, `Calibration.kt` (ECE/
reliability/Brier/NLL/precision-coverage/temperature + 5-state machine
`unknown > ambiguous > partial > clarify > understood`, invalid inputs
throw), `Extraction.kt` + `ExtractionCandidates/Numbers/Dates/Entities.kt`
(amounts/quantities/dates/person/account/brand, statuses,
`needs_confirmation`; hand-rolled civil dates, no `java.time`).

Verified by execution on this VM (JDK 17 + embeddable kotlinc 2.2.21):
`ContractTest.kt` **216 PASS, FAILURES: 0** (36 pre-existing + 180 new
goldens from the Python suites). Differential harness (445 generated
cases: amount forms × templates, spelling variants, dates, persons,
accounts, quantities; comparing norm FULL/SAFE text, flags, amounts,
extraction amount/date/person/account/quantity/needs): **445/445 exact
rows vs Python when the brand lexicon entries are injected, 436/445
without** — the 9 differing rows are only `needs_confirmation` gaining
`unseen_brand_or_item`, i.e. the lexicon-data gap below, not logic.

Remaining gaps (honest):
- **Brand lexicon data not embedded.** `lexicon/lexicon.json`
  (353,802 B, 437 entries) is host-injected via `BrandLexicon(entries)`
  (matcher algorithm ported and verified with injected entries);
  without injection brand = Python no-lexicon fallback. Embedding the
  data is a size-budget/packaging decision.
- **Not wired into `TinyModel.predict`** (deliberate, transaction gate above);
  no on-device/Android run — JVM only. `java.text.Normalizer`
  (NFKC/NFC) is used, as in kotlin-extras ConfidenceGate.
- Cross-language edges: spans are Kotlin inclusive UTF-16 ranges
  (Python `[start, end)` code points; identical for BMP text);
  regex `\d/\w/\s` are ASCII in places Python is Unicode (extraction
  uses `(?U)`); tier/mode are enums/validated strings, so Python's
  unknown-tier-as-SAFE typo path is unrepresentable; extraction values
  are `Double` (Python int/float), dates are `SimpleDate` not
  `datetime.date`. Known Python quirks are ported faithfully, e.g.
  normalisation `paune tinsho` -> 300 (extraction: 275), `kalke` no
  date, `tk500` no amount.
- Extras gate/taxonomy/anonymiser still have no Kotlin behavioural
  test; `ConfidenceGate` (3-way) is not replaced by the calibration
  state machine — host chooses.

The audit sections below describe the pre-port state; gaps 1-3 there
are closed by the above except as listed.

## Agentic heads port (2026-12-16)

`agentic_heads` + `shared_heads` temporal ported additive/opt-in
(AgenticLexicon/Model/Clauses/Temporal/Heads.kt), TinyModel.predict
untouched. Differential goldens vs Python: **169 PASS, FAILURES: 0**
(probe 100/24/20 + 24 edge + ood decide). Detail and honest limits
in docs/AGENTIC-HEADS.md. Candidate weights not embedded/shipped.

## Toolchain found (no install)

- `java`/`kotlinc` are **not on PATH**.
- JDK present in the workspace: `~/workspace/toolchain/jdk-17.0.21.1+2`
  (Temurin OpenJDK 17.0.21.1+2).
- No standalone kotlinc, but Gradle's embedded compiler works:
  `~/workspace/toolchain/gradle-9.3.1/lib/kotlin-compiler-embeddable-2.2.21.jar`
  (`org.jetbrains.kotlin.cli.jvm.K2JVMCompiler`, kotlinc-jvm 2.2.21).
  Its runtime classpath also needs `kotlin-stdlib-2.2.21.jar`,
  `kotlin-reflect-2.2.21.jar`, `kotlinx-coroutines-core-jvm-*.jar` and
  `annotations-*.jar` from the same `lib/` directory (stdlib alone dies
  with `NoClassDefFoundError: kotlin/jvm/internal/markers/KMappedMarker`,
  then reflect/coroutines likewise); sources compile against stdlib
  with `-no-stdlib -no-reflect`.
- **Task E (2026-12-14): `kotlin/run_tests.sh` is now wired to this
  toolchain.** It prefers `java`/`kotlinc` on PATH (`$JAVA_HOME` for
  java), else falls back to `../toolchain` / `~/workspace/toolchain`
  (JDK `jdk-17.0.21.1+2` + the embeddable compiler above), and compiles
  core + extras + `ContractTest.kt` together. Verified with a clean
  PATH (`env -i PATH=/usr/bin:/bin`): exit 0, parity 30 PASS /
  FAILURES: 0, contract 36 PASS / FAILURES: 0, no warnings, ≈53 s
  end to end (compile dominates).

## Verified by execution

| Piece | Result |
|---|---|
| `kotlin/src/main/kotlin/tinymodel/*.kt` + `ContractTest.kt` | compiles; **36 PASS, FAILURES: 0** (MD5 goldens, feature-id golden, amount mask, spelling map, headers/compat, CRC rejection, 9 prediction goldens personal+store, personal-learning correction/state round-trip/reset) |
| `kotlin/tools/parity_test.py` | **all PASS, FAILURES: 0** — .bin int8 weights byte-identical to npz, labels/sha256/CRC match, bin-vs-npz predictions+confidences match on 12 personal + 9 store samples, feature ids/values == `train_v3.features_v3`, `Spelling.kt` table == derived EXPLICIT (168) |
| `kotlin-extras/.../*.kt` (all 4 files, with core + `ContractTest.kt`) | **compiles** (Task E, Blocker 1 fixed); no extras-specific Kotlin test exists yet, so extras behaviour is still unverified beyond compilation |

So the earlier "reviewed-but-uncompiled" status in `kotlin/README.md`
is stale for the core module: it compiles and its contract tests pass.
The extras module now compiles too (Task E); it remains textually
parity-tested (`tests/test_kotlin_parity.py`) with no Kotlin
behavioural test of its own.

### Blocker 1 — kotlin-extras did not compile — **RESOLVED (Task E, 2026-12-14)**

```
TaxonomyConsultant.kt:28:42: error: this type is final, so it cannot be extended.
class UnknownCategory(message: String) : TaxonomyException(message)
... same for ConfirmationRequired (29), BlockedNearDuplicate (30)
```

`TaxonomyException` (line 27) needed `open`. Because `Mode` is also
declared in that file and used by `ConfidenceGate.kt` /
`CommunityAnonymiser.kt`, the whole extras module was blocked, not just
the taxonomy file. **Fix applied in Task E:**
`open class TaxonomyException(...)` — the only extras source change.
Core + extras + `ContractTest.kt` now compile together via
`kotlin/run_tests.sh` (36 PASS, FAILURES: 0). Still, **no Kotlin
confidence-gate / taxonomy / anonymiser behaviour is verified** — there
is no extras contract test yet; only compilation plus its
constants/disclosure text (Python mirror tests).

## What is ported (core, `kotlin/src/main/kotlin/tinymodel/`)

- `Features.kt` (155 lines) = `train_v3.features_v3` exactly:
  lowercase, whitespace collapse, amount mask `[0-9০-৯,]+ -> #`,
  char 2–6 grams over space-padded text, word uni/bi-grams,
  `suf3=/suf4=/pre3=` for words ≥4, `shape=bn/lat`, `first=/last=`,
  MD5-first-8-hex % dim, counts, L2 norm.
- `Md5.kt`, `ModelFormat.kt` (TMDL v1+v2 + CRC32; v2 Inflater reader,
  parity in `TmdlV2ContractTest.kt`), `TinyModel.kt`
  (joint decode `alpha·logP(intent)+logP(category)`, compat pairs,
  `confidence = softmax(joint/T)[best]`, margin, runner-up),
  `PersonalLearning.kt` (explicit-correction-only delta + lexicon,
  TPS1 state export/import).
- `Spelling.kt` (93 lines) = 560-entry explicit variant map only.
- Assets: `personal_v5.bin` (2,236,628 B) + `store_v3.bin`
  (2,703,582 B) + `labels.json`. **These are not the newest Python
  weights** (personal v5 is current; store has v4/v5/v6 npz in the
  repo, Kotlin still ships store v3). Re-export is a weights decision,
  out of scope here.

## Exact gaps — Python behaviour with NO Kotlin equivalent

### 1. Normalisation v2 not ported at all (biggest gap)

Python: `normalisation.py` (358 lines, 15,258 B) +
`normalisation_tables.py` (84 lines, 18,368 B) + `amount_parser.py`
(167 lines, 6,636 B) = **40,262 B source**. Kotlin personal mode runs
only the 560-entry explicit map; store mode runs nothing. Missing:

- Unicode NFKC/NFC, bidi/ZWJ/ZWNJ/tatweel strip, emoji→space flag.
- Digit-script folding (Devanagari, Arabic-Indic ×2, fullwidth,
  mixed `৫00`) — Kotlin feature mask covers ASCII+Bangla digits only,
  so `５００`/`५००` reach the model as unmasked digit grams.
- Currency forms `৳500`, `500/-`, `500/=`, attached `500taka`.
- Amount words → digits: `pachsho`, `5sho`, `duihajar`, `arai hajar`,
  `dedh hajar`, `sare tin hajar`, `পাঁচশো`, `five hundred`, `5k/1.5k`,
  descending compounds (`charsho ponchash` = 450).
- Attached suffix split (`bajare -> bazar e`, `bkashe -> bkash e`,
  `Rahimke -> Rahim ke`, Bangla stem+কে/ের/তে/টা/গুলো), unique
  known+known compound split (`rickshawvara`).
- Abbreviations (`bksh`, `acct`, `pymt`, `rcvd`, …; ambiguous
  `dr/cr/db/sal` deliberately not expanded).
- Mixed-script fold (known minority-script words → majority script).
- Phonetic-fold / consonant-skeleton correction on unique vocab
  match, with protected words (negation/future/modal/temporal/number)
  never rewritten. (v1's edit-distance-1 is removed in v2 and must
  **not** be ported: `paini -> paint`, `kinbo -> kinlo`,
  `হাজার -> বাজার`.)
- Tiers (`safe` = unicode/digits/currency/amount-words for store;
  `full` for personal; `explicit` = current Kotlin behaviour) and
  `analyse()` diagnostics: amount candidates with
  phone/range/negative/quantity flags, unknown-token ratio, script
  mix, negation/future/multi-amount/url/empty flags. The abstention
  layer consumes these; Kotlin has no source for them.
- Measured cost of the gap (docs/NORMALISATION-CALIBRATION.md):
  amount extraction on the authored probe personal explicit 23.5% →
  v2 100% (n=68), store 11.8% → 100% (n=17); classification is a trade
  (v2 full buys spelling robustness, costs novel-phrasing accuracy).
  Recommendation there stands: personal = v2 full, store = v2 safe.

Pinned in Python so the gap cannot drift silently:
`tests/test_extraction_v2.py::KotlinParityReferenceTest` (Spelling.kt
table == `normalisation_tables.EXPLICIT`, 560 entries; explicit-tier
vs v2 examples). The `explicit` tier of `normalisation.analyse` is
the executable reference for current Kotlin preprocessing.

### 2. Extraction layer not ported

Python `extraction/` (856 lines, 43,222 B: `__init__.py` 339,
`entities.py` 233, `dates.py` 180, `numbers.py` 104) has **no Kotlin
counterpart**: amounts (grouping validation, poisha, lakh/crore,
number words, ranges, unit-price/total, refund direction), quantities,
dates (relative/ambiguous/absolute), person/account/brand with
known/ambiguous/unresolved/unseen/none statuses, and
`needs_confirmation`. Kotlin `TinyModel.predict` returns
intent/category/confidence/margin only; amounts are masked in
features and must be rule-extracted by the host — currently nothing
on the Kotlin side does that. Brand extraction also depends on
`lexicon/lexicon.json` (353,802 B) via `lexicon/matcher.py`, likewise
unported. See docs/EXTRACTION.md "Limits: Kotlin port pending".

### 3. Calibration / abstention states not ported

Python `calibration.py` (308 lines, 13,398 B): ECE/reliability/
Brier/NLL, precision–coverage, temperature fitting, and the 5-state
machine (`unknown > ambiguous > partial > clarify > understood`).
Kotlin-extras `ConfidenceGate.kt` is the older 3-way gate
(auto/confirm/ask, thresholds 0.90/0.55/0.20) — it does not implement
the state machine, the OOD/unknown-high override, or
negation/future/range/multi-amount ambiguity. It compiles since
Task E (Blocker 1 fixed) but has no Kotlin behavioural test. Confidence *definition* does match
(`softmax(joint/T)[best]` in both `TinyModel.kt` and
`calibration.softmax_conf`); thresholds fitted on one must not be
used with the eval_v6 unnormalised score.

### 4. Smaller known divergences

- Cross-language text edges: Python `str.lower()/isalpha()/\s` and
  code-point slicing vs Kotlin `lowercase()/Char.isLetter()/
  isWhitespace()` + explicit code-point handling in `Features.kt`.
  Agree for English/Bangla/Banglish; exotic code points may differ.
  (Python extraction had the mirror-image bug — length-changing
  `lower()` shifting spans — fixed 2026-12-14, see below.)
- Personal v5 temperature 0.35 is hard-coded in `train_v5.py`, absent
  from the npz; exporter records provenance in `labels.json`. Store
  `[MODE=STORE] ` prefix is prepended by the Kotlin core (flag in
  .bin); Python callers must add it themselves.
- Personal learning exists only in Kotlin; there is no Python
  reference implementation to parity-test it against beyond
  `ContractTest.kt` goldens.
- Taxonomy consultant / community anonymiser exist in both languages
  (Python `taxonomy/`, `tests/reference/`; Kotlin extras). The Kotlin
  side compiles since Task E but has no behavioural test, so parity is
  still textual only.

## Extraction + calibration hardening done in this audit

Fixes were confined to `extraction/*` and `calibration.py`, each
pinned by `tests/test_extraction_v2.py` (18 tests). Pre-audit
behaviour → now:

Extraction:
- `500-600 taka` → was amount **600 resolved** + 500 inferred
  quantity; now ambiguous range, candidates [500, 600],
  `amount_range` in `needs_confirmation`. ISO dates and `500/-`
  unaffected.
- `duihajar taka`, `পাঁচশো টাকা`, `দুইহাজার টাকা` → was **no amount**;
  attached sho/hajar/lakh compounds (Banglish+Bangla) now extract.
- `sare charsho taka` was 400.5 → 450; `paune tinsho` was 300 → 275;
  `paune tin hajar` → 2750 (paune was ignored entirely).
- `50 poisha` was 50 taka → 0.5; `50poisha`, `ponchash poisha` work;
  `450 taka 50 poisha` still 450.5; ≥100 poisha beside taka still asks.
- `.5 kg` was quantity **5 kg** → 0.5 kg.
- `Rahimke 500 dilam` / `bkashe 500 pathalam` → was no person/account
  plus a spurious unseen-brand flag; now Rahim known / bKash known
  (`Imranke` unseen person, `bkash-e`, `nagade`, `banke` likewise).
- Weekday variants `sombar`, `sonibar`, `sukrobar` recognised.
- `"9"*10000 + " taka"` **crashed** (`int()` 4300-digit limit in
  dates.py) → `malformed_number`, no amount. Digit runs >18 digits
  are never a money magnitude.
- Length-changing lowercase (`İ`) shifted spans/surfaces
  (`"00 "` for `500`) → length-preserving lower, spans exact.
- Input validation: non-str text → `TypeError`; unknown `mode` →
  `ValueError`; `datetime` reference accepted as its date.
- Token lookup per number was a linear scan (O(n²) on long input) →
  bisect.

Calibration:
- NaN confidence, NaN margin, confidence >1, typo'd `gate_decision`
  ("auto-recrd"), `flags=None` → all previously fell through to
  **`understood`** (or crashed); now `ValueError`. Inverted
  thresholds rejected.
- Negative confidence wrapped into the last ECE/reliability bin via
  negative indexing; out-of-range/NaN confidence, non-0/1 labels,
  `bins < 1`, and conf/correct length mismatch (was silent
  zip-truncation) now raise `ValueError`.
- `brier`/`nll`/`precision_coverage` on empty input raised
  `ZeroDivisionError` → `ValueError`. `ece([])` still NaN,
  `coverage_at_precision([])` still 0.0,
  `threshold_for_precision([])` still `(None, 0.0, None)` (search
  metrics keep their no-result values, pinned by test).
- `softmax_conf` with T ≤ 0 / NaN / all-`-inf` / empty / NaN scores
  → `ValueError` (was ZeroDivision / NaN confidence / inverted
  ranking for negative T). `fit_temperature` length mismatch and
  empty grid → `ValueError`.

Not fixed (documented, needs a decision or wider scope):
- `kalke` extracts no date (direction-ambiguous in the same way as
  bare `kal`; normalisation also does not flag it future).
- `tk500` (currency prefix attached) extracts no amount.
- `char` collision: `500 taka char dilam` reads `char` as both
  discount cue and number word 4 → multiple_amounts ask (safe, noisy).
- Empty text extracts amount `none` with empty `needs_confirmation`;
  emptiness is the normalisation/calibration layer's flag.
- 0 / sub-poisha amounts (`0 taka`, `0.001 taka`) resolve as-is.

## Measured latency / size (this VM, Python reference only)

Warm, 8-case mix (personal+store, Bangla/Banglish/English), n=4000:

| Call | mean | p95 |
|---|---|---|
| `extraction.extract` | 0.228 ms | 0.231 ms |
| `normalisation.analyse` safe | 0.076 ms | 0.079 ms |
| `normalisation.analyse` full | 0.095 ms | 0.112 ms |
| `normalisation.analyse` explicit (= Kotlin today) | 0.034 ms | 0.038 ms |
| `calibration.classify_state` | 0.008 ms | — |

Adversarial: 500 amounts in 4,500 chars = 60 ms; 12,008-char word
salad = 26 ms; 10,000-digit run = 6.4 ms (no crash). Cold import
≈14 ms extraction, ≈29–45 ms calibration/normalisation (fs-cache
dependent; excludes interpreter start). Source sizes: extraction
43,222 B, calibration 13,398 B, normalisation v2 40,262 B,
lexicon.json 353,802 B. No on-device claim: Kotlin equivalents do not
exist yet for extraction/calibration/v2, and JVM numbers would not
transfer to Android anyway.

## Port order when this is picked up

1. ~~Fix Blocker 1, compile extras, wire `kotlin/run_tests.sh`~~ —
   done in Task E. Remaining: add a Kotlin contract test for
   gate/taxonomy/anonymiser (extras behaviour is compile-verified only).
2. Port normalisation v2 `safe` tier first (store-safe, zero measured
   classification change), then `full` for personal; parity-test
   against `normalisation.analyse` on the probe + spelling slices.
3. Port extraction (amounts/dates/entities + statuses) with the
   Python test suites as goldens (`tests/test_extraction.py`,
   `tests/test_extraction_v2.py`).
4. Replace/extend ConfidenceGate with the calibration state machine;
   refit thresholds on consented real data before any auto-record
   claim (store must not auto-record at legacy 0.90 — see
   docs/NORMALISATION-CALIBRATION.md).
