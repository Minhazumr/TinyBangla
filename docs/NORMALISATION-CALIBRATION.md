# Normalisation + calibration/abstention (specialist D, 2026-12-14)

Measured, synthetic/self-authored data only. No real-world claim.
Reproduce: `python3 -m experiments.eval_normalisation_calibration`
(writes `results_normalisation_calibration.json`, ~8 min on this VM).
Code: `normalisation.py` + `normalisation_tables.py` + `amount_parser.py`
(v2), `calibration.py` (ECE/thresholds/states), tests
`tests/test_normalisation_calibration.py` (18 tests).

## What was wrong

1. **v1 edit-distance-1 destroys semantics** (`spelling/normalize.py`):
   `paini -> paint` (negation gone), `kinbo -> kinlo` (future -> past),
   `new -> nei`, `weather -> water`, `charsho -> course`, `dedh -> dudh`,
   `সাড়ে তিন হাজার -> সাড়ে তিন বাজার` (thousand -> market).
2. **Amount words were invisible**: `pachsho`, `5sho`, `duihajar`,
   `arai hajar`, `৫শো`, `পাঁচশো`, `500taka`, `৳500`, `500/-`, `５００`,
   `৫00` passed through untouched, so the amount rule found no amount and
   the gate asked `amount_missing` (or worse, a bare-form guess).
3. **Shipped Kotlin != trained Python**: personal v5 was trained with v1
   full normalisation; Kotlin `Spelling.kt` implements only the 168-entry
   explicit map. Store v3 was trained with no normalisation at all.
4. **Two different "confidences"**: Kotlin/train_v4 use
   `softmax(joint/T)[best]`; `eval_v6.py` used unnormalised
   `exp(alpha*log pi + log pc)`. ECE of the latter: personal dev 0.381,
   store dev 0.662 — thresholds do not transfer between definitions.
5. **Forced-choice confidence on OOD**: legacy gate auto-recorded 6/27
   personal OOD/adversarial probes (`hello kemon acho` conf 0.946,
   `what is the capital of France` 0.9995, a URL 0.983, a range
   `500-600` 0.999).

## v2 normalisation (implemented)

Tiers: `safe` = Unicode NFKC/NFC (recomposes য়/ড়/ো/ৌ), digit-script
folding (Bangla/Devanagari/Arabic-Indic/fullwidth, mixed `৫00`),
currency forms, amount words -> digits. `full` = safe + abbreviations
(unambiguous only; `dr/cr/db/sal` deliberately not expanded), attached
suffix split (`bajare -> bazar e`, `Rahimke -> Rahim ke`,
`বিকাশে -> বিকাশ এ`), unique compound split (`rickshawvara`),
mixed-script fold, phonetic-fold/skeleton correction on **unique**
vocab match only. **Edit-distance-1 removed**; skeleton requires
|len diff| <= 1 (`weather -> water` blocked). Protected words
(negation/future/modal/temporal/number) are never rewritten.
Amount words: `pachsho/5sho/panch sho=500`, `duihajar/2hajar=2000`,
`arai hajar=2500`, `dedh hajar=1500`, `sare tin hajar=3500`,
`charsho ponchash=450`, `পাঁচশো/৫শো=500`, `five hundred`, `5k/1.5k`.
A bare number word converts only with a multiplier or following currency
word, so `tin ta shirt` and `5kg chal` invent no money (quantity-flagged).
`analyse()` returns diagnostics for abstention: amount candidates
(phone/range/negative/quantity flagged, never guessed), unknown-token
ratio, script mix, negation/future/multi-amount/url/empty flags.

## Downstream effect (combined intent+category %)

Personal v5 (test n=7200, dev-main n=3600, unseen n=540, hard n=644,
spelling n=1800/level stride-subsample):

| Arm | test | dev | unseen | hard | spell L/M/H |
|---|---|---|---|---|---|
| none | 98.65 | **92.89** | 38.52 | 90.06 | 97.44 / 95.94 / 92.72 |
| explicit (Kotlin shipped) | 98.62 | **92.89** | 38.52 | 91.15 | 97.61 / 95.94 / 93.28 |
| v1 full (Python trained) | 98.62 | 91.72 | 37.41 | 91.30 | **98.72 / 98.06 / 97.44** |
| v2 safe | 98.65 | **92.89** | 38.52 | 90.06 | 97.44 / 95.94 / 92.72 |
| **v2 full** | 98.62 | 92.69 | **38.89** | **91.30** | 98.39 / 97.28 / 95.94 |

Store v3 (test n=9450, dev n=5292, unseen n=432, spelling n=1800/level):

| Arm | test | dev | unseen | spell L/M/H |
|---|---|---|---|---|
| none (shipped) | **99.59** | **71.01** | 18.75 | 97.28 / 93.44 / 85.28 |
| explicit | **99.59** | **71.01** | 18.75 | 97.28 / 93.44 / 85.61 |
| v1 full | 98.72 | 66.91 | 16.44 | **98.06 / 96.89 / 93.61** |
| **v2 safe** | **99.59** | **71.01** | 18.75 | 97.28 / 93.44 / 85.28 |
| v2 full | 98.96 | 69.78 | **19.44** | 98.28 / 95.94 / 91.28 |

Reading: normalisation is a **trade**, not a free win. It buys spelling
robustness and costs novel-phrasing accuracy (personal dev Bangla:
none 92.17, v2 91.50, v1 89.25). v2 keeps most of the spelling gain
(personal heavy +2.66pt vs explicit; store heavy +5.67pt vs none for
full) at much lower dev cost than v1, and removes the semantic harms.
**Recommendation: personal = v2 full; store = v2 safe** (zero measured
classification change on every slice, amount extraction fixed) until
store is retrained with v2-full + spelling augmentation and re-measured.
Adaptive routing by unknown-token ratio was tried and **failed**: dev
novelty looks like misspelling (personal dev unknown-ratio mean 0.39);
routing at 0.34 gave dev 92.86 / spelling-heavy 94.00 vs always-full
92.69 / 95.94. Not shipped.

Probe (self-authored, labelled by construction; classification was
already 97.2% personal / 100% store with no normalisation — the gain is
extraction, not classification): amount extraction personal
explicit/v1 **23.5%** -> v2 **100%** (n=68); store **11.8% -> 100%**
(n=17). 100% on a self-authored probe is a unit test, not generalisation.
Hybrid lexicon on v2-full (selective override <0.85, unchanged rule):
test 98.62 -> 99.00 (91 overrides), dev 92.69 -> 93.14, hard
91.30 -> 90.22 and hard ECE 0.045 -> 0.092 (confidence not recomputed
after override — known defect, unchanged).

## Calibration (fit on dev-main only; dev already informed alpha/lexicon)

Personal v2-full: shipped T=0.35, dev-fit T=0.40.
ECE (shipped T / fit T): test 0.0073/0.0049, dev 0.0338/0.0374,
unseen 0.2985/0.2595, hard 0.0450/0.0448, spelling-heavy 0.0133/0.0111.
Dev-fit threshold for 99% precision: conf >= 0.945 at T=0.40
(dev coverage 76.5%, precision 99.09%). Transfer: test coverage 96.0%
precision 99.62%; spelling-heavy 88.7% / 99.25%; hard 70.5% / 97.14%;
**unseen 16.9% / 59.3%**; ambiguous 40.0% / 72.2% (labels arbitrary).
Legacy >= 0.90 (shipped T): dev coverage 84.0% precision 97.42%;
unseen coverage 28.5% precision 64.29%.

Store (none/safe): shipped T=0.30, dev-fit T=0.65.
ECE shipped/fit: test 0.0106/**0.1199**, dev 0.1852/0.1447,
unseen 0.2373/0.0601, spelling-heavy 0.0461/**0.2424** — a temperature
fit on dev phrasing actively destroys calibration on test/spelling
phrasing. **No threshold reaches 95% precision on store dev at any
coverage** (ranking coverage@95% = 0). Legacy >= 0.90: dev coverage
71.3% precision **74.6%**; test 96.8% / 99.87%; unseen 0.5% / 50.0%.
**Store must not auto-record at the legacy 0.90 threshold.** Either
confirm everything in store mode, or gate on additional signals
(unknown-ratio, cue presence) refit on consented real data. Do not ship
the dev-fit T=0.65.

Unseen-item slices are catastrophic in both modes (personal 38.9%,
store 19.4% combined) and confidence there is meaningless
(auto-threshold precision ~59-64% personal). Unknown brands/items must
ask, never auto-record — current confidence alone cannot detect them.

## Abstention states (implemented in calibration.py)

Priority: `unknown` (empty/emoji/url/unknown-high/no-amount-no-cue/
very-low-conf) > `ambiguous` (direction question, negation, future,
range/negative, multi-amount, lexicon-ambiguous, near-tie) >
`partial` (missing amount/purpose/category) > `clarify`
(confirm-card band) > `understood` (only state that may auto-record).
OOD/adversarial probe (n=27/mode): legacy gate auto-recorded
**6/27 personal**, 0/27 store; state machine `understood` **0/27 both**
(personal unknown 12 / ambiguous 11 / partial 4; store 16 / 8 / 3).
State distribution + `understood` precision (first 2000 rows):
personal dev coverage 67.8% precision 98.75%, test 85.9% / 99.18%;
store dev 48.8% / **79.1%**, test 74.4% / 99.73%. The store-dev number
is the honest frontier: state machine alone does not make store
auto-record safe on novel phrasing.

## Failures / not done

- v2 spelling-heavy is below v1 (personal 95.94 vs 97.44; store full
  91.28 vs 93.61): the price of removing edit-distance-1. Synthetic
  spelling noise is generated from the same variant tables v1 corrects
  against, so part of v1's edge is circular; the semantic harms are not.
- Personal dev Bangla still costs -0.67pt vs no normalisation.
- **Kotlin port not done**: shipped Android still runs explicit-only
  personal / none store. v2 tables+logic are ~40 KB Python source;
  port + parity tests required before any shipped claim.
- No retraining (weights unchanged); store v2-full needs retrain to use.
- Calibration/thresholds fit on synthetic dev that already informed
  alpha and the lexicon threshold; refit on consented real data.
- Amount-word coverage is a finite list (no `paune` compounds beyond
  the implemented forms, no dialectal numerals, `1.500` flagged
  ambiguous, dates/quantities only flagged, not parsed).
