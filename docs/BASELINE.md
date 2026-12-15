# Baseline reproduction — TinyBangla specialist A audit

Date: 2026-12-14 (Asia/Dhaka). Scope: **inference-only reproduction of the
shipped weights**. No training was run, nothing was tuned on the final test
sets, and no artifact was overwritten. All data is synthetic; no number here
is a real-world accuracy claim.

## Verdict

The four headline numbers reproduce **exactly** from the shipped weights —
but they are not one model. They are a mixed combination, and that must stay
explicit in every downstream comparison:

| Claimed | Reproduced | n | Errors | What it actually is |
|---|---:|---:|---:|---|
| Personal test 99.0% | **99.00%** | 7,200 | 72 | personal **v5 + selective lexicon** (thr 0.85, 91 overrides) |
| Personal dev 91.7% | **91.72%** | 3,600 | 298 | personal **v5 model-only** (hybrid: 92.17%, 66 overrides) |
| Store test 99.6% | **99.59%** | 9,450 | 39 | store **v3 model-only**, no spelling normalisation |
| Store dev 73.0% | **72.96%** | 5,292 | 1,431 | store **v5 model-only** (store v3 dev: **71.01%**) |

Consequences for P0 work:

- Store test and store dev headlines come from **different heads** (v3 vs
  v5). Any "store generalisation" change must report test **and** dev for
  the *same* head, or it can silently trade one for the other (v5 already
  did: dev 71.0→73.0, test 99.59→98.59).
- Personal dev headline is model-only while personal test headline is
  hybrid. Report both variants on both sets.
- The test sets are no longer blind: from v3 onward training expansion was
  informed by test *error classes* (disclosed in `EVAL.md`/`README.md`),
  alpha was tuned on dev (v5), and the lexicon threshold was tuned on
  dev+hard-dev. Treat test as a regression check, dev as the (also
  partially tuned-on) generalisation signal. A fresh blind set is still
  required before any external claim.

## Method (exact)

Environment: Python 3.12.3, NumPy 1.26.4, SciPy 1.11.4, Linux x86_64 VM
(shared CPU; latency below is indicative, not a device benchmark).

Weights evaluated as shipped, int8 dequantised (`W = Q * per-row scale`):

- `personal_model_v5_int8.npz` — dim 106,496, alpha 0.8 (in npz; temperature
  **not** in npz, hard-coded 0.35 in `train_v5.py`), intents 4, categories 17.
- `store_model_v3_int8.npz` — dim 122,880, alpha 2.6, temperature 0.3 (in npz).
- `store_model_v5_int8.npz` — for the dev headline / same-head comparison.

Preprocessing differs per head and is load-bearing:

- Personal v5 / store v5: `spelling.normalize.normalize()` → `features_v3`
  (char 2–6 grams + word uni/bigrams + `suf3/suf4/pre3` + `shape=bn/lat` +
  `first/last`, amounts masked to `#`, MD5 hash % dim, L2-normalised).
  Note `train_v3.py` monkey-patches `train.features = features_v3` at
  import; importing `train` alone gives the *base* feature function.
- Store v3: `features_v3` **without** spelling normalisation. Diagnostic:
  wrongly applying normalisation to store v3 drops test combined
  99.59% → 98.72% (EN purchase→stock_out 25→113). The Kotlin export encodes
  this per-model flag; keep it.

Decoding: joint `alpha*logSoftmax(intent) + logSoftmax(category)` over the
intent↔category compatibility mask only (personal: expense/income/transfer/
query category groups; store: product cats → sell/purchase/stock_out/return,
expense cats → store_expense, `due_account`→due, `payment_account`→
payment_received). Combined = intent **and** category both correct.

Lexicon hybrid (personal only): `lexicon/matcher.py` longest-match;
override category only when lexicon fires, category differs, and model
category probability < 0.85 (fixed published threshold; **not** re-tuned
here — `eval_v6b.py` re-tunes it on dev+hard-dev, so it was not used as-is).

Data regenerated deterministically, not read from results files:

- Personal test: `train.gen(600, TEST_T, seed=777)` → 7,200. Verified
  identical multiset to shipped `test.jsonl.gz`.
- Store test: `train_v2.relabel_store(train_store.gen_store(450, TEST_T,
  seed=999))` → 9,450. The v1 `store_test.jsonl.gz` differs only by the
  pre-v2 labels: 2,700 due/payment rows carry product categories there
  instead of `due_account`/`payment_account` (6,750/9,450 rows identical).
  Evaluating v3 against the shipped file as-is would be wrong.
- Dev: `exp_devset/dev.jsonl.gz`, `slice="main"` only (ambiguous and
  unseen-item slices excluded, as in `results_v5.json`); store dev filtered
  to the head's categories (no rows dropped: 5,292).
- Exact-text overlap measured: shipped train∩test = 0 (both modes);
  dev-main ∩ test = 0 (both modes). This checks verbatim overlap only;
  construction-level similarity is not ruled out.

## Measured results

### Personal v5

| Set | Variant | Intent | Category | Combined | EN | বাংলা | Banglish |
|---|---|---:|---:|---:|---:|---:|---:|
| Test n=7,200 | model-only | 99.04% | 98.62% | 98.62% (99 err) | 99.62% | 97.50% | 98.75% |
| Test n=7,200 | + selective lexicon | 99.04% | — | **99.00% (72 err)** | 99.62% | 97.50% | 99.88% |
| Dev n=3,600 | model-only | 96.36% | 91.72% | **91.72% (298 err)** | 92.58% | 89.25% | 93.33% |
| Dev n=3,600 | + selective lexicon | 96.36% | — | 92.17% (282 err) | 92.75% | 89.33% | 94.42% |

Per-intent combined (model-only): test expense 94.5%, income/transfer/query
100% (compatibility mask + single-category intents make those near-free);
dev expense 91.9%, income 94.7%, transfer 97.0%, **query 83.3%** — dev query
is 150/180 category errors of `spending_query↔balance_query` (50 per
language, a whole template family). Top test confusions: bn expense→transfer
60, bl/bn groceries→health/transfer 24 each.

### Store v3 (test head) and v5 (dev head)

| Head / set | Intent | Category | Combined | EN | বাংলা | Banglish |
|---|---:|---:|---:|---:|---:|---:|
| v3 test n=9,450 | 99.60% | 99.86% | **99.59% (39 err)** | 98.92% | 99.87% | 99.97% |
| v3 dev n=5,292 | 71.03% | 83.18% | 71.01% (1,534 err) | 70.69% | 69.44% | 72.90% |
| v5 test n=9,450 | 98.59% | 99.15% | 98.59% (133 err) | 97.17% | 98.89% | 99.71% |
| v5 dev n=5,292 | 72.96% | 84.71% | **72.96% (1,431 err)** | 68.48% | 72.51% | 77.89% |

Per-intent combined, store dev v5: sell 66.9%, purchase 98.3%, stock_out
72.0%, **due 60.3%, payment_received 51.6%**, store_expense 89.2%, return
72.5%. The dev gap is direction semantics, not items: category (84.7%)
far exceeds intent (73.0%), and the top confusions are due↔payment_received
in both directions (~125/119/112 per language) plus due→sell. This is the
P0 store-generalisation target; item/category work will not move it much.

## Dataset sizes and class distribution (measured)

| Dataset | n | Unique texts | Languages | Intents |
|---|---:|---:|---|---|
| Personal test (gen. seed 777) | 7,200 | 5,104 | 2,400 each en/bn/bl | 1,800 each expense/income/transfer/query |
| Store test (gen. seed 999, relabelled) | 9,450 | 7,925 | 3,150 each | 1,350 each × 7 intents |
| Personal dev main | 3,600 | 2,782 | 1,200 each | 900 each × 4 |
| Store dev main | 5,292 | 5,122 | 1,764 each | 756 each × 7 |
| Dev all slices | 10,764 | 9,663 | 3,588 each | main + ambiguous 900 + unseen-item 972 |
| v1 `train.jsonl.gz` (not in public tree) | 26,400 | 18,324 | 8,800 each | 6,600 each × 4 |
| v1 `store_train.jsonl.gz` (not in public tree) | 33,600 | 26,134 | 11,200 each | 4,800 each × 7 |
| Hard cases train/dev/test | 855 / 350 / 644 | all unique | ~balanced | expense+transfer only |

Category distribution is **not** balanced — it follows intent structure:
personal test `transfer` 1,800, `balance_query` 1,192, `spending_query` 608,
income categories ~360 each, expense categories ~170–215 each (17 cats).
Store test `due_account`/`payment_account` 1,350 each, product categories
~640–700 each, store-expense categories ~260–280 each (15 cats). Dev mirrors
this shape. Duplicate texts are common in test (7,200 rows / 5,104 unique),
so effective sample size is smaller than n suggests.

Training-set sizes for the shipped heads exist only as claims in
`results_v*.json` / `EVAL.md` (personal v5 train 233,979; store v3 87,729;
store v5 242,369). The v3/v4/v5 training rows are **not persisted** — they
are generated in code (`train_v3/v4/v5.py` + augmentations + Bangla ×2
upweight for personal v5). Exact retraining reproducibility is therefore
unproven (see AUDIT.md); this baseline deliberately does not retrain.

## Footprint

| Artifact | Bytes | Notes |
|---|---:|---|
| Personal v5 raw int8 + scales + biases | 2,236,584 | (4+17)×106,496 weights |
| Store v3 raw int8 + scales + biases | 2,703,536 | (7+15)×122,880 weights |
| **Raw total** | **4,940,120 (4.94 MB)** | honest deployment number |
| `lexicon/lexicon.json` | 50,231 | → ~4.99 MB with lexicon, before labels/code |
| `kotlin/assets/model/personal_v5.bin` | 2,236,628 | TMDL v1, +44 B header/CRC vs raw |
| `kotlin/assets/model/store_v3.bin` | 2,703,582 | TMDL v1, +46 B |
| `kotlin/assets/model/labels.json` | 3,548 | required by Kotlin core (host-supplied) |
| `personal_model_v5_int8.npz` (compressed) | 621,729 | not the deployment size |
| `store_model_v3_int8.npz` (compressed) | 483,612 | not the deployment size |

SHA-256 verified against `CHECKSUMS.sha256` (all 4 entries OK):
personal npz `eddf8d9e…`, store v3 npz `a1ec2f2a…`, personal bin
`b3bf6051…`, store bin `e2e5bb82…`. The 5 MB budget has ~10 KB headroom
once lexicon+labels are counted — any new category row (personal +106,504 B,
store +122,888 B) or a second lexicon breaks it. P3 must budget explicitly.

## Latency (Python reference, this VM — not a phone)

Single-row, full pipeline (normalise where applicable + features + both
heads + joint decode + lexicon for personal), 300 rows, 20 warmup:

| Head | Mean | p50 | p95 | Batch ms/row (test set) |
|---|---:|---:|---:|---:|
| Personal v5 + lexicon | 0.66 ms | 0.53 ms | 0.85 ms | 0.68 |
| Store v3 | 0.99 ms | 0.71 ms | 0.91 ms | 0.99 |
| Store v5 | 0.94 ms | 0.76 ms | 1.04 ms | 1.21 |

Maxima (~26–32 ms) are VM scheduling noise on a shared CPU. No Kotlin/Android
latency has been measured (no JDK on this VM — see AUDIT.md). Do not quote
these as on-device numbers.

## Blockers / not reproduced

1. **Retraining** not attempted: scripts overwrite weights/results in place,
   evaluate on the final test, and tune on dev; dependencies are unpinned
   (no `requirements.txt`/`pyproject.toml`). Bit-exact or score-exact
   retrain is unverified.
2. **Kotlin compile/run** not possible here: no `java`/`kotlinc`. Python
   parity test passes; Kotlin correctness remains unexecuted.
3. **Calibration/coverage** claims (ECE, coverage at ≥99% precision) were
   not re-measured in this pass; they depend on temperature handling that
   differs between `train_v3.evaluate` and `train_v4.evaluate`.
4. Amount/date/person/account extraction is rule-based and outside these
   numbers entirely — combined intent+category is not whole-record accuracy.
