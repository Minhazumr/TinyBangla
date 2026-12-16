# Evaluation — TinyBangla

How to read this file (separated 2026-12-16 after external review):

- **Current shipped**: Personal v5 + selective lexicon (dev 91.7%),
  Store v3 (dev **71.0%** — same-head figure for the shipped head),
  agentic heads Python+Kotlin parity. Complete assets 1,170,005 B
  under the ≤2 MB cap.
- **Best experimental candidate (not shipped)**: Store v7 (dev 83.6%),
  agentic candidate hybrid 99.9% synthetic selection — held pending
  blind eval on real phrasing + owner go-ahead.
- **Independent / pseudo-blind eval**: agent-authored held-out sets,
  frozen before evaluation — [docs/PSEUDO-BLIND-EVAL.md](docs/PSEUDO-BLIND-EVAL.md)
  (round 1 agentic 40.8% → 86.7% after morphology fixes; fresh
  round 2 untouched 55.8%, 63.3% after a small general batch).
- **Real-world eval**: none yet. No consented real-message set exists;
  no number in this repo is a real-world accuracy claim.
- **Historical experiments**: everything below this header, in
  chronological order. Figures there (incl. Store 73.0% dev) belong
  to the head named in that section — v5, not shipped v3.

---

## Setup
- Synthetic data only, no user data. Personal train 26,400, test 7,200;
  store train 33,600, test 9,450. Balanced EN/বাংলা/Banglish.
- Split by template family: test phrasings disjoint from train phrasings.
- Hashed char 2-6 grams + word uni/bigrams, logistic regression (scipy L-BFGS),
  int8 per-row quantization, joint intent+category decoding with compatibility mask.
- Mode is explicit context selecting Personal vs Store head; never mixed.
- Amounts masked in features; amount/date extraction is rule-based (not measured here).

## Results (held-out, unseen phrasing)
| Mode | Intent | Category | Combined (intent+category) | EN combined | বাংলা combined | Banglish combined |
|---|---|---|---|---|---|---|
| Personal | 90.0% | 88.4% | **88.4%** | 91.0% | 88.2% | 86.0% |
| Store | 79.1% | 76.7% | **62.0%** | 68.7% | 59.0% | 58.4% |

Combined across both modes (weighted): **73.4%**. Model size:
personal head 2.75 MB + store head 1.97 MB
= **4.72 MB** int8 raw weights
(compressed `.npz` files are smaller; raw is the honest deployment budget).

> ⚠️ Below the 90% / 99% targets on unseen phrasing. Size is not the
> bottleneck — phrasing diversity in training data is. See EVAL.md.

## Size vs accuracy tradeoff (earlier sweep, same data family)
- Personal dim 65,536 (1.38 MB) vs 131,072 (2.75 MB): combined within ~0.3pt.
- Store dim 65,536 (1.31 MB) vs 98,304 (1.97 MB): combined within ~0.3pt.
- Conclusion: bigger hash space does not buy accuracy here. Data diversity does.
  Item-centric augmentation + stronger regularization lifted personal combined
  from 77.4% to 88.4%.

## Honest verdict
Below 90% combined in both modes; far below 99%. Personal intent alone is
90.0%. Store is weakest (62.0% combined) — sell/purchase/due/
payment phrasings overlap heavily and product categories are harder.
99% whole-record will need: much richer phrasing data (real consented examples),
rules+confidence gate (auto-record only high-confidence, confirm the rest),
and likely a tiny transformer comparison. Do not ship auto-recording at these numbers.

## Confusion examples — personal
- `brother got 15000 from me` (en) true transfer/transfer → pred income/remittance
- `নগদ একাউন্ট এ কত টাকা আছে` (bn) true query/balance_query → pred transfer/transfer
- `khata kolom babod 40 taka gelo` (bl) true expense/education → pred transfer/transfer
- `rater khabar er jonno 500 taka laglo via bkash` (bl) true expense/dining → pred transfer/transfer
- `watch took 250 from me from nagad` (en) true expense/shopping → pred income/salary
- `nagad e kto taka ache` (bl) true query/balance_query → pred income/remittance
- `expense 1200 milk` (en) true expense/groceries → pred query/spending_query
- `snacks babod 40 taka gelo via rocket` (bl) true expense/dining → pred transfer/transfer

## Confusion examples — store
- `[MODE=STORE] paikar mal dilo creamer box bill 20000` (bl) true purchase/cosmetics → pred return/cosmetics
- `[MODE=STORE] new stock arrived broom bundle cost 400` (en) true purchase/general_goods → pred stock_out/general_goods
- `[MODE=STORE] চিনির বস্তা আর স্টকে নেই ১০ কেজি` (bn) true stock_out/grocery_goods → pred purchase/grocery_goods
- `[MODE=STORE] a customer cleared 1500 payment` (en) true payment_received/electronics → pred payment_received/hardware
- `[MODE=STORE] cementer bosta bkri kore pelam 10000` (bl) true sell/hardware → pred payment_received/hardware
- `[MODE=STORE] ধারে বিক্রি করিম ২৫০ টাকা` (bn) true due/stationery → pred sell/stationery
- `[MODE=STORE] supplier delivered broom bundle 2 carton bill 8000` (en) true purchase/general_goods → pred return/general_goods
- `[MODE=STORE] collected 3,000 from local buyer against due` (en) true payment_received/electronics → pred payment_received/general_goods

## Next steps
1. Expand phrasing diversity (verb synonyms, word order, abbreviations) per mode/language.
2. Confidence calibration: measure accuracy at coverage thresholds (auto vs confirm).
3. Kotlin inference module + on-device correction learning.
4. Consented real-world eval set; synthetic accuracy is not a real-world claim.

## Iteration 2 (2026-12-14)
Expanded train phrasing (verb synonyms, word order, abbreviations, dropout
augmentation; personal train 58,719, store train 76,103), test
template families unchanged/held out. Store schema corrected: due/payment
category = due_account/payment_account (product not present in those texts;
v0.1 product label there was unknowable and capped combined accuracy).
Word-trigram/prefix features tried and rejected (combined fell to 85.2%/86.2%).

| Mode | Intent | Category | Combined | EN | বাংলা | Banglish |
|---|---|---|---|---|---|---|
| Personal | 90.0% | 89.8% | **89.8%** | 97.5% | 82.7% | 89.1% |
| Store | 88.5% | 94.6% | **88.5%** | 85.9% | 88.5% | 91.2% |

Weighted combined **89.1%**. Size **4.94 MB**
int8 raw (personal 2.24 + store 2.70), within 4-5MB.
Still below 99% raw accuracy. Confidence ranking (joint softmax):
- Coverage at >=99% precision: personal **33.3%**, store **60.7%**
- Coverage at >=95% precision: personal 75.9%, store 84.0%
- At confidence >=0.5: personal coverage 74.8% precision 95.4%; store coverage 55.8% precision 99.5%
- ECE personal 0.198, store 0.339 (under-confident joint product;
  temperature scaling on a validation split needed before shipping thresholds;
  coverage-at-precision above is ranking analysis on test, not a tuned threshold claim)

Interpretation: auto-record only the high-confidence slice (~33% personal /
~61% store at 99% precision), confirm the rest. 99% raw whole-record not reached.

## Iteration 3 (2026-12-14)
Changes: Bangla morphology/phrasing expansion targeted at v2 error classes
(expense→transfer, Bangla balance-query→income, store purchase→stock_out/return,
due→sell/payment), owner hard-case variants (medicine-for-mom = expense/health;
send-to-Arif-in-bKash = transfer), word suffix/prefix + script-shape features,
joint intent weighting alpha and temperature scaling tuned on an 8% validation
split of train (personal alpha 1.8 T 0.2; store alpha 2.6 T 0.3), then final
models retrained on all train. Personal train 71,658; store train 87,729.
Held-out test generators/seeds/template families unchanged from v0.1/v2.
IMPORTANT honesty note: v3 train expansion was informed by v2 test error
analysis (construction classes, not copied test rows), so v3 test numbers are
no longer a fully blind estimate for those constructions. A fresh blind
template family / real consented set is needed before claiming these rates.

| Mode | Intent | Category | Combined | EN | বাংলা | Banglish |
|---|---|---|---|---|---|---|
| Personal | 97.9% | 95.3% | **95.3%** | 98.4% | 93.3% | 94.3% |
| Store | 99.6% | 99.9% | **99.6%** | 98.9% | 99.9% | 100.0% |

Weighted combined **97.7%**. Size **4.94 MB** int8 raw
(personal 2.24 + store 2.70), within 5MB.
Calibration (temperature from validation): ECE personal 0.206 → **0.025**,
store 0.283 → **0.011** on test.
Coverage at >=99% precision: personal **79.3%** (v2: 33.3%),
store **100%** (v2: 60.7%). Coverage at >=98%: personal 91.7%, store 100%.
Owner hard cases: **7/7 correct** intent+category, incl. "Osudh for mom"
→ expense/health and "Send 200 taka to Arif in bkash" → transfer/transfer.
Person/account slots remain rule-parser responsibility, not model-measured.
Remaining top confusions: personal bn expense→transfer (98), groceries→health
(bl 31, bn 28; hard-case medicine data over-fires health), shopping/dining→health;
store en purchase→stock_out (25), due→sell (en 8, bn 4).
Still below 99% raw personal; store above 99% only under the caveat above.

## Iteration 4 (2026-12-14, coordinator loop)
Compositional slot-order grammar data + heavy spelling augmentation +
phonetic normalization (train+serve) + capped hard-case rows + lexicon brand
rows (soft_drink->dining subcategory) + fast minibatch Adam trainer.
Personal train 149,305; store train 170,547. Held-out test unchanged.
Independent dev set (exp_devset, never trained on) as secondary check.

| Mode | Intent | Category | Combined | EN | বাংলা | Banglish | Dev combined |
|---|---|---|---|---|---|---|---|
| Personal | 98.4% | 98.3% | **98.3%** | 99.5% | 96.4% | 98.9% | 91.6% |
| Store | 99.1% | 99.9% | **99.1%** | 99.1% | 99.8% | 98.4% | 67.5% |

Weighted combined **98.8%**. Size **4.94 MB**.
Coverage at >=99% precision: personal 96.3%, store 100% (test);
dev personal 32.0%, dev store ~0% (confidence does not transfer to new
store phrasing families; dev store intent is the generalization gap).

## Iteration 5 (2026-12-14, coordinator loop)
Cached-feature trainer, 16 epochs, larger compositional sets, Bangla x2
upweight (personal), store direction-cue semantic expansion, alpha tuned
on dev (disclosed). Personal train 233,979; store train 242,369.

| Mode | Intent | Category | Combined | EN | বাংলা | Banglish | Dev combined |
|---|---|---|---|---|---|---|---|
| Personal | 99.0% | 98.6% | **98.6%** | 99.6% | 97.5% | 98.8% | 91.7% |
| Store | 98.6% | 99.2% | **98.6%** | 97.2% | 98.9% | 99.7% | 73.0% |

Weighted **98.6%** (below v4 98.8%: dev-tuned alpha + direction data hurt
store EN test while improving store dev 67.5% -> 73.0%).
Coverage at >=99% precision (test): personal 99.0%, store 99.1%.
Best per mode so far: personal v5 98.6%, store v3 99.6% test / v5 73.0% dev.

## Iteration 6 (2026-12-14, coordinator loop) — hybrid system
Selective lexicon override on personal v5 (override only when model category
prob < 0.85; threshold tuned on dev+hard-dev only, test untouched):
personal test 98.6% -> **99.0%** (91 overrides). Full override also 99.0%
test but hard-case slice 91.3% -> 83.5%; selective: hard 89.4% (lexicon
still hurts adversarial bazar/medicine-bill contexts — ship selective,
keep hard-case monitoring). Weight-avg/prob ensemble v4+v5: test 98.7%,
dev 91.9%, hard 91.0-91.3% (no gain over v5+lexicon).
Spelling slices (v5 personal): light 98.5%, medium 98.0%, heavy 97.4%.
Hard-case slice v5 model: **91.3%** combined (v2: 64.9%).
Canonical taxonomy: all 17 personal labels resolve to cat.* IDs;
soft drink/drink/beverage -> cat.beverage (taxonomy/, 14/14 tests).
Ambiguity gate: bare amount/person + low-confidence -> ask user
(exp_devset taxonomy A1-A7); auto-record only above calibrated threshold.

## Best system (historical, within then-5MB budget)
Personal v5 + selective lexicon: **99.0%** test (EN 99.6 / বাংলা 97.5 /
Banglish 98.8 model-only), dev 91.7%, hard 91.3% model-only.
Store v3: **99.6%** test (EN 98.9 / বাংলা 99.9 / Banglish 100.0);
store v5 dev 73.0% is the generalization frontier.
Weighted best-combo test combined: **99.3%**. Size 4.94MB + 50KB lexicon.
Coverage at >=99% precision (test): personal 99.0%, store 100% (v3).
Honest limits: synthetic data only; v3+ train expansion informed by v2
error classes; dev phrasing families (personal 91.7%, store 73.0%) and
unseen items/brands remain well below 99% — real consented data required
before claiming 99% in the wild. 99% raw on the held-out synthetic test
is reached by the hybrid system; 99% on unseen real phrasing is not.
