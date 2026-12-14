# Store v8: stock_out-vs-return negation + due/payment balance

2026-12-14. Synthetic data only; no real-world accuracy claim.
Code: `store_direction/augment_v8.py`, `train_store_v8.py`,
tests `tests/test_store_v8.py` (11/11 with v7 tests). Raw numbers:
`store_direction/results_v8.json`. Candidate:
`store_model_v8_int8.npz` (same dim/format, 781,629 B, alpha 2.1),
**not** wired into Kotlin/README; v7 file untouched (sha256 verified
unchanged in-script); no push.

## Contamination / selection disclosure

- Selection score = mean combined accuracy on dev-main (n=5,292) +
  held-out direction (n=684) + unseen synonyms (n=144). **All three are
  validation, not blind**: dev used for v5/v6/v7 tuning; held-out/unseen
  failure classes informed v6 round 3, v7 frames and v8 frames.
- Alpha swept wider {1.2, 1.5, 1.8, 2.1} per variant on that validation
  score only. Every variant's best alpha is again the sweep edge (2.1),
  monotonic in alpha; the sweep was **not** extended beyond the set
  fixed before training, and not revisited after the final-test look.
- Candidate saved only because the winner beat v7-B selection
  (80.06% at alpha 1.5, recomputed exactly) with retention 100% (>= 99%
  gate). Retention saturates and remains a weak proxy — see final test.
- Final synthetic test (n=9,450): evaluated **exactly once**, winner
  only, after selection, because it beat v7. **Look count: 1st for v8,
  5th overall** (v6 rounds 1–3, v7 winner, v8 winner). It was not used
  for selection and nothing was re-selected or re-tuned on it.
- No dev/held-out/unseen/final-test template is copied in v8
  augmentation and unseen-synonym tokens (`udhar`, `khata saf`,
  `on tick`, `ghureye`, `pocha`, …) are absent — asserted in tests.

## Hypothesis

v7-B frontier: held-out stock_out 66.7% with all 36 errors
stock_out→return (negated return not represented); held-out due 60.2%
vs payment 95.4%; dev payment_received→due (320) largest error.
v8 adds an exactly-balanced 6-intent pool (2,000/intent at 12k):
stock_out with explicit negated return/refund (`ferot pathano hoyni`,
`ferot ney ni`, no refund / never sent back) vs un-negated return;
due as goods-out + money-absent/future (`hate aseni`, `baki roilo`)
vs payment as old-balance-settled + money-in + no goods
(`paona mitiye joma dilo`, `paona ar roilo na`); sell/purchase foils
carry their own negations so negation is not a stock_out shortcut.
B/C/D retrain from v5 on the exact v7-B recipe plus the v8 pool, so
the only change vs v7-B is the v8 data (and alpha).

## Results (combined intent+category; best alpha per variant)

| Variant | alpha | Dev 5,292 | Held-out 684 | Unseen 144 | Retention | Selection |
|---|---|---|---|---|---|---|
| v7-B (baseline, as shipped) | 1.5 | 83.60% | 87.13% | 69.44% | 100% | 80.06% |
| A alpha-only v7 (no training) | 2.1 | 83.84% | 87.72% | 69.44% | 100% | 80.57% |
| **B balanced v8 12k (winner)** | **2.1** | **85.51%** | **88.16%** | **69.44%** | **100%** | **81.04%** |
| C balanced v8 24k (dose) | 2.1 | 85.41% | 87.28% | 70.14% | 100% | 80.94% |
| D negation-only 12k (ablation) | 1.8 | 82.99% | 87.87% | 67.36% | 100% | 79.41% |
| E patch v7 (anchored, v8+replay) | 2.1 | 82.20% | 84.80% | 69.44% | 100% | 78.81% |

Final test, single post-selection look, winner only: **97.70%**
(n=9,450), vs v7's previously recorded **99.05%** — a **−1.35pt
regression** on the familiar final-test phrasing family, despite
retention 100%. The pre-set gate (selection + retention) was met, so
the candidate file exists, but this is the v6 trade-off again:
validation gains bought with final-family forgetting. **Do not ship
v8 over v7 on this evidence without an explicit owner decision**;
nothing was re-tuned on the final look to chase it back.

Held-out per-intent, v7-B → v8-B: stock_out 66.7→**77.8%** (errors
36→24, all still →return), return 100→100%, payment 95.4→**100%**,
sell 99.1→100%, purchase 97.2→100%, due 60.2→**51.9%** (regression),
store_expense 100→**86.1%** (regression).
Per-axis: return_vs_adjustment 66.7→77.8%, refund_direction 100→100%,
due_created_vs_settled 73.6→65.3%, dilam_pelam_roles 80.6→84.7%,
cash_vs_credit 98.1→95.4%, purchase_vs_stock 97.2→95.4%.
Languages: Bangla 92.54% > Banglish 87.72% > English 84.21%.
Dev errors 868 → 767; payment_received→due 320 → **207** (still the
largest pair), then return→purchase / stock_out→sell (84 each).
Unseen flat at 69.44%: due 16.7→20.8%, payment 33.3→33.3% — v8 taught
constructions, not vocabulary, same lesson as v6/v7.

Attribution, honestly: alpha alone (A) accounts for ~0.5pt of B's
~1.0pt selection gain over v7-B as shipped; the v8 data accounts for
the rest, mostly dev (+1.7pt over A) and held-out (+0.4pt over A).

## Failures / what did not work

- **Due regressed while payment saturated.** Held-out due 60.2→51.9%
  (due→sell 32 of 52 due errors) even as payment hit 100% and dev
  payment→due fell 320→207. The due/payment "balance" shifted the
  boundary toward payment; due creation without a due keyword still
  reads as sell. The triangle rotated, it did not resolve.
- **store_expense regressed** (held-out 100→86.1%, dev
  store_expense→payment 32): the v8 pool has no store_expense rows, and
  payment frames about bills/settlement pull expense into payment.
  A 6-intent pool in a 7-intent model is a prior shift for the 7th.
- **D (negation-only ablation)** proves the negation signal is real —
  best stock_out of any variant (85.2% held-out) — but selection
  79.41% fails: dev fell to 82.99% and unseen to 67.36%. Single-axis
  pools rotate errors, as in v6/v7.
- **C (double dose, 24k)** over-rotates: stock_out 80.6% and dev
  payment→due down to 158, but held-out due collapses to 43.5%.
  More of the same frames is not more generalisation.
- **E (patch v7 instead of retraining)** fails again (78.81%):
  due 36.1%, store_expense 77.8% held-out. Patching inherits and
  amplifies the prior shift; retraining from v5 remains necessary.
- **Alpha edge again.** All variants improve monotonically to 2.1.
  Whether alpha > 2.1 helps validation is unknown and was not tested;
  testing it now, after the final-test look, would risk selecting on
  that look. A future round must fix a wider alpha set *before* any
  final evaluation.
- **Final-test regression −1.35pt** (above). Retention (100%) did not
  predict it, confirming retention is a sanity floor only.

## Remaining frontier (honest)

- stock_out negation is **partially** represented now (77.8%), not
  solved: all 24 remaining held-out stock_out errors still go to
  return. The bag-of-ngrams model can learn negated bigrams, but
  damage+set-aside surface form still dominates at the margin.
- Due is the weakest held-out intent (51.9%) and unseen due/payment
  remain poor (20.8% / 33.3%). This needs broader event-structure
  data (real consented phrasing) or a feature/model change for
  negation/future/roles — more templates of this kind plateau and
  rotate (C/D/E).
- Confirmation gate stays mandatory for due/payment/return/stock_out.
  Dev 85.5% / held-out 88.2% on synthetic validation, with a final-
  family regression, do not justify auto-recording store entries,
  and do not by themselves justify replacing v7.
