# Store v7: due/return/direction experiments

2026-12-14. Synthetic data only; no real-world accuracy claim.
Code: `store_direction/augment_v7.py`, `train_store_v7.py`,
tests `tests/test_store_v7.py`. Raw numbers:
`store_direction/results_v7.json`. Candidate:
`store_model_v7_int8.npz` (same dim/alpha format as v5/v6, 770,523 B),
**not** wired into Kotlin/README; v5/v6 files untouched; no push.

## Contamination / selection disclosure

- Selection score = mean combined accuracy on dev-main (n=5,292) +
  held-out direction (n=684) + unseen synonyms (n=144). **All three are
  validation, not blind**: dev was used for v5/v6 tuning; held-out/unseen
  failure classes informed v6 round 3 and the v7 frame design below.
- Final synthetic test (n=9,450) was **not** used for selection. It was
  evaluated exactly once, after selection, for the winning variant only.
- No held-out/unseen/dev/final-test template is copied in v7 augmentation
  and unseen-synonym tokens (`udhar`, `khata saf`, `on tick`, `ghureye`,
  `pocha`, …) are absent — asserted in `tests/test_store_v7.py`.
- Retention (train-template rows, unseen seed, n=4,200) is a sanity floor
  against transaction-family forgetting, not part of the score; a winner
  under 99% retention would not have been saved. It saturates and is a
  weak proxy (see STORE-ROOT-CAUSE.md).
- Alpha was swept {0.9, 1.2, 1.5} per variant on the same validation
  score. The winner sits at the sweep edge (1.5); wider alpha was **not**
  explored after the single final-test look, to avoid re-selecting on it.
  A future round should sweep wider before any final evaluation.

## Hypothesis

v6 round 3's keyword-free pool contained only due/payment/sell templates
(9/6/3) and zero return/stock_out rows — an intent-prior shift. Held-out
return fell 70→47% and return_vs_adjustment 56→33% while due rose.
v7 adds event-structure frames balanced across due / payment_received /
return / stock_out / sell / purchase (goods+money direction, promise
dates, old-account settlement, goods-back/money-back, damaged-with-nobody
-refunded), plus contrastive triples sharing item/customer/amount where
only the direction clause flips.

## Results (combined intent+category; best alpha per variant)

| Variant | alpha | Dev 5,292 | Held-out 684 | Unseen 144 | Retention | Selection |
|---|---|---|---|---|---|---|
| v6 candidate (baseline) | 1.2 | 78.29% | 75.88% | 68.75% | 100% | 74.31% |
| A return-vs-adjustment triples only | 1.5 | 81.54% | 76.75% | 67.36% | 100% | 75.22% |
| **B balanced 6-intent pool (winner)** | **1.5** | **83.60%** | **87.13%** | **69.44%** | **100%** | **80.06%** |
| C balanced, gentle (ep4 lr.012 anchor5e-4) | 0.9 | 80.65% | 80.56% | 68.75% | 99.98% | 76.65% |
| D patch from v6 (anchored, bal+replay) | 1.2 | 80.76% | 82.89% | 65.97% | 100% | 76.54% |
| E = B, finetune seed 13 (diagnostic only) | 1.5 | 83.11% | 87.43% | 68.75% | 100% | 79.76% |

Final test, single post-selection look, winner only: **99.05%**
(n=9,450), vs v6's previously recorded 98.02% and v5 98.59% / v3 98.72%.
No transaction-family regression on this look; it remains one synthetic
phrasing family, not a real-world claim.

Held-out per-intent, v6 → v7-B: due 44.4→**60.2%**, return 47.2→**100%**,
payment_received 91.7→95.4%, sell 100→99.1%, purchase 97.2→97.2%,
stock_out 66.7→66.7%, store_expense 100→100%.
Per-axis: return_vs_adjustment 33.3→**66.7%**, refund_direction
70.8→100%, due_created_vs_settled 62.5→73.6%, dilam_pelam_roles
71.5→80.6%, cash_vs_credit 99.1→98.1%, sale_vs_payment 100→100%,
purchase_vs_stock 97.2→97.2%. Languages: Bangla 92.98% > Banglish
85.09% > English 83.33%.
Dev errors 1,149 → 868; largest pair still payment_received→due (320),
then return→purchase / stock_out→sell / stock_out→due (84 each).

## Failures / what did not work

- **A (return triples alone)** fixed return (held-out return 100%,
  return_vs_adjustment 72.2%) but rotated errors back: due fell to
  30.6% and payment to 65.7% held-out. Single-axis patching rotates the
  confusion triangle, as in v6 rounds.
- **C (gentler lr/anchor, fewer epochs)** underfits the new frames:
  held-out 80.56% vs B 87.13%. Gentleness is not free.
- **D (patch v6 instead of retraining from v5)** is respectable
  (82.89% held-out, return 100%) but unseen synonyms drop to 65.97%
  and store_expense held-out falls to 86.1% — patching inherits v6's
  prior shift.
- **Seed check E** (diagnostic, not selection-eligible): selection
  79.76% vs B 80.06%, held-out even slightly higher (87.43%). B's gain
  is not a single-seed fluke; seed noise is ~±0.3pt selection.
- Feature changes were not attempted: the hashed-feature function is
  shared with the Kotlin adapter, so a feature tweak would break
  npz/Kotlin parity and is a separate, larger change.

## Remaining frontier (honest)

- **stock_out is now the held-out weak spot** (66.7%): all 36 errors are
  stock_out→return — damaged goods "set aside, not returned to anyone"
  still reads as return; negation of return is not represented.
  return_vs_adjustment is capped by this, not by return itself.
- **Due is better, not solved**: 60.2% held-out, 16.7% on unseen
  synonyms (due/payment unseen axis 25.0%). Unseen overall barely moved
  (68.75→69.44%): v7 taught constructions, not vocabulary — same lesson
  as v6.
- Dev payment_received→due (320) remains the largest single error;
  the due/payment/sell triangle still rotates at the margins.
- Confirmation gate stays mandatory for due/payment/return/stock_out.
  Dev 83.6% / held-out 87.1% on synthetic validation do not justify
  auto-recording store entries.
