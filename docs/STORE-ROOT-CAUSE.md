# Store-mode generalisation: root cause, direction tests, v6 candidate

Specialist B investigation, 2026-12-14. Synthetic data only; no real-world
accuracy claim. Raw numbers: `store_direction/results.json`.
Code: `store_direction/{cases,model,augment}.py`, `train_store_v6{,b,c}.py`,
tests: `tests/test_store_direction.py` (7 tests).

## Honesty / leakage disclosure

- Final synthetic test (`store_test`, TEST_T templates) was **never trained
  on and never used for selection**. It was evaluated after selection in
  round 1, again for the round-2 winner, and (only if selected) a third
  time in round 3. Each look is recorded in `results.json`.
- Dev (`exp_devset` main, n=5,292) is **validation, not blind**: v5 already
  used it for alpha tuning and error classes.
- New held-out adversarial frames (n=684) and unseen-synonym frames (n=144)
  were written for this task and never trained on (template disjointness
  asserted in tests). Round-3 augmentation was designed after seeing
  *which intent class* failed on them (keyword-free due), so from round 3
  they are validation too. Unseen-synonym tokens are absent from all
  augmentation (asserted in tests).

## Measured before / after (combined intent+category)

| Model | Dev main 5,292 | Held-out direction 684 | Unseen synonyms 144 | Final test 9,450 |
|---|---|---|---|---|
| Store v3 (shipped/Kotlin) | 66.9% | 45.8% | 56.3% | 98.7% |
| Store v5 | 73.0% | 56.1% | 66.7% | 98.6% |
| v6 round 2 | 76.6% | 69.2% | 66.0% | 97.6% |
| **v6 candidate** (round 3) | **78.3%** | **75.9%** | **68.8%** | 98.0% |

Trade-off is explicit: v6 buys +5.3pt dev / +19.8pt direction held-out /
+2.1pt unseen synonyms over v5 at −0.6pt on the familiar final-test
phrasing family (98.6→98.0%; v3 shipped is 98.7%).
Whether that trade is worth shipping is an owner/coordinator decision;
v6 is a candidate file (`store_model_v6_int8.npz`, same dim/alpha format,
2.70 MB raw), **not** wired into Kotlin/README.

Per-axis held-out (v5 → v6): cash_vs_credit 59→99%, dilam_pelam_roles
44→72%, due_created_vs_settled 10→63%, purchase_vs_stock 95→97%,
refund_direction 69→71%, return_vs_adjustment 56→**33% (regression)**,
sale_vs_payment 51→100%. Per-intent v6: due 44% (was ~10% axis-level;
still weakest with return 47%), payment_received 92%, sell 100%,
purchase 97%, stock_out 67%, store_expense 100%.
Banglish 80% > Bangla 74% = English 74%.

## Dev error grouping (v5, 1,431 errors / 5,292; all intent errors)

Category-only errors = 0 in both v3 and v5: the compatibility mask makes
category follow intent, so combined accuracy *is* intent accuracy and
category-head quality is invisible in the headline. Semantic classes
(v5 → v6 round 2, errors 1,431 → 1,240; round 3: 1,149 errors, classes due_created_vs_settled 474, goods_out_no_sale 254, sale_credit_payment 135, goods_in_out_return 108, stock_movement 93, other 85, expense 0):

| Class | v5 | v6 | Top pairs |
|---|---|---|---|
| due_created_vs_settled | 487 | 309 | payment_received→due 356→155; due→payment_received 131→154 |
| sale_credit_payment_triangle | 174 | 353 | due→sell 137→311 (regression, see below) |
| goods_out_no_sale_read_as_sale | 312 | 216 | stock_out→sell 188→88; return→sell 124→132 |
| stock_movement_direction | 165 | 131 | sell→stock_out 85→88 |
| goods_in_out_return | 96 | 116 | return→purchase 84→87 |
| expense_vs_goods | 82 | 3 | store_expense→purchase 65→~0 |
| other | 115 | 112 | |

Worst dev templates are 100% wrong (42/42) for whole families, e.g.
`store/stock_out/bn/4` (বিক্রির অযোগ্য ক্ষতি… "unsellable loss" — contains
বিক্রি/sell), `store/sell/en/3-4` ("ledger note… banked", "moved off the
shelf"), `store/return/bn/2` (supplier return + সমন্বয়/adjustment),
`store/payment_received/en/2,4` ("ledger closed…", "pending amount… in
hand"). Mean confidence: correct 0.96, wrong 0.88 (v5) — confidence does
not separate direction errors; the gate cannot rescue them.

## Root causes

1. **Keyword, not event structure.** Training due rows almost always carry
   `baki/paona/dhare/credit/owes`; payment rows carry `shodh/porishodh/
   aday/cleared`. The model learns those tokens. Due expressed as event
   structure only — goods out + money future/absent ("khata te uthlo…",
   "samner soptahe debe", "nothing paid, stays on his tab") — reads as
   **sell** (62/108 held-out due rows → sell in v6; due intent-head-only
   accuracy on held-out was 17.6% for v5, payment 7.4%). Goods-out is the
   sell prior; absence/future of money is not represented.
2. **Bag of n-grams loses roles.** Hashed char 2–6 grams + word uni/bigrams
   + suffix/prefix features: `dilam` (I gave) / `dilo` (he gave) / `pelam`
   (I got) / `nilo` (he took) share most n-grams; subject/object order is
   only weakly in bigrams. v5's `direction_store` made this worse by
   **shuffling** cue/item/amount/customer parts, and `compositional_store`
   has a bug: Banglish rows fall back to Bangla cues (`sell_bn` key), so
   Banglish training rows contain Bangla cue phrases.
3. **Deterministic categories poison joint decode.** due/payment force
   `due_account`/`payment_account`, but those rows mention a product item,
   so the category head scores the true category low (held-out due:
   category-head accuracy 14.8%, mean logp −2.02 vs sell product −0.49).
   Joint decode `alpha·logp(intent)+logp(cat)` therefore taxes exactly the
   two hardest intents. (Neutralising this term failed — see experiments —
   because the intent head alone is weaker still.)
4. **Ontology overlaps, not just phrasing.** Credit sale is labelled `due`,
   not `sell`; cash sale `sell`; old-due collection `payment_received` —
   one surface (customer+item+amount) maps to three intents by money
   timing alone. `return` merges customer return+refund (money out) and
   supplier return+credit (money in) — opposite cash directions, one
   label. `stock_out` merges zero-stock, damage, expiry and count
   adjustment. Purchase-on-credit (supplier payable) has no label at all.
   Some "errors" are the taxonomy forcing a choice; ambiguous forms
   (`baki 500`, `refund 500`, bare customer+amount) must ask via the gate,
   and do (tested). Forced-label distribution on ambiguous rows is spread
   across sell/due/return/payment — no safe default exists.
5. **Alpha tuned on dev trades families.** alpha 2.4 maximises dev but
   minimises held-out direction (56.1% vs 59.4% at alpha 0.8 for v5):
   overweighting the intent head hurts where the intent head is the weak
   part. v6 uses alpha 1.2 (validation-selected, disclosed).
6. **Fine-tuning forgets.** Direction-only or shuffled fine-tunes lift
   dev/held-out but drop the familiar test family (round-1 winner:
   98.6→96.5% final test). Replay + gentler training only partly fixes
   this; a retention set from train templates saturates at 100% and does
   **not** predict final-test forgetting — it is a weak proxy, kept only
   as a sanity floor.

## Direction adversarial tests (`store_direction/cases.py`)

Minimal-pair axes, EN/বাংলা/Banglish, unseen customer names in held-out:
sale vs payment (goods+money now vs old due collected), purchase vs stock
(goods in vs damage/expiry/zero), due created vs settled
(`baki roilo/pore debe` vs `porishodh/shodh`), return vs adjustment
(refund+goods back vs write-off/count-short), cash vs credit
(`nogod pelam` vs `baki roilo`, incl. supplier-credit purchase),
refund direction (refund `dilam` to customer vs refund `pelam` from
supplier — same label, opposite verbs), dilam/pelam/dilo/nilo roles.
Plus unseen-synonym slice (`udhar`, `khata saf`, "on tick", `ghureye
dilo`, `pocha`…) and ambiguous slice (gate must ask).

## What was implemented

- `store_direction/augment.py`: balanced role-ordered direction rows
  (60% frames + 40% contrastive minimal pairs sharing item/customer/
  amount, only the direction clause flips), original-generator replay,
  shuffled-parts control, round-3 keyword-free due/payment frames.
- `train_store_v6.py` (round 1), `train_store_v6b.py` (round 2,
  retention-aware), `train_store_v6c.py` (round 3): anchored Adam
  fine-tune of both heads from dequantised v5, int8 re-quantized,
  evaluated in quantized form. Winner round 2: ordered + shuffled +
  replay (72k rows), alpha 1.2.
- `tests/test_store_direction.py`: template disjointness (aug vs
  held-out/unseen/dev/final-test), unseen-token absence, label/category
  consistency, ambiguous-gate asks, v6 held-out floor (≥69%, measured
  75.9%) and dilam/pelam minimal-pair flips. 7/7 pass.

## Experiments, including failures (dev / held-out / unseen)

| # | Experiment | Result | Verdict |
|---|---|---|---|
| E0 | alpha sweep v5 (0.8–3.2) | dev best 2.4 (73.0), held best 0.8 (59.4) | family trade-off; no free alpha |
| E5 | keyword rule override on v5 | 66.7 / 49.4 / 61.1 | **failed**: worse than model everywhere; `baki`/`ferot` fire in wrong roles |
| E7 | decode: intent-first; deterministic-cat neutralised | held 53.1 / 53.8 vs joint 56.1–59.4 | **failed**: category evidence helps more than it taxes |
| E1 | direction-only fine-tune, no replay | 76.7 / 63.9 / 67.4 | forgetting risk; not selected |
| E2 | shuffled-parts + replay (control) | 77.0 / 65.6 / 66.7, final test 96.5 | beat ordered-only on held-out — role-order hypothesis **not supported** at this scale; clause shuffle acts as regulariser. Rejected after final-test drop |
| E3 | ordered direction + replay | 77.6 / 62.9 / 68.8 | best dev, weaker held-out |
| E4 | same from v3 base | 69.9 / 58.8 / 56.9 | v3 base too weak on direction; rejected |
| F1/F5 | gentle lr + strong anchor | 77.9/60.2, 77.5/60.1 | dev up, held-out down |
| F3 | double data (48k+48k) | 76.8 / 62.4 / 66.7 | more of same ≠ generalisation |
| F4 | replay-heavy | 76.7 / 63.7 / 67.4 | mid |
| F2+F6 | ordered+shuffled+replay, alpha 1.2 | **76.6 / 69.2 / 66.0, final 97.6** | **selected v6** |
| R3 | + keyword-free due/payment frames | **78.3 / 75.9 / 68.8, final 98.0** | **selected v6**; due 13→44% held-out but return 70→47% (return_vs_adjustment 56→33%) — gains rotate errors, not eliminate them |

## Remaining frontier (honest)

- Due creation without a due keyword improved to 44% held-out intent
  accuracy but remains weak; on dev, payment_received→due (361) is again
  the largest single error. Each round rotates the confusion triangle
  rather than resolving it. This needs either
  much broader event-structure training data (real consented phrasing) or
  a feature/model change that represents negation/future/roles — more
  templates of the same kind plateau (F3).
- Unseen synonyms barely improved (66.7→68.8%): augmentation taught
  constructions, not vocabulary. `udhar/khata saf` due/payment remains
  23% on that axis.
- Return vs adjustment regressed to 33% held-out in round 3; supplier-return vs
  customer-return should probably be split in the taxonomy (or carry a
  direction slot) before more training.
- Do not auto-record store entries at these numbers: dev 78.3% and
  direction held-out 75.9% mean the confirmation card/gate stays
  mandatory, especially for due/payment/return.
