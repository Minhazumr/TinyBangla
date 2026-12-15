# Store head huge synthetic scaling: peak at ~600k, 1.2M regresses

2026-12-15. Synthetic data only; no real-world accuracy claim.
Code: `experiments/train_huge_store.py`. Raw numbers:
`experiments/outputs/huge_store_results.json` (checkpointed per stage).
Candidates (separate files, **not shipped, not wired into Kotlin/README,
no push**): `experiments/outputs/huge_store_{150k,300k,600k,1200k}_int8.npz`.
Shipped store v3, v5 base, v7-B and v8 files and `kotlin/assets` were not
overwritten (sha256 checked before/after in-script, unchanged; v3
`a1ec2f2a…`, v7 `f7f1703d…`, store_v3.tmdl2 `ac06e9a1…`).

## Verdict

**Scaling the same recipe past ~600k rows does not help; 1.2M is worse
than 600k on every validation set. The plateau/peak is at 600k.**
The 600k stage passes all four validation gates vs v7-B re-evaluated
today, but its single final-test look (98.78%) is **below** v7-B's
recorded 99.05%, so it is **not a ship candidate on this evidence** —
validation gain, transaction-family regression. Linear v7-B stays the
store candidate; shipped v3 stays shipped.

## Protocol (predeclared in the script docstring before training)

- Base + recipe = v7-B exactly: anchored Adam fine-tune from v5,
  epochs 6, lr 0.02, anchor 1e-4, batch 512, seed 7, int8-quantized
  evaluation. Alpha swept {0.9, 1.2, 1.5}, selection =
  mean(dev-main 5,292, held-out 684, unseen 144) combined, as v7.
  All three are validation, not blind (see STORE-V7.md disclosure).
  Best alpha was the sweep edge 1.5 at every stage, monotonic in alpha;
  wider alpha was not explored (predeclared sweep; v8's alpha-2.1
  precedent was itself rejected).
- Nested cumulative stages ~150k/300k/600k/1.2M rows, each retrained
  from v5 (examples-seen per head = 6·N). Per 37,500-row round, new
  seeds throughout: direction 7,500 + shuffled 3,750 + replay ~7,497 +
  extra 3,000 + balanced_v7 6,000 + compositional_store 6,000 +
  spelling-noised direction copies 3,750 (light/medium/heavy cycle).
  No dev/held-out/unseen/final-test template or unseen-synonym token
  trained on. Note the mix differs from the v7-B pool (compositional +
  spelling added, proportions shifted), so 150k-vs-v7-B mixes a recipe
  effect with scale; the 150k→1.2M curve itself is pure scale.
- Memory-bounded exact dedup: rows identical after spell-normalisation,
  lowercasing and digit-masking (+ intent/category) have identical
  hashed features, so features were built once per unique row and
  batches indexed the unique CSR by per-row unique-id, preserving
  duplicate multiplicity and exact batch order. Fast featurizer (same
  feature strings, md5 cached per distinct string) asserted exact
  (ids+vals) vs `P.features` on 595 sampled uniques across stages;
  dedup trainer verified to produce identical int8 Q to the original
  `finetune` on a 12k pool. Peak RSS 2,383 MB; no OOM.
- Gates vs v7-B re-evaluated in-run (today's preprocessing):
  held-out >, unseen >, dev regression ≤0.5 pt, retention ≥99%.
- Final synthetic test (9,450): predeclared rule was one look, best
  passing stage only, iff some stage passed all gates. 150k and 600k
  passed; the look was taken once for 600k after selection.
  **Look count: 1 this run, 6th overall** (5 through v8; MLP took none).
  Nothing was re-selected or re-tuned on it.
- Interrupt disclosure: the first run was killed during 1.2M training
  (VM restart) after the 600k checkpoint; the resume regenerated the
  identical nested pool from the same seeds and trained only 1.2M.
  Stage numbers for 150k–600k are from the first run.

## Plateau curve (combined intent+category, alpha 1.5 = best at each stage)

| Stage | Rows | Unique rows | Dev 5,292 | Held-out 684 | Unseen 144 | Retention 4,200 | Selection |
|---|---:|---:|---:|---:|---:|---:|---:|
| v7-B recorded 2026-12-14 | 101,982 pool | — | 83.60% | 87.13% | 69.44% | 100% | 80.06% |
| v7-B re-evaluated today | — | — | 83.37% | 86.99% | 69.44% | 100% | 79.93% |
| huge 150k | 149,988 | 71,174 (47.5%) | 83.39% | 87.43% | 70.14% | 100% | 80.32% |
| huge 300k | 299,976 | 112,916 (37.6%) | 83.16% | 85.82% | 68.75% | 100% | 79.24% |
| **huge 600k (peak)** | **599,952** | **179,324 (29.9%)** | **83.92%** | **87.57%** | **71.53%** | **100%** | **81.01%** |
| huge 1.2M | 1,199,904 | 294,661 (24.6%) | 82.96% | 87.13% | 68.75% | 100% | 79.61% |

Gates vs re-evaluated v7-B: 150k pass all; 300k fail held-out+unseen;
600k pass all; 1.2M fail unseen. 600k − v7-B re-evaluated:
dev +0.55 pt (+29 rows), held-out +0.58 pt (+4 rows), unseen +2.08 pt
(+3 rows of 144). Against recorded v7-B: +0.32 / +0.44 / +2.08 pt.
These are small counts; v7's seed check put selection noise at ~±0.3 pt.

Final test, single post-selection look, 600k only: **98.78%**
(9,335/9,450), vs v7-B recorded 99.05% (9,360/9,450), v6 98.02%,
v5 98.59%, v3 98.72%. Retention saturates at 100% at every stage and
did not predict this −0.27 pt transaction-family regression — same
weak-proxy warning as STORE-V7.md. This is why the 600k file is not
promoted despite passing the validation gates.

The curve is non-monotonic (300k dip, 600k peak, 1.2M fall). With
epochs fixed, more rows = more Adam steps at constant lr 0.02 against
a weak 1e-4 anchor, so scale and optimisation length are confounded by
design (that is the v7-B recipe being scaled). Unique-row fraction
collapses (47.5% → 24.6%): most added rows are exact feature
duplicates after amount-masking, and the new uniques come mainly from
compositional/spelling noise, not new constructions. Held-out weak
spots barely move at 600k: due 60.2% (v7-B 60.2%), stock_out 67.6%
(v7-B 65.7% re-evaluated), return 100%, payment 97.2%; top held-out
confusion remains stock_out→return (34 of 684). More of the same
synthetic data does not teach the missing constructions.

## Calibration / ambiguous (OOD gate behaviour)

Confidence = softmax(joint/T) over compatible pairs, T=0.35 legacy,
correctness = combined. ECE-10 / Brier:

| Model | Dev ECE/Brier | Held-out ECE/Brier | Unseen ECE/Brier | Ambiguous mean conf (n=72) |
|---|---|---|---|---|
| v7-B re-evaluated | 0.119 / 0.142 | 0.079 / 0.094 | 0.270 / 0.251 | 0.718 |
| huge 150k | 0.122 / 0.141 | 0.083 / 0.100 | 0.244 / 0.223 | 0.690 |
| huge 300k | 0.116 / 0.138 | 0.080 / 0.104 | 0.265 / 0.242 | 0.699 |
| huge 600k | 0.115 / 0.139 | 0.072 / 0.100 | 0.237 / 0.227 | 0.711 |
| huge 1.2M | 0.119 / 0.139 | 0.087 / 0.109 | 0.266 / 0.238 | 0.694 |

Calibration is essentially unchanged from v7-B at every scale (dev-fit
temperature 0.8 at every stage, as v7-B; full NLL/dev-fit numbers in the
results JSON). Ambiguous-set forced-choice confidence stays ~0.69–0.71
with 48.6% of rows ≥0.9 at every stage — scaling neither fixes nor
worsens gate behaviour. Confirmation gate stays mandatory.

## Size

Same dim/format as v7-B. Candidate npz: 775,325 B (150k), 776,668 B
(300k), 778,316 B (600k, sha256 `e7587486…`), 778,201 B (1.2M).
TMDL-v2 estimate (sparse-deflate streams via `tools/tmdl_v2.py`,
method validated byte-identical on shipped store_v3: 216,310 B):
545,830 / 546,511 / **548,930** / 547,731 B. Replacing
`store_v3.tmdl2` (216,310 B) in today's complete-assets manifest
(1,156,923 B) gives ≈1,489,543 B for the 600k head — far under the
5 MB budget. Size is not a blocker at any scale; accuracy is.

## What this does not prove / next lever

One recipe, one finetune seed, alpha capped at 1.5, epochs fixed at 6.
Untested variants that could change the picture — fewer epochs or
lr decay at large N (decoupling data scale from step count), stronger
anchor, wider alpha swept before any final look, new constructions for
due/stock_out instead of more duplicates — remain hypotheses. Any
variant must be selected on validation only, pass the same gates, and
survive a final-test look without the transaction-family regression
seen here before it is a ship candidate. Until then: **do not scale
this pool further; 600k is the peak of this recipe and still does not
beat v7-B where it counts.**
