# Store MLP held-out evaluation vs linear v7-B: REJECTED

2026-12-15. Synthetic data only; no real-world accuracy claim.
Code: `experiments/train_store_mlp.py`. Raw numbers:
`store_direction/results_mlp.json`. Candidate weights (separate file,
**not shipped, not wired into Kotlin/README, no push/release**):
`experiments/outputs/store_mlp_candidate_int8.npz` (548,230 B).
Shipped store v3 and the v7 candidate file were not overwritten
(mtimes unchanged: v3 2026-12-14 14:16 UTC, v7 2026-12-14 17:18 UTC).

## Verdict

**Reject. The MLP fails all three ship gates** (beat v7-B held-out,
beat v7-B unseen, dev regression ≤ 0.5 pt). It is not a ship candidate.
The earlier prototype's random-split 99.94% was template leakage, as
suspected; on the proper v7 validation sets the MLP is far behind the
linear model. Retention is 100%, so this is a generalisation failure,
not a broken trainer or catastrophic forgetting of train templates.

## Results (combined intent+category, int8-quantized form)

Same dev-main (n=5,292), held-out direction (n=684), unseen synonyms
(n=144) and retention (n=4,200) sets as v7-B. v7-B and shipped v3 were
re-evaluated in the same run, with today's spelling normalisation.

| Model | Dev 5,292 | Held-out 684 | Unseen 144 | Retention 4,200 |
|---|---|---|---|---|
| **MLP int8, alpha 1.5 (selected)** | **72.75%** (3,850) | **78.07%** (534) | **68.75%** (99) | 100% (4,200) |
| v7-B linear, re-evaluated today | 83.37% (4,412) | 86.99% (595) | 69.44% (100) | 100% (4,200) |
| v7-B linear, as recorded 2026-12-14 | 83.60% (4,424) | 87.13% (596) | 69.44% (100) | 100% |
| shipped store v3, re-evaluated | 66.93% (3,542) | 45.61% (312) | 55.56% (80) | 99.81% (4,192) |

MLP − v7-B (re-evaluated): dev **−10.62 pt** (−562 rows),
held-out **−8.92 pt** (−61 rows), unseen **−0.69 pt** (−1 row).
Against the recorded v7-B numbers the gaps are −10.85 / −9.06 / −0.69 pt.
Either baseline, all gates fail; the conclusion does not depend on which
v7-B number is used.

Note on the v7-B discrepancy: re-evaluation today gives 12 fewer dev rows
and 1 fewer held-out row than recorded on 2026-12-14 (unseen identical).
The row sets are the same; preprocessing code (spelling normalisation)
changed after the v7 run. The MLP was trained and evaluated with today's
preprocessing, so the re-evaluated v7-B is the apples-to-apples baseline.

Alpha sweep (same {0.9, 1.2, 1.5} and same selection score
mean(dev, held-out, unseen) as v7): alpha 0.9 → 72.32 / 77.05 / 68.06,
selection 72.47%; alpha 1.2 → 72.47 / 77.92 / 68.75, selection 73.05%;
alpha 1.5 → 72.75 / 78.07 / 68.75, selection 73.19% (v7-B selection
80.06% recorded, 79.93% re-evaluated). Alpha is not the problem; no
alpha in the sweep comes close to any gate.

## Method (predeclared single configuration)

- Architecture: sparse embedding-bag MLP. Same v3 feature strings and
  spelling normalisation as the linear heads, hashed mod **8192**
  (linear heads use 122,880), embedding dim **64**, one tanh hidden
  layer 64, intent (7) + category (15) heads, joint decode
  `alpha·log p(intent) + log p(category) + compat` exactly as
  `store_direction/model.py`. This matches the earlier prototype's
  hashed-8192 / hidden-64 shape.
- Training data: the exact v7-B pool — direction 24,000 + shuffled
  24,000 + replay 23,982 + extra 12,000 + balanced 18,000 =
  **101,982 rows**, same generator default seeds as
  `experiments/train_store_v7.py` variant B. No dev/held-out/unseen/
  final-test row trained on. The final synthetic test was **not**
  evaluated in this run (no extra look).
- Asymmetry, disclosed: v7-B is an anchored fine-tune from the v5 linear
  base (itself trained on the larger original store corpus); the MLP was
  trained **from scratch on the v7-B pool only**, as tasked. Part of the
  gap may be missing pretraining data, not architecture alone. This run
  does not separate those two causes.
- Training: Adam, batch 256, 10 epochs, lr 0.008 cosine to 10%,
  feature dropout 0.1, hidden dropout 0.1, decoupled weight decay 1e-4,
  sqrt-inverse class weights for both heads, seed 7. One configuration,
  fixed before training; no hyperparameter was tuned on dev/held-out/
  unseen (alpha selection mirrors v7's disclosed procedure).
- Quantization: per-row symmetric int8 for embedding, hidden and head
  matrices; all reported MLP numbers are the quantized form.
- Memory-bounded: features featurized in 1,000-row chunks and streamed
  to int16-index/float16-value cache files under `/tmp` (33,967,588 nnz,
  ≈343 features/row), read back as memmaps, batches materialised one at
  a time as scipy CSR. Peak RSS **267 MB**, wall time 481 s. No OOM.

## Size

Raw int8 parameters: 529,792 B (embedding 524,288 + hidden 4,096 +
intent head 448 + category head 960). Candidate file as saved
(`savez_compressed`, incl. float32 per-row scales — the embedding alone
carries 8,192 scales = 32,768 B — biases and labels): **548,230 B**.
For scale: v7 candidate file 770,523 B, shipped v3 483,612 B. The MLP
would fit the size budget; size is not why it is rejected.

## Where it fails

Held-out per-intent combined (MLP vs v7-B re-evaluated): due 62.96% vs
60.19% (MLP slightly better), payment_received 92.59% vs 95.37%,
purchase 85.19% vs 97.22%, return 100% vs 100%, sell 83.33% vs 99.07%,
stock_out 48.15% vs 65.74%, store_expense 66.67% vs 100%.
Held-out per-axis: cash_vs_credit 83.33% vs 98.15%, sale_vs_payment
83.33% vs 100%, purchase_vs_stock 77.78% vs 96.30% are the big losses;
dilam_pelam_roles 83.33% vs 80.56% and refund_direction 100% vs 100%
are the only axes at/above v7-B. Languages (held-out): Banglish 75.44%
vs 84.65%, Bangla 81.58% vs 92.98%, English 77.19% vs 83.33%.
Dev top confusions: payment_received→due 400 (v7-B 286),
sell→purchase 198 (41), stock_out→due 119 (84), due→sell 108 (43).
Unseen per-intent: due 58.33% vs 16.67% (MLP much better) but
payment_received 16.67% vs 33.33% and sell 70.83% vs 100% give it back.

Training saturated almost immediately: epoch 1 train intent 99.13% /
category 96.94%, epoch 2 onward 100.00% / 100.00% (loss 0.0005 → ~0).
With ≈343 hashed features per row into 8,192 buckets, the embedding
memorises train templates; the nonlinearity does not compensate for
15× fewer hash buckets than the linear model plus no v5 pretraining.
Unseen synonyms (68.75% vs 69.44%) are the one near-tie — vocabulary
generalisation is not where the MLP loses; construction generalisation
(dev, held-out) is.

## What this does not prove

One predeclared configuration was run. Untested variants that could
change the picture — training on the full original store corpus plus
the v7 pool (matching v7-B's data advantage), early stopping around
epoch 1–2, stronger regularisation, wider hash (e.g. 16,384×32 at the
same int8 size) — remain hypotheses, not evidence. Any such variant
must be selected without tuning on held-out/unseen (e.g. internal
train-pool validation) and must still pass the same three gates against
v7-B before it is a ship candidate. Until then: **linear v7-B stays the
store candidate; shipped v3 stays shipped; this MLP file is an
experiment artifact only.**

## Calibration addendum (same day)

Code: `experiments/eval_store_mlp_calibration.py`; raw numbers:
`store_direction/results_mlp_calibration.json`; tests:
`tests/test_store_mlp.py`. Confidence = softmax(joint/T)[best] over
compatible pairs (the `calibration.py` definition), correctness =
combined intent+category. Legacy T=0.35 plus T fitted on dev-main only
(grid NLL), transferred to held-out/unseen. Feature values here are
float32 (training-run eval used a float16 cache; dev combined differs
by one row, 72.77% vs 72.75% — immaterial).

| Model | Set | ECE@T0.35 | ECE@dev-fit T | Brier@T0.35 | NLL@T0.35 | mean conf (wrong) |
|---|---|---:|---:|---:|---:|---:|
| MLP (fit T=2.2, grid edge) | dev | 0.251 | 0.142 | 0.255 | 4.42 | 0.979 (0.956) |
| MLP | held-out | 0.203 | 0.087 | 0.199 | 2.38 | 0.984 (0.944) |
| MLP | unseen | 0.273 | 0.184 | 0.257 | 4.34 | 0.960 (0.890) |
| v7-B (fit T=0.8) | dev | 0.120 | 0.074 | 0.142 | 0.91 | 0.953 (0.883) |
| v7-B | held-out | 0.079 | 0.080 | 0.095 | 0.46 | 0.945 (0.796) |
| v7-B | unseen | 0.270 | 0.134 | 0.251 | 1.07 | 0.957 (0.894) |

The MLP is not just less accurate, it is far more overconfident: its
dev-fitted temperature hits the grid maximum (2.2, vs v7-B 0.8), and
even then dev/unseen ECE stays roughly double v7-B's. On the ambiguous
set (n=72, gate must ask) MLP forced-choice mean confidence is 0.976
with 87.5% of rows ≥0.9, vs v7-B 0.718 / 48.6% — the MLP would defeat
a confidence gate. Calibration therefore independently confirms the
rejection; no temperature fixes a 9–11 pt accuracy gap, and none
should be shipped from these validation sets.

Size, restated against today's manifest: complete assets 1,157,769 B,
headroom 3,842,231 B (`python3 size_manifest.py`; other assets changed
today). Replacing `store_v3.tmdl2` (216,310 B) with the 548,230 B
candidate npz would still leave ≈3.51 MB headroom before format/Kotlin
overhead. Size was never the blocker. Shipped/v7 hashes verified
unchanged after all runs (v7 sha256 `f7f1703d…`); candidate sha256
`007cfad3…`, in `experiments/outputs/` only. No push, nothing wired
into Kotlin/README.
