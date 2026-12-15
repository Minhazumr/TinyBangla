# Complementary architecture experiment — tiny encoder (personal head)

Date: 2026-12-14. Scope: personal mode only, comparison against v2 personal
(89.8% combined, 2.24 MB int8). Nothing outside `exp_transformer/` was modified.

## Environment evidence

- Python 3.12.3, numpy 1.26.4, scipy 1.11.4.
- **Not installed:** torch, tensorflow, jax, sklearn, onnx, onnxruntime
  (checked via import / `importlib.util.find_spec`).
- 4 cores visible but shared/contended during the runs (load average ~3.4,
  parallel training jobs from other work in the same repo). Timings below are
  wall-clock under that contention, not clean-machine numbers.
- Therefore: hand-written numpy encoder with manual backprop + Adam.
  Gradient check (float64, finite differences, all parameter groups):
  worst relative error **3.5e-05**.

## Architecture (final reported model)

- Normalize exactly like `train.py:features` (lowercase, amounts masked to `#`).
- Branch A: hashed char 3–6 gram embedding bag, 16,384 × 64, count/√total pooling.
- Branch B: hashed word embeddings 8,192 × 32 (id 0 = pad), 1D CNN kernels
  1/2/3 with 48/64/64 filters, ReLU, max-over-time pooling.
- Concat (240) → MLP hidden 192 (ReLU, dropout 0.15) → intent head (4) +
  category head (17), trained jointly (sum of cross-entropies,
  label smoothing 0.02, weight decay 1e-4 on dense matrices only).
- Decoding: joint log-softmax + the same intent↔category compatibility mask
  as v2.
- Adam, lr 3e-3 cosine to 10%, batch 512, 5 epochs, seed 0.

Size: **1,372,997 parameters; 1,475,732 bytes (1.48 MB) int8** including
per-row float32 scales and float32 biases (compressed `model_int8.npz`:
1,415,520 bytes). Under the 2.5 MB budget and smaller than v2's 2.24 MB.

## Data protocol (no test tuning)

- Final train = exact v2 recipe: `augment(P.gen(3600, expand(P.TRAIN_T,
  EXTRA_P), 42), 7)` → 58,719 rows (train templates only).
- Test = unchanged held-out `P.gen(600, P.TEST_T, 777)` → 7,200 rows,
  evaluated once for the final model.
- Epoch count was chosen from a pilot that held out every 4th *train-pool*
  template family as validation (3,600 rows, unseen phrasing, test templates
  untouched). Pilot config was larger (word dim 48, filters 64/96/96,
  hidden 256, batch 256): validation combined peaked at epoch 3
  (**88.4%**), epoch 4 87.8%, then degraded to ~83.8% by epoch 16
  (overfitting to train phrasings). Hence a short 5-epoch cosine schedule
  for the final run.
- The pilot also exposed the CPU cost: ~160 s/epoch for the larger config
  (conv GEMMs dominated; effective ~2 GFLOPS under contention), 2,645 s wall
  for 16 pilot epochs — that pilot exceeded the ~10 min time-box. Profiling
  led to slimming the final model (word dim 48→32, filters 64/96/96→48/64/64,
  hidden 256→192, batch 512), cutting conv compute ~2.2×.

## Results (held-out test, 7,200 rows)

| Model | Intent | Category | Combined | EN | বাংলা | Banglish | int8 size |
|---|---|---|---|---|---|---|---|
| v2 linear (hashed n-gram LR) | 90.0% | 89.8% | **89.8%** | 97.5% | 82.7% | 89.1% | 2.24 MB |
| This encoder (float) | 96.9% | 96.8% | **96.8%** | 100.0% | 91.1% | 99.3% | — |
| This encoder (int8, per-row) | 96.9% | 96.8% | **96.8%** | 100.0% | 91.1% | 99.3% | **1.48 MB** |

Exact: combined 0.96792 vs v2 0.89792 (**+7.0 points**); intent 0.96861 vs
0.90042. Int8 quantization changed no predictions at this precision
(identical accuracy in every slice). Errors: 231/7,200, of which বাংলা 213,
Banglish 17, EN 1. Example errors: `নগদ একাউন্ট এ কত টাকা আছে`
(query/balance_query → transfer), `dim er jonno 25000 taka laglo`
(expense/groceries → transfer).

Confidence ranking (joint softmax, same method as v2; ranking analysis on
test, not a tuned-threshold claim): coverage at ≥99% precision **97.8%**
(v2: 33.3%); at ≥98%: 98.8% (v2: 42.4%); at ≥95%: 100% (v2: 75.9%).

Training time (final): **369 s** for 5 epochs (~70–79 s/epoch) +
13 s featurization, under shared-CPU contention. Independent reload check
(`verify.py`, rebuilds solely from `model_int8.npz`) reproduces 96.79%
combined exactly; full 7,200-row inference + featurization took ~5 s on
this VM (not a phone benchmark).

## Interpretation and caveats

- On this synthetic, template-family held-out split, architecture *was* a
  major bottleneck: a nonlinear embedding-bag + word-CNN encoder beats the
  hashed linear model by 7 points at 2/3 the size. The embedding bottleneck
  + joint multi-task training appears to generalize across phrasings far
  better than sparse linear weights.
- Still synthetic data only; **not a real-world accuracy claim**. Single
  seed, single split. Store head not tested with this architecture.
- বাংলা remains the weak slice (91.1%); most remaining errors are Bangla
  query/transfer confusions. More Bangla phrasing diversity is still needed.
- Inference is more code than the linear model (embedding lookups, small
  convs, MLP) but still pure arithmetic suitable for a Kotlin port with no
  ML runtime; on-device latency/memory not measured.
- Hash collisions (16k char / 8k word buckets) are part of the design and
  evidently not harmful here.

## Files

- `train_exp.py` — model, featurization, gradcheck, pilot, final training.
- `verify.py` — independent reload + test evaluation + coverage analysis.
- `model_int8.npz` — quantized weights (per-row scales).
- `results.json`, `pilot_history.json`, `confusions.json` — raw outputs.

Reproduce: `python3 train_exp.py gradcheck`,
`python3 train_exp.py final --epochs 5 --seed 0`, `python3 verify.py`
(run from this directory; imports generators from `../train.py` /
`../train_v2.py` read-only).
