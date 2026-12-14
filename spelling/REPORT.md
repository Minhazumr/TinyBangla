# Spelling noise — evaluation slices + normalization prototype (2026-12-14)

Owner issue: users misspell Banglish and Bangla heavily. Question: how much do
the existing v2 models degrade, and does phonetic normalization before the
model (no retraining) recover it?

## Setup

- Held-out test rows regenerated exactly as `train_v2.py`: personal
  `gen(600, TEST_T, 777)` = 7,200 rows (2,400/lang), store
  `gen_store(450, TEST_T, 999)` + v2 relabel = 9,450 rows (3,150/lang).
  Clean combined accuracy reproduced `results_v2.json` exactly
  (personal 89.79%, store 88.53%) — sanity gate asserted in code.
- Deterministic noise (`noise.py`, RNG seeded by mode/level/index/text),
  applied per word (≥3 chars): light p=0.15, medium p=0.35 (+20% second op),
  heavy p=0.60 (+40% second op); mixed-script sentence conversion
  p=0.05/0.15/0.35. Digits and `[MODE=STORE]` never corrupted (amounts are
  rule-extracted, mode is explicit context).
  - Banglish: phonetic variants (bazar/bajar, khoroch/khoroc, taka/tk,
    bikri/bkri, pathalam/pathalm, balance/balence, koto/kto, …), vowel drops,
    doubled letters, adjacent swaps, h-drops, z/j·ph/f·sh/s·ch/c·kh/k subs.
  - Bangla: ি/ী, ু/ূ, ে/ৈ, ো/ৌ, ঁ/ং (swap + drop), য়/য, শ/স/ষ, ন/ণ, ট/ত,
    ড/দ, ড়/র, matra drop, conjunct break (বিক্রি→বিকরি, স্টক→সটক), nukta drop.
  - Mixed script: known words converted Bangla↔Banglish inside one sentence
    (heavy: 36–47% of bn/bl rows end up mixed-script).
  - EN: same generic Latin ops (typos), for completeness.
  - Note: "clean" rows already contain `train.py noise()` light variants.
- Slices saved in `slices.jsonl.gz` (16,650 rows × 3 levels, with clean text).
- Normalization (`normalize.py`, no retraining): map variants to the exact
  TRAINING form; words already in train vocabulary untouched; unknown words
  corrected only on a UNIQUE match via (1) explicit variant/abbreviation dict,
  (2) phonetic fold key (Banglish digraphs/doubling; Bangla ি/ী·ঁ/ং·য়/য·
  শ/স/ষ·ন/ণ·conjunct/matras), (3) consonant skeleton (bkri→bikri), (4)
  edit-distance-1; plus minority-script words folded to majority script.
  Vocabulary (423 Latin + 261 Bangla words) built only from train-side
  lexicons/templates — never test templates.

## Results — combined (intent+category) accuracy %

### Personal (n=7,200)

| Level | Rows changed | Raw | EN | বাংলা | Banglish | Normalized | EN | বাংলা | Banglish | Δ norm−raw (pt) |
|---|---|---|---|---|---|---|---|---|---|---|
| clean | 0.0% | 89.8 | 97.5 | 82.7 | 89.1 | 89.6 | 97.5 | 82.4 | 89.0 | −0.15 |
| light | 47.9% | 89.5 | 96.6 | 83.9 | 88.0 | 89.6 | 97.4 | 82.5 | 88.9 | +0.12 |
| medium | 81.6% | 88.0 | 94.0 | 83.1 | 86.8 | 89.4 | 96.8 | 82.9 | 88.5 | +1.42 |
| heavy | 96.2% | 84.6 | 90.2 | 80.4 | 83.2 | 88.6 | 95.2 | 83.5 | 87.0 | **+4.00** |

Intent/category overall, raw→normalized: clean 90.0/89.8→89.9/89.6;
light 90.9/89.5→90.0/89.6; medium 91.3/88.0→90.3/89.4;
heavy 90.9/84.6→90.6/88.6.

### Store (n=9,450)

| Level | Rows changed | Raw | EN | বাংলা | Banglish | Normalized | EN | বাংলা | Banglish | Δ norm−raw (pt) |
|---|---|---|---|---|---|---|---|---|---|---|
| clean | 0.0% | 88.5 | 85.9 | 88.5 | 91.2 | 88.6 | 86.0 | 88.5 | 91.4 | +0.10 |
| light | 56.8% | 86.9 | 83.9 | 87.5 | 89.3 | 88.0 | 85.6 | 87.4 | 91.1 | +1.15 |
| medium | 87.7% | 83.6 | 80.2 | 83.8 | 86.9 | 86.8 | 84.9 | 85.7 | 89.9 | +3.19 |
| heavy | 98.5% | 76.8 | 72.1 | 77.1 | 81.1 | 84.2 | 82.3 | 83.4 | 87.1 | **+7.47** |

Intent/category overall, raw→normalized: clean 88.5/94.6→88.6/94.7;
light 87.2/93.4→88.1/94.4; medium 84.9/91.4→87.2/93.8;
heavy 80.1/86.3→85.4/92.0.

Full numbers: `results.json`. Runtime: `evaluate.py` 2m20s.

## Reading

- Raw degradation clean→heavy: personal −5.2pt (89.8→84.6), store −11.8pt
  (88.5→76.8). Store is far more spelling-fragile. Even light noise costs
  store −1.6pt. Banglish is the most robust language in store (heavy raw
  81.1% vs EN 72.1 / বাংলা 77.1); personal বাংলা is weakest throughout.
- **Normalization without retraining recovers most of it**: heavy +4.00pt
  personal (77% of the drop), +7.47pt store (64% of the drop); medium
  +1.42/+3.19; light +0.12/+1.15. Normalized heavy is still below clean raw
  (personal 88.6 vs 89.8; store 84.2 vs 88.5) — normalization is not a full fix.
- Clean-input cost is near zero: personal −0.15pt (normalizer rewrites 27.2%
  of clean rows, mostly tk→taka-type expansions and occasional
  edit-distance miscorrection of unseen clean words, e.g. new→nei), store
  +0.10pt. Personal বাংলা is the one slice normalization hurts at
  light/medium (83.9→82.5, 83.1→82.9) before helping at heavy (80.4→83.5).
- Artifact warning: personal intent accuracy *rises* with noise
  (90.0 clean → 91.3 medium raw; বাংলা intent 83.0→87.6 heavy) while
  category falls. Ablation with mixed-script conversion disabled gives the
  same pattern (heavy raw combined personal 84.3 / store 76.6, vs 84.6/76.8
  with mixing), so this is the synthetic held-out phrasing interacting with
  char n-grams — not evidence noise helps real users.
- Examples: `bkash e kto taka আছে`→`bkash e koto taka ache`;
  `নগদ একাউন্ত এ কত টকা আছৈ`→`নগদ একাউন্ট এ কত টাকা আছে`;
  `[MODE=STORE] ৫০০০ টাকা দোকনের জন্য বিদ্যুৎ বীল`→`…দোকানের…বিদ্যুৎ বিল`.
  Failures remain where the word is outside train vocab or ambiguous
  (`pyakar`, `dloi`, `bll`, `দোনকের` left unchanged by design — unique-match
  rule refuses to guess).

## Augmentation recipe for retraining (`augment.py`, implemented, not run)

Per training row (labels/digits/mode untouched, train-side seeds only):
keep 1 clean copy; p=0.40 add one noisy copy (level light 0.25 / medium 0.45
/ heavy 0.30); p=0.10 add a second forced-heavy copy. Expected expansion
×1.50 (smoke test on 1,000 rows: ×1.53). Same `noise.py` transforms as the
eval slices, applied to train rows only — no leakage into held-out slices.
Then compare three arms on these exact slices + clean:
(a) v2 raw, (b) v2 + normalization (measured above), (c) retrained
raw+augmented, (d) retrained on normalized text + serve normalized.
Accept only if clean combined does not regress >0.3pt vs v2.

## Recommendation

1. **Ship normalization before the v2 model now** — large heavy/medium gains,
   ~zero clean cost, no retraining, tiny deterministic code. Guard the one
   known harm: consider dropping edit-distance-1 correction (source of
   clean-word miscorrections) — but measure that ablation on a dev split,
   not on these slices.
2. **Retrain with the ×1.5 noise augmentation** next iteration and re-score
   on `slices.jsonl.gz`; store mode needs it most (heavy raw 76.8%).
3. Do not read these as real-world numbers: noise distribution is invented,
   vocabulary is synthetic-lexicon-bound (real item names won't correct),
   and clean test rows already carry light built-in noise. A small consented
   real misspelled sample is the only way to calibrate light/medium/heavy.

## Files (all inside `spelling/`)

- `noise.py` — deterministic noise transforms + variant/mixed-script tables
- `normalize.py` — phonetic normalization prototype (train-vocab only)
- `augment.py` — retraining augmentation recipe (×1.5 expansion)
- `evaluate.py` — slice builder + raw vs normalized evaluation
- `slices.jsonl.gz` — light/medium/heavy slices with clean text + labels
- `results.json` — full metrics per mode/level/language/variant + examples
  + heavy no-mixed-script ablation
