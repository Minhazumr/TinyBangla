# Phase 1 lexicon merge — candidate (2026-12-15, NOT shipped)

Merged candidate: `lexicon/lexicon_phase1_candidate.json`, built by
`experiments/phase1_lexicon_merge.py` (reproduce:
`python3 experiments/phase1_lexicon_merge.py`, prints all numbers below as
JSON). Shipped `lexicon/lexicon.json` untouched (sha256
`b5ac90d66945403ca63a6ca7e7ba0bc9824b6c321c108eecfa5f5632d92252ce` before and
after); nothing pushed or released. Candidate sha256
`12fd5e90304b3733d7e2e4c0ecd4686ddbefd3d2ddbe3271e4998e8ac4042d12`.

## Merge method

Sources in priority order: shipped `lexicon.json` (177 entries, 39,204 B) →
BASE teacher `base_teacher_lexicon.json` (148 entries, 35,627 B) → generated
`misspellings.json` (313 entries, 289,245 B; variants attached to the
shipped/BASE entry they were generated from, 0 orphans).

- Entry identity = (normalized canonical, category_current,
  category_proposed, subcategory); duplicate-key entries merged (BASE
  `cinema` ×2 → 1).
- Variant claims resolved in priority order (shipped first, repo policy
  "existing wins"): a normalized variant already claimed by an earlier entry
  is dropped from later entries. Shipped variants are never displaced —
  verified 0 shipped forms missing from the candidate, and 0 BASE forms
  missing as normalized forms (the 5 cross-category BASE claims below survive
  under their shipped category).
- Entries left with zero variants dropped; shipped ambiguous entries
  (8, `category_current: null`, abstain) kept as-is.
- Output schema matches shipped `lexicon.json` (per-entry `source` /
  `generated_variants` dropped), minified JSON.

Result: **288 entries** (177 shipped + 111 BASE-origin), **14,403 unique
normalized variants** (1,082 original + 13,321 generated misspellings), from
16,413 variant claims. Dropped: 1,104 within-entry duplicates (misspellings
file repeats originals), 901 same-category duplicate claims, 5 cross-category
ambiguous claims (`doi`, `pauruti`, `পাউরুটি`, `mineral water`,
`মিনারেল ওয়াটার` — shipped dining kept, BASE groceries claim dropped), and
36 BASE entries emptied by dedupe (e.g. `chal`, `dim`, `cake`, `uber` twins
of shipped entries; `doi`/`pauruti`/`mineral water`/`cha`/`gas bill` etc.).
Matcher loads candidate directly: 14,403 exact forms, 13,721 squashed forms,
max 3 words.

## Size gate — PASS

| File | Raw B | gzip-9 B | zlib-9 B | deflate-9 raw B |
|---|---:|---:|---:|---:|
| shipped `lexicon.json` | 39,204 | 7,781 | 7,769 | 7,763 |
| BASE teacher | 35,627 | 3,023 | 3,011 | 3,005 |
| misspellings | 289,245 | 45,611 | 45,599 | 45,593 |
| **candidate** | **264,251** | **45,321** | **45,309** | **45,303** |

Candidate is smaller than `misspellings.json` alone despite containing all
three sources (dedupe + schema trim). Delta vs shipped lexicon: +225,047 B
raw, +37,540 B gzip-9. Against the manifest total 730,781 B
(`python3 size_manifest.py`, headroom 4,269,219 B): candidate replacing
shipped lexicon → **955,828 B total, headroom 4,044,172 B under 5,000,000**;
even added alongside → 995,032 B. `spelling/misspell_map.json` (86,604 B) is
not part of this candidate.

## Evaluation

Personal v5 model (`experiments/base_teacher.Model`), selective lexicon
override only when model confidence < 0.85, model intent unchanged,
`hybrid_category` current schema (ambiguous hit abstains). Identical
evaluator for both arms. Note: model/normalisation changed after the
BASE-TEACHER/MISSPELLINGS docs were written, so shipped-arm numbers differ
slightly from those docs (e.g. novel probe shipped 41.27% here vs 41.8%
there); candidate retains their headline gains (85.19%, 92.85%).

### Dev gate — PASS (no regression, exact tie)

| Slice | n | Model | Shipped hybrid | Candidate hybrid | Δ |
|---|---:|---:|---:|---:|---:|
| personal dev (main) | 3,600 | 3,302 (91.72%) | 3,318 (92.17%) | 3,318 (92.17%) | 0 |
| noisy bl/bn light | 2,400 | 2,185 (91.04%) | 2,198 (91.58%) | 2,196 (91.50%) | −2 |
| noisy bl/bn medium | 2,400 | 2,158 (89.92%) | 2,172 (90.50%) | 2,172 (90.50%) | 0 |
| noisy bl/bn heavy | 2,400 | 2,098 (87.42%) | 2,104 (87.67%) | 2,106 (87.75%) | +2 |
| seen lexicon | 511 | 331 (64.77%) | 454 (88.85%) | 454 (88.85%) | 0 |
| unseen brand | 96 | 46 (47.92%) | 52 (54.17%) | 52 (54.17%) | 0 |
| unseen brand, cue | 48 | 36 (75.00%) | 42 (87.50%) | 42 (87.50%) | 0 |
| unseen brand, bare | 48 | 10 (20.83%) | 10 (20.83%) | 10 (20.83%) | 0 |
| variant robustness | 392 | 273 (69.64%) | 354 (90.31%) | 377 (96.17%) | +23 |
| variant nospace | 148 | 106 (71.62%) | 144 (97.30%) | 144 (97.30%) | 0 |
| variant hyphen/upper | 148 | 99 (66.89%) | 142 (95.95%) | 142 (95.95%) | 0 |
| variant vowel-drop | 96 | 68 (70.83%) | 68 (70.83%) | 91 (94.79%) | +23 |
| novel-vocab probe (BASE) | 189 | 76 (40.21%) | 78 (41.27%) | 161 (85.19%) | +83 |
| coverage probe (generated forms) | 6,514 | 3,805 (58.41%) | 4,018 (61.68%) | 6,048 (92.85%) | +2,030 |

Overrides (fix/break): dev shipped 33 (33/0), candidate 34 (34/0) — same as
shipped+BASE arm (3,318). Noisy candidate breaks: light 2, medium 2, heavy 3
(shipped 0 in all three; candidate fixes 19/21/23 vs shipped 19/17/15).
Variant vowel-drop lexicon hits 0/96 → 96/96, all correct category; novel
probe hits 20/189 → 189/189 correct; coverage hits 862/6,514 → 6,514/6,514
correct (shipped+BASE coverage hybrid 4,096, 62.88%). Unseen-brand and seen
slices identical between arms — candidate adds no false hits there.

## Pre-ship risks (for Gemini/critic review, not fixed here)

- **Wrong-category hits suppressed only by the confidence gate.** On clean
  dev the candidate hits 857 rows vs shipped 783, but correct-category hits
  stay 783: all 74 extra hits are wrong-category, every one at model
  confidence ≥ 0.85 with the model already correct, so hybrid accuracy is
  unchanged. Worst: generated `done` (from `dhone`, groceries) matches the
  English word in 50 transfer rows; BASE `rent`→bills (11 rent rows),
  `room`→entertainment (8 rent rows), `কমল`→groceries (4 rows). Any future
  threshold/model change can turn these into breaks. Recommend a
  common-word collision filter for generated variants (English + Banglish
  transaction vocab) before ship.
- **Noisy-light −2** is the same mechanism at lower confidence: breaks are
  BASE `gas`→transport on a gas-bill row and `টিকিট`→entertainment on a
  train-ticket row (medium/heavy add generated `টকিট`, `rom`→room,
  `tickt`, `komol`, original `ticket`). `gas`/`ticket` are genuinely
  cross-category bare forms the shipped lexicon avoided; decide
  keep/context-gate/drop at review — not tuned away here to avoid fitting
  filters to the noisy dev slices.
- Coverage probe is generated forms (coverage proof, not blind); held-out
  double-edit probe in `docs/MISSPELLINGS.md` remains 48.26% both arms.
- Kotlin parity not checked: candidate is Python-matcher-validated only;
  shipping it needs the Kotlin lexicon loader/assets updated and parity
  tests re-run.

## Verdict

Both gates pass: dev no regression (3,318/3,600 both arms, 0 breaks) and
size (955,828 B total if it replaces the shipped lexicon, 4,044,172 B
headroom). Candidate ready for Gemini/critic review; do not ship until the
common-word collision and `gas`/`ticket` ambiguity items above are decided.
