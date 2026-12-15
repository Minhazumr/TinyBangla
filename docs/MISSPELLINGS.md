# Banglish+Bangla misspellings expansion (candidate)

> Superseded 2026-12-15: merged into shipped lexicon/typo table; see docs/LEXICON-TYPO-PHASE.md. Numbers below are the candidate measurement.

Owner order 2026-12-15: add as many common misspelled Banglish/Bangla as feasible. Generated single-edit variants (phonetic/matra/conjunct/vowel-drop/doubling/skeleton) of every lexicon + BASE-teacher variant, ambiguity- and collision-filtered, cap 120/entry, swap/deletion len>=5. Artifacts: `lexicon/misspellings.json` (category entries), `spelling/misspell_map.json` (variant->canonical common transaction words, for normalisation/augmentation). NOT merged into shipped lexicon/normalisation pending Gemini/critic review. Selective override conf<0.85 unchanged. Coverage probe = generated forms (coverage proof, not blind); held-out probe = double-edit transforms excluded from expansion.

```json
{
 "entries_expanded": 313,
 "variants_total": 15218,
 "variants_generated": 14045,
 "ambiguous_dropped": 69,
 "common_map_size": 4136,
 "common_map_ambiguous_dropped": 47,
 "size_bytes": {
  "lexicon/misspellings.json": 289245,
  "spelling/misspell_map.json": 86604
 },
 "dev_personal": {
  "existing": {
   "n": 3600,
   "model": 3302,
   "hybrid": 3318,
   "overrides": 33,
   "fix": 33,
   "break_": 0,
   "model_acc": 0.9172,
   "hybrid_acc": 0.9217
  },
  "plus_base": {
   "n": 3600,
   "model": 3302,
   "hybrid": 3318,
   "overrides": 34,
   "fix": 34,
   "break_": 0,
   "model_acc": 0.9172,
   "hybrid_acc": 0.9217
  },
  "expanded": {
   "n": 3600,
   "model": 3302,
   "hybrid": 3318,
   "overrides": 34,
   "fix": 34,
   "break_": 0,
   "model_acc": 0.9172,
   "hybrid_acc": 0.9217
  }
 },
 "noisy_dev_bl_bn": {
  "light": {
   "plus_base": {
    "n": 2400,
    "model": 2186,
    "hybrid": 2194,
    "overrides": 23,
    "fix": 19,
    "break_": 4,
    "model_acc": 0.9108,
    "hybrid_acc": 0.9142
   },
   "expanded": {
    "n": 2400,
    "model": 2186,
    "hybrid": 2197,
    "overrides": 23,
    "fix": 21,
    "break_": 2,
    "model_acc": 0.9108,
    "hybrid_acc": 0.9154
   }
  },
  "medium": {
   "plus_base": {
    "n": 2400,
    "model": 2164,
    "hybrid": 2172,
    "overrides": 17,
    "fix": 15,
    "break_": 2,
    "model_acc": 0.9017,
    "hybrid_acc": 0.905
   },
   "expanded": {
    "n": 2400,
    "model": 2164,
    "hybrid": 2174,
    "overrides": 23,
    "fix": 19,
    "break_": 3,
    "model_acc": 0.9017,
    "hybrid_acc": 0.9058
   }
  },
  "heavy": {
   "plus_base": {
    "n": 2400,
    "model": 2112,
    "hybrid": 2118,
    "overrides": 11,
    "fix": 11,
    "break_": 0,
    "model_acc": 0.88,
    "hybrid_acc": 0.8825
   },
   "expanded": {
    "n": 2400,
    "model": 2112,
    "hybrid": 2121,
    "overrides": 23,
    "fix": 18,
    "break_": 2,
    "model_acc": 0.88,
    "hybrid_acc": 0.8838
   }
  }
 },
 "coverage_probe": {
  "n": 6514,
  "plus_base": {
   "n": 6514,
   "model": 3799,
   "hybrid": 4088,
   "overrides": 292,
   "fix": 292,
   "break_": 0,
   "model_acc": 0.5832,
   "hybrid_acc": 0.6276
  },
  "expanded": {
   "n": 6514,
   "model": 3799,
   "hybrid": 6049,
   "overrides": 2278,
   "fix": 2278,
   "break_": 0,
   "model_acc": 0.5832,
   "hybrid_acc": 0.9286
  }
 },
 "heldout_probe": {
  "n": 922,
  "plus_base": {
   "n": 922,
   "model": 445,
   "hybrid": 445,
   "overrides": 0,
   "fix": 0,
   "break_": 0,
   "model_acc": 0.4826,
   "hybrid_acc": 0.4826
  },
  "expanded": {
   "n": 922,
   "model": 445,
   "hybrid": 445,
   "overrides": 0,
   "fix": 0,
   "break_": 0,
   "model_acc": 0.4826,
   "hybrid_acc": 0.4826
  }
 }
}
```
