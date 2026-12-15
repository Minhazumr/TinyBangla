# Phase lexicon+typo merge (2026-12-15)

BASE teacher + misspellings candidate merged into shipped `lexicon/lexicon.json`; BD entity/brand expansion in `lexicon/lexicon_data.py`; typo table shipped as `spelling/misspell_map.json` (counted in size manifest, Python-wired, Kotlin host-injectable). Rebuild/eval: `python3 lexicon/build_shipped.py [--write]`. Selective override conf<0.85; ambiguous conglomerates abstain. Dev/noisy/probe sets are synthetic/self-authored, not blind.

```json
{
 "info": {
  "authored": 289,
  "base_teacher": 148,
  "base_generic_made_ambiguous": 5,
  "new_brand_generated_variants": 3564,
  "entries_shipped": 437,
  "variants_shipped": 17795,
  "ambiguous_entries": 23,
  "typo_source_entries": 3302,
  "typo_shipped": 3302
 },
 "eval": {
  "dev_main": {
   "shipped_old": {
    "n": 3600,
    "model": 3302,
    "hybrid": 3318,
    "overrides": 33,
    "fix": 33,
    "break_": 0,
    "model_acc": 0.9172,
    "hybrid_acc": 0.9217
   },
   "merged": {
    "n": 3600,
    "model": 3302,
    "hybrid": 3318,
    "overrides": 34,
    "fix": 34,
    "break_": 0,
    "model_acc": 0.9172,
    "hybrid_acc": 0.9217
   },
   "merged_plus_typo_model_input_rejected": {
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
  "noisy_light": {
   "shipped_old": {
    "n": 2400,
    "model": 2185,
    "hybrid": 2198,
    "overrides": 19,
    "fix": 19,
    "break_": 0,
    "model_acc": 0.9104,
    "hybrid_acc": 0.9158
   },
   "merged": {
    "n": 2400,
    "model": 2185,
    "hybrid": 2198,
    "overrides": 19,
    "fix": 19,
    "break_": 0,
    "model_acc": 0.9104,
    "hybrid_acc": 0.9158
   },
   "merged_plus_typo_model_input_rejected": {
    "n": 2400,
    "model": 2185,
    "hybrid": 2198,
    "overrides": 19,
    "fix": 19,
    "break_": 0,
    "model_acc": 0.9104,
    "hybrid_acc": 0.9158
   }
  },
  "noisy_medium": {
   "shipped_old": {
    "n": 2400,
    "model": 2158,
    "hybrid": 2172,
    "overrides": 17,
    "fix": 17,
    "break_": 0,
    "model_acc": 0.8992,
    "hybrid_acc": 0.905
   },
   "merged": {
    "n": 2400,
    "model": 2158,
    "hybrid": 2174,
    "overrides": 22,
    "fix": 21,
    "break_": 0,
    "model_acc": 0.8992,
    "hybrid_acc": 0.9058
   },
   "merged_plus_typo_model_input_rejected": {
    "n": 2400,
    "model": 2156,
    "hybrid": 2172,
    "overrides": 22,
    "fix": 21,
    "break_": 0,
    "model_acc": 0.8983,
    "hybrid_acc": 0.905
   }
  },
  "noisy_heavy": {
   "shipped_old": {
    "n": 2400,
    "model": 2098,
    "hybrid": 2104,
    "overrides": 15,
    "fix": 15,
    "break_": 0,
    "model_acc": 0.8742,
    "hybrid_acc": 0.8767
   },
   "merged": {
    "n": 2400,
    "model": 2098,
    "hybrid": 2108,
    "overrides": 24,
    "fix": 23,
    "break_": 1,
    "model_acc": 0.8742,
    "hybrid_acc": 0.8783
   },
   "merged_plus_typo_model_input_rejected": {
    "n": 2400,
    "model": 2097,
    "hybrid": 2107,
    "overrides": 24,
    "fix": 23,
    "break_": 1,
    "model_acc": 0.8738,
    "hybrid_acc": 0.8779
   }
  },
  "unseen_brand": {
   "shipped_old": {
    "n": 96,
    "model": 46,
    "hybrid": 52,
    "overrides": 6,
    "fix": 6,
    "break_": 0,
    "model_acc": 0.4792,
    "hybrid_acc": 0.5417
   },
   "merged": {
    "n": 96,
    "model": 46,
    "hybrid": 60,
    "overrides": 17,
    "fix": 15,
    "break_": 1,
    "model_acc": 0.4792,
    "hybrid_acc": 0.625
   },
   "merged_plus_typo_model_input_rejected": {
    "n": 96,
    "model": 46,
    "hybrid": 60,
    "overrides": 17,
    "fix": 15,
    "break_": 1,
    "model_acc": 0.4792,
    "hybrid_acc": 0.625
   }
  },
  "variant_robustness": {
   "shipped_old": {
    "n": 392,
    "model": 273,
    "hybrid": 354,
    "overrides": 81,
    "fix": 81,
    "break_": 0,
    "model_acc": 0.6964,
    "hybrid_acc": 0.9031
   },
   "merged": {
    "n": 392,
    "model": 273,
    "hybrid": 376,
    "overrides": 103,
    "fix": 103,
    "break_": 0,
    "model_acc": 0.6964,
    "hybrid_acc": 0.9592
   },
   "merged_plus_typo_model_input_rejected": {
    "n": 392,
    "model": 273,
    "hybrid": 376,
    "overrides": 103,
    "fix": 103,
    "break_": 0,
    "model_acc": 0.6964,
    "hybrid_acc": 0.9592
   }
  },
  "seen_lexicon": {
   "shipped_old": {
    "n": 511,
    "model": 331,
    "hybrid": 454,
    "overrides": 131,
    "fix": 131,
    "break_": 0,
    "model_acc": 0.6477,
    "hybrid_acc": 0.8885
   },
   "merged": {
    "n": 511,
    "model": 331,
    "hybrid": 454,
    "overrides": 131,
    "fix": 131,
    "break_": 0,
    "model_acc": 0.6477,
    "hybrid_acc": 0.8885
   },
   "merged_plus_typo_model_input_rejected": {
    "n": 511,
    "model": 331,
    "hybrid": 454,
    "overrides": 131,
    "fix": 131,
    "break_": 0,
    "model_acc": 0.6477,
    "hybrid_acc": 0.8885
   }
  },
  "new_brand_probe": {
   "shipped_old": {
    "n": 222,
    "model": 78,
    "hybrid": 84,
    "overrides": 6,
    "fix": 6,
    "break_": 0,
    "model_acc": 0.3514,
    "hybrid_acc": 0.3784
   },
   "merged": {
    "n": 222,
    "model": 78,
    "hybrid": 195,
    "overrides": 117,
    "fix": 117,
    "break_": 0,
    "model_acc": 0.3514,
    "hybrid_acc": 0.8784
   },
   "merged_plus_typo_model_input_rejected": {
    "n": 222,
    "model": 78,
    "hybrid": 195,
    "overrides": 117,
    "fix": 117,
    "break_": 0,
    "model_acc": 0.3514,
    "hybrid_acc": 0.8784
   }
  },
  "typo_explicit_token_recovery": {
   "light": {
    "explicit_only": 0.8954,
    "explicit_plus_typo": 0.9091
   },
   "medium": {
    "explicit_only": 0.7357,
    "explicit_plus_typo": 0.7642
   },
   "heavy": {
    "explicit_only": 0.5264,
    "explicit_plus_typo": 0.5609
   }
  }
 }
}
```
