# Phase lexicon+typo merge (2026-12-15)

BASE teacher + misspellings candidate merged into shipped `lexicon/lexicon.json`; BD entity/brand expansion in `lexicon/lexicon_data.py`; typo table shipped as `spelling/misspell_map.json` (counted in size manifest, Python-wired, Kotlin host-injectable). Rebuild/eval: `python3 lexicon/build_shipped.py [--write]`. Selective override conf<0.85; ambiguous conglomerates abstain. Dev/noisy/probe sets are synthetic/self-authored, not blind.

```json
{
 "info": {
  "authored": 330,
  "base_teacher": 148,
  "base_generic_made_ambiguous": 5,
  "new_brand_generated_variants": 4086,
  "entries_shipped": 478,
  "variants_shipped": 18468,
  "ambiguous_entries": 23,
  "typo_source_entries": 3302,
  "typo_shipped": 3302
 },
 "eval": {
  "dev_main": {
   "shipped_old": {
    "n": 3600,
    "model": 3302,
    "hybrid": 3335,
    "overrides": 33,
    "fix": 33,
    "break_": 0,
    "model_acc": 0.9172,
    "hybrid_acc": 0.9264
   },
   "merged": {
    "n": 3600,
    "model": 3302,
    "hybrid": 3336,
    "overrides": 34,
    "fix": 34,
    "break_": 0,
    "model_acc": 0.9172,
    "hybrid_acc": 0.9267
   },
   "merged_plus_typo_model_input_rejected": {
    "n": 3600,
    "model": 3302,
    "hybrid": 3336,
    "overrides": 34,
    "fix": 34,
    "break_": 0,
    "model_acc": 0.9172,
    "hybrid_acc": 0.9267
   }
  },
  "noisy_light": {
   "shipped_old": {
    "n": 2400,
    "model": 2185,
    "hybrid": 2204,
    "overrides": 19,
    "fix": 19,
    "break_": 0,
    "model_acc": 0.9104,
    "hybrid_acc": 0.9183
   },
   "merged": {
    "n": 2400,
    "model": 2185,
    "hybrid": 2204,
    "overrides": 19,
    "fix": 19,
    "break_": 0,
    "model_acc": 0.9104,
    "hybrid_acc": 0.9183
   },
   "merged_plus_typo_model_input_rejected": {
    "n": 2400,
    "model": 2185,
    "hybrid": 2204,
    "overrides": 19,
    "fix": 19,
    "break_": 0,
    "model_acc": 0.9104,
    "hybrid_acc": 0.9183
   }
  },
  "noisy_medium": {
   "shipped_old": {
    "n": 2400,
    "model": 2158,
    "hybrid": 2175,
    "overrides": 17,
    "fix": 17,
    "break_": 0,
    "model_acc": 0.8992,
    "hybrid_acc": 0.9062
   },
   "merged": {
    "n": 2400,
    "model": 2158,
    "hybrid": 2179,
    "overrides": 22,
    "fix": 21,
    "break_": 0,
    "model_acc": 0.8992,
    "hybrid_acc": 0.9079
   },
   "merged_plus_typo_model_input_rejected": {
    "n": 2400,
    "model": 2156,
    "hybrid": 2177,
    "overrides": 22,
    "fix": 21,
    "break_": 0,
    "model_acc": 0.8983,
    "hybrid_acc": 0.9071
   }
  },
  "noisy_heavy": {
   "shipped_old": {
    "n": 2400,
    "model": 2098,
    "hybrid": 2113,
    "overrides": 15,
    "fix": 15,
    "break_": 0,
    "model_acc": 0.8742,
    "hybrid_acc": 0.8804
   },
   "merged": {
    "n": 2400,
    "model": 2098,
    "hybrid": 2120,
    "overrides": 24,
    "fix": 23,
    "break_": 1,
    "model_acc": 0.8742,
    "hybrid_acc": 0.8833
   },
   "merged_plus_typo_model_input_rejected": {
    "n": 2400,
    "model": 2097,
    "hybrid": 2119,
    "overrides": 24,
    "fix": 23,
    "break_": 1,
    "model_acc": 0.8738,
    "hybrid_acc": 0.8829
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
    "hybrid": 95,
    "overrides": 49,
    "fix": 49,
    "break_": 0,
    "model_acc": 0.4792,
    "hybrid_acc": 0.9896
   },
   "merged_plus_typo_model_input_rejected": {
    "n": 96,
    "model": 46,
    "hybrid": 95,
    "overrides": 49,
    "fix": 49,
    "break_": 0,
    "model_acc": 0.4792,
    "hybrid_acc": 0.9896
   }
  },
  "variant_robustness": {
   "shipped_old": {
    "n": 392,
    "model": 273,
    "hybrid": 360,
    "overrides": 87,
    "fix": 87,
    "break_": 0,
    "model_acc": 0.6964,
    "hybrid_acc": 0.9184
   },
   "merged": {
    "n": 392,
    "model": 273,
    "hybrid": 386,
    "overrides": 113,
    "fix": 113,
    "break_": 0,
    "model_acc": 0.6964,
    "hybrid_acc": 0.9847
   },
   "merged_plus_typo_model_input_rejected": {
    "n": 392,
    "model": 273,
    "hybrid": 386,
    "overrides": 113,
    "fix": 113,
    "break_": 0,
    "model_acc": 0.6964,
    "hybrid_acc": 0.9847
   }
  },
  "seen_lexicon": {
   "shipped_old": {
    "n": 511,
    "model": 331,
    "hybrid": 477,
    "overrides": 146,
    "fix": 146,
    "break_": 0,
    "model_acc": 0.6477,
    "hybrid_acc": 0.9335
   },
   "merged": {
    "n": 511,
    "model": 331,
    "hybrid": 477,
    "overrides": 146,
    "fix": 146,
    "break_": 0,
    "model_acc": 0.6477,
    "hybrid_acc": 0.9335
   },
   "merged_plus_typo_model_input_rejected": {
    "n": 511,
    "model": 331,
    "hybrid": 477,
    "overrides": 146,
    "fix": 146,
    "break_": 0,
    "model_acc": 0.6477,
    "hybrid_acc": 0.9335
   }
  },
  "new_brand_probe": {
   "shipped_old": {
    "n": 274,
    "model": 82,
    "hybrid": 89,
    "overrides": 7,
    "fix": 7,
    "break_": 0,
    "model_acc": 0.2993,
    "hybrid_acc": 0.3248
   },
   "merged": {
    "n": 274,
    "model": 82,
    "hybrid": 265,
    "overrides": 183,
    "fix": 183,
    "break_": 0,
    "model_acc": 0.2993,
    "hybrid_acc": 0.9672
   },
   "merged_plus_typo_model_input_rejected": {
    "n": 274,
    "model": 82,
    "hybrid": 265,
    "overrides": 183,
    "fix": 183,
    "break_": 0,
    "model_acc": 0.2993,
    "hybrid_acc": 0.9672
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
