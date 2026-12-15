# Candidate train: BASE teacher + misspellings augmentation

Personal head only, candidate in `experiments/outputs/personal_candidate_base_misspell_int8.npz`; shipped v5/store untouched, no release. v5 recipe/seeds + BASE-teacher rows + sampled misspelling-variant rows (cap 24/entry) + misspell-map substitution copies, then standard spelling augment + Bangla upweight. Hybrid = selective override conf<0.85, expanded misspellings lexicon, both models. Held-out probe: double-edit transforms (near-held-out; single swap/deletion were in expansion transforms, disclosed).

```json
{
 "candidate_only": true,
 "shipped_untouched": "personal_model_v5_int8.npz",
 "rows": {
  "base_recipe": 118001,
  "base_teacher": 1164,
  "misspell": 6566,
  "map_aug": 26383,
  "total": 303643
 },
 "bytes_raw_int8": 2236584,
 "alpha": 0.8,
 "shipped_v5": {
  "dev_main": {
   "n": 3600,
   "model_acc": 0.9172,
   "intent_acc": 0.9636,
   "category_acc": 0.9172,
   "hybrid_acc": 0.9217,
   "overrides": 34,
   "fix": 34,
   "break": 0,
   "per_lang": {
    "en": 0.9258,
    "bn": 0.8925,
    "bl": 0.9333
   }
  },
  "dev_unseen_item": {
   "n": 540,
   "model_acc": 0.3648,
   "intent_acc": 0.7167,
   "category_acc": 0.3648,
   "hybrid_acc": 0.4111,
   "overrides": 36,
   "fix": 29,
   "break": 2,
   "per_lang": {
    "en": 0.3056,
    "bn": 0.3833,
    "bl": 0.4056
   }
  },
  "noisy_light": {
   "n": 2400,
   "model_acc": 0.9108,
   "intent_acc": 0.9613,
   "category_acc": 0.9108,
   "hybrid_acc": 0.9154,
   "overrides": 23,
   "fix": 21,
   "break": 2,
   "per_lang": {
    "bn": 0.8925,
    "bl": 0.9292
   }
  },
  "noisy_medium": {
   "n": 2400,
   "model_acc": 0.9017,
   "intent_acc": 0.9558,
   "category_acc": 0.9017,
   "hybrid_acc": 0.9058,
   "overrides": 23,
   "fix": 19,
   "break": 3,
   "per_lang": {
    "bn": 0.8825,
    "bl": 0.9208
   }
  },
  "noisy_heavy": {
   "n": 2400,
   "model_acc": 0.88,
   "intent_acc": 0.9483,
   "category_acc": 0.88,
   "hybrid_acc": 0.8838,
   "overrides": 23,
   "fix": 18,
   "break": 2,
   "per_lang": {
    "bn": 0.8733,
    "bl": 0.8867
   }
  },
  "unseen_brand": {
   "n": 96,
   "model_acc": 0.4792,
   "intent_acc": 0.9688,
   "category_acc": 0.4792,
   "hybrid_acc": 0.5417,
   "overrides": 6,
   "fix": 6,
   "break": 0,
   "per_lang": {
    "bn": 0.4167,
    "bl": 0.5
   }
  },
  "variant_robustness": {
   "n": 392,
   "model_acc": 0.6964,
   "intent_acc": 0.9974,
   "category_acc": 0.6964,
   "hybrid_acc": 0.9617,
   "overrides": 104,
   "fix": 104,
   "break": 0,
   "per_lang": {
    "bl": 0.6964
   }
  },
  "seen_lexicon": {
   "n": 495,
   "model_acc": 0.6667,
   "intent_acc": 0.9778,
   "category_acc": 0.6667,
   "hybrid_acc": 0.9172,
   "overrides": 132,
   "fix": 132,
   "break": 0,
   "per_lang": {
    "bn": 0.6111,
    "bl": 0.7165
   }
  },
  "heldout_double_edit": {
   "n": 519,
   "model_acc": 0.4778,
   "intent_acc": 0.9961,
   "category_acc": 0.4778,
   "hybrid_acc": 0.4778,
   "overrides": 0,
   "fix": 0,
   "break": 0,
   "per_lang": {
    "bl": 0.4778
   }
  },
  "synthetic_test": {
   "n": 7200,
   "model_acc": 0.9862,
   "intent_acc": 0.9904,
   "category_acc": 0.9862,
   "hybrid_acc": 0.9892,
   "overrides": 37,
   "fix": 37,
   "break": 0,
   "per_lang": {
    "en": 0.9962,
    "bn": 0.975,
    "bl": 0.9875
   }
  }
 },
 "candidate": {
  "dev_main": {
   "n": 3600,
   "model_acc": 0.9331,
   "intent_acc": 0.955,
   "category_acc": 0.9331,
   "hybrid_acc": 0.9403,
   "overrides": 46,
   "fix": 46,
   "break": 0,
   "per_lang": {
    "en": 0.9667,
    "bn": 0.9233,
    "bl": 0.9092
   }
  },
  "dev_unseen_item": {
   "n": 540,
   "model_acc": 0.387,
   "intent_acc": 0.6981,
   "category_acc": 0.387,
   "hybrid_acc": 0.4278,
   "overrides": 34,
   "fix": 27,
   "break": 0,
   "per_lang": {
    "en": 0.2889,
    "bn": 0.4833,
    "bl": 0.3889
   }
  },
  "noisy_light": {
   "n": 2400,
   "model_acc": 0.9079,
   "intent_acc": 0.9425,
   "category_acc": 0.9079,
   "hybrid_acc": 0.9171,
   "overrides": 32,
   "fix": 31,
   "break": 1,
   "per_lang": {
    "bn": 0.9158,
    "bl": 0.9
   }
  },
  "noisy_medium": {
   "n": 2400,
   "model_acc": 0.8967,
   "intent_acc": 0.9413,
   "category_acc": 0.8967,
   "hybrid_acc": 0.9021,
   "overrides": 30,
   "fix": 26,
   "break": 4,
   "per_lang": {
    "bn": 0.8983,
    "bl": 0.895
   }
  },
  "noisy_heavy": {
   "n": 2400,
   "model_acc": 0.8721,
   "intent_acc": 0.93,
   "category_acc": 0.8721,
   "hybrid_acc": 0.8767,
   "overrides": 20,
   "fix": 17,
   "break": 1,
   "per_lang": {
    "bn": 0.8825,
    "bl": 0.8617
   }
  },
  "unseen_brand": {
   "n": 96,
   "model_acc": 0.4688,
   "intent_acc": 0.9896,
   "category_acc": 0.4688,
   "hybrid_acc": 0.5208,
   "overrides": 5,
   "fix": 5,
   "break": 0,
   "per_lang": {
    "bn": 0.375,
    "bl": 0.5
   }
  },
  "variant_robustness": {
   "n": 392,
   "model_acc": 0.7423,
   "intent_acc": 0.9974,
   "category_acc": 0.7423,
   "hybrid_acc": 0.9133,
   "overrides": 67,
   "fix": 67,
   "break": 0,
   "per_lang": {
    "bl": 0.7423
   }
  },
  "seen_lexicon": {
   "n": 495,
   "model_acc": 0.7051,
   "intent_acc": 0.998,
   "category_acc": 0.7051,
   "hybrid_acc": 0.903,
   "overrides": 98,
   "fix": 98,
   "break": 0,
   "per_lang": {
    "bn": 0.6197,
    "bl": 0.7816
   }
  },
  "heldout_double_edit": {
   "n": 519,
   "model_acc": 0.4933,
   "intent_acc": 1.0,
   "category_acc": 0.4933,
   "hybrid_acc": 0.4933,
   "overrides": 0,
   "fix": 0,
   "break": 0,
   "per_lang": {
    "bl": 0.4933
   }
  },
  "synthetic_test": {
   "n": 7200,
   "model_acc": 0.9846,
   "intent_acc": 0.9858,
   "category_acc": 0.9846,
   "hybrid_acc": 0.9853,
   "overrides": 14,
   "fix": 14,
   "break": 0,
   "per_lang": {
    "en": 0.9967,
    "bn": 0.9962,
    "bl": 0.9608
   }
  }
 },
 "delta_model": {
  "dev_main": 0.0159,
  "dev_unseen_item": 0.0222,
  "noisy_light": -0.0029,
  "noisy_medium": -0.005,
  "noisy_heavy": -0.0079,
  "unseen_brand": -0.0104,
  "variant_robustness": 0.0459,
  "seen_lexicon": 0.0384,
  "heldout_double_edit": 0.0155,
  "synthetic_test": -0.0016
 },
 "delta_hybrid": {
  "dev_main": 0.0186,
  "dev_unseen_item": 0.0167,
  "noisy_light": 0.0017,
  "noisy_medium": -0.0037,
  "noisy_heavy": -0.0071,
  "unseen_brand": -0.0209,
  "variant_robustness": -0.0484,
  "seen_lexicon": -0.0142,
  "heldout_double_edit": 0.0155,
  "synthetic_test": -0.0039
 }
}
```

## Candidate2 (halved augmentation) — rejected
dev_main -0.72pt, noisy -2.6..-3.1pt vs shipped. Retrain variance is large;
augmentation strength alone does not explain candidate1 gains.

## Weight-average candidate1/shipped — recommended candidate
`experiments/outputs/personal_candidate_avg30_base_misspell_int8.npz`
(0.3*candidate1 + 0.7*shipped v5, requantized int8, same size).
Model acc vs shipped: dev_main 91.72->91.81, dev_unseen_item 36.48->38.89,
noisy light 91.08->90.87 (-0.21, 5/2400 rows), medium 90.17->90.33,
heavy 88.00->88.04, unseen_brand 47.92->48.96, variant_robustness
69.64->72.19, synthetic_test 98.62->99.11. Hybrid: dev 92.17->92.14,
unseen_item 41.11->41.48, variant 96.17->96.43, synthetic 98.92->99.21.
Candidate1 alone: dev +1.59, unseen_item +2.22, variant +4.59,
heldout_double_edit +1.55, but noisy -0.29..-0.79 and synthetic -0.16.
Avg50 also saved; avg30 is the no-regression-closest. Selection used
dev/noisy/unseen (disclosed, not blind). Gemini/critic review before ship.
