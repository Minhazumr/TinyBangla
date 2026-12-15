# Candidate train: BASE teacher + misspellings augmentation

Personal head only, candidate in `experiments/outputs/personal_candidate2_base_misspell_int8.npz`; shipped v5/store untouched, no release. v5 recipe/seeds + BASE-teacher rows + sampled misspelling-variant rows (cap 24/entry) + misspell-map substitution copies, then standard spelling augment + Bangla upweight. Hybrid = selective override conf<0.85, expanded misspellings lexicon, both models. Held-out probe: double-edit transforms (near-held-out; single swap/deletion were in expansion transforms, disclosed).

```json
{
 "candidate_only": true,
 "shipped_untouched": "personal_model_v5_int8.npz",
 "rows": {
  "base_recipe": 118001,
  "base_teacher": 582,
  "misspell": 3589,
  "map_aug": 11480,
  "total": 265814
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
   "model_acc": 0.91,
   "intent_acc": 0.9583,
   "category_acc": 0.91,
   "hybrid_acc": 0.9158,
   "overrides": 33,
   "fix": 33,
   "break": 0,
   "per_lang": {
    "en": 0.9425,
    "bn": 0.8767,
    "bl": 0.9108
   }
  },
  "dev_unseen_item": {
   "n": 540,
   "model_acc": 0.3704,
   "intent_acc": 0.7241,
   "category_acc": 0.3704,
   "hybrid_acc": 0.4185,
   "overrides": 40,
   "fix": 33,
   "break": 0,
   "per_lang": {
    "en": 0.25,
    "bn": 0.4611,
    "bl": 0.4
   }
  },
  "noisy_light": {
   "n": 2400,
   "model_acc": 0.8846,
   "intent_acc": 0.9396,
   "category_acc": 0.8846,
   "hybrid_acc": 0.8942,
   "overrides": 30,
   "fix": 29,
   "break": 1,
   "per_lang": {
    "bn": 0.8725,
    "bl": 0.8967
   }
  },
  "noisy_medium": {
   "n": 2400,
   "model_acc": 0.8708,
   "intent_acc": 0.9321,
   "category_acc": 0.8708,
   "hybrid_acc": 0.8762,
   "overrides": 30,
   "fix": 25,
   "break": 4,
   "per_lang": {
    "bn": 0.8558,
    "bl": 0.8858
   }
  },
  "noisy_heavy": {
   "n": 2400,
   "model_acc": 0.8508,
   "intent_acc": 0.9233,
   "category_acc": 0.8508,
   "hybrid_acc": 0.8575,
   "overrides": 31,
   "fix": 27,
   "break": 2,
   "per_lang": {
    "bn": 0.8483,
    "bl": 0.8533
   }
  },
  "unseen_brand": {
   "n": 96,
   "model_acc": 0.4688,
   "intent_acc": 0.9896,
   "category_acc": 0.4688,
   "hybrid_acc": 0.4792,
   "overrides": 1,
   "fix": 1,
   "break": 0,
   "per_lang": {
    "bn": 0.375,
    "bl": 0.5
   }
  },
  "variant_robustness": {
   "n": 392,
   "model_acc": 0.6786,
   "intent_acc": 0.9974,
   "category_acc": 0.6786,
   "hybrid_acc": 0.9235,
   "overrides": 96,
   "fix": 96,
   "break": 0,
   "per_lang": {
    "bl": 0.6786
   }
  },
  "seen_lexicon": {
   "n": 495,
   "model_acc": 0.6606,
   "intent_acc": 0.998,
   "category_acc": 0.6606,
   "hybrid_acc": 0.903,
   "overrides": 120,
   "fix": 120,
   "break": 0,
   "per_lang": {
    "bn": 0.5513,
    "bl": 0.7586
   }
  },
  "heldout_double_edit": {
   "n": 519,
   "model_acc": 0.4509,
   "intent_acc": 0.9981,
   "category_acc": 0.4509,
   "hybrid_acc": 0.4509,
   "overrides": 0,
   "fix": 0,
   "break": 0,
   "per_lang": {
    "bl": 0.4509
   }
  },
  "synthetic_test": {
   "n": 7200,
   "model_acc": 0.9844,
   "intent_acc": 0.9893,
   "category_acc": 0.9844,
   "hybrid_acc": 0.9889,
   "overrides": 51,
   "fix": 50,
   "break": 1,
   "per_lang": {
    "en": 0.9979,
    "bn": 0.9892,
    "bl": 0.9663
   }
  }
 },
 "delta_model": {
  "dev_main": -0.0072,
  "dev_unseen_item": 0.0056,
  "noisy_light": -0.0262,
  "noisy_medium": -0.0309,
  "noisy_heavy": -0.0292,
  "unseen_brand": -0.0104,
  "variant_robustness": -0.0178,
  "seen_lexicon": -0.0061,
  "heldout_double_edit": -0.0269,
  "synthetic_test": -0.0018
 },
 "delta_hybrid": {
  "dev_main": -0.0059,
  "dev_unseen_item": 0.0074,
  "noisy_light": -0.0212,
  "noisy_medium": -0.0296,
  "noisy_heavy": -0.0263,
  "unseen_brand": -0.0625,
  "variant_robustness": -0.0382,
  "seen_lexicon": -0.0142,
  "heldout_double_edit": -0.0269,
  "synthetic_test": -0.0003
 }
}
```
