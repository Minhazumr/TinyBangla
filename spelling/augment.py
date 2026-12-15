#!/usr/bin/env python3
"""Heavy spelling-noise augmentation recipe for RETRAINING (not run here;
normalization-without-retraining is what evaluate.py measures).

Recipe (per training row, labels/digits/mode token untouched):
  - keep 1.0 clean copy always (anchor)
  - with p=0.60 add light/medium/heavy noisy copy
  - with p=0.35 add heavy mixed-script/merged-token copy
  - with p=0.30 add store noisy-paraphrase copy (personal: heavy copy)
  Total expected expansion x2.25. Train/eval seeds isolated by caller mode. Apply the SAME noise.py transforms used for
  the eval slices but with TRAIN-side seeds/rows only; eval slices come from
  held-out test rows, so no leakage. Bangla rows get matra/conjunct/variant
  errors, Banglish rows phonetic variants + vowel drops + doubling + swaps,
  both get mixed-script conversion at medium/heavy.
  Pair with ONE of: (a) train on raw+augmented, serve raw; or
  (b) normalize train AND serve-time input with normalize.py, train on
  normalized+augmented-then-normalized. Do not mix (train raw / serve
  normalized) beyond what evaluate.py measured.
"""
import os, random, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from noise import apply_noise  # noqa: E402

RECIPE = {"clean_copies": 1, "noisy_copy_p": 0.60,
          "level_weights": {"light": 0.25, "medium": 0.45, "heavy": 0.30},
          "second_heavy_copy_p": 0.35, "third_copy_p": 0.30,
          "expected_expansion": 2.25}


def augment_rows(rows, mode="personal", seed=20261214):
    """rows: dicts with text/lang/intent/category. Returns expanded list."""
    rng = random.Random(seed)
    levels = list(RECIPE["level_weights"])
    weights = list(RECIPE["level_weights"].values())
    out = []
    for i, r in enumerate(rows):
        out.append(r)
        if rng.random() < RECIPE["noisy_copy_p"]:
            lvl = rng.choices(levels, weights)[0]
            out.append({**r, "text": apply_noise(r["text"], r["lang"], lvl,
                                                 mode=mode + "-train", index=i)})
        if rng.random() < RECIPE["second_heavy_copy_p"]:
            out.append({**r, "text": apply_noise(r["text"], r["lang"], "heavy",
                                                 mode=mode + "-train2", index=i)})
        if rng.random() < RECIPE["third_copy_p"]:
            out.append({**r, "text": apply_noise(
                r["text"], r["lang"], "heavy",
                mode=mode + ("-store-paraphrase" if mode == "store" else "-train3"),
                index=i)})
    rng.shuffle(out)
    return out


if __name__ == "__main__":
    demo = [{"text": "bazar e 500 taka khoroch", "lang": "bl",
             "intent": "expense", "category": "groceries"},
            {"text": "দোকানে বিক্রি ১০০০ টাকা", "lang": "bn",
             "intent": "sell", "category": "grocery_goods"}] * 500
    aug = augment_rows(demo)
    changed = sum(1 for r in aug if r["text"] not in {d["text"] for d in demo})
    print(f"in={len(demo)} out={len(aug)} expansion={len(aug)/len(demo):.2f} "
          f"changed_rows={changed}")
    for r in aug[:8]:
        print(r["lang"], r["text"])
