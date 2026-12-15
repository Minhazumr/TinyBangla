#!/usr/bin/env python3
"""Store v7 experiments: fix due/return/direction rotation of v6.

Selection (disclosed): mean combined accuracy on dev-main (n=5,292) +
held-out direction (n=684) + unseen synonyms (n=144). All three are
VALIDATION for v7: dev was used for v5/v6 tuning, held-out/unseen classes
informed v6 round 3 and v7 frame design. The final synthetic test is NOT
used for selection; it is evaluated exactly once, for the winning variant
only, after selection, and disclosed. Retention (train-template rows,
unseen seed) is a sanity floor against transaction-family forgetting,
reported but not in the selection score; a winner below 99% retention is
not saved. Candidate saved as store_model_v7_int8.npz only if its
selection score beats the shipped v6 candidate on the same score.
v5/v6 files are never overwritten. No push, not wired into Kotlin/README.

Variants (all anchored Adam fine-tunes, int8 re-quantized, evaluated in
quantized form; alpha swept 0.9/1.2/1.5 per variant on validation):
  A_return_adjustment  v5 base, v6 recipe + return-vs-adjustment triples
  B_balanced           v5 base, v6 recipe + balanced 6-intent v7 pool
  C_balanced_gentle    B data, epochs=4 lr=0.012 anchor=5e-4
  D_from_v6_anchored   v6 base, balanced v7 + replay, epochs=3 lr=0.008
                       anchor=1e-3 (patch v6 instead of retraining)
  E_balanced_seed13    B with finetune seed 13; DIAGNOSTIC ONLY (seed
                       variance), not eligible for selection.
"""
import collections, copy, json, os
import numpy as np
from scipy import sparse
from store_direction import cases
from store_direction.augment import (direction_rows, extra_rows, replay_rows,
                                     shuffled_rows)
from store_direction.augment_v7 import balanced_rows, return_adjustment_rows
from store_direction.model import (StoreModel, accuracy_X, build_X, evaluate,
                                   group_dev_errors, load_dev_main,
                                   load_store_test)
from experiments.train_store_v6 import finetune
from experiments.train_store_v6b import retention_rows

# Archived under experiments/; ROOT is the repo root.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ALPHAS = (0.9, 1.2, 1.5)


def main():
    dev, held, unseen, ret = (load_dev_main(), cases.heldout_rows(),
                              cases.unseen_rows(), retention_rows())
    v5 = StoreModel(os.path.join(ROOT, "store_model_v5_int8.npz")); dim = v5.dim
    v6 = StoreModel(os.path.join(ROOT, "store_model_v6_int8.npz"))
    Xd, Xh, Xu, Xr = (build_X(x, dim) for x in (dev, held, unseen, ret))

    def score(model):
        r = {"dev": accuracy_X(model, Xd, dev),
             "heldout": accuracy_X(model, Xh, held),
             "unseen": accuracy_X(model, Xu, unseen),
             "retention": accuracy_X(model, Xr, ret)}
        r["selection_score"] = float(np.mean(
            [r[k]["combined_acc"] for k in ("dev", "heldout", "unseen")]))
        r["alpha"] = model.alpha
        return r

    def held_slices(model):
        r = evaluate(model, held)
        return {"per_intent": {k: v["combined_acc"]
                               for k, v in r["per_intent"].items()},
                "per_axis": {k: v["combined_acc"]
                             for k, v in r["per_axis"].items()},
                "confusions": r["intent_confusions"][:8]}

    out = {"selection_rule": "mean(dev_main, heldout_direction, unseen_synonyms) "
                             "combined; all validation (contaminated by prior "
                             "tuning/class-level design, disclosed); final "
                             "test once for winner only, never for selection",
           "v6_baseline": {**score(v6), "heldout_slices": held_slices(v6)},
           "variants": {}}
    print("v6 baseline", json.dumps(out["v6_baseline"]), flush=True)

    print("building pools...", flush=True)
    dir24, rep24, shuf24, extra = (direction_rows(24000), replay_rows(24000),
                                   shuffled_rows(24000), extra_rows(12000))
    v6_recipe = dir24 + shuf24 + rep24 + extra
    bal18, ra12 = balanced_rows(18000), return_adjustment_rows(12000)
    bal12, rep12 = balanced_rows(12000, seed=3031), replay_rows(12000, seed=101)
    for name, rows in (("balanced18", bal18), ("return_adj12", ra12),
                       ("balanced12", bal12)):
        print(name, dict(collections.Counter(r["intent"] for r in rows)), flush=True)
    X = {k: build_X(r, dim) for k, r in
         (("v6_recipe", v6_recipe), ("bal18", bal18), ("ra12", ra12),
          ("bal12", bal12), ("rep12", rep12))}

    variants = {
        "A_return_adjustment": (v5, sparse.vstack([X["v6_recipe"], X["ra12"]]),
                                v6_recipe + ra12, {}),
        "B_balanced": (v5, sparse.vstack([X["v6_recipe"], X["bal18"]]),
                       v6_recipe + bal18, {}),
        "C_balanced_gentle": (v5, sparse.vstack([X["v6_recipe"], X["bal18"]]),
                              v6_recipe + bal18,
                              dict(epochs=4, lr=0.012, anchor=5e-4)),
        "D_from_v6_anchored": (v6, sparse.vstack([X["bal12"], X["rep12"]]),
                               bal12 + rep12,
                               dict(epochs=3, lr=0.008, anchor=1e-3)),
        "E_balanced_seed13_diagnostic": (
            v5, sparse.vstack([X["v6_recipe"], X["bal18"]]),
            v6_recipe + bal18, dict(seed=13)),
    }
    trained = {}
    for name, (base, Xtr, rows, kw) in variants.items():
        m = finetune(base, Xtr, rows, **kw)
        best = None
        for alpha in ALPHAS:
            cand = copy.deepcopy(m); cand.alpha = alpha
            r = score(cand)
            out["variants"].setdefault(name, {})[f"alpha{alpha}"] = r
            print(name, alpha, json.dumps(r), flush=True)
            if best is None or r["selection_score"] > best[1]["selection_score"]:
                best = (cand, r)
        trained[name] = best[0]
        out["variants"][name]["best_alpha"] = best[0].alpha
        out["variants"][name]["heldout_slices_best"] = held_slices(best[0])

    eligible = [k for k in trained if not k.startswith("E_")]
    winner = max(eligible, key=lambda k: out["variants"][k]
                 [f"alpha{trained[k].alpha}"]["selection_score"])
    wscore = out["variants"][winner][f"alpha{trained[winner].alpha}"]
    out["winner"] = winner
    out["winner_beats_v6"] = bool(
        wscore["selection_score"] > out["v6_baseline"]["selection_score"])
    out["winner_retention_ok"] = bool(wscore["retention"]["combined_acc"] >= 0.99)
    print("winner", winner, wscore, flush=True)

    if out["winner_beats_v6"] and out["winner_retention_ok"]:
        m = trained[winner]
        for label, rows in (("heldout_detail", held), ("unseen_detail", unseen)):
            r = evaluate(m, rows); r.pop("_pred"); out[label] = r
        out["dev_error_groups_winner"] = group_dev_errors(m, dev)
        # Final synthetic test: exactly one evaluation, winner only,
        # after selection. v6's number is the previously recorded 98.02%.
        test = load_store_test()
        out["final_test_once_winner_only"] = {
            "winner": accuracy_X(m, build_X(test, dim), test),
            "v6_previously_recorded": 0.9802116402116402,
            "note": "single post-selection look; not used for selection"}
        np.savez_compressed(
            os.path.join(ROOT, "store_model_v7_int8.npz"),
            intent_Q=m.Wi_Q, intent_scale=m.Wi_scale, intent_b=m.bi,
            cat_Q=m.Wc_Q, cat_scale=m.Wc_scale, cat_b=m.bc,
            intents=np.array(m.intents), categories=np.array(m.cats),
            dim=np.array(dim), alpha=np.array(m.alpha))
        out["candidate_saved"] = "store_model_v7_int8.npz"
        print("saved store_model_v7_int8.npz", out["final_test_once_winner_only"],
              flush=True)
    else:
        out["candidate_saved"] = None
        print("no candidate saved (selection/retention gate)", flush=True)

    with open(os.path.join(ROOT, "store_direction", "results_v7.json"), "w",
              encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("wrote store_direction/results_v7.json")


if __name__ == "__main__":
    main()
