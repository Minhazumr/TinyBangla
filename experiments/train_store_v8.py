#!/usr/bin/env python3
"""Store v8: ONE more iteration on the v7-B frontier.

Targets (docs/STORE-V7.md): held-out stock_out 66.7% (all errors
stock_out->return; negated return not represented), held-out due 60.2%
vs payment 95.4%, dev payment_received->due (320) largest error, and the
v7 winner sat at the alpha sweep edge (1.5).

Selection (disclosed): mean combined accuracy on dev-main (n=5,292) +
held-out direction (n=684) + unseen synonyms (n=144). All three are
VALIDATION, not blind: dev used for v5/v6/v7 tuning; held-out/unseen
failure classes informed v6 round 3, v7 frames and now v8 frames.
Alpha swept wider {1.2, 1.5, 1.8, 2.1} per variant on that validation
score only. Retention (train-template rows, unseen seed, n=4,200) is a
sanity floor, not in the score. Candidate store_model_v8_int8.npz is
saved ONLY if the winner's selection beats v7-B (80.06% at alpha 1.5,
recomputed here) AND retention >= 99%. The final synthetic test is
evaluated exactly once, winner only, ONLY if it beats v7; prior final-
test looks: v6 rounds 1-3 (3) + v7 winner (1) = 4, so a v8 look would
be the 5th overall / 1st for v8. v7 file is never overwritten; no push;
not wired into Kotlin/README.

Variants (anchored Adam fine-tunes, int8 re-quantized, evaluated in
quantized form; B/C/D retrain from v5 on the exact v7-B recipe --
v6 recipe + balanced v7 pool -- plus the v8 pool, so the only change
vs v7-B is the v8 data):
  A_alpha_only_v7      v7 weights, no training (alpha-sweep control)
  B_balanced_v8_12k    v7-B recipe + balanced v8 pool 12k
  C_balanced_v8_24k    v7-B recipe + balanced v8 pool 24k (dose check)
  D_negation_only_12k  v7-B recipe + stock_out/return negation only
                       (ablation: no due/payment balance)
  E_patch_v7           v7 base + v8 12k + replay 12k, epochs=3
                       lr=0.008 anchor=1e-3 (patch, not retrain)
"""
import collections, copy, hashlib, json, os
import numpy as np
from scipy import sparse
from store_direction import cases
from store_direction.augment import (direction_rows, extra_rows, replay_rows,
                                     shuffled_rows)
from store_direction.augment_v7 import balanced_rows
from store_direction.augment_v8 import balanced_v8_rows, negation_only_rows
from store_direction.model import (StoreModel, accuracy_X, build_X, evaluate,
                                   group_dev_errors, load_dev_main,
                                   load_store_test)
from experiments.train_store_v6 import finetune
from experiments.train_store_v6b import retention_rows

# Archived under experiments/; ROOT is the repo root.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ALPHAS = (1.2, 1.5, 1.8, 2.1)
V7_PATH = os.path.join(ROOT, "store_model_v7_int8.npz")
V7_SELECTION_RECORDED = 0.8006  # v7-B, alpha 1.5, docs/STORE-V7.md


def sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def main():
    v7_sha_before = sha256(V7_PATH)
    dev, held, unseen, ret = (load_dev_main(), cases.heldout_rows(),
                              cases.unseen_rows(), retention_rows())
    v5 = StoreModel(os.path.join(ROOT, "store_model_v5_int8.npz")); dim = v5.dim
    v7 = StoreModel(V7_PATH)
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
                             "tuning/class-level design, disclosed); alpha "
                             "swept {1.2,1.5,1.8,2.1} on validation only; "
                             "final test once for winner only and only if "
                             "it beats v7, never for selection",
           "v7_baseline_alpha_sweep": {}, "variants": {}}
    for alpha in ALPHAS:
        cand = copy.deepcopy(v7); cand.alpha = alpha
        out["v7_baseline_alpha_sweep"][f"alpha{alpha}"] = score(cand)
        print("v7 baseline", alpha,
              json.dumps(out["v7_baseline_alpha_sweep"][f"alpha{alpha}"]),
              flush=True)
    v7_selection = out["v7_baseline_alpha_sweep"]["alpha1.5"]["selection_score"]
    out["v7_selection_alpha1.5"] = v7_selection
    out["v7_heldout_slices_alpha1.5"] = held_slices(v7)
    assert abs(v7_selection - V7_SELECTION_RECORDED) < 0.001, v7_selection

    print("building pools...", flush=True)
    dir24, rep24, shuf24, extra = (direction_rows(24000), replay_rows(24000),
                                   shuffled_rows(24000), extra_rows(12000))
    v6_recipe = dir24 + shuf24 + rep24 + extra
    bal18 = balanced_rows(18000)                 # exact v7-B pool
    v8_12, v8_24 = balanced_v8_rows(12000), balanced_v8_rows(24000, seed=3032)
    neg12 = negation_only_rows(12000)
    rep12 = replay_rows(12000, seed=101)
    for name, rows in (("v8_12", v8_12), ("v8_24", v8_24), ("neg12", neg12)):
        print(name, dict(collections.Counter(r["intent"] for r in rows)),
              flush=True)
    X = {k: build_X(r, dim) for k, r in
         (("v7_recipe", v6_recipe + bal18), ("v8_12", v8_12),
          ("v8_24", v8_24), ("neg12", neg12), ("rep12", rep12))}
    v7_rows = v6_recipe + bal18

    # A is the untrained v7 weights under the wider alpha sweep.
    trained = {"A_alpha_only_v7": v7}
    specs = {
        "B_balanced_v8_12k": (v5, sparse.vstack([X["v7_recipe"], X["v8_12"]]),
                              v7_rows + v8_12, {}),
        "C_balanced_v8_24k": (v5, sparse.vstack([X["v7_recipe"], X["v8_24"]]),
                              v7_rows + v8_24, {}),
        "D_negation_only_12k": (v5, sparse.vstack([X["v7_recipe"], X["neg12"]]),
                                v7_rows + neg12, {}),
        "E_patch_v7": (v7, sparse.vstack([X["v8_12"], X["rep12"]]),
                       v8_12 + rep12,
                       dict(epochs=3, lr=0.008, anchor=1e-3)),
    }
    for name, (base, Xtr, rows, kw) in specs.items():
        trained[name] = finetune(base, Xtr, rows, **kw)
        print("trained", name, flush=True)

    best_models = {}
    for name, m in trained.items():
        best = None
        for alpha in ALPHAS:
            cand = copy.deepcopy(m); cand.alpha = alpha
            r = score(cand)
            out["variants"].setdefault(name, {})[f"alpha{alpha}"] = r
            print(name, alpha, json.dumps(r), flush=True)
            if best is None or r["selection_score"] > best[1]["selection_score"]:
                best = (cand, r)
        best_models[name] = best[0]
        out["variants"][name]["best_alpha"] = best[0].alpha
        out["variants"][name]["heldout_slices_best"] = held_slices(best[0])
        out["variants"][name]["dev_top_pairs_best"] = \
            group_dev_errors(best[0], dev)["top_pairs"][:5]

    winner = max(best_models, key=lambda k: out["variants"][k]
                 [f"alpha{best_models[k].alpha}"]["selection_score"])
    wscore = out["variants"][winner][f"alpha{best_models[winner].alpha}"]
    out["winner"] = winner
    out["winner_beats_v7"] = bool(wscore["selection_score"] > v7_selection)
    out["winner_retention_ok"] = bool(wscore["retention"]["combined_acc"] >= 0.99)
    print("winner", winner, wscore, flush=True)

    if out["winner_beats_v7"] and out["winner_retention_ok"]:
        m = best_models[winner]
        for label, rows in (("heldout_detail", held), ("unseen_detail", unseen)):
            r = evaluate(m, rows); r.pop("_pred"); out[label] = r
        out["dev_error_groups_winner"] = group_dev_errors(m, dev)
        # Final synthetic test: exactly one evaluation, winner only, after
        # selection, only because it beat v7. 5th final-test look overall
        # (v6 rounds 1-3 + v7 winner + this), 1st for v8.
        test = load_store_test()
        out["final_test_once_winner_only"] = {
            "winner": accuracy_X(m, build_X(test, dim), test),
            "v7_previously_recorded": 0.9905,
            "look_count": "1st for v8; 5th overall (v6 rounds 1-3, v7, v8)",
            "note": "single post-selection look; not used for selection"}
        if hasattr(m, "Wi_Q"):  # trained variant: freshly quantized
            arrays = dict(intent_Q=m.Wi_Q, intent_scale=m.Wi_scale,
                          intent_b=m.bi, cat_Q=m.Wc_Q, cat_scale=m.Wc_scale,
                          cat_b=m.bc)
        else:  # alpha-only winner: v7 quantized weights unchanged
            raw = np.load(V7_PATH)
            arrays = {k: raw[k] for k in ("intent_Q", "intent_scale",
                                          "intent_b", "cat_Q", "cat_scale",
                                          "cat_b")}
        np.savez_compressed(
            os.path.join(ROOT, "store_model_v8_int8.npz"), **arrays,
            intents=np.array(m.intents), categories=np.array(m.cats),
            dim=np.array(dim), alpha=np.array(m.alpha))
        out["candidate_saved"] = "store_model_v8_int8.npz"
        print("saved store_model_v8_int8.npz",
              out["final_test_once_winner_only"], flush=True)
    else:
        out["candidate_saved"] = None
        out["final_test_once_winner_only"] = None
        print("no candidate saved, final test NOT evaluated "
              "(selection/retention gate)", flush=True)

    assert sha256(V7_PATH) == v7_sha_before, "v7 file changed!"
    out["v7_sha256_unchanged"] = v7_sha_before
    with open(os.path.join(ROOT, "store_direction", "results_v8.json"), "w",
              encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("wrote store_direction/results_v8.json")


if __name__ == "__main__":
    main()
