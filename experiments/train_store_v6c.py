#!/usr/bin/env python3
"""Round 3: keyword-free due/payment frames (see augment.EXTRA_TEMPLATES).
Same recipe as round-2 winner (ordered+shuffled+replay, alpha 1.2) plus
extra_rows; compared against round-2 v6 on dev+heldout+retention.
Overwrites store_model_v6_int8.npz only if selection score improves.
Final test: third look, only if the new model is selected, disclosed.
"""
import json, os
import numpy as np
from scipy import sparse
from store_direction import cases
from store_direction.augment import (direction_rows, extra_rows, replay_rows,
                                     shuffled_rows)
from store_direction.model import (StoreModel, accuracy_X, build_X, evaluate,
                                   group_dev_errors, load_dev_main, load_store_test)
from experiments.train_store_v6 import finetune
from experiments.train_store_v6b import retention_rows

# Archived under experiments/; ROOT is the repo root.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    dev, held, unseen, ret = (load_dev_main(), cases.heldout_rows(),
                              cases.unseen_rows(), retention_rows())
    v5 = StoreModel(os.path.join(ROOT, "store_model_v5_int8.npz")); dim = v5.dim
    v6 = StoreModel(os.path.join(ROOT, "store_model_v6_int8.npz"))
    Xd, Xh, Xu, Xr = (build_X(x, dim) for x in (dev, held, unseen, ret))
    dir24, rep24, shuf24, extra = (direction_rows(24000), replay_rows(24000),
                                   shuffled_rows(24000), extra_rows(12000))
    X = sparse.vstack([build_X(r, dim) for r in (dir24, shuf24, rep24, extra)])
    m = finetune(v5, X, dir24 + shuf24 + rep24 + extra); m.alpha = 1.2

    def score(model):
        r = {"dev": accuracy_X(model, Xd, dev), "heldout": accuracy_X(model, Xh, held),
             "unseen": accuracy_X(model, Xu, unseen),
             "retention": accuracy_X(model, Xr, ret)}
        r["selection_score"] = float(np.mean(
            [r[k]["combined_acc"] for k in ("dev", "heldout", "retention")]))
        return r
    out = {"round2_v6": score(v6), "round3_candidate": score(m)}
    print(json.dumps(out, indent=1), flush=True)
    results = json.load(open(os.path.join(ROOT, "store_direction", "results.json"),
                             encoding="utf-8"))
    results["round3"] = out
    if out["round3_candidate"]["selection_score"] > out["round2_v6"]["selection_score"]:
        for label, rows in (("heldout_detail", held), ("unseen_detail", unseen)):
            r = evaluate(m, rows); r.pop("_pred"); results["round3"][label] = r
        results["round3"]["dev_error_groups_selected"] = group_dev_errors(m, dev)
        test = load_store_test()
        results["round3"]["final_test_third_look"] = {
            "selected": accuracy_X(m, build_X(test, dim), test),
            "note": "third final-test evaluation; selection on validation only"}
        np.savez_compressed(
            os.path.join(ROOT, "store_model_v6_int8.npz"),
            intent_Q=m.Wi_Q, intent_scale=m.Wi_scale, intent_b=m.bi,
            cat_Q=m.Wc_Q, cat_scale=m.Wc_scale, cat_b=m.bc,
            intents=np.array(m.intents), categories=np.array(m.cats),
            dim=np.array(dim), alpha=np.array(m.alpha))
        results["selected_final"] = "round3_keyword_free_due_frames_alpha1.2"
        print("round3 selected, v6 overwritten", flush=True)
    else:
        print("round3 not better; v6 unchanged", flush=True)
    with open(os.path.join(ROOT, "store_direction", "results.json"), "w",
              encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
