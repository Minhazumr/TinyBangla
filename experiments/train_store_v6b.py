#!/usr/bin/env python3
"""Round 2: retention-aware variants. Round 1 selected model lost ~2pt on
the final synthetic test (evaluated after selection), i.e. catastrophic
forgetting of train-family phrasing. Round 2 adds a RETENTION validation
set (train-template generator, unseen seed/rows; NOT the final test) to
the selection score, and tries gentler/anchored fine-tunes. Final test is
evaluated once more at the end for the round-2 selected model only;
that is the second final-test look overall and is disclosed in results.
"""
import copy, json, os
import numpy as np
from scipy import sparse
from experiments import train_store as S, train_v2 as V, train_v3 as V3
from store_direction import cases
from store_direction.augment import direction_rows, replay_rows, shuffled_rows
from store_direction.model import (StoreModel, accuracy_X, build_X, evaluate,
                                   group_dev_errors, load_dev_main, load_store_test)
from experiments.train_store_v6 import finetune

# Archived under experiments/; ROOT is the repo root.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def retention_rows(n_per=200):
    rows = V.relabel_store(S.gen_store(
        n_per, V3.merge_extra(S.TRAIN_T, V.EXTRA_S, V3.EXTRA3_S), 31337))
    return rows


def main():
    dev, held, unseen = load_dev_main(), cases.heldout_rows(), cases.unseen_rows()
    ret = retention_rows()
    v5 = StoreModel(os.path.join(ROOT, "store_model_v5_int8.npz")); dim = v5.dim
    print("eval features", len(dev), len(held), len(ret), flush=True)
    Xd, Xh, Xu, Xr = (build_X(x, dim) for x in (dev, held, unseen, ret))
    out = {"retention_n": len(ret), "baseline_v5": {
        "dev": accuracy_X(v5, Xd, dev), "heldout": accuracy_X(v5, Xh, held),
        "retention": accuracy_X(v5, Xr, ret)}, "experiments": {}}
    print("baseline", out["baseline_v5"], flush=True)

    dir24, rep24, shuf24 = direction_rows(24000), replay_rows(24000), shuffled_rows(24000)
    dir48, rep48 = direction_rows(48000, seed=5151), replay_rows(48000, seed=100)
    print("train features", flush=True)
    Xd24, Xr24, Xs24 = build_X(dir24, dim), build_X(rep24, dim), build_X(shuf24, dim)
    Xd48, Xr48 = build_X(dir48, dim), build_X(rep48, dim)
    variants = {
        "F1_gentle_anchor": (sparse.vstack([Xd24, Xr24]), dir24 + rep24,
                             dict(epochs=3, lr=0.01, anchor=1e-3)),
        "F2_ordered_plus_shuffled_plus_replay": (
            sparse.vstack([Xd24, Xs24, Xr24]), dir24 + shuf24 + rep24, {}),
        "F3_double_data": (sparse.vstack([Xd48, Xr48]), dir48 + rep48, {}),
        "F4_replay_heavy": (sparse.vstack([Xd24, Xr48]), dir24 + rep48, {}),
        "F5_gentle_double": (sparse.vstack([Xd48, Xr48]), dir48 + rep48,
                             dict(epochs=3, lr=0.01, anchor=1e-3)),
    }
    trained = {}
    for name, (X, rows, kw) in variants.items():
        m = finetune(v5, X, rows, **kw); trained[name] = m
        r = {"dev": accuracy_X(m, Xd, dev), "heldout": accuracy_X(m, Xh, held),
             "unseen": accuracy_X(m, Xu, unseen), "retention": accuracy_X(m, Xr, ret)}
        r["selection_score"] = np.mean([r[k]["combined_acc"]
                                        for k in ("dev", "heldout", "retention")])
        out["experiments"][name] = r; print(name, json.dumps(r), flush=True)
    # alpha variant of best-so-far family (validation-tuned, disclosed)
    best = max(trained, key=lambda k: out["experiments"][k]["selection_score"])
    for alpha in (0.8, 1.2):
        m = copy.deepcopy(trained[best]); m.alpha = alpha
        name = f"F6_{best}_alpha{alpha}"; trained[name] = m
        r = {"dev": accuracy_X(m, Xd, dev), "heldout": accuracy_X(m, Xh, held),
             "unseen": accuracy_X(m, Xu, unseen), "retention": accuracy_X(m, Xr, ret)}
        r["selection_score"] = np.mean([r[k]["combined_acc"]
                                        for k in ("dev", "heldout", "retention")])
        out["experiments"][name] = r; print(name, json.dumps(r), flush=True)
    best = max(trained, key=lambda k: out["experiments"][k]["selection_score"])
    model = trained[best]; out["selected"] = best
    for label, rows in (("heldout_detail", held), ("unseen_detail", unseen)):
        r = evaluate(model, rows); r.pop("_pred"); out[label] = r
    out["dev_error_groups_selected"] = group_dev_errors(model, dev)
    test = load_store_test(); Xt = build_X(test, dim)
    out["final_test_second_look"] = {"selected": accuracy_X(model, Xt, test),
        "note": "second final-test evaluation overall; selection used "
                "dev+heldout+retention only"}
    print("selected", best, out["final_test_second_look"], flush=True)
    np.savez_compressed(
        os.path.join(ROOT, "store_model_v6_int8.npz"),
        intent_Q=model.Wi_Q, intent_scale=model.Wi_scale, intent_b=model.bi,
        cat_Q=model.Wc_Q, cat_scale=model.Wc_scale, cat_b=model.bc,
        intents=np.array(model.intents), categories=np.array(model.cats),
        dim=np.array(dim), alpha=np.array(model.alpha))
    prev = json.load(open(os.path.join(ROOT, "store_direction", "results.json"),
                          encoding="utf-8"))
    prev["round2"] = out; prev["selected_final"] = best
    with open(os.path.join(ROOT, "store_direction", "results.json"), "w",
              encoding="utf-8") as f:
        json.dump(prev, f, ensure_ascii=False, indent=1)
    print("wrote v6 + merged results")


if __name__ == "__main__":
    main()
