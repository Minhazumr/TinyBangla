#!/usr/bin/env python3
"""Store v6 candidate: direction-aware fine-tune of shipped store heads.

Experiments (selection on dev-main + held-out adversarial ONLY; the final
synthetic test is evaluated once at the end for baseline vs selected and
never trained or selected on):
  E0 alpha sweep (no training)          E1 direction-only (no replay)
  E2 shuffled-parts + replay (control)  E3 direction + replay, from v5
  E4 direction + replay, from v3        E5 keyword rule override on v5
Writes store_model_v6_int8.npz (selected) + store_direction/results.json.
Dev note: exp_devset was already used historically for alpha/error classes
(v5), so dev is a validation set, not blind. Held-out adversarial frames
and unseen-synonym frames are never trained on.
"""
import collections, copy, json, os, re
import numpy as np
from experiments import train as P
from store_direction import cases
from store_direction.augment import direction_rows, replay_rows, shuffled_rows
from store_direction.model import (StoreModel, accuracy_X, build_X, evaluate,
                                   group_dev_errors, load_dev_main, load_store_test)

# Archived under experiments/; ROOT is the repo root.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def finetune(base, X, rows, epochs=6, lr=0.02, anchor=1e-4, seed=7):
    """Adam fine-tune both heads from dequantised base, anchored to init."""
    m = copy.deepcopy(base)
    for attr_w, attr_b, task, labels in (("Wi", "bi", "intent", m.intents),
                                         ("Wc", "bc", "category", m.cats)):
        W = getattr(m, attr_w).copy(); b = getattr(m, attr_b).copy()
        W0, b0 = W.copy(), b.copy()
        y = np.array([labels.index(r[task]) for r in rows])
        rng = np.random.RandomState(seed)
        mW, vW = np.zeros_like(W), np.zeros_like(W)
        mb, vb = np.zeros_like(b), np.zeros_like(b); step = 0
        for ep in range(epochs):
            order = rng.permutation(len(rows))
            for s in range(0, len(rows), 512):
                idx = order[s:s + 512]; Xb, yb = X[idx], y[idx]
                Sc = np.asarray(Xb @ W.T) + b; Sc -= Sc.max(1, keepdims=True)
                Pr = np.exp(Sc); Pr /= Pr.sum(1, keepdims=True)
                Pr[np.arange(len(idx)), yb] -= 1; Pr /= len(idx)
                gW = np.asarray((Xb.T @ Pr).T, np.float32) + anchor * (W - W0)
                gb = Pr.sum(0).astype(np.float32) + anchor * (b - b0)
                step += 1
                for param, g, mm, vv in ((W, gW, mW, vW), (b, gb, mb, vb)):
                    mm[:] = 0.9 * mm + 0.1 * g; vv[:] = 0.999 * vv + 0.001 * g * g
                    param[:] -= lr * (mm / (1 - 0.9 ** step)) / (
                        np.sqrt(vv / (1 - 0.999 ** step)) + 1e-8)
        # quantize exactly as shipped, evaluate the quantized form
        Q, scale = P.quantize(W)
        setattr(m, attr_w, Q.astype(np.float32) * scale); setattr(m, attr_b, b)
        setattr(m, attr_w + "_Q", Q); setattr(m, attr_w + "_scale", scale)
    return m


RULES = [  # E5 control: naive keyword override, first match wins
    (r"porishodh|পরিশোধ|shodh|শোধ|cleared|settled|repaid", "payment_received"),
    (r"baki roilo|বাকি রইল|pore debe|পরে দেবে|still owes|on credit|bakite|বাকিতে", "due"),
    (r"refund|রিফান্ড|ferot|ফেরত|returned|brought back", "return"),
    (r"nosto|নষ্ট|expired|meyad|মেয়াদ|damaged|stock sesh|স্টক শেষ", "stock_out"),
    (r"kinlam|কিনলাম|bought stock|restock|mal elo|মাল এলো", "purchase"),
    (r"bikri|বিক্রি|sold|sale", "sell"),
]


def rule_override(model, X, rows):
    from store_direction.model import predict_X
    pi, pc = predict_X(model, X); pi = pi.copy()
    for i, r in enumerate(rows):
        text = r["text"].lower()
        for pat, intent in RULES:
            if re.search(pat, text):
                pi[i] = model.intents.index(intent); break
    yi = np.array([model.intents.index(r["intent"]) for r in rows])
    yc = np.array([model.cats.index(r["category"]) for r in rows])
    # category kept from model: combined only counts if compat allows pair
    ok = (pi == yi) & (pc == yc)
    return {"n": len(rows), "intent_acc": float((pi == yi).mean()),
            "combined_acc": float(ok.mean())}


def main():
    dev, held, unseen = load_dev_main(), cases.heldout_rows(), cases.unseen_rows()
    v3 = StoreModel(os.path.join(ROOT, "store_model_v3_int8.npz"))
    v5 = StoreModel(os.path.join(ROOT, "store_model_v5_int8.npz"))
    dim = v5.dim
    print("building eval features...", flush=True)
    Xd, Xh, Xu = build_X(dev, dim), build_X(held, dim), build_X(unseen, dim)
    results = {"selection_rule": "mean(dev_main, heldout_adversarial) combined; "
                                 "final test evaluated after selection only",
               "baselines": {}, "experiments": {}}
    for name, m in (("v3", v3), ("v5", v5)):
        results["baselines"][name] = {"dev": accuracy_X(m, Xd, dev),
                                      "heldout": accuracy_X(m, Xh, held),
                                      "unseen": accuracy_X(m, Xu, unseen)}
        print(name, results["baselines"][name], flush=True)
    results["dev_error_groups_v5"] = group_dev_errors(v5, dev)
    results["dev_error_groups_v3"] = group_dev_errors(v3, dev)

    # E0 alpha sweep on v5 (dev+held; disclosed validation tuning)
    sweep = {}
    for alpha in (0.8, 1.2, 1.7, 2.4, 3.2):
        m = copy.deepcopy(v5); m.alpha = alpha
        sweep[str(alpha)] = {"dev": accuracy_X(m, Xd, dev)["combined_acc"],
                             "heldout": accuracy_X(m, Xh, held)["combined_acc"]}
    results["experiments"]["E0_alpha_sweep_v5"] = sweep
    print("E0", sweep, flush=True)

    # E5 rule override
    results["experiments"]["E5_rule_override_v5"] = {
        "dev": rule_override(v5, Xd, dev), "heldout": rule_override(v5, Xh, held),
        "unseen": rule_override(v5, Xu, unseen)}
    print("E5", results["experiments"]["E5_rule_override_v5"], flush=True)

    print("building train features...", flush=True)
    dir_rows, rep_rows = direction_rows(24000), replay_rows(24000)
    shuf_rows = shuffled_rows(24000)
    from scipy import sparse
    X_dir, X_rep, X_shuf = (build_X(dir_rows, dim), build_X(rep_rows, dim),
                            build_X(shuf_rows, dim))
    pools = {
        "E1_direction_only_v5": (v5, X_dir, dir_rows),
        "E2_shuffled_plus_replay_v5": (v5, sparse.vstack([X_shuf, X_rep]),
                                       shuf_rows + rep_rows),
        "E3_direction_plus_replay_v5": (v5, sparse.vstack([X_dir, X_rep]),
                                        dir_rows + rep_rows),
        "E4_direction_plus_replay_v3": (v3, sparse.vstack([X_dir, X_rep]),
                                        dir_rows + rep_rows),
    }
    trained = {}
    for name, (base, X, rows) in pools.items():
        m = finetune(base, X, rows); trained[name] = m
        r = {"dev": accuracy_X(m, Xd, dev), "heldout": accuracy_X(m, Xh, held),
             "unseen": accuracy_X(m, Xu, unseen)}
        r["selection_score"] = (r["dev"]["combined_acc"]
                                + r["heldout"]["combined_acc"]) / 2
        results["experiments"][name] = r
        print(name, json.dumps(r), flush=True)

    best = max(trained, key=lambda k: results["experiments"][k]["selection_score"])
    model = trained[best]
    results["selected"] = best
    # detailed slices for selected (validation sets only)
    for label, rows in (("heldout_detail", held), ("unseen_detail", unseen)):
        r = evaluate(model, rows); r.pop("_pred"); results[label] = r
    results["dev_error_groups_selected"] = group_dev_errors(model, dev)
    # ambiguous: forced-label distribution + confidence (gate must ask)
    amb = cases.ambiguous_rows(); Xa = build_X(amb, dim)
    from store_direction.model import predict_X
    pi, _ = predict_X(model, Xa)
    results["ambiguous_forced_intents"] = dict(collections.Counter(
        model.intents[i] for i in pi))

    # final synthetic test: baseline vs selected, evaluated once, no selection
    test = load_store_test(); Xt = build_X(test, dim)
    results["final_test"] = {"v3": accuracy_X(v3, Xt, test),
                             "v5": accuracy_X(v5, Xt, test),
                             "selected": accuracy_X(model, Xt, test),
                             "note": "evaluated after selection; never trained on"}
    print("selected", best, "final_test", results["final_test"], flush=True)

    np.savez_compressed(
        os.path.join(ROOT, "store_model_v6_int8.npz"),
        intent_Q=model.Wi_Q, intent_scale=model.Wi_scale, intent_b=model.bi,
        cat_Q=model.Wc_Q, cat_scale=model.Wc_scale, cat_b=model.bc,
        intents=np.array(model.intents), categories=np.array(model.cats),
        dim=np.array(dim), alpha=np.array(model.alpha))
    with open(os.path.join(ROOT, "store_direction", "results.json"), "w",
              encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=1)
    print("wrote store_model_v6_int8.npz + store_direction/results.json")


if __name__ == "__main__":
    main()
