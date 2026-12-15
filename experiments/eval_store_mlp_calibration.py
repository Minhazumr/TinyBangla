#!/usr/bin/env python3
"""Calibration comparison: Store MLP candidate vs linear v7.

Confidence definition (same as calibration.py / Kotlin): softmax over
compatible joint scores / T, joint = alpha*log p(intent) +
log p(category). Reported at legacy T=0.35 and at T fitted on dev-main
only (grid NLL, calibration.fit_temperature grid), transferred to
held-out/unseen. Correctness is combined intent+category. Dev/held-out/
unseen are validation sets (see docs/STORE-V7.md disclosure); fitted
temperatures are not a shipping claim. Also reports forced-choice
confidence on the ambiguous set (gate must ask; high confidence there
is a failure mode) and candidate size vs the 5 MB budget headroom.
Writes store_direction/results_mlp_calibration.json. Read-only wrt
weights: candidate and shipped files are never modified.
"""
import collections, hashlib, json, os, sys
import numpy as np
from scipy import sparse

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import calibration as CAL  # noqa: E402
from store_direction import cases  # noqa: E402
from store_direction.model import (P, StoreModel, build_X, compat,  # noqa: E402
                                   load_dev_main, spell_normalize)

CANDIDATE = os.path.join(ROOT, "experiments", "outputs",
                         "store_mlp_candidate_int8.npz")
OUT = os.path.join(ROOT, "store_direction",
                   "results_mlp_calibration.json")
TEMP_GRID = [0.05, 0.08, 0.1, 0.12, 0.15, 0.18, 0.22, 0.26, 0.3, 0.35,
             0.4, 0.5, 0.65, 0.8, 1.0, 1.3, 1.7, 2.2]


def sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def log_softmax(sc):
    sc = sc - sc.max(1, keepdims=True)
    return sc - np.log(np.exp(sc).sum(1, keepdims=True))


def conf_of(joint, temperature):
    flat = joint.reshape(joint.shape[0], -1)
    z = np.where(flat < -1e8, -1e9, flat / temperature)
    z = z - z.max(1, keepdims=True)
    pr = np.exp(z); pr /= pr.sum(1, keepdims=True)
    top2 = np.partition(pr, -2, axis=1)[:, -2:]
    return pr.max(1), top2.max(1) - top2.min(1)


def metrics(joint, correct, temperature):
    conf, margin = conf_of(joint, temperature)
    return {"temperature": temperature,
            "ece10": CAL.ece(conf, correct),
            "ece10_equal_mass": CAL.ece(conf, correct, equal_mass=True),
            "brier": CAL.brier(conf, correct),
            "nll": CAL.nll(conf, correct),
            "mean_conf": float(conf.mean()),
            "mean_conf_correct": float(conf[correct == 1].mean()),
            "mean_conf_wrong": float(conf[correct == 0].mean())
            if (correct == 0).any() else None,
            "mean_margin": float(margin.mean()),
            "precision_coverage": [
                {"threshold": t, "coverage": c, "precision": p}
                for t, c, p in CAL.precision_coverage(
                    conf, correct, (0.9, 0.95, 0.99))],
            "coverage_at_precision_0.95":
                CAL.coverage_at_precision(conf, correct, 0.95),
            "coverage_at_precision_0.99":
                CAL.coverage_at_precision(conf, correct, 0.99)}


def fit_temperature(joint, correct):
    scored = [(CAL.nll(conf_of(joint, t)[0], correct), t)
              for t in TEMP_GRID]
    return min(scored)[1]


def joint_and_correct(li, lc, alpha, compat_m, rows, intents, cats):
    joint = alpha * li[:, :, None] + lc[:, None, :] + compat_m[None]
    flat = joint.reshape(len(rows), -1).argmax(1)
    pi, pc = flat // len(cats), flat % len(cats)
    yi = np.array([intents.index(r["intent"]) for r in rows])
    yc = np.array([cats.index(r["category"]) for r in rows])
    return joint, ((pi == yi) & (pc == yc)).astype(int)


def mlp_logp(d, rows):
    dim = int(d["dim"])
    E = d["emb_Q"].astype(np.float32) * d["emb_scale"]
    W1 = d["W1_Q"].astype(np.float32) * d["W1_scale"]
    Wi = d["intent_Q"].astype(np.float32) * d["intent_scale"]
    Wc = d["cat_Q"].astype(np.float32) * d["cat_scale"]
    li, lc = [], []
    for s in range(0, len(rows), 512):  # chunked: bounded memory
        chunk = rows[s:s + 512]
        indptr, indices, data = [0], [], []
        for r in chunk:
            ids, vals = P.features(spell_normalize(r["text"]), dim)
            indices.extend(ids.tolist()); data.extend(vals.tolist())
            indptr.append(len(indices))
        X = sparse.csr_matrix(
            (np.array(data, np.float32), np.array(indices),
             np.array(indptr)), shape=(len(chunk), dim))
        h = np.tanh(np.asarray(X @ E) @ W1.T + d["b1"])
        li.append(log_softmax(h @ Wi.T + d["intent_b"]))
        lc.append(log_softmax(h @ Wc.T + d["cat_b"]))
    return np.vstack(li), np.vstack(lc)


def main():
    sets = {"dev": load_dev_main(), "heldout": cases.heldout_rows(),
            "unseen": cases.unseen_rows()}
    amb = cases.ambiguous_rows()
    d = np.load(CANDIDATE)
    intents = [str(x) for x in d["intents"]]
    cats = [str(x) for x in d["categories"]]
    compat_m = compat(intents, cats)
    v7 = StoreModel(os.path.join(ROOT, "store_model_v7_int8.npz"))
    assert intents == v7.intents and cats == v7.cats

    def v7_logp(rows):
        X = build_X(rows, v7.dim)
        return (log_softmax(np.asarray(X @ v7.Wi.T) + v7.bi),
                log_softmax(np.asarray(X @ v7.Wc.T) + v7.bc))

    models = {}
    for name, alpha, logp_fn in (
            ("mlp_candidate", float(d["alpha"]),
             lambda rows: mlp_logp(d, rows)),
            ("v7_linear", v7.alpha, v7_logp)):
        joints, corrects = {}, {}
        for s, rows in sets.items():
            li, lc = logp_fn(rows)
            joints[s], corrects[s] = joint_and_correct(
                li, lc, alpha, compat_m, rows, intents, cats)
        fitted_T = fit_temperature(joints["dev"], corrects["dev"])
        li, lc = logp_fn(amb)
        amb_joint = alpha * li[:, :, None] + lc[:, None, :] \
            + compat_m[None]
        amb_conf, amb_margin = conf_of(amb_joint, 0.35)
        amb_pi = amb_joint.reshape(len(amb), -1).argmax(1) // len(cats)
        models[name] = {
            "alpha": alpha, "dev_fitted_temperature": fitted_T,
            "sets": {s: {"n": len(sets[s]),
                         "combined_acc": float(corrects[s].mean()),
                         "legacy_T0.35": metrics(joints[s], corrects[s],
                                                 0.35),
                         "dev_fitted_T": metrics(joints[s], corrects[s],
                                                 fitted_T)}
                     for s in sets},
            "ambiguous_forced_choice": {
                "n": len(amb),
                "forced_intents": dict(collections.Counter(
                    intents[i] for i in amb_pi)),
                "mean_conf_T0.35": float(amb_conf.mean()),
                "mean_margin": float(amb_margin.mean()),
                "frac_conf_ge_0.9": float((amb_conf >= 0.9).mean())}}
        print(name, "alpha", alpha, "fitted T", fitted_T,
              {s: (round(models[name]["sets"][s]["combined_acc"], 4),
                   round(models[name]["sets"][s]["legacy_T0.35"]
                         ["ece10"], 4),
                   round(models[name]["sets"][s]["dev_fitted_T"]
                         ["ece10"], 4)) for s in sets}, flush=True)

    from size_manifest import manifest
    man = manifest()
    cand_bytes = os.path.getsize(CANDIDATE)
    out = {"candidate": os.path.relpath(CANDIDATE, ROOT),
           "candidate_bytes": cand_bytes,
           "candidate_sha256": sha(CANDIDATE),
           "size_budget": {
               "complete_assets_bytes": man["complete_assets_bytes"],
               "headroom_bytes": man["headroom_bytes"],
               "note": "candidate npz is not the shipped TMDL2 format; "
                       "compare raw int8 payload in results_mlp.json. "
                       "Replacing store_v3.tmdl2 (216,310 B) with the "
                       "candidate file would leave headroom "
                       f"{man['headroom_bytes'] + 216310 - cand_bytes} B "
                       "before any Kotlin/format overhead."},
           "models": models}
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("wrote", OUT, "candidate bytes", cand_bytes)


if __name__ == "__main__":
    main()
