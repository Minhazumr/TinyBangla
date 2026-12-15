#!/usr/bin/env python3
"""Build spelling-noise slices from held-out v2 test rows (deterministic) and
evaluate existing v2 personal+store int8 models: raw vs normalize-before-model,
per noise level x language. No retraining, no modification outside spelling/.

Held-out rows regenerated exactly as train_v2.py main():
  personal P.gen(600, P.TEST_T, 777); store relabel(S.gen_store(450, S.TEST_T, 999))
Clean-slice combined accuracy is asserted against results_v2.json.
"""
import gzip, hashlib, json, os, re, sys
from functools import lru_cache

import numpy as np
from scipy import sparse

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
from experiments import train as P          # noqa: E402
from experiments import train_store as S    # noqa: E402
from noise import apply_noise, LEVELS  # noqa: E402
from normalize import normalize  # noqa: E402

LANGS = ["en", "bn", "bl"]


@lru_cache(maxsize=None)
def _hash(feat, dim):
    return int(hashlib.md5(feat.encode()).hexdigest()[:8], 16) % dim


def features(text, dim):
    """Identical to train.features, with cached hashing (asserted in main)."""
    s = " " + re.sub(r"\s+", " ", text.lower().strip()) + " "
    s = re.sub(r"[0-9০-৯,]+", "#", s)
    feats = [s[i:i + n] for n in (2, 3, 4, 5, 6) for i in range(len(s) - n + 1)]
    words = s.split()
    feats += words + [words[i] + " " + words[i + 1] for i in range(len(words) - 1)]
    idx = {}
    for f in feats:
        h = _hash(f, dim)
        idx[h] = idx.get(h, 0) + 1.0
    ids = np.array(sorted(idx), dtype=np.int64)
    vals = np.array([idx[i] for i in ids], dtype=np.float32)
    vals /= np.linalg.norm(vals)
    return ids, vals


def load_model(path):
    d = np.load(path)
    return {"dim": int(d["dim"]), "intents": [str(x) for x in d["intents"]],
            "cats": [str(x) for x in d["categories"]],
            "Wi": d["intent_Q"].astype(np.float32) * d["intent_scale"], "bi": d["intent_b"],
            "Wc": d["cat_Q"].astype(np.float32) * d["cat_scale"], "bc": d["cat_b"]}


def compat_personal(intents, cats):
    c = np.full((len(intents), len(cats)), -1e9, np.float32)
    for ci, cat in enumerate(cats):
        ii = 0 if cat in P.EXP_CATS else 1 if cat in P.INC_CATS else 2 if cat == "transfer" else 3
        c[ii, ci] = 0
    return c


def compat_store(intents, cats):
    c = np.full((len(intents), len(cats)), -1e9, np.float32)
    for ci, cat in enumerate(cats):
        allowed = [0, 1, 2, 6] if cat in S.PRODUCTS else [5] if cat in S.EXPENSE_CATS \
            else [3] if cat == "due_account" else [4]
        for ii in allowed:
            c[ii, ci] = 0
    return c


def predict(model, compat, texts):
    dim = model["dim"]
    indptr, indices, data = [0], [], []
    for t in texts:
        ids, vals = features(t, dim)
        indices.extend(ids.tolist()); data.extend(vals.tolist())
        indptr.append(len(indices))
    X = sparse.csr_matrix((np.array(data, np.float32), np.array(indices),
                           np.array(indptr)), shape=(len(texts), dim))
    def logscores(W, b):
        sc = np.asarray(X @ W.T) + b
        sc = sc - sc.max(1, keepdims=True)
        return sc - np.log(np.exp(sc).sum(1, keepdims=True))
    joint = logscores(model["Wi"], model["bi"])[:, :, None] \
        + logscores(model["Wc"], model["bc"])[:, None, :] + compat[None]
    flat = np.argmax(joint.reshape(len(texts), -1), axis=1)
    return flat // len(model["cats"]), flat % len(model["cats"])


def metrics(model, rows, pi, pc):
    yi = np.array([model["intents"].index(r["intent"]) for r in rows])
    yc = np.array([model["cats"].index(r["category"]) for r in rows])
    ok_i, ok_c = pi == yi, pc == yc
    out = {"n": len(rows), "intent": float(ok_i.mean()),
           "category": float(ok_c.mean()), "combined": float((ok_i & ok_c).mean()),
           "per_lang": {}}
    for lang in LANGS:
        m = np.array([r["lang"] == lang for r in rows])
        out["per_lang"][lang] = {"n": int(m.sum()), "intent": float(ok_i[m].mean()),
                                 "category": float(ok_c[m].mean()),
                                 "combined": float((ok_i[m] & ok_c[m]).mean())}
    return out


def main():
    # feature-equivalence sanity vs train.features
    for t in ["bajar e khoroc 500 tk", "দোকানে বিক্রি ১০০০ টাকা", "[MODE=STORE] dhare bkri 250"]:
        a_ids, a_vals = P.features(t, 106496)
        b_ids, b_vals = features(t, 106496)
        assert (a_ids == b_ids).all() and np.allclose(a_vals, b_vals), t

    personal_rows = P.gen(600, P.TEST_T, 777)
    store_rows = S.gen_store(450, S.TEST_T, 999)
    for r in store_rows:  # train_v2 relabel_store
        if r["intent"] == "due":
            r["category"] = "due_account"
        if r["intent"] == "payment_received":
            r["category"] = "payment_account"

    modes = {
        "personal": (personal_rows, load_model(os.path.join(ROOT, "personal_model_v2_int8.npz")),
                     compat_personal),
        "store": (store_rows, load_model(os.path.join(ROOT, "store_model_v2_int8.npz")),
                  compat_store),
    }
    expected = json.load(open(os.path.join(ROOT, "results_v2.json")))

    results = {"setup": {
        "test_rows": {"personal": len(personal_rows), "store": len(store_rows)},
        "levels": LEVELS, "models": ["personal_model_v2_int8.npz", "store_model_v2_int8.npz"],
        "note": "clean test rows already contain train.py noise() light variants; "
                "digits and [MODE=STORE] never corrupted"},
        "modes": {}}
    examples = {}
    slice_path = os.path.join(HERE, "slices.jsonl.gz")
    with gzip.open(slice_path, "wt", encoding="utf-8") as sf:
        for mode, (rows, model, compat_fn) in modes.items():
            compat = compat_fn(model["intents"], model["cats"])
            results["modes"][mode] = {}
            examples[mode] = {}
            for level in ["clean", "light", "medium", "heavy"]:
                if level == "clean":
                    texts = [r["text"] for r in rows]
                else:
                    texts = [apply_noise(r["text"], r["lang"], level, mode=mode, index=i)
                             for i, r in enumerate(rows)]
                    for r, t in zip(rows, texts):
                        sf.write(json.dumps({"mode": mode, "level": level, "lang": r["lang"],
                                             "intent": r["intent"], "category": r["category"],
                                             "clean_text": r["text"], "noisy_text": t},
                                            ensure_ascii=False) + "\n")
                norm_texts = [normalize(t) for t in texts]
                entry = {
                    "changed_frac": float(np.mean([a != b for a, b in zip(texts, [r["text"] for r in rows])])),
                    "norm_changed_frac": float(np.mean([a != b for a, b in zip(norm_texts, texts)])),
                }
                for variant, ts in [("raw", texts), ("normalized", norm_texts)]:
                    pi, pc = predict(model, compat, ts)
                    entry[variant] = metrics(model, rows, pi, pc)
                entry["delta_combined_norm_minus_raw"] = \
                    entry["normalized"]["combined"] - entry["raw"]["combined"]
                entry["delta_per_lang_combined"] = {
                    lang: entry["normalized"]["per_lang"][lang]["combined"]
                    - entry["raw"]["per_lang"][lang]["combined"] for lang in LANGS}
                results["modes"][mode][level] = entry
                if level == "clean":
                    exp = expected[mode]["combined_acc"]
                    assert abs(entry["raw"]["combined"] - exp) < 1e-9, (mode, entry["raw"], exp)
                    print(f"{mode} clean combined {entry['raw']['combined']:.4f} == results_v2 {exp:.4f} OK")
                # a few examples per level/lang (first changed rows)
                ex = []
                seen = set()
                for r, t, nt in zip(rows, texts, norm_texts):
                    if r["lang"] not in seen and t != r["text"]:
                        seen.add(r["lang"])
                        ex.append({"lang": r["lang"], "intent": r["intent"],
                                   "category": r["category"], "clean": r["text"],
                                   "noisy": t, "normalized": nt})
                    if len(seen) == 3:
                        break
                examples[mode][level] = ex
                print(mode, level,
                      f"changed={entry['changed_frac']:.3f}",
                      f"raw={entry['raw']['combined']:.4f}",
                      f"norm={entry['normalized']['combined']:.4f}",
                      f"delta={entry['delta_combined_norm_minus_raw']:+.4f}",
                      {l: round(entry['raw']['per_lang'][l]['combined'], 4) for l in LANGS},
                      "->",
                      {l: round(entry['normalized']['per_lang'][l]['combined'], 4) for l in LANGS})
    results["examples"] = examples
    with open(os.path.join(HERE, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=1)
    print("wrote", slice_path, "and results.json")


if __name__ == "__main__":
    main()
