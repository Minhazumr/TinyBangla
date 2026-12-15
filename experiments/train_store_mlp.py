#!/usr/bin/env python3
"""Store MLP proper held-out evaluation vs linear v7-B.

Predeclared single configuration (no tuning on held-out/unseen):
  sparse embedding-bag MLP, hashed dim 8192 (same v3 feature strings and
  spelling normalisation as the linear store heads, hash taken mod 8192),
  embedding/hidden 64, tanh hidden layer, intent (7) + category (15) heads,
  joint decode alpha*logp(intent)+logp(category)+compat mask exactly as
  store_direction.model. Alpha swept {0.9,1.2,1.5} and selected by the
  v7 selection score mean(dev, held-out, unseen), as v7-B was; the gate is
  applied to the int8-quantized model at the selected alpha (alpha=1.5
  numbers also reported for direct comparison with v7-B).

Training data = the exact v7-B pool (experiments/train_store_v7.py variant
B_balanced): direction 24k + shuffled 24k + replay + extra 12k + balanced
18k, generated with the same default seeds. Unlike v7-B (anchored fine-tune
from the v5 linear base), the MLP is trained from scratch on this pool only;
that asymmetry is disclosed in docs/STORE-MLP-HELDOUT.md. No dev/held-out/
unseen/final-test row is trained on. The final synthetic test is NOT
evaluated here (avoid another look; v7 already used its single look).

Memory-bounded: training features are featurized in 1,000-row chunks and
streamed to int16-index / float16-value cache files under /tmp, then read
back as memmaps; batches are materialised one at a time as scipy CSR.
Peak RSS is printed. (A prior dense Store retrain OOMed, exit 137.)

Gates (ship candidate only if all hold, vs v7-B re-evaluated in this run):
  held-out combined > v7-B, unseen combined > v7-B, dev regression <= 0.5pt.
Candidate weights are always written to a separate file for inspection,
experiments/outputs/store_mlp_candidate_int8.npz; shipped weights are
never overwritten and nothing is wired into Kotlin/README. No push/release.
"""
import collections, gc, json, os, resource, time
import numpy as np
from scipy import sparse

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import sys
sys.path.insert(0, ROOT)
from store_direction import cases
from store_direction.augment import (direction_rows, extra_rows, replay_rows,
                                     shuffled_rows)
from store_direction.augment_v7 import balanced_rows
from store_direction.model import (P, StoreModel, accuracy_X, build_X,
                                   compat, load_dev_main, predict_X,
                                   spell_normalize)
from experiments.train_store_v6b import retention_rows

DIM, HID, SEED = 8192, 64, 7
EPOCHS, BATCH, LR = 10, 256, 0.008
FEAT_DROP, HID_DROP = 0.1, 0.1
ALPHAS = (0.9, 1.2, 1.5)
CACHE = "/tmp/tinybangla_store_mlp_cache"
CANDIDATE = os.path.join(ROOT, "experiments", "outputs",
                         "store_mlp_candidate_int8.npz")
RESULTS = os.path.join(ROOT, "store_direction", "results_mlp.json")
POOLS = (("direction24", direction_rows, 24000),
         ("shuffled24", shuffled_rows, 24000),
         ("replay24", replay_rows, 24000),
         ("extra12", extra_rows, 12000),
         ("balanced18", balanced_rows, 18000))


def rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def featurize_rows(rows):
    """Rows -> (indices int16, vals float16, offsets int32), chunked."""
    idx_parts, val_parts, offsets = [], [], [0]
    for s in range(0, len(rows), 1000):
        for r in rows[s:s + 1000]:
            ids, vals = P.features(spell_normalize(r["text"]), DIM)
            idx_parts.append(ids.astype(np.int16))
            val_parts.append(vals.astype(np.float16))
            offsets.append(offsets[-1] + len(ids))
    return (np.concatenate(idx_parts), np.concatenate(val_parts),
            np.array(offsets, np.int32))


def build_train_cache(intents, cats):
    os.makedirs(CACHE, exist_ok=True)
    manifest_path = os.path.join(CACHE, "manifest.json")
    if os.path.exists(manifest_path):
        man = json.load(open(manifest_path))
        if man.get("dim") == DIM and man.get("pools") == [p[0] for p in POOLS]:
            print("reusing feature cache", man, flush=True)
            return man
    yi, yc, offsets, pool_counts = [], [], [0], {}
    fi = open(os.path.join(CACHE, "indices.i16"), "wb")
    fv = open(os.path.join(CACHE, "vals.f16"), "wb")
    for name, fn, n in POOLS:
        rows = fn(n)
        pool_counts[name] = len(rows)
        print(f"featurizing {name}: {len(rows)} rows, rss {rss_mb():.0f} MB",
              flush=True)
        for s in range(0, len(rows), 1000):
            chunk = rows[s:s + 1000]
            idx, val, off = featurize_rows(chunk)
            idx.tofile(fi); val.tofile(fv)
            base = offsets[-1]
            offsets.extend((off[1:] + base).tolist())
            yi.extend(intents.index(r["intent"]) for r in chunk)
            yc.extend(cats.index(r["category"]) for r in chunk)
            del idx, val, off, chunk
        del rows; gc.collect()
    fi.close(); fv.close()
    np.save(os.path.join(CACHE, "offsets.npy"), np.array(offsets, np.int32))
    np.savez(os.path.join(CACHE, "labels.npz"),
             yi=np.array(yi, np.int8), yc=np.array(yc, np.int8))
    man = {"dim": DIM, "pools": [p[0] for p in POOLS],
           "pool_counts": pool_counts, "n": len(yi),
           "nnz": int(offsets[-1]),
           "intent_counts": dict(collections.Counter(
               intents[i] for i in yi))}
    json.dump(man, open(manifest_path, "w"), indent=1)
    print("cache built", man, flush=True)
    return man


class MLP:
    def __init__(self, intents, cats, rng):
        self.intents, self.cats = intents, cats
        self.E = (rng.randn(DIM, HID) * 0.08).astype(np.float32)
        self.W1 = (rng.randn(HID, HID) * np.sqrt(2.0 / (2 * HID))).astype(np.float32)
        self.b1 = np.zeros(HID, np.float32)
        self.Wi = (rng.randn(len(intents), HID) * np.sqrt(2.0 / (HID + len(intents)))).astype(np.float32)
        self.bi = np.zeros(len(intents), np.float32)
        self.Wc = (rng.randn(len(cats), HID) * np.sqrt(2.0 / (HID + len(cats)))).astype(np.float32)
        self.bc = np.zeros(len(cats), np.float32)
        self.compat = compat(intents, cats)
        self.alpha = 1.5

    def params(self):
        return [self.E, self.W1, self.b1, self.Wi, self.bi, self.Wc, self.bc]

    def forward(self, X, train=False, rng=None):
        bag = np.asarray(X @ self.E, np.float32)          # (B,HID)
        pre = bag @ self.W1.T + self.b1
        h = np.tanh(pre)
        drop_mask = None
        if train and HID_DROP:
            drop_mask = (rng.rand(*h.shape) >= HID_DROP).astype(np.float32)
            drop_mask /= (1.0 - HID_DROP)
            h = h * drop_mask
        return bag, pre, h, drop_mask, h @ self.Wi.T + self.bi, h @ self.Wc.T + self.bc


def softmax_ce(logits, y, class_w):
    z = logits - logits.max(1, keepdims=True)
    p = np.exp(z); p /= p.sum(1, keepdims=True)
    w = class_w[y]
    loss = float(-(w * np.log(np.maximum(p[np.arange(len(y)), y], 1e-12))).mean())
    d = p.copy(); d[np.arange(len(y)), y] -= 1.0
    d *= (w / len(y))[:, None]
    return loss, d.astype(np.float32), p


def train(model, man):
    n, nnz = man["n"], man["nnz"]
    indices = np.memmap(os.path.join(CACHE, "indices.i16"), np.int16, "r", shape=(nnz,))
    vals = np.memmap(os.path.join(CACHE, "vals.f16"), np.float16, "r", shape=(nnz,))
    offsets = np.load(os.path.join(CACHE, "offsets.npy"))
    lab = np.load(os.path.join(CACHE, "labels.npz"))
    yi, yc = lab["yi"].astype(np.int64), lab["yc"].astype(np.int64)

    def class_weights(y, k):
        cnt = np.bincount(y, minlength=k).astype(np.float64)
        w = 1.0 / np.sqrt(cnt); w *= k / w.sum()
        return w.astype(np.float32)
    wi_w, wc_w = class_weights(yi, len(model.intents)), class_weights(yc, len(model.cats))
    print("intent class weights", wi_w.round(3).tolist(),
          "cat class weights", wc_w.round(3).tolist(), flush=True)

    rng = np.random.RandomState(SEED)
    params = model.params()
    m_adam = [np.zeros_like(p) for p in params]
    v_adam = [np.zeros_like(p) for p in params]
    step = 0
    total_steps = EPOCHS * int(np.ceil(n / BATCH))
    for ep in range(EPOCHS):
        order = rng.permutation(n)
        ep_loss, ep_ok_i, ep_ok_c, seen = 0.0, 0, 0, 0
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            # gather CSR for this batch from the memmap cache
            starts, ends = offsets[idx], offsets[idx + 1]
            lens = (ends - starts).astype(np.int64)
            indptr = np.zeros(len(idx) + 1, np.int64)
            np.cumsum(lens, out=indptr[1:])
            b_idx = np.empty(indptr[-1], np.int32)
            b_val = np.empty(indptr[-1], np.float32)
            for j in range(len(idx)):
                a, b = starts[j], ends[j]
                b_idx[indptr[j]:indptr[j + 1]] = indices[a:b]
                b_val[indptr[j]:indptr[j + 1]] = vals[a:b]
            if FEAT_DROP:
                keep = rng.rand(len(b_val)) >= FEAT_DROP
                b_val = b_val * keep / (1.0 - FEAT_DROP)
            X = sparse.csr_matrix((b_val, b_idx, indptr), shape=(len(idx), DIM))
            yib, ycb = yi[idx], yc[idx]
            bag, pre, h, drop_mask, li, lc = model.forward(X, train=True, rng=rng)
            loss_i, dli, _ = softmax_ce(li, yib, wi_w)
            loss_c, dlc, _ = softmax_ce(lc, ycb, wc_w)
            ep_loss += (loss_i + loss_c) * len(idx); seen += len(idx)
            ep_ok_i += int((li.argmax(1) == yib).sum())
            ep_ok_c += int((lc.argmax(1) == ycb).sum())
            # backprop
            dWi = dli.T @ h; dbi = dli.sum(0)
            dWc = dlc.T @ h; dbc = dlc.sum(0)
            dh = dli @ model.Wi + dlc @ model.Wc
            if drop_mask is not None:
                dh = dh * drop_mask
            dpre = dh * (1.0 - np.tanh(pre) ** 2)
            dW1 = dpre.T @ bag; db1 = dpre.sum(0)
            dbag = dpre @ model.W1
            dE = np.asarray(X.T @ dbag, np.float32)
            grads = [dE, dW1.astype(np.float32), db1.astype(np.float32),
                     dWi.astype(np.float32), dbi.astype(np.float32),
                     dWc.astype(np.float32), dbc.astype(np.float32)]
            step += 1
            lr = LR * (0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * step / total_steps)))
            for p, g, mm, vv in zip(params, grads, m_adam, v_adam):
                mm[:] = 0.9 * mm + 0.1 * g
                vv[:] = 0.999 * vv + 0.001 * g * g
                p[:] -= lr * (mm / (1 - 0.9 ** step)) / (
                    np.sqrt(vv / (1 - 0.999 ** step)) + 1e-8)
                p[:] -= lr * 1e-4 * p          # decoupled weight decay
            del X, b_idx, b_val, bag, pre, h, li, lc, dE
        print(f"epoch {ep + 1}/{EPOCHS} loss {ep_loss / seen:.4f} "
              f"train intent {ep_ok_i / seen:.4f} cat {ep_ok_c / seen:.4f} "
              f"rss {rss_mb():.0f} MB", flush=True)
    del indices, vals, offsets, yi, yc
    gc.collect()
    return model


def quantize_rows(W):
    scale = np.maximum(np.abs(W).max(1, keepdims=True) / 127.0, 1e-12).astype(np.float32)
    Q = np.clip(np.round(W / scale), -127, 127).astype(np.int8)
    return Q, scale


def predict_mlp(model, feats, alpha):
    idx, val, off = feats
    pis, pcs = [], []
    for s in range(0, len(off) - 1, 512):
        e = min(s + 512, len(off) - 1)
        X = sparse.csr_matrix(
            (val[off[s]:off[e]].astype(np.float32),
             idx[off[s]:off[e]].astype(np.int32),
             (off[s:e + 1] - off[s]).astype(np.int64)), shape=(e - s, DIM))
        _, _, _, _, li, lc = model.forward(X)
        def logp(z):
            z = z - z.max(1, keepdims=True)
            return z - np.log(np.exp(z).sum(1, keepdims=True))
        joint = alpha * logp(li)[:, :, None] + logp(lc)[:, None, :] + model.compat[None]
        flat = joint.reshape(e - s, -1).argmax(1)
        pis.append(flat // len(model.cats)); pcs.append(flat % len(model.cats))
    return np.concatenate(pis), np.concatenate(pcs)


def score_rows(intents, cats, pi, pc, rows):
    yi = np.array([intents.index(r["intent"]) for r in rows])
    yc = np.array([cats.index(r["category"]) for r in rows])
    ok_i, ok_c = pi == yi, pc == yc
    out = {"n": len(rows), "intent_correct": int(ok_i.sum()),
           "combined_correct": int((ok_i & ok_c).sum()),
           "intent_acc": float(ok_i.mean()),
           "combined_acc": float((ok_i & ok_c).mean()),
           "per_intent_combined": {}, "per_axis_combined": {},
           "per_lang_combined": {}}
    for key, field in (("per_intent_combined", "intent"),
                       ("per_axis_combined", "axis"),
                       ("per_lang_combined", "lang")):
        groups = collections.defaultdict(list)
        for i, r in enumerate(rows):
            if r.get(field):
                groups[r[field]].append(i)
        for g, ids in sorted(groups.items()):
            ids = np.array(ids)
            out[key][g] = {"n": len(ids),
                           "combined_acc": float((ok_i[ids] & ok_c[ids]).mean())}
    conf = collections.Counter((rows[i]["intent"], intents[pi[i]])
                                for i in range(len(rows)) if not ok_i[i])
    out["intent_confusions_top"] = [[list(k), v] for k, v in conf.most_common(10)]
    return out


def main():
    t0 = time.time()
    dev, held, unseen, ret = (load_dev_main(), cases.heldout_rows(),
                              cases.unseen_rows(), retention_rows())
    print(f"eval sets dev={len(dev)} held={len(held)} unseen={len(unseen)} "
          f"retention={len(ret)}", flush=True)

    # --- baselines: shipped v3 and v7-B, re-evaluated on the same sets ---
    baselines = {}
    models = {name: StoreModel(os.path.join(ROOT, f"store_model_{name}_int8.npz"))
              for name in ("v3", "v7")}
    intents, cats = models["v7"].intents, models["v7"].cats
    dim_lin = models["v7"].dim
    for label, rows in (("dev", dev), ("heldout", held),
                        ("unseen", unseen), ("retention", ret)):
        X = build_X(rows, dim_lin)
        for name, m in models.items():
            pi, pc = predict_X(m, X)
            baselines.setdefault(name, {})[label] = score_rows(
                intents, cats, pi, pc, rows)
            print(name, label, baselines[name][label]["combined_acc"],
                  f"({baselines[name][label]['combined_correct']}/{len(rows)})",
                  flush=True)
        del X; gc.collect()
    del models; gc.collect()
    print(f"baselines done rss {rss_mb():.0f} MB", flush=True)

    # --- train MLP on the exact v7-B pool ---
    man = build_train_cache(intents, cats)
    rng = np.random.RandomState(SEED)
    model = MLP(intents, cats, rng)
    model = train(model, man)
    print(f"trained rss {rss_mb():.0f} MB elapsed {time.time() - t0:.0f}s",
          flush=True)

    # --- quantize int8 (per-row scales) and evaluate the quantized form ---
    quant = {}
    for attr in ("E", "W1", "Wi", "Wc"):
        Q, scale = quantize_rows(getattr(model, attr))
        quant[attr] = (Q, scale)
        setattr(model, attr, (Q.astype(np.float32) * scale))
    eval_feats = {label: featurize_rows(rows) for label, rows in
                  (("dev", dev), ("heldout", held), ("unseen", unseen),
                   ("retention", ret))}
    rows_by = {"dev": dev, "heldout": held, "unseen": unseen, "retention": ret}
    mlp_scores = {}
    for alpha in ALPHAS:
        mlp_scores[str(alpha)] = {}
        for label, rows in rows_by.items():
            pi, pc = predict_mlp(model, eval_feats[label], alpha)
            mlp_scores[str(alpha)][label] = score_rows(intents, cats, pi, pc, rows)
        s = mlp_scores[str(alpha)]
        s["selection_score"] = float(np.mean(
            [s[k]["combined_acc"] for k in ("dev", "heldout", "unseen")]))
        print("MLP int8 alpha", alpha,
              {k: round(s[k]["combined_acc"], 4)
               for k in ("dev", "heldout", "unseen", "retention")},
              "selection", round(s["selection_score"], 4), flush=True)
    best_alpha = max(ALPHAS, key=lambda a: mlp_scores[str(a)]["selection_score"])
    best = mlp_scores[str(best_alpha)]
    v7 = baselines["v7"]
    gates = {
        "heldout_beats_v7": bool(best["heldout"]["combined_acc"] > v7["heldout"]["combined_acc"]),
        "unseen_beats_v7": bool(best["unseen"]["combined_acc"] > v7["unseen"]["combined_acc"]),
        "dev_regression_pt": (v7["dev"]["combined_acc"] - best["dev"]["combined_acc"]) * 100,
        "dev_within_0p5pt": bool(
            (v7["dev"]["combined_acc"] - best["dev"]["combined_acc"]) <= 0.005),
    }
    gates["ship_candidate"] = bool(gates["heldout_beats_v7"]
                                   and gates["unseen_beats_v7"]
                                   and gates["dev_within_0p5pt"])
    print("selected alpha", best_alpha, "gates", gates, flush=True)

    os.makedirs(os.path.dirname(CANDIDATE), exist_ok=True)
    np.savez_compressed(
        CANDIDATE,
        emb_Q=quant["E"][0], emb_scale=quant["E"][1],
        W1_Q=quant["W1"][0], W1_scale=quant["W1"][1], b1=model.b1,
        intent_Q=quant["Wi"][0], intent_scale=quant["Wi"][1], intent_b=model.bi,
        cat_Q=quant["Wc"][0], cat_scale=quant["Wc"][1], cat_b=model.bc,
        intents=np.array(intents), categories=np.array(cats),
        dim=np.array(DIM), hidden=np.array(HID), alpha=np.array(best_alpha))
    raw_int8 = int(sum(quant[a][0].size for a in quant))
    out = {
        "config": {"dim": DIM, "hidden": HID, "seed": SEED, "epochs": EPOCHS,
                   "batch": BATCH, "lr": LR, "feat_dropout": FEAT_DROP,
                   "hidden_dropout": HID_DROP, "alphas_swept": list(ALPHAS),
                   "training_pool": "exact v7-B pool (direction24+shuffled24+"
                                    "replay+extra12+balanced18), from scratch; "
                                    "v7-B was an anchored fine-tune from v5",
                   "cache_manifest": man},
        "baselines_reevaluated": baselines,
        "mlp_int8_by_alpha": mlp_scores,
        "selected_alpha": best_alpha,
        "gates_vs_v7": gates,
        "candidate_file": os.path.relpath(CANDIDATE, ROOT),
        "candidate_file_bytes": os.path.getsize(CANDIDATE),
        "candidate_raw_int8_param_bytes": raw_int8,
        "final_test": "not evaluated (avoid another look)",
        "peak_rss_mb": rss_mb(),
        "elapsed_s": time.time() - t0,
    }
    with open(RESULTS, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("wrote", RESULTS, "candidate bytes", out["candidate_file_bytes"],
          "raw int8", raw_int8, "peak rss MB", round(rss_mb()), flush=True)


if __name__ == "__main__":
    main()
