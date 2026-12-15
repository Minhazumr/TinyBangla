#!/usr/bin/env python3
"""TinyBangla store head: huge synthetic scaling / plateau curve.

Predeclared protocol (fixed before any stage was trained):
- Base + recipe = v7-B exactly: anchored Adam fine-tune from
  store_model_v5_int8.npz, epochs=6, lr=0.02, anchor=1e-4, batch=512,
  finetune seed=7, int8 re-quantized, evaluated in quantized form.
  Alpha swept {0.9, 1.2, 1.5}; selection = mean combined accuracy on
  dev-main (5,292) + held-out direction (684) + unseen synonyms (144),
  the v7 selection rule. All three are validation (contaminated by prior
  tuning / class-level design; see docs/STORE-V7.md), not blind.
  Alpha=1.5 numbers are also reported per stage for a fixed-alpha curve.
- Data: nested cumulative stages ~150k / 300k / 600k / 1.2M rows.
  Each 37,500-row round (new seeds, never the v7 default seeds) is:
    direction 7,500 + shuffled 3,750 + replay ~7,497 + extra 3,000
    + balanced_v7 6,000 + compositional_store 6,000
    + spelling-noised direction copies 3,750 (light/medium/heavy cycle)
  Rounds are shuffled internally; stage k is a superset of stage k-1.
  Each stage retrains from the v5 base (not continued), so the only
  variable across stages is data scale (examples-seen = 6*N per head).
  No dev/held-out/unseen/final-test template or unseen-synonym token is
  trained on (same generators as v7 + compositional/spelling train-side).
- Memory-bounded exact dedup: rows whose spell-normalized, lowercased,
  digit-masked text + intent + category are identical have identical
  hashed features (that is exactly the feature function's input), so
  features are built once per unique row and training batches index the
  unique CSR by per-row unique-id, preserving duplicate multiplicity and
  the exact batch composition/order of the non-deduped trainer.
  Fast featurizer = same feature strings, md5 hash cached per distinct
  string; parity vs store_direction.model.P.features asserted exact
  (ids and vals) on a sample of uniques spanning all stages.
  Adam update is the algebraically identical in-place form; verified
  against experiments.train_store_v6.finetune on a 24k pool (identical
  int8 Q for both heads) before this run.
- Gates vs v7-B re-evaluated in this run (today's preprocessing):
  held-out >, unseen >, dev regression <= 0.5 pt, retention >= 99%.
  Recorded v7-B numbers also reported.
- Final synthetic test (9,450): evaluated ONLY if some stage passes all
  gates, once, for the best-selection passing stage, after selection.
  Prior looks: 5 overall through v8 (docs/STORE-V8.md); MLP run took
  none. If no stage passes, no look is taken.
- Outputs: experiments/outputs/huge_store_<stage>_int8.npz per stage,
  experiments/outputs/huge_store_results.json checkpointed after every
  stage, docs/HUGE-STORE-SCALING.md written by hand from the results.
  Shipped weights (store_model_*.npz root, kotlin/assets) are never
  overwritten; their sha256 are checked before/after. No push.
"""
import collections, copy, gc, hashlib, json, os, random, re, resource, sys, time
import numpy as np
from scipy import sparse

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "spelling"))
from store_direction import cases                                   # noqa: E402
from store_direction.augment import (direction_rows, extra_rows,    # noqa: E402
                                     replay_rows, shuffled_rows)
from store_direction.augment_v7 import balanced_rows                # noqa: E402
from store_direction.model import (P, StoreModel, accuracy_X,       # noqa: E402
                                   build_X, evaluate, load_dev_main,
                                   load_store_test, spell_normalize)
from experiments.train_store_v6b import retention_rows              # noqa: E402
from experiments.train_v4 import compositional_store                # noqa: E402
from noise import apply_noise                                       # noqa: E402
import calibration as CAL                                           # noqa: E402

OUT_DIR = os.path.join(ROOT, "experiments", "outputs")
RESULTS = os.path.join(OUT_DIR, "huge_store_results.json")
STAGES = [(4, "150k"), (8, "300k"), (16, "600k"), (32, "1200k")]  # rounds, label
ALPHAS = (0.9, 1.2, 1.5)
TEMP_GRID = [0.05, 0.08, 0.1, 0.12, 0.15, 0.18, 0.22, 0.26, 0.3, 0.35,
             0.4, 0.5, 0.65, 0.8, 1.0, 1.3, 1.7, 2.2]
PROTECTED = ["store_model_v3_int8.npz", "store_model_v5_int8.npz",
             "store_model_v7_int8.npz", "store_model_v8_int8.npz",
             os.path.join("kotlin", "assets", "model", "store_v3.tmdl2"),
             os.path.join("kotlin", "assets", "model", "store_v3.bin")]


def sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


# ---- fast featurizer: identical feature strings, cached md5 hash ----
_hash_cache = {}


def fast_features(norm_text, dim):
    """norm_text must already be spell_normalize()d. Returns exactly
    P.features(norm_text, dim) (asserted on samples by caller)."""
    s = " " + re.sub(r"\s+", " ", norm_text.lower().strip()) + " "
    s = re.sub(r"[0-9০-৯,]+", "#", s)
    feats = []
    for n in (2, 3, 4, 5, 6):
        feats += [s[i:i + n] for i in range(len(s) - n + 1)]
    words = s.split()
    feats += words + [words[i] + " " + words[i + 1]
                      for i in range(len(words) - 1)]
    for w in words:
        if len(w) >= 4:
            feats.append("suf3=" + w[-3:]); feats.append("suf4=" + w[-4:])
            feats.append("pre3=" + w[:3])
        if any("\u0980" <= ch <= "\u09ff" for ch in w):
            feats.append("shape=bn")
        elif w.isalpha():
            feats.append("shape=lat")
    if words:
        feats.append("first=" + words[0]); feats.append("last=" + words[-1])
    idx = {}
    cache = _hash_cache
    for f in feats:
        h = cache.get(f)
        if h is None:
            h = int(hashlib.md5(f.encode()).hexdigest()[:8], 16) % dim
            cache[f] = h
        idx[h] = idx.get(h, 0) + 1.0
    ids = np.array(sorted(idx), dtype=np.int64)
    vals = np.array([idx[i] for i in ids], dtype=np.float32)
    vals /= np.linalg.norm(vals)
    return ids, vals


def dedup_key(norm_text, intent, category):
    s = re.sub(r"[0-9০-৯,]+", "#", norm_text.lower())
    s = re.sub(r"\s+", " ", s).strip()
    return (s, intent, category)


class Pool:
    """Cumulative nested pool with exact-feature dedup."""

    def __init__(self, dim, intents, cats):
        self.dim, self.intents, self.cats = dim, intents, cats
        self.key2uid = {}
        self.uid_chunks, self.yi_chunks, self.yc_chunks = [], [], []
        self.idx_chunks, self.val_chunks, self.offsets = [], [], [0]
        self.n_rows = 0
        self.source_counts = collections.Counter()
        self.intent_counts = collections.Counter()
        self.parity_checked = 0

    @property
    def n_unique(self):
        return len(self.key2uid)

    def add_rows(self, rows, source):
        uids = np.empty(len(rows), np.int32)
        new_idx, new_val = [], []
        for i, r in enumerate(rows):
            norm = spell_normalize(r["text"])
            key = dedup_key(norm, r["intent"], r["category"])
            uid = self.key2uid.get(key)
            if uid is None:
                uid = len(self.key2uid)
                self.key2uid[key] = uid
                ids, vals = fast_features(norm, self.dim)
                if uid < 300 or uid % 997 == 0:  # parity sample, all stages
                    a_ids, a_vals = P.features(norm, self.dim)
                    assert np.array_equal(ids, a_ids) and \
                        np.array_equal(vals, a_vals), f"parity fail uid={uid}"
                    self.parity_checked += 1
                new_idx.append(ids.astype(np.int32)); new_val.append(vals)
                self.offsets.append(self.offsets[-1] + len(ids))
            uids[i] = uid
        if new_idx:
            self.idx_chunks.append(np.concatenate(new_idx))
            self.val_chunks.append(np.concatenate(new_val))
        self.uid_chunks.append(uids)
        self.yi_chunks.append(np.array(
            [self.intents.index(r["intent"]) for r in rows], np.int8))
        self.yc_chunks.append(np.array(
            [self.cats.index(r["category"]) for r in rows], np.int8))
        self.n_rows += len(rows)
        self.source_counts[source] += len(rows)
        self.intent_counts.update(r["intent"] for r in rows)

    def arrays(self):
        uid = np.concatenate(self.uid_chunks)
        yi = np.concatenate(self.yi_chunks)
        yc = np.concatenate(self.yc_chunks)
        indices = np.concatenate(self.idx_chunks)
        data = np.concatenate(self.val_chunks)
        Xu = sparse.csr_matrix(
            (data, indices, np.array(self.offsets, np.int64)),
            shape=(self.n_unique, self.dim))
        return Xu, uid, yi, yc


def add_round(pool, rnd):
    b = 910000 + rnd * 1000
    parts = []
    parts.append(("direction", direction_rows(7500, seed=b + 1)))
    parts.append(("shuffled", shuffled_rows(3750, seed=b + 2)))
    parts.append(("replay", replay_rows(7500, seed=b + 3)))
    parts.append(("extra", extra_rows(3000, seed=b + 4)))
    parts.append(("balanced_v7", balanced_rows(6000, seed=b + 5)))
    random.seed(b + 6)
    parts.append(("compositional", compositional_store(6000, seed=b + 6)))
    base = direction_rows(3750, seed=b + 7)
    levels = ("light", "medium", "heavy")
    parts.append(("spelling", [
        {**r, "text": apply_noise(r["text"], r["lang"], levels[i % 3],
                                  mode="store-train-huge",
                                  index=rnd * 3750 + i)}
        for i, r in enumerate(base)]))
    rows = [(src, r) for src, rs in parts for r in rs]
    random.Random(b + 99).shuffle(rows)
    # add in source runs of the shuffled order to keep batch order mixed
    cur_src, cur = None, []
    for src, r in rows:
        if src != cur_src and cur:
            pool.add_rows(cur, cur_src); cur = []
        cur_src = src; cur.append(r)
    if cur:
        pool.add_rows(cur, cur_src)


def finetune_uid(base, Xu, uid, yi, yc, epochs=6, lr=0.02, anchor=1e-4,
                 seed=7):
    """v6 finetune math, batches gathered via unique-id (exact duplicates)."""
    m = copy.deepcopy(base)
    n = len(uid)
    for aw, ab, y in (("Wi", "bi", yi), ("Wc", "bc", yc)):
        W = getattr(m, aw).copy(); b = getattr(m, ab).copy()
        W0, b0 = W.copy(), b.copy()
        rng = np.random.RandomState(seed)
        mW, vW = np.zeros_like(W), np.zeros_like(W)
        mb, vb = np.zeros_like(b), np.zeros_like(b)
        buf, den = np.empty_like(W), np.empty_like(W)
        step = 0
        for ep in range(epochs):
            print(f"finetune {aw} epoch {ep} n={n} rss={rss_mb():.0f}MB",
                  flush=True)
            order = rng.permutation(n)
            for s in range(0, n, 512):
                idx = order[s:s + 512]
                Xb, yb = Xu[uid[idx]], y[idx]
                Sc = np.asarray(Xb @ W.T) + b; Sc -= Sc.max(1, keepdims=True)
                Pr = np.exp(Sc); Pr /= Pr.sum(1, keepdims=True)
                Pr[np.arange(len(idx)), yb] -= 1; Pr /= len(idx)
                gW = np.asarray((Xb.T @ Pr).T, np.float32)
                np.subtract(W, W0, out=buf); buf *= anchor; gW += buf
                gb = Pr.sum(0).astype(np.float32) + anchor * (b - b0)
                step += 1
                bc1, bc2 = 1 - 0.9 ** step, 1 - 0.999 ** step
                lrt = lr * np.sqrt(bc2) / bc1; eps = 1e-8 * np.sqrt(bc2)
                mW *= 0.9; mW += 0.1 * gW
                vW *= 0.999; np.multiply(gW, gW, out=buf); buf *= 0.001
                vW += buf
                np.sqrt(vW, out=den); den += eps
                np.divide(mW, den, out=buf); buf *= lrt; W -= buf
                mb[:] = 0.9 * mb + 0.1 * gb; vb[:] = 0.999 * vb + 0.001 * gb * gb
                b[:] -= lr * (mb / bc1) / (np.sqrt(vb / bc2) + 1e-8)
        Q, scale = P.quantize(W)
        setattr(m, aw, Q.astype(np.float32) * scale); setattr(m, ab, b)
        setattr(m, aw + "_Q", Q); setattr(m, aw + "_scale", scale)
    return m


def joint_scores(model, X):
    def logp(W, b):
        sc = np.asarray(X @ W.T) + b; sc = sc - sc.max(1, keepdims=True)
        return sc - np.log(np.exp(sc).sum(1, keepdims=True))
    return (model.alpha * logp(model.Wi, model.bi)[:, :, None]
            + logp(model.Wc, model.bc)[:, None, :] + model.compat[None])


def calib_metrics(model, X, rows):
    joint = joint_scores(model, X)
    flat = joint.reshape(len(rows), -1)
    pred = flat.argmax(1)
    yi = np.array([model.intents.index(r["intent"]) for r in rows])
    yc = np.array([model.cats.index(r["category"]) for r in rows])
    correct = ((pred // len(model.cats) == yi)
               & (pred % len(model.cats) == yc)).astype(float)

    def conf_at(T):
        z = np.where(flat < -1e8, -1e9, flat / T)
        z = z - z.max(1, keepdims=True)
        pr = np.exp(z); pr /= pr.sum(1, keepdims=True)
        return pr.max(1)

    out = {}
    for label, T in (("T0.35", 0.35),):
        conf = conf_at(T)
        out[label] = {"ece10": CAL.ece(conf, correct),
                      "brier": CAL.brier(conf, correct),
                      "nll": CAL.nll(conf, correct),
                      "mean_conf": float(conf.mean()),
                      "mean_conf_wrong": float(conf[correct == 0].mean())
                      if (correct == 0).any() else None}
    out["_conf_at"] = conf_at; out["_correct"] = correct
    return out


def tmdl2_estimate(model):
    import zlib
    from tools.tmdl_v2 import _sparse_streams
    W = np.vstack([model.Wi_Q, model.Wc_Q])
    rows, dim = W.shape
    bm, val = _sparse_streams(W.tobytes(), rows, dim)
    meta = 28 + len(model.intents) * ((len(model.cats) + 7) // 8) \
        + 4 * (2 * len(model.intents) + 2 * len(model.cats))
    return {"nnz": int((W != 0).sum()), "zero_frac": float((W == 0).mean()),
            "tmdl2_bytes_est": int(meta + 24 + len(zlib.compress(bm, 9))
                                   + len(zlib.compress(val, 9)) + 4)}


def main():
    t_start = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    protected_before = {p: sha(os.path.join(ROOT, p)) for p in PROTECTED}
    dev, held, unseen, ret, amb = (load_dev_main(), cases.heldout_rows(),
                                   cases.unseen_rows(), retention_rows(),
                                   cases.ambiguous_rows())
    v5 = StoreModel(os.path.join(ROOT, "store_model_v5_int8.npz"))
    v7 = StoreModel(os.path.join(ROOT, "store_model_v7_int8.npz"))
    dim = v5.dim
    eval_sets = {"dev": dev, "heldout": held, "unseen": unseen,
                 "retention": ret}
    Xe = {k: build_X(r, dim) for k, r in eval_sets.items()}
    Xa = build_X(amb, dim)

    def score(model):
        r = {k: accuracy_X(model, Xe[k], eval_sets[k]) for k in eval_sets}
        r["selection_score"] = float(np.mean(
            [r[k]["combined_acc"] for k in ("dev", "heldout", "unseen")]))
        r["alpha"] = model.alpha
        return r

    def detail(model):
        """Calibration + ambiguous + heldout slices at model's alpha."""
        cal, conf_fns = {}, {}
        for k in ("dev", "heldout", "unseen"):
            cm = calib_metrics(model, Xe[k], eval_sets[k])
            conf_fns[k] = (cm.pop("_conf_at"), cm.pop("_correct"))
            cal[k] = cm
        # temperature fitted on dev only, transferred
        dev_conf, dev_correct = conf_fns["dev"]
        fit_T = min(TEMP_GRID,
                    key=lambda T: CAL.nll(dev_conf(T), dev_correct))
        for k in ("dev", "heldout", "unseen"):
            conf_fn, correct = conf_fns[k]
            conf = conf_fn(fit_T)
            cal[k][f"dev_fit_T={fit_T}"] = {
                "ece10": CAL.ece(conf, correct),
                "brier": CAL.brier(conf, correct),
                "nll": CAL.nll(conf, correct)}
        ja = joint_scores(model, Xa).reshape(len(amb), -1)
        z = np.where(ja < -1e8, -1e9, ja / 0.35)
        z = z - z.max(1, keepdims=True); pr = np.exp(z)
        pr /= pr.sum(1, keepdims=True); aconf = pr.max(1)
        ev = evaluate(model, held); ev.pop("_pred")
        return {"calibration": cal,
                "ambiguous_n": len(amb),
                "ambiguous_mean_conf_T0.35": float(aconf.mean()),
                "ambiguous_frac_conf_ge_0.9": float((aconf >= 0.9).mean()),
                "heldout_per_intent": {k: v["combined_acc"] for k, v in
                                       ev["per_intent"].items()},
                "heldout_per_axis": {k: v["combined_acc"] for k, v in
                                     ev["per_axis"].items()},
                "heldout_confusions": ev["intent_confusions"][:8]}

    results = {
        "protocol": "nested cumulative stages, retrain from v5 each stage, "
                    "v7-B recipe (ep6 lr0.02 anchor1e-4 batch512 seed7), "
                    "alpha sweep {0.9,1.2,1.5} on mean(dev,heldout,unseen); "
                    "see experiments/train_huge_store.py docstring",
        "mix_per_37500_round": {"direction": 7500, "shuffled": 3750,
                                "replay": "~7497", "extra": 3000,
                                "balanced_v7": 6000, "compositional": 6000,
                                "spelling_noised_direction": 3750},
        "v7B_recorded": {"dev": 0.8359788359788359,
                         "heldout": 0.8713450292397661,
                         "unseen": 0.6944444444444444, "retention": 1.0,
                         "selection_score": 0.8005894365543488,
                         "alpha": 1.5, "final_test": 0.9904761904761905},
        "v7B_reevaluated": {**score(v7), **detail(v7)},
        "stages": {},
        "final_test": {"looks_taken_this_run": 0,
                       "prior_looks_overall": 5,
                       "rule": "once, best passing stage only, iff all "
                               "gates pass; else no look"},
    }
    print("v7B re-evaluated", json.dumps(
        {k: results["v7B_reevaluated"][k] for k in
         ("dev", "heldout", "unseen", "retention", "selection_score")}),
        flush=True)

    def checkpoint():
        with open(RESULTS, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=1)

    resume = os.environ.get("HUGE_RESUME") == "1" and os.path.exists(RESULTS)
    if resume:
        prev = json.load(open(RESULTS, encoding="utf-8"))
        results["stages"] = prev.get("stages", {})
        results["resumed_after_interrupt"] = (
            "first run was killed during 1200k training (VM restart, "
            "/tmp log lost) after 600k checkpoint; resume regenerates the "
            "identical nested pool (same seeds) and trains only missing "
            "stages; checkpointed stage numbers are from the first run")
        print("resuming, stages present:", list(results["stages"]), flush=True)
    checkpoint()
    pool = Pool(dim, v5.intents, v5.cats)
    trained = {}
    rnd_done = 0
    for n_rounds, label in STAGES:
        t0 = time.time()
        while rnd_done < n_rounds:
            add_round(pool, rnd_done); rnd_done += 1
            print(f"round {rnd_done} rows={pool.n_rows} "
                  f"unique={pool.n_unique} rss={rss_mb():.0f}MB "
                  f"t={time.time()-t_start:.0f}s", flush=True)
        if label in results["stages"]:
            cand = os.path.join(
                ROOT, results["stages"][label]["candidate_file"])
            trained[label] = StoreModel(cand)
            print(f"stage {label} already checkpointed, skipping train",
                  flush=True)
            continue
        Xu, uid, yi, yc = pool.arrays()
        gen_s = time.time() - t0
        t0 = time.time()
        model = finetune_uid(v5, Xu, uid, yi, yc)
        train_s = time.time() - t0
        stage = {"rows": int(pool.n_rows), "unique_rows": int(pool.n_unique),
                 "unique_frac": pool.n_unique / pool.n_rows,
                 "examples_seen_per_head": int(6 * pool.n_rows),
                 "source_counts": dict(pool.source_counts),
                 "intent_counts": dict(pool.intent_counts),
                 "parity_checked_uniques_cumulative": pool.parity_checked,
                 "hash_cache_entries": len(_hash_cache),
                 "gen_featurize_s_this_stage": round(gen_s, 1),
                 "train_s": round(train_s, 1),
                 "peak_rss_mb": round(rss_mb(), 1), "alphas": {}}
        best = None
        for alpha in ALPHAS:
            cand = copy.deepcopy(model); cand.alpha = alpha
            r = score(cand)
            stage["alphas"][f"alpha{alpha}"] = r
            print(label, alpha, json.dumps(r), flush=True)
            if best is None or r["selection_score"] > best[1]["selection_score"]:
                best = (cand, r)
        model, best_r = best
        model.alpha = best_r["alpha"]
        stage["best_alpha"] = model.alpha
        stage["best"] = best_r
        stage.update(detail(model))
        v7r = results["v7B_reevaluated"]
        stage["gates_vs_v7B_reevaluated"] = {
            "heldout_gt": bool(best_r["heldout"]["combined_acc"]
                               > v7r["heldout"]["combined_acc"]),
            "unseen_gt": bool(best_r["unseen"]["combined_acc"]
                              > v7r["unseen"]["combined_acc"]),
            "dev_regression_le_0.5pt": bool(
                best_r["dev"]["combined_acc"]
                >= v7r["dev"]["combined_acc"] - 0.005),
            "retention_ge_99": bool(best_r["retention"]["combined_acc"] >= 0.99),
        }
        stage["gates_all_pass"] = all(stage["gates_vs_v7B_reevaluated"].values())
        cand_path = os.path.join(OUT_DIR, f"huge_store_{label}_int8.npz")
        np.savez_compressed(
            cand_path, intent_Q=model.Wi_Q, intent_scale=model.Wi_scale,
            intent_b=model.bi, cat_Q=model.Wc_Q, cat_scale=model.Wc_scale,
            cat_b=model.bc, intents=np.array(model.intents),
            categories=np.array(model.cats), dim=np.array(dim),
            alpha=np.array(model.alpha))
        stage["candidate_file"] = os.path.relpath(cand_path, ROOT)
        stage["candidate_bytes"] = os.path.getsize(cand_path)
        stage["candidate_sha256"] = sha(cand_path)
        stage["size"] = tmdl2_estimate(model)
        # complete-assets projection: replace store_v3.tmdl2 in manifest total
        stage["size"]["complete_assets_projection"] = \
            1156923 - 216310 + stage["size"]["tmdl2_bytes_est"]
        results["stages"][label] = stage
        trained[label] = model
        checkpoint()
        print(f"stage {label} done rows={pool.n_rows} unique={pool.n_unique} "
              f"best_alpha={model.alpha} sel={best_r['selection_score']:.4f} "
              f"gates={stage['gates_vs_v7B_reevaluated']} "
              f"rss={rss_mb():.0f}MB t={time.time()-t_start:.0f}s", flush=True)
        del Xu, uid, yi, yc; gc.collect()

    passing = [k for k, s in results["stages"].items() if s["gates_all_pass"]]
    results["passing_stages"] = passing
    if passing:
        best_label = max(passing, key=lambda k:
                         results["stages"][k]["best"]["selection_score"])
        test = load_store_test()
        r = accuracy_X(trained[best_label], build_X(test, dim), test)
        results["final_test"].update(
            {"looks_taken_this_run": 1, "stage": best_label, "result": r,
             "look_number_overall": 6,
             "note": "single post-selection look, best passing stage only; "
                     "not used for selection"})
        print("final test once", best_label, r, flush=True)
    protected_after = {p: sha(os.path.join(ROOT, p)) for p in PROTECTED}
    results["protected_sha256_before"] = protected_before
    results["protected_sha256_after"] = protected_after
    results["protected_unchanged"] = protected_before == protected_after
    results["wall_s"] = round(time.time() - t_start, 1)
    results["peak_rss_mb"] = round(rss_mb(), 1)
    checkpoint()
    print("DONE", json.dumps({"passing": passing,
                              "protected_unchanged":
                              results["protected_unchanged"],
                              "wall_s": results["wall_s"]}), flush=True)


if __name__ == "__main__":
    main()
