#!/usr/bin/env python3
"""Load a store head npz and evaluate/group errors exactly as v4/v5 did:
spelling-normalize -> v3 hashed features -> joint decode
alpha*log p(intent) + log p(category) + compatibility mask."""
import collections, gzip, json, os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "spelling"))
from experiments import train as P          # noqa: E402
from experiments import train_store as S    # noqa: E402
from experiments import train_v3            # noqa: E402,F401  (sets P.features = features_v3)
from normalize import normalize as spell_normalize  # noqa: E402


def compat(intents, cats):
    c = np.full((len(intents), len(cats)), -1e9, np.float32)
    for ci, cat in enumerate(cats):
        allowed = ([0, 1, 2, 6] if cat in S.PRODUCTS
                   else [5] if cat in S.EXPENSE_CATS
                   else [3] if cat == "due_account" else [4])
        for ii in allowed:
            c[ii, ci] = 0
    return c


class StoreModel:
    def __init__(self, path, alpha=None):
        d = np.load(path)
        self.Wi = d["intent_Q"].astype(np.float32) * d["intent_scale"]
        self.bi = d["intent_b"]; self.Wc = d["cat_Q"].astype(np.float32) * d["cat_scale"]
        self.bc = d["cat_b"]; self.intents = [str(x) for x in d["intents"]]
        self.cats = [str(x) for x in d["categories"]]; self.dim = int(d["dim"])
        self.alpha = float(alpha if alpha is not None else d["alpha"])
        self.compat = compat(self.intents, self.cats); self.path = path

    def _logp(self, W, b, rows):
        out = []
        for r in rows:
            ids, vals = P.features(spell_normalize(r["text"]), self.dim)
            sc = W[:, ids] @ vals + b; sc = sc - sc.max()
            out.append(sc - np.log(np.exp(sc).sum()))
        return np.array(out)

    def predict(self, rows, use_frames=True):
        """Raw head decode, then (default) the Python-reference store
        frame layer (store_direction/frames.py). Frames override
        intent/category only; confidence stays the raw head's, so a
        confidence gate may still ask. use_frames=False measures the
        raw head. accuracy_X/predict_X always measure the raw head.
        Default ON 2026-12-17: store_test synthetic combined
        9266 -> 9328/9450, store dev-main 3542 -> 3706/5292.
        Kotlin TinyModel has no frame layer yet (parity pending)."""
        li, lc = self._logp(self.Wi, self.bi, rows), self._logp(self.Wc, self.bc, rows)
        joint = self.alpha * li[:, :, None] + lc[:, None, :] + self.compat[None]
        flat = joint.reshape(len(rows), -1).argmax(1)
        # confidence: softmax over compatible joint scores (temp 0.35 as v5)
        z = np.where(joint.reshape(len(rows), -1) < -1e8, -1e9,
                     joint.reshape(len(rows), -1) / 0.35)
        z = z - z.max(1, keepdims=True); pr = np.exp(z); pr /= pr.sum(1, keepdims=True)
        pi, pc = flat // len(self.cats), flat % len(self.cats)
        if use_frames:
            from store_direction.frames import store_frame_prediction
            for k, r in enumerate(rows):
                frame = store_frame_prediction(
                    r["text"], self.intents[pi[k]], self.cats[pc[k]])
                if frame is not None and frame[0] in self.intents \
                        and frame[1] in self.cats:
                    pi[k] = self.intents.index(frame[0])
                    pc[k] = self.cats.index(frame[1])
        return pi, pc, pr.max(1)


def evaluate(model, rows, use_frames=False):
    """Head evaluation: raw by default so candidate heads (v6/v7/v8)
    are measured uncontaminated by the v3 frame layer. Pass
    use_frames=True for the shipped-pipeline reading."""
    pi, pc, conf = model.predict(rows, use_frames=use_frames)
    yi = np.array([model.intents.index(r["intent"]) for r in rows])
    yc = np.array([model.cats.index(r["category"]) for r in rows])
    ok_i, ok_c = pi == yi, pc == yc
    res = {"n": len(rows), "intent_acc": float(ok_i.mean()),
           "category_acc": float(ok_c.mean()), "combined_acc": float((ok_i & ok_c).mean()),
           "per_lang": {}, "per_intent": {}, "per_axis": {}}
    for key, field in (("per_lang", "lang"), ("per_intent", "intent"), ("per_axis", "axis")):
        groups = collections.defaultdict(list)
        for i, r in enumerate(rows):
            if r.get(field):
                groups[r[field]].append(i)
        for g, idx in sorted(groups.items()):
            idx = np.array(idx)
            res[key][g] = {"n": len(idx), "intent_acc": float(ok_i[idx].mean()),
                           "combined_acc": float((ok_i[idx] & ok_c[idx]).mean())}
    confusions = collections.Counter(
        (rows[i]["intent"], model.intents[pi[i]]) for i in range(len(rows)) if not ok_i[i])
    res["intent_confusions"] = [[list(k), v] for k, v in confusions.most_common(15)]
    res["_pred"] = (pi, pc, conf)
    return res


def group_dev_errors(model, rows, use_frames=False):
    """Group dev-main errors: confusion pair, template, lang, semantic class."""
    pi, pc, conf = model.predict(rows, use_frames=use_frames)
    errs = [i for i, r in enumerate(rows)
            if model.intents[pi[i]] != r["intent"] or model.cats[pc[i]] != r["category"]]
    intent_errs = [i for i in errs if model.intents[pi[i]] != rows[i]["intent"]]
    cat_only = [i for i in errs if model.intents[pi[i]] == rows[i]["intent"]]
    pair = collections.Counter((rows[i]["intent"], model.intents[pi[i]]) for i in intent_errs)
    tmpl = collections.Counter(rows[i].get("template", "?") for i in errs)
    tmpl_total = collections.Counter(r.get("template", "?") for r in rows)
    worst = sorted(((tmpl[t] / tmpl_total[t], t, tmpl[t], tmpl_total[t]) for t in tmpl),
                   reverse=True)[:12]
    # semantic classes over intent errors
    def klass(true, pred):
        s = {true, pred}
        if s == {"due", "payment_received"}: return "due_created_vs_settled"
        if s <= {"sell", "due", "payment_received"}: return "sale_credit_payment_triangle"
        if true in ("stock_out", "return") and pred == "sell":
            return "goods_out_no_sale_read_as_sale"
        if s <= {"purchase", "stock_out", "return"}: return "goods_in_out_return"
        if "store_expense" in s: return "expense_vs_goods"
        if s <= {"sell", "purchase", "stock_out"}: return "stock_movement_direction"
        return "other"
    classes = collections.Counter(klass(rows[i]["intent"], model.intents[pi[i]])
                                  for i in intent_errs)
    examples = {}
    for (true, pred), _ in pair.most_common(8):
        ex = [rows[i]["text"] for i in intent_errs
              if rows[i]["intent"] == true and model.intents[pi[i]] == pred][:2]
        examples[f"{true}->{pred}"] = ex
    return {"n": len(rows), "errors": len(errs), "intent_errors": len(intent_errs),
            "category_only_errors": len(cat_only),
            "top_pairs": [[list(k), v] for k, v in pair.most_common(12)],
            "semantic_classes": dict(classes.most_common()),
            "worst_templates": [{"template": t, "err_rate": round(r, 3), "errors": e, "n": n}
                                for r, t, e, n in worst],
            "examples": examples,
            "mean_conf_correct": float(conf[[i for i in range(len(rows)) if i not in set(errs)]].mean()),
            "mean_conf_wrong": float(conf[errs].mean()) if errs else None}


def build_X(rows, dim):
    """Sparse hashed features once, for fast repeated evaluation/training."""
    from scipy import sparse
    indptr, indices, data = [0], [], []
    for r in rows:
        ids, vals = P.features(spell_normalize(r["text"]), dim)
        indices.extend(ids.tolist()); data.extend(vals.tolist())
        indptr.append(len(indices))
    return sparse.csr_matrix((np.array(data, np.float32), np.array(indices),
                              np.array(indptr)), shape=(len(rows), dim))


def predict_X(model, X):
    def logp(W, b):
        sc = np.asarray(X @ W.T) + b; sc = sc - sc.max(1, keepdims=True)
        return sc - np.log(np.exp(sc).sum(1, keepdims=True))
    joint = (model.alpha * logp(model.Wi, model.bi)[:, :, None]
             + logp(model.Wc, model.bc)[:, None, :] + model.compat[None])
    flat = joint.reshape(X.shape[0], -1).argmax(1)
    return flat // len(model.cats), flat % len(model.cats)


def accuracy_X(model, X, rows):
    pi, pc = predict_X(model, X)
    yi = np.array([model.intents.index(r["intent"]) for r in rows])
    yc = np.array([model.cats.index(r["category"]) for r in rows])
    return {"n": len(rows), "intent_acc": float((pi == yi).mean()),
            "combined_acc": float(((pi == yi) & (pc == yc)).mean())}


def load_dev_main():
    rows = []
    with gzip.open(os.path.join(ROOT, "exp_devset", "dev.jsonl.gz"), "rt",
                   encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r.get("mode") == "store" and r.get("slice", "main") == "main":
                rows.append(r)
    return rows


def load_store_test():
    """Final synthetic eval. Evaluate only; never train/select on it."""
    from experiments import train_v2 as V
    return V.relabel_store(S.gen_store(450, S.TEST_T, 999))
