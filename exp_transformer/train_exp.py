#!/usr/bin/env python3
"""Complementary architecture experiment: tiny encoder in pure numpy.

No torch/sklearn/onnx in this environment (checked 2026-12-14), so this is a
hand-written numpy model:
  - hashed char 3-6 gram embedding bag (mean/sqrt pooling, sparse matmul)
  - hashed word embedding sequence + 1D CNN kernels 1/2/3, max-over-time
  - concat -> MLP hidden (ReLU, dropout) -> intent + category heads
  - joint decoding with the same intent<->category compatibility mask as v2

Data: personal only, exactly the v2 training recipe for the final run
  ptr = augment(P.gen(3600, expand(P.TRAIN_T, EXTRA_P), 42), 7)   (58,719)
  pte = P.gen(600, P.TEST_T, 777)                                  (7,200, unchanged)
Pilot run holds out every 4th *train-pool* template family as validation
(unseen phrasing, no test templates touched) to pick the epoch count.
"""
import argparse, json, os, re, sys, time, zlib
import numpy as np
from scipy import sparse

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from experiments import train as P          # noqa: E402  (generators/labels only; not modified)
from experiments import train_v2 as V2      # noqa: E402  (EXTRA_P, expand, augment; not modified)

# ---------------- featurization ----------------

def normalize(text):
    s = " " + re.sub(r"\s+", " ", text.lower().strip()) + " "
    return re.sub(r"[0-9০-৯,]+", "#", s)   # amount masked, same as P.features


def featurize(rows, hc, hw, lmax):
    """Return char-ngram CSR (count/sqrt(total)), word-id matrix, lengths."""
    indptr, indices, data = [0], [], []
    word_ids = np.zeros((len(rows), lmax), dtype=np.int32)
    lengths = np.zeros(len(rows), dtype=np.int32)
    for r_i, r in enumerate(rows):
        s = normalize(r["text"])
        counts = {}
        total = 0
        for n in (3, 4, 5, 6):
            for i in range(len(s) - n + 1):
                h = zlib.crc32(s[i:i + n].encode()) % hc
                counts[h] = counts.get(h, 0) + 1
                total += 1
        scale = 1.0 / np.sqrt(max(total, 1))
        for h in sorted(counts):
            indices.append(h)
            data.append(counts[h] * scale)
        indptr.append(len(indices))
        words = s.split()[:lmax]
        lengths[r_i] = max(len(words), 1)
        for j, w in enumerate(words):
            word_ids[r_i, j] = 1 + zlib.crc32(w.encode()) % (hw - 1)  # 0 = pad
    Xc = sparse.csr_matrix(
        (np.array(data, np.float32), np.array(indices, np.int32),
         np.array(indptr, np.int64)), shape=(len(rows), hc))
    return Xc, word_ids, lengths


def labels_of(rows):
    yi = np.array([P.INTENTS.index(r["intent"]) for r in rows])
    yc = np.array([P.CATS.index(r["category"]) for r in rows])
    return yi, yc


COMPAT = np.full((len(P.INTENTS), len(P.CATS)), -1e9, np.float32)
for _ci, _c in enumerate(P.CATS):
    COMPAT[0 if _c in P.EXP_CATS else 1 if _c in P.INC_CATS
           else 2 if _c == "transfer" else 3, _ci] = 0

# ---------------- model ----------------

class TinyEncoder:
    def __init__(self, hc=16384, dc=64, hw=8192, dw=48,
                 filters=((1, 64), (2, 96), (3, 96)), hidden=256,
                 n_intent=4, n_cat=17, seed=0):
        rng = np.random.default_rng(seed)
        self.hc, self.dc, self.hw, self.dw = hc, dc, hw, dw
        self.filters, self.hidden = filters, hidden
        p = {}
        p["Ec"] = (rng.standard_normal((hc, dc)) * 0.10).astype(np.float32)
        p["Ew"] = (rng.standard_normal((hw, dw)) * 0.10).astype(np.float32)
        p["Ew"][0] = 0
        for k, f in filters:
            p[f"Wconv{k}"] = (rng.standard_normal((k * dw, f))
                              * np.sqrt(2.0 / (k * dw))).astype(np.float32)
            p[f"bconv{k}"] = np.zeros(f, np.float32)
        fan_in = dc + sum(f for _, f in filters)
        p["W1"] = (rng.standard_normal((fan_in, hidden))
                   * np.sqrt(2.0 / fan_in)).astype(np.float32)
        p["b1"] = np.zeros(hidden, np.float32)
        p["Wi"] = (rng.standard_normal((hidden, n_intent)) * 0.05).astype(np.float32)
        p["bi"] = np.zeros(n_intent, np.float32)
        p["Wcat"] = (rng.standard_normal((hidden, n_cat)) * 0.05).astype(np.float32)
        p["bcat"] = np.zeros(n_cat, np.float32)
        self.p = p
        self.m = {k: np.zeros_like(v) for k, v in p.items()}
        self.v = {k: np.zeros_like(v) for k, v in p.items()}
        self.t = 0

    def param_count(self):
        return int(sum(v.size for v in self.p.values()))

    def forward(self, Xc, word_ids, lengths, train=False, rng=None,
                dropout=0.15):
        p = self.p
        B, L = word_ids.shape
        charbag = np.asarray(Xc @ p["Ec"])      # (B,dc)
        seq = p["Ew"][word_ids]                                   # (B,L,dw)
        pools, cnn_cache = [], []
        for k, f in self.filters:
            T = L - k + 1
            win = np.concatenate(
                [seq[:, i:i + T] for i in range(k)], axis=2)      # (B,T,k*dw)
            pre = (win.reshape(B * T, -1) @ p[f"Wconv{k}"]
                   + p[f"bconv{k}"]).reshape(B, T, f)  # 2D GEMM, not batched
            act = np.maximum(pre, 0)
            valid = np.arange(T)[None, :] < lengths[:, None]      # start< len
            act_masked = np.where(valid[:, :, None], act, -1e9)
            argmax = np.argmax(act_masked, axis=1)                # (B,f)
            pool = np.take_along_axis(
                act_masked, argmax[:, None, :], axis=1)[:, 0]     # (B,f)
            pools.append(pool)
            cnn_cache.append((k, win, pre, valid, argmax))
        concat = np.concatenate([charbag] + pools, axis=1)
        h_pre = concat @ p["W1"] + p["b1"]
        h = np.maximum(h_pre, 0)
        drop_mask = None
        if train and dropout > 0:
            drop_mask = (rng.random(h.shape) >= dropout).astype(np.float32)
            drop_mask /= (1.0 - dropout)
            h = h * drop_mask
        logits_i = h @ p["Wi"] + p["bi"]
        logits_c = h @ p["Wcat"] + p["bcat"]
        cache = dict(Xc=Xc, word_ids=word_ids, seq=seq, cnn=cnn_cache,
                     concat=concat, h_pre=h_pre, h=h, drop_mask=drop_mask)
        return logits_i, logits_c, cache

    def loss_grads(self, Xc, word_ids, lengths, yi, yc, rng,
                   dropout=0.15, wd=1e-4, label_smooth=0.02):
        p = self.p
        B = len(yi)
        li, lc, c = self.forward(Xc, word_ids, lengths, train=True,
                                 rng=rng, dropout=dropout)
        grads, loss = {}, 0.0
        dlogits = []
        for logits, y in ((li, yi), (lc, yc)):
            z = logits - logits.max(1, keepdims=True)
            prob = np.exp(z); prob /= prob.sum(1, keepdims=True)
            C = logits.shape[1]
            target = np.full_like(prob, label_smooth / C)
            target[np.arange(B), y] += 1.0 - label_smooth
            loss += float(-np.sum(target * np.log(prob + 1e-12)) / B)
            dlogits.append((prob - target) / B)
        dli, dlc = dlogits
        loss += 0.5 * wd * float(sum(np.sum(p[k] ** 2) for k in
                                      ["Wi", "Wcat", "W1"] +
                                      [f"Wconv{k}" for k, _ in self.filters]))
        grads["Wi"] = c["h"].T @ dli + wd * p["Wi"]; grads["bi"] = dli.sum(0)
        grads["Wcat"] = c["h"].T @ dlc + wd * p["Wcat"]; grads["bcat"] = dlc.sum(0)
        dh = dli @ p["Wi"].T + dlc @ p["Wcat"].T
        if c["drop_mask"] is not None:
            dh = dh * c["drop_mask"]
        dh = dh * (c["h_pre"] > 0)
        grads["W1"] = c["concat"].T @ dh + wd * p["W1"]; grads["b1"] = dh.sum(0)
        dconcat = dh @ p["W1"].T
        # char bag
        dcharbag = dconcat[:, :self.dc]
        grads["Ec"] = np.asarray(c["Xc"].T @ dcharbag)
        # word CNN branches
        dseq = np.zeros_like(c["seq"])
        off = self.dc
        for (k, win, pre, valid, argmax), (_, f) in zip(c["cnn"], self.filters):
            dpool = dconcat[:, off:off + f]; off += f
            B_, T, _ = pre.shape
            dact = np.zeros_like(pre)
            # scatter scalar dpool[b, j] to dact[b, argmax[b, j], j]
            flat_idx = ((np.arange(B_)[:, None] * T + argmax) * f
                        + np.arange(f)[None, :]).ravel()
            np.add.at(dact.ravel(), flat_idx, dpool.ravel())
            dpre = dact * (pre > 0) * valid[:, :, None]
            grads[f"Wconv{k}"] = (win.reshape(B_ * T, -1).T
                                  @ dpre.reshape(B_ * T, f) + wd * p[f"Wconv{k}"])
            grads[f"bconv{k}"] = dpre.sum(axis=(0, 1))
            dwin = (dpre.reshape(B_ * T, f) @ p[f"Wconv{k}"].T).reshape(B_, T, -1)
            for i in range(k):
                dseq[:, i:i + T] += dwin[:, :, i * self.dw:(i + 1) * self.dw]
        grads["Ew"] = np.zeros_like(p["Ew"])
        np.add.at(grads["Ew"], c["word_ids"].ravel(),
                  dseq.reshape(-1, self.dw))
        grads["Ew"][0] = 0
        return loss, grads

    def adam_step(self, grads, lr, b1=0.9, b2=0.999, eps=1e-8):
        self.t += 1
        for k, g in grads.items():
            g = np.asarray(g, dtype=self.p[k].dtype)
            self.m[k] = b1 * self.m[k] + (1 - b1) * g
            self.v[k] = b2 * self.v[k] + (1 - b2) * g * g
            mhat = self.m[k] / (1 - b1 ** self.t)
            vhat = self.v[k] / (1 - b2 ** self.t)
            self.p[k] -= lr * mhat / (np.sqrt(vhat) + eps)
        self.p["Ew"][0] = 0

    def predict_logits(self, Xc, word_ids, lengths, bs=1024):
        out_i, out_c = [], []
        for i in range(0, len(lengths), bs):
            li, lc, _ = self.forward(Xc[i:i + bs], word_ids[i:i + bs],
                                     lengths[i:i + bs])
            out_i.append(li); out_c.append(lc)
        return np.concatenate(out_i), np.concatenate(out_c)


def evaluate(model, rows, feats):
    Xc, word_ids, lengths = feats
    yi, yc = labels_of(rows)
    li, lc = model.predict_logits(Xc, word_ids, lengths)

    def logsm(x):
        z = x - x.max(1, keepdims=True)
        return z - np.log(np.exp(z).sum(1, keepdims=True))
    joint = logsm(li)[:, :, None] + logsm(lc)[:, None, :] + COMPAT[None]
    flat = np.argmax(joint.reshape(len(rows), -1), axis=1)
    pi, pc = flat // len(P.CATS), flat % len(P.CATS)
    correct = (pi == yi) & (pc == yc)
    res = {"intent_acc": float((pi == yi).mean()),
           "category_acc": float((pc == yc).mean()),
           "combined_acc": float(correct.mean()), "per_lang": {}}
    for lang in P.LANGS:
        m = np.array([r["lang"] == lang for r in rows])
        res["per_lang"][lang] = {
            "intent": float((pi[m] == yi[m]).mean()),
            "category": float((pc[m] == yc[m]).mean()),
            "combined": float(correct[m].mean())}
    conf = [{**r, "pred_intent": P.INTENTS[a], "pred_category": P.CATS[b]}
            for r, a, b in zip(rows, pi, pc)
            if P.INTENTS[a] != r["intent"] or P.CATS[b] != r["category"]]
    return res, conf


def train_epochs(model, rows, feats, epochs, lr=3e-3, bs=256, seed=1,
                 val=None, log=print):
    Xc, word_ids, lengths = feats
    yi, yc = labels_of(rows)
    rng = np.random.default_rng(seed)
    steps_per_epoch = int(np.ceil(len(rows) / bs))
    total_steps = steps_per_epoch * epochs
    step = 0
    history = []
    for ep in range(epochs):
        t0 = time.time()
        perm = rng.permutation(len(rows))
        tot_loss, nb = 0.0, 0
        for i in range(0, len(rows), bs):
            idx = perm[i:i + bs]
            lr_now = lr * (0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * step / total_steps)))
            loss, grads = model.loss_grads(
                Xc[idx], word_ids[idx], lengths[idx], yi[idx], yc[idx], rng)
            model.adam_step(grads, lr_now)
            tot_loss += loss; nb += 1; step += 1
        line = {"epoch": ep + 1, "train_loss": tot_loss / nb,
                "sec": round(time.time() - t0, 1)}
        if val is not None:
            vres, _ = evaluate(model, val[0], val[1])
            line["val_combined"] = vres["combined_acc"]
            line["val_intent"] = vres["intent_acc"]
            line["val_category"] = vres["category_acc"]
        history.append(line)
        log(json.dumps(line))
    return history


# ---------------- int8 quantization (per-row scales, like v2) ----------------

def quantize_model(model):
    """Return (dequantized copy params, byte count, npz payload)."""
    payload, total = {}, 0
    deq = {}
    for k, W in model.p.items():
        if W.ndim == 2:
            scale = np.abs(W).max(axis=1, keepdims=True) / 127.0
            scale[scale == 0] = 1.0
            Q = np.round(W / scale).astype(np.int8)
            payload[k + "_Q"] = Q
            payload[k + "_scale"] = scale.astype(np.float32)
            total += Q.nbytes + scale.astype(np.float32).nbytes
            deq[k] = (Q.astype(np.float32) * scale).astype(np.float32)
        else:  # biases float32
            payload[k] = W.astype(np.float32)
            total += W.astype(np.float32).nbytes
            deq[k] = W.copy()
    return deq, int(total), payload


# ---------------- gradient check (tiny config) ----------------

def gradcheck():
    rng = np.random.default_rng(0)
    m = TinyEncoder(hc=64, dc=8, hw=32, dw=6, filters=((1, 5), (2, 7)),
                    hidden=10, n_intent=4, n_cat=17, seed=3)
    rows = [{"text": t, "lang": "en", "intent": "expense",
             "category": "groceries"}
            for t in ["spent 250 on lunch", "rickshaw 80 taka",
                      "amar bank balance koto", "salary 25000 pelam",
                      "bazar 500 taka khoroch"]]
    m.p = {k: v.astype(np.float64) for k, v in m.p.items()}
    feats = featurize(rows, 64, 32, 8)
    yi = np.array([0, 0, 3, 1, 0]); yc = np.array([1, 2, 15, 9, 0])
    # freeze dropout for the check
    orig = m.loss_grads
    loss, grads = orig(feats[0], feats[1], feats[2], yi, yc,
                       np.random.default_rng(5), dropout=0.0)
    worst = 0.0
    for k in ["Ec", "Ew", "Wconv1", "Wconv2", "W1", "Wi", "Wcat", "b1"]:
        W = m.p[k]
        for _ in range(12):
            idx = tuple(rng.integers(0, s) for s in W.shape)
            if k == "Ew" and idx[0] == 0:
                continue  # pad row pinned to zero by design
            orig_val, eps = W[idx], 1e-6
            W[idx] = orig_val + eps
            lp, _ = orig(feats[0], feats[1], feats[2], yi, yc,
                         np.random.default_rng(5), dropout=0.0)
            W[idx] = orig_val - eps
            lm, _ = orig(feats[0], feats[1], feats[2], yi, yc,
                         np.random.default_rng(5), dropout=0.0)
            W[idx] = orig_val
            num = (lp - lm) / (2 * eps)
            ana = grads[k][idx]
            denom = max(1e-6, abs(num) + abs(ana))
            worst = max(worst, abs(num - ana) / denom)
    print(f"gradcheck worst relative error: {worst:.2e}")
    return worst


# ---------------- runs ----------------

def pilot(epochs=16):
    expanded = V2.expand(P.TRAIN_T, V2.EXTRA_P)
    train_t, val_t = {}, {}
    for k, v in expanded.items():
        val_t[k] = v[::4]                      # held-out train-pool phrasings
        train_t[k] = [t for i, t in enumerate(v) if i % 4 != 0]
    tr = V2.augment(P.gen(3600, train_t, 42), 7)
    va = P.gen(300, val_t, 999)
    print(f"pilot train {len(tr)} val {len(va)}")
    model = TinyEncoder(seed=0)  # pilot config: dw=48, filters 64/96/96, hidden=256
    print("params", model.param_count())
    tr_f = featurize(tr, model.hc, model.hw, 16)
    va_f = featurize(va, model.hc, model.hw, 16)
    t0 = time.time()
    hist = train_epochs(model, tr, tr_f, epochs, val=(va, va_f))
    print("pilot seconds", round(time.time() - t0, 1))
    json.dump(hist, open(os.path.join(HERE, "pilot_history.json"), "w"), indent=1)


def final(epochs, seed=0):
    ptr = V2.augment(P.gen(3600, V2.expand(P.TRAIN_T, V2.EXTRA_P), 42), 7)
    pte = P.gen(600, P.TEST_T, 777)
    print(f"final train {len(ptr)} test {len(pte)}")
    assert len(ptr) == 58719 and len(pte) == 7200
    # slimmed after pilot profiling (conv GEMMs dominated; shared CPU):
    # dw 48->32, filters 64/96/96->48/64/64, hidden 256->192
    model = TinyEncoder(dw=32, filters=((1, 48), (2, 64), (3, 64)),
                        hidden=192, seed=seed)
    print("params", model.param_count())
    t0 = time.time()
    tr_f = featurize(ptr, model.hc, model.hw, 16)
    te_f = featurize(pte, model.hc, model.hw, 16)
    feat_sec = time.time() - t0
    t0 = time.time()
    hist = train_epochs(model, ptr, tr_f, epochs, bs=512)
    train_sec = time.time() - t0
    res_f, _ = evaluate(model, pte, te_f)
    deq, nbytes, payload = quantize_model(model)
    float_params = model.p
    model.p = deq
    res_q, conf = evaluate(model, pte, te_f)
    model.p = float_params
    out = {"arch": "char3-6gram emb-bag(16384x64) + word CNN k1/2/3 "
                   "(8192x32, filters 48/64/64) + MLP192, numpy Adam, bs512",
           "train_rows": len(ptr), "test_rows": len(pte), "epochs": epochs,
           "seed": seed, "params": model.param_count(),
           "int8_bytes": nbytes, "int8_mb": nbytes / 1e6,
           "featurize_sec": round(feat_sec, 1),
           "train_sec": round(train_sec, 1),
           "float_test": res_f, "int8_test": res_q, "history": hist}
    print(json.dumps(out, indent=1))
    json.dump(out, open(os.path.join(HERE, "results.json"), "w"), indent=1)
    json.dump(conf[:60], open(os.path.join(HERE, "confusions.json"), "w",
                              encoding="utf-8"), ensure_ascii=False, indent=1)
    np.savez_compressed(os.path.join(HERE, "model_int8.npz"), **payload,
                        intents=np.array(P.INTENTS),
                        categories=np.array(P.CATS))
    print("saved model_int8.npz bytes",
          os.path.getsize(os.path.join(HERE, "model_int8.npz")))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["gradcheck", "pilot", "final"])
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.mode == "gradcheck":
        gradcheck()
    elif a.mode == "pilot":
        pilot(a.epochs)
    else:
        final(a.epochs, a.seed)
