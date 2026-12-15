"""Hashed n-gram logistic-regression agentic intent head (numpy only).

Features: word unigrams + bigrams, character 3-5-grams inside
boundary-padded words, and a '?' marker; hashed (blake2b, stable across
runs/machines) into DIM buckets. Softmax regression trained full-batch
Adam. Weights are int8-quantized per class; inference uses the
dequantized weights. Abstain = predicted 'ood' class OR max probability
below the dev-chosen threshold stored with the weights.

Does not import/read shipped transaction weights or labels.
"""
import hashlib
import os
import re

import numpy as np

from .data import LABELS

DIM = 8192
_BN_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
_TOKEN_RE = re.compile(r"[^\s,.!:;।()\"']+")
WEIGHTS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "weights_int8.npz")


def _hash(feat):
    return int.from_bytes(hashlib.blake2b(feat.encode("utf-8"),
                                          digest_size=8).digest(),
                          "little") % DIM


def features(text):
    """Return (indices int32[], values float32[]) for one utterance."""
    low = (text or "").translate(_BN_DIGITS).lower()
    low = re.sub(r"\d", "#", low)
    toks = _TOKEN_RE.findall(low)
    feats = {}
    def add(name, w):
        i = _hash(name)
        feats[i] = feats.get(i, 0.0) + w
    for t in toks:
        add("w:" + t, 1.0)
        padded = "^" + t + "$"
        for n in (3, 4, 5):
            for i in range(len(padded) - n + 1):
                add(f"c{n}:" + padded[i:i + n], 0.4)
    for a, b in zip(toks, toks[1:]):
        add(f"b:{a} {b}", 1.0)
    if "?" in low:
        add("mark:?", 1.0)
    idx = np.array(sorted(feats), dtype=np.int32)
    val = np.array([feats[i] for i in idx], dtype=np.float32)
    if len(val):
        val = val / np.sqrt(len(val))
    return idx, val


def _design(rows):
    """CSR-ish (indices, values, row_ptr) for a list of texts."""
    idxs, vals, ptr = [], [], [0]
    for r in rows:
        i, v = features(r["text"] if isinstance(r, dict) else r)
        idxs.append(i); vals.append(v); ptr.append(ptr[-1] + len(i))
    return (np.concatenate(idxs) if idxs else np.zeros(0, np.int32),
            np.concatenate(vals) if vals else np.zeros(0, np.float32),
            np.array(ptr, dtype=np.int64))


def _logits(W, b, idx, val, ptr):
    n = len(ptr) - 1
    contrib = W[idx] * val[:, None]
    out = np.zeros((n, W.shape[1]), dtype=np.float64)
    np.add.at(out, np.repeat(np.arange(n), np.diff(ptr)), contrib)
    return out + b


def _softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def train(rows, epochs=400, lr=0.08, l2=1e-4, seed=7):
    """Full-batch Adam softmax regression. Returns (W float64, b)."""
    rng = np.random.default_rng(seed)
    idx, val, ptr = _design(rows)
    y = np.array([LABELS.index(r["label"]) for r in rows])
    n, c = len(rows), len(LABELS)
    W = rng.normal(0, 0.01, (DIM, c))
    b = np.zeros(c)
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    row_of = np.repeat(np.arange(n), np.diff(ptr))
    for t in range(1, epochs + 1):
        p = _softmax(_logits(W, b, idx, val, ptr))
        p[np.arange(n), y] -= 1.0
        p /= n
        gW = np.zeros_like(W)
        np.add.at(gW, idx, p[row_of] * val[:, None])
        gW += l2 * W
        gb = p.sum(axis=0)
        for param, g, m, v in ((W, gW, mW, vW), (b, gb, mb, vb)):
            m[:] = 0.9 * m + 0.1 * g
            v[:] = 0.999 * v + 0.001 * g * g
            param -= lr * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    return W, b


def quantize(W):
    """Per-class int8. Returns (q int8[DIM,C], scales float32[C])."""
    scales = np.maximum(np.abs(W).max(axis=0) / 127.0, 1e-12)
    q = np.clip(np.round(W / scales), -127, 127).astype(np.int8)
    return q, scales.astype(np.float32)


def save_weights(path, q, scales, b, threshold):
    np.savez_compressed(path, q=q, scales=scales,
                        bias=b.astype(np.float32),
                        threshold=np.float32(threshold),
                        labels=np.array(LABELS), dim=np.int32(DIM))


class AgenticHead:
    """Inference from int8 weights (dequantized on load)."""

    def __init__(self, path=WEIGHTS_PATH):
        d = np.load(path, allow_pickle=False)
        self.labels = [str(x) for x in d["labels"]]
        self.W = d["q"].astype(np.float64) * d["scales"].astype(np.float64)
        self.b = d["bias"].astype(np.float64)
        self.threshold = float(d["threshold"])
        assert int(d["dim"]) == DIM

    def predict_proba(self, texts):
        idx, val, ptr = _design(list(texts))
        return _softmax(_logits(self.W, self.b, idx, val, ptr))

    def predict(self, text):
        """{label|None, status: resolved|abstain, confidence, candidates}"""
        p = self.predict_proba([text])[0]
        order = np.argsort(-p)
        top = self.labels[order[0]]
        conf = float(p[order[0]])
        cands = [(self.labels[i], round(float(p[i]), 4)) for i in order[:3]]
        if top == "ood" or conf < self.threshold:
            return {"label": None, "status": "abstain", "confidence": round(conf, 4),
                    "candidates": cands,
                    "reason": "ood_class" if top == "ood" else "below_threshold"}
        return {"label": top, "status": "resolved", "confidence": round(conf, 4),
                "candidates": cands, "reason": None}
