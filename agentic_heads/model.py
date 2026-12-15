"""Trained half of the hybrid: hashed n-gram logistic regression.

Same recipe as the transaction heads (docs/ARCHITECTURE.md): char
3-5 grams + word uni/bigrams, amounts masked to '#', CRC32-hashed into
a fixed dimension, L2-normalised; int8 per-row scaled weights.
Runtime is stdlib only -- hash, sparse dot product, softmax -- so a
Kotlin port needs no ML runtime. Weights live in weights.py, written
by train.py (synthetic template data only; see docs/AGENTIC-HEADS.md
for what the probabilities do and do not mean).
"""
import base64
import zlib
import math
import re

from shared_heads.intent import normalise

from . import weights as _w

LABELS = _w.LABELS
DIM = 1024  # fixed feature space; weights.py must match
_MASK = re.compile(r"\d+(?:[.,]\d+)?")
_TOKEN = re.compile(r"[^\s,.;।!?]+")
_cache = {}


def features(text):
    """Sparse {hash_index: value}, L2-normalised. Shared with train.py."""
    low = _MASK.sub("#", normalise(text or ""))
    toks = _TOKEN.findall(low)
    feats = {}
    grams = list(toks) + [a + " " + b for a, b in zip(toks, toks[1:])]
    padded = " " + low.strip() + " "
    for n in (3, 4, 5):
        grams += [padded[i:i + n] for i in range(len(padded) - n + 1)]
    for g in grams:
        if not g.strip():
            continue
        h = zlib.crc32(g.encode()) % DIM  # fast; trivial in Kotlin
        feats[h] = feats.get(h, 0.0) + 1.0
    norm = math.sqrt(sum(v * v for v in feats.values())) or 1.0
    return {h: v / norm for h, v in feats.items()}


def _rows():
    if "rows" not in _cache:
        raw = base64.b85decode(_w.WEIGHTS_B85)
        rows = []
        for r in range(len(LABELS)):
            chunk = raw[r * DIM:(r + 1) * DIM]
            scale = _w.SCALES[r]
            rows.append([((b - 256) if b > 127 else b) * scale
                         for b in chunk])
        _cache["rows"] = rows
    return _cache["rows"]


def predict_proba(text):
    """{label: probability} from the trained head alone.

    Probabilities are calibrated only to the synthetic training
    distribution; heads.py treats them as one evidence source beside
    the rules and abstains when both are weak.
    """
    feats = features(text)
    logits = []
    for r, row in enumerate(_rows()):
        logit = _w.BIASES[r] + sum(row[h] * v for h, v in feats.items())
        logits.append(logit)
    top = max(logits)
    exps = [math.exp(x - top) for x in logits]
    total = sum(exps)
    return {label: round(e / total, 4)
            for label, e in zip(LABELS, exps)}
