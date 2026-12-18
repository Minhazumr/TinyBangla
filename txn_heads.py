"""Adam dual8k transaction heads (2026-12-18 21:00, Gemini pick (i)).

Replaces personal_v5/store_v3 .tmdl2 in the shipped size budget:
personal intent(4)+category(17) and store intent(7)+category(15)
linear heads, DIM=8192 hashed word uni/bigram + char 3-5 grams,
dual-view Bangla->Latin transliteration grams, amounts masked,
joint compat decoding (intent prob x category prob over compatible
pairs only, labels.json compat). Stdlib only.

Strict R3-R8 LORO (burned-only training): personal intent 94.86%,
store 94.44% vs shipped pooled 81.94%/77.92%. Final weights also
include dev-main rows at low weight (see txn_weights.py header and
docs/HARD-TARGET.md 21:00 gap) so template/dev behaviour does not
regress; dev numbers after that are informed, disclosed.
"""
import base64
import math
import re
import zlib

from agentic_heads.fallback import translit
from shared_heads.intent import normalise

import txn_weights as _w

_MASK = re.compile(r"\d+(?:[.,]\d+)?")
_TOKEN = re.compile(r"[^\W_]+", re.UNICODE)
_cache = {}


def _grams(low):
    toks = _TOKEN.findall(low)
    grams = list(toks) + [a + " " + b for a, b in zip(toks, toks[1:])]
    padded = " " + low.strip() + " "
    for n in (3, 4, 5):
        grams += [padded[i:i + n] for i in range(len(padded) - n + 1)]
    return grams


def features(text):
    low = _MASK.sub("#", normalise(text or ""))
    grams = _grams(low)
    tlow = _MASK.sub("#", translit(low))
    if tlow != low:
        grams += _grams(tlow)
    feats = {}
    for g in grams:
        if not g.strip():
            continue
        h = zlib.crc32(g.encode()) % _w.DIM
        feats[h] = feats.get(h, 0.0) + 1.0
    norm = math.sqrt(sum(v * v for v in feats.values())) or 1.0
    return {h: v / norm for h, v in feats.items()}


def _rows():
    if "rows" not in _cache:
        raw = base64.b85decode(_w.WEIGHTS_B85)
        n = (len(_w.PERSONAL_INTENTS) + len(_w.PERSONAL_CATS)
             + len(_w.STORE_INTENTS) + len(_w.STORE_CATS))
        rows = []
        for r in range(n):
            chunk = raw[r * _w.DIM:(r + 1) * _w.DIM]
            scale = _w.SCALES[r]
            rows.append([((b - 256) if b > 127 else b) * scale
                         for b in chunk])
        _cache["rows"] = rows
    return _cache["rows"]


def _proba(feats, start, labels):
    rows = _rows()
    logits = [_w.BIASES[start + i]
              + sum(rows[start + i][h] * v for h, v in feats.items())
              for i in range(len(labels))]
    top = max(logits)
    exps = [math.exp(x - top) for x in logits]
    total = sum(exps)
    return [e / total for e in exps]


def _predict(text, intents, cats, compat, intent_start):
    feats = features(text)
    pi = _proba(feats, intent_start, intents)
    pc = _proba(feats, intent_start + len(intents), cats)
    best = None
    for i, intent in enumerate(intents):
        for cat in compat[intent]:
            j = cats.index(cat)
            score = pi[i] * pc[j]
            if best is None or score > best[2]:
                best = (intent, cat, score)
    return best  # (intent, category, joint prob)


def predict_personal(text):
    return _predict(text, _w.PERSONAL_INTENTS, _w.PERSONAL_CATS,
                    _w.PERSONAL_COMPAT, 0)


def predict_store(text):
    start = len(_w.PERSONAL_INTENTS) + len(_w.PERSONAL_CATS)
    return _predict(text, _w.STORE_INTENTS, _w.STORE_CATS,
                    _w.STORE_COMPAT, start)
