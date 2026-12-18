"""Learned two-head fallback (2026-12-18, Gemini wire decision).

Strictly fallback-only: heads.py invokes this ONLY when the
rule+model hybrid leaves a clause unresolved for
insufficient_evidence / rule_model_disagree / close_evidence. It
never vetoes rule agreement, a resolved label, or any deterministic
safety guard (guards run after it in classify_clause). Head A is a
5-class intent head trained in-domain only; Head B is a binary
in/ood gate so OOD mass does not compete inside the intent softmax.

Features match training exactly: amounts masked to '#', tokens are
whitespace splits, word uni/bigrams + char 3-5 grams of the padded
string, CRC32-hashed into DIM=8192, L2-normalised. Stdlib only.

Operating point chosen on the held-out 20% paraphrase proxy
(2026-12-18 04:00 sweep): tau=0.35, margin=0.05, tb=0.65 gave
20 rescues / 1 rescue-FA / 0 OOD-FA, vs 23/2/0 at tb=0.6 and
14/1/0 at tau=0.38. See docs/LEARNED-FALLBACK.md.
"""
import base64
import math
import re
import zlib

from shared_heads.intent import normalise

from . import fallback_weights as _w

TAU = 0.35
MARGIN = 0.05
TB = 0.65
_MASK = re.compile(r"\d+(?:[.,]\d+)?")
_TOKEN = re.compile(r"[^\s]+")
_cache = {}


def features(text):
    low = _MASK.sub("#", normalise(text or ""))
    toks = _TOKEN.findall(low)
    grams = list(toks) + [a + " " + b for a, b in zip(toks, toks[1:])]
    padded = " " + low.strip() + " "
    for n in (3, 4, 5):
        grams += [padded[i:i + n] for i in range(len(padded) - n + 1)]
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
        rows = []
        for r in range(len(_w.LABELS_A) + len(_w.LABELS_B)):
            chunk = raw[r * _w.DIM:(r + 1) * _w.DIM]
            scale = _w.SCALES[r]
            rows.append([((b - 256) if b > 127 else b) * scale
                         for b in chunk])
        _cache["rows"] = rows
    return _cache["rows"]


def _proba(feats, row_idx, labels):
    rows = _rows()
    logits = [_w.BIASES[r] + sum(rows[r][h] * v for h, v in feats.items())
              for r in row_idx]
    top = max(logits)
    exps = [math.exp(x - top) for x in logits]
    total = sum(exps)
    return {label: e / total for label, e in zip(labels, exps)}


def predict(text):
    """(label, p_top, p_in) if the gate passes, else None."""
    feats = features(text)
    pa = _proba(feats, range(len(_w.LABELS_A)), _w.LABELS_A)
    ranked = sorted(pa.items(), key=lambda kv: -kv[1])
    (top, p1), (_, p2) = ranked[0], ranked[1]
    if p1 < TAU or p1 - p2 < MARGIN:
        return None
    pin = _proba(feats, range(len(_w.LABELS_A),
                              len(_w.LABELS_A) + len(_w.LABELS_B)),
                 _w.LABELS_B)["in"]
    if pin < TB:
        return None
    return top, p1, pin


def pin(text):
    """Head B p(in-domain) alone, for the weak-cue veto in heads.py."""
    feats = features(text)
    return _proba(feats, range(len(_w.LABELS_A),
                               len(_w.LABELS_A) + len(_w.LABELS_B)),
                  _w.LABELS_B)["in"]
