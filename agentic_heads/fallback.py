"""Learned two-head+TO fallback (Adam dual16k, 2026-12-18 17:00).

Strictly fallback-only: heads.py invokes this ONLY when the
rule+model hybrid leaves a clause unresolved for
insufficient_evidence / rule_model_disagree / close_evidence. It
never vetoes rule agreement, a resolved label, or any deterministic
safety guard (guards run after it in classify_clause). Head A is a
5-class intent head trained in-domain only; Head B is a binary
in/ood gate so OOD mass does not compete inside the intent softmax;
the TO head disambiguates task vs order when they are Head A's
top-2. Gemini 2026-12-18 16:39 approved wiring after Adam+dual-view
lifted clean R1-R7 LORO HeadA+TO to 93.12% (l2=1e-4 +
struct_w=0.1 sweep) and HeadB recall@OOD95 to 90.5%, zero new data, Round 8 held.

Features match training exactly: amounts masked to '#', word
uni/bigrams (unicode word tokens) + char 3-5 grams of the padded
string, PLUS the same grams of a deterministic Bangla->Latin
transliteration (dual view, so Bangla script and Banglish share
grams), CRC32-hashed into DIM=16384, L2-normalised. Stdlib only.

Operating point from LORO OOF calibration: tau=0.55, margin=0.10,
tb=0.50 (tau raised from 0.40: bare FYI
notices like 'heads up: the server is down' scored p_top=0.52) (learned-only strict point pin>=0.6/top>=0.5/margin>=0.25
gives resolved-ok 1103/1440, FA 1.90%, OOD-ask 599/608; the
fallback-only gate is looser because rules resolve first and the
safety guards + weak-cue pin veto still run). See
docs/LEARNED-FALLBACK.md.
"""
import base64
import math
import re
import zlib

from shared_heads.intent import normalise

from . import fallback_weights as _w

TAU = 0.55
MARGIN = 0.10
TB = 0.70  # 2026-12-19 R1-R10 OOF: FA45/3128=1.44% OOD97.5% (0.60: FA48)
# Zero rule-evidence tier (Gemini 2026-12-18 19:01, R1-R8 LORO OOF
# sweep: two-tier gate +30 ok / +4 FA / OOD 95.6% vs shipped gate;
# FA<=1.5% unreachable, rule FAs alone 1.87% pooled).
TAU_ZERO = 0.55
MARGIN_ZERO = 0.15
TB_ZERO = 0.65
_MASK = re.compile(r"\d+(?:[.,]\d+)?")
_TOKEN = re.compile(r"[^\W_]+", re.UNICODE)
_cache = {}

_CONS = {'ক': 'k', 'খ': 'kh', 'গ': 'g', 'ঘ': 'gh', 'ঙ': 'ng', 'চ': 'ch',
         'ছ': 'chh', 'জ': 'j', 'ঝ': 'jh', 'ঞ': 'n', 'ট': 't', 'ঠ': 'th',
         'ড': 'd', 'ঢ': 'dh', 'ণ': 'n', 'ত': 't', 'থ': 'th', 'দ': 'd',
         'ধ': 'dh', 'ন': 'n', 'প': 'p', 'ফ': 'f', 'ব': 'b', 'ভ': 'bh',
         'ম': 'm', 'য': 'j', 'র': 'r', 'ল': 'l', 'শ': 'sh', 'ষ': 'sh',
         'স': 's', 'হ': 'h', 'ড়': 'r', 'ঢ়': 'rh', 'য়': 'y', 'ৎ': 't'}
_VOW = {'অ': 'o', 'আ': 'a', 'ই': 'i', 'ঈ': 'i', 'উ': 'u', 'ঊ': 'u',
        'ঋ': 'ri', 'এ': 'e', 'ঐ': 'oi', 'ও': 'o', 'ঔ': 'ou'}
_SIGN = {'া': 'a', 'ি': 'i', 'ী': 'i', 'ু': 'u', 'ূ': 'u', 'ৃ': 'ri',
         'ে': 'e', 'ৈ': 'oi', 'ো': 'o', 'ৌ': 'ou', 'ং': 'ng', 'ঃ': 'h',
         'ঁ': ''}


def translit(s):
    out = []
    i = 0
    while i < len(s):
        c = s[i]
        if c in _CONS:
            base = _CONS[c]
            if i + 1 < len(s) and s[i + 1] == '্':
                out.append(base)
                i += 2
                continue
            if i + 1 < len(s) and s[i + 1] in _SIGN:
                out.append(base + _SIGN[s[i + 1]])
                i += 2
                continue
            out.append(base + 'o')
            i += 1
            continue
        if c in _VOW:
            out.append(_VOW[c])
            i += 1
            continue
        if c in _SIGN:
            out.append(_SIGN[c])
            i += 1
            continue
        out.append(c)
        i += 1
    r = ''.join(out)
    r = re.sub(r'bh', 'v', r)
    r = re.sub(r'chh', 'ch', r)
    r = re.sub(r'sh', 's', r)
    r = re.sub(r'o(?=[bcdfghjklmnpqrstvwxyz]($| ))', '', r)
    return r


_STRUCT = [
    ('qmark', '\\?'),
    ('digit', '\\d'),
    ('taka', 'taka|tk\\b|টাকা'),
    ('time', 'kal|ajke|agami|bikel|sokal|rat|dupur|কাল|আজ|আগামী|বিকেল|সকাল|রাত|দুপুর|tomorrow|today|tonight'),
    ('neg', "\\bna\\b|\\bno\\b|not|না|নয়|don't|never"),
    ('self', '\\bami\\b|\\bamar\\b|আমি|আমার|\\bi\\b|my '),
    ('you', '\\btumi\\b|\\btui\\b|\\bapni\\b|তুমি|তুই|আপনি|you'),
    ('please', 'please|plz|দয়া|ektu|একটু'),
    ('imp_dao', '\\bdao\\b|\\bdio\\b|\\bden\\b|দাও|দিও|দেন|give|send|pathao|pathan|পাঠাও|পাঠান'),
    ('imp_koro', '\\bkoro\\b|\\bkoren\\b|\\bkor\\b|করো|করেন|কর|do it|make'),
    ('imp_ano', '\\bano\\b|\\banen\\b|আনো|আনেন|bring|fetch|kine|কিনে|keno|কেনো|buy'),
    ('imp_dako', '\\bdako\\b|\\bdaken\\b|ডাকো|ডাকেন|call|book|order'),
    ('future_self', '\\b\\w+bo\\b|\\b\\w+বো\\b|korbo|anbo|jabo|dibo|করব|আনব|যাব|দিব|will '),
    ('remind', 'mone|মনে|remind|bhule|ভুলে|alarm'),
    ('qword', 'kobe|kothay|koto|ki\\b|keno|কবে|কোথায়|কত|কী|কেন|when|where|how|what'),
    ('service', 'plumber|mistri|electrician|মিস্ত্রি|mechanic|technician|repair|thik kore|ঠিক'),
    ('shop', 'dokan|bajar|দোকান|বাজার|shop|market|delivery|courier'),
    ('moneyverb', 'payment|pay|bill|বিল|খরচ|khoroch|dam\\b|দাম|price'),
    ('bn_script', '[\\u0980-\\u09FF]'),
    ('latin', '[a-z]'),
    ('excl', '!'),
    ('urgent', 'urgent|joldi|তাড়াতাড়ি|taratar|ekhoni|এখনই|now'),
    ('family', 'ma\\b|baba|bhai|bon|মা|বাবা|ভাই|বোন|wife|husband'),
    ('doc', 'file|document|kagoj|কাগজ|report|email|mail|chithi|চিঠি'),
]
_STRUCT_RE = [(n, re.compile(p)) for n, p in _STRUCT]


def _struct_feats(low, toks):
    v = [1.0 if rx.search(low) else 0.0 for _, rx in _STRUCT_RE]
    v += [min(len(toks), 20) / 20.0, 1.0 if len(toks) <= 3 else 0.0,
          1.0 if len(toks) >= 10 else 0.0,
          sum(1 for ch in low if '\u0980' <= ch <= '\u09ff')
          / max(1, len(low))]
    return v  # 28 dims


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
    feats = {h: v / norm for h, v in feats.items()}
    toks = _TOKEN.findall(low)
    for j, v in enumerate(_struct_feats(low, toks)):
        if v:
            feats[_w.DIM + j] = v * _w.STRUCT_W
    return feats


def _rows():
    if "rows" not in _cache:
        raw = base64.b85decode(_w.WEIGHTS_B85)
        rows = []
        n = len(_w.LABELS_A) + len(_w.LABELS_B) + len(_w.LABELS_TO)
        for r in range(n):
            rowlen = _w.DIM + _w.STRUCT_DIMS
            chunk = raw[r * rowlen:(r + 1) * rowlen]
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


def predict(text, rule_max=1):
    """(label, p_top, p_in) if the gate passes, else None.

    rule_max is the hybrid's top rule score: zero-evidence clauses
    use the stricter TAU_ZERO/MARGIN_ZERO/TB_ZERO tier instead of
    being blocked outright (R8: fallback fired only 5x, 36 asks)."""
    feats = features(text)
    pa = _proba(feats, range(len(_w.LABELS_A)), _w.LABELS_A)
    ranked = sorted(pa.items(), key=lambda kv: -kv[1])
    (top, p1), (second, p2) = ranked[0], ranked[1]
    tau, margin, tb = ((TAU_ZERO, MARGIN_ZERO, TB_ZERO)
                       if rule_max == 0 else (TAU, MARGIN, TB))
    if p1 < tau or p1 - p2 < margin:
        return None
    pin = _proba(feats, range(len(_w.LABELS_A),
                              len(_w.LABELS_A) + len(_w.LABELS_B)),
                 _w.LABELS_B)["in"]
    if pin < tb:
        return None
    if {top, second} == {"task", "order"}:
        base = len(_w.LABELS_A) + len(_w.LABELS_B)
        ptask = _proba(feats, range(base, base + len(_w.LABELS_TO)),
                       _w.LABELS_TO)["task"]
        top = "task" if ptask >= 0.5 else "order"
    return top, p1, pin


def ptask(text):
    """TO head p(task), for weak rule-fired task/order adjudication."""
    feats = features(text)
    base = len(_w.LABELS_A) + len(_w.LABELS_B)
    return _proba(feats, range(base, base + len(_w.LABELS_TO)),
                  _w.LABELS_TO)["task"]


def pin(text):
    """Head B p(in-domain) alone, for the weak-cue veto in heads.py."""
    feats = features(text)
    return _proba(feats, range(len(_w.LABELS_A),
                               len(_w.LABELS_A) + len(_w.LABELS_B)),
                  _w.LABELS_B)["in"]


# Per-final-label disagree veto (Gemini 2026-12-20 00:05 approved
# wiring; clean R1-R11 LORO nested PASS ok2280/2400=95.00%,
# FA51/3488=1.46%, OOD-ask 1053/1088=96.8%): when Head A's top
# label disagrees with the resolved label at/above the resolved
# label's threshold, heads.py asks instead of resolving.
DISAGREE_THR = {"query": 0.50, "order": 0.55, "task": 0.60,
                "reminder": 0.60, "commitment": 0.70}


def atop(text):
    """Head A (top label, p_top) alone, for the disagree veto."""
    feats = features(text)
    pa = _proba(feats, range(len(_w.LABELS_A)), _w.LABELS_A)
    return max(pa.items(), key=lambda kv: kv[1])


def disagrees(text, label):
    """True when Head A top != label at/above label's threshold."""
    thr = DISAGREE_THR.get(label)
    if thr is None:
        return False
    top, p1 = atop(text)
    return top != label and p1 >= thr
