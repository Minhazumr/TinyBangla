#!/usr/bin/env python3
"""Phonetic normalization prototype: canonicalize spelling variants BEFORE the
existing v2 model, no retraining.

Principle: map a variant to the exact form seen in TRAINING (never fold clean
training words into unseen forms). A word already in the train vocabulary is
left untouched. Unknown words are corrected only when the match is UNIQUE:
  1. explicit variant/abbreviation dictionary (tk->taka, balence->balance, ...)
  2. phonetic fold key (Banglish: z/j, ph/f, sh/s, ch/c, kh/k, doubled letters;
     Bangla: ি/ী, ঁ/ং, য়/য, শ/স/ষ, ন/ণ, conjunct-break, matra-strip)
  3. consonant-skeleton key (vowel drops: bkri->bikri, pathalm->pathalam)
  4. edit-distance-1 (letter swaps / doubling / single drop)
Plus mixed-script folding: known minority-script words are converted to the
sentence's majority script (টাকা->taka in a Latin sentence, taka->টাকা in a
Bangla sentence).

Vocabulary is built ONLY from train-side sources (lexicons + train templates
in train.py / train_store.py / train_v2.py EXTRA_*), never test templates.
"""
import os, re, sys
from functools import lru_cache

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from experiments import train as P          # noqa: E402  (read-only import)
from experiments import train_store as S    # noqa: E402
from experiments import train_v2 as V2      # noqa: E402
from noise import BANGLISH_VARIANTS, BN_TO_BL, BL_TO_BN  # noqa: E402

# explicit variant -> canonical (canonical = training form)
EXPLICIT = {}
for canon, variants in BANGLISH_VARIANTS.items():
    for v in variants:
        EXPLICIT.setdefault(v, canon)
EXPLICIT.update({"tk": "taka", "bal": "balance", "exp": "expense",
                 "cust": "customer", "supp": "supplier", "paymnt": "payment",
                 "bkri": "bikri", "khoroc": "khoroch", "kto": "koto",
                 "pathalm": "pathalam", "balence": "balance", "bajar": "bazar"})


def _words_from(obj, out):
    if isinstance(obj, str):
        s = re.sub(r"\{[^}]+\}", " ", obj)
        for w in re.split(r"[\s\-/]+", s):
            w = w.strip(".,!?()[]").lower()
            if len(w) >= 2 and not any(ch.isdigit() for ch in w):
                out.add(w)
    elif isinstance(obj, dict):
        for v in obj.values():
            _words_from(v, out)
    elif isinstance(obj, (list, tuple, set)):
        for v in obj:
            _words_from(v, out)


def build_vocab():
    vocab = set()
    for src in (P.LEX, P.ACCOUNTS, P.PEOPLE, P.TRAIN_T, V2.EXTRA_P,
                S.PRODUCTS, S.CUSTOMERS, S.SUPPLIERS, S.EXPENSE_ITEMS,
                S.TRAIN_T, V2.EXTRA_S):
        _words_from(src, vocab)
    vocab |= set(BANGLISH_VARIANTS) | set(BN_TO_BL) | set(BL_TO_BN)
    vocab.discard("mode=store")
    return vocab


VOCAB = build_vocab()
LATIN_VOCAB = {w for w in VOCAB if re.fullmatch(r"[a-z']+", w)}
BN_VOCAB = {w for w in VOCAB if re.search(r"[\u0980-\u09ff]", w)}


def latin_fold(w):
    w = w.lower()
    for a, b in [("ph", "f"), ("sh", "s"), ("ch", "c"), ("kh", "k"), ("gh", "g"),
                 ("bh", "b"), ("th", "t"), ("dh", "d"), ("jh", "j"), ("z", "j"),
                 ("v", "b"), ("ee", "i"), ("oo", "u"), ("aa", "a"), ("y", "i")]:
        w = w.replace(a, b)
    w = re.sub(r"(.)\1+", r"\1", w)  # collapse doubled letters
    return w


def skeleton(w):
    return re.sub(r"[aeiou]", "", latin_fold(w))


def bn_fold(w, strip_matra=False):
    for a, b in [("ী", "ি"), ("ঈ", "ই"), ("ূ", "ু"), ("ঊ", "উ"), ("ৈ", "ে"),
                 ("ঐ", "এ"), ("ৌ", "ো"), ("ঔ", "ও"), ("ঁ", "ং"), ("য়", "য"),
                 ("ড়", "র"), ("ঢ়", "র"), ("শ", "স"), ("ষ", "স"), ("ণ", "ন"),
                 ("ট", "ত"), ("ড", "দ"), ("্", "")]:
        w = w.replace(a, b)
    w = w.replace("়", "")
    if strip_matra:
        w = re.sub(r"[ািুেো]", "", w)
    return w


def _index(vocab, keyfn):
    idx = {}
    for w in vocab:
        idx.setdefault(keyfn(w), set()).add(w)
    return idx


_LATIN_FOLD = _index(LATIN_VOCAB, latin_fold)
_LATIN_SKEL = _index(LATIN_VOCAB, skeleton)
_BN_FOLD = _index(BN_VOCAB, lambda w: bn_fold(w))
_BN_FOLD_STRIP = _index(BN_VOCAB, lambda w: bn_fold(w, strip_matra=True))


def _unique(idx, key, exclude=None):
    cands = idx.get(key, set())
    if exclude is not None:
        cands = cands - {exclude}
    return next(iter(cands)) if len(cands) == 1 else None


def _edit1(word, vocab):
    """Unique vocab word at Levenshtein distance 1, else None."""
    hits = []
    for cand in vocab:
        if abs(len(cand) - len(word)) > 1 or cand == word:
            continue
        # bounded edit distance <=1 check
        if len(cand) == len(word):
            diff = [i for i in range(len(word)) if word[i] != cand[i]]
            ok = len(diff) == 1 or (len(diff) == 2 and diff[1] == diff[0] + 1
                                    and word[diff[0]] == cand[diff[1]]
                                    and word[diff[1]] == cand[diff[0]])  # swap
        else:
            short, long = (word, cand) if len(word) < len(cand) else (cand, word)
            i = j = edits = 0
            ok = True
            while i < len(short) and j < len(long):
                if short[i] == long[j]:
                    i += 1; j += 1
                else:
                    edits += 1; j += 1
                    if edits > 1:
                        ok = False; break
            ok = ok and edits <= 1
        if ok:
            hits.append(cand)
            if len(hits) > 1:
                return None
    return hits[0] if hits else None


@lru_cache(maxsize=None)
def normalize_word(core):
    """Correct one token core (no surrounding punctuation)."""
    if any(ch.isdigit() for ch in core):
        return core
    if core.lower() in EXPLICIT:  # incl. 2-char abbreviations: tk -> taka
        return EXPLICIT[core.lower()]
    if len(core) < 3:
        return core
    if re.search(r"[\u0980-\u09ff]", core):
        if core in BN_VOCAB:
            return core
        return (_unique(_BN_FOLD, bn_fold(core))
                or _unique(_BN_FOLD_STRIP, bn_fold(core, strip_matra=True))
                or _edit1(core, BN_VOCAB)
                or core)
    lw = core.lower()
    if lw in LATIN_VOCAB:
        return core
    if lw in EXPLICIT:
        return EXPLICIT[lw]
    hit = _unique(_LATIN_FOLD, latin_fold(lw))
    if hit:
        return hit
    sk = skeleton(lw)
    if len(sk) >= 3 and len(lw) >= 4:  # guard: 'took' must not become 'taka'
        hit = _unique(_LATIN_SKEL, sk)
        if hit and latin_fold(hit)[:1] == latin_fold(lw)[:1]:
            return hit
    return _edit1(lw, LATIN_VOCAB) or core


def normalize(text):
    """Normalize a full sentence (mixed-script fold + per-word correction)."""
    prefix = ""
    body = text
    if body.startswith("[MODE=STORE] "):
        prefix, body = "[MODE=STORE] ", body[len("[MODE=STORE] "):]
    bn_letters = len(re.findall(r"[\u0980-\u09ff]", body))
    latin_letters = len(re.findall(r"[A-Za-z]", body))
    out = []
    for tok in body.split(" "):
        m = re.match(r"^([.,!?]*)(.*?)([.,!?]*)$", tok)
        lead, core, trail = m.group(1), m.group(2), m.group(3)
        if not core:
            out.append(tok)
            continue
        # mixed-script fold toward majority script (known words only)
        if latin_letters >= bn_letters and core in BN_TO_BL:
            core = BN_TO_BL[core]
        elif bn_letters > latin_letters and core.lower() in BL_TO_BN:
            core = BL_TO_BN[core.lower()]
        out.append(lead + normalize_word(core) + trail)
    return prefix + " ".join(out)


if __name__ == "__main__":
    for s in ["bajar e khoroc 500 tk", "bkri kore pelm kto taka",
              "balence kto ase", "Rahim ke 500 tk pathalm",
              "[MODE=STORE] dhare bkri Karim 250 tk",
              "বাজারএ খরচ ৫০০ টাকা", "বিকরি করে পেলাম ১০০০ টাকা",
              "দোকানের বাকি কত", "taka খরচ holo 500", "খরচ taka ৫০০",
              "just paid for lunch 500 tk", "watch took 250 from me"]:
        print(f"{s!r} -> {normalize(s)!r}")
    print("vocab latin", len(LATIN_VOCAB), "bn", len(BN_VOCAB))
