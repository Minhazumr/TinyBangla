#!/usr/bin/env python3
"""Lexicon matcher: normalise (case/hyphen/punct/spacing, Bangla digits) then
longest token-boundary match; squashed (space-removed) fallback for forms like
'cocacola' / 'maxcola'. Ambiguous or tied matches abstain (return category None).
Pure stdlib; same logic is portable to Kotlin (hash map + longest match)."""
import json, os, re, unicodedata

BN_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")

def normalize(text):
    s = unicodedata.normalize("NFC", text).lower().translate(BN_DIGITS)
    s = s.replace("'", "").replace("’", "")
    s = re.sub(r"[-_/.,!?;:()\[\]{}|]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

def squash(s):
    return s.replace(" ", "")

class Lexicon:
    def __init__(self, entries):
        self.entries = entries
        self.by_variant = {}   # normalized variant -> entry
        self.by_squashed = {}  # squashed variant -> entry (only if unambiguous)
        squashed_collide = set()
        for e in entries:
            for v in e["variants"]:
                nv = normalize(v)
                if nv:
                    self.by_variant.setdefault(nv, e)
                sq = squash(nv)
                if sq in self.by_squashed and self.by_squashed[sq] is not e:
                    squashed_collide.add(sq)
                else:
                    self.by_squashed[sq] = e
        for sq in squashed_collide:
            del self.by_squashed[sq]
        self.max_words = max(len(v.split()) for v in self.by_variant)

    @classmethod
    def load(cls, path=None):
        path = path or os.path.join(os.path.dirname(os.path.abspath(__file__)), "lexicon.json")
        with open(path, encoding="utf-8") as f:
            return cls(json.load(f)["entries"])

    def match(self, text):
        """Return dict(entry, matched_variant, how) or None. Ambiguous entries
        are returned with category_proposed='ambiguous' so caller must ask."""
        s = normalize(text)
        tokens = s.split()
        best = None  # (n_words, n_chars, entry, variant)
        for n in range(min(self.max_words, len(tokens)), 0, -1):
            for i in range(len(tokens) - n + 1):
                cand = " ".join(tokens[i:i + n])
                e = self.by_variant.get(cand)
                if e is not None:
                    key = (n, len(cand))
                    if best is None or key > best[0]:
                        best = (key, e, cand)
            if best is not None:
                break  # longest word-count wins; do not fall to shorter
        if best is not None:
            return {"entry": best[1], "matched_variant": best[2], "how": "exact"}
        # squashed fallback: a token window whose space-removed form equals a
        # variant's space-removed form (e.g. 'starkabab' == 'star kabab').
        # Equality only, never substring, to avoid false hits inside unseen words.
        best = None
        for n in range(1, min(self.max_words, len(tokens)) + 1):
            for i in range(len(tokens) - n + 1):
                sq = squash(" ".join(tokens[i:i + n]))
                if len(sq) < 4:
                    continue
                e = self.by_squashed.get(sq)
                if e is not None and (best is None or len(sq) > best[0]):
                    best = (len(sq), e, sq)
        if best is not None:
            return {"entry": best[1], "matched_variant": best[2], "how": "squashed"}
        return None

def hybrid_category(match_result, model_category, schema="current"):
    """schema='current': soft_drink lexicon hit -> dining.
    schema='new': soft_drink is its own category.
    schema='subcategory': returns (dining, soft_drink) tuple handling is caller's;
    here returns top-level dining and caller reads subcategory from match.
    No hit / ambiguous hit -> model category (fallback)."""
    if match_result is None:
        return model_category, "model_fallback"
    e = match_result["entry"]
    if e["category_proposed"] == "ambiguous":
        return model_category, "ambiguous_abstain_model"
    if schema == "new":
        return e["category_proposed"], "lexicon"
    return e["category_current"], "lexicon"

_EXPENSE_CATS = frozenset(
    "groceries dining transport bills rent health education shopping "
    "entertainment".split())
_INCOME_FRAME = re.compile(
    r"\b(salary|income|refund|pelam|pailam|peyechi|dhukse|aslo|"
    r"বেতন|পেলাম|পেয়েছি|ঢুকেছে)\b")

def hybrid_prediction(match_result, text, model_intent, model_category,
                      confidence, threshold=0.85):
    """Selective override, plus exact-brand rule (2026-12-17).

    A generic cue overrides only below ``threshold`` (full override
    regressed dev 92.17% -> 90.33%). An exact distinctive-brand hit
    (subcategory contains ``brand``) overrides category at any
    confidence -- bare-brand rows were the below-60 slice and every
    remaining miss was an exact brand hit blocked by the gate --
    and, in an amount frame with no income verb, also fixes intent
    to expense (Frooto/Red Bull/Monas read as income/refund/salary).
    Ambiguous hits never override."""
    if match_result is None:
        return model_intent, model_category, "model_fallback"
    e = match_result["entry"]
    if e["category_proposed"] == "ambiguous":
        return model_intent, model_category, "ambiguous_abstain_model"
    is_brand = "brand" in (e.get("subcategory") or "") or \
        (e.get("canonical") or "")[:1].isupper()
    if not is_brand and confidence >= threshold:
        return model_intent, model_category, "model_confident"
    intent = model_intent
    if e["category_current"] in _EXPENSE_CATS and \
            re.search(r"\d", normalize(text)) and \
            not _INCOME_FRAME.search(normalize(text)):
        intent = "expense"
    return intent, e["category_current"], \
        "lexicon_brand" if is_brand else "lexicon"
