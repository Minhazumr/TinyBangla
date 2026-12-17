#!/usr/bin/env python3
"""Normalisation v2 (specialist D): standalone, stdlib-only, portable.

Why v2 exists -- measured harms of spelling/normalize.py (v1) edit-distance-1
and gaps (see docs/NORMALISATION-CALIBRATION.md):
  paini -> paint   (negation destroyed)     kinbo -> kinlo (future -> past)
  new -> nei       weather -> water         charsho -> course
  dedh -> dudh     হাজার -> বাজার (thousand -> market!)
  pachsho / 5sho / duihajar / ৫শো / পাঁচশো  (amount words: untouched, so the
  amount rule sees no amount and the gate asks / the model sees a stray word)
  500taka, ৳500, 500/-, ５００, ৫00        (untouched)

v2 rules, in order:
  1. Unicode NFKC (fullwidth digits/letters), strip bidi controls / ZWJ /
     ZWNJ / tatweel, emoji -> space (flagged). NFC recomposes Bangla
     য়/ড়/ঢ় and ো/ৌ from decomposed sequences.
  2. Digit scripts (Bangla, Devanagari, Arabic-Indic, extended) -> ASCII,
     including mixed tokens (৫00 -> 500).
  3. Currency forms: ৳500 / 500/- / 500/= -> "500 taka".
  4. Amount words -> digits: pachsho, 5sho, duihajar, arai hajar (2500),
     dedh hajar (1500), sare tin hajar (3500), পাঁচশো, আড়াই হাজার,
     five hundred, 5k, 1.5k. A bare number word converts only with a
     multiplier (sho/hajar/lakh/...) or a following currency word, so
     quantities ("tin ta shirt") are not turned into money.
  5. Attached forms: 500taka -> 500 taka; known-stem + ke/er/e/te/ta
     (bajare -> bazar e, bkashe -> bkash e, Rahimke -> Rahim ke);
     Bangla stem + কে/ের/তে/টা/গুলো; unique known+known compounds
     (rickshawvara -> rickshaw vara).
  6. Abbreviations (unambiguous only): bksh, acct, pymt, rcvd, cust, ...
     Ambiguous ones (dr, cr, db, sal) are deliberately NOT expanded.
  7. Mixed script: known minority-script words fold to the majority script.
  8. Phonetic fold / consonant-skeleton correction of unknown words, only
     on a UNIQUE vocabulary match (as v1). Edit-distance-1 is REMOVED:
     it caused every harm listed above. Protected words (negation, future,
     modal, temporal, number words) are never rewritten by steps 6-8.

Tiers: "safe" = steps 1-4 only (unicode/digits/currency/amount words;
suitable for the store head, which was trained with NO normalisation).
"full" = all steps (personal head was trained with v1 full).
"explicit" = legacy Kotlin behaviour (448-entry map only), for ablation.

analyse() also returns diagnostics for the abstention layer: amount
candidates, unknown-token ratio, script mix, and flags (negation, future,
range, negative, phone-like, multi-amount, ...). Normalisation never
invents an amount: ranges/negatives/phone numbers are flagged, not picked.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from functools import lru_cache

from amount_parser import Amount, amount_phrases, parse_amounts  # noqa: F401
from normalisation_tables import (  # noqa: F401
    ABBREV, BN_TO_BL, BL_TO_BN, BN_VOCAB, CURRENCY_WORDS, EXPLICIT,
    FRACTION_PREFIX, FUTURE, HALF_PREFIX, LATIN_VOCAB, MULTIPLIERS,
    NEGATION, PROTECTED, QUARTER_LESS, TYPO_MAP, UNITS)


# compound amount token: pachsho / duihajar / পাঁচশো / 5sho / 2hajar
_DIGIT_MAP = {}
for _base in (0x09E6, 0x0966, 0x0660, 0x06F0):  # Bangla, Devanagari, Arabic-Indic x2
    for _i in range(10):
        _DIGIT_MAP[chr(_base + _i)] = str(_i)
_DIGIT_TABLE = str.maketrans(_DIGIT_MAP)
_STRIP = dict.fromkeys([0x200B,0x200C,0x200D,0xFEFF,0x202A,0x202B,0x202C,0x202D,0x202E,0x2060,0x0640], None)
_BN_RE = re.compile("[\u0980-\u09ff]")
_CUES = {"bought", "buy", "spent", "spend", "paid", "pay", "kinlam",
         "khoroch", "laglo", "sold", "sell", "bikri", "received",
         "pelam", "elo", "income", "salary", "beton", "sent", "send",
         "pathalam", "gave", "transfer", "joma", "baki", "balance",
         "koto", "ferot", "return", "stock", "expense", "কিনলাম",
         "খরচ", "লাগলো", "বিক্রি", "পেলাম", "এলো", "বেতন", "পাঠালাম",
         "জমা", "বাকি", "কত", "ব্যালেন্স", "ফেরত", "শেষ", "দিলাম",
         "dilam", "dilo", "shodh", "শোধ"}
_ACCOUNTS = {"bkash", "nagad", "rocket", "bank", "cash", "বিকাশ", "নগদ",
             "রকেট", "ব্যাংক", "ক্যাশ"}
_LATIN_RE = re.compile(r"[A-Za-z]")


@dataclass
class NormResult:
    text: str
    original: str
    tier: str
    transforms: list = field(default_factory=list)
    flags: set = field(default_factory=set)
    amounts: list = field(default_factory=list)
    unknown_ratio: float = 0.0
    content_tokens: list = field(default_factory=list)

    @property
    def amount_present(self) -> bool:
        return any(not ({"phone_like", "id_like", "quantity"}
                        & set(a.flags)) for a in self.amounts)


def _unicode_clean(text: str, flags: set) -> str:
    t = unicodedata.normalize("NFKC", text)
    t = t.translate(_STRIP)
    t = unicodedata.normalize("NFC", t)   # recompose য়/ড়/ো/ৌ
    out = []
    for ch in t:
        if ord(ch) >= 0x1F000 or 0x2600 <= ord(ch) <= 0x27BF or ord(ch) == 0xFE0F:
            flags.add("emoji")
            out.append(" ")
        else:
            out.append(ch)
    return "".join(out).translate(_DIGIT_TABLE)


def _currency_forms(t: str) -> str:
    t = re.sub(r"৳\s*(\d[\d,]*(?:\.\d+)?)", r"\1 taka", t)
    t = re.sub(r"(\d[\d,]*(?:\.\d+)?)\s*/[-=]", r"\1 taka", t)
    t = re.sub(r"(\d[\d,]*(?:\.\d+)?)(taka|tk|bdt)\b", r"\1 \2", t, flags=re.I)
    t = re.sub(r"(\d[\d,]*(?:\.\d+)?)(টাকা|টাকার|টাকায়)", r"\1 \2", t)
    return t


def latin_fold(w: str) -> str:
    w = w.lower()
    for a, b in [("ph", "f"), ("sh", "s"), ("ch", "c"), ("kh", "k"),
                 ("gh", "g"), ("bh", "b"), ("th", "t"), ("dh", "d"),
                 ("jh", "j"), ("z", "j"), ("v", "b"), ("ee", "i"),
                 ("oo", "u"), ("aa", "a"), ("y", "i")]:
        w = w.replace(a, b)
    return re.sub(r"(.)\1+", r"\1", w)


def _skeleton(w: str) -> str:
    return re.sub(r"[aeiou]", "", latin_fold(w))


def bn_fold(w: str, strip_matra: bool = False) -> str:
    for a, b in [("ী", "ি"), ("ঈ", "ই"), ("ূ", "ু"), ("ঊ", "উ"),
                 ("ৈ", "ে"), ("ঐ", "এ"), ("ৌ", "ো"), ("ঔ", "ও"),
                 ("ঁ", "ং"), ("য়", "য"), ("ড়", "র"), ("ঢ়", "র"),
                 ("শ", "স"), ("ষ", "স"), ("ণ", "ন"), ("ট", "ত"),
                 ("ড", "দ"), ("্", "")]:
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


def _vowel_len(w: str) -> str:
    # doubled-vowel typos: hoolo->holo, kooto->koto (latin_fold maps
    # oo->u, which folds these AWAY from the canonical form)
    return re.sub(r"([aeiou])\1+", r"\1", w.lower())


_LATIN_FOLD = _index(LATIN_VOCAB, latin_fold)
_LATIN_SKEL = _index(LATIN_VOCAB, _skeleton)
_LATIN_VLEN = _index(LATIN_VOCAB, _vowel_len)
_BN_FOLD = _index(BN_VOCAB, bn_fold)
_BN_FOLD_STRIP = _index(BN_VOCAB, lambda w: bn_fold(w, strip_matra=True))
KNOWN = LATIN_VOCAB | BN_VOCAB | set(EXPLICIT) | set(EXPLICIT.values()) | \
    set(ABBREV) | set(ABBREV.values()) | PROTECTED | set(UNITS) | \
    set(MULTIPLIERS) | set(BN_TO_BL) | set(BN_TO_BL.values()) | \
    set(BL_TO_BN) | CURRENCY_WORDS | {
        "the", "a", "an", "for", "to", "from", "on", "in", "of", "and",
        "my", "me", "i", "is", "was", "today", "please", "account",
        "quantity", "piece", "gram", "litre", "invoice", "advance",
        "mobile", "phone", "electricity", "government", "university",
        "school", "department", "ammur", "ammu", "abbu", "baba", "ma",
        "vai", "bhai", "bon", "wife", "husband", "mom", "mother",
        "father", "brother", "sister", "friend", "landlord",
        "আম্মু", "আব্বু", "মা", "বাবা", "ভাই", "বোন", "স্ত্রী"}


def _unique(idx, key):
    cands = idx.get(key, set())
    return next(iter(cands)) if len(cands) == 1 else None


_LATIN_SUFFIXES = ("gulo", "der", "ke", "er", "te", "ta", "ti", "e")
_BN_SUFFIXES = ("গুলো", "দের", "কে", "এর", "তে", "টা", "টি", "য়", "ে")


def _split_suffix(core: str):
    """bajare->bazar e, Rahimke->Rahim ke, বাজারে->বাজার এ (unknown tokens)."""
    low = core.lower()
    if low in KNOWN or core in KNOWN:
        return None
    if _BN_RE.search(core):
        for suf in _BN_SUFFIXES:
            if core.endswith(suf) and len(core) > len(suf) + 1:
                stem = core[:-len(suf)]
                if stem in BN_VOCAB or stem in BN_TO_BL:
                    return stem + " " + ("এ" if suf in ("ে", "য়") else suf)
        return None
    for suf in _LATIN_SUFFIXES:
        if low.endswith(suf) and len(low) > len(suf) + 2:
            stem = core[:-len(suf)]
            if stem.lower() in KNOWN or (suf in ("ke", "er")
                                         and stem[:1].isupper()):
                stem = EXPLICIT.get(stem.lower(),
                                    ABBREV.get(stem.lower(), stem))
                return stem + " " + suf
    return None


def _split_compound(core: str):
    low = core.lower()
    if low in KNOWN or len(low) < 7 or not low.isalpha():
        return None
    hits = [(low[:i], low[i:]) for i in range(3, len(low) - 2)
            if low[:i] in LATIN_VOCAB and low[i:] in LATIN_VOCAB]
    return hits[0][0] + " " + hits[0][1] if len(hits) == 1 else None


_FORBID_FUZZY = PROTECTED | set(UNITS) | set(MULTIPLIERS) | set(NEGATION)


def _edit_dist(a: str, b: str, cap: int = 2) -> int:
    if abs(len(a) - len(b)) > cap:
        return cap + 1
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1,
                         prev[j - 1] + (ca != cb))
        prev = cur
    return prev[-1]


def _guarded_long_fuzzy(low: str):
    """Typo-heavy recovery, narrowly gated (2026-12-17 Gemini consult).

    Only long Latin tokens (>=8), edit distance <=2, same first letter and
    same 3-letter consonant-skeleton prefix, unique best candidate with a
    strict margin. Protected/negation/amount words are forbidden as both
    source-neighbour (abstain) and target, so negation/amounts/direction
    can never be created or destroyed. Broader fuzzy variants measured
    harmful on light noise (weather->water class) and are not shipped.
    """
    if len(low) < 8 or low in _FORBID_FUZZY:
        return None
    if any(abs(len(p) - len(low)) <= 1 and _edit_dist(low, p, 1) <= 1
           for p in _FORBID_FUZZY):
        return None
    sk = _skeleton(low)[:3]
    scored = []
    for cand in LATIN_VOCAB:
        if cand in _FORBID_FUZZY or cand[:1] != low[:1] \
                or abs(len(cand) - len(low)) > 2 \
                or _skeleton(cand)[:3] != sk:
            continue
        d = _edit_dist(low, cand, 2)
        if d <= 2:
            scored.append((d, cand))
    if not scored:
        return None
    scored.sort()
    if len(scored) > 1 and scored[1][0] <= scored[0][0]:
        return None
    return scored[0][1]


def _near_forbidden(low: str) -> bool:
    return any(abs(len(p) - len(low)) <= 1 and _edit_dist(low, p, 1) <= 1
               for p in _FORBID_FUZZY)


def _transposition(low: str):
    """Adjacent-swap typo -> unique vocab/EXPLICIT canonical (len>=4).

    Protected/negation/amount words are forbidden as source-neighbour
    and target, same guard as _guarded_long_fuzzy."""
    if len(low) < 4 or low in _FORBID_FUZZY or _near_forbidden(low):
        return None
    hits = set()
    for i in range(len(low) - 1):
        if low[i] == low[i + 1]:
            continue
        sw = low[:i] + low[i + 1] + low[i] + low[i + 2:]
        if sw in LATIN_VOCAB and sw not in _FORBID_FUZZY:
            hits.add(sw)
        elif sw in EXPLICIT and EXPLICIT[sw] not in _FORBID_FUZZY:
            hits.add(EXPLICIT[sw])
    return next(iter(hits)) if len(hits) == 1 else None


@lru_cache(maxsize=8192)
def _correct_word(core: str) -> str:
    low = core.lower()
    if low in PROTECTED or core in PROTECTED:
        return core
    if low in ABBREV:
        return ABBREV[low]
    if low in EXPLICIT:
        return EXPLICIT[low]
    if any(ch.isdigit() for ch in core) or len(core) < 3:
        # Bangla 2-codepoint words are real words (হল/টক/আছ): unique
        # bn fold/strip recovery only; Latin short tokens stay untouched
        # (mt/pr skeleton collisions are ambiguous).
        if len(core) == 2 and _BN_RE.search(core) and core not in BN_VOCAB:
            return (_unique(_BN_FOLD, bn_fold(core))
                    or _unique(_BN_FOLD_STRIP, bn_fold(core, strip_matra=True))
                    or core)
        return core
    split = _split_suffix(core) or _split_compound(core)
    if split:
        return split
    if low in TYPO_MAP:
        return TYPO_MAP[low]
    if core in TYPO_MAP:
        return TYPO_MAP[core]
    if _BN_RE.search(core):
        if core in BN_VOCAB:
            return core
        return (_unique(_BN_FOLD, bn_fold(core))
                or _unique(_BN_FOLD_STRIP, bn_fold(core, strip_matra=True))
                or core)
    if low in LATIN_VOCAB:
        return core
    hit = _unique(_LATIN_FOLD, latin_fold(low))
    if hit:
        return hit
    hit = _unique(_LATIN_VLEN, _vowel_len(low))
    if hit and hit not in _FORBID_FUZZY and low not in _FORBID_FUZZY:
        return hit
    hit = _transposition(low)
    if hit:
        return hit
    sk = _skeleton(low)
    # Vowel-drop skeleton recovery (wllt->wallet, hte->hate): unique,
    # same first fold letter, canonical no shorter than the typo and
    # at most 2 longer -- weather->water (canonical shorter) and
    # tin->in class harms stay blocked; forbidden words never target.
    if len(sk) >= 2 and len(low) >= 3 and low not in _FORBID_FUZZY \
            and not _near_forbidden(low):
        hit = _unique(_LATIN_SKEL, sk)
        if hit and hit not in _FORBID_FUZZY \
                and latin_fold(hit)[:1] == latin_fold(low)[:1] \
                and 0 <= len(hit) - len(low) <= 2:
            return hit
    return _guarded_long_fuzzy(low) or core  # no broad edit-distance


def _explicit_only(text: str) -> str:
    prefix, body = "", text
    if body.startswith("[MODE=STORE] "):
        prefix, body = "[MODE=STORE] ", body[len("[MODE=STORE] "):]
    out = []
    for tok in body.split(" "):
        m = re.match(r"^([.,!?;:]*)(.*?)([.,!?;:]*)$", tok)
        lead, core, trail = m.groups()
        out.append(lead + EXPLICIT.get(core.lower(),
                                       TYPO_MAP.get(core.lower(),
                                                    TYPO_MAP.get(core, core))) + trail
                   if core else tok)
    return prefix + " ".join(out)


def analyse(text: str, tier: str = "full") -> NormResult:
    flags: set = set()
    transforms: list = []
    if tier == "explicit":
        out = _explicit_only(text)
        res = NormResult(out, text, tier)
        res.amounts = parse_amounts(out, text)
        _diagnostics(res)
        return res
    prefix, body = "", text
    if body.startswith("[MODE=STORE] "):
        prefix, body = "[MODE=STORE] ", body[len("[MODE=STORE] "):]
    body = _unicode_clean(body, flags)
    body = _currency_forms(body)
    body = re.sub(r"([.,!?;:])(?=[^\s\d])", r"\1 ", body)
    tokens = body.split()
    tokens = amount_phrases(tokens, transforms)
    if tier == "full":
        bn_letters = len(_BN_RE.findall(body))
        latin_letters = len(_LATIN_RE.findall(body))
        if bn_letters and latin_letters:
            flags.add("mixed_script")
        out_tokens = []
        for tok in tokens:
            m = re.match(r"^([.,!?;:]*)(.*?)([.,!?;:]*)$", tok)
            lead, core, trail = m.groups()
            if not core:
                out_tokens.append(tok)
                continue
            if latin_letters >= bn_letters and core in BN_TO_BL:
                core = BN_TO_BL[core]
                transforms.append(f"{tok}->script_fold")
            elif bn_letters > latin_letters and core.lower() in BL_TO_BN:
                core = BL_TO_BN[core.lower()]
                transforms.append(f"{tok}->script_fold")
            fixed = _correct_word(core)
            if fixed != core:
                transforms.append(f"{core}->{fixed}")
            out_tokens.append(lead + fixed + trail)
        tokens = out_tokens
    out = prefix + " ".join(tokens)
    res = NormResult(out, text, tier, transforms, flags)
    res.amounts = parse_amounts(out, text)
    _diagnostics(res)
    return res


def _diagnostics(res: NormResult) -> None:
    body = res.text.replace("[MODE=STORE] ", "")
    toks = [t.strip(".,!?;:()[]").lower() for t in body.split()]
    toks = [t for t in toks if t]
    content = [t for t in toks if not re.fullmatch(r"\d[\d,]*(?:\.\d+)?", t)
               and t not in CURRENCY_WORDS]
    res.content_tokens = content
    unknown = [t for t in content if t not in KNOWN
               and not t[:1].isupper()]
    res.unknown_ratio = len(unknown) / len(content) if content else 0.0
    tokset = set(toks)
    if not toks:
        res.flags.add("empty")
    if tokset & NEGATION:
        res.flags.add("negation")
    if tokset & FUTURE:
        res.flags.add("future")
    if len(toks) > 25:
        res.flags.add("long")
    if re.search(r"https?://|www\.", res.original):
        res.flags.add("url")
    real = [a for a in res.amounts
            if not ({"phone_like", "id_like", "quantity"} & set(a.flags))]
    if len(real) > 1:
        res.flags.add("multi_amount")
    for a in res.amounts:
        res.flags.update(a.flags)
    if res.unknown_ratio >= 0.6 and len(content) >= 2:
        res.flags.add("unknown_high")
    if tokset & _CUES:
        res.flags.add("has_cue")
    if tokset & _ACCOUNTS:
        res.flags.add("account_cue")


def normalize(text: str, tier: str = "full") -> str:
    return analyse(text, tier).text


if __name__ == "__main__":
    for s in ["bajar e khoroc 500 tk", "bajare pachsho taka khoroch",
              "bazar 5sho taka", "পাঁচশো টাকা বাজার", "duihajar taka beton",
              "arai hajar taka vara", "sare tin hajar taka",
              "taka paini", "kalke bazar kinbo 500 taka",
              "new shirt kinlam 800", "সাড়ে তিন হাজার টাকা",
              "500taka bazar", "৳500 bazar", "bkashe 500 pathalam",
              "Rahimke 500 dilam", "rickshawvara 80", "charsho ponchash taka",
              "dedh hajar taka", "আমার বিকাশে কত টাকা আছে"]:
        r = analyse(s)
        print(f"{s!r} -> {r.text!r} amounts={[a.value for a in r.amounts]} "
              f"flags={sorted(r.flags)}")
