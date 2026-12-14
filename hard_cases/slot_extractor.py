#!/usr/bin/env python3
"""Rule/dictionary slot extractor baseline: person + account.

No ML, no training. Dictionary covers family terms, a fixed list of common
given names, and payment-rail spellings (EN/Banglish/Bangla). Generic
patterns catch unseen names in two positions:
  - capitalised token after to/for/paid/send (EN), or before ke/kache (BL)
  - unknown Bangla stem before the dative suffix কে (returned as surface
    form; canonicalisation of unseen Bangla names is NOT attempted)
Canonical person labels: mom/baba/vai/bon/wife or Titlecase given name.
Canonical account labels: bKash/Nagad/Rocket/bank/cash.
Note: নগদ is treated as the Nagad rail when it appears as an account cue
(নগদে / নগদ দিয়ে / নগদ থেকে); bare নগদ meaning "cash" is ambiguous and
is a known limitation. ক্যাশ is the unambiguous cash cue in Bangla text.
"""
import re

# --- person dictionary: surface (lowercase for latin) -> canonical ---
FAMILY = {
    # mom
    "mom": "mom", "mother": "mom", "ma": "mom", "ammu": "mom", "amma": "mom",
    "মা": "mom", "আম্মু": "mom", "আম্মা": "mom", "মায়ের": "mom", "আম্মুর": "mom",
    # baba
    "baba": "baba", "father": "baba", "dad": "baba", "abbu": "baba", "abba": "baba",
    "বাবা": "baba", "আব্বু": "baba", "আব্বা": "baba", "বাবার": "baba", "আব্বুর": "baba",
    # vai (brother)
    "vai": "vai", "bhai": "vai", "brother": "vai", "ভাই": "vai", "ভাইয়ের": "vai",
    # bon (sister)
    "bon": "bon", "sister": "bon", "বোন": "bon",
    # wife
    "wife": "wife", "bou": "wife", "বউ": "wife", "স্ত্রী": "wife",
}
NAMED = {
    "arif": "Arif", "rahim": "Rahim", "karim": "Karim", "tanvir": "Tanvir",
    "nusrat": "Nusrat", "sakib": "Sakib", "hasan": "Hasan", "farhana": "Farhana",
    "আরিফ": "Arif", "রহিম": "Rahim", "করিম": "Karim", "তানভীর": "Tanvir",
    "নুসরাত": "Nusrat", "সাকিব": "Sakib", "হাসান": "Hasan", "ফারহানা": "Farhana",
}
PERSON_DICT = {**FAMILY, **NAMED}

# --- account dictionary: surface -> canonical ---
ACCOUNT_DICT = {
    "bkash": "bKash", "bikash": "bKash", "বিকাশ": "bKash",
    "nagad": "Nagad", "nogod": "Nagad", "নগদ": "Nagad",
    "rocket": "Rocket", "roket": "Rocket", "রকেট": "Rocket",
    "bank": "bank", "ব্যাংক": "bank",
    "cash": "cash", "ক্যাশ": "cash",
}
# Bangla suffixes that may be attached to a person/account stem token.
BN_SUFFIXES = ["কে", "এর", "র", "ে", "তে", "থেকে", "দিয়ে"]
# Latin tokens that must never be taken as an unseen person name.
STOP = {
    "taka", "tk", "send", "sent", "pathao", "pathalam", "dilam", "diye",
    "theke", "jonno", "osudh", "oshudh", "medicine", "pharmacy", "bazar",
    "chal", "sobji", "mach", "dudh", "dim", "alu", "ride", "bill", "dam",
    "khoroch", "kinlam", "gelo", "laglo", "babod", "er", "ke", "kache",
    "for", "to", "via", "in", "from", "paid", "pay", "bought", "gave",
    "cash", "bank", "bkash", "bikash", "nagad", "nogod", "rocket", "roket",
    "today", "ajke", "basay", "payment", "paracetamol", "insulin",
}
BN_STOP_STEMS = {
    "ওষুধ", "বাজার", "চাল", "সবজি", "মাছ", "দুধ", "ডিম", "আলু", "ফার্মেসি",
    "টাকা", "বিকাশ", "নগদ", "রকেট", "ব্যাংক", "ক্যাশ", "পাঠাও", "রাইড",
    "ডাক্তার", "বিল", "দাম", "খরচ",
    # stems left by stripping কে from non-person tokens (ব্যাংকে, থেকে)
    "ব্যাং", "থে", "আজ", "কাল",
}
BN_NONPERSON_TOKENS = {"বিকাশে", "নগদে", "রকেটে", "ব্যাংকে", "ক্যাশে",
                       "থেকে", "দিয়ে", "আজকে", "কালকে"}

TOKEN_RE = re.compile(r"[^\s,.;:!?()\[\]{}'\"/]+")
BN_RE = re.compile(r"[\u0980-\u09FF]")


def _stem_candidates(token):
    """Yield (stem, suffix) for a token, longest stem first."""
    yield token, ""
    if BN_RE.search(token):
        for suf in sorted(BN_SUFFIXES, key=len, reverse=True):
            if token.endswith(suf) and len(token) > len(suf):
                yield token[: -len(suf)], suf
    elif token.endswith("'s"):
        yield token[:-2], "'s"


def _dict_candidates(text, dictionary):
    """All dictionary hits as (position, -len, canonical)."""
    hits = []
    for m in TOKEN_RE.finditer(text):
        raw = m.group(0)
        low = raw.lower()
        for stem, _suf in _stem_candidates(low):
            if stem in dictionary:
                hits.append((m.start(), -len(stem), dictionary[stem]))
                break
            # possessive latin: mom's -> token regex splits at ', handled by
            # bare stem token; nothing extra needed.
    return hits


def _generic_person_candidates(text):
    hits = []
    tokens = [(m.group(0), m.start()) for m in TOKEN_RE.finditer(text)]
    lows = [t.lower() for t, _ in tokens]
    for i, (tok, pos) in enumerate(tokens):
        low = tok.lower()
        # EN/BL: capitalised name after to/for (not sentence-initial)
        if i > 0 and lows[i - 1] in ("to", "for") and tok[:1].isupper() \
                and low not in STOP and low not in PERSON_DICT:
            hits.append((pos, -len(tok), tok.title()))
        # BL: unknown name before ke/kache ("imran ke 500 dilam")
        if i + 1 < len(tokens) and lows[i + 1] in ("ke", "kache") \
                and low not in STOP and low not in PERSON_DICT \
                and not BN_RE.search(tok) and low.isalpha() and len(low) >= 3:
            hits.append((pos, -len(tok), tok.title()))
        # BN: unknown stem + কে attached ("ইমরানকে") -> surface form only
        if BN_RE.search(tok) and tok.endswith("কে") and len(tok) > 2 \
                and tok not in BN_NONPERSON_TOKENS:
            stem = tok[:-2]
            if stem not in PERSON_DICT and stem not in BN_STOP_STEMS:
                hits.append((pos, -len(stem), stem))
    return hits


def extract_person(text):
    hits = _dict_candidates(text, PERSON_DICT) + _generic_person_candidates(text)
    if not hits:
        return None
    hits.sort()
    return hits[0][2]


def extract_account(text):
    # নগদ টাকা (cash money, in hand) vs নগদে/নগদ দিয়ে (Nagad rail)
    if "নগদ টাকা" in text and not any(x in text for x in ("নগদে", "নগদ দিয়ে", "নগদ থেকে")):
        return "cash"
    hits = _dict_candidates(text, ACCOUNT_DICT)
    if not hits:
        return None
    hits.sort()
    return hits[0][2]


def extract_slots(text):
    return {"person": extract_person(text), "account": extract_account(text)}


if __name__ == "__main__":
    for t in ["Osudh for mom", "Send 200 taka to Arif in bkash",
              "আম্মুর ওষুধ বিকাশে ৫০০ টাকা", "imran ke nogod e 300 pathao",
              "bazar chal 500 taka", "pathao ride 200 taka via bkash"]:
        print(t, "->", extract_slots(t))
