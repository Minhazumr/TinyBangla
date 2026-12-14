"""Person/account/brand extraction with explicit unknown states."""
import os
import re
import sys

from .dates import RELATIVE, WEEKDAYS
from .numbers import CURRENCY, NUM_WORDS, UNITS, _tokens

# ---------------------------------------------------------------- entities
FAMILY = {"mom": "mom", "mother": "mom", "ma": "mom", "ammu": "mom",
          "amma": "mom", "মা": "mom", "আম্মু": "mom", "আম্মা": "mom",
          "baba": "baba", "father": "baba", "dad": "baba", "abbu": "baba",
          "abba": "baba", "বাবা": "baba", "আব্বু": "baba", "আব্বা": "baba",
          "vai": "vai", "bhai": "vai", "brother": "vai", "ভাই": "vai",
          "bon": "bon", "sister": "bon", "বোন": "bon", "wife": "wife",
          "bou": "wife", "বউ": "wife", "স্ত্রী": "wife"}
NAMED = {"arif": "Arif", "rahim": "Rahim", "karim": "Karim",
         "tanvir": "Tanvir", "nusrat": "Nusrat", "sakib": "Sakib",
         "hasan": "Hasan", "farhana": "Farhana", "আরিফ": "Arif",
         "রহিম": "Rahim", "করিম": "Karim", "তানভীর": "Tanvir",
         "নুসরাত": "Nusrat", "সাকিব": "Sakib", "হাসান": "Hasan",
         "ফারহানা": "Farhana"}
PERSON_DICT = {**FAMILY, **NAMED,
               # Banglish possessives: ammur osudh, babar bill, vaiyer taka
               "ammur": "mom", "abbur": "baba", "babar": "baba",
               "mayer": "mom", "vaiyer": "vai", "bhaiyer": "vai",
               "boner": "bon", "bouer": "wife", "আম্মুর": "mom",
               "আব্বুর": "baba", "বাবার": "baba", "মায়ের": "mom",
               "ভাইয়ের": "vai"}
GENERIC_PERSON = {"customer": "customer_name", "kreta": "customer_name",
                  "ক্রেতা": "customer_name", "supplier": "supplier_name",
                  "paikari": "supplier_name", "পাইকারি": "supplier_name"}
ACCOUNT_DICT = {"bkash": "bKash", "bikash": "bKash", "বিকাশ": "bKash",
                "nagad": "Nagad", "nogod": "Nagad", "rocket": "Rocket",
                "roket": "Rocket", "রকেট": "Rocket", "bank": "bank",
                "ব্যাংক": "bank", "cash": "cash", "ক্যাশ": "cash"}
STOP = {"taka", "tk", "send", "sent", "pathao", "pathalam", "pathailam",
        "dilam", "diye", "theke", "jonno", "osudh", "oshudh", "medicine",
        "pharmacy", "bazar", "bajar", "chal", "sobji", "mach", "dudh",
        "dim", "alu", "ride", "bill", "dam", "khoroch", "kinlam", "gelo",
        "laglo", "babod", "er", "ke", "kache", "for", "to", "via", "in",
        "from", "paid", "pay", "bought", "gave", "spent", "received",
        "got", "refund", "ferot", "today", "ajke", "basay", "payment",
        "paracetamol", "insulin", "lunch", "dinner", "shirt", "baki",
        "salary", "beton", "customer", "supplier", "dokane", "dokan",
        "mot", "total", "discount", "kore", "proti", "per", "each",
        "rent", "vara", "bhara", "fee", "tuition", "নগদ", "বিকাশ",
        "রকেট", "ব্যাংক", "ক্যাশ", "ভাড়া", "বেতন"}
BN_STOP = {"ওষুধ", "বাজার", "চাল", "সবজি", "মাছ", "দুধ", "ডিম", "আলু",
           "ফার্মেসি", "টাকা", "বিকাশ", "নগদ", "রকেট", "ব্যাংক", "ক্যাশ",
           "পাঠাও", "রাইড", "ডাক্তার", "বিল", "দাম", "খরচ", "ব্যাং", "থে",
           "আজ", "কাল", "ক্রেতা", "বাকি"}
BN_SUFFIXES = ["দেরকে", "কে", "এর", "র", "ে", "তে"]


def _stem(token):
    for suf in BN_SUFFIXES:
        if token.endswith(suf) and len(token) > len(suf):
            return token[: -len(suf)]
    return token


def _entity(value, status, surface=None, candidates=None, reason=None):
    return {"value": value, "status": status, "surface": surface,
            "candidates": candidates or [], "reason": reason}


def _extract_person(text, low):
    toks = _tokens(low)
    raw = _tokens(text)
    words = [t[0] for t in toks]
    found = []  # (canonical, status, surface)
    for i, w in enumerate(words):
        stem = _stem(w)
        # Attached Banglish suffix: Rahimke / ammuke / Rahim-ke. Known
        # stem -> known; capitalised unknown stem + ke -> unseen (mirrors
        # normalisation.py's conservative split rule).
        flat = w.replace("-", "")
        attached = None
        for suf in ("ke", "er"):
            if flat.endswith(suf) and len(flat) > len(suf) + 2:
                cand = flat[:-len(suf)]
                if cand in PERSON_DICT:
                    attached = (PERSON_DICT[cand], "known", raw[i][0])
                elif suf == "ke" and raw[i][0][:1].isupper() \
                        and cand not in STOP and cand.isalpha():
                    attached = (cand.title(), "unseen", raw[i][0])
                break
        if attached:
            found.append(attached)
        elif w in PERSON_DICT or stem in PERSON_DICT:
            found.append((PERSON_DICT.get(w, PERSON_DICT.get(stem)),
                          "known", raw[i][0]))
        elif w in GENERIC_PERSON:
            found.append((None, "unresolved", raw[i][0]))
        elif i + 1 < len(words) and words[i + 1] in ("ke", "kache") \
                and w not in STOP and w.isalpha() and len(w) >= 3 \
                and not re.search(r"[\u0980-\u09FF]", w):
            found.append((w.title(), "unseen", raw[i][0]))
        elif i and words[i - 1] in ("to", "for", "from") and w not in STOP \
                and w.isalpha() and len(w) >= 3 \
                and not re.search(r"[\u0980-\u09FF]", w):
            found.append((w.title(), "unseen", raw[i][0]))
        elif re.search(r"[\u0980-\u09FF]", w) and w.endswith("কে") \
                and len(w) > 2 and _stem(w) not in BN_STOP \
                and w not in ("থেকে", "আজকে", "কালকে", "ব্যাংকে", "বিকাশে",
                              "নগদে", "রকেটে", "ক্যাশে"):
            found.append((_stem(w), "unseen", raw[i][0]))
    # de-duplicate same canonical+surface repeats
    seen, uniq = set(), []
    for f in found:
        if (f[0], f[2].lower()) not in seen:
            seen.add((f[0], f[2].lower()))
            uniq.append(f)
    named = [f for f in uniq if f[0] is not None]
    if len({f[0] for f in named}) > 1:
        return _entity(None, "ambiguous",
                       candidates=[f[0] for f in named],
                       reason="multiple_persons")
    if named:
        return _entity(named[0][0], named[0][1], surface=named[0][2],
                       reason="unseen_person" if named[0][1] == "unseen"
                       else None)
    if uniq:
        return _entity(None, "unresolved", surface=uniq[0][2],
                       reason=GENERIC_PERSON.get(uniq[0][2].lower(),
                                                 "person_name_missing"))
    return _entity(None, "none")


def _extract_account(text, low):
    toks = _tokens(low)
    words = [t[0] for t in toks]
    found = []
    for i, w in enumerate(words):
        stem = _stem(w)
        # Attached Banglish suffix: bkashe / nagade / bkash-e / banke.
        flat = w.replace("-", "")
        latin_stem = next((flat[:-len(suf)] for suf in ("te", "ke", "er", "e")
                           if flat.endswith(suf)
                           and flat[:-len(suf)] in ACCOUNT_DICT), None)
        if latin_stem:
            found.append(ACCOUNT_DICT[latin_stem])
        elif w in ACCOUNT_DICT or stem in ACCOUNT_DICT:
            found.append(ACCOUNT_DICT.get(w, ACCOUNT_DICT.get(stem)))
        elif stem == "নগদ" or w == "নগদ":
            # নগদে/নগদ দিয়ে/নগদ থেকে/নগদ একাউন্ট = Nagad rail;
            # নগদ টাকা/হাতে = cash in hand; bare নগদ = ambiguous.
            nxt = words[i + 1] if i + 1 < len(words) else ""
            if w == "নগদে" or nxt in ("দিয়ে", "থেকে", "একাউন্ট", "অ্যাকাউন্ট"):
                found.append("Nagad")
            elif nxt in ("টাকা", "হাতে"):
                found.append("cash")
            else:
                found.append("__ambiguous_nagad_cash__")
    uniq = list(dict.fromkeys(found))
    if "__ambiguous_nagad_cash__" in uniq:
        others = [u for u in uniq if u != "__ambiguous_nagad_cash__"]
        if not others:
            return _entity(None, "ambiguous", surface="নগদ",
                           candidates=["Nagad", "cash"],
                           reason="nagad_cash_ambiguity")
        uniq = others
    if len(uniq) > 1:
        return _entity(None, "ambiguous", candidates=uniq,
                       reason="multiple_accounts")
    if uniq:
        return _entity(uniq[0], "known")
    return _entity(None, "none")


_LEXICON = None


def _lexicon():
    global _LEXICON
    if _LEXICON is None:
        try:
            path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "lexicon")
            if path not in sys.path:
                sys.path.insert(0, path)
            from matcher import Lexicon
            _LEXICON = Lexicon.load()
        except Exception:
            _LEXICON = False
    return _LEXICON or None


def _extract_brand(text, low, person):
    lex = _lexicon()
    if lex is not None:
        m = lex.match(text)
        if m is not None:
            e = m["entry"]
            if e["category_proposed"] == "ambiguous":
                return {"value": e["canonical"], "status": "ambiguous",
                        "category": None, "candidates": e.get("candidates", []),
                        "surface": m["matched_variant"],
                        "reason": "ambiguous_brand"}
            return {"value": e["canonical"], "status": "known",
                    "category": e["category_proposed"], "candidates": [],
                    "surface": m["matched_variant"], "reason": None}
    # No lexicon hit: a capitalised or amount-adjacent unknown word is an
    # unseen item candidate. We capture the surface; we do not guess a
    # category for it.
    toks = _tokens(text)
    lowtoks = _tokens(low)
    for i, (w, s, e) in enumerate(lowtoks):
        flat = w.replace("-", "")
        attached_known = any(
            flat.endswith(suf) and flat[:-len(suf)] in
            (PERSON_DICT.keys() | ACCOUNT_DICT.keys())
            for suf in ("ke", "er", "te", "e") if len(flat) > len(suf) + 2)
        if w in STOP or w in PERSON_DICT or w in ACCOUNT_DICT or \
                attached_known or \
                w in NUM_WORDS or w in CURRENCY or w in UNITS or \
                w in RELATIVE or w in WEEKDAYS or not w.isalpha() or len(w) < 3:
            continue
        nxt = lowtoks[i + 1][0] if i + 1 < len(lowtoks) else ""
        capitalised = toks[i][0][:1].isupper()
        before_number = bool(re.match(r"\d", nxt)) or nxt in NUM_WORDS
        if capitalised or before_number:
            if person["value"] and w.replace("-", "") in (
                    person["value"].lower(),
                    person["value"].lower() + "ke",
                    person["value"].lower() + "er"):
                continue
            return {"value": toks[i][0], "status": "unseen", "category": None,
                    "candidates": [], "surface": toks[i][0],
                    "reason": "unseen_brand_or_item"}
    return {"value": None, "status": "none", "category": None,
            "candidates": [], "surface": None, "reason": None}
