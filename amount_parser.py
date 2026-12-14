#!/usr/bin/env python3
"""Amount-word parsing for normalisation.py: pachsho/5sho/duihajar/
arai hajar/sare tin hajar/পাঁচশো/five hundred/5k -> digits, plus
amount-candidate extraction that flags phone/range/negative/quantity
instead of guessing. A bare number word converts only with a multiplier
or a following currency word, so quantities are not turned into money.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from normalisation_tables import (CURRENCY_WORDS, FRACTION_PREFIX,
                                  HALF_PREFIX, MULTIPLIERS,
                                  QUARTER_LESS, UNITS)

_COMPOUND_RE = re.compile(
    r"^(\d+(?:\.\d+)?|" + "|".join(sorted(UNITS, key=len, reverse=True)) +
    r")(" + "|".join(sorted(MULTIPLIERS, key=len, reverse=True)) + r")$")


@dataclass
class Amount:
    value: float
    raw: str
    kind: str                      # digit | word | digit_unit | k_suffix
    flags: list = field(default_factory=list)



def _fmt(v: float) -> str:
    return str(int(v)) if float(v).is_integer() else ("%g" % v)



def amount_phrases(tokens: list, transforms: list) -> list:
    """Replace amount-word phrases with digit tokens. Returns new tokens."""
    out, i, n = [], 0, len(tokens)
    while i < n:
        tok = tokens[i]
        low = tok.lower().strip(".,!?")
        # 5k / 1.5k (not 5kg)
        m = re.fullmatch(r"(\d+(?:\.\d+)?)k", low)
        if m:
            out.append(_fmt(float(m.group(1)) * 1000))
            transforms.append(f"{tok}->amount")
            i += 1
            continue
        # compound token pachsho / 5sho / পাঁচশো
        m = _COMPOUND_RE.match(low)
        if m:
            base = float(m.group(1)) if m.group(1)[0].isdigit() \
                else UNITS[m.group(1)]
            total = base * MULTIPLIERS[m.group(2)]
            last, j = total, i + 1
            while j < n:  # charsho ponchash taka = 450 (descending only)
                w = tokens[j].lower().strip(".,!?")
                mm = _COMPOUND_RE.match(w)
                if mm:
                    b = float(mm.group(1)) if mm.group(1)[0].isdigit() \
                        else UNITS[mm.group(1)]
                    comp = b * MULTIPLIERS[mm.group(2)]
                    if comp >= last:
                        break
                    total += comp; last = comp; j += 1
                elif w in UNITS and j + 1 < n and tokens[j + 1].lower() \
                        .strip(".,!?") in set(MULTIPLIERS) | CURRENCY_WORDS:
                    nxt = tokens[j + 1].lower().strip(".,!?")
                    comp = UNITS[w] * MULTIPLIERS.get(nxt, 1)
                    if comp >= last:
                        break
                    total += comp; last = comp
                    j += 2 if nxt in MULTIPLIERS else 1
                    if nxt in CURRENCY_WORDS:
                        break
                else:
                    break
            out.append(_fmt(total))
            transforms.append(" ".join(tokens[i:j]) + "->amount")
            i = j
            continue
        # phrase: [sare|paune] (unit|fraction) multiplier [unit multiplier]*
        j, total, used_mult, ok = i, 0.0, False, False
        sign_half = 0.0
        if low in HALF_PREFIX and j + 1 < n:
            sign_half, j = 0.5, j + 1
        elif low in QUARTER_LESS and j + 1 < n:
            sign_half, j = -0.25, j + 1
        while j < n:
            w = tokens[j].lower().strip(".,!?")
            if w in FRACTION_PREFIX and j + 1 < n and \
                    tokens[j + 1].lower().strip(".,!?") in MULTIPLIERS:
                total += FRACTION_PREFIX[w] * \
                    MULTIPLIERS[tokens[j + 1].lower().strip(".,!?")]
                used_mult, ok, j = True, True, j + 2
            elif w in UNITS and j + 1 < n and \
                    tokens[j + 1].lower().strip(".,!?") in MULTIPLIERS:
                total += (UNITS[w] + sign_half) * \
                    MULTIPLIERS[tokens[j + 1].lower().strip(".,!?")]
                sign_half, used_mult, ok, j = 0.0, True, True, j + 2
            elif ok and _COMPOUND_RE.match(w):
                mm = _COMPOUND_RE.match(w)
                b = float(mm.group(1)) if mm.group(1)[0].isdigit() \
                    else UNITS[mm.group(1)]
                comp = b * MULTIPLIERS[mm.group(2)]
                if comp >= total:
                    break
                total += comp; j += 1
            elif w in UNITS and ok and j + 1 < n and \
                    tokens[j + 1].lower().strip(".,!?") in CURRENCY_WORDS:
                total += UNITS[w]
                j += 1
                break
            else:
                break
        if ok and used_mult:
            out.append(_fmt(total))
            transforms.append(" ".join(tokens[i:j]) + "->amount")
            i = j
            continue
        # bare unit + currency: pach taka -> 5 taka
        if low in UNITS and i + 1 < n and \
                tokens[i + 1].lower().strip(".,!?") in CURRENCY_WORDS:
            out.append(_fmt(UNITS[low]))
            transforms.append(f"{tok}->amount")
            i += 1
            continue
        out.append(tok)
        i += 1
    return out



def parse_amounts(normalised: str, original: str = "") -> list:
    """Amount candidates in normalised text. Flags, never guesses:
    phone-like / range / negative numbers are flagged, not chosen."""
    amounts, flags = [], []
    src = original or normalised
    if re.search(r"\d\s*[-–]\s*\d", src) and \
            not re.search(r"\d\s*/[-=]", src):
        flags.append("range")
    if re.search(r"(?<![\w])-\s*\d", src):
        flags.append("negative")
    for m in re.finditer(r"\d[\d,]*(?:\.\d+)?", normalised):
        raw = m.group(0)
        digits = raw.replace(",", "").replace(".", "")
        aflags = []
        if re.fullmatch(r"01[3-9]\d{8}", digits):
            aflags.append("phone_like")
        elif len(digits) >= 10:
            aflags.append("id_like")
        elif "." in raw and len(raw.split(".")[1]) == 3 and \
                "," not in raw:
            aflags.append("decimal_or_thousands_ambiguous")
        tail = normalised[m.end():m.end() + 12].lower()
        if re.match(r"\s*(kg|g|gm|gram|km|litre|ltr|ta|ti|piece|pcs|"
                    r"dozen|packet|carton|bosta)\b", tail):
            aflags.append("quantity")
        amounts.append(Amount(float(raw.replace(",", "")), raw,
                              "digit", aflags))
    for f in flags:
        for a in amounts:
            if f not in a.flags:
                a.flags.append(f)
    return amounts


