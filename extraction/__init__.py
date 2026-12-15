"""Deterministic extraction layer for TinyBangla (stdlib only, offline).

The classifier predicts intent/category; it never invents money. This
package extracts amounts, quantities, dates and entities with explicit
statuses (resolved / ambiguous / unresolved / unseen / none) so callers
ask instead of guessing. Contract and measured audit: docs/EXTRACTION.md.
"""
import bisect
import re
from datetime import date, datetime
from decimal import Decimal

from .dates import _extract_dates
from .entities import _extract_account, _extract_brand, _extract_person
from .numbers import (BN_DIGITS, CURRENCY, FRACTIONAL_PREFIX, FRACTIONS,
                      MULT, NUM_RE, NUM_WORDS, ONES, TENS, UNITS,
                      UNIT_FACTOR, _fractional_prefix_delta, _nfc,
                      _num_value, _out, _tokens)

__all__ = ["extract"]
PHONE_RE = re.compile(r"(?:\+?880|0)1[3-9]\d{8}\b")
TIME_RE = re.compile(r"\b\d{1,2}:\d{2}\b")
REFUND_CUES = {"refund", "ferot", "cashback", "ফেরত", "রিফান্ড", "ক্যাশব্যাক"}
IN_CUES = {"pelam", "peyechi", "received", "got", "elo", "পেলাম", "পেয়েছি", "এলো"}
OUT_CUES = {"dilam", "diyechi", "gave", "paid", "দিলাম", "দিয়েছি"}
DISCOUNT_CUES = {"discount", "char", "ছাড়", "ডিসকাউন্ট"}
TOTAL_CUES = {"mot", "total", "সর্বমোট", "মোট"}
PER_CUES = {"per", "proti", "each", "প্রতি"}


def _in_spans(pos, spans):
    return any(s <= pos < e for s, e in spans)


def _word_number_value(words):
    """[dui, lakh, ponchash, hajar] -> Decimal(250000); None if not numeric."""
    # pending: sare = +1/2 of the following unit, paune = -1/4 of it.
    # sare tin hajar = 3500, sare charsho = 450 (not 400.5: the half is
    # of the attached hundred), paune tinsho = 275, paune tin hajar = 2750.
    total, current, pending = Decimal(0), None, Decimal(0)
    for w in words:
        if w in ("sare", "সাড়ে"):
            pending = Decimal("0.5")
        elif w in ("paune", "পৌনে"):
            pending = Decimal("-0.25")
        elif w in FRACTIONS:
            current = FRACTIONS[w]
        elif w in ONES:
            v = Decimal(ONES[w])
            if pending and v >= 100:      # attached sho/hajar/lakh compound
                v += pending * (100 if v < 1000 else
                                1000 if v < 100000 else 100000)
                pending = Decimal(0)
            current = (current or Decimal(0)) + v
        elif w in TENS:
            current = (current or Decimal(0)) + TENS[w]
        elif w in MULT:
            base = current if current is not None else Decimal(1)
            base += pending
            pending = Decimal(0)
            if MULT[w] == 100:
                current = base * 100
            else:
                total += base * MULT[w]
                current = None
        else:
            return None
    if pending and current is not None:
        current += pending               # bare sare tin (taka) = 3.5
    return total + (current or Decimal(0))


def _candidates(text, low, masked):
    """All numeric candidates with kind/role/status, in text order."""
    toks = _tokens(low)
    tok_starts = [t[1] for t in toks]
    words = [t[0] for t in toks]
    out = []

    def ctx(i, back=3, fwd=3):
        return set(words[max(0, i - back):i]) | set(words[i + 1:i + 1 + fwd])

    def classify(value, surface, span, i, basis, sign=None, suffix=""):
        nxt = words[i + 1] if i + 1 < len(words) else ""
        prev = words[i - 1] if i else ""
        near = ctx(i)
        kind, role, status, unit, reason = "amount", "amount", "resolved", None, None
        mult_word = suffix if suffix in MULT else (nxt if nxt in MULT else "")
        if suffix in ("poisha", "পয়সা") or nxt in ("poisha", "পয়সা"):
            # lone "50 poisha" is 0.5 taka, not 50 (audit 2026-12-14);
            # "450 taka 50 poisha" merges below via basis == "poisha"
            value, basis = value / 100, "poisha"
        elif suffix == "%" or nxt in ("percent", "শতাংশ"):
            kind, role = "percent", "percent"
        elif suffix in UNITS or nxt in UNITS:
            unit = UNITS[suffix or nxt]
            kind, role = "quantity", "quantity"
            if unit in UNIT_FACTOR:
                factor, unit = UNIT_FACTOR[unit]
                value = value * factor
        elif suffix == "k":
            value, basis = value * 1000, "k_suffix"
        elif mult_word:
            value, basis = value * MULT[mult_word], "multiplier_word"
        elif suffix in CURRENCY or nxt in CURRENCY or prev in CURRENCY:
            basis = "currency_marker"
        elif basis == "digit" and value == int(value) and 1900 <= value <= 2099 \
                and len(surface.strip("-−")) == 4:
            kind, status, reason = "unknown", "ambiguous", "year_or_amount"
        elif basis == "digit" and len(re.sub(r"\D", "", surface)) >= 9:
            kind, status, reason = "identifier", "unresolved", \
                "phone_or_account_number"
        if kind == "amount":
            if near & DISCOUNT_CUES:
                role = "discount"
            elif near & REFUND_CUES:
                role = "refund"
            if prev in TOTAL_CUES or nxt in TOTAL_CUES:
                role = "total"
            elif prev in PER_CUES or (i >= 2 and words[i - 2] in PER_CUES) \
                    or nxt in ("kore", "করে") or \
                    (nxt in CURRENCY and i + 2 < len(words)
                     and words[i + 2] in ("kore", "করে", "each")):
                role = "unit_price"
        if sign == "negative" and kind == "amount":
            status, reason = "ambiguous", "explicit_negative"
        if span[0] > 0 and text[span[0] - 1] == "(" and \
                span[1] < len(text) and text[span[1]] == ")" and kind == "amount":
            sign, status, reason = "parenthesised", "ambiguous", \
                "parenthesised_amount"
        return {"value": _out(value), "kind": kind, "role": role,
                "status": status, "basis": basis, "unit": unit,
                "sign": sign or "positive", "surface": surface,
                "span": list(span), "reason": reason, "_tok": i}

    # digit forms (Bangla digits pre-translated 1:1, spans stay valid)
    for m in NUM_RE.finditer(low):
        if _in_spans(m.start(), masked):
            continue
        value = _num_value(m.group("num"))
        suffix = (m.group("suffix") or "").lower()
        tok_i = min(bisect.bisect_right(tok_starts, m.start()) - 1,
                    len(toks) - 1) if toks else 0
        surface = text[m.start():m.end()]
        if value is None or (suffix and suffix not in UNITS
                             and suffix not in CURRENCY and suffix not in MULT
                             and suffix not in ("k", "%", "tay", "টায়", "টার",
                                                "am", "pm", "poisha", "পয়সা")):
            out.append({"value": None, "kind": "unknown", "role": "unknown",
                        "status": "unresolved", "basis": "digit", "unit": None,
                        "sign": "positive", "surface": surface,
                        "span": [m.start(), m.end()],
                        "reason": "malformed_number", "_tok": tok_i})
            continue
        nxt_tok = words[tok_i + 1] if tok_i + 1 < len(words) else ""
        if suffix in ("tay", "টায়", "টার", "am", "pm") or \
                nxt_tok in ("tay", "টায়", "টার", "am", "pm"):
            continue  # clock time, not money or quantity
        sign = "negative" if m.group("sign") else None
        basis = "currency_marker" if m.group("cur") else "digit"
        prev_word = words[tok_i - 1] if tok_i else ""
        if prev_word in FRACTIONAL_PREFIX:
            # সাড়ে ৫০০ / sare 500: half of the digit's unit (TB-08).
            # Delta is in raw digit units; classify() then applies any
            # multiplier/k/poisha/unit scaling to the whole value.
            delta = _fractional_prefix_delta(prev_word, value)
            cand = classify(value + delta if delta is not None else value,
                            surface, m.span(), tok_i, basis, sign, suffix)
            if delta is None and cand["status"] == "resolved":
                cand["status"] = "ambiguous"
                cand["reason"] = "fractional_prefix_digit"
            span = (toks[tok_i - 1][1], m.end())
            cand["span"] = list(span)
            cand["surface"] = text[span[0]:span[1]]
            out.append(cand)
        else:
            out.append(classify(value, surface, m.span(), tok_i, basis,
                                sign, suffix))
    # word-number sequences: only with a multiplier/currency/unit anchor,
    # so a bare "ek" (one/a) is never read as money.
    i = 0
    while i < len(toks):
        if words[i] not in NUM_WORDS or _in_spans(toks[i][1], masked):
            i += 1
            continue
        j = i
        while j < len(toks) and words[j] in NUM_WORDS:
            j += 1
        seq = words[i:j]
        nxt = words[j] if j < len(words) else ""
        prev = words[i - 1] if i else ""
        anchored = any(w in MULT and MULT[w] >= 1000 for w in seq) or \
            nxt in CURRENCY or nxt in UNITS or prev in CURRENCY or \
            (len(seq) >= 2 and any(w in MULT for w in seq))
        if anchored and not (len(seq) == 1 and seq[0] in MULT):
            value = _word_number_value(seq)
            if value is not None:
                span = (toks[i][1], toks[j - 1][2])
                # classify with the token after the sequence as "next"
                cand = classify(value, text[span[0]:span[1]], span, j - 1,
                                "number_words")
                if cand["basis"] == "number_words" and nxt not in CURRENCY \
                        and nxt not in UNITS:
                    cand["basis"] = "multiplier_word"
                out.append(cand)
        i = j
    out.sort(key=lambda c: c["span"][0])
    # Ranges: "500-600 taka" is a range to ask about, never "600 resolved
    # + 500 inferred quantity" (audit 2026-12-14). Date spans are masked,
    # so ISO dates do not fire; "500/-" has no second number.
    for m in re.finditer(r"(?<!\d)(\d[\d,]*(?:\.\d+)?)\s*[-\u2013\u2014]"
                         r"\s*(\d[\d,]*(?:\.\d+)?)", low):
        if _in_spans(m.start(), masked):
            continue
        for c in out:
            # overlap, not containment: a সাড়ে ৫০০ candidate's span
            # starts at সাড়ে, before the range's first digit (TB-08)
            if c["span"][0] < m.end() and m.start() < c["span"][1] \
                    and c["kind"] in ("amount", "quantity"):
                c["status"], c["reason"] = "ambiguous", "amount_range"
    # poisha: "450 taka 50 poisha" is one amount, not two. The poisha
    # candidate already carries value/100 (basis "poisha").
    for a, b in zip(out, out[1:]):
        if a["kind"] == b["kind"] == "amount" and b["basis"] == "poisha" \
                and a["basis"] != "poisha" and b["value"] is not None \
                and b["value"] < 1:
            a["value"] = _out(Decimal(str(a["value"]))
                              + Decimal(str(b["value"])))
            a["basis"] = "taka_poisha"
            b["kind"] = b["role"] = "poisha_part"
    # bare number beside a currency-marked amount: likely the quantity
    marked = [(c["_tok"], c["value"]) for c in out if c["kind"] == "amount"
              and c["basis"] in ("currency_marker", "multiplier_word")]
    if marked:
        for c in out:
            if c["kind"] == "amount" and c["basis"] == "digit" \
                    and c["status"] == "resolved" and any(
                    (c["_tok"] + 1 == t or c["_tok"] + 2 == t)
                    and c["value"] < v for t, v in marked):
                c.update(kind="quantity", role="quantity", unit="piece",
                         status="ambiguous", reason="quantity_inferred")
    for c in out:
        del c["_tok"]
    return out


def extract(text, reference_date=None, mode=None):
    """Extract structured slots from one transaction utterance.

    reference_date: datetime.date or ISO string; required to resolve
    relative dates (without it they stay unresolved, offset still given).
    mode: 'personal'/'store' is accepted for caller symmetry; extraction
    rules are currently mode-independent.
    Input is NFC-normalised first (TB-08); the returned "text", spans
    and surfaces all refer to that normalised form.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be str, got {type(text).__name__}")
    text = _nfc(text)
    if mode not in (None, "personal", "store"):
        raise ValueError(f"mode must be None/'personal'/'store', got {mode!r}")
    ref = reference_date
    if isinstance(ref, str):
        ref = date.fromisoformat(ref)
    elif isinstance(ref, datetime):
        ref = ref.date()
    elif ref is not None and not isinstance(ref, date):
        raise TypeError("reference_date must be date, datetime, ISO str or None")
    translated = text.translate(BN_DIGITS)
    # Length-preserving lower: str.lower() can change length (İ -> i̇),
    # which shifted every span/surface after it (audit 2026-12-14).
    low = "".join(ch.lower() if len(ch.lower()) == 1 else ch
                  for ch in translated)
    dates, date_spans = _extract_dates(text, low, ref)
    masked = list(date_spans)
    masked += [m.span() for m in PHONE_RE.finditer(low)]
    masked += [m.span() for m in TIME_RE.finditer(low)]
    numbers = _candidates(text, low, masked)
    words = set(t[0] for t in _tokens(low))

    amounts = [c for c in numbers if c["kind"] == "amount"]
    quantities = [c for c in numbers if c["kind"] == "quantity"]
    quantity = None
    if len(quantities) == 1:
        q = quantities[0]
        quantity = {"value": q["value"], "unit": q["unit"],
                    "status": q["status"], "surface": q["surface"],
                    "reason": q["reason"]}
    elif len(quantities) > 1:
        quantity = {"value": None, "unit": None, "status": "ambiguous",
                    "surface": None, "reason": "multiple_quantities",
                    "candidates": [q["value"] for q in quantities]}

    amount = {"value": None, "currency": "BDT", "status": "none",
              "role": None, "sign": None, "direction": None,
              "candidates": [], "reason": None, "derived_total": None}
    unit_prices = [c for c in amounts if c["role"] == "unit_price"]
    totals = [c for c in amounts if c["role"] == "total"]
    if unit_prices and quantity and quantity["value"] is not None:
        amount["derived_total"] = _out(Decimal(str(unit_prices[0]["value"]))
                                       * Decimal(str(quantity["value"])))
    if len(amounts) == 1 and not unit_prices:
        c = amounts[0]
        amount.update(value=c["value"], status=c["status"], role=c["role"],
                      sign=c["sign"], reason=c["reason"])
    elif totals and len(totals) == 1 and all(
            c["role"] in ("total", "unit_price", "discount") for c in amounts):
        c = totals[0]
        amount.update(value=c["value"], status="resolved", role="total",
                      sign=c["sign"])
        if amount["derived_total"] is not None and \
                amount["derived_total"] != c["value"]:
            amount.update(status="ambiguous", reason="unit_total_mismatch",
                          candidates=[c["value"], amount["derived_total"]])
    elif amounts:
        amount.update(status="ambiguous", reason="multiple_amounts",
                      candidates=[c["value"] for c in amounts],
                      sign=amounts[0]["sign"])
        if unit_prices and len(amounts) == 1:
            amount["reason"] = "unit_price_only"
            amount["role"] = "unit_price"

    # refund / negative direction: never auto-record a signed entry
    if words & REFUND_CUES and amounts:
        if words & IN_CUES and not words & OUT_CUES:
            amount["direction"] = "in"
        elif words & OUT_CUES and not words & IN_CUES:
            amount["direction"] = "out"
        else:
            amount["direction"] = "unknown"
            if amount["status"] == "resolved":
                amount["status"] = "ambiguous"
            amount["reason"] = amount["reason"] or "refund_direction"
        if amount["sign"] == "negative":
            amount["status"] = "ambiguous"
            amount["reason"] = "negative_refund"

    person = _extract_person(text, low)
    account = _extract_account(text, low)
    brand = _extract_brand(text, low, person)
    date_out = dates[0] if len(dates) == 1 else (
        {"iso": None, "status": "ambiguous", "kind": "multiple",
         "surface": None, "span": None, "offset_days": None,
         "candidates": [d["iso"] for d in dates],
         "reason": "multiple_dates"} if dates else
        {"iso": None, "status": "none", "kind": None, "surface": None,
         "span": None, "offset_days": None, "candidates": [], "reason": None})

    needs = [c["reason"] for c in numbers
             if c["reason"] in ("malformed_number", "amount_range")]
    for label, slot in (("amount", amount), ("quantity", quantity or {}),
                        ("date", date_out), ("person", person),
                        ("account", account), ("brand", brand)):
        if slot.get("status") in ("ambiguous", "unresolved", "unseen"):
            needs.append(slot.get("reason") or f"{label}_{slot['status']}")
    return {"text": text, "mode": mode, "amount": amount,
            "amounts": amounts, "quantity": quantity,
            "quantities": quantities, "numbers": numbers,
            "date": date_out, "dates": dates, "person": person,
            "account": account, "brand": brand,
            "needs_confirmation": list(dict.fromkeys(needs))}
