"""Date extraction: absolute, relative, ambiguous (docs/EXTRACTION.md)."""
import re
from datetime import date, timedelta

from .numbers import ONES, TENS, _tokens

# ------------------------------------------------------------------- dates
MONTHS = {}
for _i, _names in enumerate([
        "january jan জানুয়ারি", "february feb ফেব্রুয়ারি", "march mar মার্চ",
        "april apr এপ্রিল", "may মে", "june jun জুন", "july jul জুলাই",
        "august aug আগস্ট", "september sep sept সেপ্টেম্বর",
        "october oct অক্টোবর", "november nov নভেম্বর",
        "december dec ডিসেম্বর"], 1):
    for _n in _names.split():
        MONTHS[_n] = _i
WEEKDAYS = {}
for _i, _names in enumerate([
        "monday shombar sombar সোমবার", "tuesday mongolbar মঙ্গলবার",
        "wednesday budhbar বুধবার", "thursday brihoshpotibar বৃহস্পতিবার",
        "friday shukrobar sukrobar শুক্রবার", "saturday shonibar sonibar শনিবার",
        "sunday robibar রবিবার"]):
    for _n in _names.split():
        WEEKDAYS[_n] = _i
RELATIVE = {"aj": 0, "ajke": 0, "ajker": 0, "today": 0, "আজ": 0, "আজকে": 0,
            "আজকের": 0, "gotokal": -1, "yesterday": -1, "গতকাল": -1,
            "agamikal": 1, "tomorrow": 1, "আগামীকাল": 1}


def _date_entry(surface, span, ref, offset=None, iso=None, status="resolved",
                kind="relative", candidates=None, reason=None):
    if iso is None and offset is not None and ref is not None \
            and kind != "relative_approx":
        iso = (ref + timedelta(days=offset)).isoformat()
    if iso is None and status == "resolved":
        status, reason = "unresolved", reason or "reference_date_missing"
    return {"iso": iso, "status": status, "kind": kind, "surface": surface,
            "span": list(span), "offset_days": offset,
            "candidates": candidates or [], "reason": reason}


def _extract_dates(text, low, ref):
    dates, spans = [], []

    def add(entry):
        dates.append(entry)
        spans.append(tuple(entry["span"]))

    # ISO yyyy-mm-dd
    for m in re.finditer(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b", low):
        try:
            iso = date(int(m.group(1)), int(m.group(2)), int(m.group(3))).isoformat()
            add(_date_entry(m.group(0), m.span(), ref, iso=iso, kind="absolute"))
        except ValueError:
            add(_date_entry(m.group(0), m.span(), ref, status="unresolved",
                            kind="absolute", reason="invalid_date"))
    # dd/mm/yyyy (BD convention); both <=12 is format-ambiguous
    for m in re.finditer(r"\b(\d{1,2})[/-](\d{1,2})[/-](\d{4})\b", low):
        if any(s <= m.start() < e for s, e in spans):
            continue
        d, mo, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
        try:
            iso = date(y, mo, d).isoformat()
        except ValueError:
            add(_date_entry(m.group(0), m.span(), ref, status="unresolved",
                            kind="absolute", reason="invalid_date"))
            continue
        if d <= 12 and mo <= 12 and d != mo:
            alt = date(y, d, mo).isoformat()
            add(_date_entry(m.group(0), m.span(), ref, status="ambiguous",
                            kind="absolute", candidates=[iso, alt],
                            reason="day_month_order"))
        else:
            add(_date_entry(m.group(0), m.span(), ref, iso=iso, kind="absolute"))
    # 12 Dec 2026 / Dec 12, 2026 / ১২ ডিসেম্বর ২০২৬ (digits pre-translated)
    mon = "|".join(sorted(MONTHS, key=len, reverse=True))
    for pat in (rf"\b(\d{{1,2}})\s+({mon})\s+(\d{{4}})\b",
                rf"\b({mon})\s+(\d{{1,2}}),?\s+(\d{{4}})\b"):
        for m in re.finditer(pat, low):
            if any(s <= m.start() < e for s, e in spans):
                continue
            g = m.groups()
            d, mn, y = (int(g[0]), MONTHS[g[1]], int(g[2])) if g[0].isdigit() \
                else (int(g[1]), MONTHS[g[0]], int(g[2]))
            try:
                iso = date(y, mn, d).isoformat()
                add(_date_entry(m.group(0), m.span(), ref, iso=iso, kind="absolute"))
            except ValueError:
                add(_date_entry(m.group(0), m.span(), ref, status="unresolved",
                                kind="absolute", reason="invalid_date"))
    # dd/mm with no year: never assume the year
    for m in re.finditer(r"\b(\d{1,2})/(\d{1,2})\b", low):
        if any(s <= m.start() < e for s, e in spans):
            continue
        add(_date_entry(m.group(0), m.span(), ref, status="unresolved",
                        kind="absolute", reason="year_missing"))
    toks = _tokens(low)
    words = [t[0] for t in toks]
    i = 0
    while i < len(toks):
        w, s, e = toks[i]
        nxt = words[i + 1] if i + 1 < len(words) else ""
        if any(a <= s < b for a, b in spans):
            i += 1
            continue
        # N din age/pore, N days ago/later (digit or number word)
        n = None
        if w.isdigit() and len(w) <= 6:
            n = int(w)  # longer digit runs are IDs; int() also has a
            # 4300-digit conversion limit that crashed extract()
        elif w in ONES or w in TENS:
            n = ONES.get(w, TENS.get(w))
        if n is not None and nxt in ("din", "day", "days", "দিন"):
            after = words[i + 2] if i + 2 < len(words) else ""
            if after in ("age", "aage", "ago", "আগে"):
                add(_date_entry(low[s:toks[i + 2][2]], (s, toks[i + 2][2]), ref,
                                offset=-n))
                i += 3
                continue
            if after in ("pore", "por", "later", "পরে"):
                add(_date_entry(low[s:toks[i + 2][2]], (s, toks[i + 2][2]), ref,
                                offset=n))
                i += 3
                continue
        # week/month relatives are approximate, not exact dates
        if w in ("goto", "agami", "last", "next", "গত", "আগামী") and \
                nxt in ("soptahe", "soptaho", "week", "সপ্তাহে", "সপ্তাহ",
                        "mase", "mashe", "month", "মাসে", "মাস"):
            sign = -1 if w in ("goto", "last", "গত") else 1
            days = 7 if nxt in ("soptahe", "soptaho", "week", "সপ্তাহে", "সপ্তাহ") else 30
            add(_date_entry(low[s:toks[i + 1][2]], (s, toks[i + 1][2]), ref,
                            offset=sign * days, status="unresolved",
                            kind="relative_approx", reason="approximate_period"))
            i += 2
            continue
        # porshu / পরশু and bare kal / কাল are direction-ambiguous alone
        if w in ("porshu", "পরশু") and words[i - 1] not in (
                "goto", "agami", "গত", "আগামী") if i else w in ("porshu", "পরশু"):
            cands = [(ref + timedelta(days=d)).isoformat() for d in (-2, 2)] if ref else []
            add(_date_entry(w, (s, e), ref, status="ambiguous",
                            candidates=cands, reason="porshu_direction"))
            i += 1
            continue
        if i and words[i - 1] in ("goto", "agami", "গত", "আগামী") and \
                w in ("porshu", "পরশু"):
            sign = -1 if words[i - 1] in ("goto", "গত") else 1
            add(_date_entry(low[toks[i - 1][1]:e], (toks[i - 1][1], e), ref,
                            offset=2 * sign))
            i += 1
            continue
        if w in ("kal", "কাল"):
            cands = [(ref + timedelta(days=d)).isoformat() for d in (-1, 1)] if ref else []
            add(_date_entry(w, (s, e), ref, status="ambiguous",
                            candidates=cands, reason="kal_direction"))
            i += 1
            continue
        if w in RELATIVE:
            add(_date_entry(w, (s, e), ref, offset=RELATIVE[w]))
            i += 1
            continue
        if w in WEEKDAYS:
            prev = words[i - 1] if i else ""
            if prev in ("agami", "next", "আগামী") and ref:
                delta = (WEEKDAYS[w] - ref.weekday()) % 7 or 7
                add(_date_entry(low[toks[i - 1][1]:e], (toks[i - 1][1], e),
                                ref, offset=delta))
            elif prev in ("goto", "last", "গত") and ref:
                delta = -((ref.weekday() - WEEKDAYS[w]) % 7 or 7)
                add(_date_entry(low[toks[i - 1][1]:e], (toks[i - 1][1], e),
                                ref, offset=delta))
            else:
                add(_date_entry(w, (s, e), ref, status="ambiguous",
                                reason="weekday_direction"))
            i += 1
            continue
        i += 1
    dates.sort(key=lambda d: d["span"][0])
    return dates, spans


