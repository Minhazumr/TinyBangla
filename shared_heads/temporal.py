"""Temporal head: relative dates and deadlines in Bangla/Banglish/EN.

Deterministic rules only. Anything direction- or period-ambiguous
(bare kal/porshu/weekday, "next week", clock time without daypart)
stays ambiguous/unresolved with candidates instead of being guessed.
The caller supplies reference_date; without it relative dates keep
their offset but no ISO date is invented.
"""
import re
from datetime import date, timedelta

from .intent import normalise
from .lexicon import NUMBER_WORDS

RELATIVE = {"aj": 0, "ajke": 0, "ajker": 0, "today": 0, "আজ": 0,
            "আজকে": 0, "আজকের": 0, "gotokal": -1, "yesterday": -1,
            "গতকাল": -1, "agamikal": 1, "tomorrow": 1, "আগামীকাল": 1}
WEEKDAYS = {}
for _i, _names in enumerate([
        "monday shombar সোমবার", "tuesday mongolbar মঙ্গলবার",
        "wednesday budhbar বুধবার", "thursday brihoshpotibar বৃহস্পতিবার",
        "friday shukrobar শুক্রবার", "saturday shonibar শনিবার",
        "sunday robibar রবিবার"]):
    for _n in _names.split():
        WEEKDAYS[_n] = _i
        if not _n.isascii():  # possessive suffix: শুক্রবারের মধ্যে
            WEEKDAYS[_n + "ের"] = _i
MONTHS = {}
for _i, _names in enumerate([
        "january jan জানুয়ারি", "february feb ফেব্রুয়ারি", "march mar মার্চ",
        "april apr এপ্রিল", "may মে", "june jun জুন", "july jul জুলাই",
        "august aug আগস্ট", "september sep সেপ্টেম্বর", "october oct অক্টোবর",
        "november nov নভেম্বর", "december dec ডিসেম্বর"], 1):
    for _n in _names.split():
        MONTHS[_n] = _i
DAY_PARTS = {"sokal": "morning", "সকাল": "morning", "dupur": "noon",
             "দুপুর": "noon", "bikal": "afternoon", "বিকাল": "afternoon",
             "sondha": "evening", "সন্ধ্যা": "evening", "rat": "night",
             "রাত": "night"}
DEADLINE_AFTER = ("er moddhe", "moddhe", "এর মধ্যে", "মধ্যে", "er age",
                  "এর আগে", "deadline")
DEADLINE_BEFORE = ("by", "before", "deadline")
_TOKEN = re.compile(r"[^\s,;:!?।()']+")
_TIME = re.compile(r"\b(\d{1,2}):(\d{2})\s*(am|pm)?\b")
_CLOCK = re.compile(r"\b(\d{1,2})\s*(tay|টায়|tar|টার|am|pm)\b")


def _entry(surface, span, ref, offset=None, iso=None, status="resolved",
           kind="date", candidates=None, reason=None, relation=None):
    if iso is None and offset is not None and ref is not None \
            and status == "resolved":
        iso = (ref + timedelta(days=offset)).isoformat()
    if iso is None and status == "resolved" and kind != "time":
        status, reason = "unresolved", reason or "reference_date_missing"
    return {"kind": kind, "iso": iso, "time": None, "datetime": None,
            "offset_days": offset, "status": status, "surface": surface,
            "span": list(span), "candidates": candidates or [],
            "reason": reason, "relation": relation}


def _tokens(low):
    return [(m.group(0), m.start(), m.end()) for m in _TOKEN.finditer(low)]


def _num(word):
    return int(word) if word.isdigit() else NUMBER_WORDS.get(word)


def extract_temporal(text, reference_date=None):
    """Return a list of temporal entries in text order (may be empty)."""
    ref = reference_date
    if isinstance(ref, str):
        ref = date.fromisoformat(ref)
    low = normalise(text or "")
    toks = _tokens(low)
    words = [t[0] for t in toks]
    entries, taken = [], []

    def add(entry):
        entries.append(entry)
        taken.append(tuple(entry["span"]))

    def overlaps(s, e):
        return any(s < b and a < e for a, b in taken)

    # Absolute ISO and "12 dec 2026" / "১২ ডিসেম্বর ২০২৬".
    for m in re.finditer(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b", low):
        try:
            iso = date(*map(int, m.groups())).isoformat()
            add(_entry(m.group(0), m.span(), ref, iso=iso))
        except ValueError:
            add(_entry(m.group(0), m.span(), ref, status="unresolved",
                       reason="invalid_date"))
    mon = "|".join(sorted(MONTHS, key=len, reverse=True))
    for m in re.finditer(rf"\b(\d{{1,2}})\s+({mon})\s+(\d{{4}})\b", low):
        if overlaps(*m.span()):
            continue
        try:
            iso = date(int(m.group(3)), MONTHS[m.group(2)],
                       int(m.group(1))).isoformat()
            add(_entry(m.group(0), m.span(), ref, iso=iso))
        except ValueError:
            add(_entry(m.group(0), m.span(), ref, status="unresolved",
                       reason="invalid_date"))

    i = 0
    while i < len(toks):
        w, s, e = toks[i]
        nxt = words[i + 1] if i + 1 < len(words) else ""
        prev = words[i - 1] if i else ""
        if overlaps(s, e):
            i += 1
            continue
        # N din/soptaho/mash age|pore|moddhe, N days/weeks ago|later
        n = _num(w)
        unit_days = {"din": 1, "দিন": 1, "day": 1, "days": 1,
                     "soptaho": 7, "সপ্তাহ": 7, "week": 7, "weeks": 7,
                     "mash": 30, "মাস": 30, "month": 30, "months": 30}
        if n is not None and nxt in unit_days:
            after = words[i + 2] if i + 2 < len(words) else ""
            span = (s, toks[i + 2][2]) if after else (s, toks[i + 1][2])
            approx = unit_days[nxt] == 30
            if after in ("age", "aage", "আগে", "ago"):
                add(_entry(low[span[0]:span[1]], span, ref,
                           offset=-n * unit_days[nxt],
                           status="unresolved" if approx else "resolved",
                           kind="approx_period" if approx else "date",
                           reason="approximate_period" if approx else None))
                i += 3
                continue
            if after in ("pore", "por", "পরে", "later"):
                add(_entry(low[span[0]:span[1]], span, ref,
                           offset=n * unit_days[nxt],
                           status="unresolved" if approx else "resolved",
                           kind="approx_period" if approx else "date",
                           reason="approximate_period" if approx else None))
                i += 3
                continue
            if after in ("moddhe", "মধ্যে") or nxt + "er" == after:
                add(_entry(low[span[0]:span[1]], span, ref,
                           offset=n * unit_days[nxt], kind="deadline",
                           relation="by"))
                i += 3
                continue
            # "3 diner moddhe": unit carries the possessive suffix
        if n is not None and nxt in ("diner", "দিনের") and \
                (words[i + 2] if i + 2 < len(words) else "") in \
                ("moddhe", "মধ্যে"):
            span = (s, toks[i + 2][2])
            add(_entry(low[span[0]:span[1]], span, ref, offset=n,
                       kind="deadline", relation="by"))
            i += 3
            continue
        # this/next/last week|month: approximate period, never exact
        if w in ("ei", "agami", "goto", "this", "next", "last", "এই",
                 "আগামী", "গত") and nxt in (
                "soptahe", "soptaho", "week", "সপ্তাহে", "সপ্তাহ", "mase",
                "mashe", "month", "মাসে", "মাস"):
            sign = -1 if w in ("goto", "last", "গত") else \
                0 if w in ("ei", "this", "এই") else 1
            days = 7 if nxt in ("soptahe", "soptaho", "week", "সপ্তাহে",
                                "সপ্তাহ") else 30
            span = (s, toks[i + 1][2])
            add(_entry(low[span[0]:span[1]], span, ref, offset=sign * days,
                       status="unresolved", kind="approx_period",
                       reason="approximate_period"))
            i += 2
            continue
        # agami/goto porshu resolves; bare porshu/kal does not
        if w in ("porshu", "পরশু", "kal", "কাল"):
            if prev in ("agami", "goto", "আগামী", "গত") and w in (
                    "porshu", "পরশু"):
                sign = 1 if prev in ("agami", "আগামী") else -1
                span = (toks[i - 1][1], e)
                add(_entry(low[span[0]:span[1]], span, ref, offset=2 * sign))
            else:
                deltas = (-2, 2) if w in ("porshu", "পরশু") else (-1, 1)
                cands = [(ref + timedelta(days=d)).isoformat()
                         for d in deltas] if ref else []
                add(_entry(w, (s, e), ref, status="ambiguous",
                           candidates=cands, reason="direction_ambiguous"))
            i += 1
            continue
        if w in RELATIVE:
            add(_entry(w, (s, e), ref, offset=RELATIVE[w]))
            i += 1
            continue
        if w in WEEKDAYS:
            if prev in ("agami", "next", "আগামী") and ref:
                delta = (WEEKDAYS[w] - ref.weekday()) % 7 or 7
                span = (toks[i - 1][1], e)
                add(_entry(low[span[0]:span[1]], span, ref, offset=delta))
            elif prev in ("goto", "last", "গত") and ref:
                delta = -((ref.weekday() - WEEKDAYS[w]) % 7 or 7)
                span = (toks[i - 1][1], e)
                add(_entry(low[span[0]:span[1]], span, ref, offset=delta))
            elif prev in ("agami", "next", "আগামী", "goto", "last", "গত"):
                add(_entry(w, (s, e), ref, status="unresolved",
                           reason="reference_date_missing"))
            else:
                cands = []
                if ref:
                    fwd = (WEEKDAYS[w] - ref.weekday()) % 7
                    cands = [(ref + timedelta(days=d)).isoformat()
                             for d in sorted({fwd - 7, fwd, fwd + 7}
                                             - {0} if fwd == 0 else
                                             {fwd - 7, fwd})]
                add(_entry(w, (s, e), ref, status="ambiguous",
                           candidates=cands, reason="weekday_direction"))
            i += 1
            continue
        i += 1

    _apply_deadline_cues(low, entries)
    entries.extend(_extract_times(low, toks, words))
    _combine(entries)
    entries.sort(key=lambda x: x["span"][0])
    if not entries and re.search(r"(?<!\w)(deadline|shesh tarikh|"
                                 r"শেষ তারিখ)(?!\w)", low):
        entries.append(_entry("deadline", (0, 0), ref, kind="deadline",
                              status="unresolved",
                              reason="deadline_date_missing"))
    return entries


def _apply_deadline_cues(low, entries):
    """Promote a date entry to deadline when a cue hugs its span."""
    for entry in entries:
        if entry["kind"] != "date":
            continue
        s, e = entry["span"]
        after = low[e:e + 16].strip()
        before = low[max(0, s - 16):s].strip()
        if any(after.startswith(c) for c in DEADLINE_AFTER) or \
                any(before.endswith(c) for c in DEADLINE_BEFORE):
            entry["kind"] = "deadline"
            entry["relation"] = "before" if (
                after.startswith(("er age", "এর আগে")) or
                before.endswith("before")) else "by"


def _extract_times(low, toks, words):
    out, spans = [], []
    for m in _TIME.finditer(low):
        hour, minute = int(m.group(1)), int(m.group(2))
        if hour > 23 or minute > 59:
            out.append(_time_entry(m.group(0), m.span(), None,
                                   "unresolved", "invalid_time"))
            continue
        if m.group(3) == "pm" and hour < 12:
            hour += 12
        if m.group(3) == "am" and hour == 12:
            hour = 0
        out.append(_time_entry(m.group(0), m.span(),
                               f"{hour:02d}:{minute:02d}", "resolved"))
        spans.append(m.span())
    for m in _CLOCK.finditer(low):
        if any(s < m.end() and m.start() < e for s, e in spans):
            continue
        hour, suffix = int(m.group(1)), m.group(2)
        if hour > 12:
            out.append(_time_entry(m.group(0), m.span(), None,
                                   "unresolved", "invalid_time"))
            continue
        if suffix in ("am", "pm"):
            h = hour % 12 + (12 if suffix == "pm" else 0)
            out.append(_time_entry(m.group(0), m.span(), f"{h:02d}:00",
                                   "resolved"))
            continue
        part = None
        for w, s, e in toks:
            if e <= m.start() and m.start() - e <= 12 and w in DAY_PARTS:
                part = DAY_PARTS[w]
        if part is None:
            cands = [f"{hour % 12:02d}:00", f"{hour % 12 + 12:02d}:00"]
            out.append(_time_entry(m.group(0), m.span(), None, "ambiguous",
                                   "daypart_missing", cands))
        else:
            h = hour % 12 + (12 if part in ("afternoon", "evening",
                                            "night", "noon") else 0)
            if part == "noon" and hour == 12:
                h = 12
            out.append(_time_entry(m.group(0), m.span(), f"{h:02d}:00",
                                   "resolved"))
    return out


def _time_entry(surface, span, time, status, reason=None, candidates=None):
    entry = _entry(surface, span, None, status=status, kind="time",
                   reason=reason, candidates=candidates)
    entry["time"] = time
    return entry


def _combine(entries):
    """Attach a lone resolved time to a lone resolved date/deadline."""
    dates = [e for e in entries if e["kind"] in ("date", "deadline")
             and e["iso"]]
    times = [e for e in entries if e["kind"] == "time" and e["time"]]
    if len(dates) == 1 and len(times) == 1:
        dates[0]["time"] = times[0]["time"]
        dates[0]["datetime"] = f"{dates[0]['iso']}T{times[0]['time']}"
