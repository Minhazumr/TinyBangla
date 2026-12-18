"""Agentic heads for TinyBangla: reminders, tasks, commitments,
orders and queries over compound, multi-clause utterances.

Rule+trained hybrid (heads.py + model.py) with a deterministic
clause splitter (clauses.py) and directionality (who acts, who
receives, which way value flows). Stdlib-only runtime, offline,
Bangla/Banglish/English. It does not import, read or modify the
transaction model weights or labels, so the transaction accuracy
gate cannot regress through this package; whether to act on a
clause stays the app's decision. Contract: docs/AGENTIC-HEADS.md.
"""
import re

from shared_heads.intent import normalise

from .clauses import split_clauses
from .heads import classify_clause
from .lexicon import LABELS

_TOKEN = re.compile(r"[^\s,.;।!?]+")
_INTERROGATIVE = frozenset(
    "koi koytay koto kobe kothay ki kemon kokhon ke keno "
    "কই কয়টায় কত কবে কোথায় কি কী কেমন কখন কে কেন".split())
_NEGATED_IMPERATIVE = re.compile(
    r"\b(dio|dao|korio|koro|diben|diyen|den|pathaio|pathao)"
    r"\s+(na|না)\b|দিও\s+না|দাও\s+না")
_ABSENCE = frozenset(("nai", "নাই", "hoyni", "হয়নি"))


def _is_correction_fragment(clause):
    """A short abstain fragment ending in na/না ("na na",
    "lal ta na", "kalke na") states what NOT to pick; it carries
    no action of its own. Longer or ambiguous fragments ("shudhu
    na bollei hobe na") are real clauses and do not qualify."""
    if clause["reason"] not in ("insufficient_evidence",
                                 "rule_model_disagree") or \
            any(s > 0 for s in clause["rule_scores"].values()):
        return False
    toks = _TOKEN.findall(normalise(clause["text"] or ""))
    return 0 < len(toks) <= 4 and toks[-1] in ("na", "না")


def _is_context_clause(clause, resolved):
    """A background/specification/cause clause ("appointment
    ache", "jhal kom dite bolis", "fridge e nai") with no or weak
    rule evidence carries no act of its own. Guards keep real
    second acts asking: a negated imperative ("phone dio na") is
    an instruction, a bare-negated present statement ("pani
    uthtese na") is unresolved business (absence "nai" and
    conditional clauses are background), and beside a resolved
    query the context must itself be interrogative -- otherwise
    "oita pathai dio, bujhso konta?" would resolve on the
    confirmation question alone."""
    if clause["reason"] not in ("insufficient_evidence",
                                 "rule_model_disagree",
                                 "vague_query"):
        return False
    if max(clause["rule_scores"].values(), default=0) > 2:
        return False
    text = normalise(clause["text"] or "")
    toks = _TOKEN.findall(text)
    if not 0 < len(toks) <= 8:
        return False
    if any(t in ("cancel", "batil", "বাতিল") for t in toks):
        return False
    if _NEGATED_IMPERATIVE.search(text):
        return False
    if clause["polarity"] == "negative" and not clause["conditional"] \
            and not _ABSENCE.intersection(toks):
        return False
    if any(c["label"] == "query" for c in resolved) and \
            not _INTERROGATIVE.intersection(toks) and \
            any(t in ("dio", "dao", "koro", "den", "diyen",
                      "pathao", "ano", "rakho", "দিও", "দাও",
                      "করো", "দেন", "পাঠাও", "আনো", "রাখো")
                for t in toks):
        # Imperative context beside a confirmation question
        # ("oita kore dio, bujhso konta?") is the real act and
        # still asks; statement background beside a question
        # ("parcel pouchaise? tracking e bujhtesi na", "if I pay
        # today, when...?") carries no act of its own.
        return False
    return True

__all__ = ["analyze_agentic", "split_clauses", "classify_clause", "LABELS"]
__version__ = "0.1.0-prototype"


def analyze_agentic(text, reference_date=None):
    """Split into clauses and classify each with its own head/slots.

    reference_date: datetime.date or ISO string, app-supplied "today"
    for temporal slots; without it no ISO date is invented.
    Overall status: "abstain" when every clause abstains,
    "ambiguous" when any clause needs a choice, else "resolved".
    Clause order and connectors are preserved. Inheritance is
    explicit and narrow: an ambiguous later clause with positive
    rule evidence for the previous resolved label continues that act
    (source "hybrid+inherited"); otherwise "unknown" stays unknown.
    """
    clauses = []
    parts = split_clauses(text)
    for part in parts:
        result = classify_clause(part["text"], reference_date,
                                 single=len(parts) == 1)
        prev = clauses[-1] if clauses else None
        # Multi-clause inheritance: a later clause that is ambiguous
        # but carries some evidence for the previous clause's label
        # continues that
        # act; actor inherits too. Only with positive rule evidence
        # for that label -- never invented from nothing.
        if prev and prev["status"] == "resolved" and \
                result["status"] == "ambiguous" and \
                result["reason"] in ("rule_model_disagree",
                                     "close_evidence") and \
                result["rule_scores"].get(prev["label"], 0) > 0 and \
                part["relation"] in ("addition", "sequence"):
            result.update({"label": prev["label"], "status": "resolved",
                           "source": "hybrid+inherited", "reason": None})
            result["needs_confirmation"] = [
                n for n in result["needs_confirmation"]
                if n not in ("rule_model_disagree", "close_evidence")]
            if result["direction"]["actor"] == "unknown":
                result["direction"]["actor"] = prev["direction"]["actor"]
                result["direction"]["evidence"].append("inherited-actor")
        result.update({"span": part["span"],
                       "connector": part["connector"],
                       "relation": part["relation"]})
        clauses.append(result)
    # Correction fragments ("na na, lal ta na, nil jama tai order
    # koro") do not block resolution: every real clause resolved
    # positive means the corrected act is clear. A negated main
    # clause ("na na, thak, lagbe na") is a cancellation, not a
    # correction, so it still asks.
    real = [c for c in clauses if not _is_correction_fragment(c)]
    # A corrected question ("na, ekhon na, pore, bujhla?") and a
    # correction-plus-cancel item swap ("nil shirt pack koro,
    # oita cancel") still ask: neither names a clear act.
    corrected = len(real) < len(clauses) and bool(real) and \
        all(c["status"] == "resolved" and c["polarity"] == "positive"
            and c["label"] != "query"
            and "cancel_action" not in c["needs_confirmation"]
            for c in real)
    # Context clauses (above) likewise do not block a clear main
    # act: every resolved clause positive with strong rule
    # evidence (query >= 3 beside an interrogative context, else
    # >= 4), no cancellation. A conditional context still flags
    # conditional_action so the app confirms before acting.
    resolved = [c for c in clauses if c["status"] == "resolved"]
    context = [c for c in clauses if c["status"] != "resolved"]
    # A pure fallback clause ("na parle thak", "na hoile nai")
    # after a conditional imperative only says the act is
    # optional; it carries no act and does not block a resolved
    # conditional main clause at score >= 3.
    def _is_fallback(c):
        toks = _TOKEN.findall(normalise(c["text"] or ""))
        return toks[:2] in (["na", "parle"], ["na", "hoile"],
                            ["na", "hole"], ["না", "পারলে"],
                            ["না", "হইলে"], ["না", "হলে"]) and \
            len(toks) <= 4 and \
            not any(s > 0 for s in c["rule_scores"].values())
    # A resolved negative correction with no rule evidence of its
    # own ("na, ami 4tay na") beside a positive clause of the
    # same label states what NOT to pick; the positive clause is
    # the act, so background context may still clear. A promise
    # main ("6tay pouchabo bole dilam", score 2) counts: the
    # correction itself anchors that a choice was made.
    def _is_resolved_correction(c):
        return c["polarity"] == "negative" and \
            not any(s > 0 for s in c["rule_scores"].values()) and \
            any(o is not c and o["label"] == c["label"] and
                o["polarity"] == "positive" and
                o["rule_scores"].get(o["label"], 0) >= 2
                for o in resolved)
    main = [c for c in resolved if not _is_resolved_correction(c)]
    # Same correction, unresolved shape ("na, ami sokale na"
    # beside "bikele asbo bole dilam"): na-framed, no rule
    # evidence, beside a positive main -- states what NOT to
    # pick, carries no act of its own.
    def _is_correction_context(c):
        toks = _TOKEN.findall(normalise(c["text"] or ""))
        return c["polarity"] == "negative" and \
            not any(s > 0 for s in c["rule_scores"].values()) and \
            not _NEGATED_IMPERATIVE.search(normalise(c["text"] or "")) and \
            0 < len(toks) <= 6 and \
            (toks[0] in ("na", "না") or toks[-1] in ("na", "না")) and \
            any(o["polarity"] == "positive" and
                o["label"] != "query" and
                o["rule_scores"].get(o["label"], 0) >= 2
                for o in resolved)
    def _is_negated_correction(c):
        # "Don't remind me today, remind me Monday" / "don't send
        # the red one, send the green" / "na na, delete koiro na,
        # upload kore rakho": the negated clause states what NOT
        # to pick beside one clear positive main label. Two main
        # labels or a cancellation still ask.
        toks = _TOKEN.findall(normalise(c["text"] or ""))
        labels = {o["label"] for o in main}
        if labels == {"query"}:
            # Negative statement background beside a question
            # ("parcel pouchaise? tracking e bujhtesi na") carries
            # no act; uncertainty about the answer ("sure na")
            # still asks.
            return c["polarity"] == "negative" and \
                0 < len(toks) <= 9 and not any(
                    x in normalise(c["text"] or "") for x in
                    ("sure na", "jani na", "জানি না", "hoyto",
                     "হয়তো")) and all(
                    o["rule_scores"].get("query", 0) >= 5
                    for o in main)
        return c["polarity"] == "negative" and len(labels) == 1 and \
            (toks[0] in ("don't", "dont", "do", "na", "না") or
             _NEGATED_IMPERATIVE.search(
                 normalise(c["text"] or ""))) and \
            not (labels != {"reminder"} and any(
                x in normalise(c["text"] or "") for x in
                ("knock", "remind", "mone kor", "নক", "মনে কর"))) and \
            0 < len(toks) <= 9 and \
            "cancel_action" not in c["needs_confirmation"] and \
            all(o["polarity"] == "positive" and
                o["rule_scores"].get(o["label"], 0) >= 3
                for o in main)
    def _is_vocative_ack(c):
        toks = _TOKEN.findall(normalise(c["text"] or ""))
        return 0 < len(toks) <= 3 and all(t in (
            "thik", "ache", "ঠিক", "আছে", "accha", "আচ্ছা", "ok",
            "bhaiya", "ভাইয়া", "apu", "আপু", "chacha", "চাচা",
            "sir", "স্যার", "mama", "মামা", "ma", "মা", "khalamma",
            "খালাম্মা", "na", "না") for t in toks)
    has_correction = any(_is_resolved_correction(c) for c in resolved) \
        or any(_is_correction_context(c) for c in context)
    contextual = bool(main) and bool(context) and \
        all(c["polarity"] == "positive" and
            "cancel_action" not in c["needs_confirmation"] and
            c["rule_scores"].get(c["label"], 0) >=
            (2 if has_correction else
             3 if c["label"] == "query" or
             all(_is_fallback(x) for x in context) else 4)
            for c in main) and \
        all(_is_context_clause(c, resolved) or _is_fallback(c)
            or _is_correction_context(c)
            or _is_negated_correction(c) or _is_vocative_ack(c)
            for c in context)
    if corrected:
        needs = list(dict.fromkeys(
            n for c in real for n in c["needs_confirmation"]))
    elif contextual:
        needs = list(dict.fromkeys(
            [n for c in resolved for n in c["needs_confirmation"]] +
            (["conditional_action"]
             if any(c["conditional"] for c in context) else [])))
    else:
        needs = list(dict.fromkeys(
            n for c in clauses for n in c["needs_confirmation"]))
    # A bare negative correction alone ("na, ami 5tay na")
    # names no act: resolved-negative with no rule evidence
    # and no positive partner asks instead of resolving.
    bare_negative = bool(clauses) and all(
        c["status"] == "resolved" and c["polarity"] == "negative"
        and not any(s > 0 for s in c["rule_scores"].values())
        for c in clauses)
    if not clauses or all(c["status"] == "abstain" for c in clauses):
        status = "abstain"
    elif bare_negative:
        status = "ambiguous"
    elif corrected or contextual or \
            all(c["status"] == "resolved" for c in clauses):
        status = "resolved"
    else:
        status = "ambiguous"
    return {"text": text, "status": status, "clauses": clauses,
            "labels": [c["label"] for c in clauses],
            "needs_confirmation": needs}
