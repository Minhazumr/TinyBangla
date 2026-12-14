"""General intent head: question/command/request/correction/
confirmation/rejection/comparison/followup, with abstain/ambiguous.

Rule/feature scoring over lexicon.py cues plus a few structural
patterns (bare yes/no, "na <number>", leading conjunction, "?").
Confidence is an uncalibrated evidence share, not a probability.
"""
import re

from .lexicon import BN_DIGITS, GENERIC_LABELS, INTENT_CUES

_PATTERNS = {}
for _label, _cues in INTENT_CUES.items():
    _PATTERNS[_label] = [
        (re.compile(r"(?<!\w)" + re.escape(p) + r"(?!\w)"), p, w)
        for p, w in _cues]

_BARE = {"na": "rejection", "no": "rejection", "না": "rejection",
         "ha": "confirmation", "yes": "confirmation", "ok": "confirmation",
         "হ্যাঁ": "confirmation", "thik ache": "confirmation"}
_NEG_NUM = re.compile(
    r"(?<!\w)(na|না)\s*,?\s*\d|"
    r"\d\s*(?:kg|g|taka|tk|কেজি|টাকা)?\s*(na|না)\s*,?\s*\d")
_LEAD_CONJ = re.compile(r"^\s*(ar|and|ebong|আর|এবং)\b")


def normalise(text):
    """Lowercase + Bangla digits to ASCII (1:1, spans stay valid)."""
    return text.translate(BN_DIGITS).lower()


def classify_intent(text):
    """Return {label, status, confidence, evidence, candidates, reason}.

    status: resolved | ambiguous (label None, candidates ranked) |
    abstain (label None, no usable evidence).
    """
    low = normalise(text or "")
    stripped = low.strip(" \t\r\n.!।")
    scores, evidence = {}, {}
    for label, pats in _PATTERNS.items():
        for pat, phrase, weight in pats:
            if pat.search(low):
                scores[label] = scores.get(label, 0) + weight
                evidence.setdefault(label, []).append(phrase)
    # Sentence-initial position disambiguates the generic forms:
    # "when does it open" is a question, "open it when..." a command.
    first = stripped.split()[0] if stripped.split() else ""
    specific_max = max((s for l, s in scores.items()
                        if l not in GENERIC_LABELS), default=0)
    for label in GENERIC_LABELS if specific_max < 2 else ():
        if any(phrase == first for phrase, _ in INTENT_CUES[label]):
            scores[label] = scores.get(label, 0) + 1
            evidence.setdefault(label, []).append("<initial>")
    if "?" in low or "？" in low:
        scores["question"] = scores.get("question", 0) + 2
        evidence.setdefault("question", []).append("?")
    if stripped in _BARE:
        label = _BARE[stripped]
        scores[label] = scores.get(label, 0) + 3
        evidence.setdefault(label, []).append("<bare>")
    if _NEG_NUM.search(low):
        scores["correction"] = scores.get("correction", 0) + 4
        evidence.setdefault("correction", []).append("<na+number>")
    if _LEAD_CONJ.search(low):
        # A short continuation is a followup on its own; a
        # long sentence starting with a conjunction needs more evidence.
        weight = 2 if len(low.split()) <= 4 or re.search(r"\d", low) else 1
        scores["followup"] = scores.get("followup", 0) + weight
        evidence.setdefault("followup", []).append("<leading-conjunction>")

    ranked = sorted(scores.items(), key=lambda kv: -kv[1])
    ranked = [(l, s) for l, s in ranked if s > 0]
    if not ranked or ranked[0][1] < 2:
        return {"label": None, "status": "abstain", "confidence": 0.0,
                "evidence": [], "candidates": [l for l, _ in ranked],
                "reason": "insufficient_evidence"}

    top_label, top = ranked[0]
    second_label, second = ranked[1] if len(ranked) > 1 else (None, 0)

    # A confirmation followed by "?" may be checking, not confirming.
    if top_label == "confirmation" and "?" in low and second >= top - 1:
        return _ambiguous(ranked, evidence, "confirmation_or_question")
    # Politeness marker defines a request even with an imperative verb.
    if top_label == "command" and scores.get("request", 0) >= 3:
        top_label, top = "request", scores["request"]
        second_label, second = "command", ranked[0][1]
    elif second and top - second <= 1 and (second >= 3 or top == second):
        # Specific intent beats a generic form (question/command) with
        # comparable evidence; two specific intents that close tie.
        specific = [l for l, _ in ranked[:2] if l not in GENERIC_LABELS]
        if len(specific) == 1 and scores[specific[0]] >= 2:
            top_label, top = specific[0], scores[specific[0]]
            other = [l for l, _ in ranked[:2] if l != top_label][0]
            second_label, second = other, scores[other]
        else:
            return _ambiguous(ranked, evidence, "close_evidence")

    confidence = round(top / (top + second + 2), 3)
    return {"label": top_label, "status": "resolved",
            "confidence": confidence,
            "evidence": evidence.get(top_label, []),
            "candidates": [l for l, _ in ranked], "reason": None}


def _ambiguous(ranked, evidence, reason):
    top = ranked[0][1]
    cands = [l for l, s in ranked if s >= top - 1]
    return {"label": None, "status": "ambiguous", "confidence": 0.0,
            "evidence": {l: evidence.get(l, []) for l in cands},
            "candidates": cands, "reason": reason}
