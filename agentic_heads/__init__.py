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
from .clauses import split_clauses
from .heads import classify_clause
from .lexicon import LABELS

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
    for part in split_clauses(text):
        result = classify_clause(part["text"], reference_date)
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
    needs = list(dict.fromkeys(
        n for c in clauses for n in c["needs_confirmation"]))
    if not clauses or all(c["status"] == "abstain" for c in clauses):
        status = "abstain"
    elif any(c["status"] != "resolved" for c in clauses):
        status = "ambiguous"
    else:
        status = "resolved"
    return {"text": text, "status": status, "clauses": clauses,
            "labels": [c["label"] for c in clauses],
            "needs_confirmation": needs}
