"""Shared-heads prototype for TinyBangla: intent / temporal / context.

Separate lightweight rule/feature module (stdlib only, offline,
Bangla/Banglish/English). It does not import, read, or modify the
transaction model weights or labels, so the transaction accuracy gate
cannot regress through this package; the app decides whether to call
it and whether to apply a proposed context state.

Contract: docs/SHARED-HEADS.md.
"""
from .context import resolve_context
from .intent import classify_intent
from .temporal import extract_temporal

__all__ = ["analyze", "classify_intent", "extract_temporal",
           "resolve_context"]
__version__ = "0.1.0-prototype"


def analyze(text, reference_date=None, state=None):
    """Run all three heads over one utterance.

    reference_date: datetime.date or ISO string, app-supplied "today".
    state: app-supplied current draft entry for context resolution
    (see context.py); None means no context is available.
    Returns structured output with per-head status; overall status is
    "abstain" when intent abstains and no head resolved anything,
    "ambiguous" when any head needs a choice, else "resolved".
    """
    intent = classify_intent(text)
    temporal = extract_temporal(text, reference_date)
    context = resolve_context(text, state, reference_date)
    needs = list(context["needs_confirmation"])
    needs += [e["reason"] for e in temporal
              if e["status"] in ("ambiguous", "unresolved") and e["reason"]]
    if intent["status"] == "ambiguous":
        needs.append(intent["reason"] or "intent_ambiguous")
    needs = list(dict.fromkeys(n for n in needs if n))
    if intent["status"] == "abstain" and not temporal and \
            context["status"] == "none":
        status = "abstain"
    elif intent["status"] == "ambiguous" or \
            context["status"] in ("ambiguous", "unresolved") or \
            any(e["status"] == "ambiguous" for e in temporal):
        status = "ambiguous"
    else:
        status = "resolved"
    return {"text": text, "status": status, "intent": intent,
            "temporal": temporal, "context": context,
            "needs_confirmation": needs}
