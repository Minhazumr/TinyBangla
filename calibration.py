#!/usr/bin/env python3
"""Calibration + abstention states (specialist D).

Confidence definition (the one Kotlin TinyModel emits and train_v4/v5
evaluate):  softmax(joint / T)[best],  joint = alpha*logP(intent)
+ logP(category) over compatible pairs only.
eval_v6.py used a DIFFERENT, unnormalised score exp(alpha*log pi + log pc);
thresholds tuned on one do not transfer to the other -- measured in
docs/NORMALISATION-CALIBRATION.md. This module only uses the Kotlin one.

States (mutually exclusive, priority order):
  unknown    OOD / empty / gibberish / very low confidence: no usable
             interpretation; ask openly or manual entry. Never auto-record.
  ambiguous  competing or opposite interpretations (baki direction, bare
             person/item direction, negation, future/planned, amount range,
             multiple amounts, near-tie margin): ask a choice question.
  partial    one interpretation but a required slot is missing (amount,
             purpose, canonical category): ask for that slot.
  clarify    interpretation + slots present but confidence/margin below the
             auto threshold: show confirmation card.
  understood confident, unambiguous, slots present: may auto-record.

Thresholds are parameters, not constants of nature. Defaults below are the
legacy gate values; eval_normalisation_calibration.py fits temperature and
precision-target thresholds on dev-main and reports transfer to test /
hard / spelling / OOD slices. Refit on consented real data before shipping
any threshold as a calibrated claim.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

STATES = ("understood", "partial", "ambiguous", "unknown", "clarify")


# --- calibration metrics (pure python, no numpy dependency) -----------------
def ece(conf, correct, bins=10, equal_mass=False):
    """Expected calibration error. conf/correct: parallel sequences."""
    pairs = sorted(zip(conf, correct))
    n = len(pairs)
    if n == 0:
        return float("nan")
    groups = []
    if equal_mass:
        for b in range(bins):
            groups.append(pairs[b * n // bins:(b + 1) * n // bins])
    else:
        groups = [[] for _ in range(bins)]
        for c, y in pairs:
            groups[min(bins - 1, int(c * bins))].append((c, y))
    return sum(len(g) / n * abs(sum(y for _, y in g) / len(g)
                                 - sum(c for c, _ in g) / len(g))
               for g in groups if g)


def reliability(conf, correct, bins=10):
    """Rows: (bin_lo, bin_hi, n, mean_conf, accuracy)."""
    groups = [[] for _ in range(bins)]
    for c, y in zip(conf, correct):
        groups[min(bins - 1, int(c * bins))].append((c, y))
    return [(b / bins, (b + 1) / bins, len(g),
             sum(c for c, _ in g) / len(g) if g else None,
             sum(y for _, y in g) / len(g) if g else None)
            for b, g in enumerate(groups)]


def brier(conf, correct):
    return sum((c - y) ** 2 for c, y in zip(conf, correct)) / len(conf)


def nll(conf, correct, eps=1e-12):
    return -sum(y * math.log(max(c, eps))
                + (1 - y) * math.log(max(1 - c, eps))
                for c, y in zip(conf, correct)) / len(conf)


def precision_coverage(conf, correct, thresholds):
    """For each threshold: (thr, coverage, precision) on conf >= thr."""
    out = []
    for thr in thresholds:
        sel = [y for c, y in zip(conf, correct) if c >= thr]
        out.append((thr, len(sel) / len(conf),
                    sum(sel) / len(sel) if sel else None))
    return out


def coverage_at_precision(conf, correct, target):
    """Max coverage (by confidence ranking) with precision >= target.
    Ranking analysis only -- not a threshold that transfers by itself."""
    order = sorted(zip(conf, correct), reverse=True)
    hits, best = 0, 0.0
    for i, (_, y) in enumerate(order, 1):
        hits += y
        if hits / i >= target:
            best = i / len(order)
    return best


def threshold_for_precision(conf, correct, target, grid=None):
    """Smallest grid threshold whose selected precision >= target, with
    its coverage; (None, 0, None) if no grid point reaches the target.
    Fit this on dev, never on the set you report."""
    if grid is None:
        grid = [i / 200 for i in range(40, 201)]      # 0.20..1.00
    for thr in grid:
        sel = [y for c, y in zip(conf, correct) if c >= thr]
        if sel and sum(sel) / len(sel) >= target:
            return thr, len(sel) / len(conf), sum(sel) / len(sel)
    return None, 0.0, None


def softmax_conf(joint_row, temperature):
    """Confidence of the best joint score under softmax(joint/T).
    joint_row: scores with -inf for incompatible pairs."""
    best = max(joint_row)
    denom = sum(math.exp((v - best) / temperature)
                for v in joint_row if v > -1e8)
    return 1.0 / denom


def fit_temperature(joint_rows, correct, grid=None):
    """Grid-fit T minimising NLL of the top-1 correctness. Fit on dev."""
    if grid is None:
        grid = [0.05, 0.08, 0.1, 0.12, 0.15, 0.18, 0.22, 0.26, 0.3, 0.35,
                0.4, 0.5, 0.65, 0.8, 1.0, 1.3, 1.7, 2.2]
    scored = []
    for t in grid:
        conf = [softmax_conf(r, t) for r in joint_rows]
        scored.append((nll(conf, correct), t))
    best_nll, best_t = min(scored)
    return best_t, best_nll, scored


# --- abstention state machine ------------------------------------------------
@dataclass
class StateInput:
    confidence: float
    margin: float | None = None
    gate_decision: str | None = None     # auto_record | confirm | ask
    gate_question: str | None = None     # baki_direction, amount, ...
    flags: set = field(default_factory=set)   # from normalisation.analyse
    amount_present: bool = False
    unknown_ratio: float = 0.0
    lexicon_ambiguous: bool = False
    intent: str | None = None


@dataclass
class StateResult:
    state: str                           # one of STATES
    reasons: list = field(default_factory=list)
    question_key: str | None = None


@dataclass
class Thresholds:
    auto: float = 0.90
    confirm: float = 0.55
    auto_margin: float = 0.20
    unknown_below: float = 0.35
    tie_margin: float = 0.05


_DIRECTION_QUESTIONS = {"baki_direction", "person_direction",
                        "item_direction", "amount_direction"}
_SLOT_QUESTIONS = {"amount", "purpose", "category_proposal"}


def classify_state(inp: StateInput,
                   thr: Thresholds = Thresholds()) -> StateResult:
    f = inp.flags
    # 1. unknown: nothing usable to interpret
    if "empty" in f or ("emoji" in f and not inp.amount_present
                        and inp.unknown_ratio >= 0.6):
        return StateResult("unknown", ["empty_or_emoji"], "manual_entry")
    if "unknown_high" in f and inp.confidence < thr.auto:
        return StateResult("unknown", ["unknown_high"], "manual_entry")
    if inp.confidence < thr.unknown_below and \
            inp.gate_decision != "auto_record":
        return StateResult("unknown", ["very_low_confidence"],
                           "manual_entry")
    # 2. ambiguous: opposite/competing readings -- confidence cannot fix
    if inp.gate_question in _DIRECTION_QUESTIONS:
        return StateResult("ambiguous", [inp.gate_question],
                           inp.gate_question)
    if "negation" in f:
        return StateResult("ambiguous", ["negation"], "did_it_happen")
    if "future" in f:
        return StateResult("ambiguous", ["future_or_planned"],
                           "did_it_happen")
    if "range" in f or "negative" in f:
        return StateResult("ambiguous", ["amount_range_or_negative"],
                           "amount")
    if "multi_amount" in f:
        return StateResult("ambiguous", ["multi_amount"],
                           "which_amount_or_split")
    if inp.lexicon_ambiguous:
        return StateResult("ambiguous", ["lexicon_ambiguous"], "category")
    if inp.margin is not None and inp.margin < thr.tie_margin and \
            inp.confidence < thr.auto:
        return StateResult("ambiguous", ["near_tie"], "choose_interpretation")
    # 3. partial: one reading, missing slot
    if inp.gate_question in _SLOT_QUESTIONS:
        return StateResult("partial", [inp.gate_question],
                           inp.gate_question)
    if inp.intent not in (None, "query", "balance_query",
                          "spending_query") and not inp.amount_present:
        return StateResult("partial", ["amount_missing"], "amount")
    # 4. clarify: confirm-card band
    if inp.gate_decision == "confirm" or inp.confidence < thr.auto or \
            (inp.margin is not None and inp.margin < thr.auto_margin):
        return StateResult("clarify", ["below_auto_threshold"])
    if inp.gate_decision == "ask":
        return StateResult("clarify", ["gate_ask"], inp.gate_question)
    # 5. understood
    return StateResult("understood", ["confident_and_unambiguous"])
