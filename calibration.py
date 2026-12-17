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
             TB-10 OOD guard: never reached with url/unknown_high flags
             or without transaction/domain evidence (see classify_state),
             however high the forced-choice confidence is.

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


# --- input validation (audit 2026-12-14) -----------------------------------
# Before this, NaN confidence classified as "understood" (every comparison
# is False), a typo'd gate_decision fell through to "understood", negative
# confidence wrapped into the last ECE bin via negative indexing, and
# mismatched conf/correct lengths were silently zip-truncated. Invalid
# inputs now raise ValueError instead of producing a confident answer.
def _check_prob(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) \
            and not hasattr(value, "__float__"):
        raise ValueError(f"{name} must be a number in [0, 1], got {value!r}")
    v = float(value)
    if not math.isfinite(v) or not 0.0 <= v <= 1.0:
        raise ValueError(f"{name} must be finite and in [0, 1], got {value!r}")
    return v


def _pairs(conf, correct, allow_empty=False):
    conf, correct = list(conf), list(correct)
    if len(conf) != len(correct):
        raise ValueError(f"conf/correct length mismatch: "
                         f"{len(conf)} != {len(correct)}")
    if not conf and not allow_empty:
        raise ValueError("conf/correct must be non-empty")
    out = []
    for c, y in zip(conf, correct):
        if y not in (0, 1):
            raise ValueError(f"correct must be 0/1, got {y!r}")
        out.append((_check_prob(c, "confidence"), int(y)))
    return out


def _check_bins(bins):
    if isinstance(bins, bool) or not isinstance(bins, int) or bins < 1:
        raise ValueError(f"bins must be a positive int, got {bins!r}")
    return bins


# --- calibration metrics (pure python, no numpy dependency) -----------------
def ece(conf, correct, bins=10, equal_mass=False):
    """Expected calibration error. conf/correct: parallel sequences."""
    _check_bins(bins)
    pairs = sorted(_pairs(conf, correct, allow_empty=True))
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
    _check_bins(bins)
    groups = [[] for _ in range(bins)]
    for c, y in _pairs(conf, correct, allow_empty=True):
        groups[min(bins - 1, int(c * bins))].append((c, y))
    return [(b / bins, (b + 1) / bins, len(g),
             sum(c for c, _ in g) / len(g) if g else None,
             sum(y for _, y in g) / len(g) if g else None)
            for b, g in enumerate(groups)]


def brier(conf, correct):
    pairs = _pairs(conf, correct)
    return sum((c - y) ** 2 for c, y in pairs) / len(pairs)


def nll(conf, correct, eps=1e-12):
    pairs = _pairs(conf, correct)
    return -sum(y * math.log(max(c, eps))
                + (1 - y) * math.log(max(1 - c, eps))
                for c, y in pairs) / len(pairs)


def precision_coverage(conf, correct, thresholds):
    """For each threshold: (thr, coverage, precision) on conf >= thr."""
    pairs = _pairs(conf, correct)
    out = []
    for thr in thresholds:
        _check_prob(thr, "threshold")
        sel = [y for c, y in pairs if c >= thr]
        out.append((thr, len(sel) / len(pairs),
                    sum(sel) / len(sel) if sel else None))
    return out


def coverage_at_precision(conf, correct, target):
    """Max coverage (by confidence ranking) with precision >= target.
    Ranking analysis only -- not a threshold that transfers by itself."""
    _check_prob(target, "target")
    order = sorted(_pairs(conf, correct, allow_empty=True), reverse=True)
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
    _check_prob(target, "target")
    pairs = _pairs(conf, correct, allow_empty=True)
    if grid is None:
        grid = [i / 200 for i in range(40, 201)]      # 0.20..1.00
    for thr in grid:
        _check_prob(thr, "threshold")
        sel = [y for c, y in pairs if c >= thr]
        if sel and sum(sel) / len(sel) >= target:
            return thr, len(sel) / len(pairs), sum(sel) / len(sel)
    return None, 0.0, None


def softmax_conf(joint_row, temperature):
    """Confidence of the best joint score under softmax(joint/T).
    joint_row: scores with -inf for incompatible pairs."""
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError(f"temperature must be finite and > 0, "
                         f"got {temperature!r}")
    joint_row = [float(v) for v in joint_row]
    if not joint_row or any(math.isnan(v) or v == math.inf
                             for v in joint_row) \
            or all(v == -math.inf for v in joint_row):
        raise ValueError("joint_row must contain at least one finite score "
                         "and no NaN/+inf")
    best = max(joint_row)
    denom = sum(math.exp((v - best) / temperature)
                for v in joint_row if v > -1e8)
    return 1.0 / denom


def fit_temperature(joint_rows, correct, grid=None):
    """Grid-fit T minimising NLL of the top-1 correctness. Fit on dev."""
    joint_rows, correct = list(joint_rows), list(correct)
    if len(joint_rows) != len(correct) or not joint_rows:
        raise ValueError("joint_rows/correct must be non-empty and equal "
                         f"length, got {len(joint_rows)}/{len(correct)}")
    for y in correct:
        if y not in (0, 1):
            raise ValueError(f"correct must be 0/1, got {y!r}")
    if grid is None:
        grid = [0.05, 0.08, 0.1, 0.12, 0.15, 0.18, 0.22, 0.26, 0.3, 0.35,
                0.4, 0.5, 0.65, 0.8, 1.0, 1.3, 1.7, 2.2]
    if not grid:
        raise ValueError("temperature grid must be non-empty")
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
    auto: float = 0.85  # refit 2026-12-17: prec>=98.8% clean/light/med/heavy, unsafe<=1.1%; 0.80 cliff prec~96.7%
    confirm: float = 0.55
    auto_margin: float = 0.20
    unknown_below: float = 0.35
    tie_margin: float = 0.05


_DIRECTION_QUESTIONS = {"baki_direction", "person_direction",
                        "item_direction", "amount_direction"}
_SLOT_QUESTIONS = {"amount", "purpose", "category_proposal"}


def classify_state(inp: StateInput,
                   thr: Thresholds = Thresholds()) -> StateResult:
    _check_prob(inp.confidence, "confidence")
    _check_prob(inp.unknown_ratio, "unknown_ratio")
    if inp.margin is not None and (not math.isfinite(inp.margin)
                                   or not -1.0 <= inp.margin <= 1.0):
        raise ValueError(f"margin must be finite and in [-1, 1], "
                         f"got {inp.margin!r}")
    if inp.gate_decision not in (None, "auto_record", "confirm", "ask"):
        raise ValueError(f"unknown gate_decision {inp.gate_decision!r}")
    if inp.flags is None or isinstance(inp.flags, str):
        raise ValueError("flags must be a set of flag strings")
    for name in ("auto", "confirm", "unknown_below"):
        _check_prob(getattr(thr, name), f"thresholds.{name}")
    if not thr.unknown_below <= thr.confirm <= thr.auto:
        raise ValueError("thresholds must satisfy unknown_below <= "
                         "confirm <= auto")
    if not 0.0 <= thr.tie_margin <= thr.auto_margin <= 1.0:
        raise ValueError("thresholds must satisfy 0 <= tie_margin <= "
                         "auto_margin <= 1")
    f = inp.flags
    # 1. unknown: nothing usable to interpret
    if "empty" in f or ("emoji" in f and not inp.amount_present
                        and inp.unknown_ratio >= 0.6):
        return StateResult("unknown", ["empty_or_emoji"], "manual_entry")
    if "url" in f:
        return StateResult("unknown", ["url"], "manual_entry")
    if "unknown_high" in f and not (inp.amount_present
                                    and "has_cue" in f):
        # OOD detector overrides confidence: a forced-choice classifier
        # is confident on greetings/questions too (measured conf 0.95-1.0)
        # With amount+cue it may be a real transaction with novel words:
        # not unknown, but the TB-10 guard below still bars "understood".
        return StateResult("unknown", ["unknown_high"], "manual_entry")
    if not inp.amount_present and "has_cue" not in f \
            and "account_cue" not in f and inp.unknown_ratio >= 0.30:
        return StateResult("unknown", ["no_amount_no_cue"], "manual_entry")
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
    # 5. TB-10 OOD guard: "understood" (auto-record) needs positive
    # transaction/domain evidence, not merely high confidence and no
    # bad flags. url already returned unknown above; unknown_high with
    # amount+cue (novel-word transaction) is demoted to a confirm card
    # instead of auto-recording. Domain evidence is deliberately wider
    # than has_cue/account_cue: those cue lists miss ~42% of real test
    # rows (item+amount forms like "bazar 500 taka", "fuchka 150",
    # transfers like "ma 5000"), so amount + majority-known vocabulary
    # counts, as does a low-unknown domain query ("monthly spending
    # total"). "what is the capital of France" (no amount/cue,
    # unknown_ratio 0.33) fails every branch. Callers must pass
    # flags/unknown_ratio from normalisation.analyse; bare defaults
    # with no amount/cue now fail closed instead of auto-recording.
    if "unknown_high" in f:
        return StateResult("clarify", ["unknown_high"])
    domain_cue = "has_cue" in f or "account_cue" in f or \
        (inp.amount_present and inp.unknown_ratio < 0.50) or \
        (inp.intent in ("query", "balance_query", "spending_query")
         and inp.unknown_ratio < 0.30)
    if not domain_cue:
        if inp.amount_present:
            return StateResult("clarify", ["no_domain_cue"])
        return StateResult("unknown", ["no_domain_cue"], "manual_entry")
    # 6. understood
    return StateResult("understood", ["confident_and_unambiguous"])
