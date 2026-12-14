"""Context head: correction/addition/negation against app-supplied state.

The app owns the state (the current draft entry); this module only
proposes operations and a proposed next state. It never mutates the
input, never invents a slot the state does not have, and abstains
(unresolved/ambiguous, proposed_state None) when the target is unclear.

State contract: {"amount": 500, "quantity": 3, "unit": "kg",
"item": "chal", "date": "2026-12-15"} or the same under "slots".
Bare-number convention: a bare corrected number targets "amount" when
present, else "quantity" when that is the only numeric slot.
"""
import re

from .intent import normalise
from .temporal import extract_temporal

_NUM = re.compile(
    r"(\d+(?:\.\d+)?)\s*(kg|kilo|কেজি|gram|গ্রাম|g|taka|tk|টাকা|"
    r"litre|liter|লিটার|l|piece|pcs|টি)?(?!\w)")
_UNIT = {"kg": "kg", "kilo": "kg", "কেজি": "kg", "g": "g", "gram": "g",
         "গ্রাম": "g", "litre": "l", "liter": "l", "লিটার": "l", "l": "l",
         "piece": "piece", "pcs": "piece", "টি": "piece",
         "taka": "BDT", "tk": "BDT", "টাকা": "BDT"}
_SLOT_WORDS = {"amount": ("dam", "price", "amount", "দাম"),
               "quantity": ("poriman", "quantity", "ojon", "পরিমাণ", "ওজন"),
               "date": ("tarikh", "date", "তারিখ")}
_CORRECTION = re.compile(
    r"(?<!\w)(actually|bhul|vul|wrong|আসলে|ভুল|bodle|বদলে|"
    r"change kore|thik kore|ঠিক করে)(?!\w)")
_ADD = re.compile(r"(?<!\w)(aro|আরও|ar|and|আর|ebong|এবং)(?!\w)")
_NEGATE = re.compile(
    r"(?<!\w)(eta na|ota na|seta na|এটা না|ওটা না|lagbe na|chai na|"
    r"লাগবে না|চাই না|bad dao|বাদ দাও|cancel|batil|বাতিল)(?!\w)")
_STOP = {"na", "hobe", "koro", "dao", "din", "the", "a", "ta", "টা"}


def _slots(state):
    if not isinstance(state, dict):
        return {}
    inner = state.get("slots")
    return dict(inner) if isinstance(inner, dict) else dict(state)


def _numbers(low):
    out = []
    for m in _NUM.finditer(low):
        value = float(m.group(1))
        value = int(value) if value == int(value) else value
        out.append({"value": value, "unit": _UNIT.get(m.group(2)),
                    "surface": m.group(0), "span": m.span()})
    return out


def _slot_for(num, low, slots):
    for slot, words in _SLOT_WORDS.items():
        if slot in slots and any(
                re.search(r"(?<!\w)" + re.escape(w) + r"(?!\w)", low)
                for w in words):
            return slot
    if num["unit"] in ("kg", "g", "l", "piece"):
        return "quantity"
    if num["unit"] == "BDT":
        return "amount"
    if "amount" in slots:
        return "amount"
    if "quantity" in slots:
        return "quantity"
    return None


def _result(status, operations, proposed, reason=None, needs=None):
    return {"status": status, "operations": operations,
            "proposed_state": proposed, "reason": reason,
            "needs_confirmation": needs or []}


def resolve_context(text, state=None, reference_date=None):
    """Resolve a follow-up utterance against state. See module docstring."""
    low = normalise(text or "")
    slots = _slots(state)
    nums = _numbers(low)
    has_correction = bool(_CORRECTION.search(low))
    has_negate = bool(_NEGATE.search(low))
    has_add = bool(_ADD.search(low))

    # Date replacement: correction cue + one resolved temporal date.
    dates = [d for d in extract_temporal(text, reference_date)
             if d["kind"] in ("date", "deadline") and d["iso"]]
    if has_correction and len(dates) == 1 and not nums:
        if "date" not in slots:
            return _unresolved("replace", "date", dates[0]["iso"],
                               "missing_state" if not slots
                               else "slot_not_in_state")
        proposed = dict(slots, date=dates[0]["iso"])
        return _result("resolved", [_op("replace", "date",
                                        slots.get("date"),
                                        dates[0]["iso"])], proposed)

    # Item replacement: "<old> na <new>" where old is the state item.
    item = slots.get("item")
    if item and not nums:
        m = re.search(r"(?<!\w)" + re.escape(str(item).lower()) +
                      r"\s+(?:na|না)\s+(\w+)", low)
        if m and m.group(1) not in _STOP:
            proposed = dict(slots, item=m.group(1))
            return _result("resolved",
                           [_op("replace", "item", item, m.group(1))],
                           proposed)

    if not nums:
        if has_negate:
            if not slots:
                return _unresolved("remove", "entry", None, "missing_state")
            return _result("resolved", [_op("remove", "entry", slots, None)],
                           {})
        return _result("none", [], None)

    # "<old> na <new>": explicit replacement pair.
    if len(nums) == 2 and re.search(
            r"\d\s*(?:kg|kilo|কেজি|gram|গ্রাম|g|taka|tk|টাকা|litre|"
            r"liter|লিটার|l|piece|pcs|টি)?\s*(?:na|না)\s*,?\s*\d", low):
        old, new = nums
        slot = _slot_for(new, low, slots)
        if slot is None or slot not in slots:
            return _unresolved("replace", slot, new["value"],
                               "missing_state" if not slots
                               else "slot_not_in_state")
        if slots[slot] != old["value"]:
            return _result("ambiguous",
                           [_op("replace", slot, slots[slot], new["value"])],
                           None, "old_value_mismatch",
                           ["old_value_mismatch"])
        proposed = dict(slots)
        proposed[slot] = new["value"]
        return _result("resolved",
                       [_op("replace", slot, old["value"], new["value"])],
                       proposed)

    if len(nums) > 1:
        return _result("ambiguous", [], None, "multiple_numbers",
                       ["multiple_numbers"])

    num = nums[0]
    slot = _slot_for(num, low, slots)
    negated_number = bool(re.search(
        re.escape(num["surface"].strip()) + r"\s*(?:na|না)(?!\w)", low))

    # Negated number with no replacement: negation, replacement still missing.
    if negated_number and not has_correction:
        if slot is None or slot not in slots:
            return _unresolved("negate", slot, None, "missing_state"
                               if not slots else "slot_not_in_state")
        return _result("unresolved",
                       [_op("negate", slot, slots[slot], None)], None,
                       "replacement_missing", ["replacement_missing"])

    # Addition: conjunction/aro + number.
    if has_add and not has_correction and not negated_number:
        return _add(low, num, slot, slots)

    # Single-number replacement needs a correction cue, a slot word, or
    # an imperative ("450 koro"); a bare number alone is not a correction.
    imperative = bool(re.search(r"(?<!\w)(koro|korun|করো|করুন|hobe|হবে)"
                                r"(?!\w)", low))
    slot_word = any(re.search(r"(?<!\w)" + re.escape(w) + r"(?!\w)", low)
                    for words in _SLOT_WORDS.values() for w in words)
    if has_correction or imperative or slot_word or \
            re.search(r"(?<!\w)(na|না)\s*,?\s*\d", low):
        if slot is None or slot not in slots:
            return _unresolved("replace", slot, num["value"],
                               "missing_state" if not slots
                               else "slot_not_in_state")
        proposed = dict(slots)
        proposed[slot] = num["value"]
        if num["unit"] and num["unit"] != "BDT":
            proposed["unit"] = num["unit"]
        return _result("resolved",
                       [_op("replace", slot, slots[slot], num["value"],
                            unit=num["unit"])], proposed)

    return _result("none", [], None)


def _add(low, num, slot, slots):
    if slot is None or slot not in slots:
        return _unresolved("add", slot, num["value"],
                           "missing_state" if not slots
                           else "slot_not_in_state")
    # A different named item after the quantity is a new line, not a
    # merge into the current quantity.
    tail = low[num["span"][1]:].strip(" ,.!।")
    tail_word = tail.split()[0] if tail.split() else None
    if tail_word and tail_word not in _STOP and slots.get("item") and \
            tail_word != str(slots["item"]).lower():
        return _result("resolved",
                       [_op("add_item", "item", None, tail_word,
                            quantity=num["value"], unit=num["unit"])],
                       None, None, ["new_line_or_merge"])
    state_unit = slots.get("unit")
    delta, unit = num["value"], num["unit"]
    if unit and state_unit and unit != state_unit:
        if {unit, state_unit} == {"kg", "g"}:
            delta = delta / 1000 if unit == "g" else delta * 1000
            unit = state_unit
        else:
            return _result("ambiguous",
                           [_op("add", slot, slots[slot], None,
                                delta=num["value"], unit=num["unit"])],
                           None, "unit_mismatch", ["unit_mismatch"])
    proposed = dict(slots)
    proposed[slot] = slots[slot] + delta
    if isinstance(proposed[slot], float) and \
            proposed[slot] == int(proposed[slot]):
        proposed[slot] = int(proposed[slot])
    return _result("resolved",
                   [_op("add", slot, slots[slot], proposed[slot],
                        delta=delta, unit=unit or state_unit)], proposed)


def _op(op, slot, old, new, **extra):
    out = {"op": op, "slot": slot, "old": old, "new": new}
    out.update(extra)
    return out


def _unresolved(op, slot, new, reason):
    return _result("unresolved", [_op(op, slot, None, new)], None,
                   reason, [reason])
