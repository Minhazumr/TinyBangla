"""Python mirror of kotlin-extras ConfidenceGate.kt (reference for tests).

Missing-information (ambiguity) checks run BEFORE confidence: a confident
guess on a form that lacks direction/purpose is still a guess (dev slice
A4 `baki 80 taka` scored ~0.97 for `due`, yet due-created vs due-repaid
are opposite ledger directions). Thresholds are defaults, not calibrated
claims; the app may tune them per mode after real calibration.
"""
from __future__ import annotations

import math
import re
import unicodedata
from dataclasses import dataclass, field

AUTO_THRESHOLD = 0.90       # >= : may auto-record (if unambiguous)
CONFIRM_THRESHOLD = 0.55    # >= : show confirmation card; below: ask/manual
AUTO_MARGIN = 0.20          # top1-top2 margin also required to auto-record

_BN_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
_CURRENCY = {"taka", "tk", "bdt", "টাকা", "টাকার", "৳", "rs", "rupees"}
# Direction/purpose cues: presence means the form is not "bare".
_CUES = {
    # buy / spend
    "bought", "buy", "spent", "spend", "paid", "pay", "kinlam", "kinlen",
    "kina", "kena", "khoroch", "khorochholo", "laglo", "কিনলাম", "কেনা",
    "খরচ", "লাগলো", "দিলাম", "দিলেন",
    # sell / income
    "sold", "sell", "bikri", "bikroy", "received", "receive", "pelam",
    "pelo", "elo", "income", "salary", "beton", "বিক্রি", "পেলাম", "এলো",
    "বেতন",
    # transfer
    "sent", "send", "pathalam", "pathao", "pathiye", "gave", "give",
    "transfer", "পাঠালাম", "পাঠাও", "পাঠিয়ে",
    # due direction
    "joma", "porishodh", "cleared", "repaid", "settled", "dilo",
    "জমা", "পরিশোধ", "দিলো", "শোধ",
    # query
    "balance", "koto", "কত", "ব্যালেন্স",
    # misc verbs that carry purpose
    "ferot", "return", "returned", "stock", "shesh", "শেষ", "ফেরত",
}
_BAKI = {"baki", "বাকি", "বাকী", "due", "credit", "udhar", "ধার", "উধার"}
_BAKI_DIRECTION = {
    "joma", "porishodh", "cleared", "repaid", "settled", "dilo", "dilam",
    "paid", "received", "pelam", "জমা", "পরিশোধ", "দিলো", "দিলাম", "শোধ",
    "নিলো", "nilo", "nilam", "নিলাম", "rekhe", "রেখে",
}
_KIN = {
    "baba", "abbu", "ammu", "ma", "mom", "mother", "father", "vai",
    "bhai", "bon", "sister", "brother", "wife", "husband", "বাবা",
    "আব্বু", "আম্মু", "মা", "ভাই", "বোন",
}
_ACCOUNTS = {"bkash", "nagad", "rocket", "bank", "cash", "বিকাশ", "নগদ",
             "রকেট", "ব্যাংক", "ক্যাশ"}
_QUERY_INTENTS = {"query", "balance_query", "spending_query"}


def _tokens(text: str) -> list[str]:
    text = unicodedata.normalize("NFKC", text).translate(_BN_DIGITS)
    text = "".join(c if unicodedata.category(c)[0] in "LMN" else " "
                   for c in text.casefold())
    return text.split()


def _content_tokens(text: str) -> list[str]:
    """Tokens minus amounts/currency: what the bare-form check inspects."""
    return [t for t in _tokens(text)
            if t not in _CURRENCY and not re.fullmatch(r"[0-9][0-9,]*", t)]


@dataclass
class GateInput:
    text: str
    mode: str = "personal"               # personal | store
    intent: str | None = None
    category_id: str | None = None       # canonical cat.* or None
    confidence: float = 0.0
    margin: float | None = None          # top1 - top2, if known
    amount_present: bool = False
    person: str | None = None
    item: str | None = None


@dataclass
class GateResult:
    decision: str                        # auto_record | confirm | ask
    reasons: list[str] = field(default_factory=list)
    question_key: str | None = None      # e.g. baki_direction
    options: list[str] = field(default_factory=list)


def evaluate(inp: GateInput) -> GateResult:
    toks = _content_tokens(inp.text)
    tokset = set(toks)
    has_cue = bool(tokset & _CUES)
    bare = inp.amount_present and not has_cue and len(toks) <= 3

    # 1. Ambiguity / missing information — overrides any confidence.
    if tokset & _BAKI and not (tokset & _BAKI_DIRECTION):
        return GateResult("ask", ["baki_no_direction"], "baki_direction",
                          ["due_created", "due_repaid"])
    if bare and not toks:
        return GateResult("ask", ["amount_only"], "amount_direction",
                          ["expense", "income", "transfer"])
    if bare and tokset <= _ACCOUNTS:
        return GateResult("ask", ["account_amount_only"], "amount_direction",
                          ["balance_query", "money_in", "money_out"])
    person_bare = bare and (inp.person is not None or bool(tokset & _KIN)
                            or (len(toks) == 1 and inp.item is None
                                and inp.category_id is None))
    if person_bare:
        return GateResult("ask", ["bare_person_amount"], "person_direction",
                          ["sent_to", "received_from", "paid_for"])
    if bare and (inp.item is not None or inp.category_id is not None or toks):
        opts = (["sold", "bought", "returned", "stock_out"]
                if inp.mode == "store" else ["bought", "sold_or_received"])
        return GateResult("ask", ["bare_item_amount"], "item_direction", opts)
    if inp.amount_present and tokset and tokset <= {"paid", "pay", "dilam",
                                                    "দিলাম"}:
        return GateResult("ask", ["purpose_missing"], "purpose", [])
    if inp.intent not in _QUERY_INTENTS and not inp.amount_present \
            and inp.intent is not None:
        return GateResult("ask", ["amount_missing"], "amount", [])
    if inp.category_id is not None and not re.fullmatch(
            r"cat\.[a-z][a-z0-9_]*", inp.category_id):
        return GateResult("ask", ["non_canonical_category"],
                          "category_proposal", [])

    # 2. Confidence / margin thresholds (fail closed on bad values).
    conf = inp.confidence
    if conf is None or math.isnan(conf) or not 0.0 <= conf <= 1.0:
        return GateResult("ask", ["invalid_confidence"], "manual_entry", [])
    if conf < CONFIRM_THRESHOLD:
        return GateResult("ask", ["low_confidence"], "manual_entry", [])
    if conf < AUTO_THRESHOLD:
        return GateResult("confirm", ["below_auto_threshold"])
    if inp.margin is not None and inp.margin < AUTO_MARGIN:
        return GateResult("confirm", ["low_margin"])
    return GateResult("auto_record", ["confident_and_unambiguous"])
