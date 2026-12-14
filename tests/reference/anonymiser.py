"""Python mirror of kotlin-extras CommunityAnonymiser.kt (reference).

Community correction donation: opt-in + accepted community terms only,
exact payload preview before queueing, names/amounts/accounts/dates/IDs
stripped on-device, queue is a local stub — NO network is performed.
Payload carries no user/device id, no timestamp, no hash of the original
text (a hash of a short financial phrase is dictionary-attackable).
"""
from __future__ import annotations

import re
import unicodedata
import uuid
from dataclasses import dataclass, field

SCHEMA_VERSION = 1
TERMS_VERSION = "2026-12-14.1"

DISCLOSURE_EN = (
    "Help improve the community model (optional). If you accept the "
    "community terms, corrections you make may be queued as an anonymised "
    "pattern only: names, amounts, accounts, dates and IDs are removed on "
    "this device before anything is queued, and you can preview the exact "
    "payload. Nothing is sent by this build. You can withdraw and delete "
    "queued items at any time in Settings; patterns already used to train "
    "a shared model cannot be perfectly unlearned. Declining keeps manual "
    "entry and bring-your-own-key options fully available."
)
DISCLOSURE_BN = (
    "কমিউনিটি মডেল উন্নত করতে সাহায্য করুন (ঐচ্ছিক)। কমিউনিটি শর্ত মেনে নিলে "
    "আপনার সংশোধন শুধু নাম-পরিচয়হীন প্যাটার্ন হিসেবে সারিতে রাখা হতে পারে: "
    "নাম, পরিমাণ, অ্যাকাউন্ট, তারিখ ও আইডি এই ডিভাইসেই মুছে ফেলা হয়, এবং "
    "ঠিক কী যাবে তা আপনি আগেই দেখতে পারবেন। এই বিল্ড কিছুই পাঠায় না। "
    "Settings থেকে যেকোনো সময় প্রত্যাহার ও সারির আইটেম মুছে ফেলতে পারবেন; "
    "ইতিমধ্যে শেয়ার করা মডেল প্রশিক্ষণে ব্যবহৃত প্যাটার্ন পুরোপুরি ফেরত "
    "নেওয়া যায় না। না বললেও ম্যানুয়াল এন্ট্রি পুরোপুরি চালু থাকবে।"
)

_BN_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
_MONTHS = ("jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec|january|"
           "february|march|april|june|july|august|september|october|"
           "november|december|জানুয়ারি|ফেব্রুয়ারি|মার্চ|এপ্রিল|মে|জুন|"
           "জুলাই|আগস্ট|সেপ্টেম্বর|অক্টোবর|নভেম্বর|ডিসেম্বর")
_RAILS = (r"bkash|bikash|nagad|rocket|upay|bank|cash|বিকাশ|নগদ|রকেট|"
          r"ব্যাংক|ক্যাশ")
# Ordered: longest/most specific first so IDs are not eaten as amounts.
_SUBS: list[tuple[str, str, str]] = [  # (field, pattern, placeholder)
    ("email", r"[\w.+-]+@[\w-]+\.[\w.]+", "<ID>"),
    ("url", r"https?://\S+|www\.\S+", "<ID>"),
    ("date", r"\b\d{4}[-/]\d{1,2}[-/]\d{1,2}\b", "<DATE>"),
    ("date", r"\b\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4}\b", "<DATE>"),
    ("date", rf"\b\d{{1,2}}\s+(?:{_MONTHS})(?:\s+\d{{4}})?\b", "<DATE>"),
    ("date", rf"\b(?:{_MONTHS})\s+\d{{1,2}}(?:,?\s+\d{{4}})?\b", "<DATE>"),
    ("phone", r"(?:\+?880|0)1[3-9]\d{8}\b", "<ID>"),
    ("id", r"\b\d{10,17}\b", "<ID>"),               # NID / account no.
    ("id", r"\b[A-Za-z]{2,}\d{4,}\b", "<ID>"),       # txn / ref codes
    ("amount", r"[৳$]\s*\d[\d,]*(?:\.\d+)?", "<AMOUNT>"),
    ("amount", r"\b\d[\d,]*(?:\.\d+)?\s*(?:taka|tk|bdt|টাকা|টাকার)",
     "<AMOUNT>"),
    ("amount", r"\b\d[\d,]*(?:\.\d+)?\b", "<AMOUNT>"),  # any bare number
    ("amount", r"\b(?:one|two|three|four|five|six|seven|eight|nine|ten|"
     r"hundred|thousand|lakh|hajar|eksho|duisho|tinsho|charsho|pachsho|"
     r"পাঁচশো|একশো|দুইশো|হাজার|লাখ)(?:\s+(?:hundred|thousand|lakh|hajar|"
     r"শো|হাজার|লাখ))*\s*(?:taka|tk|টাকা)", "<AMOUNT>"),
    ("account", rf"\b(?:{_RAILS})(?:ে|তে|র|এর|কে)?(?=\W|$)", "<ACCOUNT>"),
]


@dataclass
class Correction:
    text: str
    mode: str                          # personal | store
    corrected_intent: str
    corrected_category_id: str         # canonical cat.*
    predicted_intent: str | None = None
    predicted_category_id: str | None = None
    person: str | None = None
    account: str | None = None
    known_names: list[str] = field(default_factory=list)


@dataclass
class Consent:
    donation_opt_in: bool = False
    community_terms_accepted: bool = False
    terms_version: str | None = None
    preview_acknowledged: bool = False
    adult_confirmed: bool = False      # donation disabled for children


def _strip_literal(text: str, value: str | None, placeholder: str) -> str:
    if not value:
        return text
    # Whole value plus each token, with optional Bangla possessive suffix.
    for part in [value, *value.split()]:
        if len(part) < 2:
            continue
        text = re.sub(r"(?<![\w@])" + re.escape(part) +
                      r"(?:ের|কে|রে|র|এর|ে|'s)?(?=$|[^\w@])",
                      placeholder, text, flags=re.IGNORECASE)
    return text


def anonymise(c: Correction) -> dict:
    """Return {'payload':..., 'stripped':[...]} or raise ValueError."""
    if not re.fullmatch(r"cat\.[a-z][a-z0-9_]*", c.corrected_category_id):
        raise ValueError("corrected category must be a canonical cat.* id")
    text = unicodedata.normalize("NFKC", c.text).translate(_BN_DIGITS)
    stripped: list[str] = []
    for value, ph, name in [(c.person, "<PERSON>", "person"),
                            (c.account, "<ACCOUNT>", "account")]:
        new = _strip_literal(text, value, ph)
        if new != text:
            stripped.append(name)
        text = new
    for name_value in c.known_names:
        new = _strip_literal(text, name_value, "<PERSON>")
        if new != text and "person" not in stripped:
            stripped.append("person")
        text = new
    for field_name, pattern, ph in _SUBS:
        text, n = re.subn(pattern, ph, text, flags=re.IGNORECASE)
        if n and field_name not in stripped:
            stripped.append(field_name)
    # Unknown capitalised words mid-sentence are treated as names.
    def _cap(m: re.Match) -> str:
        if "person" not in stripped:
            stripped.append("person")
        return "<PERSON>"
    text = re.sub(r"(?<=[a-z,;:]\s)[A-Z][a-z]{2,}\b", _cap, text)
    pattern = re.sub(r"\s+", " ", text).strip(" .,:;!?")
    # Fail closed: nothing digit-like or contact-like may survive.
    if re.search(r"\d|@|https?", pattern):
        raise ValueError("residual identifier in anonymised pattern")
    if len([t for t in pattern.split() if not t.startswith("<")]) < 1:
        raise ValueError("pattern has no reusable words after stripping")
    kind = ("both" if c.predicted_intent not in (None, c.corrected_intent)
            and c.predicted_category_id not in (None, c.corrected_category_id)
            else "intent" if c.predicted_intent not in (None, c.corrected_intent)
            else "category")
    payload = {
        "schema_version": SCHEMA_VERSION,
        "mode": c.mode,
        "pattern": pattern,
        "predicted_intent": c.predicted_intent,
        "predicted_category_id": c.predicted_category_id,
        "corrected_intent": c.corrected_intent,
        "corrected_category_id": c.corrected_category_id,
        "correction_kind": kind,
        "terms_version": TERMS_VERSION,
    }
    return {"payload": payload, "stripped": sorted(stripped)}


class CommunityQueue:
    """Local queue stub. flush() never touches the network."""

    def __init__(self, consent: Consent):
        self.consent = consent
        self._items: dict[str, dict] = {}

    def preview(self, c: Correction) -> dict:
        """Exact payload + disclosure, shown before any queueing."""
        result = anonymise(c)
        return {**result, "disclosure_en": DISCLOSURE_EN,
                "disclosure_bn": DISCLOSURE_BN, "network": "none_stub"}

    def enqueue(self, c: Correction) -> str:
        if not self.consent.donation_opt_in:
            raise PermissionError("donation opt-in is off")
        if not self.consent.community_terms_accepted or \
                self.consent.terms_version != TERMS_VERSION:
            raise PermissionError("current community terms not accepted")
        if not self.consent.preview_acknowledged:
            raise PermissionError("payload preview not acknowledged")
        if not self.consent.adult_confirmed:
            raise PermissionError("donation is adult-only")
        item_id = uuid.uuid4().hex          # local handle only, not in payload
        self._items[item_id] = anonymise(c)["payload"]
        return item_id

    def flush(self) -> dict:
        return {"sent": 0, "queued": len(self._items),
                "network": "none_stub"}    # stub: retains everything

    def delete(self, item_id: str) -> bool:
        return self._items.pop(item_id, None) is not None

    def withdraw_all(self) -> int:
        n = len(self._items)
        self._items.clear()
        self.consent.donation_opt_in = False
        self.consent.community_terms_accepted = False
        return n

    def __len__(self) -> int:
        return len(self._items)
