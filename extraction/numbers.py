"""Number-word tables and numeric helpers (see docs/EXTRACTION.md)."""
import re
import unicodedata
from decimal import Decimal


def _nfc(text):
    """NFC-canonicalise input (TB-08).

    The tables below are in NFC form: Bangla ড়/ঢ়/য় are stored
    decomposed (ড + ়) because U+09DC/U+09DD/U+09DF are composition
    exclusions, so NFC maps a precomposed দেড় (U+09DC) onto the table
    spelling, and a decomposed শ + ে + া onto শো. Canonicalising at
    the extraction boundary keeps every span/surface consistent with
    the normalised text extract() returns.
    """
    return unicodedata.normalize("NFC", text)

BN_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")

# ---------------------------------------------------------------- numbers
ONES = {}
for _words, _vals in [
    ("zero one two three four five six seven eight nine ten eleven twelve "
     "thirteen fourteen fifteen sixteen seventeen eighteen nineteen",
     range(20)),
    ("shunno ek dui tin char pach choy sat att noy dosh egaro "
     "baro tero chouddo ponero sholo shotero atharo unish", range(20)),
    ("শূন্য এক দুই তিন চার পাঁচ ছয় সাত আট নয় দশ এগারো বারো তেরো চৌদ্দ "
     "পনেরো ষোল সতেরো আঠারো উনিশ", range(20)),
]:
    ONES.update(zip(_words.split(), _vals))
TENS = {}
for _words, _vals in [
    ("twenty thirty forty fifty sixty seventy eighty ninety",
     range(20, 100, 10)),
    ("bish trish challish ponchash shat shottor ashi nobboi",
     range(20, 100, 10)),
    ("বিশ ত্রিশ চল্লিশ পঞ্চাশ ষাট সত্তর আশি নব্বই", range(20, 100, 10)),
]:
    TENS.update(zip(_words.split(), _vals))
ONES.update({"panch": 5, "dash": 10})  # spelling variants
# Attached compounds: eksho=100, duihajar=2000, পাঁচশো=500, দুইহাজার=2000.
# (Previously only eksho..pachsho existed, so duihajar/পাঁচশো extracted
# no amount at all -- audit 2026-12-14, tests/test_extraction_v2.py.)
for _stem, _unit in [("ek", 1), ("dui", 2), ("tin", 3), ("char", 4),
                     ("pach", 5), ("panch", 5), ("choy", 6), ("chhoy", 6),
                     ("sat", 7), ("shat", 7), ("att", 8), ("aat", 8),
                     ("noy", 9), ("dosh", 10),
                     ("এক", 1), ("দুই", 2), ("তিন", 3), ("চার", 4),
                     ("পাঁচ", 5), ("ছয়", 6), ("সাত", 7), ("আট", 8),
                     ("নয়", 9), ("দশ", 10)]:
    for _mult_word, _mult in (("sho", 100), ("hajar", 1000),
                              ("lakh", 100000), ("শো", 100), ("শ", 100),
                              ("হাজার", 1000), ("লাখ", 100000)):
        # only same-script compounds are real spellings
        if _stem.isascii() == _mult_word.isascii():
            ONES[_stem + _mult_word] = _unit * _mult
MULT = {"hundred": 100, "sho": 100, "shoto": 100, "শত": 100, "শো": 100,
        "শ": 100,  # colloquial hundred: আড়াই শ / তিন শ (TB-08)
        "thousand": 1000, "hajar": 1000, "hazar": 1000, "হাজার": 1000,
        "lakh": 100000, "lac": 100000, "লাখ": 100000, "লক্ষ": 100000,
        "crore": 10000000, "koti": 10000000, "কোটি": 10000000,
        "million": 1000000}
FRACTIONS = {"der": Decimal("1.5"), "দেড়": Decimal("1.5"),
             "arai": Decimal("2.5"), "আড়াই": Decimal("2.5"),
             "ordhek": Decimal("0.5"), "অর্ধেক": Decimal("0.5"),
             "half": Decimal("0.5")}
# Attached fractional compounds (TB-08): আড়াইশো/আড়াইশ=250, দেড়শো=150,
# আড়াইহাজার=2500, araisho=250, dersho=150. Halves keep values integral.
for _stem, _halves in (("der", 3), ("arai", 5), ("দেড়", 3), ("আড়াই", 5)):
    for _mult_word, _mult in (("sho", 100), ("hajar", 1000),
                              ("lakh", 100000), ("শো", 100), ("শ", 100),
                              ("হাজার", 1000), ("লাখ", 100000)):
        if _stem.isascii() == _mult_word.isascii():
            ONES[_stem + _mult_word] = _halves * _mult // 2
# sare/সাড়ে = +1/2 of the following unit, paune/পৌনে = -1/4 of it.
FRACTIONAL_PREFIX = {"sare": Decimal("0.5"), "সাড়ে": Decimal("0.5"),
                     "paune": Decimal("-0.25"), "পৌনে": Decimal("-0.25")}
NUM_WORDS = set(ONES) | set(TENS) | set(MULT) | set(FRACTIONS) | \
    set(FRACTIONAL_PREFIX)
CURRENCY = {"taka", "tk", "takay", "takar", "bdt", "টাকা", "টাকায়", "টাকার", "৳",
            "poisha", "পয়সা"}  # poisha anchors word numbers; value /100
UNITS = {"ta": "piece", "ti": "piece", "টা": "piece", "টি": "piece",
         "pcs": "piece", "pc": "piece", "piece": "piece", "pieces": "piece",
         "kg": "kg", "kilo": "kg", "কেজি": "kg", "gram": "g", "gm": "g",
         "গ্রাম": "g", "litre": "litre", "liter": "litre", "লিটার": "litre",
         "ml": "ml", "dozen": "dozen", "ডজন": "dozen", "packet": "packet",
         "প্যাকেট": "packet", "bottle": "bottle", "box": "box", "set": "set",
         "jora": "pair", "জোড়া": "pair", "hali": "hali", "হালি": "hali"}
# quantity conversion to a base unit where the factor is exact
UNIT_FACTOR = {"dozen": (12, "piece"), "pair": (2, "piece"), "hali": (4, "piece")}

TOKEN_RE = re.compile(r"\d(?:[\d,]*\d)?(?:\.\d+)?|\.\d+|[^\s,.;:!?()\[\]{}'\"/]+")
# Leading-decimal alternative: ".5 kg" is 0.5, not 5 (audit 2026-12-14).
NUM_RE = re.compile(r"(?<![\w০-৯.])(?P<sign>[-−])?(?:(?P<cur>৳)\s*)?"
                    r"(?P<num>\d(?:[\d,]*\d)?(?:\.\d+)?|\.\d+)"
                    r"(?P<suffix>[a-zA-Z\u0980-\u09FF%]+)?")


def _num_value(raw):
    """'1,00,000' / '100,000' / '450.50' -> Decimal; None if malformed."""
    if raw.count(".") > 1:
        return None
    if sum(ch.isdigit() for ch in raw) > 18:
        return None  # identifier-length digit run, never a money magnitude;
        # also keeps int()/JSON conversion far from Python's digit limit
    intpart = raw.split(".")[0]
    if "," in intpart:
        groups = intpart.split(",")
        western = all(len(g) == 3 for g in groups[1:]) and 1 <= len(groups[0]) <= 3
        indian = (len(groups[-1]) == 3 and all(len(g) == 2 for g in groups[1:-1])
                  and 1 <= len(groups[0]) <= 2)
        if not (western or indian):
            return None
    try:
        return Decimal(raw.replace(",", ""))
    except Exception:
        return None


def _out(d):
    """Decimal -> int when integral else float (JSON-friendly)."""
    return int(d) if d == d.to_integral_value() else float(d)


def _fractional_prefix_delta(word, value):
    """Delta for sare/paune before a digit number, or None if ambiguous.

    The half/quarter is of the following unit, exactly as in the word
    forms (সাড়ে পাঁচশো=550, sare tin hajar=3500). A digit number only
    names its unit unambiguously when it is 1-9 of a grouping unit
    (1/শো/হাজার/লাখ/কোটি): সাড়ে ৫০০=550, sare 5 (hajar)=5.5 (hajar),
    paune 500=475. Tens and multi-significant-digit numbers do not
    (সাড়ে ৫০ could be 50.5 or 55; সাড়ে ১০০০০ is সাড়ে দশ হাজার=10500,
    not half of 10000), so they return None and the caller flags the
    candidate ambiguous instead of silently keeping the digit value.
    """
    if value <= 0 or value != value.to_integral_value():
        return None
    n = int(value)
    for unit in (10000000, 100000, 1000, 100, 1):
        quotient, remainder = divmod(n, unit)
        if remainder == 0 and 1 <= quotient <= 9:
            return FRACTIONAL_PREFIX[word] * unit
    return None


def _tokens(text):
    return [(m.group(0), m.start(), m.end()) for m in TOKEN_RE.finditer(text)]


