"""Number-word tables and numeric helpers (see docs/EXTRACTION.md)."""
import re
from decimal import Decimal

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
# attached hundreds: duisho=200 ... pachsho=500, eksho=100
for _w, _v in [("eksho", 100), ("duisho", 200), ("tinsho", 300),
               ("charsho", 400), ("pachsho", 500), ("panchsho", 500), ("choy sho", 600)]:
    ONES[_w] = _v
MULT = {"hundred": 100, "sho": 100, "shoto": 100, "শত": 100, "শো": 100,
        "thousand": 1000, "hajar": 1000, "hazar": 1000, "হাজার": 1000,
        "lakh": 100000, "lac": 100000, "লাখ": 100000, "লক্ষ": 100000,
        "crore": 10000000, "koti": 10000000, "কোটি": 10000000,
        "million": 1000000}
FRACTIONS = {"der": Decimal("1.5"), "দেড়": Decimal("1.5"),
             "arai": Decimal("2.5"), "আড়াই": Decimal("2.5"),
             "ordhek": Decimal("0.5"), "অর্ধেক": Decimal("0.5"),
             "half": Decimal("0.5")}
NUM_WORDS = set(ONES) | set(TENS) | set(MULT) | set(FRACTIONS) | {"sare", "সাড়ে"}
CURRENCY = {"taka", "tk", "takay", "takar", "bdt", "টাকা", "টাকায়", "টাকার", "৳"}
UNITS = {"ta": "piece", "ti": "piece", "টা": "piece", "টি": "piece",
         "pcs": "piece", "pc": "piece", "piece": "piece", "pieces": "piece",
         "kg": "kg", "kilo": "kg", "কেজি": "kg", "gram": "g", "gm": "g",
         "গ্রাম": "g", "litre": "litre", "liter": "litre", "লিটার": "litre",
         "ml": "ml", "dozen": "dozen", "ডজন": "dozen", "packet": "packet",
         "প্যাকেট": "packet", "bottle": "bottle", "box": "box", "set": "set",
         "jora": "pair", "জোড়া": "pair", "hali": "hali", "হালি": "hali"}
# quantity conversion to a base unit where the factor is exact
UNIT_FACTOR = {"dozen": (12, "piece"), "pair": (2, "piece"), "hali": (4, "piece")}

TOKEN_RE = re.compile(r"\d(?:[\d,]*\d)?(?:\.\d+)?|[^\s,.;:!?()\[\]{}'\"/]+")
NUM_RE = re.compile(r"(?<![\w০-৯])(?P<sign>[-−])?(?:(?P<cur>৳)\s*)?"
                    r"(?P<num>\d(?:[\d,]*\d)?(?:\.\d+)?)"
                    r"(?P<suffix>[a-zA-Z\u0980-\u09FF%]+)?")


def _num_value(raw):
    """'1,00,000' / '100,000' / '450.50' -> Decimal; None if malformed."""
    if raw.count(".") > 1:
        return None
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


def _tokens(text):
    return [(m.group(0), m.start(), m.end()) for m in TOKEN_RE.finditer(text)]


