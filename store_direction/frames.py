#!/usr/bin/env python3
"""Store-mode construction frames (2026-12-17 18:00 loop).

General vocabulary/classes only. There is no shipped store frame
path: Kotlin TinyModel.predict is the raw store_v3 head, and
StoreModel.predict here was eval-side. This module is the Python
reference frame layer; StoreModel.predict(use_frames=True) wires it
in. Kotlin mirroring + size-manifest accounting are still pending,
so device parity must not be claimed for these frames yet.

Order: return > store_expense (rent/staff/utility/transport/other)
> payment_received > due > stock_out > purchase > sell, then a
product-category correction for product intents only. Future
payment promises are due, never payment_received; a partial
payment with a remainder still owed is payment_received.
"""
import re
import unicodedata

_BN_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
_PRODUCT_INTENTS = frozenset({"sell", "purchase", "stock_out", "return"})

# Product vocabulary -> store category. Earliest unambiguous cue in
# the text wins, so a mixed basket follows its first named item.
_PRODUCTS = {
    "medicine": "napa paracetamol tablet oshudh osudh antacid gastric "
                "syrup vitamin bandage capsule inhaler নাপা ট্যাবলেট "
                "ওষুধ এন্টাসিড গ্যাস্ট্রিক সিরাপ ভিটামিন ব্যান্ডেজ "
                "প্যারাসিটামল ক্যাপসুল".split(),
    "cosmetics": "lipstick cream shade shampoo soap saban perfume "
                 "fairness লিপস্টিক ক্রিম শেড শ্যাম্পু সাবান পারফিউম "
                 "ফেয়ারনেস".split(),
    "stationery": "khata kolom pen notebook paper geometry stationery "
                  "খাতা কলম কাগজ জ্যামিতি নোটবুক".split(),
    "clothing": "panjabi jeans shirt juta saree pant tshirt size "
                "পাঞ্জাবি জুতা শাড়ি শার্ট প্যান্ট সাইজ জিন্স".split(),
    "electronics": "battery charger earphone bulb fan ব্যাটারি "
                   "চার্জার ইয়ারফোন বাল্ব ফ্যান".split(),
    "hardware": "screw perek kabja haturi pipe cement paint switch "
                "পেরেক কবজা হাতুড়ি পাইপ সিমেন্ট রঙ সুইচ".split(),
    "grocery_goods": "chal biscuit chini ata dal dim lobon moshla "
                     "চাল বিস্কুট চিনি আটা ডাল ডিম লবণ মসলা".split(),
    "general_goods": "khelna chata chair bucket balti towel খেলনা "
                     "ছাতা চেয়ার বালতি তোয়ালে".split(),
}
_PRODUCT_PHRASES = (
    ("face wash", "cosmetics"), ("ফেস ওয়াশ", "cosmetics"),
    ("geometry box", "stationery"), ("জ্যামিতি বক্স", "stationery"),
    ("printer ink", "stationery"), ("usb cable", "electronics"),
    ("power bank", "electronics"), ("switch board", "hardware"),
    ("সুইচ বোর্ড", "hardware"), ("gas chula", "general_goods"),
    ("গ্যাসের চুলা", "general_goods"), ("moshar coil", "general_goods"),
    ("মশার কয়েল", "general_goods"), ("soybean tel", "grocery_goods"),
    ("সয়াবিন তেল", "grocery_goods"), ("tarer coil", "hardware"),
    ("তারের কয়েল", "hardware"),
)


def _normalize(text):
    s = unicodedata.normalize("NFC", text).lower().translate(_BN_DIGITS)
    s = s.replace("'", "").replace("’", "")
    s = re.sub(r"[-_/.,!?;:()\[\]{}|=]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    if s.startswith("mode store "):
        s = s[len("mode store "):]
    return s


def _has(s, toks, *phrases):
    pad = " " + s + " "
    return any((" " + p + " ") in pad or p in toks for p in phrases)


def _stem(toks, *stems):
    return any(t.startswith(st) for t in toks for st in stems)


def product_category(s, toks):
    """Earliest product cue category, or None."""
    best = None  # (position, -length, category)
    words = s.split()
    for phrase, cat in _PRODUCT_PHRASES:
        idx = (" " + s + " ").find(" " + phrase + " ")
        if idx >= 0:
            key = (idx, -len(phrase), cat)
            if best is None or key < best:
                best = key
    suffixes = {"er", "r", "te", "e", "ta", "gulo", "s", "es",
                "ের", "র", "তে", "য়", "টা", "গুলো", "গুলা", "ির",
                "ার", "ে", "খানা"}
    ledger = toks & {"note", "নোট", "lekha", "লেখা", "bondho", "বন্ধ"}
    for cat, vocab in _PRODUCTS.items():
        for w in vocab:
            if ledger and w in ("khata", "খাতা"):
                continue  # ledger book, not stationery goods
            for i, tok in enumerate(words):
                if tok == w or (len(w) >= 3 and tok.startswith(w) and
                                tok[len(w):] in suffixes):
                    pos = len(" ".join(words[:i])) + (1 if i else 0)
                    key = (pos, -len(w), cat)
                    if best is None or key < best:
                        best = key
                    break
    return best[2] if best else None


def store_frame_prediction(text, model_intent, model_category):
    """Return (intent, category, src) or None if no frame fires."""
    s = _normalize(text)
    toks = set(s.split())
    if not toks:
        return None
    prod = product_category(s, toks)

    def done(intent, cat, src):
        if intent in _PRODUCT_INTENTS and prod:
            cat = prod
        return intent, cat, src

    future_pay = _has(s, toks, "kal dibe", "pore dibe", "will pay",
                      "dibe bolse", "pore metabe", "কাল দিবে",
                      "পরে দিবে", "পরে মেটাবে", "দেওয়ার কথা")
    # return: goods come/go back, defect or expiry mentioned or not
    if (toks & {"ferot", "returned", "return", "ফেরত"} or
            _has(s, toks, "fire elo", "fire eseche", "ফিরে এলো",
                 "ফিরে এসেছে", "sent back", "back to supplier",
                 "firiye nilo", "ফিরিয়ে নিল", "reversed")) and \
            not _has(s, toks, "ferot dite hobe na"):
        return done("return", model_category
                    if model_category in _PRODUCTS else "general_goods",
                    "frame_return")
    # store expense: rent / staff / utility / transport / shop other
    if _has(s, toks, "dokan bhara", "dokane bhara", "shop rent",
            "দোকান ভাড়া", "দোকানের ভাড়া") or (
            toks & {"bhara", "ভাড়া"} and toks & {
                "shodh", "dilam", "শোধ", "দিলাম"} and
            _has(s, toks, "dokan", "দোকান", "masher", "মাসের",
                 "ordhek", "অর্ধেক")):
        return "store_expense", "shop_rent", "frame_shop_rent"
    if toks & {"helper", "pahardar", "kormochari", "staff"} or \
            _stem(toks, "পাহারাদার", "কর্মচারী") or _has(
                s, toks, "delivery chele", "delivery boy",
                "ডেলিভারি ছেলে") or \
            ("ডেলিভারি" in toks and _stem(toks, "ছেলে")) or \
            ("delivery" in toks and _stem(toks, "chele")):
        if toks & {"beton", "mojuri", "advance", "dilam", "taka",
                   "বেতন", "মজুরি", "দিলাম", "টাকা"}:
            return "store_expense", "staff_salary", "frame_staff"
    if toks & {"bill", "বিল"} and toks & {
            "internet", "pani", "panir", "gas", "biddut", "electricity",
            "ইন্টারনেট", "পানি", "পানির", "গ্যাস", "বিদ্যুৎ"}:
        return "store_expense", "utility_bill", "frame_utility"
    if toks & {"vara", "ভাড়া"} and toks & {
            "van", "pickup", "cng", "rickshaw", "truck", "mal",
            "ভ্যান", "পিকআপ", "রিকশা", "মাল"}:
        return "store_expense", "transport_cost", "frame_transport"
    if (_has(s, toks, "dokaner", "দোকানের", "dokaner jonno",
             "দোকানের জন্য") and toks & {
                "bag", "jharu", "polythine", "jhuri", "ব্যাগ", "ঝাড়ু",
                "পলিথিন", "ঝুড়ি"}):
        return "store_expense", "other_store", "frame_shop_other"
    if toks & {"poribohon", "transport", "পরিবহন"} and toks & {
            "dokan", "khoroch", "ber", "দোকান", "খরচ", "বের"}:
        return "store_expense", "transport_cost", "frame_transport"
    # generic shop-overhead wording: category from the expense item
    if _has(s, toks, "dokan chalanor khoroch", "দোকান চালানোর খরচ",
            "store overhead", "dokaner khoroch", "দোকানের খরচ",
            "dokaner jonno", "দোকানের জন্য", "for the shop"):
        for cues, cat in (
                ({"vara", "rent", "ভাড়া"}, "shop_rent"),
                ({"beton", "salary", "staff", "বেতন"}, "staff_salary"),
                ({"bill", "biddut", "বিল", "বিদ্যুৎ"}, "utility_bill"),
                ({"transport", "পরিবহন"}, "transport_cost")):
            if toks & cues:
                return "store_expense", cat, "frame_shop_overhead"
        if _has(s, toks, "onno khoroch", "অন্য খরচ", "other cost",
                "dokan chalanor khoroch", "দোকান চালানোর খরচ",
                "store overhead"):
            return "store_expense", "other_store", "frame_shop_overhead"
    # payment received: due settled / payment in / advance received /
    # counter deposit / partial payment with remainder still owed
    due_word = toks & {"baki", "bakite", "paona", "pawna", "due",
                       "credit", "owes", "dhare"} or _stem(
                           toks, "বাকি", "পাওনা", "ধারে")
    settled = toks & {"shodh", "clear", "cleared", "aday", "শোধ",
                      "আদায়", "পরিশোধ"}
    gave = toks & {"dilo", "dilen", "diye", "pathalo", "দিল", "দিলেন",
                   "দিয়ে", "পাঠালো", "পাঠিয়ে"}
    unpaid = toks & {"hoyni", "deyni", "unpaid", "হয়নি", "দেয়নি"} or \
        _has(s, toks, "not paid", "ekhono shodh", "এখনো শোধ")
    if unpaid and due_word:
        return "due", "due_account", "frame_due_unpaid"
    if not future_pay and (
            (due_word and (settled or gave)) or
            (settled and toks & {"korlo", "korlen", "করল", "করলেন"}) or
            _has(s, toks, "payment aslo", "payment elo", "payment pelam",
                 "পেমেন্ট আসলো", "পেমেন্ট এলো", "পেমেন্ট পেলাম") or
            (toks & {"received", "collected"} and
             _has(s, toks, "from", "theke", "থেকে", "taka", "tk")) or
            (toks & {"oggrim", "advance", "অগ্রিম"} and gave) or
            ((_has(s, toks, "counter") or _stem(toks, "কাউন্টার")) and
             toks & {"joma", "জমা"}) or
            (_has(s, toks, "kashe", "cash e", "ক্যাশে") and toks & {
                "pelam", "পেলাম"}) or
            (gave and _has(s, toks, "baki roilo", "বাকি রইল")) or
            (gave and toks & {"moddhe", "মধ্যে"}) or
            (gave and _has(s, toks, "maler taka", "মালের টাকা") and
             toks & {"gelo", "gelen", "geche", "গেল", "গেলেন",
                     "গেছে"}) or
            _has(s, toks, "customer paid", "paid due", "due collected")):
        return "payment_received", "payment_account", "frame_payment_in"
    # due: amount owed, goods on credit, future payment promise
    if due_word and not (toks & {"nei", "nai", "নেই", "নাই",
                                  "collected", "received", "paid"}) and (
            future_pay or toks & {
                "ache", "gelo", "roilo", "kache", "আছে", "গেল", "রইল",
                "কাছে", "owes", "credit", "dhare", "ধারে"} or
            _has(s, toks, "bakite", "বাকিতে", "due")):
        if not (toks & {"kinlam", "কিনলাম"} and
                _has(s, toks, "baki roilo", "বাকি রইল")):
            return "due", "due_account", "frame_due"
    if _has(s, toks, "pawna ache", "paona ache", "পাওনা আছে"):
        return "due", "due_account", "frame_due"
    if future_pay and toks & {"nilo", "nilam", "নিল", "নিলাম",
                               "taka", "টাকা"}:
        return "due", "due_account", "frame_due_future"
    # stock out: none left / finished / damaged write-off
    if toks & {"nei", "nai", "sesh", "furiye", "nosto", "damaged",
               "expired", "নেই", "নাই",
               "শেষ", "ফুরিয়ে", "নষ্ট"} or _has(
                   s, toks, "stock out", "stock finished", "স্টক আউট",
                   "stock sesh", "স্টক শেষ"):
        if prod or toks & {"stock", "স্টক", "স্টকে"}:
            return done("stock_out", model_category
                        if model_category in _PRODUCTS
                        else "general_goods", "frame_stock_out")
    # purchase: I/we bought, wholesale/stock-in, supplier delivered
    if toks & {"kinlam", "কিনলাম", "kroy", "ক্রয়", "purchase",
               "wholesale", "paikari", "পাইকারি"} or _has(
                   s, toks, "stock korlam", "stock in", "kine anlam",
                   "কিনে আনলাম", "notun mal", "নতুন মাল",
                   "stock e dhuklo", "স্টকে ঢুকল") or (
            toks & {"anlam", "আনলাম", "nilam", "নিলাম"} and
            (prod or toks & {"company", "supplier", "paikar",
                             "কোম্পানি", "সরবরাহকারী", "পাইকার"})) or (
            _has(s, toks, "mal dilo", "মাল দিল") and toks & {
                "paikar", "supplier", "পাইকার", "সরবরাহকারী"}) or (
            "bought" in toks and not toks & {"customer", "kreta"} and
            (prod or toks & {"stock", "pcs", "for"})):
        return done("purchase", model_category
                    if model_category in _PRODUCTS else "general_goods",
                    "frame_purchase")
    # sell: customer took/bought, sale words, I handed goods over
    if toks & {"bikri", "sold", "বিক্রি"} or (
            toks & {"customer", "kreta", "ক্রেতা"} and toks & {
                "nilo", "kinlo", "bought", "নিল", "কিনল"}) or (
            toks & {"nilo", "kinlo", "নিল", "কিনল"} and prod) or (
            toks & {"dilam", "দিলাম"} and prod):
        return done("sell", model_category
                    if model_category in _PRODUCTS else "general_goods",
                    "frame_sell")
    # category-only correction when the model already has a product
    # intent and an unambiguous product cue disagrees
    if model_intent in _PRODUCT_INTENTS and prod and \
            prod != model_category:
        return model_intent, prod, "frame_product_category"
    return None
