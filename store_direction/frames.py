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
    "medicine": "napa paracetamol tablet oshudh osudh antacid gastric antiseptic "
                "syrup vitamin bandage capsule inhaler antibiotics saline "
                "antibiotic insulin নাপা ট্যাবলেট ওষুধ এন্টাসিড "
                "গ্যাস্ট্রিক সিরাপ ভিটামিন ব্যান্ডেজ প্যারাসিটামল "
                "ক্যাপসুল অ্যান্টিবায়োটিক ইনসুলিন".split(),
    "cosmetics": "lipstick cream shade shampoo soap saban perfume "
                 "fairness facewash mehdi mehndi লিপস্টিক ক্রিম শেড শ্যাম্পু "
                 "সাবান পারফিউম ফেয়ারনেস ফেসওয়াশ মেহেদি মেহদি".split(),
    "stationery": "khata kolom pen notebook paper geometry stationery kagoj ream calculator ক্যালকুলেটর "
                  "খাতা কলম কাগজ জ্যামিতি নোটবুক".split(),
    "clothing": "panjabi jeans shirt juta saree pant tshirt socks sock "
                "jacket পাঞ্জাবি জুতা শাড়ি শার্ট প্যান্ট সাইজ জিন্স "
                "জ্যাকেট".split(),
    "electronics": "battery charger earphone earphones bulb fan tv headphone headphones speaker mouse keyboard চার্জার ব্যাটারি স্পিকার মাউস হেডফোন পাওয়ার "
                   "ইয়ারফোন বাল্ব ফ্যান টিভি হেডফোন".split(),
    "hardware": "screw perek kabja haturi pipe cement switch padlock padlocks drill screwdriver screwdrivers lock locks wire wires "
                "hammer pliers rod tala পেরেক কবজা হাতুড়ি পাইপ তালা "
                "সিমেন্ট সুইচ হাতুড়ি রড".split(),
    "grocery_goods": "chal biscuit biscuits chini ata dal dim lobon moshla noodles noodle "
                     "চাল বিস্কুট চিনি আটা ডাল ডিম লবণ মসলা".split(),
    "general_goods": "khelna chata chhata chair bucket balti towel umbrella umbrellas mombati candle মোমবাতি "
                     "torch bag খেলনা ছাতা চেয়ার বালতি "
                     "তোয়ালে টর্চ ব্যাগ".split(),
}
_PRODUCT_PHRASES = (
    ("face wash", "cosmetics"), ("ফেস ওয়াশ", "cosmetics"),
    ("exercise book", "stationery"), ("exercise books", "stationery"), ("torch light", "general_goods"),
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
                "ের", "র", "তে", "য়", "টা", "টি", "টির", "গুলো", "গুলা", "ির",
                "ার", "ে", "খানা"}
    # Battery beside torch is a torch-light good (general);
    # battery alone stays electronics.
    if toks & {"battery", "ব্যাটারি"} and toks & {"torch", "টর্চ"}:
        pos = min(s.find(w) for w in ("battery", "torch", "ব্যাটারি",
                                      "টর্চ") if w in s)
        best = (pos, -7, "general_goods")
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
                      "পরে দিবে", "পরে মেটাবে", "দেওয়ার কথা",
                      "mas sheshe debe", "mas sheshe dibe",
                      "sheshe debe", "মাস শেষে দেবে", "মাস শেষে দিবে",
                      "শেষে দেবে", "debe bole", "দেবে বলে")
    # credit money returned by a customer is payment_received
    if toks & {"ferot", "ফেরত"} and toks & {"pelam", "পেলাম",
                                            "received"} and toks & {
            "udhar", "baki", "customer", "ধার", "বাকি", "কাস্টমার"}:
        return "payment_received", "payment_account", \
            "frame_credit_money_back"
    # return: goods come/go back, defect or expiry mentioned or not
    if (toks & {"ferot", "returned", "return", "ফেরত",
                "refunded"} or _has(s, toks, "brought back") or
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
            toks & {"vara", "bhara", "ভাড়া"} and
            (_has(s, toks, "dokan", "দোকান") or
             _stem(toks, "dokan", "দোকান")) and toks & {
                "advance", "dilam", "অগ্রিম", "দিলাম"}) or (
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
                   "paid", "salary", "বেতন", "মজুরি", "দিলাম",
                   "টাকা"}:
            return "store_expense", "staff_salary", "frame_staff"
    if toks & {"bill", "বিল"} and toks & {
            "internet", "pani", "panir", "gas", "biddut", "electricity",
            "ইন্টারনেট", "পানি", "পানির", "গ্যাস", "বিদ্যুৎ"}:
        return "store_expense", "utility_bill", "frame_utility"
    if toks & {"vara", "ভাড়া", "fare"} and toks & {
            "van", "pickup", "cng", "rickshaw", "truck", "mal",
            "ভ্যান", "পিকআপ", "রিকশা", "মাল"}:
        return "store_expense", "transport_cost", "frame_transport"
    if (_has(s, toks, "dokaner", "দোকানের", "dokaner jonno",
             "দোকানের জন্য") and toks & {
                "bag", "jharu", "polythine", "jhuri", "ব্যাগ", "ঝাড়ু",
                "পলিথিন", "ঝুড়ি"} and not toks & {
                    "stock", "স্টক"}):
        return "store_expense", "other_store", "frame_shop_other"
    if toks & {"poribohon", "transport", "পরিবহন"} and toks & {
            "dokan", "khoroch", "ber", "paid", "charge", "cost",
            "দোকান", "খরচ", "বের"}:
        return "store_expense", "transport_cost", "frame_transport"
    if toks & {"courier", "কুরিয়ার"} and toks & {
            "charge", "laglo", "paid", "চার্জ", "লাগল"}:
        return "store_expense", "transport_cost", "frame_transport"
    # godown/warehouse rent paid to owner is shop rent
    if toks & {"godown", "gudam", "গুদাম", "গোডাউন"} and toks & {
            "vara", "bhara", "rent", "ভাড়া"}:
        return "store_expense", "shop_rent", "frame_shop_rent"
    # shop consumables bought for the shop (not stock for resale)
    if _has(s, toks, "for the shop", "dokaner jonno",
            "দোকানের জন্য") and toks & {
            "cleaning", "packaging", "supplies", "polythine",
            "পলিথিন"} and not toks & {"stock", "স্টক"}:
        return "store_expense", "other_store", "frame_shop_other"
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
                "store overhead", "dokaner khoroch",
                "দোকানের খরচ"):
            return "store_expense", "other_store", "frame_shop_overhead"
    if toks & {"cleaner", "ক্লিনার"} and toks & {
            "dilam", "paid", "দিলাম"}:
        return "store_expense", "other_store", "frame_cleaner"
    if toks & {"assistant", "সহকারী"} and toks & {
            "salary", "beton", "paid", "বেতন"}:
        return "store_expense", "staff_salary", "frame_staff2"
    if toks & {"repairing", "repair", "মেরামত"} and toks & {
            "shop", "dokan", "shutter", "দোকান", "শাটার"}:
        return "store_expense", "other_store", "frame_shop_repair"
    if "transport" in toks and toks & {"spent", "paid", "cost",
                                        "khoroch"}:
        return "store_expense", "transport_cost", "frame_transport2"
    # Round7 store-expense classes: packing/cleaning/chairs for
    # shop, delivery/courier charge to supplier, truck fare for
    # goods, current/electric bill settled.
    if toks & {"packing", "packaging", "cleaning", "chairs",
               "chair", "jharu", "ঝাড়ু", "ঝাড়ু দেওয়ার"} and toks & {
            "shop", "dokan", "দোকান", "bought", "paid", "dilam",
            "দিলাম", "for"} and not toks & {"stock", "স্টক",
                                            "customer"}:
        return "store_expense", "other_store", "frame_shop_other2"
    if (toks & {"delivery", "courier", "কুরিয়ার", "ডেলিভারি"}
            and toks & {"charge", "khoroch", "খরচ", "চার্জ"}
            and toks & {"supplier", "dilam", "paid", "দিলাম",
                        "pathanor", "পাঠানোর", "mal", "মাল"}):
        return "store_expense", "transport_cost", "frame_transport2"
    if toks & {"truck", "ট্রাক", "van", "ভ্যান", "pickup"} and toks & {
            "bhara", "vara", "ভাড়া", "fare"}:
        return "store_expense", "transport_cost", "frame_transport3"
    if toks & {"current", "কারেন্ট", "electric", "biddut",
               "বিদ্যুৎ"} and toks & {"bill", "বিল"} and toks & {
            "porishodh", "পরিশোধ", "dilam", "paid", "দিলাম",
            "korlam", "করলাম"}:
        return "store_expense", "utility_bill", "frame_utility2"
    # payment received: due settled / payment in / advance received /
    # counter deposit / partial payment with remainder still owed
    due_word = toks & {"baki", "bakite", "paona", "pawna", "due",
                       "credit", "owes", "dhare"} or _stem(
                           toks, "বাকি", "পাওনা", "ধারে")
    settled = toks & {"shodh", "clear", "cleared", "aday", "শোধ",
                      "আদায়", "পরিশোধ"}
    gave = toks & {"dilo", "dilen", "diye", "pathalo", "pathalen",
                   "দিল", "দিলেন", "দিয়ে", "পাঠালো", "পাঠিয়ে",
                   "পাঠালেন"}
    unpaid = toks & {"hoyni", "deyni", "unpaid", "koreni", "হয়নি",
                     "দেয়নি", "করেনি"} or _has(
        s, toks, "not paid", "ekhono shodh", "এখনো শোধ", "dilo na",
        "দিল না", "দিলো না", "porishodh koreni", "পরিশোধ করেনি",
        "ajke dilo na", "আজকে দিল না")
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
            _has(s, toks, "payment kore", "পেমেন্ট গ্রহণ",
                 "settled his", "settled her", "mobile payment") or
            (toks & {"porishodh", "পরিশোধ", "settled"} and toks & {
                "korlo", "korlen", "করল", "করলেন", "credit",
                "balance", "due", "baki", "বাকি"}) or
            _has(s, toks, "customer paid", "paid due", "due collected",
                 "dam babod", "দাম বাবদ", "damer taka", "দামের টাকা",
                 "toward his balance", "toward her balance",
                 "towards balance", "toward his outstanding",
                 "toward her outstanding", "towards outstanding",
                 "for his dues", "for her dues", "for dues") or
            (toks & {"transferred", "transfer"} and toks & {
                "dues", "due", "baki", "account", "বাকি"}) or
            (toks & {"paid"} and toks & {"outstanding", "balance"}) or
            (toks & {"got", "received", "pelam", "পেলাম"} and
             toks & {"previous", "credit", "ager", "আগের",
                     "customer", "কাস্টমার"}) or
            (due_word and toks & {"joma", "জমা"} and toks & {
                "porlo", "porse", "পড়লো", "পড়ল", "dokane",
                "দোকানে"}) or
            ("paid" in toks and due_word) or
            (gave and toks & {"dam", "দাম"} and toks & {
                "customer", "cash", "কাস্টমার", "ক্যাশ"}) or
            (gave and _has(s, toks, "mobile banking",
                           "মোবাইল ব্যাংকিংয়ে", "মোবাইল ব্যাংকিং"))):
        return "payment_received", "payment_account", "frame_payment_in"
    # stock none-left beats due wording ("battery ektao baki nei")
    if prod and toks & {"nei", "nai", "নেই", "নাই"} and not toks & {
            "taka", "tk", "টাকা", "customer", "কাস্টমার"}:
        return done("stock_out", model_category
                    if model_category in _PRODUCTS
                    else "general_goods", "frame_stock_out")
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
    if toks & {"udhar", "উধার", "baki", "বাকি"} and toks & {
            "nilen", "nilo", "daralo", "দাঁড়াল", "নিলেন",
            "likhe", "লিখে"} and not toks & {"shodh", "শোধ",
                                             "paid"}:
        return "due", "due_account", "frame_due2"
    if due_word and toks & {"dilam", "দিলাম", "diyechi",
                             "দিয়েছি"} and toks & {
            "customer", "কাস্টমার", "ke", "কে"}:
        return "due", "due_account", "frame_due_gave_credit"
    if _has(s, toks, "pawna ache", "paona ache", "পাওনা আছে"):
        return "due", "due_account", "frame_due"
    if (toks & {"promised", "promise"} and toks & {
            "clear", "pay", "balance", "dues", "due"}) or (
            toks & {"dues"} and toks & {"reached", "total",
                                        "customer", "customers"}):
        return "due", "due_account", "frame_due_promise"
    if future_pay and toks & {"nilo", "nilam", "nilen", "নিল", "নিলাম",
                               "নিলেন", "taka", "টাকা", "mal", "মাল"}:
        return "due", "due_account", "frame_due_future"
    # stock out: none left / finished / damaged write-off
    if toks & {"nei", "nai", "sesh", "furiye", "nosto", "damaged",
               "expired", "নেই", "নাই",
               "শেষ", "ফুরিয়ে", "নষ্ট"} or _has(
                   s, toks, "stock out", "stock finished", "স্টক আউট",
                   "stock sesh", "স্টক শেষ", "sold out", "out of",
                   "are finished", "is finished", "stock is empty",
                   "is empty", "are empty", "stock khali",
                   "স্টক খালি", "out of stock"):
        if prod or toks & {"stock", "স্টক", "স্টকে"}:
            return done("stock_out", model_category
                        if model_category in _PRODUCTS
                        else "general_goods", "frame_stock_out")
    if toks & {"finished", "sesh", "শেষ"} and _has(
            s, toks, "cannot sell", "cant sell", "bikri korte pari na",
            "বিক্রি করতে পারি না"):
        return done("stock_out", model_category
                    if model_category in _PRODUCTS
                    else "general_goods", "frame_stock_out2")
    # purchase: I/we bought, wholesale/stock-in, supplier delivered
    if toks & {"kinlam", "কিনলাম", "কিনেছি", "kinechi", "kroy",
               "ক্রয়", "purchase",
               "purchased", "wholesale", "paikari", "পাইকারি"} or (
            "ordered" in toks and toks & {
                "wholesale", "wholesaler", "supplier", "distributor",
                "পাইকার", "সরবরাহকারী"}) or _has(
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
            "sell" in toks and toks & {"korlam", "করলাম",
                                        "korse", "করছে"}) or (
            toks & {"customer", "kreta", "ক্রেতা"} and toks & {
                "nilo", "kinlo", "bought", "নিল", "কিনল"}) or (
            toks & {"nilo", "kinlo", "nilen", "নিল", "কিনল",
                    "নিলেন"} and prod) or (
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
