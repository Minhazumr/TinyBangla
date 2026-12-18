#!/usr/bin/env python3
"""Lexicon matcher: normalise (case/hyphen/punct/spacing, Bangla digits) then
longest token-boundary match; squashed (space-removed) fallback for forms like
'cocacola' / 'maxcola'. Ambiguous or tied matches abstain (return category None).
Pure stdlib; same logic is portable to Kotlin (hash map + longest match)."""
import json, os, re, unicodedata

BN_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")

def normalize(text):
    s = unicodedata.normalize("NFC", text).lower().translate(BN_DIGITS)
    s = s.replace("'", "").replace("’", "")
    s = re.sub(r"[-_/.,!?;:()\[\]{}|]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

def squash(s):
    return s.replace(" ", "")

class Lexicon:
    def __init__(self, entries):
        self.entries = entries
        self.by_variant = {}   # normalized variant -> entry
        self.by_squashed = {}  # squashed variant -> entry (only if unambiguous)
        squashed_collide = set()
        for e in entries:
            for v in e["variants"]:
                nv = normalize(v)
                if nv:
                    self.by_variant.setdefault(nv, e)
                sq = squash(nv)
                if sq in self.by_squashed and self.by_squashed[sq] is not e:
                    squashed_collide.add(sq)
                else:
                    self.by_squashed[sq] = e
        for sq in squashed_collide:
            del self.by_squashed[sq]
        self.max_words = max(len(v.split()) for v in self.by_variant)

    @classmethod
    def load(cls, path=None):
        path = path or os.path.join(os.path.dirname(os.path.abspath(__file__)), "lexicon.json")
        with open(path, encoding="utf-8") as f:
            return cls(json.load(f)["entries"])

    def match(self, text):
        """Return dict(entry, matched_variant, how) or None. Ambiguous entries
        are returned with category_proposed='ambiguous' so caller must ask."""
        s = normalize(text)
        tokens = s.split()
        best = None  # (n_words, n_chars, entry, variant)
        for n in range(min(self.max_words, len(tokens)), 0, -1):
            for i in range(len(tokens) - n + 1):
                cand = " ".join(tokens[i:i + n])
                e = self.by_variant.get(cand)
                if e is not None:
                    key = (n, len(cand))
                    if best is None or key > best[0]:
                        best = (key, e, cand)
            if best is not None:
                break  # longest word-count wins; do not fall to shorter
        if best is not None:
            return {"entry": best[1], "matched_variant": best[2], "how": "exact"}
        # squashed fallback: a token window whose space-removed form equals a
        # variant's space-removed form (e.g. 'starkabab' == 'star kabab').
        # Equality only, never substring, to avoid false hits inside unseen words.
        best = None
        for n in range(1, min(self.max_words, len(tokens)) + 1):
            for i in range(len(tokens) - n + 1):
                sq = squash(" ".join(tokens[i:i + n]))
                if len(sq) < 4:
                    continue
                e = self.by_squashed.get(sq)
                if e is not None and (best is None or len(sq) > best[0]):
                    best = (len(sq), e, sq)
        if best is not None:
            return {"entry": best[1], "matched_variant": best[2], "how": "squashed"}
        return None

def hybrid_category(match_result, model_category, schema="current"):
    """schema='current': soft_drink lexicon hit -> dining.
    schema='new': soft_drink is its own category.
    schema='subcategory': returns (dining, soft_drink) tuple handling is caller's;
    here returns top-level dining and caller reads subcategory from match.
    No hit / ambiguous hit -> model category (fallback)."""
    if match_result is None:
        return model_category, "model_fallback"
    e = match_result["entry"]
    if e["category_proposed"] == "ambiguous":
        return model_category, "ambiguous_abstain_model"
    if schema == "new":
        return e["category_proposed"], "lexicon"
    return e["category_current"], "lexicon"

_EXPENSE_CATS = frozenset(
    "groceries dining transport bills rent health education shopping "
    "entertainment".split())
_INCOME_FRAME = re.compile(
    r"\b(salary|income|refund|pelam|pailam|peyechi|dhukse|aslo|"
    r"বেতন|পেলাম|পেয়েছি|ঢুকেছে)\b")

# --- direction / aggregate-query frames (2026-12-17 hard-target loop) ---
# General construction vocabulary, not dev strings. Dev error analysis:
# 150/259 errors were aggregate-spending queries read as balance_query;
# most of the rest were direction frames (pocket-hit expense, money-out
# toward a person, money-in, wallet-heavier income) read with the wrong
# direction at high confidence, so confidence gating cannot rescue them.
# Callers must call hybrid_prediction even with match_result=None or
# these rules never fire. Negated/future frames never fire (direction
# is not settled); store-mode rows are excluded (godown-in is purchase).
_SPEND_AGG = re.compile(
    r"\b(outflow|outgoings?|expenditure|spending|jogfol|bohirgomon|"
    r"beyer|byayer|যোগফল|বহির্গমন|ব্যয়ের|ব্যয়)\b"
    r"|\b(khoroch|khorocher|খরচ|খরচের)\b[^.]{0,24}\b(mot|jog|total|মোট|যোগ)\b"
    r"|\b(mot|total|মোট)\b[^.]{0,24}\b(khoroch|খরচ|bey|ব্যয়)\b")
_BALANCE_VETO = re.compile(
    r"\b(balance|baki|bakir|oboshishto|remaining|ব্যালেন্স|বাকি|বাকির|"
    r"অবশিষ্ট)\b")
_NEG_FUTURE = re.compile(
    r"\b(na|nai|nei|hobe|lagbe|kinbo|dibo|pathabo|না|নেই|হবে|লাগবে|"
    r"কিনবো|দিবো|পাঠাবো)\b")
_INCOME_SOURCE = (
    (re.compile(r"\b(salary|beton|wages|bonus|mojuri|monthly pay|"
                r"বেতন|বোনাস|মজুরি)\b"), "salary"),
    (re.compile(r"\b(refund|money back|jamanot ferot|রিফান্ড|জামানত ফেরত)\b"),
     "refund"),
    (re.compile(r"\b(remittance|রেমিট্যান্স)\b"), "remittance"),
    (re.compile(r"\b(gift|upohar|upoharer|উপহার|উপহারের)\b"), "gift"),
    (re.compile(r"\b(sales|business income|dokaner bikri|dokane bikri|"
                r"দোকানের বিক্রি|ব্যবসার আয়)\b"), "business_income"),
)
_INCOME_CATS = frozenset(c for _, c in _INCOME_SOURCE)

# --- transaction construction frames (2026-12-17 18:00 loop) ---
# General vocabulary/classes only. Order matters: remittance/foreign
# and settled income/expense sources beat own-account transfer;
# a person recipient with no account endpoints never becomes a
# transfer frame here (the model already labels person sends).
# Python-reference only today: Kotlin TinyModel has no matcher/frame
# layer yet, so shipped-device parity for these frames is pending.

def _has(s, toks, *phrases):
    pad = " " + s + " "
    return any((" " + p + " ") in pad or p in toks for p in phrases)


def _stem(toks, *stems):
    return any(t.startswith(st) for t in toks for st in stems)


_ENDPOINTS = (
    ("bkash", ("bkash",), ("বিকাশ",)),
    ("nagad", ("nagad",), ("নগদ",)),
    ("upay", ("upay",), ("উপায়",)),
    ("rocket", ("rocket",), ("রকেট",)),
    ("bank", ("bank",), ("ব্যাংক",)),
    ("card", ("card",), ("কার্ড",)),
    ("savings", ("savings", "saving"), ("সেভিংস", "জমানো")),
    ("joint", ("joint",), ("যৌথ",)),
    ("dps", ("dps",), ("ডিপিএস",)),
    ("fdr", ("fdr",), ("এফডিআর",)),
    ("sanchaypatra", ("sanchaypatra", "sonchoypotro"), ("সঞ্চয়পত্র",)),
    ("account", ("account", "hisab", "hisabe"), ("অ্যাকাউন্ট", "একাউন্ট",
                                                 "হিসাব")),
    ("wallet", ("wallet", "manibag"), ("মানিব্যাগ",)),
)


def _endpoints(s, toks):
    found = set()
    for name, latin, bangla in _ENDPOINTS:
        if toks & set(latin) or _stem(toks, *bangla):
            found.add(name)
    if _has(s, toks, "mobile banking") or _stem(toks, "ব্যাংকিং"):
        found.add("mobile_banking")
    if _has(s, toks, "current account", "cholti hisab") or \
            (_stem(toks, "চলতি") and "account" in found):
        found.add("current")
    if _has(s, toks, "cash in hand", "haate thaka", "hate thaka",
            "haate cash", "hate cash") or _stem(toks, "হাতে"):
        if _has(s, toks, "cash", "taka", "টাকা") or _stem(toks, "হাতে"):
            found.add("cash_hand")
    if "cash" in toks or _stem(toks, "ক্যাশ"):
        found.add("cash")
    # "one account -> another account": a second account mention is a
    # second endpoint even though the type repeats.
    if _has(s, toks, "arek account", "arek hisab", "another account",
            "alada account", "alada hisab", "onno bank",
            "onno account", "onno hisab", "অন্য ব্যাংক",
            "অন্য অ্যাকাউন্ট") or \
            s.count("account") >= 2 or s.count("হিসাব") >= 2 or \
            s.count("bank") >= 2:
        found.add("account_2")
    return found


_MOVE_STRONG = frozenset(
    "moved shift shifted transferred deposited withdrew withdrawn "
    "soralam soriye sorano rakhlam rekhechi dhukalam dhukiye nilam "
    "loaded gelam gelam "
    "anlam tullam tule সরিয়ে সরালাম রাখলাম রেখেছি ঢুকালাম নিলাম "
    "আনলাম তুললাম তুলে deposit transfer ট্রান্সফার ঢোকালাম "
    "ঢুকিয়েছি সরিয়েছি".split())
_MOVE_MEDIUM = frozenset(
    "pathalam dilam dhuklo পাঠালাম দিলাম ঢুকল".split())
_RECEIVE = frozenset(
    "pelam pailam peyechi paisi asche aslo ashlo elo eseche esheche "
    "dhukse dhuklo got received paid পেলাম পেয়েছি আসছে এলো এসেছে "
    "ঢুকেছে ঢুকল ঢুকলো আসলো এসেছি পেয়েছি".split())
_FOREIGN = frozenset(
    "probashi probash bidesh remittance qatar saudi dubai malaysia "
    "singapore italy london america canada kuwait oman bahrain korea "
    "japan australia germany france spain portugal greece প্রবাসী "
    "প্রবাস বিদেশ রেমিট্যান্স কাতার সৌদি দুবাই মালয়েশিয়া কানাডা "
    "আমেরিকা লন্ডন ইতালি সিঙ্গাপুর জাপান কোরিয়া অস্ট্রেলিয়া "
    "জার্মানি ফ্রান্স স্পেন কুয়েত ওমান বাহরাইন".split())


def _txn_frames(s, toks):
    """Income/expense/query/transfer frames; (intent, cat, src)|None."""
    # Round7 classes: threshold balance/spending questions,
    # prize/lottery win, pocket-money gift, paid-back transfer,
    # sports-ground rent.
    if toks & {"beshi", "বেশি", "at", "least"} and toks & {
            "ache", "আছে", "left", "wallet", "hisabe", "হিসাবে",
            "account"} and _has(s, toks, "ki", "কি", "naki",
                                "নাকি", "do i have", "at least"):
        return "query", "balance_query", "frame_balance_threshold"
    if (toks & {"khoroch", "খরচ", "expenses", "expense", "spent"}
            and toks & {"beshi", "বেশি", "biggest", "over",
                        "korechi", "করেছি", "month", "soptahe",
                        "সপ্তাহে"}) and _has(
                s, toks, "ki", "কি", "what were", "how much"):
        return "query", "spending_query", "frame_spending_threshold"
    if toks & {"lottery", "লটারি", "prize", "competition",
               "প্রতিযোগিতা"} and toks & {
            "jite", "jitlam", "won", "win", "জিতে", "জিতলাম",
            "pelam", "পেলাম"}:
        return "income", "business_income", "frame_prize_win"
    if toks & {"hatkhoroch", "হাতখরচের", "হাতখরচ"} and toks & {
            "dilen", "dilo", "দিলেন", "দিলো", "pelam", "পেলাম"}:
        return "income", "gift", "frame_pocket_money"
    if _has(s, toks, "paid back", "pay back", "ferot dilam",
            "ফেরত দিলাম") and toks & {
            "brother", "sister", "friend", "bhai", "bon",
            "ভাই", "বোন", "bondhu", "বন্ধু", "sending", "pathiye",
            "পাঠিয়ে"}:
        return "transfer", "transfer", "frame_paid_back"
    if toks & {"math", "মাঠ", "মাঠের", "ground", "field"} and toks & {
            "bhara", "vara", "rent", "ভাড়া"} and toks & {
            "dilam", "paid", "দিলাম", "khelte", "খেলতে",
            "khelar", "খেলার"}:
        return "expense", "entertainment", "frame_ground_rent"
    if _has(s, toks, "how much") and toks & {"cost", "spent",
            "spend"} and not _BALANCE_VETO.search(s):
        return "query", "spending_query", "frame_spending_query"
    if toks & {"mela", "melay", "মেলা", "মেলায়", "streaming",
               "subscription", "সাবস্ক্রিপশন"} and toks & {
            "khoroch", "cost", "খরচ", "spent", "paid"}:
        return "expense", "entertainment", "frame_entertainment2"
    if toks & {"atm", "এটিএম"} and toks & {"out", "withdrew",
            "withdraw", "tullam", "তুললাম", "took"}:
        return "transfer", "transfer", "frame_atm_withdraw"
    # spending query: how-much + money-out verb (balance vetoed)
    if _has(s, toks, "what did i spend", "how much did i spend",
            "spend on", "spent on") and not _BALANCE_VETO.search(s):
        return "query", "spending_query", "frame_spending_query"
    if _has(s, toks, "koto", "how much", "কত") and toks & {
            "gelo", "lagse", "laglo", "jacche", "jay", "khoroch",
            "berolo", "beriyeche", "spent", "গেল", "লাগছে", "লাগল",
            "geche", "গেছে", "diyechi", "দিয়েছি", "dilam", "দিলাম",
            "যাচ্ছে", "যায়", "খরচ"} and not _BALANCE_VETO.search(s):
        return "query", "spending_query", "frame_spending_query"
    # remittance beats transfer: foreign source + sent/received
    if (toks & _FOREIGN or _has(s, toks, "western union",
                                "ওয়েস্টার্ন ইউনিয়ন")) and toks & (
            _RECEIVE | {"pathaise", "pathiyeche", "pathalo", "pathaisen",
                        "pathano", "tullam", "sent", "pathalen",
                        "পাঠাইছে", "পাঠিয়েছে", "পাঠালেন",
                        "পাঠালো", "পাঠানো", "পাঠিয়েছেন"}):
        return "income", "remittance", "frame_remittance"
    # refund: refund word received, or advance/deposit returned
    if (toks & {"returned", "refunded"} and _has(
            s, toks, "taka", "tk", "টাকা") and not toks & {
                "ami", "আমি", "i"}) or (
            _has(s, toks, "refund", "রিফান্ড") and toks & (
            _RECEIVE | {"back", "ferot", "ফেরত"})) or (
            _has(s, toks, "ferot", "ফেরত") and toks & {
                "dilo", "dilen", "দিলো", "দিলেন", "দিল"} and
            not toks & {"ami", "আমি"}) or (
            _has(s, toks, "advance", "jamanot", "জামানত", "cancel",
                 "cancelled", "বাতিল") and _has(
                     s, toks, "ferot", "ফেরত", "refund", "রিফান্ড") and
            toks & {"dilo", "pelam", "elo", "aslo", "দিলো", "পেলাম",
                    "এলো"}):
        return "income", "refund", "frame_refund"
    # gift: gift noun received, or gladly sent with no return owed
    if (_has(s, toks, "upohar", "gift", "salami", "উপহার", "সালামি")
            and toks & (_RECEIVE | {"pathalo", "dilo", "barlo", "in",
                                    "gave", "given", "diyeche",
                                    "diyechen", "dilen", "পাঠালো",
                                    "দিলো", "দিয়েছেন", "দিলেন"})) or (
            _has(s, toks, "khushi hoye", "খুশি হয়ে") and toks & {
                "pathalo", "dilo", "পাঠালো", "দিলো"}):
        return "income", "gift", "frame_gift"
    # education expense beats salary: school/college fee paid out
    if toks & {"school", "college", "madrasa", "coaching", "স্কুলের",
               "কলেজের", "মাদ্রাসার", "স্কুল", "কলেজ"} and toks & {
            "beton", "fee", "bhorti", "coaching", "exam",
            "বেতন", "ফি", "ভর্তি", "পরীক্ষা"} and toks & {
            "dilam", "diyechi", "joma", "porishodh", "paid",
            "দিলাম", "দিয়েছি",
            "জমা", "পরিশোধ"} and not toks & {"asche", "pelam", "আসছে",
                                              "পেলাম"}:
        return "expense", "education", "frame_education_fee"
    if _has(s, toks, "tuition fee", "tution fee") and toks & {
            "dilam", "diyechi", "দিলাম"}:
        return "expense", "education", "frame_education_fee"
    # salary income: pay noun + money-in verb (beton dilam excluded)
    if (toks & {"beton", "salary", "wages", "mojuri", "bonus",
                "মজুরি", "বোনাস"} or _stem(toks, "বেতন", "beton")) \
            and toks & _RECEIVE:
        return "income", "salary", "frame_salary_in"
    # business income: teaching for pay, profit, shop/page order money,
    # selling an old item, freelance/client payment
    if ((_has(s, toks, "tuition", "tution", "টিউশন") and toks & {
            "poriye", "porai", "pai", "paisi", "pelam", "পড়িয়ে",
            "পাই", "পেলাম"}) or
            (toks & {"profit", "labh", "লাভ"} and toks & (
                _RECEIVE | {"earned", "holo", "হলো"})) or
            (_has(s, toks, "dokan", "page", "order", "দোকান", "পেজ",
                  "অর্ডার") and _has(s, toks, "taka", "টাকা") and
             toks & {"pelam", "aslo", "asche", "পেলাম", "আসছে"}) or
            (toks & {"sold", "bikri", "বিক্রি"} and toks & (
                {"old", "purano", "পুরানো", "for"} | _RECEIVE)) or
            (_has(s, toks, "freelance", "freelancing", "client") and
             toks & (_RECEIVE | {"payment", "ese", "porlo"})) or
            (toks & {"ay", "আয়"} and toks & {"holo", "হলো", "hoyeche",
                                              "হয়েছে"})):
        return "income", "business_income", "frame_business_in"
    # dining: meal noun + spend/paid (friends beside it is context)
    if toks & {"dinner", "lunch", "breakfast", "brunch", "ডিনার",
               "লাঞ্চ"} and toks & {"khoroch", "spent", "paid",
                                    "খরচ", "holo", "হলো", "dilam",
                                    "দিলাম"}:
        return "expense", "dining", "frame_dining_meal"
    # rent paid out (house/flat/month rent), not rent received
    if (("rent" in toks) or (toks & {"bhara", "vara", "ভাড়া"} and
            toks & {"basha", "basa", "house", "flat", "ghor",
                    "masher", "month", "বাসা", "ঘর", "মাসের"})) \
            and toks & {
            "paid", "dilam", "diyechi", "দিলাম", "দিয়েছি",
            "porishodh", "পরিশোধ"} and not toks & {
                "pelam", "পেলাম", "received"}:
        return "expense", "rent", "frame_rent_paid"
    # earned from selling/orders/services is business income
    if toks & {"earned", "earn"} and toks & {
            "selling", "sold", "orders", "order", "catering",
            "freelance", "freelancing", "tuition", "online",
            "business", "shop", "page"}:
        return "income", "business_income", "frame_earned_business"
    # bought durable/personal goods is shopping, not groceries
    if toks & {"bought", "kinlam", "কিনলাম"} and toks & {
            "backpack", "bag", "shoes", "shoe", "watch", "sunglasses",
            "jacket", "dress", "shirt", "pant", "saree", "panjabi",
            "headphone", "earphone", "charger", "ব্যাগ", "জুতা",
            "ঘড়ি", "জ্যাকেট", "শাড়ি", "পাঞ্জাবি"} and not toks & {
                "customer", "kreta", "ক্রেতা"}:
        return "expense", "shopping", "frame_bought_durable"
    # entertainment: adda / friends + tea-snacks spend
    if (toks & {"adda", "আড্ডা"} or _has(
            s, toks, "bondhuder sathe", "with friends",
            "বন্ধুদের সাথে")) and toks & {
            "cha", "nasta", "snacks", "tea", "spent", "khoroch", "চা",
            "নাস্তা", "খরচ"}:
        return "expense", "entertainment", "frame_adda"
    # groceries: supershop basket or several grocery staples bought
    _groc = {"dim", "dudh", "pauruti", "chal", "dal", "ata", "chini",
             "lobon", "tel", "mach", "murgi", "ডিম", "দুধ", "পাউরুটি",
             "চাল", "ডাল", "আটা", "চিনি", "লবণ", "তেল", "মাছ",
             "মুরগি", "সবজি", "sobji"}
    if (toks & {"supershop", "সুপারশপে", "সুপারশপ"} or
            len(toks & _groc) >= 3) and toks & {
            "bill", "বিল", "nilam", "নিলাম", "kinlam", "কিনলাম",
            "bazar", "বাজার", "khoroch", "খরচ"}:
        return "expense", "groceries", "frame_groceries"
    # entertainment ticket (match/cinema/concert), not travel ticket
    if (toks & {"ticket", "টিকিট", "টিকিটে"} or _stem(toks, "টিকিট")) \
            and toks & {"khela", "খেলা", "cinema", "সিনেমা", "movie",
                        "concert", "কনসার্ট", "match", "ম্যাচ",
                        "theatre", "থিয়েটার"}:
        return "expense", "entertainment", "frame_entertainment"
    # own-account transfer: endpoint(s) + completed move verb
    ends = _endpoints(s, toks)
    own = _has(s, toks, "dutai amar", "both mine", "nijer", "নিজের",
               "amar vag", "আমার ভাগ")
    cash_move = _has(s, toks, "cash in", "cashed out", "cash out",
                     "ক্যাশ ইন", "ক্যাশ আউট", "move korlam",
                     "মুভ করলাম", "add money", "added money") or (
        toks & {"put", "added", "deposit", "deposited"} and
        _has(s, toks, "into", "in") and ends)
    expense_noun = toks & {"bill", "bhara", "vara", "fee", "recharge",
                           "বিল", "ভাড়া", "ফি", "রিচার্জ"}
    if ends and not (expense_noun and not own):
        if cash_move or toks & _MOVE_STRONG or (
                (len(ends) >= 2 or own) and toks & _MOVE_MEDIUM):
            # a pay noun with no second endpoint is a deposit of pay,
            # not evidence of an own-account move on its own
            if toks & {"beton", "salary", "বেতন"} and len(ends) < 2:
                return None
            return "transfer", "transfer", "frame_own_transfer"
    return None


def _frame_prediction(match_result, text, model_intent, model_category):
    """Return (intent, category, src) or None. Frame-gated, see above."""
    s = normalize(text)
    if s.startswith("mode store"):
        return None
    toks = set(s.split())
    if _NEG_FUTURE.search(s):
        # Settled frames whose negation is part of the construction:
        # no-return gift, advance returned after work fell through,
        # and correction ("not X, kept it in Y") with a completed
        # move verb. A move verb directly negated never fires.
        if _has(s, toks, "ferot dite hobe na", "ferot lagbe na",
                "no need to return", "ফেরত দিতে হবে না") and toks & {
                "pathalo", "dilo", "পাঠালো", "দিলো"}:
            return "income", "gift", "frame_gift_no_return"
        frame = _txn_frames(s, toks)
        if frame is not None and frame[2] in (
                "frame_refund", "frame_gift"):
            return frame
        if frame is not None and frame[2] == "frame_own_transfer" and \
                not re.search(r"\b(" + "|".join(
                    re.escape(v) for v in _MOVE_STRONG) +
                    r")\s+(na|না)\b", s):
            return frame
        return None
    frame = _txn_frames(s, toks)
    if frame is not None:
        return frame
    # aggregate-spending query: only relabels a query reading
    if model_intent == "query" and model_category in (
            "balance_query", "spending_query") \
            and _SPEND_AGG.search(s) and not _BALANCE_VETO.search(s):
        return "query", "spending_query", "frame_spending_query"
    # pocket-hit expense: "X er jonno pocket e N takar dhakka laglo"
    if ({"dhakka", "ধাক্কা"} & toks) and ({"laglo", "লাগল", "লাগলো"} & toks) \
            and ({"pocket", "pockete", "পকেটে", "পকেট"} & toks):
        cat = model_category
        if match_result is not None:
            e = match_result["entry"]
            if e["category_current"] in _EXPENSE_CATS:
                cat = e["category_current"]
        return "expense", cat, "frame_pocket_hit"
    # money out toward a person: "X er dike berolo N taka" (not a refund)
    if ({"berolo", "বেরোল"} & toks) and ({"dike", "দিকে"} & toks) \
            and not ({"ferot", "ফেরত"} & toks):
        return "transfer", "transfer", "frame_money_out"
    # money in / wallet heavier: income, category from source cue
    money_in = bool({"dhuklo", "ঢুকল"} & toks) and not (
        {"godown", "gudam", "গুদামে", "গুদাম"} & toks)
    heavier = bool({"heavier", "ভারী", "bhari"} & toks) and bool(
        {"wallet", "manibag", "মানিব্যাগ"} & toks)
    if money_in or heavier:
        for pat, cat in _INCOME_SOURCE:
            if pat.search(s):
                return "income", cat, "frame_money_in"
        if model_category in _INCOME_CATS:
            return "income", model_category, "frame_money_in"
        if heavier:
            return None  # no source: do not guess the income category
    return None


def hybrid_prediction(match_result, text, model_intent, model_category,
                      confidence, threshold=0.85):
    """Selective override, plus exact-brand rule (2026-12-17).

    A generic cue overrides only below ``threshold`` (full override
    regressed dev 92.17% -> 90.33%). An exact distinctive-brand hit
    (subcategory contains ``brand``) overrides category at any
    confidence -- bare-brand rows were the below-60 slice and every
    remaining miss was an exact brand hit blocked by the gate --
    and, in an amount frame with no income verb, also fixes intent
    to expense (Frooto/Red Bull/Monas read as income/refund/salary).
    Ambiguous hits never override. Direction/aggregate-query frames
    (_frame_prediction) fire first, at any confidence, and also when
    match_result is None -- callers must not skip this call."""
    frame = _frame_prediction(match_result, text, model_intent,
                              model_category)
    if frame is not None:
        return frame
    if match_result is None:
        return model_intent, model_category, "model_fallback"
    e = match_result["entry"]
    if e["category_proposed"] == "ambiguous":
        return model_intent, model_category, "ambiguous_abstain_model"
    is_brand = "brand" in (e.get("subcategory") or "") or \
        (e.get("canonical") or "")[:1].isupper()
    if not is_brand and confidence >= threshold:
        return model_intent, model_category, "model_confident"
    intent = model_intent
    if e["category_current"] in _EXPENSE_CATS and \
            re.search(r"\d", normalize(text)) and \
            not _INCOME_FRAME.search(normalize(text)):
        intent = "expense"
    return intent, e["category_current"], \
        "lexicon_brand" if is_brand else "lexicon"
