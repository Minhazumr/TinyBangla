#!/usr/bin/env python3
"""Deterministic spelling-noise transforms for Banglish / Bangla / EN text.

Levels: light / medium / heavy. Digits (Latin + Bangla) and the explicit
[MODE=STORE] context token are never corrupted: amounts are rule-extracted
and mode is explicit context, so corrupting them would measure the wrong thing.
Determinism: RNG seeded from (mode, level, row index, clean text).
"""
import random, re, unicodedata

LEVELS = {
    # word_p: prob. a word (>=3 chars, non-numeric) gets >=1 noise op
    # second_op_p: prob. of an extra op on an already-noised word
    # mixed_p: prob. sentence gets mixed-script word conversion(s)
    # mixed_frac: max fraction of convertible words converted
    "light":  {"word_p": 0.15, "second_op_p": 0.00, "mixed_p": 0.05, "mixed_frac": 0.20},
    "medium": {"word_p": 0.35, "second_op_p": 0.20, "mixed_p": 0.15, "mixed_frac": 0.30},
    "heavy":  {"word_p": 0.60, "second_op_p": 0.40, "mixed_p": 0.35, "mixed_frac": 0.45},
}

# Banglish phonetic / abbreviation variants: canonical -> attested-style variants
BANGLISH_VARIANTS = {
    "bazar": ["bajar", "bazaar", "bajr"], "khoroch": ["khoroc", "khorochh", "khoros"],
    "taka": ["tk", "tka", "takaa"], "takay": ["tkay", "takai"], "bikri": ["bkri", "bikree", "bikry"],
    "pathalam": ["pathalm", "pathailam", "patalam"], "balance": ["balence", "bal", "balans"],
    "koto": ["kto", "kotoo"], "kinlam": ["kinlm", "kinlum"], "dilam": ["dilm", "dilum"],
    "pelam": ["pelm", "pailam"], "gelo": ["geloo", "galo"], "ache": ["ase", "achee"],
    "theke": ["thke", "teke", "theki"], "jonno": ["jnno", "jono"], "babod": ["babd", "babot"],
    "holo": ["hlo", "hollo"], "dokan": ["dukan", "dokaan"], "dokaner": ["dukaner", "doknar"],
    "baki": ["baky", "baaki"], "ferot": ["ferott", "ferut"], "mal": ["mall", "maal"],
    "stock": ["stok", "stockk"], "paona": ["pawna", "paonaa"], "shodh": ["sodh", "shod"],
    "aday": ["adai", "adayy"], "kinte": ["kintte", "kine"], "kinechi": ["kinchi", "kineci"],
    "porishodh": ["porisod", "porishod"], "hisab": ["hisabb", "hishab"], "maser": ["masher", "mashr"],
    "chal": ["chaal", "cal"], "mach": ["maach", "mas"], "laglo": ["lagloo", "lagl"],
    "pathano": ["pathanoo", "patano"], "kache": ["kase", "kachee"], "amar": ["amr", "amaar"],
    "ajke": ["ajk", "aajke"], "expense": ["expence", "exp", "expnse"], "payment": ["paymnt", "paymant"],
    "received": ["recieved", "receivd"], "customer": ["cust", "customar"], "supplier": ["supp", "suppler"],
    "biddut": ["bidut", "biddutt"], "vara": ["bhara", "varaa"], "beton": ["betonn", "batan"],
    "oshudh": ["osudh", "oshud"], "sobji": ["sobzi", "shobji"], "mangsho": ["mangso", "mangsso"],
    "peyaj": ["peaj", "peyazz"], "chini": ["cini", "chinii"], "dudh": ["dud", "dudhh"],
    "juta": ["jutaa", "juuta"], "ghori": ["gori", "ghorii"], "poshak": ["posak", "poshakk"],
    "khata": ["kata", "khataa"], "kolom": ["kolomm", "kalam"], "boi": ["boii", "boy"],
    "bosta": ["bostaa", "basta"], "carton": ["cartonn", "karton"], "packet": ["paket", "packett"],
    "dozen": ["dozon", "dozenn"], "kroy": ["kroi", "kroyy"], "nosto": ["nostoo", "nasta"],
    "sesh": ["shesh", "seshh"], "meyad": ["meyadd", "mead"], "khoti": ["khotii", "khati"],
    "dhare": ["dare", "dhaare"], "bakite": ["bakitte", "bakita"], "kreta": ["kretaa", "kratta"],
    "paikar": ["paikarr", "paykar"], "sorborahokari": ["sorborahokarii", "sorboraokari"],
    "notun": ["notunn", "natun"], "elo": ["eloo", "alo"], "joma": ["jomaa", "jama"],
    "ay": ["aay", "ai"], "hisebe": ["hisabe", "hishabe"], "masik": ["mashik", "masikk"],
    "soptahe": ["shoptahe", "soptaahe"], "dekhao": ["dekhaoo", "dhekhao"],
}

# 2026-12-15 expansion: common Banglish misspellings (owner: "Banglish gets
# lots of misspellings"). Patterns: vowel-length (aa/ee/oo), h drop/insert,
# sh/s, ch/c, bh/b, ph/f, chat vowel-drop, doubled letters, -lam/-lum and
# -chi/-si verb endings, English loanwords as typed in BD. Guards: no
# variant may be another canonical/vocab word, a protected negation/future/
# temporal/amount word, or ambiguous across canonicals (tests enforce).
BANGLISH_VARIANTS.update({
    # accounts / money movement
    "bkash": ["bikash", "bksh", "bkas"], "nagad": ["nogod", "nogad"],
    "rocket": ["roket", "raket"], "bank": ["benk", "byank"],
    "cash": ["kesh", "cashh"], "salary": ["salari", "selary", "sallary"],
    "bill": ["bil", "billl"], "transfer": ["transfar", "trensfer"],
    "deposit": ["diposit", "depposit", "dipozit"],
    "refund": ["rifand", "refand"], "due": ["diu", "duee"],
    "credit": ["kradit", "credet"], "dhar": ["dhaar"],
    "income": ["incom", "inkam"], "profit": ["prophit", "profitt"],
    "loss": ["los", "losss"], "price": ["praice", "prce", "prais"],
    "purchase": ["parchase", "purchse"], "sell": ["sel", "selll"],
    "sold": ["soled", "soldd"], "buy": ["bai", "buyy"],
    "bought": ["bougt", "baught"], "paid": ["peid", "paied", "payd"],
    # verbs / function words
    "korlam": ["korlm", "korlum", "korlaam"], "nilam": ["nilm", "nilum", "nilaam"],
    "dilo": ["diloo", "dylo"], "kinlo": ["kinloo", "kynlo"],
    "geche": ["gese", "gechhe", "gechee"],
    "hoyeche": ["hoise", "hoyese", "hoyechhe"], "kena": ["kenaa", "keena"],
    "khabar": ["khabr", "khabaar", "khaabar"], "dam": ["daam", "damm"],
    "dokane": ["dukane", "dokanee"], "bakir": ["baakir", "bakyr"],
    "khorocher": ["khorocer", "khorochr"], "mase": ["mashe", "maase"],
    "basa": ["baasa", "bashaa"], "vai": ["bhai", "bhaai", "vay"],
    "baba": ["babaa", "baaba"], "bondhu": ["bondu", "bondhoo"],
    "aj": ["aaj", "ajj"], "pore": ["poree"], "age": ["aage", "agee"],
    # items / services
    "alu": ["aalu", "allu"], "dim": ["deem", "dimm"], "tel": ["teel", "teyl"],
    "ata": ["aata", "atta"], "cha": ["chaa", "chaah"],
    "coffee": ["kofi", "cofi", "cofee"], "biryani": ["biriyani", "biriani", "briyani"],
    "fuchka": ["fuska", "phuchka", "fuchkaa"],
    "rickshaw": ["rikshaw", "ricksha", "riksha"],
    "mobile": ["mobail", "mobaile", "mobil"],
    "recharge": ["ricarge", "rechage", "rechrge"],
    "internet": ["intarnet", "internat"], "wifi": ["waifai", "wify"],
    "phone": ["phon", "fone"], "charger": ["charjer", "chargar", "chargr"],
    "earphone": ["iyarphone", "earphon", "earfon"],
    "shirt": ["shart", "shirtt"], "pant": ["pent", "paant"],
    "saree": ["shari", "sharee"], "bag": ["begg", "baag"],
    "notebook": ["notbook", "notebok"], "medicine": ["medisin", "medicne"],
    "doctor": ["doktor", "doctar", "daktar"],
    "hospital": ["haspatal", "hospitl", "haspital"],
    "pharmacy": ["farmacy", "pharmasy", "farmesi"],
    "paracetamol": ["paracitamol", "peracetamol"],
    "bandage": ["bendej", "bandaj"], "bundle": ["bandil", "bundel"],
    "cement": ["siment", "cementt"], "saban": ["sabaan"],
    # store
    "bikroy": ["bikroi", "bikroyy"], "paikari": ["paykari", "paikarii"],
    "business": ["bijnes", "biznes", "bussiness"],
    "inventory": ["inventori", "inventry"], "order": ["ordar", "orderr"],
})
# Extra variants for canonicals already in the table above.
for _canon, _extra in {
    "taka": ["takka", "takah"], "khoroch": ["khorosh"],
    "bazar": ["bazarr", "bazer"], "dokan": ["dokann"],
    "bikri": ["bikrii", "becri"], "pathalam": ["pathalaam", "patalaam"],
    "kinlam": ["kinlaam", "kinlamm"], "dilam": ["dilaam", "dilamm"],
    "pelam": ["pelaam", "pelamm"], "baki": ["bakii", "bakki"],
    "ferot": ["pherot"], "hisab": ["hisaab", "hesaab"],
    "stock": ["ishtok", "estok"], "mal": ["maall"],
    "beton": ["betan"], "oshudh": ["osud", "oushudh"],
    "sobji": ["sobjee", "shobjee"], "mangsho": ["mangshoo"],
    "peyaj": ["piyaj", "peyajj"], "chini": ["chinee"],
    "dudh": ["dhoodh"], "juta": ["jutta"], "ghori": ["ghoree", "ghorree"],
    "poshak": ["poshaak"], "khata": ["khatta"], "kolom": ["qalam"],
    "bosta": ["bostah"], "packet": ["peket"], "dozen": ["dajan"],
    "nosto": ["nasto"], "sesh": ["ses", "shes"], "meyad": ["meyat"],
    "khoti": ["khotee"], "dhare": ["dharee"], "bakite": ["bakitee"],
    "kreta": ["kretta"], "paikar": ["paikaar"], "notun": ["notoon"],
    "joma": ["jomah"], "hisebe": ["hishebe"], "masik": ["masheek"],
    "soptahe": ["soptahee"], "dekhao": ["dekhaow"],
    "ache": ["aache", "achhe"], "theke": ["thekee"],
    "jonno": ["jonnoo", "jonne"], "babod": ["babodd"],
    "holo": ["holoo", "hoilo"], "amar": ["aamar"],
    "ajke": ["ajkee", "aajkee"], "kache": ["kaache", "kachhe"],
    "laglo": ["laaglo"], "mach": ["machh"], "chal": ["chall", "caal"],
    "maser": ["maaser"], "kinechi": ["kinesi", "kinisi"],
    "kinte": ["kintee"], "porishodh": ["porishoddh", "porisodh"],
    "shodh": ["shoddh", "shoodh"], "aday": ["aadai"],
    "paona": ["pauna", "pawnaa"], "biddut": ["biddhut", "bidyut"],
    "carton": ["kaarton"], "kroy": ["kroyee"],
    "expense": ["expens", "expenxe"], "payment": ["pement", "payement"],
    "received": ["recive", "receved"], "balance": ["balnce", "belence", "balanse"],
    "customer": ["kastomar", "costomer"],
    "supplier": ["saplaiar", "suppliar", "saplier"],
}.items():
    BANGLISH_VARIANTS[_canon].extend(
        v for v in _extra if v not in BANGLISH_VARIANTS[_canon])


# 2026-12-15 Gemini expansion: wallets/transport/dining/bills/health/store.
for _canon, _extra in {
 "nagad":["ngd"], "upay":["upai","upaye"], "cashout":["keshout","cashoutt"],
 "recharge":["flexi","flexiload"], "rickshaw":["rksa","রিকসা"],
 "cng":["sng","siengi"], "uber":["ubar","uberr"], "pathao":["patao","pathaow"],
 "auto":["oto","autoo"], "metro":["metrro","mettro"], "ticket":["tiket","tickett"],
 "petrol":["petroll","octen"], "biryani":["birani","brani"],
 "kacchi":["kachi","kacchii"], "khichuri":["khicuri","khichurii"],
 "polao":["polaw","polaow"], "paratha":["porota","parathaa"],
 "singara":["shingara","singra"], "burger":["bargar","burgar"],
 "restaurant":["resturent","restaurent"], "murgi":["murgii","morog"],
 "goru":["goro","goruumangsho"], "dal":["daal","dall"],
 "roshun":["roshoon","rosun"], "moshla":["mosla","moshllaa"],
 "biscuit":["biskut","biscut"], "wifi":["waifi"], "netbill":["netbil","netbilll"],
 "gas":["gash","gass"], "pani":["paani","panii"], "basha":["basaa"],
 "mess":["mes","messs"], "tuition":["tution","tuision"],
 "coaching":["coching","coachin"], "semester":["semister","semestar"],
 "fees":["fess","feess"], "medicine":["medicin"], "oshudh":["ওসুধ"],
 "phone":["phn"], "charger":["charjar"], "cable":["kabol","cabel"],
 "headphone":["hedphone","headphon"], "panjabi":["panjabii","panjab"],
 "saree":["sari"], "cosmetics":["kosmetics","cosmetiks"],
 "cream":["krim","creem"], "shampoo":["shampu","shampuu"],
 "hardware":["hardwere","hardwair"], "paint":["peint","paintt"],
 "wholesale":["paikari-dam","wholsale"], "discount":["chhar","discounnt"],
 "delivery":["delivary","delivari"], "damage":["damaj","vanga"],
 "piece":["pis","pcs"], "litre":["ltr","litar"],
 "kheyechi":["kheychi","khaisi"], "diyeche":["dise","disi"],
 "niyeche":["nise","nisi"], "peyechi":["paisen","paisi"],
 "korchi":["korsi","korchhi"],
}.items():
    BANGLISH_VARIANTS.setdefault(_canon, [])
    BANGLISH_VARIANTS[_canon].extend(v for v in _extra if v not in BANGLISH_VARIANTS[_canon])

# Mixed-script pairs: Bangla <-> Banglish for common transaction words.
BN_TO_BL = {
    "টাকা": "taka", "টাকায়": "takay", "খরচ": "khoroch", "খরচের": "khorocher",
    "বিক্রি": "bikri", "বাকি": "baki", "বাকির": "bakir", "বাকিতে": "bakite",
    "দোকান": "dokan", "দোকানের": "dokaner", "মাল": "mal", "বাজার": "bazar",
    "ব্যালেন্স": "balance", "কত": "koto", "পেলাম": "pelam", "দিলাম": "dilam",
    "পাঠালাম": "pathalam", "কিনলাম": "kinlam", "ফেরত": "ferot", "ধার": "dhar",
    "ধারে": "dhare", "পাওনা": "paona", "আজ": "aj", "আজকে": "ajke", "আছে": "ache",
    "থেকে": "theke", "জন্য": "jonno", "বাবদ": "babod", "হলো": "holo", "গেল": "gelo",
    "হিসাব": "hisab", "মাসের": "maser", "মাসে": "mase", "স্টক": "stock", "বিল": "bill",
    "ভাড়া": "vara", "বেতন": "beton", "চাল": "chal", "মাছ": "mach", "ডিম": "dim",
    "দুধ": "dudh", "তেল": "tel", "চিনি": "chini", "আটা": "ata", "আলু": "alu",
    "ওষুধ": "oshudh", "বই": "boi", "জুতা": "juta", "শার্ট": "shirt", "ব্যাগ": "bag",
    "ঘড়ি": "ghori", "চা": "cha", "নাস্তা": "nasta", "রিকশা": "rickshaw",
    "বিকাশ": "bkash", "নগদ": "nagad", "ব্যাংক": "bank", "রকেট": "rocket",
    "কেজি": "kg", "কার্টন": "carton", "বস্তা": "bosta", "ডজন": "dozen",
    "আমার": "amar", "এর": "er", "কে": "ke", "এ": "e", "কাছে": "kache",
    "পাঠানো": "pathano", "লাগলো": "laglo", "নষ্ট": "nosto", "শেষ": "sesh",
    "ক্রেতা": "kreta", "পাইকার": "paikar", "নতুন": "notun", "এলো": "elo",
    "জমা": "joma", "আয়": "ay", "হিসেবে": "hisebe", "মাসিক": "masik",
    "ক্রয়": "kroy", "শোধ": "shodh", "আদায়": "aday", "কিনতে": "kinte",
    "পরিশোধ": "porishodh", "বিদ্যুৎ": "biddut", "সবজি": "sobji", "মাংস": "mangsho",
    "পেঁয়াজ": "peyaj", "খাতা": "khata", "কলম": "kolom", "পোশাক": "poshak",
    "নিল": "nilo", "নিলাম": "nilam", "দিল": "dilo", "করল": "korlo",
}
BL_TO_BN = {v: k for k, v in BN_TO_BL.items()}
# English words that also occur in Bangla-script training text
BL_TO_BN.update({"bill": "বিল", "stock": "স্টক", "balance": "ব্যালেন্স", "bank": "ব্যাংক",
                 "bkash": "বিকাশ", "nagad": "নগদ", "rocket": "রকেট", "cash": "নগদ",
                 "shirt": "শার্ট", "bag": "ব্যাগ", "kg": "কেজি", "carton": "কার্টন",
                 "dozen": "ডজন", "doctor": "ডাক্তার", "hospital": "হাসপাতাল",
                 "restaurant": "রেস্টুরেন্ট", "coffee": "কফি", "burger": "বার্গার"})

_DIGIT = re.compile(r"[0-9০-৯]")
_BN_CHAR = re.compile(r"[\u0980-\u09ff]")


def _latin_ops(w, rng):
    ops = []
    if w.lower() in BANGLISH_VARIANTS:
        ops += ["variant"] * 3  # phonetic variant is the main real-world mode
    if re.search(r"[aeiou]", w[1:-1] if len(w) > 2 else ""):
        ops.append("vowel_drop")
    if len(w) >= 4:
        ops += ["double", "swap", "qwerty"]
    if re.search(r"z|ph|sh|ch|kh|bh|th|ee|oo", w.lower()):
        ops.append("phonetic_sub")
    if "h" in w[1:]:
        ops.append("h_drop")
    if not ops:
        return w
    op = rng.choice(ops)
    lw = w.lower()
    if op == "variant":
        return rng.choice(BANGLISH_VARIANTS[lw])
    if op == "vowel_drop":
        idx = [i for i in range(1, len(w)) if w[i] in "aeiouAEIOU"]
        i = rng.choice(idx)
        return w[:i] + w[i + 1:]
    if op == "double":
        i = rng.randrange(1, len(w))
        return w[:i] + w[i] + w[i:]
    if op == "qwerty":
        rows = ["qwertyuiop", "asdfghjkl", "zxcvbnm"]
        cand = [(i, ch) for i, ch in enumerate(lw) if any(ch in r for r in rows)]
        if not cand: return w
        i, ch = rng.choice(cand)
        row = next(r for r in rows if ch in r); j = row.index(ch)
        neigh = [row[k] for k in (j-1, j+1) if 0 <= k < len(row)]
        return lw[:i] + rng.choice(neigh) + lw[i+1:]
    if op == "swap":
        i = rng.randrange(len(w) - 1)
        return w[:i] + w[i + 1] + w[i] + w[i + 2:]
    if op == "h_drop":
        idx = [i for i in range(1, len(w)) if w[i] in "hH"]
        i = rng.choice(idx)
        return w[:i] + w[i + 1:]
    # phonetic_sub
    for a, b in [("z", "j"), ("j", "z"), ("ph", "f"), ("sh", "s"), ("ch", "c"),
                 ("kh", "k"), ("bh", "b"), ("th", "t"), ("ee", "i"), ("oo", "u")]:
        if a in lw:
            return lw.replace(a, b, 1)
    return w


def _bn_ops(w, rng):
    """One Bangla spelling error: matra / conjunct / variant-letter class."""
    cands = []  # (name, transformed) for every applicable error class
    pairs = [("ি", "ী"), ("ী", "ি"), ("ু", "ূ"), ("ূ", "ু"), ("ে", "ৈ"), ("ো", "ৌ"),
             ("ঁ", "ং"), ("ং", "ঁ"), ("য়", "য"), ("শ", "স"), ("স", "শ"), ("ষ", "স"),
             ("ন", "ণ"), ("ণ", "ন"), ("ড়", "র"), ("ট", "ত"), ("ত", "ট"), ("ড", "দ"),
             ("ঈ", "ই"), ("ঊ", "উ"), ("ঐ", "এ")]
    for a, b in pairs:
        if a in w:
            cands.append(w.replace(a, b, 1))
    if "য" in w and "য়" not in w:  # য -> য়
        cands.append(w.replace("য", "য়", 1))
    if "্" in w:  # conjunct break: স্টক -> সটক, বিক্রি -> বিকরি
        cands.append(w.replace("্", "", 1))
    for matra in "ািুেো":  # matra drop
        if matra in w:
            cands.append(w.replace(matra, "", 1))
    if "ঁ" in w:  # chandrabindu drop
        cands.append(w.replace("ঁ", "", 1))
    if "়" in w:  # nukta drop (ড়/ঢ়/য়)
        cands.append(w.replace("়", "", 1))
    if len(w) >= 4:  # adjacent swap of codepoints (matra displacement style)
        i = rng.randrange(1, len(w) - 1)
        cands.append(w[:i] + w[i + 1] + w[i] + w[i + 2:])
    for a in ("ং", "ঃ"):
        if a in w: cands.append(w.replace(a, "", 1))
    if w == "ব্যাংক": cands.append("বেংক")
    if w == "ট্যাক্সি": cands.append("টেক্সি")
    nfd = unicodedata.normalize("NFD", w)
    if nfd != w: cands.append(nfd)
    cands = [c for c in cands if c != w]
    return rng.choice(cands) if cands else w


def _noise_word(w, rng):
    if _BN_CHAR.search(w):
        return _bn_ops(w, rng)
    if re.search(r"[A-Za-z]", w):
        return _latin_ops(w, rng)
    return w


def apply_noise(text, lang, level, mode="personal", index=0):
    """Return deterministically noised text. lang in {en,bn,bl} (informational;
    ops dispatch on script per word, so mixed text is handled)."""
    cfg = LEVELS[level]
    rng = random.Random(f"spelling:{mode}:{level}:{index}:{text}")
    prefix = ""
    body = text
    if body.startswith("[MODE=STORE] "):
        prefix, body = "[MODE=STORE] ", body[len("[MODE=STORE] "):]
    tokens = body.split(" ")
    # mixed script: convert some known words to the other script
    if rng.random() < cfg["mixed_p"]:
        conv = []
        for i, t in enumerate(tokens):
            core = t.strip(".,!?")
            if core in BN_TO_BL:
                conv.append((i, BN_TO_BL[core]))
            elif core.lower() in BL_TO_BN and lang in ("bl", "bn"):
                conv.append((i, BL_TO_BN[core.lower()]))
        if conv:
            k = max(1, int(round(len(conv) * cfg["mixed_frac"])))
            for i, repl in rng.sample(conv, min(k, len(conv))):
                tokens[i] = tokens[i].replace(tokens[i].strip(".,!?"), repl)
    out = []
    for t in tokens:
        core = t.strip(".,!?")
        if len(core) < 3 or _DIGIT.search(core) or rng.random() >= cfg["word_p"]:
            out.append(t)
            continue
        lead = t[:len(t) - len(t.lstrip(".,!?"))]
        trail = t[len(lead) + len(core):]
        w = _noise_word(core, rng)
        if rng.random() < cfg["second_op_p"]:
            w = _noise_word(w, rng)
        out.append(lead + w + trail)
    # merged-token IME/chat errors, heavier levels only
    merge_p = {"light": 0.0, "medium": 0.08, "heavy": 0.20}[level]
    if len(out) > 1 and rng.random() < merge_p:
        pairs = [(i, out[i] + out[i+1]) for i in range(len(out)-1)
                 if re.search(r"[0-9০-৯]$", out[i]) or out[i+1].lower() in
                 {"tk", "taka", "টাকা", "vara", "bill", "bkash"}]
        if pairs:
            i, merged = rng.choice(pairs)
            out = out[:i] + [merged] + out[i+2:]
    return prefix + " ".join(out)
