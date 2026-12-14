#!/usr/bin/env python3
"""Normalisation v2 (specialist D): standalone, stdlib-only, portable.

Why v2 exists -- measured harms of spelling/normalize.py (v1) edit-distance-1
and gaps (see docs/NORMALISATION-CALIBRATION.md):
  paini -> paint   (negation destroyed)     kinbo -> kinlo (future -> past)
  new -> nei       weather -> water         charsho -> course
  dedh -> dudh     হাজার -> বাজার (thousand -> market!)
  pachsho / 5sho / duihajar / ৫শো / পাঁচশো  (amount words: untouched, so the
  amount rule sees no amount and the gate asks / the model sees a stray word)
  500taka, ৳500, 500/-, ５００, ৫00        (untouched)

v2 rules, in order:
  1. Unicode NFKC (fullwidth digits/letters), strip bidi controls / ZWJ /
     ZWNJ / tatweel, emoji -> space (flagged). NFC recomposes Bangla
     য়/ড়/ঢ় and ো/ৌ from decomposed sequences.
  2. Digit scripts (Bangla, Devanagari, Arabic-Indic, extended) -> ASCII,
     including mixed tokens (৫00 -> 500).
  3. Currency forms: ৳500 / 500/- / 500/= -> "500 taka".
  4. Amount words -> digits: pachsho, 5sho, duihajar, arai hajar (2500),
     dedh hajar (1500), sare tin hajar (3500), পাঁচশো, আড়াই হাজার,
     five hundred, 5k, 1.5k. A bare number word converts only with a
     multiplier (sho/hajar/lakh/...) or a following currency word, so
     quantities ("tin ta shirt") are not turned into money.
  5. Attached forms: 500taka -> 500 taka; known-stem + ke/er/e/te/ta
     (bajare -> bazar e, bkashe -> bkash e, Rahimke -> Rahim ke);
     Bangla stem + কে/ের/তে/টা/গুলো; unique known+known compounds
     (rickshawvara -> rickshaw vara).
  6. Abbreviations (unambiguous only): bksh, acct, pymt, rcvd, cust, ...
     Ambiguous ones (dr, cr, db, sal) are deliberately NOT expanded.
  7. Mixed script: known minority-script words fold to the majority script.
  8. Phonetic fold / consonant-skeleton correction of unknown words, only
     on a UNIQUE vocabulary match (as v1). Edit-distance-1 is REMOVED:
     it caused every harm listed above. Protected words (negation, future,
     modal, temporal, number words) are never rewritten by steps 6-8.

Tiers: "safe" = steps 1-4 only (unicode/digits/currency/amount words;
suitable for the store head, which was trained with NO normalisation).
"full" = all steps (personal head was trained with v1 full).
"explicit" = legacy Kotlin behaviour (168-entry map only), for ablation.

analyse() also returns diagnostics for the abstention layer: amount
candidates, unknown-token ratio, script mix, and flags (negation, future,
range, negative, phone-like, multi-amount, ...). Normalisation never
invents an amount: ranges/negatives/phone numbers are flagged, not picked.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from functools import lru_cache

# --- embedded tables (generated from train-side vocab; see module docstring)
_LATIN_VOCAB_S = "abroad ache aday against agent aj ajke alu amar amount amt ata atar ay baba babod back bag baki bakir bakite bal balance baltir bandage bank bariwala basa bazar bebshar beton bey biddut bidesh bikri bikroy bill birthday biryani bkash blood boat boi bondhu bonus books bosta bottle bought box breakfast broom brother bucket bulb bulber bundle burger bus business buy buyer came carton cash cashback cement cementer cha chair chal chaler charged charger check chikitsa chini chinir cinemar client cng coffee collected company concert cosmetics cost counter course cover cream creamer credit credited customer daler dam damaged dater dekhao dental deposit deposited dhaka dhar dhare dhuklo did dilam dilo dim dimer dinner distributor dite diye doctor dokan dokane dokaner dozen dress dudh due dupurer e earned earphone egg eggs ei eid ekjon electricity elo er exam expense expired fan fare father fee fele ferot file fish flat flour for freelance friend from fuchka fuel gallon game gas gave geche gelam gelo ghori gift given goods got groceries handed hasan hisab hisebe holo hospital house how hoye hoyeche in income internet inventory is jalani jharur joma jonmodiner jonno juta kache kagojer karim ke kena kg khabar khata khatar khoroch khorocher khoti khotigrosto kinechi kinlam kinlo kinte kolom kolomer kore korlam korlo kormocharir koto kreta kroy laglo landlord lentil local loss lot lunch ma mach mal mangsho mase maser masik me meat medicine metro meyad milk mobile mojuri money month monthly mot mother movie much my nagad nail nasta nei netflix nilam nilo no nosto notebook notun nouka of office oil on onion onno order ordered oshudh other out outflow pack packet paid paikar paikari paint panir pant panter pants paona paoya paper paracetamol pathalam pathano pathao pathiyeche pathiyechi pay payment payout pelam pelo pen pereker perfume petrol peyaj peyechi pharmacy phone picnic pipe piper plastic poche poribohon porikkha porikkhar porishodh poshak potato price procured project purchase purchased rahim rater received recharge refund remittance rent repaid restaurant restocked retail return returned rice rickshaw rim rocket roilo rokto ronger room sabaner sack salami salary sale sales saree school sell selling sent sesh settled shampoo sharir shirt shirter shodh shoes shop show snacks soap sobji sold soptahe sorborahokari soybean spend spending spent spoiled spotify staff stationery sthanio stock store strip sugar summary supplier supply syrup taka takay tea tel teler test theke this ticket tk to today took total towaler towel train transferred transport tray tshirt tuition uber unit upohar upoharer vai vara vegetables via visit vitamin wages wasted watch water week what wholesale wholesaler wifi"
_BN_VOCAB_S = "অন্য অফিস অর্ডার আছে আজ আজকে আটা আটার আদায় আমার আয় আলু ইন্টারনেট ইয়ারফোন ঈদ উপহার উপহারের উবার এ এই একজন একাউন্ট এজেন্ট এর এলো ওয়াইফাই ওষুধ কত কনসার্ট কফি কভার করল করলাম করিম করে কর্মচারীর কলম কলমের কসমেটিকস কাগজের কাছে কার্টন কিনতে কিনল কিনলাম কিনেছি কে কেজি কোম্পানির কোর্স ক্যাশব্যাক ক্রয় ক্রিমের ক্রেতা ক্লায়েন্ট ক্ষতি ক্ষতিগ্রস্ত খরচ খরচের খাতা খাতার খাবার গেছে গেম গেল গ্যালন গ্যাস ঘড়ি চা চার্জারের চাল চালের চিকিৎসা চিনি চিনির চেক চেয়ার জন্মদিনের জন্য জমা জুতা জ্বালানি ঝাড়ুর টাকা টাকায় টি টিউশন টিকিট ট্রে ট্রেনের ডজন ডাক্তার ডালের ডিম ডিমের ডিস্ট্রিবিউটর ঢাকার ঢুকল তেল তেলের তোয়ালের থেকে দাঁতের দাম দিতে দিয়ে দিল দিলাম দুধ দুপুরের দেখাও দোকান দোকানে দোকানের ধার ধারে নগদ নতুন নষ্ট নাস্তা নিল নিলাম নেই নেটফ্লিক্স নৌকা পচে পরিবহন পরিশোধ পরীক্ষা পরীক্ষার পাইকার পাইকারি পাইপের পাওনা পাওয়া পাঠাও পাঠানো পাঠালাম পাঠিয়েছি পাঠিয়েছে পানির পারফিউম পিকনিক পেঁয়াজ পেট্রোল পেমেন্ট পেয়েছি পেরেকের পেল পেলাম পোশাক প্যাক প্যাকেট প্যান্ট প্যান্টের প্যারাসিটামলের প্রজেক্ট প্লাস্টিক ফাইল ফার্মেসি ফি ফুচকা ফেরত ফেলে ফোন ফ্যান ফ্রিল্যান্স ফ্ল্যাট বই বন্ধু বস্তা বাকি বাকিতে বাকির বাক্স বাজার বাড়িওয়ালা বান্ডিল বাবদ বাবা বার্গার বালতির বাল্বের বাস বাসা বিকাশ বিক্রয় বিক্রি বিদেশ বিদ্যুৎ বিরিয়ানি বিল বেতন বোতল বোনাস ব্যবসার ব্যয় ব্যাংক ব্যাগ ব্যান্ডেজ ব্যালেন্স ভাই ভাড়া ভিটামিনের মজুরি মা মাংস মাছ মাল মাসিক মাসে মাসের মেট্রো মেয়াদ মোট মোবাইল রকেট রক্ত রঙের রহিম রাতের রিকশা রিচার্জ রিফান্ড রিম রুম রেমিট্যান্স রেস্টুরেন্ট লট লাগলো শাড়ির শার্ট শার্টের শেষ শোধ শ্যাম্পুর সপ্তাহে সবজি সয়াবিন সরবরাহকারী সরবরাহকারীকে সাবানের সালামি সিএনজি সিনেমার সিমেন্টের সিরাপের স্কুল স্টক স্টকে স্টোর স্থানীয় স্ন্যাকস স্পটিফাই হয়ে হয়েছে হলো হাসপাতাল হাসান হিসাব হিসেবে"
EXPLICIT = {'bajar': 'bazar', 'bazaar': 'bazar', 'bajr': 'bazar', 'khoroc': 'khoroch', 'khorochh': 'khoroch', 'khoros': 'khoroch', 'tk': 'taka', 'tka': 'taka', 'takaa': 'taka', 'tkay': 'takay', 'takai': 'takay', 'bkri': 'bikri', 'bikree': 'bikri', 'bikry': 'bikri', 'pathalm': 'pathalam', 'pathailam': 'pathalam', 'patalam': 'pathalam', 'balence': 'balance', 'bal': 'balance', 'balans': 'balance', 'kto': 'koto', 'kotoo': 'koto', 'kinlm': 'kinlam', 'kinlum': 'kinlam', 'dilm': 'dilam', 'dilum': 'dilam', 'pelm': 'pelam', 'pailam': 'pelam', 'geloo': 'gelo', 'galo': 'gelo', 'ase': 'ache', 'achee': 'ache', 'thke': 'theke', 'teke': 'theke', 'theki': 'theke', 'jnno': 'jonno', 'jono': 'jonno', 'babd': 'babod', 'babot': 'babod', 'hlo': 'holo', 'hollo': 'holo', 'dukan': 'dokan', 'dokaan': 'dokan', 'dukaner': 'dokaner', 'doknar': 'dokaner', 'baky': 'baki', 'baaki': 'baki', 'ferott': 'ferot', 'ferut': 'ferot', 'mall': 'mal', 'maal': 'mal', 'stok': 'stock', 'stockk': 'stock', 'pawna': 'paona', 'paonaa': 'paona', 'sodh': 'shodh', 'shod': 'shodh', 'adai': 'aday', 'adayy': 'aday', 'kintte': 'kinte', 'kine': 'kinte', 'kinchi': 'kinechi', 'kineci': 'kinechi', 'porisod': 'porishodh', 'porishod': 'porishodh', 'hisabb': 'hisab', 'hishab': 'hisab', 'masher': 'maser', 'mashr': 'maser', 'chaal': 'chal', 'cal': 'chal', 'maach': 'mach', 'mas': 'mach', 'lagloo': 'laglo', 'lagl': 'laglo', 'pathanoo': 'pathano', 'patano': 'pathano', 'kase': 'kache', 'kachee': 'kache', 'amr': 'amar', 'amaar': 'amar', 'ajk': 'ajke', 'aajke': 'ajke', 'expence': 'expense', 'exp': 'expense', 'expnse': 'expense', 'paymnt': 'payment', 'paymant': 'payment', 'recieved': 'received', 'receivd': 'received', 'cust': 'customer', 'customar': 'customer', 'supp': 'supplier', 'suppler': 'supplier', 'bidut': 'biddut', 'biddutt': 'biddut', 'bhara': 'vara', 'varaa': 'vara', 'betonn': 'beton', 'batan': 'beton', 'osudh': 'oshudh', 'oshud': 'oshudh', 'sobzi': 'sobji', 'shobji': 'sobji', 'mangso': 'mangsho', 'mangsso': 'mangsho', 'peaj': 'peyaj', 'peyazz': 'peyaj', 'cini': 'chini', 'chinii': 'chini', 'dud': 'dudh', 'dudhh': 'dudh', 'jutaa': 'juta', 'juuta': 'juta', 'gori': 'ghori', 'ghorii': 'ghori', 'posak': 'poshak', 'poshakk': 'poshak', 'kata': 'khata', 'khataa': 'khata', 'kolomm': 'kolom', 'kalam': 'kolom', 'boii': 'boi', 'boy': 'boi', 'bostaa': 'bosta', 'basta': 'bosta', 'cartonn': 'carton', 'karton': 'carton', 'paket': 'packet', 'packett': 'packet', 'dozon': 'dozen', 'dozenn': 'dozen', 'kroi': 'kroy', 'kroyy': 'kroy', 'nostoo': 'nosto', 'nasta': 'nosto', 'shesh': 'sesh', 'seshh': 'sesh', 'meyadd': 'meyad', 'mead': 'meyad', 'khotii': 'khoti', 'khati': 'khoti', 'dare': 'dhare', 'dhaare': 'dhare', 'bakitte': 'bakite', 'bakita': 'bakite', 'kretaa': 'kreta', 'kratta': 'kreta', 'paikarr': 'paikar', 'paykar': 'paikar', 'sorborahokarii': 'sorborahokari', 'sorboraokari': 'sorborahokari', 'notunn': 'notun', 'natun': 'notun', 'eloo': 'elo', 'alo': 'elo', 'jomaa': 'joma', 'jama': 'joma', 'aay': 'ay', 'ai': 'ay', 'hisabe': 'hisebe', 'hishabe': 'hisebe', 'mashik': 'masik', 'masikk': 'masik', 'shoptahe': 'soptahe', 'soptaahe': 'soptahe', 'dekhaoo': 'dekhao', 'dhekhao': 'dekhao'}
BN_TO_BL = {'টাকা': 'taka', 'টাকায়': 'takay', 'খরচ': 'khoroch', 'খরচের': 'khorocher', 'বিক্রি': 'bikri', 'বাকি': 'baki', 'বাকির': 'bakir', 'বাকিতে': 'bakite', 'দোকান': 'dokan', 'দোকানের': 'dokaner', 'মাল': 'mal', 'বাজার': 'bazar', 'ব্যালেন্স': 'balance', 'কত': 'koto', 'পেলাম': 'pelam', 'দিলাম': 'dilam', 'পাঠালাম': 'pathalam', 'কিনলাম': 'kinlam', 'ফেরত': 'ferot', 'ধার': 'dhar', 'ধারে': 'dhare', 'পাওনা': 'paona', 'আজ': 'aj', 'আজকে': 'ajke', 'আছে': 'ache', 'থেকে': 'theke', 'জন্য': 'jonno', 'বাবদ': 'babod', 'হলো': 'holo', 'গেল': 'gelo', 'হিসাব': 'hisab', 'মাসের': 'maser', 'মাসে': 'mase', 'স্টক': 'stock', 'বিল': 'bill', 'ভাড়া': 'vara', 'বেতন': 'beton', 'চাল': 'chal', 'মাছ': 'mach', 'ডিম': 'dim', 'দুধ': 'dudh', 'তেল': 'tel', 'চিনি': 'chini', 'আটা': 'ata', 'আলু': 'alu', 'ওষুধ': 'oshudh', 'বই': 'boi', 'জুতা': 'juta', 'শার্ট': 'shirt', 'ব্যাগ': 'bag', 'ঘড়ি': 'ghori', 'চা': 'cha', 'নাস্তা': 'nasta', 'রিকশা': 'rickshaw', 'বিকাশ': 'bkash', 'নগদ': 'nagad', 'ব্যাংক': 'bank', 'রকেট': 'rocket', 'কেজি': 'kg', 'কার্টন': 'carton', 'বস্তা': 'bosta', 'ডজন': 'dozen', 'আমার': 'amar', 'এর': 'er', 'কে': 'ke', 'এ': 'e', 'কাছে': 'kache', 'পাঠানো': 'pathano', 'লাগলো': 'laglo', 'নষ্ট': 'nosto', 'শেষ': 'sesh', 'ক্রেতা': 'kreta', 'পাইকার': 'paikar', 'নতুন': 'notun', 'এলো': 'elo', 'জমা': 'joma', 'আয়': 'ay', 'হিসেবে': 'hisebe', 'মাসিক': 'masik', 'ক্রয়': 'kroy', 'শোধ': 'shodh', 'আদায়': 'aday', 'কিনতে': 'kinte', 'পরিশোধ': 'porishodh', 'বিদ্যুৎ': 'biddut', 'সবজি': 'sobji', 'মাংস': 'mangsho', 'পেঁয়াজ': 'peyaj', 'খাতা': 'khata', 'কলম': 'kolom', 'পোশাক': 'poshak', 'নিল': 'nilo', 'নিলাম': 'nilam', 'দিল': 'dilo', 'করল': 'korlo'}
LATIN_VOCAB = set(_LATIN_VOCAB_S.split())
BN_VOCAB = set(_BN_VOCAB_S.split())
BL_TO_BN = {v: k for k, v in BN_TO_BL.items()}
BL_TO_BN.update({"bill": "বিল", "stock": "স্টক", "balance": "ব্যালেন্স",
                 "bank": "ব্যাংক", "bkash": "বিকাশ", "nagad": "নগদ",
                 "rocket": "রকেট", "shirt": "শার্ট", "bag": "ব্যাগ",
                 "kg": "কেজি", "carton": "কার্টন", "dozen": "ডজন",
                 "doctor": "ডাক্তার", "hospital": "হাসপাতাল"})

ABBREV = {
    "bksh": "bkash", "bikash": "bkash", "ngd": "nagad", "rckt": "rocket",
    "acct": "account", "acnt": "account", "acc": "account",
    "pymt": "payment", "paymnt": "payment", "rcvd": "received",
    "trnsfr": "transfer", "bal": "balance", "exp": "expense",
    "cust": "customer", "supp": "supplier", "qty": "quantity",
    "pcs": "piece", "pc": "piece", "pkt": "packet", "dz": "dozen",
    "kgs": "kg", "gms": "gram", "ltr": "litre", "ltrs": "litre",
    "inv": "invoice", "adv": "advance", "mbl": "mobile", "phn": "phone",
    "elec": "electricity", "meds": "medicine", "doc": "doctor",
    "hosp": "hospital", "tks": "taka", "bdt": "taka", "tk": "taka",
    "rs": "taka", "amt": "amount", "govt": "government",
    "univ": "university", "sch": "school", "dept": "department",
    "khorochh": "khoroch", "bazaar": "bazar", "chaa": "cha",
}
# Never rewritten by abbreviation/phonetic steps: negation, future/modal,
# temporal and number words carry direction/amount semantics.
PROTECTED = {
    "na", "naa", "nai", "nei", "hoyni", "hoynai", "paini", "deyni",
    "dilona", "kinini", "painai", "denai", "hobena", "lagbena",
    "kinbo", "dibo", "pathabo", "hobe", "lagbe", "kinte", "dite",
    "kalke", "agamikal", "porshu", "gotokal", "ajke", "ekhon",
    "not", "never", "no", "didnt", "didn't", "havent", "haven't",
    "will", "tomorrow", "yesterday", "sare", "arai", "dedh", "paune",
    "না", "নেই", "হয়নি", "পাইনি", "দেইনি", "কিনিনি", "হবেনা",
    "কিনবো", "দিবো", "পাঠাবো", "হবে", "লাগবে", "কালকে", "আগামীকাল",
    "পরশু", "গতকাল", "আজকে", "এখন", "সাড়ে", "আড়াই", "দেড়", "পৌনে",
}
NEGATION = {"na", "naa", "nai", "nei", "hoyni", "hoynai", "paini", "deyni",
            "dilona", "kinini", "painai", "hobena", "lagbena", "not",
            "never", "didnt", "didn't", "havent", "haven't",
            "না", "নেই", "হয়নি", "পাইনি", "দেইনি", "কিনিনি", "হবেনা"}
FUTURE = {"kinbo", "dibo", "pathabo", "hobe", "lagbe", "agamikal",
          "will", "tomorrow", "কিনবো", "দিবো", "পাঠাবো", "হবে",
          "লাগবে", "আগামীকাল"}

# --- amount words -----------------------------------------------------------
_UNITS_BL = {"ek": 1, "dui": 2, "tin": 3, "char": 4, "pach": 5, "panch": 5,
             "chhoy": 6, "choi": 6, "shat": 7, "saat": 7, "aat": 8, "at": 8,
             "noy": 9, "dosh": 10, "egaro": 11, "baro": 12, "tero": 13,
             "chouddo": 14, "ponero": 15, "sholo": 16, "sotero": 17,
             "atharo": 18, "unish": 19, "bish": 20, "trish": 30,
             "challish": 40, "ponchash": 50, "shait": 60, "sottor": 70,
             "ashi": 80, "nobboi": 90}
_UNITS_BN = {"এক": 1, "দুই": 2, "তিন": 3, "চার": 4, "পাঁচ": 5, "ছয়": 6,
             "সাত": 7, "আট": 8, "নয়": 9, "দশ": 10, "এগারো": 11, "বারো": 12,
             "তেরো": 13, "চৌদ্দ": 14, "পনেরো": 15, "ষোল": 16, "সতেরো": 17,
             "আঠারো": 18, "উনিশ": 19, "বিশ": 20, "ত্রিশ": 30, "চল্লিশ": 40,
             "পঞ্চাশ": 50, "ষাট": 60, "সত্তর": 70, "আশি": 80, "নব্বই": 90}
_UNITS_EN = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
             "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11,
             "twelve": 12, "fifteen": 15, "twenty": 20, "thirty": 30,
             "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70,
             "eighty": 80, "ninety": 90}
UNITS = {**_UNITS_BL, **_UNITS_BN, **_UNITS_EN}
MULTIPLIERS = {"sho": 100, "shata": 100, "shoto": 100, "শো": 100, "শত": 100,
               "hajar": 1000, "hazar": 1000, "হাজার": 1000,
               "lakh": 100000, "lac": 100000, "লাখ": 100000,
               "koti": 10000000, "কোটি": 10000000, "crore": 10000000,
               "hundred": 100, "thousand": 1000, "million": 1000000}
FRACTION_PREFIX = {"arai": 2.5, "dedh": 1.5, "আড়াই": 2.5, "দেড়": 1.5}
HALF_PREFIX = {"sare", "সাড়ে"}          # sare tin hajar = 3500
QUARTER_LESS = {"paune", "পৌনে"}        # paune tinsho = 275
CURRENCY_WORDS = {"taka", "tk", "tks", "bdt", "টাকা", "টাকার", "টাকায়"}

# compound amount token: pachsho / duihajar / পাঁচশো / 5sho / 2hajar
_COMPOUND_RE = re.compile(
    r"^(\d+(?:\.\d+)?|" + "|".join(sorted(UNITS, key=len, reverse=True)) +
    r")(" + "|".join(sorted(MULTIPLIERS, key=len, reverse=True)) + r")$")

_DIGIT_MAP = {}
for _base in (0x09E6, 0x0966, 0x0660, 0x06F0):  # Bangla, Devanagari, Arabic-Indic x2
    for _i in range(10):
        _DIGIT_MAP[chr(_base + _i)] = str(_i)
_DIGIT_TABLE = str.maketrans(_DIGIT_MAP)
_STRIP = dict.fromkeys([0x200B,0x200C,0x200D,0xFEFF,0x202A,0x202B,0x202C,0x202D,0x202E,0x2060,0x0640], None)
_BN_RE = re.compile("[\u0980-\u09ff]")
_LATIN_RE = re.compile(r"[A-Za-z]")


@dataclass
class Amount:
    value: float
    raw: str
    kind: str                      # digit | word | digit_unit | k_suffix
    flags: list = field(default_factory=list)


@dataclass
class NormResult:
    text: str
    original: str
    tier: str
    transforms: list = field(default_factory=list)
    flags: set = field(default_factory=set)
    amounts: list = field(default_factory=list)
    unknown_ratio: float = 0.0
    content_tokens: list = field(default_factory=list)

    @property
    def amount_present(self) -> bool:
        return any(not ({"phone_like", "id_like", "quantity"}
                        & set(a.flags)) for a in self.amounts)


def _fmt(v: float) -> str:
    return str(int(v)) if float(v).is_integer() else ("%g" % v)


def _unicode_clean(text: str, flags: set) -> str:
    t = unicodedata.normalize("NFKC", text)
    t = t.translate(_STRIP)
    t = unicodedata.normalize("NFC", t)   # recompose য়/ড়/ো/ৌ
    out = []
    for ch in t:
        if ord(ch) >= 0x1F000 or 0x2600 <= ord(ch) <= 0x27BF or ord(ch) == 0xFE0F:
            flags.add("emoji")
            out.append(" ")
        else:
            out.append(ch)
    return "".join(out).translate(_DIGIT_TABLE)


def _currency_forms(t: str) -> str:
    t = re.sub(r"৳\s*(\d[\d,]*(?:\.\d+)?)", r"\1 taka", t)
    t = re.sub(r"(\d[\d,]*(?:\.\d+)?)\s*/[-=]", r"\1 taka", t)
    t = re.sub(r"(\d[\d,]*(?:\.\d+)?)(taka|tk|bdt)\b", r"\1 \2", t, flags=re.I)
    t = re.sub(r"(\d[\d,]*(?:\.\d+)?)(টাকা|টাকার|টাকায়)", r"\1 \2", t)
    return t


def _amount_phrases(tokens: list, transforms: list) -> list:
    """Replace amount-word phrases with digit tokens. Returns new tokens."""
    out, i, n = [], 0, len(tokens)
    while i < n:
        tok = tokens[i]
        low = tok.lower().strip(".,!?")
        # 5k / 1.5k (not 5kg)
        m = re.fullmatch(r"(\d+(?:\.\d+)?)k", low)
        if m:
            out.append(_fmt(float(m.group(1)) * 1000))
            transforms.append(f"{tok}->amount")
            i += 1
            continue
        # compound token pachsho / 5sho / পাঁচশো
        m = _COMPOUND_RE.match(low)
        if m:
            base = float(m.group(1)) if m.group(1)[0].isdigit() \
                else UNITS[m.group(1)]
            total = base * MULTIPLIERS[m.group(2)]
            last, j = total, i + 1
            while j < n:  # charsho ponchash taka = 450 (descending only)
                w = tokens[j].lower().strip(".,!?")
                mm = _COMPOUND_RE.match(w)
                if mm:
                    b = float(mm.group(1)) if mm.group(1)[0].isdigit() \
                        else UNITS[mm.group(1)]
                    comp = b * MULTIPLIERS[mm.group(2)]
                    if comp >= last:
                        break
                    total += comp; last = comp; j += 1
                elif w in UNITS and j + 1 < n and tokens[j + 1].lower() \
                        .strip(".,!?") in set(MULTIPLIERS) | CURRENCY_WORDS:
                    nxt = tokens[j + 1].lower().strip(".,!?")
                    comp = UNITS[w] * MULTIPLIERS.get(nxt, 1)
                    if comp >= last:
                        break
                    total += comp; last = comp
                    j += 2 if nxt in MULTIPLIERS else 1
                    if nxt in CURRENCY_WORDS:
                        break
                else:
                    break
            out.append(_fmt(total))
            transforms.append(" ".join(tokens[i:j]) + "->amount")
            i = j
            continue
        # phrase: [sare|paune] (unit|fraction) multiplier [unit multiplier]*
        j, total, used_mult, ok = i, 0.0, False, False
        sign_half = 0.0
        if low in HALF_PREFIX and j + 1 < n:
            sign_half, j = 0.5, j + 1
        elif low in QUARTER_LESS and j + 1 < n:
            sign_half, j = -0.25, j + 1
        while j < n:
            w = tokens[j].lower().strip(".,!?")
            if w in FRACTION_PREFIX and j + 1 < n and \
                    tokens[j + 1].lower().strip(".,!?") in MULTIPLIERS:
                total += FRACTION_PREFIX[w] * \
                    MULTIPLIERS[tokens[j + 1].lower().strip(".,!?")]
                used_mult, ok, j = True, True, j + 2
            elif w in UNITS and j + 1 < n and \
                    tokens[j + 1].lower().strip(".,!?") in MULTIPLIERS:
                total += (UNITS[w] + sign_half) * \
                    MULTIPLIERS[tokens[j + 1].lower().strip(".,!?")]
                sign_half, used_mult, ok, j = 0.0, True, True, j + 2
            elif ok and _COMPOUND_RE.match(w):
                mm = _COMPOUND_RE.match(w)
                b = float(mm.group(1)) if mm.group(1)[0].isdigit() \
                    else UNITS[mm.group(1)]
                comp = b * MULTIPLIERS[mm.group(2)]
                if comp >= total:
                    break
                total += comp; j += 1
            elif w in UNITS and ok and j + 1 < n and \
                    tokens[j + 1].lower().strip(".,!?") in CURRENCY_WORDS:
                total += UNITS[w]
                j += 1
                break
            else:
                break
        if ok and used_mult:
            out.append(_fmt(total))
            transforms.append(" ".join(tokens[i:j]) + "->amount")
            i = j
            continue
        # bare unit + currency: pach taka -> 5 taka
        if low in UNITS and i + 1 < n and \
                tokens[i + 1].lower().strip(".,!?") in CURRENCY_WORDS:
            out.append(_fmt(UNITS[low]))
            transforms.append(f"{tok}->amount")
            i += 1
            continue
        out.append(tok)
        i += 1
    return out


def latin_fold(w: str) -> str:
    w = w.lower()
    for a, b in [("ph", "f"), ("sh", "s"), ("ch", "c"), ("kh", "k"),
                 ("gh", "g"), ("bh", "b"), ("th", "t"), ("dh", "d"),
                 ("jh", "j"), ("z", "j"), ("v", "b"), ("ee", "i"),
                 ("oo", "u"), ("aa", "a"), ("y", "i")]:
        w = w.replace(a, b)
    return re.sub(r"(.)\1+", r"\1", w)


def _skeleton(w: str) -> str:
    return re.sub(r"[aeiou]", "", latin_fold(w))


def bn_fold(w: str, strip_matra: bool = False) -> str:
    for a, b in [("ী", "ি"), ("ঈ", "ই"), ("ূ", "ু"), ("ঊ", "উ"),
                 ("ৈ", "ে"), ("ঐ", "এ"), ("ৌ", "ো"), ("ঔ", "ও"),
                 ("ঁ", "ং"), ("য়", "য"), ("ড়", "র"), ("ঢ়", "র"),
                 ("শ", "স"), ("ষ", "স"), ("ণ", "ন"), ("ট", "ত"),
                 ("ড", "দ"), ("্", "")]:
        w = w.replace(a, b)
    w = w.replace("়", "")
    if strip_matra:
        w = re.sub(r"[ািুেো]", "", w)
    return w


def _index(vocab, keyfn):
    idx = {}
    for w in vocab:
        idx.setdefault(keyfn(w), set()).add(w)
    return idx


_LATIN_FOLD = _index(LATIN_VOCAB, latin_fold)
_LATIN_SKEL = _index(LATIN_VOCAB, _skeleton)
_BN_FOLD = _index(BN_VOCAB, bn_fold)
_BN_FOLD_STRIP = _index(BN_VOCAB, lambda w: bn_fold(w, strip_matra=True))
KNOWN = LATIN_VOCAB | BN_VOCAB | set(EXPLICIT) | set(EXPLICIT.values()) | \
    set(ABBREV) | set(ABBREV.values()) | PROTECTED | set(UNITS) | \
    set(MULTIPLIERS) | set(BN_TO_BL) | set(BN_TO_BL.values()) | \
    set(BL_TO_BN) | CURRENCY_WORDS | {
        "the", "a", "an", "for", "to", "from", "on", "in", "of", "and",
        "my", "me", "i", "is", "was", "today", "please", "account",
        "quantity", "piece", "gram", "litre", "invoice", "advance",
        "mobile", "phone", "electricity", "government", "university",
        "school", "department", "ammur", "ammu", "abbu", "baba", "ma",
        "vai", "bhai", "bon", "wife", "husband", "mom", "mother",
        "father", "brother", "sister", "friend", "landlord",
        "আম্মু", "আব্বু", "মা", "বাবা", "ভাই", "বোন", "স্ত্রী"}


def _unique(idx, key):
    cands = idx.get(key, set())
    return next(iter(cands)) if len(cands) == 1 else None


_LATIN_SUFFIXES = ("gulo", "der", "ke", "er", "te", "ta", "ti", "e")
_BN_SUFFIXES = ("গুলো", "দের", "কে", "এর", "তে", "টা", "টি", "য়", "ে")


def _split_suffix(core: str):
    """bajare->bazar e, Rahimke->Rahim ke, বাজারে->বাজার এ (unknown tokens)."""
    low = core.lower()
    if low in KNOWN or core in KNOWN:
        return None
    if _BN_RE.search(core):
        for suf in _BN_SUFFIXES:
            if core.endswith(suf) and len(core) > len(suf) + 1:
                stem = core[:-len(suf)]
                if stem in BN_VOCAB or stem in BN_TO_BL:
                    return stem + " " + ("এ" if suf in ("ে", "য়") else suf)
        return None
    for suf in _LATIN_SUFFIXES:
        if low.endswith(suf) and len(low) > len(suf) + 2:
            stem = core[:-len(suf)]
            if stem.lower() in KNOWN or (suf in ("ke", "er")
                                         and stem[:1].isupper()):
                stem = EXPLICIT.get(stem.lower(),
                                    ABBREV.get(stem.lower(), stem))
                return stem + " " + suf
    return None


def _split_compound(core: str):
    low = core.lower()
    if low in KNOWN or len(low) < 7 or not low.isalpha():
        return None
    hits = [(low[:i], low[i:]) for i in range(3, len(low) - 2)
            if low[:i] in LATIN_VOCAB and low[i:] in LATIN_VOCAB]
    return hits[0][0] + " " + hits[0][1] if len(hits) == 1 else None


@lru_cache(maxsize=8192)
def _correct_word(core: str) -> str:
    low = core.lower()
    if low in PROTECTED or core in PROTECTED:
        return core
    if low in ABBREV:
        return ABBREV[low]
    if low in EXPLICIT:
        return EXPLICIT[low]
    if any(ch.isdigit() for ch in core) or len(core) < 3:
        return core
    split = _split_suffix(core) or _split_compound(core)
    if split:
        return split
    if _BN_RE.search(core):
        if core in BN_VOCAB:
            return core
        return (_unique(_BN_FOLD, bn_fold(core))
                or _unique(_BN_FOLD_STRIP, bn_fold(core, strip_matra=True))
                or core)
    if low in LATIN_VOCAB:
        return core
    hit = _unique(_LATIN_FOLD, latin_fold(low))
    if hit:
        return hit
    sk = _skeleton(low)
    if len(sk) >= 3 and len(low) >= 5:   # v1 used >=4: tin->in class harms
        hit = _unique(_LATIN_SKEL, sk)
        if hit and latin_fold(hit)[:1] == latin_fold(low)[:1] \
                and abs(len(hit) - len(low)) <= 1:
            return hit  # weather->water (len diff 2) must not fire
    return core          # NO edit-distance-1: see module docstring


def _explicit_only(text: str) -> str:
    prefix, body = "", text
    if body.startswith("[MODE=STORE] "):
        prefix, body = "[MODE=STORE] ", body[len("[MODE=STORE] "):]
    out = []
    for tok in body.split(" "):
        m = re.match(r"^([.,!?]*)(.*?)([.,!?]*)$", tok)
        lead, core, trail = m.groups()
        out.append(lead + EXPLICIT.get(core.lower(), core) + trail
                   if core else tok)
    return prefix + " ".join(out)


def parse_amounts(normalised: str, original: str = "") -> list:
    """Amount candidates in normalised text. Flags, never guesses:
    phone-like / range / negative numbers are flagged, not chosen."""
    amounts, flags = [], []
    src = original or normalised
    if re.search(r"\d\s*[-–]\s*\d", src) and \
            not re.search(r"\d\s*/[-=]", src):
        flags.append("range")
    if re.search(r"(?<![\w])-\s*\d", src):
        flags.append("negative")
    for m in re.finditer(r"\d[\d,]*(?:\.\d+)?", normalised):
        raw = m.group(0)
        digits = raw.replace(",", "").replace(".", "")
        aflags = []
        if re.fullmatch(r"01[3-9]\d{8}", digits):
            aflags.append("phone_like")
        elif len(digits) >= 10:
            aflags.append("id_like")
        elif "." in raw and len(raw.split(".")[1]) == 3 and \
                "," not in raw:
            aflags.append("decimal_or_thousands_ambiguous")
        tail = normalised[m.end():m.end() + 12].lower()
        if re.match(r"\s*(kg|g|gm|gram|km|litre|ltr|ta|ti|piece|pcs|"
                    r"dozen|packet|carton|bosta)\b", tail):
            aflags.append("quantity")
        amounts.append(Amount(float(raw.replace(",", "")), raw,
                              "digit", aflags))
    for f in flags:
        for a in amounts:
            if f not in a.flags:
                a.flags.append(f)
    return amounts


def analyse(text: str, tier: str = "full") -> NormResult:
    flags: set = set()
    transforms: list = []
    if tier == "explicit":
        out = _explicit_only(text)
        res = NormResult(out, text, tier)
        res.amounts = parse_amounts(out, text)
        _diagnostics(res)
        return res
    prefix, body = "", text
    if body.startswith("[MODE=STORE] "):
        prefix, body = "[MODE=STORE] ", body[len("[MODE=STORE] "):]
    body = _unicode_clean(body, flags)
    body = _currency_forms(body)
    body = re.sub(r"([.,!?;:])(?=[^\s\d])", r"\1 ", body)
    tokens = body.split()
    tokens = _amount_phrases(tokens, transforms)
    if tier == "full":
        bn_letters = len(_BN_RE.findall(body))
        latin_letters = len(_LATIN_RE.findall(body))
        if bn_letters and latin_letters:
            flags.add("mixed_script")
        out_tokens = []
        for tok in tokens:
            m = re.match(r"^([.,!?]*)(.*?)([.,!?]*)$", tok)
            lead, core, trail = m.groups()
            if not core:
                out_tokens.append(tok)
                continue
            if latin_letters >= bn_letters and core in BN_TO_BL:
                core = BN_TO_BL[core]
                transforms.append(f"{tok}->script_fold")
            elif bn_letters > latin_letters and core.lower() in BL_TO_BN:
                core = BL_TO_BN[core.lower()]
                transforms.append(f"{tok}->script_fold")
            fixed = _correct_word(core)
            if fixed != core:
                transforms.append(f"{core}->{fixed}")
            out_tokens.append(lead + fixed + trail)
        tokens = out_tokens
    out = prefix + " ".join(tokens)
    res = NormResult(out, text, tier, transforms, flags)
    res.amounts = parse_amounts(out, text)
    _diagnostics(res)
    return res


def _diagnostics(res: NormResult) -> None:
    body = res.text.replace("[MODE=STORE] ", "")
    toks = [t.strip(".,!?;:()[]").lower() for t in body.split()]
    toks = [t for t in toks if t]
    content = [t for t in toks if not re.fullmatch(r"\d[\d,]*(?:\.\d+)?", t)
               and t not in CURRENCY_WORDS]
    res.content_tokens = content
    unknown = [t for t in content if t not in KNOWN
               and not t[:1].isupper()]
    res.unknown_ratio = len(unknown) / len(content) if content else 0.0
    tokset = set(toks)
    if not toks:
        res.flags.add("empty")
    if tokset & NEGATION:
        res.flags.add("negation")
    if tokset & FUTURE:
        res.flags.add("future")
    if len(toks) > 25:
        res.flags.add("long")
    if re.search(r"https?://|www\.", res.original):
        res.flags.add("url")
    real = [a for a in res.amounts
            if not ({"phone_like", "id_like", "quantity"} & set(a.flags))]
    if len(real) > 1:
        res.flags.add("multi_amount")
    for a in res.amounts:
        res.flags.update(a.flags)
    if res.unknown_ratio >= 0.6 and len(content) >= 2:
        res.flags.add("unknown_high")


def normalize(text: str, tier: str = "full") -> str:
    return analyse(text, tier).text


if __name__ == "__main__":
    for s in ["bajar e khoroc 500 tk", "bajare pachsho taka khoroch",
              "bazar 5sho taka", "পাঁচশো টাকা বাজার", "duihajar taka beton",
              "arai hajar taka vara", "sare tin hajar taka",
              "taka paini", "kalke bazar kinbo 500 taka",
              "new shirt kinlam 800", "সাড়ে তিন হাজার টাকা",
              "500taka bazar", "৳500 bazar", "bkashe 500 pathalam",
              "Rahimke 500 dilam", "rickshawvara 80", "charsho ponchash taka",
              "dedh hajar taka", "আমার বিকাশে কত টাকা আছে"]:
        r = analyse(s)
        print(f"{s!r} -> {r.text!r} amounts={[a.value for a in r.amounts]} "
              f"flags={sorted(r.flags)}")
