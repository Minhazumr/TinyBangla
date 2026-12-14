#!/usr/bin/env python3
"""Hard-case dataset generator (synthetic, deterministic).

Splits are by phrasing family: every family id belongs to exactly one split
and its template string is used in no other split (asserted). Slot
vocabulary (family terms, common names, rails, items) overlaps across
splits by design -- the held-out axis is phrasing structure. Exception:
a few given names (Imran/Sharmin/Farid + Bangla forms) appear ONLY in test
families flagged heldout_names, to probe generic name extraction.

Label conventions (the disambiguation being tested):
- medicine/pharmacy item present -> expense/health, even with a family
  beneficiary and even when paid via bKash/Nagad/etc.
- bazar/grocery item present -> expense/groceries, same conditions.
- send/pathao/dilam + person (+ rail), no item -> transfer/transfer.
- "pathao ride" (the ride service) -> expense/transport, person=null.
- paid-for-item via a rail, no person -> expense, account=rail.
- person slot = beneficiary/payee/recipient as written; account slot =
  rail as written (source or via); null when not mentioned.
- নগদ as an account cue = Nagad rail; ক্যাশ / cash = cash.
"""
import json, os, random
from collections import Counter

OUT = os.path.dirname(os.path.abspath(__file__))

# (surface, canonical); held-out names kept separate, test only.
PERSONS = {
    "en": [("mom", "mom"), ("mother", "mom"), ("ma", "mom"), ("ammu", "mom"),
           ("baba", "baba"), ("father", "baba"), ("abbu", "baba"),
           ("vai", "vai"), ("brother", "vai"), ("bon", "bon"), ("sister", "bon"),
           ("wife", "wife"),
           ("Arif", "Arif"), ("Rahim", "Rahim"), ("Karim", "Karim"),
           ("Tanvir", "Tanvir"), ("Nusrat", "Nusrat"), ("Sakib", "Sakib"),
           ("Hasan", "Hasan"), ("Farhana", "Farhana")],
    "bl": [("ma", "mom"), ("ammu", "mom"), ("mom", "mom"), ("mother", "mom"),
           ("baba", "baba"), ("abbu", "baba"), ("vai", "vai"), ("bhai", "vai"),
           ("bon", "bon"), ("bou", "wife"),
           ("Arif", "Arif"), ("arif", "Arif"), ("Rahim", "Rahim"), ("rahim", "Rahim"),
           ("Karim", "Karim"), ("Tanvir", "Tanvir"), ("Nusrat", "Nusrat"),
           ("Sakib", "Sakib"), ("Hasan", "Hasan"), ("Farhana", "Farhana")],
    "bn": [("মা", "mom"), ("আম্মু", "mom"), ("আম্মা", "mom"),
           ("বাবা", "baba"), ("আব্বু", "baba"), ("ভাই", "vai"), ("বোন", "bon"),
           ("বউ", "wife"),
           ("আরিফ", "Arif"), ("রহিম", "Rahim"), ("করিম", "Karim"),
           ("তানভীর", "Tanvir"), ("নুসরাত", "Nusrat"), ("সাকিব", "Sakib"),
           ("হাসান", "Hasan"), ("ফারহানা", "Farhana")],
}
HELDOUT_PERSONS = {
    "en": [("Imran", "Imran"), ("Sharmin", "Sharmin"), ("Farid", "Farid")],
    "bl": [("Imran", "Imran"), ("imran", "Imran"), ("Sharmin", "Sharmin"),
           ("sharmin", "Sharmin"), ("Farid", "Farid")],
    "bn": [("ইমরান", "Imran"), ("শারমিন", "Sharmin"), ("ফরিদ", "Farid")],
}

# (surface, canonical, bangla-locative surface or None)
ACCOUNTS = {
    "en": [("bkash", "bKash"), ("bKash", "bKash"), ("nagad", "Nagad"),
           ("rocket", "Rocket"), ("bank", "bank"), ("cash", "cash")],
    "bl": [("bkash", "bKash"), ("bikash", "bKash"), ("nagad", "Nagad"),
           ("nogod", "Nagad"), ("rocket", "Rocket"), ("roket", "Rocket"),
           ("bank", "bank"), ("cash", "cash")],
    "bn": [("বিকাশ", "bKash"), ("নগদ", "Nagad"), ("রকেট", "Rocket"),
           ("ব্যাংক", "bank"), ("ক্যাশ", "cash")],
}
BN_LOC = {"বিকাশ": "বিকাশে", "নগদ": "নগদে", "রকেট": "রকেটে",
          "ব্যাংক": "ব্যাংকে", "ক্যাশ": "ক্যাশে"}

ITEMS = {
    "health": {
        "en": ["medicine", "pharmacy bill", "paracetamol", "insulin",
               "blood test", "doctor visit"],
        "bl": ["osudh", "oshudh", "medicine", "pharmacy", "paracetamol",
               "doctor dekhano"],
        "bn": ["ওষুধ", "ফার্মেসি", "প্যারাসিটামল", "ইনসুলিন", "রক্ত পরীক্ষা", "ডাক্তার"],
    },
    "groceries": {
        "en": ["rice", "vegetables", "fish", "bazar", "groceries", "milk", "eggs"],
        "bl": ["chal", "sobji", "mach", "bazar", "dudh", "dim", "alu"],
        "bn": ["চাল", "সবজি", "মাছ", "বাজার", "দুধ", "ডিম", "আলু"],
    },
}
AMOUNTS = [50, 80, 100, 120, 150, 200, 250, 300, 400, 450, 500, 600, 750,
           800, 1000, 1200, 1500, 2000, 2500, 3000, 5000]
BN_DIGITS = str.maketrans("0123456789", "০১২৩৪৫৬৭৮৯")

# family: (id, split, slice, lang, intent, category, template, opts)
# opts keys: item=health|groceries, person=True, account=True,
#            heldout=True (test only: mix held-out names), n=rows
F = []
def fam(fid, split, sl, lang, intent, cat, tpl, n, **opts):
    F.append(dict(id=fid, split=split, slice=sl, lang=lang, intent=intent,
                  category=cat, template=tpl, n=n, **opts))

# ---------------- TRAIN families ----------------
fam("tr_med_en_p", "train", "medicine_vs_grocery", "en", "expense", "health",
    "bought {item} for {person} {amt} taka", 30, item="health", person=True)
fam("tr_gro_en_p", "train", "medicine_vs_grocery", "en", "expense", "groceries",
    "bought {item} for {person} {amt} taka", 30, item="groceries", person=True)
fam("tr_med_bl_p", "train", "medicine_vs_grocery", "bl", "expense", "health",
    "{person} er jonno {item} kinlam {amt} taka", 30, item="health", person=True)
fam("tr_gro_bl_p", "train", "medicine_vs_grocery", "bl", "expense", "groceries",
    "{person} er jonno {item} kinlam {amt} taka", 30, item="groceries", person=True)
fam("tr_med_bn_p", "train", "medicine_vs_grocery", "bn", "expense", "health",
    "{person} এর জন্য {item} কিনলাম {amt} টাকা", 30, item="health", person=True)
fam("tr_gro_bn_p", "train", "medicine_vs_grocery", "bn", "expense", "groceries",
    "{person} এর জন্য {item} কিনলাম {amt} টাকা", 30, item="groceries", person=True)
fam("tr_med_en_a", "train", "medicine_vs_grocery", "en", "expense", "health",
    "paid {amt} taka for {item} via {acc}", 30, item="health", account=True)
fam("tr_gro_en_a", "train", "medicine_vs_grocery", "en", "expense", "groceries",
    "paid {amt} taka for {item} via {acc}", 30, item="groceries", account=True)
fam("tr_med_bl_a", "train", "medicine_vs_grocery", "bl", "expense", "health",
    "{item} kinte {acc} diye {amt} taka dilam", 30, item="health", account=True)
fam("tr_gro_bl_a", "train", "medicine_vs_grocery", "bl", "expense", "groceries",
    "{item} kinte {acc} diye {amt} taka dilam", 30, item="groceries", account=True)
fam("tr_med_bn_a", "train", "medicine_vs_grocery", "bn", "expense", "health",
    "{item} কিনতে {acc} দিয়ে {amt} টাকা দিলাম", 30, item="health", account=True)
fam("tr_gro_bn_a", "train", "medicine_vs_grocery", "bn", "expense", "groceries",
    "{item} কিনতে {acc} দিয়ে {amt} টাকা দিলাম", 30, item="groceries", account=True)
fam("tr_tr_en_pa", "train", "transfer_vs_expense", "en", "transfer", "transfer",
    "sent {amt} taka to {person} via {acc}", 30, person=True, account=True)
fam("tr_tr_bl_pa", "train", "transfer_vs_expense", "bl", "transfer", "transfer",
    "{person} ke {acc} e {amt} taka pathalam", 30, person=True, account=True)
fam("tr_tr_bn_pa", "train", "transfer_vs_expense", "bn", "transfer", "transfer",
    "{person}কে {acc_loc} {amt} টাকা পাঠালাম", 30, person=True, account=True)
fam("tr_tr_en_p", "train", "transfer_vs_expense", "en", "transfer", "transfer",
    "gave {amt} taka to {person}", 25, person=True)
fam("tr_tr_bl_p", "train", "transfer_vs_expense", "bl", "transfer", "transfer",
    "{person} ke {amt} taka dilam", 25, person=True)
fam("tr_tr_bn_p", "train", "transfer_vs_expense", "bn", "transfer", "transfer",
    "{person}কে {amt} টাকা দিলাম", 25, person=True)
fam("tr_tr_en_src", "train", "transfer_vs_expense", "en", "transfer", "transfer",
    "{amt} taka to {person} from {acc}", 25, person=True, account=True)
fam("tr_tr_bl_src", "train", "transfer_vs_expense", "bl", "transfer", "transfer",
    "{acc} theke {person} ke {amt} taka pathalam", 25, person=True, account=True)
fam("tr_tr_bn_src", "train", "transfer_vs_expense", "bn", "transfer", "transfer",
    "{acc} থেকে {person}কে {amt} টাকা পাঠালাম", 25, person=True, account=True)
fam("tr_cash_en", "train", "transfer_vs_expense", "en", "transfer", "transfer",
    "gave {person} {amt} taka cash", 20, person=True, account_fixed="cash")
fam("tr_cash_bl", "train", "transfer_vs_expense", "bl", "transfer", "transfer",
    "{person} ke cash {amt} taka dilam", 20, person=True, account_fixed="cash")
fam("tr_cash_bn", "train", "transfer_vs_expense", "bn", "transfer", "transfer",
    "{person}কে ক্যাশ {amt} টাকা দিলাম", 20, person=True, account_fixed="cash")
fam("tr_ride_en", "train", "transfer_vs_expense", "en", "expense", "transport",
    "pathao ride {amt} taka via {acc}", 20, account=True)
fam("tr_ride_bl", "train", "transfer_vs_expense", "bl", "expense", "transport",
    "pathao ride e {amt} taka gelo", 20)
fam("tr_ride_bn", "train", "transfer_vs_expense", "bn", "expense", "transport",
    "পাঠাও রাইডে {amt} টাকা গেল", 20)
fam("tr_med_en_bare", "train", "medicine_vs_grocery", "en", "expense", "health",
    "{item} {amt} taka", 20, item="health")
fam("tr_gro_bl_bare", "train", "medicine_vs_grocery", "bl", "expense", "groceries",
    "{item} {amt} taka", 20, item="groceries")
fam("tr_med_bn_bare", "train", "medicine_vs_grocery", "bn", "expense", "health",
    "{item} {amt} টাকা", 20, item="health")
fam("tr_med_bl_pa", "train", "medicine_vs_grocery", "bl", "expense", "health",
    "{person} er {item} {amt} taka {acc} e dilam", 25,
    item="health", person=True, account=True)
fam("tr_gro_bn_pa", "train", "medicine_vs_grocery", "bn", "expense", "groceries",
    "{person} এর {item} {amt} টাকা {acc_loc} দিলাম", 25,
    item="groceries", person=True, account=True)
fam("tr_gro_en_pa", "train", "medicine_vs_grocery", "en", "expense", "groceries",
    "{item} for {person} paid {amt} taka via {acc}", 25,
    item="groceries", person=True, account=True)

# ---------------- DEV families (unseen phrasing) ----------------
fam("dv_med_en_p", "dev", "medicine_vs_grocery", "en", "expense", "health",
    "{person} needs {item}, spent {amt} taka", 16, item="health", person=True)
fam("dv_gro_en_p", "dev", "medicine_vs_grocery", "en", "expense", "groceries",
    "{person} asked for {item}, spent {amt} taka", 16, item="groceries", person=True)
fam("dv_med_bl_p", "dev", "medicine_vs_grocery", "bl", "expense", "health",
    "{item} laglo {person} er, {amt} taka khoroch", 16, item="health", person=True)
fam("dv_gro_bl_p", "dev", "medicine_vs_grocery", "bl", "expense", "groceries",
    "{person} er jonno bazar theke {item} {amt} taka", 16,
    item="groceries", person=True)
fam("dv_med_bn_p", "dev", "medicine_vs_grocery", "bn", "expense", "health",
    "{person} এর {item} লাগলো, {amt} টাকা খরচ", 16, item="health", person=True)
fam("dv_gro_bn_p", "dev", "medicine_vs_grocery", "bn", "expense", "groceries",
    "{person} এর জন্য বাজার থেকে {item} {amt} টাকা", 16,
    item="groceries", person=True)
fam("dv_med_en_a", "dev", "medicine_vs_grocery", "en", "expense", "health",
    "{item} bill {amt} taka from {acc}", 16, item="health", account=True)
fam("dv_gro_bl_a", "dev", "medicine_vs_grocery", "bl", "expense", "groceries",
    "{item} er dam {acc} e dilam {amt} taka", 16, item="groceries", account=True)
fam("dv_med_bn_a", "dev", "medicine_vs_grocery", "bn", "expense", "health",
    "{item} এর দাম {acc_loc} দিলাম {amt} টাকা", 16, item="health", account=True)
fam("dv_tr_en_pa", "dev", "transfer_vs_expense", "en", "transfer", "transfer",
    "transfer {amt} taka to {person} on {acc}", 16, person=True, account=True)
fam("dv_tr_bl_pa", "dev", "transfer_vs_expense", "bl", "transfer", "transfer",
    "{acc} e pathiye dilam {person} ke {amt} taka", 16, person=True, account=True)
fam("dv_tr_bn_pa", "dev", "transfer_vs_expense", "bn", "transfer", "transfer",
    "{acc_loc} পাঠিয়ে দিলাম {person}কে {amt} টাকা", 16, person=True, account=True)
fam("dv_tr_en_p", "dev", "transfer_vs_expense", "en", "transfer", "transfer",
    "{person} got {amt} taka from me", 14, person=True)
fam("dv_tr_bl_p", "dev", "transfer_vs_expense", "bl", "transfer", "transfer",
    "{person} pelo amar theke {amt} taka", 14, person=True)
fam("dv_tr_bn_p", "dev", "transfer_vs_expense", "bn", "transfer", "transfer",
    "{person} পেল আমার থেকে {amt} টাকা", 14, person=True)
fam("dv_cash_en", "dev", "transfer_vs_expense", "en", "transfer", "transfer",
    "handed {person} {amt} taka in cash", 12, person=True, account_fixed="cash")
fam("dv_cash_bl", "dev", "transfer_vs_expense", "bl", "transfer", "transfer",
    "hate hate {person} ke {amt} taka cash dilam", 12,
    person=True, account_fixed="cash")
fam("dv_cash_bn", "dev", "transfer_vs_expense", "bn", "transfer", "transfer",
    "হাতে হাতে {person}কে {amt} টাকা ক্যাশ দিলাম", 12,
    person=True, account_fixed="cash")
fam("dv_ride_bl", "dev", "transfer_vs_expense", "bl", "expense", "transport",
    "pathao te uthlam, {amt} taka laglo", 12)
fam("dv_ride_bn", "dev", "transfer_vs_expense", "bn", "expense", "transport",
    "পাঠাওতে উঠলাম, {amt} টাকা লাগলো", 12)
fam("dv_med_bl_bare", "dev", "medicine_vs_grocery", "bl", "expense", "health",
    "ajke {item} babod {amt} taka gelo", 14, item="health")
fam("dv_gro_en_bare", "dev", "medicine_vs_grocery", "en", "expense", "groceries",
    "today {item} took {amt} taka", 14, item="groceries")
fam("dv_gro_bn_bare", "dev", "medicine_vs_grocery", "bn", "expense", "groceries",
    "আজকে {item} বাবদ {amt} টাকা গেল", 14, item="groceries")
fam("dv_med_en_pa", "dev", "medicine_vs_grocery", "en", "expense", "health",
    "{person} medicine {amt} taka paid via {acc}", 14,
    item=None, person=True, account=True)

# ---------------- TEST families (unseen phrasing) ----------------
fam("te_med_en_p", "test", "medicine_vs_grocery", "en", "expense", "health",
    "{item} for {person} {amt} taka", 20, item="health", person=True)
fam("te_gro_en_p", "test", "medicine_vs_grocery", "en", "expense", "groceries",
    "{item} for {person} {amt} taka", 20, item="groceries", person=True)
fam("te_med_en_short", "test", "medicine_vs_grocery", "en", "expense", "health",
    "{item} for {person}", 14, item="health", person=True, no_amt=True)
fam("te_med_bl_p", "test", "medicine_vs_grocery", "bl", "expense", "health",
    "{person} er osudh babod {amt} taka gelo", 20, item=None, person=True)
fam("te_gro_bl_p", "test", "medicine_vs_grocery", "bl", "expense", "groceries",
    "{person} er jonno {item} ante {amt} taka laglo", 20,
    item="groceries", person=True)
fam("te_med_bn_p", "test", "medicine_vs_grocery", "bn", "expense", "health",
    "{person} এর ওষুধ বাবদ {amt} টাকা গেল", 20, item=None, person=True)
fam("te_gro_bn_p", "test", "medicine_vs_grocery", "bn", "expense", "groceries",
    "{person} এর জন্য বাজারে {item} {amt} টাকা", 20, item="groceries", person=True)
fam("te_med_bl_pharm", "test", "medicine_vs_grocery", "bl", "expense", "health",
    "pharmacy theke {person} er medicine {amt} taka", 16,
    item=None, person=True)
fam("te_med_bn_pharm", "test", "medicine_vs_grocery", "bn", "expense", "health",
    "ফার্মেসি থেকে {person} এর ওষুধ {amt} টাকা", 16, item=None, person=True)
fam("te_med_en_a", "test", "medicine_vs_grocery", "en", "expense", "health",
    "medicine bill {amt} taka paid from {acc}", 18, item=None, account=True)
fam("te_gro_en_a", "test", "medicine_vs_grocery", "en", "expense", "groceries",
    "bazar bill {amt} taka paid from {acc}", 18, item=None, account=True)
fam("te_med_bl_a", "test", "medicine_vs_grocery", "bl", "expense", "health",
    "{item} er dam {amt} taka, {acc} e payment dilam", 18,
    item="health", account=True)
fam("te_gro_bl_a", "test", "medicine_vs_grocery", "bl", "expense", "groceries",
    "{item} er dam {amt} taka, {acc} e payment dilam", 18,
    item="groceries", account=True)
fam("te_med_bn_a", "test", "medicine_vs_grocery", "bn", "expense", "health",
    "{item} এর দাম {amt} টাকা, {acc_loc} পেমেন্ট দিলাম", 18,
    item="health", account=True)
fam("te_gro_bn_a", "test", "medicine_vs_grocery", "bn", "expense", "groceries",
    "{item} এর দাম {amt} টাকা, {acc_loc} পেমেন্ট দিলাম", 18,
    item="groceries", account=True)
fam("te_med_bl_pa", "test", "medicine_vs_grocery", "bl", "expense", "health",
    "{person} er {item} {acc} diye kinlam {amt} taka", 18,
    item="health", person=True, account=True)
fam("te_gro_bn_pa", "test", "medicine_vs_grocery", "bn", "expense", "groceries",
    "{person} এর {item} {acc} দিয়ে কিনলাম {amt} টাকা", 18,
    item="groceries", person=True, account=True)
fam("te_tr_en_pa", "test", "transfer_vs_expense", "en", "transfer", "transfer",
    "send {amt} taka to {person} in {acc}", 22, person=True, account=True)
fam("te_tr_en_pa_held", "test", "transfer_vs_expense", "en", "transfer", "transfer",
    "please send {amt} taka to {person} on {acc}", 12,
    person=True, account=True, heldout=True)
fam("te_tr_bl_pathao", "test", "transfer_vs_expense", "bl", "transfer", "transfer",
    "{acc} e {person} ke {amt} taka pathao", 22, person=True, account=True)
fam("te_tr_bl_pathao_held", "test", "transfer_vs_expense", "bl", "transfer",
    "transfer", "{person} ke {amt} taka pathao {acc} e", 12,
    person=True, account=True, heldout=True)
fam("te_tr_bn_pathao", "test", "transfer_vs_expense", "bn", "transfer", "transfer",
    "{acc_loc} {person}কে {amt} টাকা পাঠাও", 22, person=True, account=True)
fam("te_tr_bn_held", "test", "transfer_vs_expense", "bn", "transfer", "transfer",
    "{person}কে {amt} টাকা পাঠাও {acc} দিয়ে", 12,
    person=True, account=True, heldout=True)
fam("te_tr_bl_dilam", "test", "transfer_vs_expense", "bl", "transfer", "transfer",
    "dilam {person} ke {amt} taka {acc} e", 18, person=True, account=True)
fam("te_tr_bn_dilam", "test", "transfer_vs_expense", "bn", "transfer", "transfer",
    "{person}কে দিলাম {amt} টাকা {acc} দিয়ে", 18, person=True, account=True)
fam("te_tr_en_p", "test", "transfer_vs_expense", "en", "transfer", "transfer",
    "{person} received {amt} taka from me", 16, person=True)
fam("te_tr_bl_p", "test", "transfer_vs_expense", "bl", "transfer", "transfer",
    "{amt} taka gelo {person} er kache", 16, person=True)
fam("te_tr_bn_p", "test", "transfer_vs_expense", "bn", "transfer", "transfer",
    "{amt} টাকা গেল {person} এর কাছে", 16, person=True)
fam("te_cash_bl", "test", "transfer_vs_expense", "bl", "transfer", "transfer",
    "{person} ke cash e {amt} taka diye dilam", 12,
    person=True, account_fixed="cash")
fam("te_cash_bn", "test", "transfer_vs_expense", "bn", "transfer", "transfer",
    "{person}কে নগদ টাকা {amt} হাতে দিলাম", 12,
    person=True, account_fixed="cash", note="নগদ টাকা = cash here (ambiguous cue)")
fam("te_ride_bl", "test", "transfer_vs_expense", "bl", "expense", "transport",
    "pathao ride babod {amt} taka {acc} e dilam", 14, account=True)
fam("te_ride_bn", "test", "transfer_vs_expense", "bn", "expense", "transport",
    "পাঠাও রাইড বাবদ {amt} টাকা {acc_loc} দিলাম", 14, account=True)
fam("te_ride_en", "test", "transfer_vs_expense", "en", "expense", "transport",
    "paid {amt} taka for pathao ride via {acc}", 14, account=True)
fam("te_med_en_held", "test", "medicine_vs_grocery", "en", "expense", "health",
    "medicine for {person} cost {amt} taka", 12,
    item=None, person=True, heldout=True)
fam("te_gro_bl_bare", "test", "medicine_vs_grocery", "bl", "expense", "groceries",
    "bazar e {item} {amt} taka khoroch holo", 16, item="groceries")
fam("te_med_bn_bare", "test", "medicine_vs_grocery", "bn", "expense", "health",
    "ফার্মেসিতে ওষুধ {amt} টাকায় কিনেছি", 16, item=None)

fam("te_gro_en_pa", "test", "medicine_vs_grocery", "en", "expense", "groceries",
    "groceries for {person} {amt} taka on {acc}", 18,
    item=None, person=True, account=True)
fam("te_tr_en_wired", "test", "transfer_vs_expense", "en", "transfer", "transfer",
    "{amt} taka wired to {person} via {acc}", 18, person=True, account=True)

OWNER = [
    dict(text="Osudh for mom", lang="bl", intent="expense", category="health",
         person="mom", account=None, slice="medicine_vs_grocery",
         family="owner_verbatim_1", split="test", heldout_name=False),
    dict(text="Send 200 taka to Arif in bkash", lang="en", intent="transfer",
         category="transfer", person="Arif", account="bKash",
         slice="transfer_vs_expense", family="owner_verbatim_2",
         split="test", heldout_name=False),
]


def gen_family(f, rng, seen):
    rows, tries = [], 0
    while len(rows) < f["n"] and tries < f["n"] * 60:
        tries += 1
        person = account = None
        held = False
        vals = {}
        if f.get("person"):
            pool = list(PERSONS[f["lang"]])
            if f.get("heldout"):
                # held-out names dominate these families; known names mix in
                pool = HELDOUT_PERSONS[f["lang"]] * 3 + pool
            surf, person = rng.choice(pool)
            held = (surf, person) in HELDOUT_PERSONS[f["lang"]]
            vals["person"] = surf
        if f.get("account"):
            surf, account = rng.choice(ACCOUNTS[f["lang"]])
            vals["acc"] = surf
            vals["acc_loc"] = BN_LOC.get(surf, surf)
        if f.get("account_fixed"):
            account = f["account_fixed"]
        if f.get("item"):
            vals["item"] = rng.choice(ITEMS[f["item"]][f["lang"]])
        if not f.get("no_amt"):
            a = rng.choice(AMOUNTS)
            s = str(a)
            if f["lang"] == "bn" and rng.random() < 0.7:
                s = s.translate(BN_DIGITS)
            vals["amt"] = s
        text = f["template"].format(**vals)
        if text in seen:
            continue
        seen.add(text)
        row = dict(text=text, lang=f["lang"], intent=f["intent"],
                   category=f["category"], person=person, account=account,
                   slice=f["slice"], family=f["id"], split=f["split"],
                   heldout_name=held)
        if f.get("note"):
            row["note"] = f["note"]
        rows.append(row)
    if len(rows) < f["n"]:
        raise RuntimeError(f"family {f['id']}: only {len(rows)}/{f['n']} unique")
    return rows


def main():
    # phrasing-family split integrity: template+item-pool combos are the
    # family; a bare template may repeat across categories within a split
    # (contrast pairs) but never across splits.
    tpl_split = {}
    for f in F:
        prev = tpl_split.setdefault(f["template"], f["split"])
        assert prev == f["split"], (f["template"], prev, f["split"])
    assert len({f["id"] for f in F}) == len(F)
    rng = random.Random(20261214)
    seen = {r["text"] for r in OWNER}
    rows = []
    for f in F:
        rows += gen_family(f, rng, seen)
    rows += OWNER
    # no exact-text overlap anywhere (hence none across splits)
    assert len({r["text"] for r in rows}) == len(rows)
    rng.shuffle(rows)
    with open(os.path.join(OUT, "hard_cases.jsonl"), "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    for split in ("train", "dev", "test"):
        sub = [r for r in rows if r["split"] == split]
        with open(os.path.join(OUT, f"{split}.jsonl"), "w", encoding="utf-8") as fh:
            for r in sub:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(split, len(sub),
              dict(Counter(r["lang"] for r in sub)),
              dict(Counter(r["slice"] for r in sub)),
              dict(Counter(r["intent"] + "/" + r["category"] for r in sub)),
              "person_nonnull", sum(r["person"] is not None for r in sub),
              "account_nonnull", sum(r["account"] is not None for r in sub),
              "heldout_names", sum(r["heldout_name"] for r in sub))
    print("families", dict(Counter(f["split"] for f in F)), "total rows", len(rows))


if __name__ == "__main__":
    main()
