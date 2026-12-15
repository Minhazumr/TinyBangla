#!/usr/bin/env python3
"""Direction adversarial cases for store mode (synthetic, no user data).

Three disjoint template sets:
  AUG_TEMPLATES     - training augmentation frames (role-ordered, never shuffled)
  HELDOUT_TEMPLATES - regression frames; NEVER trained on. Same direction
                      vocabulary in different constructions + unseen names.
  UNSEEN_TEMPLATES  - synonym constructions absent from augmentation;
                      measures vocabulary generalisation, reported separately.
  AMBIGUOUS         - direction genuinely absent; expected behaviour is the
                      gate asking, not a forced intent.

Axes: sale_vs_payment, purchase_vs_stock, due_created_vs_settled,
return_vs_adjustment, cash_vs_credit, refund_direction, dilam_pelam_roles.
Category rule (existing ontology): due->due_account,
payment_received->payment_account, others->product/expense category.
"""
import random
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiments import train_store as S  # noqa: E402

# (axis, intent, lang, template)  slots: {item} {amt} {cust} {supp} {qty}
AUG_TEMPLATES = [
 # --- sell: goods out + money in now (cash) ---
 ("cash_vs_credit", "sell", "bl", "{cust} ke {item} dilam, nogod {amt} taka pelam"),
 ("cash_vs_credit", "sell", "bn", "{cust} কে {item} দিলাম, নগদ {amt} টাকা পেলাম"),
 ("cash_vs_credit", "sell", "en", "handed {item} to {cust}, got {amt} cash in return"),
 ("dilam_pelam_roles", "sell", "bl", "{cust} {item} nilo ar sathe sathe {amt} taka dilo"),
 ("dilam_pelam_roles", "sell", "bn", "{cust} {item} নিল আর সঙ্গে সঙ্গে {amt} টাকা দিলো"),
 ("dilam_pelam_roles", "sell", "en", "{cust} took {item} and paid {amt} on the spot"),
 ("sale_vs_payment", "sell", "bl", "ajker bikri {item}, hate pelam {amt} taka"),
 ("sale_vs_payment", "sell", "bn", "আজকের বিক্রি {item}, হাতে পেলাম {amt} টাকা"),
 ("sale_vs_payment", "sell", "en", "today's sale {item}, {amt} received at counter"),
 # --- due: goods out, money NOT in (credit created) ---
 ("cash_vs_credit", "due", "bl", "{cust} ke {item} dilam, {amt} taka baki roilo"),
 ("cash_vs_credit", "due", "bn", "{cust} কে {item} দিলাম, {amt} টাকা বাকি রইল"),
 ("cash_vs_credit", "due", "en", "handed {item} to {cust}, {amt} still owed by him"),
 ("due_created_vs_settled", "due", "bl", "{cust} bakite {item} nilo, pore {amt} taka debe"),
 ("due_created_vs_settled", "due", "bn", "{cust} বাকিতে {item} নিল, পরে {amt} টাকা দেবে"),
 ("due_created_vs_settled", "due", "en", "{cust} took {item} on credit, will pay {amt} later"),
 ("dilam_pelam_roles", "due", "bl", "{item} dilam {cust} ke, taka pelam na, {amt} paona"),
 ("dilam_pelam_roles", "due", "bn", "{item} দিলাম {cust} কে, টাকা পেলাম না, {amt} পাওনা"),
 ("dilam_pelam_roles", "due", "en", "gave {item} to {cust}, got no money, {amt} receivable"),
 # --- payment_received: old due settled, no goods move now ---
 ("due_created_vs_settled", "payment_received", "bl", "{cust} ager baki {amt} taka porishodh korlo"),
 ("due_created_vs_settled", "payment_received", "bn", "{cust} আগের বাকি {amt} টাকা পরিশোধ করল"),
 ("due_created_vs_settled", "payment_received", "en", "{cust} repaid the old due of {amt} today"),
 ("sale_vs_payment", "payment_received", "bl", "ager paona {amt} taka {cust} er kach theke pelam"),
 ("sale_vs_payment", "payment_received", "bn", "আগের পাওনা {amt} টাকা {cust} এর কাছ থেকে পেলাম"),
 ("sale_vs_payment", "payment_received", "en", "collected old receivable {amt} from {cust}, no goods sold"),
 ("dilam_pelam_roles", "payment_received", "bl", "{cust} baki shodh kore {amt} taka dilo, mal nilo na"),
 ("dilam_pelam_roles", "payment_received", "bn", "{cust} বাকি শোধ করে {amt} টাকা দিলো, মাল নিল না"),
 ("dilam_pelam_roles", "payment_received", "en", "{cust} cleared his tab with {amt}, took no goods"),
 # --- purchase: goods in from supplier, money out / payable ---
 ("purchase_vs_stock", "purchase", "bl", "{supp} er kach theke {item} kinlam, {amt} taka dilam"),
 ("purchase_vs_stock", "purchase", "bn", "{supp} এর কাছ থেকে {item} কিনলাম, {amt} টাকা দিলাম"),
 ("purchase_vs_stock", "purchase", "en", "bought {item} from {supp}, paid {amt} for the stock"),
 ("dilam_pelam_roles", "purchase", "bl", "{supp} mal dilo {item}, ami {amt} taka dilam"),
 ("dilam_pelam_roles", "purchase", "bn", "{supp} মাল দিলো {item}, আমি {amt} টাকা দিলাম"),
 ("dilam_pelam_roles", "purchase", "en", "{supp} delivered {item}, I paid him {amt}"),
 ("cash_vs_credit", "purchase", "bl", "{supp} theke {item} nilam, {amt} taka pore porishodh korbo"),
 ("cash_vs_credit", "purchase", "bn", "{supp} থেকে {item} নিলাম, {amt} টাকা পরে পরিশোধ করব"),
 ("cash_vs_credit", "purchase", "en", "took {item} from {supp}, will pay the {amt} invoice later"),
 # --- stock_out: adjustment/loss, no counterparty money ---
 ("purchase_vs_stock", "stock_out", "bl", "{qty} {item} nosto, fele dilam, bikri hobe na"),
 ("purchase_vs_stock", "stock_out", "bn", "{qty} {item} নষ্ট, ফেলে দিলাম, বিক্রি হবে না"),
 ("purchase_vs_stock", "stock_out", "en", "{qty} {item} spoiled, threw it away, unsellable"),
 ("return_vs_adjustment", "stock_out", "bl", "stock gune {item} kom pelam {qty}, hisab miliye bad dilam"),
 ("return_vs_adjustment", "stock_out", "bn", "স্টক গুনে {item} কম পেলাম {qty}, হিসাব মিলিয়ে বাদ দিলাম"),
 ("return_vs_adjustment", "stock_out", "en", "counted stock, {item} short by {qty}, wrote off the difference"),
 ("return_vs_adjustment", "stock_out", "bl", "{item} meyad sesh {qty}, dokan theke soriye dilam"),
 ("return_vs_adjustment", "stock_out", "bn", "{item} মেয়াদ শেষ {qty}, দোকান থেকে সরিয়ে দিলাম"),
 ("return_vs_adjustment", "stock_out", "en", "{item} expired {qty}, removed from shelves, no refund involved"),
 # --- return: goods come back / go back, refund either direction ---
 ("return_vs_adjustment", "return", "bl", "{cust} {item} ferot dilo, {amt} taka refund dilam"),
 ("return_vs_adjustment", "return", "bn", "{cust} {item} ফেরত দিলো, {amt} টাকা রিফান্ড দিলাম"),
 ("return_vs_adjustment", "return", "en", "{cust} brought {item} back, I refunded {amt}"),
 ("refund_direction", "return", "bl", "{supp} ke kharap {item} ferot pathalam, {amt} taka ferot pelam"),
 ("refund_direction", "return", "bn", "{supp} কে খারাপ {item} ফেরত পাঠালাম, {amt} টাকা ফেরত পেলাম"),
 ("refund_direction", "return", "en", "sent faulty {item} back to {supp}, got {amt} refund back"),
 ("refund_direction", "return", "bl", "bikri kora {item} kreta firiye anlo, taka ferot deoya holo {amt}"),
 ("refund_direction", "return", "bn", "বিক্রি করা {item} ক্রেতা ফিরিয়ে আনল, টাকা ফেরত দেওয়া হলো {amt}"),
 ("refund_direction", "return", "en", "sold {item} came back from buyer, {amt} handed back"),
 # --- store_expense: money out, no stock ---
 ("purchase_vs_stock", "store_expense", "bl", "dokaner {item} babod {amt} taka dilam, mal kinlam na"),
 ("purchase_vs_stock", "store_expense", "bn", "দোকানের {item} বাবদ {amt} টাকা দিলাম, মাল কিনলাম না"),
 ("purchase_vs_stock", "store_expense", "en", "paid {amt} for shop {item}, bought no stock"),
]

HELDOUT_TEMPLATES = [
 ("cash_vs_credit", "sell", "bl", "{amt} taka nogode hate niye {cust} ke {item} chere dilam"),
 ("cash_vs_credit", "sell", "bn", "{amt} টাকা নগদে হাতে নিয়ে {cust} কে {item} ছেড়ে দিলাম"),
 ("cash_vs_credit", "sell", "en", "{cust} left with {item} after putting {amt} cash on the counter"),
 ("sale_vs_payment", "sell", "bl", "counter e {item} gelo, cash box e {amt} taka uthlo sathe sathe"),
 ("sale_vs_payment", "sell", "bn", "কাউন্টারে {item} গেল, ক্যাশ বাক্সে {amt} টাকা উঠল সঙ্গে সঙ্গে"),
 ("sale_vs_payment", "sell", "en", "{item} crossed the counter and {amt} entered the till at once"),
 ("dilam_pelam_roles", "sell", "bl", "ami {item} dilam, {cust} damer {amt} taka diye gelo"),
 ("dilam_pelam_roles", "sell", "bn", "আমি {item} দিলাম, {cust} দামের {amt} টাকা দিয়ে গেল"),
 ("dilam_pelam_roles", "sell", "en", "I handed over {item}, {cust} left the {amt} price behind"),
 ("cash_vs_credit", "due", "bl", "{item} chere dilam {cust} ke, hate taka aslo na, {amt} khata te roilo"),
 ("cash_vs_credit", "due", "bn", "{item} ছেড়ে দিলাম {cust} কে, হাতে টাকা আসল না, {amt} খাতাতে রইল"),
 ("cash_vs_credit", "due", "en", "let {cust} take {item} with nothing paid, {amt} stays on his tab"),
 ("due_created_vs_settled", "due", "bl", "khata te uthlo {cust} er name {amt} taka, {item} ajke nilo"),
 ("due_created_vs_settled", "due", "bn", "খাতাতে উঠল {cust} এর নামে {amt} টাকা, {item} আজকে নিল"),
 ("due_created_vs_settled", "due", "en", "entered {amt} against {cust} in the ledger for {item} taken today"),
 ("dilam_pelam_roles", "due", "bl", "{cust} mal nilo {item}, bollo {amt} taka samner soptahe debe"),
 ("dilam_pelam_roles", "due", "bn", "{cust} মাল নিল {item}, বলল {amt} টাকা সামনের সপ্তাহে দেবে"),
 ("dilam_pelam_roles", "due", "en", "{cust} carried {item} away saying the {amt} comes next week"),
 ("due_created_vs_settled", "payment_received", "bl", "{cust} er khata ajke bondho, {amt} taka joma dilo"),
 ("due_created_vs_settled", "payment_received", "bn", "{cust} এর খাতা আজকে বন্ধ, {amt} টাকা জমা দিলো"),
 ("due_created_vs_settled", "payment_received", "en", "{cust}'s ledger page closed today with {amt} deposited"),
 ("sale_vs_payment", "payment_received", "bl", "notun bikri na, purono paona {amt} taka uthlo {cust} theke"),
 ("sale_vs_payment", "payment_received", "bn", "নতুন বিক্রি না, পুরনো পাওনা {amt} টাকা উঠল {cust} থেকে"),
 ("sale_vs_payment", "payment_received", "en", "not a new sale, the old {amt} receivable came in from {cust}"),
 ("dilam_pelam_roles", "payment_received", "bl", "{cust} hate {amt} taka diye bollo baki sesh"),
 ("dilam_pelam_roles", "payment_received", "bn", "{cust} হাতে {amt} টাকা দিয়ে বলল বাকি শেষ"),
 ("dilam_pelam_roles", "payment_received", "en", "{cust} put {amt} in my hand and said the balance is finished"),
 ("purchase_vs_stock", "purchase", "bl", "godown e notun {item} dhuklo, {supp} ke {amt} taka bujhiye dilam"),
 ("purchase_vs_stock", "purchase", "bn", "গুদামে নতুন {item} ঢুকল, {supp} কে {amt} টাকা বুঝিয়ে দিলাম"),
 ("purchase_vs_stock", "purchase", "en", "fresh {item} reached the godown, {amt} settled with {supp}"),
 ("dilam_pelam_roles", "purchase", "bl", "ami taka dilam {amt}, {supp} {item} diye gelo"),
 ("dilam_pelam_roles", "purchase", "bn", "আমি টাকা দিলাম {amt}, {supp} {item} দিয়ে গেল"),
 ("dilam_pelam_roles", "purchase", "en", "I gave the {amt}, {supp} left {item} behind"),
 ("cash_vs_credit", "purchase", "bl", "{supp} {item} diye gelo, bill er {amt} taka ekhono deoya hoyni"),
 ("cash_vs_credit", "purchase", "bn", "{supp} {item} দিয়ে গেল, বিলের {amt} টাকা এখনো দেওয়া হয়নি"),
 ("cash_vs_credit", "purchase", "en", "{supp} dropped {item} off, the {amt} bill is still unpaid by me"),
 ("purchase_vs_stock", "stock_out", "bl", "{item} {qty} ekdom sesh, tak faka pore ache"),
 ("purchase_vs_stock", "stock_out", "bn", "{item} {qty} একদম শেষ, তাক ফাঁকা পড়ে আছে"),
 ("purchase_vs_stock", "stock_out", "en", "{item} is completely finished, the shelf stands empty {qty}"),
 ("return_vs_adjustment", "stock_out", "bl", "bhanga {item} {qty} alada kore rekhe dilam, karor kache ferot na"),
 ("return_vs_adjustment", "stock_out", "bn", "ভাঙা {item} {qty} আলাদা করে রেখে দিলাম, কারো কাছে ফেরত না"),
 ("return_vs_adjustment", "stock_out", "en", "broken {item} {qty} set aside, not returned to anyone"),
 ("return_vs_adjustment", "stock_out", "bl", "hisabe {item} {qty} kom, khoti hisebe likhe rakhlam"),
 ("return_vs_adjustment", "stock_out", "bn", "হিসাবে {item} {qty} কম, ক্ষতি হিসেবে লিখে রাখলাম"),
 ("return_vs_adjustment", "stock_out", "en", "{item} count is {qty} short, booked as loss"),
 ("return_vs_adjustment", "return", "bl", "kena {item} {cust} abar dokane firiye diye {amt} taka niye gelo"),
 ("return_vs_adjustment", "return", "bn", "কেনা {item} {cust} আবার দোকানে ফিরিয়ে দিয়ে {amt} টাকা নিয়ে গেল"),
 ("return_vs_adjustment", "return", "en", "{cust} brought the bought {item} back to the shop and took {amt} away"),
 ("refund_direction", "return", "bl", "{supp} kharap mal ferot nilo {item}, damer {amt} taka amake dilo"),
 ("refund_direction", "return", "bn", "{supp} খারাপ মাল ফেরত নিল {item}, দামের {amt} টাকা আমাকে দিলো"),
 ("refund_direction", "return", "en", "{supp} took the faulty {item} back and gave me the {amt} price"),
 ("refund_direction", "return", "bl", "refund hisebe {cust} ke {amt} taka dilam, {item} dokane fire aslo"),
 ("refund_direction", "return", "bn", "রিফান্ড হিসেবে {cust} কে {amt} টাকা দিলাম, {item} দোকানে ফিরে আসল"),
 ("refund_direction", "return", "en", "as a refund I gave {cust} {amt} and {item} came back into the shop"),
 ("purchase_vs_stock", "store_expense", "bl", "mas seshe dokaner {item} er {amt} taka porishodh korlam"),
 ("purchase_vs_stock", "store_expense", "bn", "মাস শেষে দোকানের {item} এর {amt} টাকা পরিশোধ করলাম"),
 ("purchase_vs_stock", "store_expense", "en", "month end, settled the shop {item} bill of {amt}"),
]

# Synonyms deliberately absent from AUG_TEMPLATES (checked in tests by token).
UNSEEN_TEMPLATES = [
 ("due_created_vs_settled", "due", "bl", "{cust} udhar nilo {item}, {amt} taka jhuliye rakhlo"),
 ("due_created_vs_settled", "due", "bn", "{cust} উধার নিল {item}, {amt} টাকা ঝুলিয়ে রাখল"),
 ("due_created_vs_settled", "due", "en", "{cust} took {item} on tick, {amt} hanging unpaid"),
 ("due_created_vs_settled", "payment_received", "bl", "{cust} er khata saf, {amt} taka hate aslo"),
 ("due_created_vs_settled", "payment_received", "bn", "{cust} এর খাতা সাফ, {amt} টাকা হাতে আসল"),
 ("due_created_vs_settled", "payment_received", "en", "{cust}'s tab is wiped clean, {amt} in hand"),
 ("sale_vs_payment", "sell", "bl", "counter theke berolo {item}, nogod hate {amt}"),
 ("sale_vs_payment", "sell", "bn", "কাউন্টার থেকে বেরোল {item}, নগদ হাতে {amt}"),
 ("sale_vs_payment", "sell", "en", "{item} went over the counter, {amt} cash in hand"),
 ("purchase_vs_stock", "purchase", "bl", "paikari mal aslo {item}, chalan {amt} taka"),
 ("purchase_vs_stock", "purchase", "bn", "পাইকারি মাল আসল {item}, চালান {amt} টাকা"),
 ("purchase_vs_stock", "purchase", "en", "wholesale goods landed {item}, invoice {amt}"),
 ("return_vs_adjustment", "return", "bl", "kreta mal ghureye dilo {item}, {amt} taka ulto gelo"),
 ("return_vs_adjustment", "return", "bn", "ক্রেতা মাল ঘুরিয়ে দিলো {item}, {amt} টাকা উল্টো গেল"),
 ("return_vs_adjustment", "return", "en", "buyer reversed {item}, {amt} went back the other way"),
 ("return_vs_adjustment", "stock_out", "bl", "{item} {qty} pocha, dustbin e gelo"),
 ("return_vs_adjustment", "stock_out", "bn", "{item} {qty} পচা, ডাস্টবিনে গেল"),
 ("return_vs_adjustment", "stock_out", "en", "{item} {qty} rotten, went in the bin"),
]

AMBIGUOUS = [  # (lang, text template) direction absent -> gate must ask
 ("bl", "baki {amt} taka"), ("bn", "বাকি {amt} টাকা"), ("en", "due {amt}"),
 ("bl", "{cust} {amt} taka"), ("bn", "{cust} {amt} টাকা"), ("en", "{cust} {amt}"),
 ("bl", "refund {amt} taka"), ("bn", "রিফান্ড {amt} টাকা"), ("en", "refund {amt}"),
 ("bl", "{item} {amt} taka"), ("bn", "{item} {amt} টাকা"), ("en", "{item} {amt}"),
]

NEW_CUST = {"en": ["Sakib", "Tanvir", "a neighbour"], "bn": ["সাকিব", "তানভীর", "একজন প্রতিবেশী"],
            "bl": ["Sakib", "Tanvir", "ekjon protibeshi"]}
AMOUNTS = [80, 150, 250, 400, 650, 900, 1200, 1800, 2500, 4000, 7500, 12000]


def _row(rng, axis, intent, lang, tmpl, new_names=False):
    if intent == "store_expense":
        ci = rng.randrange(len(S.EXPENSE_CATS)); cat = S.EXPENSE_CATS[ci]
        item = S.EXPENSE_ITEMS[lang][ci]
    else:
        cat = rng.choice(list(S.PRODUCTS)); item = rng.choice(S.PRODUCTS[cat][lang])
        if intent == "due":
            cat = "due_account"
        elif intent == "payment_received":
            cat = "payment_account"
    cust_pool = NEW_CUST[lang] if new_names else S.CUSTOMERS[lang]
    text = tmpl.format(item=item, amt=rng.choice(AMOUNTS), cust=rng.choice(cust_pool),
                       supp=rng.choice(S.SUPPLIERS[lang]), qty=rng.choice(S.QTY[lang]))
    return {"text": "[MODE=STORE] " + text, "lang": lang, "mode": "store",
            "intent": intent, "category": cat, "axis": axis, "template": tmpl}


def generate(templates, per_template=12, seed=20261215, new_names=False):
    rng = random.Random(seed); rows = []
    for axis, intent, lang, tmpl in templates:
        for _ in range(per_template):
            rows.append(_row(rng, axis, intent, lang, tmpl, new_names))
    rng.shuffle(rows); return rows


def heldout_rows(per_template=12):
    return generate(HELDOUT_TEMPLATES, per_template, seed=11, new_names=True)


def unseen_rows(per_template=8):
    return generate(UNSEEN_TEMPLATES, per_template, seed=12, new_names=True)


def ambiguous_rows(per_template=6):
    rng = random.Random(13); rows = []
    for lang, tmpl in AMBIGUOUS:
        for _ in range(per_template):
            r = _row(rng, "ambiguous", "due", lang, tmpl, new_names=True)
            r["intent"] = None; r["category"] = None; rows.append(r)
    return rows
