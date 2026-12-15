#!/usr/bin/env python3
"""Store v7 augmentation: fix due/return/direction rotation from v6.

Root-cause hypothesis (docs/STORE-ROOT-CAUSE.md, round 3): the keyword-free
extra pool added in v6 round 3 contained only due/payment/sell templates
(9/6/3) and no return/stock_out rows, shifting the intent prior; held-out
return fell 70->47% and return_vs_adjustment 56->33% while due rose.
v7 therefore adds (a) return-vs-adjustment contrastive triples and
(b) a pool balanced exactly across due/payment_received/return/sell/
stock_out/purchase, teaching event structure rather than keywords:
  due     goods out, money absent/future (promise date, nothing taken)
  payment money in for an OLD account, no goods move now
  return  goods back to shop/supplier, money back the other way
  stock   damaged/expired/short, nobody refunded, no counterparty
  sell    goods out, money in now (foil for due/return)
  purchase goods in from supplier, money out (foil for supplier return)

Contamination disclosure: these frames were designed after seeing which
intent classes failed on dev/held-out/unseen, so all three are validation
sets for v7 selection, not blind tests. No held-out/unseen/dev/final-test
template is copied (asserted in tests/test_store_v7.py) and the unseen
synonym tokens (udhar, khata saf, on tick, ghureye, pocha, ...) are absent.
"""
import random, sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiments import train_store as S  # noqa: E402
from store_direction.cases import _row  # noqa: E402

# (axis, intent, lang, template); 4 per intent per lang, 6 intents = 72.
TEMPLATES_V7 = [
 # --- due: goods out, money absent / promised later ---
 ("due_created_vs_settled", "due", "bl", "{cust} {item} niye gelo ajke, taka deoyar tarikh dilo agami soptahe, {amt} taka baki thaklo"),
 ("due_created_vs_settled", "due", "bl", "{cust} ke {item} chere dilam, ek takao neoya hoyni, {amt} taka mas seshe debe bollo"),
 ("due_created_vs_settled", "due", "bl", "dokan theke {item} gelo {cust} er hate, dam {amt} taka ekhono utheni, pore asbe"),
 ("due_created_vs_settled", "due", "bl", "{cust} mal tule nilo {item}, hisabe {amt} taka likhe rakhlam, nagad kichu pelam na"),
 ("due_created_vs_settled", "due", "bn", "{cust} আজকে {item} নিয়ে গেল, টাকা দেওয়ার তারিখ দিল আগামী সপ্তাহে, {amt} টাকা বাকি থাকল"),
 ("due_created_vs_settled", "due", "bn", "{cust} কে {item} ছেড়ে দিলাম, এক টাকাও নেওয়া হয়নি, {amt} টাকা মাস শেষে দেবে বলল"),
 ("due_created_vs_settled", "due", "bn", "দোকান থেকে {item} গেল {cust} এর হাতে, দাম {amt} টাকা এখনো ওঠেনি, পরে আসবে"),
 ("due_created_vs_settled", "due", "bn", "{cust} মাল তুলে নিল {item}, হিসাবে {amt} টাকা লিখে রাখলাম, নগদ কিছু পেলাম না"),
 ("due_created_vs_settled", "due", "en", "{cust} took {item} today and promised the {amt} by next week, nothing paid yet"),
 ("due_created_vs_settled", "due", "en", "let {cust} leave with {item}, took no money at all, {amt} due at month end"),
 ("due_created_vs_settled", "due", "en", "{item} went out to {cust}, the {amt} price has not come in, it will follow later"),
 ("due_created_vs_settled", "due", "en", "{cust} picked up {item}, I noted {amt} in the book and received no cash"),
 # --- payment_received: old account settled, no goods now ---
 ("due_created_vs_settled", "payment_received", "bl", "{cust} purono hisab mitiye {amt} taka joma dilo, ajke kono mal ney ni"),
 ("due_created_vs_settled", "payment_received", "bl", "ager paona theke {amt} taka uthlo {cust} er kach theke, notun bikri hoyni"),
 ("due_created_vs_settled", "payment_received", "bl", "{cust} eshe {amt} taka hate dilo, ager baki ekdom sesh, {item} ney ni"),
 ("due_created_vs_settled", "payment_received", "bl", "{cust} er purono hisab ajke mitlo, {amt} taka joma porlo cash box e"),
 ("due_created_vs_settled", "payment_received", "bn", "{cust} পুরনো হিসাব মিটিয়ে {amt} টাকা জমা দিলো, আজকে কোনো মাল নেয় নি"),
 ("due_created_vs_settled", "payment_received", "bn", "আগের পাওনা থেকে {amt} টাকা উঠল {cust} এর কাছ থেকে, নতুন বিক্রি হয়নি"),
 ("due_created_vs_settled", "payment_received", "bn", "{cust} এসে {amt} টাকা হাতে দিলো, আগের বাকি একদম শেষ, {item} নেয় নি"),
 ("due_created_vs_settled", "payment_received", "bn", "{cust} এর পুরনো হিসাব আজকে মিটল, {amt} টাকা জমা পড়ল ক্যাশ বাক্সে"),
 ("due_created_vs_settled", "payment_received", "en", "{cust} settled the old account with {amt}, took no goods today"),
 ("due_created_vs_settled", "payment_received", "en", "collected {amt} of the earlier balance from {cust}, nothing was sold"),
 ("due_created_vs_settled", "payment_received", "en", "{cust} came in and handed over {amt}, the old balance is finished, no {item} taken"),
 ("due_created_vs_settled", "payment_received", "en", "the old account of {cust} is squared today, {amt} deposited in cash"),
 # --- return: goods back, money back the other way ---
 ("return_vs_adjustment", "return", "bl", "ager kena {item} {cust} counter e rekhe {amt} taka ferot niye gelo"),
 ("return_vs_adjustment", "return", "bl", "{cust} kena malta dokane joma diye damer {amt} taka bujhe nilo, {item} shelf e firlo"),
 ("refund_direction", "return", "bl", "bikri kora {item} fire aslo {cust} er kach theke, {amt} taka take diye dilam"),
 ("refund_direction", "return", "bl", "{supp} noshto {item} tule nilo, {amt} taka amake ferot dilo"),
 ("return_vs_adjustment", "return", "bn", "আগের কেনা {item} {cust} কাউন্টারে রেখে {amt} টাকা ফেরত নিয়ে গেল"),
 ("return_vs_adjustment", "return", "bn", "{cust} কেনা মালটা দোকানে জমা দিয়ে দামের {amt} টাকা বুঝে নিল, {item} তাকে ফিরল"),
 ("refund_direction", "return", "bn", "বিক্রি করা {item} ফিরে আসল {cust} এর কাছ থেকে, {amt} টাকা তাকে দিয়ে দিলাম"),
 ("refund_direction", "return", "bn", "{supp} নষ্ট {item} তুলে নিল, {amt} টাকা আমাকে ফেরত দিলো"),
 ("return_vs_adjustment", "return", "en", "{cust} left the earlier bought {item} on the counter and took {amt} back"),
 ("return_vs_adjustment", "return", "en", "{cust} handed the purchased goods back and collected the {amt} price, {item} back on the shelf"),
 ("refund_direction", "return", "en", "the sold {item} came back from {cust}, I handed him {amt}"),
 ("refund_direction", "return", "en", "{supp} collected the defective {item} and returned {amt} to me"),
 # --- stock_out: adjustment/loss, nobody refunded ---
 ("return_vs_adjustment", "stock_out", "bl", "bhanga {item} {qty} alada rakha holo, kauke refund deoya hoyni, khoti hisebe bad"),
 ("return_vs_adjustment", "stock_out", "bl", "{item} noshto berolo {qty}, fele deoya holo, kono kreta jorito na"),
 ("return_vs_adjustment", "stock_out", "bl", "stock milate giye {item} {qty} kom, hisab theke bad dilam, taka ferot jayni"),
 ("return_vs_adjustment", "stock_out", "bl", "{item} er meyad periye geche {qty}, shelf theke namiye fela holo, bikri o na ferot o na"),
 ("return_vs_adjustment", "stock_out", "bn", "ভাঙা {item} {qty} আলাদা রাখা হলো, কাউকে রিফান্ড দেওয়া হয়নি, ক্ষতি হিসেবে বাদ"),
 ("return_vs_adjustment", "stock_out", "bn", "{item} নষ্ট বেরোল {qty}, ফেলে দেওয়া হলো, কোনো ক্রেতা জড়িত না"),
 ("return_vs_adjustment", "stock_out", "bn", "স্টক মেলাতে গিয়ে {item} {qty} কম, হিসাব থেকে বাদ দিলাম, টাকা ফেরত যায়নি"),
 ("return_vs_adjustment", "stock_out", "bn", "{item} এর মেয়াদ পেরিয়ে গেছে {qty}, তাক থেকে নামিয়ে ফেলা হলো, বিক্রিও না ফেরতও না"),
 ("return_vs_adjustment", "stock_out", "en", "damaged {item} {qty} kept aside, nobody was refunded, booked as a loss"),
 ("return_vs_adjustment", "stock_out", "en", "{item} turned out spoiled {qty}, thrown away, no customer involved"),
 ("return_vs_adjustment", "stock_out", "en", "stock check found {item} {qty} short, removed from the books, no money went back"),
 ("return_vs_adjustment", "stock_out", "en", "{item} past its date {qty}, taken off the shelf, neither sold nor returned"),
 # --- sell: goods out, money in now (foil) ---
 ("cash_vs_credit", "sell", "bl", "{cust} {item} niye {amt} taka nagad diye gelo, bikri sesh"),
 ("cash_vs_credit", "sell", "bl", "{item} gelo {cust} er hate, damer {amt} taka sathe sathe hate pelam"),
 ("cash_vs_credit", "sell", "bl", "{cust} ke {item} dilam, {amt} taka hate hate bujhe pelam"),
 ("cash_vs_credit", "sell", "bl", "ajker bikri {item} {amt} taka, {cust} nagad diye gelo"),
 ("cash_vs_credit", "sell", "bn", "{cust} {item} নিয়ে {amt} টাকা নগদ দিয়ে গেল, বিক্রি শেষ"),
 ("cash_vs_credit", "sell", "bn", "{item} গেল {cust} এর হাতে, দামের {amt} টাকা সঙ্গে সঙ্গে হাতে পেলাম"),
 ("cash_vs_credit", "sell", "bn", "{cust} কে {item} দিলাম, {amt} টাকা হাতে হাতে বুঝে পেলাম"),
 ("cash_vs_credit", "sell", "bn", "আজকের বিক্রি {item} {amt} টাকা, {cust} নগদ দিয়ে গেল"),
 ("cash_vs_credit", "sell", "en", "{cust} took {item} and paid {amt} cash, sale done"),
 ("cash_vs_credit", "sell", "en", "{item} went to {cust} and the {amt} price reached my hand at once"),
 ("cash_vs_credit", "sell", "en", "gave {item} to {cust} and received the {amt} there and then"),
 ("cash_vs_credit", "sell", "en", "today's sale {item} for {amt}, {cust} paid cash and left"),
 # --- purchase: goods in from supplier, money out (foil) ---
 ("purchase_vs_stock", "purchase", "bl", "{supp} notun {item} diye gelo, {amt} taka take bujhiye dilam, stock barlo"),
 ("purchase_vs_stock", "purchase", "bl", "{supp} er kach theke {item} kinlam {amt} takay, godown e dhuklo"),
 ("purchase_vs_stock", "purchase", "bl", "{supp} mal pathalo {item}, bill er {amt} taka diye dilam"),
 ("purchase_vs_stock", "purchase", "bl", "dokane notun stock aslo {item}, {supp} ke {amt} taka deoya holo"),
 ("purchase_vs_stock", "purchase", "bn", "{supp} নতুন {item} দিয়ে গেল, {amt} টাকা তাকে বুঝিয়ে দিলাম, স্টক বাড়ল"),
 ("purchase_vs_stock", "purchase", "bn", "{supp} এর কাছ থেকে {item} কিনলাম {amt} টাকায়, গুদামে ঢুকল"),
 ("purchase_vs_stock", "purchase", "bn", "{supp} মাল পাঠাল {item}, বিলের {amt} টাকা দিয়ে দিলাম"),
 ("purchase_vs_stock", "purchase", "bn", "দোকানে নতুন স্টক আসল {item}, {supp} কে {amt} টাকা দেওয়া হলো"),
 ("purchase_vs_stock", "purchase", "en", "{supp} delivered fresh {item}, I paid him {amt}, stock went up"),
 ("purchase_vs_stock", "purchase", "en", "bought {item} from {supp} for {amt}, into the godown"),
 ("purchase_vs_stock", "purchase", "en", "{supp} sent {item}, I paid the {amt} bill"),
 ("purchase_vs_stock", "purchase", "en", "new stock arrived {item}, {amt} paid to {supp}"),
]

# Contrastive triples sharing item/customer/amount; only direction flips.
PAIRS_V7 = [
 ("bl", [("return", "{cust} kena {item} dokane rekhe {amt} taka ferot nilo"),
         ("stock_out", "{item} bhanga berolo, {amt} takar khoti bad dilam, kauke ferot deoya hoyni"),
         ("sell", "{cust} {item} kine {amt} taka nagad dilo")]),
 ("bn", [("return", "{cust} কেনা {item} দোকানে রেখে {amt} টাকা ফেরত নিল"),
         ("stock_out", "{item} ভাঙা বেরোল, {amt} টাকার ক্ষতি বাদ দিলাম, কাউকে ফেরত দেওয়া হয়নি"),
         ("sell", "{cust} {item} কিনে {amt} টাকা নগদ দিলো")]),
 ("en", [("return", "{cust} left the bought {item} at the shop and took {amt} back"),
         ("stock_out", "{item} came out damaged, wrote off {amt} loss, nobody got a refund"),
         ("sell", "{cust} bought {item} and paid {amt} cash")]),
 ("bl", [("due", "{cust} {item} nilo, {amt} taka agami soptahe debe, ajke nagad dilo na"),
         ("payment_received", "{cust} ager hisaber {amt} taka dilo, ajke {item} nilo na"),
         ("sell", "{cust} {item} nilo ar {amt} taka nagad dilo")]),
 ("bn", [("due", "{cust} {item} নিল, {amt} টাকা আগামী সপ্তাহে দেবে, আজকে নগদ দিলো না"),
         ("payment_received", "{cust} আগের হিসাবের {amt} টাকা দিলো, আজকে {item} নিল না"),
         ("sell", "{cust} {item} নিল আর {amt} টাকা নগদ দিলো")]),
 ("en", [("due", "{cust} took {item}, will pay {amt} next week, gave no cash today"),
         ("payment_received", "{cust} paid {amt} of the old account, took no {item} today"),
         ("sell", "{cust} took {item} and paid {amt} cash")]),
 ("bl", [("return", "{supp} kharap {item} tule nilo, {amt} taka amake ferot dilo"),
         ("purchase", "{supp} notun {item} diye gelo, {amt} taka take dilam"),
         ("stock_out", "{item} noshto holo, {amt} takar mal bad dilam, {supp} ke ferot pathai ni")]),
 ("bn", [("return", "{supp} খারাপ {item} তুলে নিল, {amt} টাকা আমাকে ফেরত দিলো"),
         ("purchase", "{supp} নতুন {item} দিয়ে গেল, {amt} টাকা তাকে দিলাম"),
         ("stock_out", "{item} নষ্ট হলো, {amt} টাকার মাল বাদ দিলাম, {supp} কে ফেরত পাঠাই নি")]),
 ("en", [("return", "{supp} took back the faulty {item} and refunded me {amt}"),
         ("purchase", "{supp} delivered new {item} and I paid him {amt}"),
         ("stock_out", "{item} spoiled, wrote off {amt} of goods, sent nothing back to {supp}")]),
]

INTENTS_V7 = ["due", "payment_received", "return", "stock_out", "sell", "purchase"]


def _pair_rows(rng, lang, variants):
    cat = rng.choice(list(S.PRODUCTS)); item = rng.choice(S.PRODUCTS[cat][lang])
    cust = rng.choice(S.CUSTOMERS[lang]); supp = rng.choice(S.SUPPLIERS[lang])
    amt = rng.choice([100, 200, 350, 500, 800, 1000, 1500, 2000, 3000, 5000])
    rows = []
    for intent, tmpl in variants:
        c = ("due_account" if intent == "due" else
             "payment_account" if intent == "payment_received" else cat)
        rows.append({"text": "[MODE=STORE] " + tmpl.format(
                         item=item, amt=amt, cust=cust, supp=supp, qty="5 pcs"),
                     "lang": lang, "mode": "store", "intent": intent,
                     "category": c, "axis": "minimal_pair_v7", "template": tmpl})
    return rows


def balanced_rows(n=18000, seed=2027):
    """Near-balanced across the 6 direction intents (templates + pairs;
    measured 18k pool: due/payment/purchase ~2.7k, return/stock/sell ~3.3k,
    because triples over-represent the latter three)."""
    assert n % len(INTENTS_V7) == 0
    rng = random.Random(seed); rows = []
    by_intent = {}
    for axis, intent, lang, tmpl in TEMPLATES_V7:
        by_intent.setdefault(intent, []).append((axis, lang, tmpl))
    per = n // len(INTENTS_V7)
    # 70% template rows per intent, 30% from contrastive triples (each
    # triple contributes 1 row to 3 intents; counts stay near-balanced and
    # are asserted by the caller/tests, not assumed exact for pair part).
    n_tmpl = int(per * 0.7)
    for intent in INTENTS_V7:
        for _ in range(n_tmpl):
            axis, lang, tmpl = rng.choice(by_intent[intent])
            rows.append(_row(rng, axis, intent, lang, tmpl))
    while len(rows) < n:
        lang, variants = rng.choice(PAIRS_V7)
        rows.extend(_pair_rows(rng, lang, variants))
    rng.shuffle(rows); return rows[:n]


def return_adjustment_rows(n=12000, seed=2028):
    """Return-vs-adjustment contrast only: return/stock_out/sell/purchase
    triples (first and third PAIRS_V7 groups) + return/stock templates."""
    rng = random.Random(seed); rows = []
    groups = [p for i, p in enumerate(PAIRS_V7) if i < 3 or i >= 6]  # skip due group
    tmpl = [(a, i, l, t) for a, i, l, t in TEMPLATES_V7
            if i in ("return", "stock_out")]
    while len(rows) < int(n * 0.6):
        lang, variants = rng.choice(groups)
        rows.extend(_pair_rows(rng, lang, variants))
    while len(rows) < n:
        axis, intent, lang, t = rng.choice(tmpl)
        rows.append(_row(rng, axis, intent, lang, t))
    rng.shuffle(rows); return rows[:n]
