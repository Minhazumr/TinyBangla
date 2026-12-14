#!/usr/bin/env python3
"""Store v8 augmentation: stock_out-vs-return negation + due/payment balance.

v7-B frontier (docs/STORE-V7.md): held-out stock_out 66.7% with every error
stock_out->return (damaged goods set aside, explicitly NOT returned, still
reads as return -- negation of return is not represented); held-out due
60.2% vs payment_received 95.4%; dev payment_received->due (320) the largest
single error. v8 therefore teaches, with the existing hashed word uni/bigram
features (no feature change, Kotlin parity kept):

  stock_out  damage/expiry/short/empty-shelf WITH explicit negated return:
             ferot pathano hoyni / ferot ney ni / refund pay ni / no refund,
             never sent back, would not take it back, nothing returned.
             The negated bigrams (ferot+na/ni/hoyni, not/no+return/refund)
             are the signal; the same words un-negated label return.
  return     goods actually go back and money actually moves back
             (ferot dilam/nilo/pelam, refund dilam) -- positive foil.
  due        goods out, money absent/future: hate aseni, nagad dey ni,
             baki roilo, paona barlo, payment still pending.
  payment    old balance settled, money in, no goods now: paona mitiye
             joma dilo, cash drawer e dhuklo, baki sesh / paona roilo na
             (negation of remaining debt = settled, contrast baki roilo).
  sell/purchase foils carry their own negations (baki rakhe ni, ferot na)
             so negation alone does not become a stock_out/due shortcut.

Pool is EXACTLY balanced across the 6 direction intents (v7 lesson:
single-axis pools rotate the confusion triangle). Contrastive groups share
item/customer/supplier/amount; only the direction/negation clause flips.

Contamination disclosure: frames designed after seeing which intent classes
failed on dev/held-out/unseen, so all three remain validation, not blind.
No dev/held-out/unseen/final-test template is copied and unseen-synonym
tokens (udhar, khata saf, on tick, ghureye, pocha, ...) are absent --
asserted in tests/test_store_v8.py.
"""
import random, sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from store_direction.cases import _row  # noqa: E402

INTENTS_V8 = ["due", "payment_received", "return", "stock_out", "sell",
              "purchase"]

# (axis, intent, lang, template); 5 per intent per lang, 6 intents = 90.
TEMPLATES_V8 = [
 # --- stock_out: negated return/refund, nobody on the other side ---
 ("return_vs_adjustment", "stock_out", "bl", "{item} {qty} noshto bole alada ghore rekhe dilam, ferot pathano hoyni, khoti bad"),
 ("return_vs_adjustment", "stock_out", "bl", "{item} bhanga berolo, {supp} ferot ney ni, dokanei pore roilo, {amt} takar loss"),
 ("return_vs_adjustment", "stock_out", "bl", "shelf e {item} ektao nei, stock sesh, kauke ferot deoyar bishoy na"),
 ("return_vs_adjustment", "stock_out", "bl", "{item} er meyad sesh {qty}, fele dilam, refund keu pay ni, kreta aseni"),
 ("return_vs_adjustment", "stock_out", "bl", "gune dekhlam {item} {qty} kom, hisab theke bad, taka ferot aseni karor kach theke"),
 ("return_vs_adjustment", "stock_out", "bn", "{item} {qty} নষ্ট বলে আলাদা ঘরে রেখে দিলাম, ফেরত পাঠানো হয়নি, ক্ষতি বাদ"),
 ("return_vs_adjustment", "stock_out", "bn", "{item} ভাঙা বেরোল, {supp} ফেরত নেয় নি, দোকানেই পড়ে রইল, {amt} টাকার লোকসান"),
 ("return_vs_adjustment", "stock_out", "bn", "তাকে {item} একটাও নেই, স্টক শেষ, কাউকে ফেরত দেওয়ার বিষয় না"),
 ("return_vs_adjustment", "stock_out", "bn", "{item} এর মেয়াদ শেষ {qty}, ফেলে দিলাম, রিফান্ড কেউ পায় নি, ক্রেতা আসেনি"),
 ("return_vs_adjustment", "stock_out", "bn", "গুনে দেখলাম {item} {qty} কম, হিসাব থেকে বাদ, টাকা ফেরত আসেনি কারো কাছ থেকে"),
 ("return_vs_adjustment", "stock_out", "en", "damaged {item} {qty} moved to the back room, never sent back, loss written off"),
 ("return_vs_adjustment", "stock_out", "en", "{item} came broken and {supp} would not take it back, {amt} loss stays with us"),
 ("return_vs_adjustment", "stock_out", "en", "no {item} left on the shelf at all, stock finished, nothing was returned"),
 ("return_vs_adjustment", "stock_out", "en", "expired {item} {qty} thrown out, no refund given and no buyer came"),
 ("return_vs_adjustment", "stock_out", "en", "counted {qty} fewer {item}, removed from stock, no money came back from anyone"),
 # --- return: goods back AND money back, un-negated ---
 ("return_vs_adjustment", "return", "bl", "{cust} kena {item} firiye anlo, {amt} taka ferot dilam hate hate"),
 ("refund_direction", "return", "bl", "{supp} kharap {item} ferot nilo, {amt} taka amake bujhiye dilo"),
 ("return_vs_adjustment", "return", "bl", "bikri kora {item} counter e fire aslo, {cust} ke {amt} taka refund dilam"),
 ("refund_direction", "return", "bl", "{item} ferot pathalam {supp} er kache, {amt} taka ferot pelam"),
 ("return_vs_adjustment", "return", "bl", "{cust} mal ferot diye {amt} taka niye gelo, {item} abar shelf e uthlo"),
 ("return_vs_adjustment", "return", "bn", "{cust} কেনা {item} ফিরিয়ে আনল, {amt} টাকা ফেরত দিলাম হাতে হাতে"),
 ("refund_direction", "return", "bn", "{supp} খারাপ {item} ফেরত নিল, {amt} টাকা আমাকে বুঝিয়ে দিলো"),
 ("return_vs_adjustment", "return", "bn", "বিক্রি করা {item} কাউন্টারে ফিরে আসল, {cust} কে {amt} টাকা রিফান্ড দিলাম"),
 ("refund_direction", "return", "bn", "{item} ফেরত পাঠালাম {supp} এর কাছে, {amt} টাকা ফেরত পেলাম"),
 ("return_vs_adjustment", "return", "bn", "{cust} মাল ফেরত দিয়ে {amt} টাকা নিয়ে গেল, {item} আবার তাকে উঠল"),
 ("return_vs_adjustment", "return", "en", "{cust} brought the bought {item} in again, I handed {amt} back"),
 ("refund_direction", "return", "en", "{supp} accepted the faulty {item} back and settled {amt} with me"),
 ("return_vs_adjustment", "return", "en", "the sold {item} is back on the counter, refunded {amt} to {cust}"),
 ("refund_direction", "return", "en", "sent {item} back to {supp} and received {amt} in return"),
 ("return_vs_adjustment", "return", "en", "{cust} gave the goods back and left with {amt}, {item} is on the shelf again"),
 # --- due: goods out, money absent / future ---
 ("due_created_vs_settled", "due", "bl", "{cust} {item} niye gelo, {amt} taka ekhono hate aseni, pore debe"),
 ("due_created_vs_settled", "due", "bl", "{cust} er name notun hisab khullam {amt} taka, {item} ajke nilo, nagad dey ni"),
 ("due_created_vs_settled", "due", "bl", "{item} gelo {cust} er hate, damer taka baki roilo {amt}, mas seshe uthbe"),
 ("due_created_vs_settled", "due", "bl", "{cust} mal tule nilo {item}, taka deoyar kotha agami soptahe, ajke kichu pelam na"),
 ("due_created_vs_settled", "due", "bl", "khata te {cust} er paona barlo {amt} taka, {item} niye gelo bakite"),
 ("due_created_vs_settled", "due", "bn", "{cust} {item} নিয়ে গেল, {amt} টাকা এখনো হাতে আসেনি, পরে দেবে"),
 ("due_created_vs_settled", "due", "bn", "{cust} এর নামে নতুন হিসাব খুললাম {amt} টাকা, {item} আজকে নিল, নগদ দেয় নি"),
 ("due_created_vs_settled", "due", "bn", "{item} গেল {cust} এর হাতে, দামের টাকা বাকি রইল {amt}, মাস শেষে উঠবে"),
 ("due_created_vs_settled", "due", "bn", "{cust} মাল তুলে নিল {item}, টাকা দেওয়ার কথা আগামী সপ্তাহে, আজকে কিছু পেলাম না"),
 ("due_created_vs_settled", "due", "bn", "খাতাতে {cust} এর পাওনা বাড়ল {amt} টাকা, {item} নিয়ে গেল বাকিতে"),
 ("due_created_vs_settled", "due", "en", "{cust} left with {item} and an open balance of {amt}, payment still pending"),
 ("due_created_vs_settled", "due", "en", "opened a fresh account for {cust} at {amt}, {item} taken today, no cash given"),
 ("due_created_vs_settled", "due", "en", "{item} went into {cust}'s hands, the {amt} price remains unpaid until month end"),
 ("due_created_vs_settled", "due", "en", "{cust} picked up {item} promising the money next week, I received nothing today"),
 ("due_created_vs_settled", "due", "en", "the ledger receivable from {cust} grew by {amt}, {item} taken on credit"),
 # --- payment_received: old balance settled, money in, no goods ---
 ("due_created_vs_settled", "payment_received", "bl", "{cust} purono paona mitiye {amt} taka joma dilo, ajke mal ney ni"),
 ("due_created_vs_settled", "payment_received", "bl", "cash drawer e {amt} taka dhuklo {cust} er ager hisab theke, notun bikri na"),
 ("due_created_vs_settled", "payment_received", "bl", "{cust} eshe ager bakir {amt} taka hate dilo, hisab ekdom sesh"),
 ("due_created_vs_settled", "payment_received", "bl", "{amt} taka uthlo {cust} er kach theke purono khata babod, {item} ney ni ajke"),
 ("due_created_vs_settled", "payment_received", "bl", "{cust} er baki ajke porishodh holo {amt} taka, paona ar roilo na"),
 ("due_created_vs_settled", "payment_received", "bn", "{cust} পুরনো পাওনা মিটিয়ে {amt} টাকা জমা দিলো, আজকে মাল নেয় নি"),
 ("due_created_vs_settled", "payment_received", "bn", "ক্যাশ ড্রয়ারে {amt} টাকা ঢুকল {cust} এর আগের হিসাব থেকে, নতুন বিক্রি না"),
 ("due_created_vs_settled", "payment_received", "bn", "{cust} এসে আগের বাকির {amt} টাকা হাতে দিলো, হিসাব একদম শেষ"),
 ("due_created_vs_settled", "payment_received", "bn", "{amt} টাকা উঠল {cust} এর কাছ থেকে পুরনো খাতা বাবদ, {item} নেয় নি আজকে"),
 ("due_created_vs_settled", "payment_received", "bn", "{cust} এর বাকি আজকে পরিশোধ হলো {amt} টাকা, পাওনা আর রইল না"),
 ("due_created_vs_settled", "payment_received", "en", "{cust} cleared the earlier receivable with {amt} deposited, took no goods today"),
 ("due_created_vs_settled", "payment_received", "en", "{amt} entered the cash drawer from {cust}'s old account, not a new sale"),
 ("due_created_vs_settled", "payment_received", "en", "{cust} came and handed over {amt} for the old balance, account fully closed"),
 ("due_created_vs_settled", "payment_received", "en", "collected {amt} from {cust} against the old ledger, no {item} taken today"),
 ("due_created_vs_settled", "payment_received", "en", "{cust}'s balance was settled today at {amt}, nothing remains owed"),
 # --- sell: goods out, money in now, negated credit (foil) ---
 ("cash_vs_credit", "sell", "bl", "{cust} {item} kine {amt} taka nagad dilo, baki rakhe ni"),
 ("cash_vs_credit", "sell", "bl", "{item} bikri holo {amt} takay, taka sathe sathe hate pelam, ferot na"),
 ("cash_vs_credit", "sell", "bl", "{cust} mal nilo ar dam bujhiye dilo {amt} taka, khata te uthlo na"),
 ("cash_vs_credit", "sell", "bl", "ajke {item} gelo {cust} er hate, {amt} taka cash e pelam"),
 ("cash_vs_credit", "sell", "bl", "{cust} {item} niye dam diye gelo {amt} taka, paona thaklo na"),
 ("cash_vs_credit", "sell", "bn", "{cust} {item} কিনে {amt} টাকা নগদ দিলো, বাকি রাখে নি"),
 ("cash_vs_credit", "sell", "bn", "{item} বিক্রি হলো {amt} টাকায়, টাকা সঙ্গে সঙ্গে হাতে পেলাম, ফেরত না"),
 ("cash_vs_credit", "sell", "bn", "{cust} মাল নিল আর দাম বুঝিয়ে দিলো {amt} টাকা, খাতাতে উঠল না"),
 ("cash_vs_credit", "sell", "bn", "আজকে {item} গেল {cust} এর হাতে, {amt} টাকা ক্যাশে পেলাম"),
 ("cash_vs_credit", "sell", "bn", "{cust} {item} নিয়ে দাম দিয়ে গেল {amt} টাকা, পাওনা থাকল না"),
 ("cash_vs_credit", "sell", "en", "{cust} bought {item} and paid {amt} cash, kept no balance"),
 ("cash_vs_credit", "sell", "en", "{item} sold for {amt}, money in hand at once, not a return"),
 ("cash_vs_credit", "sell", "en", "{cust} took the goods and settled the {amt} price, nothing entered the ledger"),
 ("cash_vs_credit", "sell", "en", "today {item} went to {cust} and {amt} came in as cash"),
 ("cash_vs_credit", "sell", "en", "{cust} left with {item} after paying the {amt} price, no receivable remains"),
 # --- purchase: goods in, money out, negated return/sale (foil) ---
 ("purchase_vs_stock", "purchase", "bl", "{supp} notun {item} pathalo, {amt} taka bill dilam, stock barlo, ferot na"),
 ("purchase_vs_stock", "purchase", "bl", "{supp} er kach theke {item} kinlam {amt} takay, godown e dhuklo"),
 ("purchase_vs_stock", "purchase", "bl", "dokane {item} er notun lot aslo, {supp} ke {amt} taka bujhiye dilam"),
 ("purchase_vs_stock", "purchase", "bl", "{supp} mal diye gelo {item}, damer {amt} taka hate dilam, bikri na eta"),
 ("purchase_vs_stock", "purchase", "bl", "{item} kinte {amt} taka gelo {supp} er kache, shelf e mal uthlo"),
 ("purchase_vs_stock", "purchase", "bn", "{supp} নতুন {item} পাঠাল, {amt} টাকা বিল দিলাম, স্টক বাড়ল, ফেরত না"),
 ("purchase_vs_stock", "purchase", "bn", "{supp} এর কাছ থেকে {item} কিনলাম {amt} টাকায়, গুদামে ঢুকল"),
 ("purchase_vs_stock", "purchase", "bn", "দোকানে {item} এর নতুন লট আসল, {supp} কে {amt} টাকা বুঝিয়ে দিলাম"),
 ("purchase_vs_stock", "purchase", "bn", "{supp} মাল দিয়ে গেল {item}, দামের {amt} টাকা হাতে দিলাম, বিক্রি না এটা"),
 ("purchase_vs_stock", "purchase", "bn", "{item} কিনতে {amt} টাকা গেল {supp} এর কাছে, তাকে মাল উঠল"),
 ("purchase_vs_stock", "purchase", "en", "{supp} sent fresh {item}, I paid the {amt} bill, stock rose, not a return"),
 ("purchase_vs_stock", "purchase", "en", "bought {item} from {supp} for {amt}, into the godown it went"),
 ("purchase_vs_stock", "purchase", "en", "a new lot of {item} reached the shop, {amt} settled with {supp}"),
 ("purchase_vs_stock", "purchase", "en", "{supp} delivered {item} and I handed him {amt}, this is not a sale"),
 ("purchase_vs_stock", "purchase", "en", "{amt} went to {supp} to buy {item}, goods up on the shelf"),
]

# Contrastive groups sharing slots; only direction/negation flips.
PAIRS_V8 = [
 ("bl", [("stock_out", "{item} noshto, ferot pathai ni, {amt} takar khoti bad dilam"),
         ("return", "{item} noshto bole {supp} ke ferot pathalam, {amt} taka ferot pelam"),
         ("sell", "{item} bhalo chilo, {cust} kine {amt} taka nagad dilo")]),
 ("bn", [("stock_out", "{item} নষ্ট, ফেরত পাঠাই নি, {amt} টাকার ক্ষতি বাদ দিলাম"),
         ("return", "{item} নষ্ট বলে {supp} কে ফেরত পাঠালাম, {amt} টাকা ফেরত পেলাম"),
         ("sell", "{item} ভালো ছিল, {cust} কিনে {amt} টাকা নগদ দিলো")]),
 ("en", [("stock_out", "{item} spoiled, did not send it back, wrote off {amt} loss"),
         ("return", "{item} spoiled so I sent it back to {supp}, got {amt} back"),
         ("sell", "{item} was fine, {cust} bought it and paid {amt} cash")]),
 ("bl", [("due", "{cust} {item} nilo, {amt} taka hate aseni, pore debe bollo"),
         ("payment_received", "{cust} {item} ney ni, ager hisaber {amt} taka hate dilo"),
         ("sell", "{cust} {item} nilo, {amt} taka hate dilo sathe sathe")]),
 ("bn", [("due", "{cust} {item} নিল, {amt} টাকা হাতে আসেনি, পরে দেবে বলল"),
         ("payment_received", "{cust} {item} নেয় নি, আগের হিসাবের {amt} টাকা হাতে দিলো"),
         ("sell", "{cust} {item} নিল, {amt} টাকা হাতে দিলো সঙ্গে সঙ্গে")]),
 ("en", [("due", "{cust} took {item}, the {amt} has not reached my hand, will pay later"),
         ("payment_received", "{cust} took no {item}, handed over {amt} for the old account"),
         ("sell", "{cust} took {item} and handed over {amt} at once")]),
 ("bl", [("stock_out", "{item} bhanga, kauke ferot dilam na, shelf theke soriye dilam"),
         ("return", "{item} bhanga bole {cust} ferot dilo, {amt} taka refund dilam"),
         ("purchase", "{item} notun aslo {supp} theke, {amt} taka diye kinlam")]),
 ("bn", [("stock_out", "{item} ভাঙা, কাউকে ফেরত দিলাম না, তাক থেকে সরিয়ে দিলাম"),
         ("return", "{item} ভাঙা বলে {cust} ফেরত দিলো, {amt} টাকা রিফান্ড দিলাম"),
         ("purchase", "{item} নতুন আসল {supp} থেকে, {amt} টাকা দিয়ে কিনলাম")]),
 ("en", [("stock_out", "{item} broken, gave it back to nobody, cleared it off the shelf"),
         ("return", "{item} broken so {cust} gave it back, I refunded {amt}"),
         ("purchase", "{item} arrived new from {supp}, bought it for {amt}")]),
 ("bl", [("due", "{cust} {item} niye gelo, {amt} taka paona roilo amar"),
         ("payment_received", "{cust} {amt} taka diye paona sesh korlo, mal nilo na"),
         ("purchase", "{supp} {item} diye gelo, {amt} taka take dilam")]),
 ("bn", [("due", "{cust} {item} নিয়ে গেল, {amt} টাকা পাওনা রইল আমার"),
         ("payment_received", "{cust} {amt} টাকা দিয়ে পাওনা শেষ করল, মাল নিল না"),
         ("purchase", "{supp} {item} দিয়ে গেল, {amt} টাকা তাকে দিলাম")]),
 ("en", [("due", "{cust} went off with {item}, {amt} remains receivable by me"),
         ("payment_received", "{cust} paid {amt} and finished the receivable, took no goods"),
         ("purchase", "{supp} delivered {item} and I gave him {amt}")]),
]


def _sources(intent):
    """(axis, lang, template) for one intent: templates + pair variants."""
    src = [(a, l, t) for a, i, l, t in TEMPLATES_V8 if i == intent]
    src += [("minimal_pair_v8", lang, t)
            for lang, variants in PAIRS_V8 for i, t in variants if i == intent]
    return src


def _pool(intents, n, seed):
    assert n % len(intents) == 0, (n, intents)
    rng = random.Random(seed); rows = []
    per = n // len(intents)
    for intent in intents:  # exact balance, no intent-prior shift
        src = _sources(intent)
        for _ in range(per):
            axis, lang, tmpl = rng.choice(src)
            rows.append(_row(rng, axis, intent, lang, tmpl))
    rng.shuffle(rows)
    return rows


def balanced_v8_rows(n=12000, seed=2029):
    """Exactly balanced across due/payment/return/stock_out/sell/purchase."""
    return _pool(INTENTS_V8, n, seed)


def negation_only_rows(n=12000, seed=2030):
    """Ablation: stock_out/return negation only, no due/payment balance."""
    return _pool(["stock_out", "return"], n, seed)
