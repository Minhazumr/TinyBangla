#!/usr/bin/env python3
"""Independent DEV evaluation for the v2 tiny transaction models.

New template families only (diary/ledger notes, wallet lighter/heavier,
till/tab, shelf/godown constructions), disjoint from every template in
train.py / train_store.py / train_v2.py / train_v3.py (asserted against
all string literals in those files). Lexicons are reused from
train.py / train_store.py so the dev set measures phrasing
generalisation given known items, not item vocabulary.

Slices:
  main       - unambiguous, headline metrics
  ambiguous  - text truly lacks the info to determine the label;
               assigned label is arbitrary (one plausible reading),
               excluded from headline, reported separately
  unseen_item- dev templates + item words absent from the lexicons

Writes dev.jsonl.gz, results.json, REPORT.md in this directory only.
Does not modify any existing file. Deterministic (seed fixed).
"""
import ast, collections, gzip, json, os, random, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from experiments import train as P          # noqa: E402  lexicons + features()
from experiments import train_store as S    # noqa: E402  store lexicons

SEED = 20261214
LANGS = ["en", "bn", "bl"]
BN_DIGITS = str.maketrans("0123456789", "০১২৩৪৫৬৭৮৯")

# ---------------------------------------------------------------- templates
# (template, forced_category or None). Forced only for query/due/payment.
PERSONAL_T = {
 ("expense", "en"): [
  ("wallet is {amt} lighter after {item}", None),
  ("that {item} ran me {amt}", None),
  ("checkout total for {item} came to {amt}", None),
  ("note to self, {item} was {amt} this morning", None),
  ("my pocket took a {amt} hit from {item}", None),
  ("diary entry: {item}, out {amt}", None)],
 ("expense", "bn"): [
  ("মানিব্যাগ {amt} টাকা হালকা হলো {item} এর পর", None),
  ("নোট রাখলাম, সকালে {item} ছিল {amt} টাকা", None),
  ("{item} এর জন্য পকেটে {amt} টাকার ধাক্কা লাগল", None),
  ("ডায়েরিতে লিখলাম: {item}, বেরিয়ে গেল {amt} টাকা", None),
  ("কাউন্টারে {item} এর মোট উঠল {amt} টাকা", None),
  ("{item} নেওয়ার পর হাতে কমল {amt} টাকা", None)],
 ("expense", "bl"): [
  ("wallet {amt} taka halka holo {item} er por", None),
  ("note rakhlam, sokale {item} chilo {amt} taka", None),
  ("{item} er jonno pocket e {amt} takar dhakka laglo", None),
  ("diary te likhlam: {item}, beriye gelo {amt} taka", None),
  ("counter e {item} er mot uthlo {amt} taka", None),
  ("{item} neyar por hate komlo {amt} taka", None)],
 ("income", "en"): [
  ("wallet is {amt} heavier thanks to {item}", None),
  ("inflow alert: {item} added {amt}", None),
  ("{item} money showed up today, {amt}", None),
  ("diary entry: {item}, in {amt}", None),
  ("my savings grew by {amt} from {item}", None),
  ("landed in my account: {amt} of {item}", None)],
 ("income", "bn"): [
  ("মানিব্যাগ {amt} টাকা ভারী হলো {item} এর কল্যাণে", None),
  ("সঞ্চয়ে যোগ হলো {amt} টাকা, উৎস {item}", None),
  ("{item} এর টাকা আজ হাতে এলো, {amt} টাকা", None),
  ("ডায়েরিতে লিখলাম: {item}, ঢুকল {amt} টাকা", None),
  ("আমার জমা বাড়ল {amt} টাকা {item} থেকে", None),
  ("একাউন্টে এসে পড়ল {item} বাবদ {amt} টাকা", None)],
 ("income", "bl"): [
  ("wallet {amt} taka bhari holo {item} er kollane", None),
  ("sonchoye jog holo {amt} taka, utso {item}", None),
  ("{item} er taka aj hate elo, {amt} taka", None),
  ("diary te likhlam: {item}, dhuklo {amt} taka", None),
  ("amar joma barlo {amt} taka {item} theke", None),
  ("account e ese porlo {item} babod {amt} taka", None)],
 ("transfer", "en"): [
  ("{person} confirmed getting {amt} from my side", None),
  ("passed {amt} along to {person} this evening", None),
  ("via {acc}, {amt} reached {person} from me", None),
  ("diary entry: {amt} out to {person}", None),
  ("{person} now holds the {amt} I passed over", None),
  ("handover done: {person} has the {amt} from me", None)],
 ("transfer", "bn"): [
  ("{person} নিশ্চিত করেছে আমার পাঠানো {amt} টাকা পেয়েছে", None),
  ("সন্ধ্যায় {amt} টাকা এগিয়ে দিলাম {person} এর দিকে", None),
  ("{acc} দিয়ে আমার {amt} টাকা পৌঁছাল {person} এর কাছে", None),
  ("ডায়েরিতে লিখলাম: {person} এর দিকে বেরোল {amt} টাকা", None),
  ("আমার দেওয়া {amt} টাকা এখন {person} এর হাতে", None),
  ("হস্তান্তর সম্পন্ন: {person} পেল {amt} টাকা আমার কাছ থেকে", None)],
 ("transfer", "bl"): [
  ("{person} nishchit koreche amar pathano {amt} taka peyeche", None),
  ("sondhay {amt} taka egiye dilam {person} er dike", None),
  ("{acc} diye amar {amt} taka pouchalo {person} er kache", None),
  ("diary te likhlam: {person} er dike berolo {amt} taka", None),
  ("amar deoya {amt} taka ekhon {person} er hate", None),
  ("hostantor somponno: {person} pelo {amt} taka amar kach theke", None)],
 ("query", "en"): [
  ("any idea what remains in {acc}?", "balance_query"),
  ("remaining funds in {acc}, please tell me", "balance_query"),
  ("what is left in my {acc} right now?", "balance_query"),
  ("sum up what left my wallet this week", "spending_query"),
  ("weekly outflow total, please", "spending_query"),
  ("add up my outgoings for the month", "spending_query")],
 ("query", "bn"): [
  ("{acc} এ অবশিষ্ট কত আছে জানাও", "balance_query"),
  ("আমার {acc} এ বাকি টাকার পরিমাণ কত", "balance_query"),
  ("এখন {acc} এ পড়ে আছে কত টাকা", "balance_query"),
  ("এই সপ্তাহে মানিব্যাগ থেকে মোট কত বেরিয়েছে যোগ করে দাও", "spending_query"),
  ("সাপ্তাহিক বহির্গমন মোট কত", "spending_query"),
  ("মাসজুড়ে আমার ব্যয়ের যোগফল জানাও", "spending_query")],
 ("query", "bl"): [
  ("{acc} e oboshishto koto ache janao", "balance_query"),
  ("amar {acc} e baki takar poriman koto", "balance_query"),
  ("ekhon {acc} e pore ache koto taka", "balance_query"),
  ("ei soptahe wallet theke mot koto beriyeche jog kore dao", "spending_query"),
  ("saptahik bohirgomon mot koto", "spending_query"),
  ("masjure amar beyer jogfol janao", "spending_query")],
}

STORE_T = {
 ("sell", "en"): [
  ("counter cleared {qty} {item}, till up {amt}", None),
  ("a walk-in took {qty} {item}, cash drawer gained {amt}", None),
  ("shelf to customer: {item} {qty} for {amt}", None),
  ("ledger note: {qty} {item} left with a buyer, {amt} banked", None),
  ("{qty} {item} moved off the shelf today for {amt}", None),
  ("buyer walked away with {item} {qty} after paying {amt} at the counter", None)],
 ("sell", "bn"): [
  ("কাউন্টার থেকে {qty} {item} গেল, ক্যাশ বাক্সে উঠল {amt} টাকা", None),
  ("একজন ক্রেতা {qty} {item} নিয়ে গেল, ড্রয়ারে জমল {amt} টাকা", None),
  ("তাক থেকে ক্রেতার হাতে: {item} {qty}, দাম {amt} টাকা", None),
  ("খাতায় নোট: {qty} {item} ক্রেতার সঙ্গে গেল, {amt} টাকা জমা", None),
  ("আজ তাক থেকে সরল {qty} {item}, পাওয়া গেল {amt} টাকা", None),
  ("ক্রেতা কাউন্টারে {amt} টাকা দিয়ে {item} {qty} নিয়ে বেরিয়ে গেল", None)],
 ("sell", "bl"): [
  ("counter theke {qty} {item} gelo, cash box e uthlo {amt} taka", None),
  ("ekjon kreta {qty} {item} niye gelo, drawer e jomlo {amt} taka", None),
  ("tak theke kretar hate: {item} {qty}, dam {amt} taka", None),
  ("khatay note: {qty} {item} kretar songe gelo, {amt} taka joma", None),
  ("aj tak theke sorlo {qty} {item}, paoya gelo {amt} taka", None),
  ("kreta counter e {amt} taka diye {item} {qty} niye beriye gelo", None)],
 ("purchase", "en"): [
  ("godown received {qty} {item}, invoice settled {amt} with {supplier}", None),
  ("inbound delivery logged: {item} {qty}, payable {amt}", None),
  ("shelves restocked with {qty} {item} after paying {supplier} {amt}", None),
  ("ledger note: {item} {qty} arrived from {supplier}, bill paid {amt}", None),
  ("wholesale parcel opened: {qty} {item}, cost booked {amt}", None),
  ("stockroom intake {item} {qty} against {amt} to {supplier}", None)],
 ("purchase", "bn"): [
  ("গুদামে ঢুকল {qty} {item}, {supplier} কে চালান বাবদ {amt} টাকা মেটানো হলো", None),
  ("আগত ডেলিভারি লেখা হলো: {item} {qty}, পরিশোধযোগ্য {amt} টাকা", None),
  ("{supplier} কে {amt} টাকা দিয়ে তাকে উঠল {qty} {item}", None),
  ("খাতায় নোট: {supplier} থেকে এলো {item} {qty}, বিল মেটানো {amt} টাকা", None),
  ("পাইকারি পার্সেল খুললাম: {qty} {item}, খরচ লেখা হলো {amt} টাকা", None),
  ("স্টকরুমে জমা {item} {qty}, বিপরীতে {supplier} কে {amt} টাকা", None)],
 ("purchase", "bl"): [
  ("godown e dhuklo {qty} {item}, {supplier} ke chalan babod {amt} taka metano holo", None),
  ("agoto delivery lekha holo: {item} {qty}, porishodhjoggo {amt} taka", None),
  ("{supplier} ke {amt} taka diye tak e uthlo {qty} {item}", None),
  ("khatay note: {supplier} theke elo {item} {qty}, bill metano {amt} taka", None),
  ("paikari parcel khullam: {qty} {item}, khoroch lekha holo {amt} taka", None),
  ("stockroom e joma {item} {qty}, biporite {supplier} ke {amt} taka", None)],
 ("stock_out", "en"): [
  ("inventory count shows zero {item} left on the shelf", None),
  ("{qty} {item} thrown away, unsellable", None),
  ("expiry bin today: {qty} {item}", None),
  ("shelf gap where {item} used to be, {qty} gone", None),
  ("damaged beyond sale: {qty} {item}, loss booked {amt}", None),
  ("counted the shelf twice, {item} is finished here", None)],
 ("stock_out", "bn"): [
  ("মজুদ গুনে দেখলাম তাকে {item} একটাও বাকি নেই", None),
  ("{qty} {item} ফেলে দেওয়া হলো, বিক্রির যোগ্য নয়", None),
  ("আজ মেয়াদোত্তীর্ণের বাক্সে: {qty} {item}", None),
  ("তাকে {item} এর জায়গাটা খালি, {qty} উধাও", None),
  ("বিক্রির অযোগ্য ক্ষতি: {qty} {item}, লোকসান লেখা {amt} টাকা", None),
  ("তাক দুবার গুনলাম, এখানে {item} শেষ", None)],
 ("stock_out", "bl"): [
  ("mojud gune dekhlam tak e {item} ektao baki nei", None),
  ("{qty} {item} fele deoya holo, bikrir joggo noy", None),
  ("aj meyadottirner box e: {qty} {item}", None),
  ("tak e {item} er jaygata khali, {qty} udhao", None),
  ("bikrir ojoggo khoti: {qty} {item}, loksan lekha {amt} taka", None),
  ("tak dubar gunlam, ekhane {item} sesh", None)],
 ("due", "en"): [
  ("{customer} walked out with {item}, {amt} still to collect", "due_account"),
  ("unpaid tab opened for {customer}: {item} {amt}", "due_account"),
  ("ledger note: {customer} took {qty} {item} and will settle {amt} later", "due_account"),
  ("{item} left the shop with {customer}, payment pending {amt}", "due_account"),
  ("credit ledger entry {customer} {item} {amt} unpaid", "due_account"),
  ("{customer} promised the {amt} for {item} next week, nothing paid yet", "due_account")],
 ("due", "bn"): [
  ("{customer} {item} নিয়ে বেরিয়ে গেল, {amt} টাকা এখনো তোলা বাকি", "due_account"),
  ("{customer} এর নামে অপরিশোধিত খাতা খুলল: {item} {amt} টাকা", "due_account"),
  ("খাতায় নোট: {customer} {qty} {item} নিল, {amt} টাকা পরে মেটাবে", "due_account"),
  ("{item} দোকান ছেড়ে গেল {customer} এর সঙ্গে, পরিশোধ ঝুলে আছে {amt} টাকা", "due_account"),
  ("ধারের খাতায় লেখা {customer} {item} {amt} টাকা অপরিশোধিত", "due_account"),
  ("{customer} আগামী সপ্তাহে {item} এর {amt} টাকা দেওয়ার কথা দিল, এখনো কিছু দেয়নি", "due_account")],
 ("due", "bl"): [
  ("{customer} {item} niye beriye gelo, {amt} taka ekhono tola baki", "due_account"),
  ("{customer} er name oporishodhito khata khullo: {item} {amt} taka", "due_account"),
  ("khatay note: {customer} {qty} {item} nilo, {amt} taka pore metabe", "due_account"),
  ("{item} dokan chere gelo {customer} er songe, porishodh jhule ache {amt} taka", "due_account"),
  ("dharer khatay lekha {customer} {item} {amt} taka oporishodhito", "due_account"),
  ("{customer} agami soptahe {item} er {amt} taka deoyar kotha dilo, ekhono kichu deyni", "due_account")],
 ("payment_received", "en"): [
  ("{customer} settled the tab, {amt} into the till", "payment_account"),
  ("old tab cleared by {customer}, {amt} banked today", "payment_account"),
  ("ledger closed: {customer} handed over {amt} for the earlier credit", "payment_account"),
  ("{amt} came in from {customer} closing the pending amount", "payment_account"),
  ("pending amount from {customer} finally in hand, {amt}", "payment_account"),
  ("till up {amt} after {customer} cleared what was owed", "payment_account")],
 ("payment_received", "bn"): [
  ("{customer} খাতা মিটিয়ে দিল, {amt} টাকা ক্যাশ বাক্সে", "payment_account"),
  ("পুরনো খাতা পরিষ্কার করল {customer}, আজ জমল {amt} টাকা", "payment_account"),
  ("খাতা বন্ধ: আগের ধারের জন্য {customer} হাতে দিল {amt} টাকা", "payment_account"),
  ("ঝুলে থাকা টাকা বন্ধ করে {customer} থেকে এলো {amt} টাকা", "payment_account"),
  ("{customer} এর ঝুলে থাকা টাকা অবশেষে হাতে, {amt} টাকা", "payment_account"),
  ("{customer} পাওনা মেটানোর পর ক্যাশ বাক্সে বাড়ল {amt} টাকা", "payment_account")],
 ("payment_received", "bl"): [
  ("{customer} khata mitiye dilo, {amt} taka cash box e", "payment_account"),
  ("purono khata porishkar korlo {customer}, aj jomlo {amt} taka", "payment_account"),
  ("khata bondho: ager dharer jonno {customer} hate dilo {amt} taka", "payment_account"),
  ("jhule thaka taka bondho kore {customer} theke elo {amt} taka", "payment_account"),
  ("{customer} er jhule thaka taka obosheshe hate, {amt} taka", "payment_account"),
  ("{customer} paona metanor por cash box e barlo {amt} taka", "payment_account")],
 ("store_expense", "en"): [
  ("keeping the shop running: {item} took {amt} out", None),
  ("monthly overhead note, {item} {amt} out of the till", None),
  ("ledger entry: shop running cost, {item} {amt}", None),
  ("{amt} left the shop account for {item} this month", None),
  ("overhead booked today: {item} at {amt}", None),
  ("the shop account is {amt} lighter after {item}", None)],
 ("store_expense", "bn"): [
  ("দোকান চালু রাখতে: {item} বের করে নিল {amt} টাকা", None),
  ("মাসিক উপরিখরচের নোট, {item} বাবদ ক্যাশ থেকে {amt} টাকা", None),
  ("খাতায় লেখা: দোকান চালানোর ব্যয়, {item} {amt} টাকা", None),
  ("এই মাসে দোকানের একাউন্ট ছেড়ে গেল {amt} টাকা {item} এর জন্য", None),
  ("আজ উপরিখরচ লেখা হলো: {item} {amt} টাকায়", None),
  ("{item} এর পর দোকানের একাউন্ট {amt} টাকা হালকা", None)],
 ("store_expense", "bl"): [
  ("dokan chalu rakhte: {item} ber kore nilo {amt} taka", None),
  ("masik uporikhorcher note, {item} babod cash theke {amt} taka", None),
  ("khatay lekha: dokan chalanor bey, {item} {amt} taka", None),
  ("ei mase dokaner account chere gelo {amt} taka {item} er jonno", None),
  ("aj uporikhoroch lekha holo: {item} {amt} takay", None),
  ("{item} er por dokaner account {amt} taka halka", None)],
 ("return", "en"): [
  ("walk-in brought {item} back, {amt} handed back", None),
  ("shelf again: returned {qty} {item}, refund out {amt}", None),
  ("defective {qty} {item} sent back to {supplier}, {amt} credit expected", None),
  ("buyer reversed the deal on {item}, {amt} returned from the till", None),
  ("counter took back {qty} {item} and gave out {amt}", None),
  ("{customer} brought {qty} {item} back to the shelf, {amt} refunded", None)],
 ("return", "bn"): [
  ("ক্রেতা {item} ফিরিয়ে আনল, {amt} টাকা হাতে ফিরিয়ে দিলাম", None),
  ("আবার তাকে: ফেরত {qty} {item}, টাকা ফেরত বেরোল {amt} টাকা", None),
  ("ত্রুটিপূর্ণ {qty} {item} {supplier} এর কাছে পাঠিয়ে দিলাম, {amt} টাকা সমন্বয় আশা করছি", None),
  ("ক্রেতা {item} এর লেনদেন উল্টে দিল, ক্যাশ থেকে ফিরল {amt} টাকা", None),
  ("কাউন্টার {qty} {item} ফিরিয়ে নিল আর বের করে দিল {amt} টাকা", None),
  ("{customer} {qty} {item} তাকে ফিরিয়ে আনল, {amt} টাকা ফেরত দেওয়া হলো", None)],
 ("return", "bl"): [
  ("kreta {item} firiye anlo, {amt} taka hate firiye dilam", None),
  ("abar tak e: ferot {qty} {item}, taka ferot berolo {amt} taka", None),
  ("trutipurno {qty} {item} {supplier} er kache pathiye dilam, {amt} taka somonnoy asha korchi", None),
  ("kreta {item} er lenden ulte dilo, cash theke firlo {amt} taka", None),
  ("counter {qty} {item} firiye nilo ar ber kore dilo {amt} taka", None),
  ("{customer} {qty} {item} tak e firiye anlo, {amt} taka ferot deoya holo", None)],
}

# Ambiguous patterns: (text template, arbitrary assigned intent, assigned cat,
# plausible intents, class). Direction/purpose is NOT in the text.
AMBIG_PERSONAL = {
 "en": [
  ("{person}: {amt}", "transfer", "transfer", ["transfer", "income", "expense"], "A1_bare_person_amount"),
  ("{item}: {amt}", "expense", None, ["expense", "income"], "A2_bare_item_amount"),
  ("{amt}", "expense", "groceries", ["expense", "income", "transfer"], "A3_amount_only"),
  ("{acc} {amt}", "query", "balance_query", ["query", "transfer", "income", "expense"], "A3_account_amount"),
  ("paid {amt}", "expense", "groceries", ["expense", "transfer"], "A7_purpose_missing"),
  ("{amt} came", "income", "salary", ["income", "transfer"], "A7_source_missing")],
 "bn": [
  ("{person} {amt} টাকা", "transfer", "transfer", ["transfer", "income", "expense"], "A1_bare_person_amount"),
  ("{item} {amt} টাকা", "expense", None, ["expense", "income"], "A2_bare_item_amount"),
  ("{amt} টাকা", "expense", "groceries", ["expense", "income", "transfer"], "A3_amount_only"),
  ("{acc} {amt} টাকা", "query", "balance_query", ["query", "transfer", "income", "expense"], "A3_account_amount"),
  ("{amt} টাকা দিলাম", "expense", "groceries", ["expense", "transfer"], "A7_purpose_missing"),
  ("{amt} টাকা এলো", "income", "salary", ["income", "transfer"], "A7_source_missing")],
 "bl": [
  ("{person} {amt} taka", "transfer", "transfer", ["transfer", "income", "expense"], "A1_bare_person_amount"),
  ("{item} {amt} taka", "expense", None, ["expense", "income"], "A2_bare_item_amount"),
  ("{amt} taka", "expense", "groceries", ["expense", "income", "transfer"], "A3_amount_only"),
  ("{acc} {amt} taka", "query", "balance_query", ["query", "transfer", "income", "expense"], "A3_account_amount"),
  ("{amt} taka dilam", "expense", "groceries", ["expense", "transfer"], "A7_purpose_missing"),
  ("{amt} taka elo", "income", "salary", ["income", "transfer"], "A7_source_missing")],
}
AMBIG_STORE = {
 "en": [
  ("{customer}: {amt}", "due", "due_account", ["due", "payment_received", "sell"], "A4_customer_amount_opposite_directions"),
  ("{item}: {amt}", "sell", None, ["sell", "purchase", "return", "stock_out"], "A2_bare_item_amount"),
  ("{supplier}: {amt}", "purchase", "grocery_goods", ["purchase", "return"], "A5_supplier_amount"),
  ("{qty} x {item}", "stock_out", None, ["stock_out", "sell", "purchase"], "A6_quantity_item_no_verb"),
  ("baki {amt}", "due", "due_account", ["due", "payment_received"], "A4_baki_no_direction"),
  ("{amt} in the till", "sell", "grocery_goods", ["sell", "payment_received"], "A7_source_missing")],
 "bn": [
  ("{customer} {amt} টাকা", "due", "due_account", ["due", "payment_received", "sell"], "A4_customer_amount_opposite_directions"),
  ("{item} {amt} টাকা", "sell", None, ["sell", "purchase", "return", "stock_out"], "A2_bare_item_amount"),
  ("{supplier} {amt} টাকা", "purchase", "grocery_goods", ["purchase", "return"], "A5_supplier_amount"),
  ("{qty} x {item}", "stock_out", None, ["stock_out", "sell", "purchase"], "A6_quantity_item_no_verb"),
  ("বাকি {amt} টাকা", "due", "due_account", ["due", "payment_received"], "A4_baki_no_direction"),
  ("ক্যাশ বাক্সে {amt} টাকা", "sell", "grocery_goods", ["sell", "payment_received"], "A7_source_missing")],
 "bl": [
  ("{customer} {amt} taka", "due", "due_account", ["due", "payment_received", "sell"], "A4_customer_amount_opposite_directions"),
  ("{item} {amt} taka", "sell", None, ["sell", "purchase", "return", "stock_out"], "A2_bare_item_amount"),
  ("{supplier} {amt} taka", "purchase", "grocery_goods", ["purchase", "return"], "A5_supplier_amount"),
  ("{qty} x {item}", "stock_out", None, ["stock_out", "sell", "purchase"], "A6_quantity_item_no_verb"),
  ("baki {amt} taka", "due", "due_account", ["due", "payment_received"], "A4_baki_no_direction"),
  ("cash box e {amt} taka", "sell", "grocery_goods", ["sell", "payment_received"], "A7_source_missing")],
}

# Novel items (absent as phrases from the reused lexicons) for probe slice.
NOVEL_PERSONAL = {
 "groceries": {"en": "lentils", "bn": "মসুর ডাল", "bl": "mosur dal"},
 "dining": {"en": "sandwich", "bn": "স্যান্ডউইচ", "bl": "sandwich"},
 "transport": {"en": "launch fare", "bn": "লঞ্চ ভাড়া", "bl": "launch vara"},
 "bills": {"en": "dish bill", "bn": "ডিশ বিল", "bl": "dish bill"},
 "rent": {"en": "mess rent", "bn": "মেস ভাড়া", "bl": "mess vara"},
 "health": {"en": "eye checkup", "bn": "চোখ পরীক্ষা", "bl": "chokh porikkha"},
 "education": {"en": "admission form", "bn": "ভর্তি ফরম", "bl": "vorti form"},
 "shopping": {"en": "umbrella", "bn": "ছাতা", "bl": "chhata"},
 "entertainment": {"en": "theatre show", "bn": "নাটকের শো", "bl": "natoker show"},
 "salary": {"en": "overtime pay", "bn": "ওভারটাইমের টাকা", "bl": "overtime er taka"},
 "business_income": {"en": "video channel payout", "bn": "ভিডিও চ্যানেলের আয়", "bl": "video channel er ay"},
 "remittance": {"en": "cousin wired money", "bn": "চাচাতো ভাইয়ের পাঠানো টাকা", "bl": "chachato vaiyer pathano taka"},
 "gift": {"en": "wedding gift cash", "bn": "বিয়ের উপহারের নগদ", "bl": "biyer upoharer nogod"},
 "refund": {"en": "deposit returned", "bn": "জামানত ফেরত", "bl": "jamanot ferot"},
}
NOVEL_STORE = {
 "grocery_goods": {"en": "mustard oil tin", "bn": "সরিষার তেলের টিন", "bl": "sorishar teler tin"},
 "clothing": {"en": "lungi bundle", "bn": "লুঙ্গির বান্ডিল", "bl": "lungir bundle"},
 "electronics": {"en": "power bank pack", "bn": "পাওয়ার ব্যাংকের প্যাক", "bl": "power bank er pack"},
 "medicine": {"en": "cough lozenge jar", "bn": "কাশির লজেন্সের জার", "bl": "kashir lozenger jar"},
 "stationery": {"en": "geometry box pack", "bn": "জ্যামিতি বাক্সের প্যাক", "bl": "jamiti box er pack"},
 "hardware": {"en": "screwdriver set", "bn": "স্ক্রুড্রাইভার সেট", "bl": "screwdriver set"},
 "cosmetics": {"en": "henna cone box", "bn": "মেহেদি কোণের বাক্স", "bl": "mehedi koner box"},
 "general_goods": {"en": "mosquito net pack", "bn": "মশারির প্যাক", "bl": "mosharir pack"},
}

# ---------------------------------------------------------------- disjointness
def existing_strings():
    out = set()
    for fn in ("experiments/train.py", "experiments/train_store.py",
               "experiments/train_v2.py", "experiments/train_v3.py"):
        tree = ast.parse(open(os.path.join(ROOT, fn), encoding="utf-8").read())
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                out.add(node.value)
    return out

def check_disjoint():
    existing = existing_strings()
    mine = []
    for d in (PERSONAL_T, STORE_T):
        for v in d.values():
            mine += [t for t, _ in v]
    for d in (AMBIG_PERSONAL, AMBIG_STORE):
        for v in d.values():
            mine += [t for t, *_ in v]
    clash = [t for t in mine if t in existing]
    assert not clash, f"template clash with existing files: {clash}"
    # novel items must not be lexicon phrases
    lex = set()
    for cat in P.LEX.values():
        for items in cat.values():
            lex.update(i.lower() for i in items)
    for cat in S.PRODUCTS.values():
        for items in cat.values():
            lex.update(i.lower() for i in items)
    novel = [v[l] for d in (NOVEL_PERSONAL, NOVEL_STORE) for v in d.values() for l in LANGS]
    assert not [n for n in novel if n.lower() in lex]
    return {"existing_string_literals_checked": len(existing),
            "dev_templates_checked": len(mine), "exact_clashes": 0,
            "novel_item_phrases_checked": len(novel)}

# ---------------------------------------------------------------- generation
def fmt_amount(rng, lang):
    a = rng.choice([20,30,40,50,60,80,100,120,150,200,250,300,400,450,500,
                    600,750,800,1000,1200,1500,2000,2500,3000,5000,8000,
                    10000,15000,20000,25000,30000,50000])
    s = f"{a:,}" if rng.random() < 0.2 and a >= 1000 else str(a)
    if lang == "bn" and rng.random() < 0.6:
        s = s.translate(BN_DIGITS)
    return s

def surface(rng, s, lang):
    # light surface variation only; no word dropout (would create ambiguity)
    if lang != "bn" and rng.random() < 0.15:
        s = s[:1].upper() + s[1:]
    if rng.random() < 0.12 and not s.endswith("?"):
        s += rng.choice([".", "!"])
    return s

def fill(rng, tmpl, lang, item=""):
    return tmpl.format(amt=fmt_amount(rng, lang), item=item,
                       person=rng.choice(P.PEOPLE[lang]),
                       acc=rng.choice(P.ACCOUNTS[lang]),
                       customer=rng.choice(S.CUSTOMERS[lang]),
                       supplier=rng.choice(S.SUPPLIERS[lang]),
                       qty=rng.choice(S.QTY[lang]))

def gen_main(rng):
    rows = []
    # personal: 300 per (lang,intent), 50 per template, categories cycled
    for lang in LANGS:
        for intent in P.INTENTS:
            cats = (P.EXP_CATS if intent == "expense" else
                    P.INC_CATS if intent == "income" else [None])
            order = []
            while len(order) < 300:
                c = cats[:]; rng.shuffle(c); order += c
            for i in range(300):
                tmpl, forced = PERSONAL_T[(intent, lang)][i % 6]
                if intent == "transfer":
                    cat, item = "transfer", ""
                elif intent == "query":
                    cat, item = forced, ""
                else:
                    cat = order[i]
                    il = rng.choice(LANGS) if rng.random() < 0.10 else lang
                    item = rng.choice(P.LEX[cat][il])
                rows.append({"text": surface(rng, fill(rng, tmpl, lang, item), lang),
                             "mode": "personal", "lang": lang, "intent": intent,
                             "category": cat, "slice": "main",
                             "template": f"personal/{intent}/{lang}/{i % 6}"})
    # store: 252 per (lang,intent), 42 per template; [MODE=STORE] prefix as trained
    for lang in LANGS:
        for intent in S.STORE_INTENTS:
            if intent == "store_expense":
                cats = S.EXPENSE_CATS
            elif intent in ("due", "payment_received"):
                cats = [None]
            else:
                cats = list(S.PRODUCTS)
            order = []
            while len(order) < 252:
                c = cats[:]; rng.shuffle(c); order += c
            for i in range(252):
                tmpl, forced = STORE_T[(intent, lang)][i % 6]
                if intent == "store_expense":
                    cat = order[i]
                    item = S.EXPENSE_ITEMS[lang][S.EXPENSE_CATS.index(cat)]
                elif forced:
                    cat = forced
                    item = rng.choice(S.PRODUCTS[rng.choice(list(S.PRODUCTS))][lang])
                else:
                    cat = order[i]
                    il = rng.choice(LANGS) if rng.random() < 0.10 else lang
                    item = rng.choice(S.PRODUCTS[cat][il])
                rows.append({"text": "[MODE=STORE] " + surface(rng, fill(rng, tmpl, lang, item), lang),
                             "mode": "store", "lang": lang, "intent": intent,
                             "category": cat, "slice": "main",
                             "template": f"store/{intent}/{lang}/{i % 6}"})
    return rows

def gen_ambiguous(rng):
    rows = []
    for mode, table in (("personal", AMBIG_PERSONAL), ("store", AMBIG_STORE)):
        for lang in LANGS:
            for j, (tmpl, intent, cat, plausible, cls) in enumerate(table[lang]):
                for _ in range(25):
                    item, c = "", cat
                    if "{item}" in tmpl:
                        if mode == "personal":
                            c = rng.choice(P.EXP_CATS)
                            item = rng.choice(P.LEX[c][lang])
                        else:
                            c = rng.choice(list(S.PRODUCTS))
                            item = rng.choice(S.PRODUCTS[c][lang])
                    text = fill(rng, tmpl, lang, item)
                    if mode == "store":
                        text = "[MODE=STORE] " + text
                    rows.append({"text": text, "mode": mode, "lang": lang,
                                 "intent": intent, "category": c,
                                 "slice": "ambiguous",
                                 "template": f"{mode}/ambig/{lang}/{j}",
                                 "ambiguity_class": cls,
                                 "plausible_intents": plausible,
                                 "assigned_label_arbitrary": True})
    return rows

def gen_unseen(rng):
    rows = []
    for lang in LANGS:
        for intent, cats in (("expense", P.EXP_CATS), ("income", P.INC_CATS)):
            for i in range(90):
                cat = cats[i % len(cats)]
                tmpl, _ = PERSONAL_T[(intent, lang)][i % 6]
                rows.append({"text": surface(rng, fill(rng, tmpl, lang, NOVEL_PERSONAL[cat][lang]), lang),
                             "mode": "personal", "lang": lang, "intent": intent,
                             "category": cat, "slice": "unseen_item",
                             "template": f"personal/{intent}/{lang}/{i % 6}"})
        for intent in ("sell", "purchase"):
            cats = list(S.PRODUCTS)
            for i in range(72):
                cat = cats[i % len(cats)]
                tmpl, _ = STORE_T[(intent, lang)][i % 6]
                rows.append({"text": "[MODE=STORE] " + surface(rng, fill(rng, tmpl, lang, NOVEL_STORE[cat][lang]), lang),
                             "mode": "store", "lang": lang, "intent": intent,
                             "category": cat, "slice": "unseen_item",
                             "template": f"store/{intent}/{lang}/{i % 6}"})
    return rows

# ---------------------------------------------------------------- evaluation
def load_model(mode):
    d = np.load(os.path.join(ROOT, f"{mode}_model_v2_int8.npz"))
    intents = [str(x) for x in d["intents"]]
    cats = [str(x) for x in d["categories"]]
    dim = int(d["dim"])
    Wi = d["intent_Q"].astype(np.float32) * d["intent_scale"]
    Wc = d["cat_Q"].astype(np.float32) * d["cat_scale"]
    compat = np.full((len(intents), len(cats)), -1e9, np.float32)
    for ci, cat in enumerate(cats):
        if mode == "personal":
            allowed = [0 if cat in P.EXP_CATS else 1 if cat in P.INC_CATS
                       else 2 if cat == "transfer" else 3]
        else:
            allowed = ([0, 1, 2, 6] if cat in S.PRODUCTS else [5]
                       if cat in S.EXPENSE_CATS else [3]
                       if cat == "due_account" else [4])
        for ii in allowed:
            compat[ii, ci] = 0
    return intents, cats, dim, Wi, d["intent_b"], Wc, d["cat_b"], compat

def predict(rows, mode):
    intents, cats, dim, Wi, bi, Wc, bc, compat = load_model(mode)
    def logscores(W, b):
        out = []
        for r in rows:
            ids, vals = P.features(r["text"], dim)
            sc = W[:, ids] @ vals + b
            sc = sc - sc.max()
            out.append(sc - np.log(np.exp(sc).sum()))
        return np.array(out)
    joint = logscores(Wi, bi)[:, :, None] + logscores(Wc, bc)[:, None, :] + compat[None]
    flat_j = joint.reshape(len(rows), -1)
    mx = flat_j.max(1, keepdims=True)
    pr = np.exp(flat_j - mx); pr /= pr.sum(1, keepdims=True)
    flat = np.argmax(flat_j, axis=1)
    for r, f, cf in zip(rows, flat, pr.max(1)):
        r["pred_intent"] = intents[f // len(cats)]
        r["pred_category"] = cats[f % len(cats)]
        r["conf"] = float(cf)
    return rows

def metrics(rows):
    n = len(rows)
    if not n:
        return None
    ic = sum(r["pred_intent"] == r["intent"] for r in rows)
    cc = sum(r["pred_category"] == r["category"] for r in rows)
    bc = sum(r["pred_intent"] == r["intent"] and r["pred_category"] == r["category"] for r in rows)
    return {"n": n, "intent_acc": ic / n, "category_acc": cc / n, "combined_acc": bc / n}

def coverage_at_precision(rows):
    order = sorted(rows, key=lambda r: -r["conf"])
    correct = [r["pred_intent"] == r["intent"] and r["pred_category"] == r["category"]
               for r in order]
    cum = np.cumsum(correct) / np.arange(1, len(order) + 1)
    out = {}
    for target in (0.99, 0.98, 0.95, 0.90):
        ok = np.where(cum >= target)[0]
        out[str(target)] = float((ok.max() + 1) / len(order)) if len(ok) else 0.0
    ece = 0.0
    conf = np.array([r["conf"] for r in rows]); cor = np.array(correct)
    # correct[] is conf-sorted; realign for ECE bins via sorted conf
    sconf = np.array([r["conf"] for r in order])
    for lo in np.arange(0, 1, 0.1):
        m = (sconf >= lo) & (sconf < lo + 0.1)
        if m.sum():
            ece += m.mean() * abs(cor[m].mean() - sconf[m].mean())
    return out, float(ece)

def analyse(rows):
    res = {}
    for mode in ("personal", "store"):
        for sl in ("main", "ambiguous", "unseen_item"):
            sub = [r for r in rows if r["mode"] == mode and r["slice"] == sl]
            if not sub:
                continue
            entry = {"overall": metrics(sub),
                     "per_lang": {l: metrics([r for r in sub if r["lang"] == l]) for l in LANGS},
                     "per_intent_recall_combined": {}}
            for intent in sorted({r["intent"] for r in sub}):
                entry["per_intent_recall_combined"][intent] = metrics(
                    [r for r in sub if r["intent"] == intent])
            if sl == "main":
                cov, ece = coverage_at_precision(sub)
                entry["coverage_at_precision"] = cov
                entry["ece"] = ece
                entry["mean_conf"] = float(np.mean([r["conf"] for r in sub]))
                entry["mean_conf_correct"] = float(np.mean(
                    [r["conf"] for r in sub if r["pred_intent"] == r["intent"]
                     and r["pred_category"] == r["category"]]))
                entry["mean_conf_wrong"] = float(np.mean(
                    [r["conf"] for r in sub if not (r["pred_intent"] == r["intent"]
                     and r["pred_category"] == r["category"])]))
                err = [r for r in sub if r["pred_intent"] != r["intent"]
                       or r["pred_category"] != r["category"]]
                entry["top_intent_confusions"] = [
                    [list(k), v] for k, v in collections.Counter(
                        (r["lang"], r["intent"], r["pred_intent"]) for r in err
                        if r["intent"] != r["pred_intent"]).most_common(12)]
                entry["top_category_confusions"] = [
                    [list(k), v] for k, v in collections.Counter(
                        (r["lang"], r["category"], r["pred_category"]) for r in err
                        if r["category"] != r["pred_category"]).most_common(12)]
                per_t = {}
                for t in sorted({r["template"] for r in sub}):
                    per_t[t] = metrics([r for r in sub if r["template"] == t])
                entry["per_template"] = per_t
                entry["worst_templates"] = sorted(
                    per_t.items(), key=lambda kv: kv[1]["combined_acc"])[:10]
                entry["error_examples"] = [
                    {k: r[k] for k in ("text", "lang", "intent", "category",
                                       "pred_intent", "pred_category", "conf", "template")}
                    for r in sorted(err, key=lambda r: -r["conf"])[:15]]
            if sl == "ambiguous":
                entry["note"] = ("assigned label arbitrary; 'acc' = match rate "
                                 "to that arbitrary label, not accuracy")
                entry["pred_intent_distribution"] = dict(collections.Counter(
                    r["pred_intent"] for r in sub).most_common())
                entry["mean_conf"] = float(np.mean([r["conf"] for r in sub]))
                by_cls = {}
                for cls in sorted({r["ambiguity_class"] for r in sub}):
                    cs = [r for r in sub if r["ambiguity_class"] == cls]
                    by_cls[cls] = {
                        "n": len(cs),
                        "match_arbitrary_label_rate": metrics(cs)["combined_acc"],
                        "pred_intents": dict(collections.Counter(
                            r["pred_intent"] for r in cs).most_common()),
                        "mean_conf": float(np.mean([r["conf"] for r in cs])),
                        "example": cs[0]["text"],
                        "plausible_intents": cs[0]["plausible_intents"]}
                entry["by_class"] = by_cls
            res.setdefault(mode, {})[sl] = entry
    return res

def pct(x):
    return f"{100 * x:.1f}%"

def write_report(res, disj, counts, overlap=None):
    L = []
    L.append("# Independent DEV evaluation — v2 tiny transaction models\n")
    L.append("New template families, disjoint from train AND held-out test "
             "templates in `train.py` / `train_store.py` / `train_v2.py` / "
             "`train_v3.py`. Lexicons reused, so this measures phrasing "
             "generalisation given known items. Synthetic only; not a "
             "real-world accuracy claim. Models evaluated as shipped "
             "(int8 dequantised, joint intent+category decoding with the "
             "v2 compatibility mask, store rows carry `[MODE=STORE] ` "
             "prefix as trained). Amounts masked in features as in v2.\n")
    L.append("## Setup\n")
    L.append(f"- Disjointness: all {disj['dev_templates_checked']} dev templates "
             f"checked against {disj['existing_string_literals_checked']} string "
             f"literals in the four trainer files; exact clashes: "
             f"{disj['exact_clashes']}. (Construction-level similarity cannot "
             "be ruled out by string match; families were written to differ "
             "in construction: diary/ledger notes, wallet lighter/heavier, "
             "till/tab, shelf/godown, remaining-funds questions.)")
    L.append(f"- Rows: {counts}. Main slice is balanced per mode/language/intent; "
             "categories cycled; 10% mixed-language item; light surface "
             "variation (case, trailing punctuation, Bangla digits, commas). "
             "No word dropout in main (that would manufacture ambiguity).")
    if overlap is not None:
        L.append(f"- Exact text overlap with shipped train/test rows "
                 f"(train/test/store_train/store_test .jsonl.gz): {overlap} "
                 "dev rows match an existing row verbatim.")
    L.append("- Ambiguous slice excluded from headline: its assigned label is "
             "one arbitrary plausible reading. Unseen-item slice reported "
             "separately.\n")
    L.append("## Headline (main slice)\n")
    L.append("| Mode | n | Intent | Category | Combined | EN | বাংলা | Banglish |")
    L.append("|---|---|---|---|---|---|---|---|")
    for mode in ("personal", "store"):
        e = res[mode]["main"]; o = e["overall"]
        L.append(f"| {mode} | {o['n']} | {pct(o['intent_acc'])} | {pct(o['category_acc'])} "
                 f"| **{pct(o['combined_acc'])}** | {pct(e['per_lang']['en']['combined_acc'])} "
                 f"| {pct(e['per_lang']['bn']['combined_acc'])} | {pct(e['per_lang']['bl']['combined_acc'])} |")
    pm, sm = res["personal"]["main"]["overall"], res["store"]["main"]["overall"]
    w = (pm["combined_acc"] * pm["n"] + sm["combined_acc"] * sm["n"]) / (pm["n"] + sm["n"])
    L.append(f"\nWeighted combined (main): **{pct(w)}**. "
             "Compare v2 held-out test: personal 89.8%, store 88.5% "
             "(different template families; not directly comparable as a "
             "difficulty-matched benchmark).\n")
    L.append("## Interpretation\n")
    L.append("- Personal generalises moderately to new constructions "
             f"({pct(pm['combined_acc'])} combined); failures concentrate in "
             "query balance-vs-spending flips and metaphorical expense "
             "phrasing predicted as transfer (see worst templates).")
    L.append("- Store drops sharply "
             f"({pct(sm['combined_acc'])} combined): due / payment_received / "
             "return direction vocabulary (tab, ledger, still-to-collect, "
             "cleared) is not recognised, and customer+item+amount surface "
             "form pulls due rows to sell and payment rows to due. "
             "Store-expense and purchase constructions transfer best.")
    L.append("- Confidence does not rescue this: coverage at >=99% precision "
             "on dev main is "
             f"{pct(res['personal']['main']['coverage_at_precision']['0.99'])} personal / "
             f"{pct(res['store']['main']['coverage_at_precision']['0.99'])} store, "
             "vs 33.3% / 60.7% on the v2 held-out test. Auto-record thresholds "
             "tuned on one phrasing family will not transfer to another.")
    L.append("- Ambiguous forms are answered confidently anyway (e.g. store "
             "`baki {amt}` mean conf ~0.97 for due), so a missing-information "
             "gate is needed in addition to a confidence gate.\n")
    for mode in ("personal", "store"):
        e = res[mode]["main"]
        L.append(f"## {mode} detail (main)\n")
        L.append("Per-intent combined recall: " + ", ".join(
            f"{k} {pct(v['combined_acc'])} (n={v['n']})"
            for k, v in e["per_intent_recall_combined"].items()) + ".")
        L.append(f"\nConfidence (joint softmax): mean {e['mean_conf']:.3f} "
                 f"(correct {e['mean_conf_correct']:.3f}, wrong {e['mean_conf_wrong']:.3f}); "
                 f"ECE {e['ece']:.3f}; coverage at >=99% precision "
                 f"{pct(e['coverage_at_precision']['0.99'])}, >=95% "
                 f"{pct(e['coverage_at_precision']['0.95'])} "
                 "(ranking analysis on dev, not a tuned threshold).")
        L.append("\nTop intent confusions (lang, true -> pred, count):")
        for (lang, t, p), v in e["top_intent_confusions"][:8]:
            L.append(f"- {lang} {t} -> {p}: {v}")
        L.append("\nTop category confusions (lang, true -> pred, count):")
        for (lang, t, p), v in e["top_category_confusions"][:8]:
            L.append(f"- {lang} {t} -> {p}: {v}")
        L.append("\nWorst template families (combined):")
        for t, m in e["worst_templates"][:6]:
            L.append(f"- `{t}` {pct(m['combined_acc'])} (n={m['n']})")
        L.append("\nHighest-confidence errors:")
        for r in e["error_examples"][:8]:
            L.append(f"- `{r['text']}` ({r['lang']}) true {r['intent']}/{r['category']} "
                     f"-> pred {r['pred_intent']}/{r['pred_category']} conf {r['conf']:.2f}")
        L.append("")
    L.append("## Ambiguity taxonomy (ambiguous slice)\n")
    L.append("These texts do not contain the information needed to determine "
             "the label; any single-label answer is a guess. Correct product "
             "behaviour is to ask, not to record. Match rate below is against "
             "an arbitrary assigned label and is NOT accuracy.\n")
    L.append("| Class | Mode | n | Plausible intents | Model predicts | Mean conf | Example |")
    L.append("|---|---|---|---|---|---|---|")
    for mode in ("personal", "store"):
        for cls, d in res[mode]["ambiguous"]["by_class"].items():
            preds = ", ".join(f"{k} {v}" for k, v in list(d["pred_intents"].items())[:3])
            L.append(f"| {cls} | {mode} | {d['n']} | {', '.join(d['plausible_intents'])} "
                     f"| {preds} | {d['mean_conf']:.2f} | `{d['example']}` |")
    L.append("\nReading of the classes:")
    L.append("- **A1 bare person+amount**: direction unknown (sent to / received "
             "from / paid for a service). No verb, no direction.")
    L.append("- **A2 bare item+amount**: buy vs sell vs price quote vs budget; "
             "in store mode also return/stock loss.")
    L.append("- **A3 amount/account only**: balance statement vs movement in "
             "either direction.")
    L.append("- **A4 customer/baki+amount (store)**: due created vs due repaid "
             "are opposite ledger directions with identical surface form — "
             "the most dangerous class, since a guess flips the books.")
    L.append("- **A5 supplier+amount**: purchase vs paying a supplier vs return credit.")
    L.append("- **A6 quantity+item, no verb**: stock-out vs sale vs purchase.")
    L.append("- Note: bare `{item} {amt}` / `{person} {amt}` forms appear in "
             "train.py generic augmentation with a single forced label, so "
             "training itself teaches confident guesses on A1/A2 forms; dev "
             "uses colon-note / word-order variants to stay template-disjoint.")
    L.append("- **A7 verb but no purpose/source**: direction partly known, "
             "category unknowable (`paid 500`, `500 taka elo`, till amount).")
    for mode in ("personal", "store"):
        a = res[mode]["ambiguous"]
        L.append(f"- {mode} ambiguous: mean conf {a['mean_conf']:.2f}; prediction "
                 f"distribution {a['pred_intent_distribution']}. High confidence "
                 "here is misplaced by construction and should be gated by a "
                 "missing-information check (no direction/purpose cue), not "
                 "only by softmax confidence.")
    L.append("\n## Unseen-item probe\n")
    for mode in ("personal", "store"):
        e = res[mode]["unseen_item"]; o = e["overall"]
        L.append(f"- {mode}: n={o['n']} intent {pct(o['intent_acc'])}, category "
                 f"{pct(o['category_acc'])}, combined **{pct(o['combined_acc'])}** "
                 f"(EN {pct(e['per_lang']['en']['combined_acc'])}, "
                 f"bn {pct(e['per_lang']['bn']['combined_acc'])}, "
                 f"bl {pct(e['per_lang']['bl']['combined_acc'])}). "
                 "Dev templates with item phrases absent from the lexicons; "
                 "category must come from item semantics the model never saw.")
    L.append("\n## Limitations\n")
    L.append("- Synthetic templates written by one author; real phrasing will "
             "differ more. Dev difficulty is not matched to the held-out test, "
             "so dev-vs-test deltas show sensitivity to phrasing family, not "
             "a ranking.")
    L.append("- Main slice reuses training lexicons: known-item phrasing "
             "generalisation only. Unseen-item probe covers the other axis "
             "for a small item set.")
    L.append("- Bangla/Banglish dev phrasing is author-written, not "
             "native-speaker validated.")
    L.append("- Amount/date extraction not evaluated (rule-based, as in v2).")
    L.append("\n## Files / reproduce\n")
    L.append("- `dev.jsonl.gz` — all rows with slice, template id, predictions, confidence.")
    L.append("- `results.json` — full metrics incl. per-template and confusions.")
    L.append("- `python3 exp_devset/devset.py` from `tiny-model/` regenerates all three.")
    open(os.path.join(HERE, "REPORT.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")

def main():
    disj = check_disjoint()
    rng = random.Random(SEED)
    rows = gen_main(rng) + gen_ambiguous(rng) + gen_unseen(rng)
    for mode in ("personal", "store"):
        predict([r for r in rows if r["mode"] == mode], mode)
    rng.shuffle(rows)
    with gzip.open(os.path.join(HERE, "dev.jsonl.gz"), "wt", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    existing_texts = set()
    for fn in ("train.jsonl.gz", "test.jsonl.gz", "store_train.jsonl.gz", "store_test.jsonl.gz"):
        with gzip.open(os.path.join(ROOT, fn), "rt", encoding="utf-8") as f:
            for line in f:
                existing_texts.add(json.loads(line)["text"])
    overlap = sum(1 for r in rows if r["text"] in existing_texts)
    res = analyse(rows)
    counts = dict(collections.Counter((r["mode"], r["slice"]) for r in rows))
    counts = {f"{k[0]}/{k[1]}": v for k, v in sorted(counts.items())}
    out = {"seed": SEED, "disjointness": disj, "exact_row_overlap_with_existing": overlap, "counts": counts, "results": res}
    json.dump(out, open(os.path.join(HERE, "results.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    write_report(res, disj, counts, overlap)
    for mode in ("personal", "store"):
        for sl in ("main", "ambiguous", "unseen_item"):
            o = res[mode][sl]["overall"]
            print(mode, sl, o)
    print("counts", counts)

if __name__ == "__main__":
    main()
