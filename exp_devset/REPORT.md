# Independent DEV evaluation — v2 tiny transaction models

New template families, disjoint from train AND held-out test templates in `train.py` / `train_store.py` / `train_v2.py` / `train_v3.py`. Lexicons reused, so this measures phrasing generalisation given known items. Synthetic only; not a real-world accuracy claim. Models evaluated as shipped (int8 dequantised, joint intent+category decoding with the v2 compatibility mask, store rows carry `[MODE=STORE] ` prefix as trained). Amounts masked in features as in v2.

## Setup

- Disjointness: all 234 dev templates checked against 1028 string literals in the four trainer files; exact clashes: 0. (Construction-level similarity cannot be ruled out by string match; families were written to differ in construction: diary/ledger notes, wallet lighter/heavier, till/tab, shelf/godown, remaining-funds questions.)
- Rows: {'personal/ambiguous': 450, 'personal/main': 3600, 'personal/unseen_item': 540, 'store/ambiguous': 450, 'store/main': 5292, 'store/unseen_item': 432}. Main slice is balanced per mode/language/intent; categories cycled; 10% mixed-language item; light surface variation (case, trailing punctuation, Bangla digits, commas). No word dropout in main (that would manufacture ambiguity).
- Exact text overlap with shipped train/test rows (train/test/store_train/store_test .jsonl.gz): 0 dev rows match an existing row verbatim.
- Ambiguous slice excluded from headline: its assigned label is one arbitrary plausible reading. Unseen-item slice reported separately.

## Headline (main slice)

| Mode | n | Intent | Category | Combined | EN | বাংলা | Banglish |
|---|---|---|---|---|---|---|---|
| personal | 3600 | 93.6% | 87.5% | **87.5%** | 91.7% | 84.5% | 86.2% |
| store | 5292 | 60.8% | 78.7% | **60.8%** | 66.3% | 58.7% | 57.4% |

Weighted combined (main): **71.6%**. Compare v2 held-out test: personal 89.8%, store 88.5% (different template families; not directly comparable as a difficulty-matched benchmark).

## Interpretation

- Personal generalises moderately to new constructions (87.5% combined); failures concentrate in query balance-vs-spending flips and metaphorical expense phrasing predicted as transfer (see worst templates).
- Store drops sharply (60.8% combined): due / payment_received / return direction vocabulary (tab, ledger, still-to-collect, cleared) is not recognised, and customer+item+amount surface form pulls due rows to sell and payment rows to due. Store-expense and purchase constructions transfer best.
- Confidence does not rescue this: coverage at >=99% precision on dev main is 1.8% personal / 0.0% store, vs 33.3% / 60.7% on the v2 held-out test. Auto-record thresholds tuned on one phrasing family will not transfer to another.
- Ambiguous forms are answered confidently anyway (e.g. store `baki {amt}` mean conf ~0.97 for due), so a missing-information gate is needed in addition to a confidence gate.

## personal detail (main)

Per-intent combined recall: expense 79.6% (n=900), income 98.9% (n=900), query 71.4% (n=900), transfer 100.0% (n=900).

Confidence (joint softmax): mean 0.507 (correct 0.529, wrong 0.358); ECE 0.367; coverage at >=99% precision 1.8%, >=95% 61.6% (ranking analysis on dev, not a tuned threshold).

Top intent confusions (lang, true -> pred, count):
- bl expense -> transfer: 67
- bn expense -> transfer: 50
- en query -> expense: 31
- bn query -> transfer: 19
- en expense -> transfer: 18
- en expense -> query: 17
- en query -> income: 10
- bn query -> income: 9

Top category confusions (lang, true -> pred, count):
- bn spending_query -> balance_query: 50
- bl spending_query -> balance_query: 50
- bn balance_query -> spending_query: 40
- bl balance_query -> spending_query: 40
- en balance_query -> transport: 31
- bn balance_query -> transfer: 19
- bl groceries -> transfer: 12
- bl transport -> transfer: 12

Worst template families (combined):
- `personal/expense/bn/2` 0.0% (n=50)
- `personal/query/bl/5` 0.0% (n=50)
- `personal/query/bn/5` 0.0% (n=50)
- `personal/query/en/1` 2.0% (n=50)
- `personal/expense/bl/2` 4.0% (n=50)
- `personal/query/bl/2` 20.0% (n=50)

Highest-confidence errors:
- `ডিম এর জন্য পকেটে ৪৫০ টাকার ধাক্কা লাগল` (bn) true expense/groceries -> pred transfer/transfer conf 0.92
- `মাছ এর জন্য পকেটে 20 টাকার ধাক্কা লাগল` (bn) true expense/groceries -> pred transfer/transfer conf 0.91
- `পাঠাও এর জন্য পকেটে ১০,০০০ টাকার ধাক্কা লাগল` (bn) true expense/transport -> pred transfer/transfer conf 0.90
- `চা এর জন্য পকেটে ২০০ টাকার ধাক্কা লাগল` (bn) true expense/dining -> pred transfer/transfer conf 0.89
- `sugar এর জন্য পকেটে 30 টাকার ধাক্কা লাগল.` (bn) true expense/groceries -> pred transfer/transfer conf 0.88
- `কফি এর জন্য পকেটে ৮০০০ টাকার ধাক্কা লাগল!` (bn) true expense/dining -> pred transfer/transfer conf 0.87
- `গেম এর জন্য পকেটে ১৫০ টাকার ধাক্কা লাগল` (bn) true expense/entertainment -> pred transfer/transfer conf 0.87
- `বাজার এর জন্য পকেটে ৮০০০ টাকার ধাক্কা লাগল` (bn) true expense/groceries -> pred transfer/transfer conf 0.87

## store detail (main)

Per-intent combined recall: due 30.7% (n=756), payment_received 33.3% (n=756), purchase 84.8% (n=756), return 44.2% (n=756), sell 65.9% (n=756), stock_out 71.0% (n=756), store_expense 95.6% (n=756).

Confidence (joint softmax): mean 0.265 (correct 0.293, wrong 0.221); ECE 0.356; coverage at >=99% precision 0.0%, >=95% 0.0% (ranking analysis on dev, not a tuned threshold).

Top intent confusions (lang, true -> pred, count):
- en due -> sell: 170
- bl due -> sell: 165
- bn payment_received -> due: 159
- bn return -> purchase: 150
- bl payment_received -> due: 150
- bn sell -> purchase: 142
- en payment_received -> due: 135
- bl return -> sell: 130

Top category confusions (lang, true -> pred, count):
- bn payment_account -> due_account: 159
- bl payment_account -> due_account: 150
- en payment_account -> due_account: 135
- en due_account -> payment_account: 34
- en due_account -> grocery_goods: 32
- bl due_account -> cosmetics: 29
- en due_account -> medicine: 28
- en due_account -> cosmetics: 26

Worst template families (combined):
- `store/due/bl/2` 0.0% (n=42)
- `store/due/bl/3` 0.0% (n=42)
- `store/due/bl/4` 0.0% (n=42)
- `store/due/bn/2` 0.0% (n=42)
- `store/due/bn/4` 0.0% (n=42)
- `store/due/en/0` 0.0% (n=42)

Highest-confidence errors:
- `[MODE=STORE] ledger closed: Hasan store handed over 2500 for the earlier credit` (en) true payment_received/payment_account -> pred due/due_account conf 0.92
- `[MODE=STORE] ledger closed: Hasan store handed over 20000 for the earlier credit` (en) true payment_received/payment_account -> pred due/due_account conf 0.92
- `[MODE=STORE] ledger closed: Hasan store handed over 30,000 for the earlier credit` (en) true payment_received/payment_account -> pred due/due_account conf 0.92
- `[MODE=STORE] ledger closed: Hasan store handed over 20000 for the earlier credit` (en) true payment_received/payment_account -> pred due/due_account conf 0.92
- `[MODE=STORE] ledger closed: Hasan store handed over 100 for the earlier credit` (en) true payment_received/payment_account -> pred due/due_account conf 0.92
- `[MODE=STORE] ledger closed: Hasan store handed over 50 for the earlier credit` (en) true payment_received/payment_account -> pred due/due_account conf 0.92
- `[MODE=STORE] Ledger closed: Hasan store handed over 750 for the earlier credit` (en) true payment_received/payment_account -> pred due/due_account conf 0.92
- `[MODE=STORE] Ledger closed: Hasan store handed over 120 for the earlier credit` (en) true payment_received/payment_account -> pred due/due_account conf 0.92

## Ambiguity taxonomy (ambiguous slice)

These texts do not contain the information needed to determine the label; any single-label answer is a guess. Correct product behaviour is to ask, not to record. Match rate below is against an arbitrary assigned label and is NOT accuracy.

| Class | Mode | n | Plausible intents | Model predicts | Mean conf | Example |
|---|---|---|---|---|---|---|
| A1_bare_person_amount | personal | 75 | transfer, income, expense | transfer 75 | 0.64 | `বাবা ১০০ টাকা` |
| A2_bare_item_amount | personal | 75 | expense, income | expense 72, transfer 3 | 0.55 | `tuition fee 80 taka` |
| A3_account_amount | personal | 75 | query, transfer, income, expense | expense 75 | 0.16 | `rocket 50000` |
| A3_amount_only | personal | 75 | expense, income, transfer | expense 75 | 0.20 | `1,500 taka` |
| A7_purpose_missing | personal | 75 | expense, transfer | expense 75 | 0.17 | `paid 150` |
| A7_source_missing | personal | 75 | income, transfer | income 50, expense 25 | 0.20 | `১২০ টাকা এলো` |
| A2_bare_item_amount | store | 75 | sell, purchase, return, stock_out | sell 60, stock_out 8, purchase 6 | 0.35 | `[MODE=STORE] towel dozen: 400` |
| A4_baki_no_direction | store | 75 | due, payment_received | due 75 | 0.97 | `[MODE=STORE] baki 80 taka` |
| A4_customer_amount_opposite_directions | store | 75 | due, payment_received, sell | payment_received 75 | 0.41 | `[MODE=STORE] হাসান স্টোর ৪০০ টাকা` |
| A5_supplier_amount | store | 75 | purchase, return | purchase 57, return 8, payment_received 5 | 0.09 | `[MODE=STORE] company agent: 5000` |
| A6_quantity_item_no_verb | store | 75 | stock_out, sell, purchase | stock_out 75 | 0.45 | `[MODE=STORE] 12 pcs x bulb carton` |
| A7_source_missing | store | 75 | sell, payment_received | sell 75 | 0.10 | `[MODE=STORE] 100 in the till` |

Reading of the classes:
- **A1 bare person+amount**: direction unknown (sent to / received from / paid for a service). No verb, no direction.
- **A2 bare item+amount**: buy vs sell vs price quote vs budget; in store mode also return/stock loss.
- **A3 amount/account only**: balance statement vs movement in either direction.
- **A4 customer/baki+amount (store)**: due created vs due repaid are opposite ledger directions with identical surface form — the most dangerous class, since a guess flips the books.
- **A5 supplier+amount**: purchase vs paying a supplier vs return credit.
- **A6 quantity+item, no verb**: stock-out vs sale vs purchase.
- Note: bare `{item} {amt}` / `{person} {amt}` forms appear in train.py generic augmentation with a single forced label, so training itself teaches confident guesses on A1/A2 forms; dev uses colon-note / word-order variants to stay template-disjoint.
- **A7 verb but no purpose/source**: direction partly known, category unknowable (`paid 500`, `500 taka elo`, till amount).
- personal ambiguous: mean conf 0.32; prediction distribution {'expense': 322, 'transfer': 78, 'income': 50}. High confidence here is misplaced by construction and should be gated by a missing-information check (no direction/purpose cue), not only by softmax confidence.
- store ambiguous: mean conf 0.39; prediction distribution {'sell': 140, 'stock_out': 83, 'payment_received': 80, 'due': 75, 'purchase': 63, 'return': 9}. High confidence here is misplaced by construction and should be gated by a missing-information check (no direction/purpose cue), not only by softmax confidence.

## Unseen-item probe

- personal: n=540 intent 73.0%, category 35.7%, combined **35.7%** (EN 27.8%, bn 45.0%, bl 34.4%). Dev templates with item phrases absent from the lexicons; category must come from item semantics the model never saw.
- store: n=432 intent 71.5%, category 25.7%, combined **19.4%** (EN 24.3%, bn 15.3%, bl 18.8%). Dev templates with item phrases absent from the lexicons; category must come from item semantics the model never saw.

## Limitations

- Synthetic templates written by one author; real phrasing will differ more. Dev difficulty is not matched to the held-out test, so dev-vs-test deltas show sensitivity to phrasing family, not a ranking.
- Main slice reuses training lexicons: known-item phrasing generalisation only. Unseen-item probe covers the other axis for a small item set.
- Bangla/Banglish dev phrasing is author-written, not native-speaker validated.
- Amount/date extraction not evaluated (rule-based, as in v2).

## Files / reproduce

- `dev.jsonl.gz` — all rows with slice, template id, predictions, confidence.
- `results.json` — full metrics incl. per-template and confusions.
- `python3 exp_devset/devset.py` from `tiny-model/` regenerates all three.
