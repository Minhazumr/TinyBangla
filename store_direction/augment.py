#!/usr/bin/env python3
"""Direction-aware training augmentation + replay.

Design (vs v5 direction_store, which shuffled cue/item/amount/customer):
- role order preserved: who gave / who took / money state stays in syntax;
- contrastive minimal pairs: same item/customer/amount, only the direction
  clause flips (cash sell vs credit due vs settled payment; refund given
  vs refund received; goods in vs goods written off);
- balanced across intents/languages so no intent prior shift;
- replay rows from the original train generators prevent catastrophic
  forgetting of category/item vocabulary.
No dev, held-out adversarial, unseen-synonym, or final-test template is
used here (asserted in tests/test_store_direction.py).
"""
import random, sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import train_store as S  # noqa: E402
from store_direction.cases import AUG_TEMPLATES, _row  # noqa: E402

# Minimal-pair frames: (lang, [(intent, template), ...]) sharing slots.
PAIRS = [
 ("bl", [("sell", "{cust} ke {item} dilam, {amt} taka nogod pelam"),
         ("due", "{cust} ke {item} dilam, {amt} taka baki roilo"),
         ("payment_received", "{cust} ager bakir {amt} taka dilo, {item} nilo na")]),
 ("bn", [("sell", "{cust} কে {item} দিলাম, {amt} টাকা নগদ পেলাম"),
         ("due", "{cust} কে {item} দিলাম, {amt} টাকা বাকি রইল"),
         ("payment_received", "{cust} আগের বাকির {amt} টাকা দিলো, {item} নিল না")]),
 ("en", [("sell", "gave {item} to {cust}, received {amt} cash"),
         ("due", "gave {item} to {cust}, {amt} remains due"),
         ("payment_received", "{cust} gave {amt} for the old due, took no {item}")]),
 ("bl", [("purchase", "{supp} theke {item} kinlam {amt} takay, stock e dhuklo"),
         ("stock_out", "{item} nosto holo, {amt} takar mal bad dilam"),
         ("return", "{supp} ke {item} ferot dilam, {amt} taka ferot pelam")]),
 ("bn", [("purchase", "{supp} থেকে {item} কিনলাম {amt} টাকায়, স্টকে ঢুকল"),
         ("stock_out", "{item} নষ্ট হলো, {amt} টাকার মাল বাদ দিলাম"),
         ("return", "{supp} কে {item} ফেরত দিলাম, {amt} টাকা ফেরত পেলাম")]),
 ("en", [("purchase", "bought {item} from {supp} for {amt}, into stock"),
         ("stock_out", "{item} spoiled, wrote off {amt} of goods"),
         ("return", "returned {item} to {supp}, got {amt} back")]),
 ("bl", [("return", "{cust} ke refund dilam {amt} taka, {item} ferot aslo"),
         ("sell", "{cust} theke pelam {amt} taka, {item} bikri holo")]),
 ("bn", [("return", "{cust} কে রিফান্ড দিলাম {amt} টাকা, {item} ফেরত আসল"),
         ("sell", "{cust} থেকে পেলাম {amt} টাকা, {item} বিক্রি হলো")]),
 ("en", [("return", "refunded {amt} to {cust}, {item} came back"),
         ("sell", "received {amt} from {cust}, {item} sold")]),
]


def direction_rows(n=24000, seed=4242):
    """Balanced role-ordered rows: 60% AUG templates, 40% minimal pairs."""
    rng = random.Random(seed); rows = []
    by_intent = {}
    for axis, intent, lang, tmpl in AUG_TEMPLATES:
        by_intent.setdefault(intent, []).append((axis, lang, tmpl))
    intents = list(by_intent)
    n_pair = int(n * 0.4)
    for i in range(n - n_pair):
        intent = intents[i % len(intents)]
        axis, lang, tmpl = rng.choice(by_intent[intent])
        rows.append(_row(rng, axis, intent, lang, tmpl))
    # minimal pairs: emit the whole contrast set with shared slots
    while len(rows) < n:
        lang, variants = rng.choice(PAIRS)
        cat = rng.choice(list(S.PRODUCTS)); item = rng.choice(S.PRODUCTS[cat][lang])
        cust = rng.choice(S.CUSTOMERS[lang]); supp = rng.choice(S.SUPPLIERS[lang])
        amt = rng.choice([100, 200, 350, 500, 800, 1000, 1500, 2000, 3000, 5000])
        for intent, tmpl in variants:
            c = ("due_account" if intent == "due" else
                 "payment_account" if intent == "payment_received" else cat)
            rows.append({"text": "[MODE=STORE] " + tmpl.format(
                             item=item, amt=amt, cust=cust, supp=supp, qty="5 pcs"),
                         "lang": lang, "mode": "store", "intent": intent,
                         "category": c, "axis": "minimal_pair", "template": tmpl})
    rng.shuffle(rows); return rows[:n]


def replay_rows(n=24000, seed=99):
    """Original-generator replay (train templates only, relabelled due/payment)."""
    import train_v2 as V, train_v3 as V3
    per = max(1, n // (3 * len(S.STORE_INTENTS)))
    rows = V.relabel_store(S.gen_store(
        per, V3.merge_extra(S.TRAIN_T, V.EXTRA_S, V3.EXTRA3_S), seed))
    random.Random(seed).shuffle(rows)
    return rows[:n]


def shuffled_rows(n=24000, seed=4242):
    """Failed-experiment control: v5-style shuffled parts (role order destroyed)."""
    rows = direction_rows(n, seed); rng = random.Random(seed + 1); out = []
    for r in rows:
        body = r["text"].replace("[MODE=STORE] ", "")
        parts = [p.strip() for p in body.split(",")]
        rng.shuffle(parts)
        out.append({**r, "text": "[MODE=STORE] " + " ".join(parts)})
    return out
