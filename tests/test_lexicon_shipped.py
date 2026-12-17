"""Shipped lexicon + typo table guards (Phase lexicon+typo, 2026-12-15)."""
import collections
import json
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "lexicon"))
sys.path.insert(0, os.path.join(ROOT, "spelling"))
from matcher import Lexicon, normalize, hybrid_prediction  # noqa: E402
import normalisation as N2  # noqa: E402
from normalisation_tables import EXPLICIT, LATIN_VOCAB, PROTECTED, TYPO_MAP  # noqa: E402

LEX = json.load(open(os.path.join(ROOT, "lexicon/lexicon.json"),
                     encoding="utf-8"))
ENTRIES = LEX["entries"]


class ShippedLexiconTest(unittest.TestCase):
    def test_counts(self):
        self.assertEqual(LEX["version"], "0.2")
        self.assertEqual(len(ENTRIES), 478)
        self.assertEqual(sum(len(e["variants"]) for e in ENTRIES), 18468)
        self.assertEqual(sum(1 for e in ENTRIES
                             if not e["category_current"]), 23)

    def test_no_variant_claimed_by_two_categories(self):
        claims = collections.defaultdict(set)
        for e in ENTRIES:
            for v in e["variants"]:
                claims[normalize(v)].add(e["category_current"])
        bad = {k: v for k, v in claims.items() if len(v) > 1}
        self.assertEqual(bad, {})

    def test_ambiguous_abstains_longer_phrase_wins(self):
        lex = Lexicon(ENTRIES)
        for text in ("pran 500 taka", "rfl 500 taka", "gas 500 taka",
                     "ticket 500 taka", "bashundhara 500 taka"):
            m = lex.match(text)
            self.assertIsNotNone(m, text)
            self.assertEqual(m["entry"]["category_proposed"], "ambiguous", text)
        for text, cat in (("gas bill 500 taka", "bills"),
                          ("movie ticket 500 taka", "entertainment"),
                          ("train ticket 500 taka", "transport"),
                          ("square hospital 500 taka", "health"),
                          ("bashundhara city 500 taka", "shopping")):
            m = lex.match(text)
            self.assertEqual(m["entry"]["category_current"], cat, text)

    def test_new_bd_brands(self):
        lex = Lexicon(ENTRIES)
        for text, cat in (("walton 5000 taka", "shopping"),
                          ("foodpanda 500 taka", "dining"),
                          ("labaid 2000 taka", "health"),
                          ("chorki 200 taka", "entertainment"),
                          ("shwapno theke bazar 1000 taka", "groceries"),
                          ("ওয়ালটন ৫০০০ টাকা", "shopping")):
            m = lex.match(text)
            self.assertIsNotNone(m, text)
            self.assertEqual(m["entry"]["category_current"], cat, text)

    def test_exact_brand_overrides_confident_model_and_intent(self):
        lex = Lexicon(ENTRIES)
        for text, cat in (("Noorjahan 530 taka", "groceries"),
                          ("Frooto 60 taka", "dining"),
                          ("Monas babod 300 taka gelo", "health"),
                          ("Link3 810 taka", "bills")):
            intent, got, src = hybrid_prediction(
                lex.match(text), text, "income", "refund", 0.99)
            self.assertEqual((intent, got), ("expense", cat), text)
            self.assertEqual(src, "lexicon_brand", text)
        # income frame and ambiguous/generic gates stay safe
        intent, _cat, _src = hybrid_prediction(
            lex.match("frooto salary pelam 500 taka"),
            "frooto salary pelam 500 taka", "income", "salary", 0.4)
        self.assertEqual(intent, "income")
        intent, cat, src = hybrid_prediction(
            lex.match("pran 500 taka"), "pran 500 taka",
            "expense", "groceries", 0.4)
        self.assertEqual((intent, cat, src),
                         ("expense", "groceries", "ambiguous_abstain_model"))


    def test_direction_and_aggregate_query_frames(self):
        # 2026-12-17: frames fire at any confidence, even with no
        # lexicon match; balance veto / negation / store mode guard.
        lex = Lexicon(ENTRIES)
        cases = [
            ("goto soptahe amar beyer jogfol bolo", "query",
             "balance_query", "query", "spending_query"),
            ("amar balance koto ache janao", "query", "balance_query",
             "query", "balance_query"),
            ("oshudh er jonno pocket e 450 takar dhakka laglo",
             "transfer", "transfer", "expense", "health"),
            ("diary te likhlam: ma er dike berolo 2000 taka",
             "expense", "transport", "transfer", "transfer"),
            ("diary te likhlam: beton dhuklo 25000 taka",
             "expense", "dining", "income", "salary"),
            ("wallet is 5000 heavier thanks to wages",
             "transfer", "transfer", "income", "salary"),
            ("[MODE=STORE] godown e dhuklo 2 carton shirt",
             "purchase", "clothing", "purchase", "clothing"),
            ("beton dhuklo na ekhono", "income", "salary",
             "income", "salary"),
        ]
        for text, mi, mc, ei, ec in cases:
            intent, cat, _src = hybrid_prediction(
                lex.match(text), text, mi, mc, 0.99)
            self.assertEqual((intent, cat), (ei, ec), text)

    def test_transaction_construction_frames(self):
        # 2026-12-17 18:00: newly worded variants of the general
        # own-account / income / expense / query classes.
        lex = Lexicon(ENTRIES)
        cases = [
            ("nagad theke bank account e 7000 taka soralam",
             "income", "remittance", "transfer", "transfer"),
            ("moved 3000 taka from rocket to upay",
             "expense", "shopping", "transfer", "transfer"),
            ("কার্ড থেকে নগদে ৪০০০ টাকা আনলাম",
             "income", "salary", "transfer", "transfer"),
            ("office er beton nagad e elo 28000 taka",
             "expense", "transport", "income", "salary"),
            ("meye college er beton joma dilam 6000 taka",
             "income", "salary", "expense", "education"),
            ("malaysia theke bhai taka pathaise 90000",
             "transfer", "transfer", "income", "remittance"),
            ("bon khushi hoye 800 taka pathalo, ferot lagbe na",
             "expense", "transport", "income", "gift"),
            ("booking cancel kore advance ferot pelam 3000 taka",
             "transfer", "transfer", "income", "refund"),
            ("purano laptop bikri kore 22000 taka pelam",
             "expense", "shopping", "income", "business_income"),
            ("bondhuder sathe adday cha nasta 260 taka",
             "expense", "dining", "expense", "entertainment"),
            ("goto mase recharge e koto taka gelo",
             "query", "balance_query", "query", "spending_query"),
        ]
        for text, mi, mc, ei, ec in cases:
            intent, cat, _src = hybrid_prediction(
                lex.match(text), text, mi, mc, 0.99)
            self.assertEqual((intent, cat), (ei, ec), text)
        # guards: person send and recharge buy are not own-transfer
        # frames; a directly negated move never fires
        for text, mi, mc in (
                ("chacha ke bkash e 2000 taka pathalam",
                 "transfer", "transfer"),
                ("bkash e recharge nilam 200 taka", "expense", "bills"),
                ("bkash theke bank e soralam na", "expense", "bills"),
                ("bkash e koto taka ache bolo", "query",
                 "balance_query")):
            intent, cat, src = hybrid_prediction(
                lex.match(text), text, mi, mc, 0.99)
            self.assertNotEqual(src, "frame_own_transfer", text)
            self.assertEqual((intent, cat), (mi, mc), text)


class TypoTableTest(unittest.TestCase):
    def test_counts_and_guards(self):
        doc = json.load(open(os.path.join(ROOT, "spelling/misspell_map.json"),
                             encoding="utf-8"))
        self.assertEqual(doc["version"], "1")
        self.assertEqual(len(doc["map"]), 3302)
        self.assertEqual(doc["map"], TYPO_MAP)
        self.assertNotIn("abbu", TYPO_MAP)  # morphology, not typo
        for v in TYPO_MAP:
            self.assertNotIn(v, EXPLICIT, v)
            self.assertNotIn(v, PROTECTED, v)
            self.assertNotIn(v, LATIN_VOCAB, v)

    def test_explicit_tier_applies_typo_not_model_input(self):
        self.assertEqual(TYPO_MAP["aader"], "amader")
        self.assertEqual(N2.normalize("aader taka", "explicit"),
                         "amader taka")
        # model-input spelling EXPLICIT must not silently absorb typo table
        import spelling.normalize as SN
        self.assertNotIn("aader", SN.EXPLICIT)


if __name__ == "__main__":
    unittest.main()
