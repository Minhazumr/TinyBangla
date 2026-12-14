"""Confidence/ambiguity gate mirror tests (tests/reference/gate.py)."""
import math
import unittest

from tests.reference.gate import GateInput, evaluate


def run(text, **kw):
    kw.setdefault("amount_present", True)
    return evaluate(GateInput(text, **kw))


class AmbiguityOverridesConfidenceTest(unittest.TestCase):
    def test_baki_no_direction_asks_even_at_097(self):
        r = run("baki 80 taka", mode="store", intent="due", confidence=0.97)
        self.assertEqual((r.decision, r.question_key),
                         ("ask", "baki_direction"))
        self.assertEqual(r.options, ["due_created", "due_repaid"])

    def test_baki_bangla_asks(self):
        r = run("রহিমের বাকি ১২০০ টাকা", mode="store", intent="due",
                confidence=0.99, person="রহিম")
        self.assertEqual(r.question_key, "baki_direction")

    def test_baki_with_direction_cue_does_not_ask(self):
        r = run("baki joma dilo 500 taka", mode="store",
                intent="payment_received", confidence=0.97, margin=0.5)
        self.assertEqual(r.decision, "auto_record")

    def test_bare_person_amount_asks(self):
        r = run("baba 100 taka", intent="transfer", confidence=0.99,
                person="baba")
        self.assertEqual((r.decision, r.question_key),
                         ("ask", "person_direction"))

    def test_bare_item_amount_asks_personal_and_store(self):
        r = run("tuition fee 80 taka", intent="expense", confidence=0.99,
                category_id="cat.education")
        self.assertEqual(r.question_key, "item_direction")
        r = run("towel dozen 400", mode="store", intent="sell",
                confidence=0.99, category_id="cat.clothing")
        self.assertEqual(r.options,
                         ["sold", "bought", "returned", "stock_out"])

    def test_amount_only_and_account_only_ask(self):
        self.assertEqual(run("1500 taka", confidence=0.99).question_key,
                         "amount_direction")
        self.assertEqual(run("rocket 50000", confidence=0.99).question_key,
                         "amount_direction")

    def test_purpose_missing_asks(self):
        r = run("paid 150", intent="expense", confidence=0.99)
        self.assertEqual(r.question_key, "purpose")

    def test_amount_missing_asks_but_query_exempt(self):
        r = evaluate(GateInput("spent on lunch", intent="expense",
                               confidence=0.99, amount_present=False))
        self.assertEqual(r.question_key, "amount")
        r = evaluate(GateInput("amar bank balance koto", intent="query",
                               confidence=0.95, margin=0.5,
                               amount_present=False))
        self.assertEqual(r.decision, "auto_record")

    def test_non_canonical_category_asks(self):
        r = run("spent 250 on lunch", intent="expense", confidence=0.99,
                category_id="dining")
        self.assertEqual(r.question_key, "category_proposal")


class ThresholdTest(unittest.TestCase):
    def test_auto_confirm_ask_bands(self):
        base = dict(intent="expense", category_id="cat.dining")
        self.assertEqual(run("spent 250 on lunch", confidence=0.95,
                             margin=0.5, **base).decision, "auto_record")
        self.assertEqual(run("spent 250 on lunch", confidence=0.70,
                             **base).decision, "confirm")
        r = run("spent 250 on lunch", confidence=0.40, **base)
        self.assertEqual((r.decision, r.question_key),
                         ("ask", "manual_entry"))

    def test_low_margin_confirms_despite_high_confidence(self):
        r = run("spent 250 on lunch", intent="expense",
                category_id="cat.dining", confidence=0.95, margin=0.05)
        self.assertEqual((r.decision, r.reasons), ("confirm", ["low_margin"]))

    def test_invalid_confidence_fails_closed(self):
        for conf in [math.nan, -0.1, 1.5]:
            r = run("spent 250 on lunch", intent="expense", confidence=conf)
            self.assertEqual(r.decision, "ask", conf)

    def test_boundary_values(self):
        base = dict(intent="expense", category_id="cat.dining", margin=0.5)
        self.assertEqual(run("spent 250 on lunch", confidence=0.90,
                             **base).decision, "auto_record")
        self.assertEqual(run("spent 250 on lunch", confidence=0.55,
                             **base).decision, "confirm")


if __name__ == "__main__":
    unittest.main()
