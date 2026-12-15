"""Store direction regression tests.

Guards: (1) augmentation never contains held-out/dev/final-test templates,
(2) ambiguous direction-less forms ask via the gate, (3) the v6 candidate
(if present) keeps direction accuracy floors on held-out adversarial
frames and flips intent on dilam/pelam minimal pairs.
Floors are set below measured v6 results (store_direction/results.json)
to catch regressions, not to claim real-world accuracy.
"""
import os, unittest

from store_direction import cases
from store_direction.augment import EXTRA_TEMPLATES, PAIRS, direction_rows
from tests.reference.gate import GateInput, evaluate as gate_evaluate

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V6 = os.path.join(ROOT, "store_model_v6_int8.npz")


class DisjointnessTest(unittest.TestCase):
    def test_aug_templates_disjoint_from_heldout_and_unseen(self):
        aug = {t for *_, t in cases.AUG_TEMPLATES}
        aug |= {t for *_, t in EXTRA_TEMPLATES}
        aug |= {t for _, variants in PAIRS for _, t in variants}
        held = {t for *_, t in cases.HELDOUT_TEMPLATES}
        unseen = {t for *_, t in cases.UNSEEN_TEMPLATES}
        self.assertFalse(aug & held)
        self.assertFalse(aug & unseen)
        self.assertFalse(held & unseen)

    def test_aug_templates_not_in_dev_or_final_test_templates(self):
        from experiments import train_store as S
        from exp_devset.devset import STORE_T
        aug = {t for *_, t in cases.AUG_TEMPLATES}
        dev = {t for v in STORE_T.values() for t, _ in v}
        test = {t for v in S.TEST_T.values() for t in v}
        self.assertFalse(aug & dev)
        self.assertFalse(aug & test)

    def test_unseen_synonyms_absent_from_augmentation(self):
        aug_text = " ".join(t for *_, t in cases.AUG_TEMPLATES).lower()
        for token in ("udhar", "উধার", "khata saf", "খাতা সাফ", "on tick",
                      "ghureye", "ঘুরিয়ে", "pocha", "পচা"):
            self.assertNotIn(token, aug_text)

    def test_direction_rows_balanced_and_labelled(self):
        rows = direction_rows(2100)
        from collections import Counter
        counts = Counter(r["intent"] for r in rows)
        self.assertEqual(set(counts), {"sell", "purchase", "stock_out", "due",
                                       "payment_received", "store_expense",
                                       "return"})
        for r in rows:
            if r["intent"] == "due":
                self.assertEqual(r["category"], "due_account")
            if r["intent"] == "payment_received":
                self.assertEqual(r["category"], "payment_account")


class AmbiguousGateTest(unittest.TestCase):
    def test_directionless_forms_ask(self):
        for text in ("baki 500 taka", "বাকি ৫০০ টাকা", "Sakib 500 taka"):
            r = gate_evaluate(GateInput(text, mode="store", intent="due",
                                        confidence=0.99, amount_present=True))
            self.assertEqual(r.decision, "ask", text)


@unittest.skipUnless(os.path.exists(V6), "store_model_v6_int8.npz not built")
class V6DirectionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from store_direction.model import StoreModel, build_X, accuracy_X
        cls.model = StoreModel(V6)
        cls.held = cases.heldout_rows()
        cls.acc = accuracy_X(cls.model, build_X(cls.held, cls.model.dim), cls.held)

    def test_heldout_direction_floor(self):
        # measured in store_direction/results.json; floor = measured - ~6pt
        self.assertGreaterEqual(self.acc["combined_acc"], 0.69)

    def test_minimal_pair_direction_flips(self):
        rows = [
            {"text": "[MODE=STORE] Sakib ke shirt dozen dilam, 900 taka nogod pelam",
             "lang": "bl", "intent": "sell", "category": "clothing"},
            {"text": "[MODE=STORE] Sakib ke shirt dozen dilam, 900 taka baki roilo",
             "lang": "bl", "intent": "due", "category": "due_account"},
            {"text": "[MODE=STORE] Sakib ager bakir 900 taka dilo, shirt dozen nilo na",
             "lang": "bl", "intent": "payment_received",
             "category": "payment_account"},
            {"text": "[MODE=STORE] সাকিব কে শার্টের ডজন দিলাম, ৯০০ টাকা বাকি রইল",
             "lang": "bn", "intent": "due", "category": "due_account"},
            {"text": "[MODE=STORE] সাকিব আগের বাকির ৯০০ টাকা পরিশোধ করল",
             "lang": "bn", "intent": "payment_received",
             "category": "payment_account"},
        ]
        from store_direction.model import build_X, predict_X
        pi, _ = predict_X(self.model, build_X(rows, self.model.dim))
        pred = [self.model.intents[i] for i in pi]
        self.assertEqual(pred, [r["intent"] for r in rows])


if __name__ == "__main__":
    unittest.main()
