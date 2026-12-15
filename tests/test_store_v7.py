"""Store v7 guards: template disjointness, unseen-token absence,
balanced-pool intent counts, and (if built) v7 candidate floors.
Floors sit below measured results in store_direction/results_v7.json;
dev/held-out/unseen are validation sets for v7, not blind tests."""
import collections, os, unittest

from store_direction import cases
from store_direction.augment_v7 import (PAIRS_V7, TEMPLATES_V7, balanced_rows,
                                        return_adjustment_rows)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V7 = os.path.join(ROOT, "store_model_v7_int8.npz")


def _v7_templates():
    t = {x for *_, x in TEMPLATES_V7}
    t |= {x for _, variants in PAIRS_V7 for _, x in variants}
    return t


class V7DisjointnessTest(unittest.TestCase):
    def test_v7_templates_disjoint_from_heldout_unseen_dev_test(self):
        from experiments import train_store as S
        from exp_devset.devset import STORE_T
        v7 = _v7_templates()
        self.assertFalse(v7 & {t for *_, t in cases.HELDOUT_TEMPLATES})
        self.assertFalse(v7 & {t for *_, t in cases.UNSEEN_TEMPLATES})
        self.assertFalse(v7 & {t for v in STORE_T.values() for t, _ in v})
        self.assertFalse(v7 & {t for v in S.TEST_T.values() for t in v})

    def test_unseen_synonyms_absent_from_v7(self):
        text = " ".join(_v7_templates()).lower()
        for token in ("udhar", "উধার", "khata saf", "খাতা সাফ", "on tick",
                      "ghureye", "ঘুরিয়ে", "pocha", "পচা", "jhuliye",
                      "ঝুলিয়ে", "wholesale", "paikari", "পাইকারি"):
            self.assertNotIn(token, text)

    def test_balanced_pool_near_balanced_and_labelled(self):
        rows = balanced_rows(18000)
        counts = collections.Counter(r["intent"] for r in rows)
        self.assertEqual(set(counts), {"due", "payment_received", "return",
                                       "stock_out", "sell", "purchase"})
        for intent, n in counts.items():  # 3000 nominal; pairs shift a little
            self.assertTrue(2400 <= n <= 3600, (intent, n))
        for r in rows:
            if r["intent"] == "due":
                self.assertEqual(r["category"], "due_account")
            if r["intent"] == "payment_received":
                self.assertEqual(r["category"], "payment_account")

    def test_return_adjustment_pool_has_no_due_payment(self):
        counts = collections.Counter(
            r["intent"] for r in return_adjustment_rows(12000))
        self.assertNotIn("due", counts)
        self.assertNotIn("payment_received", counts)
        self.assertGreater(counts["return"], 2000)
        self.assertGreater(counts["stock_out"], 2000)


@unittest.skipUnless(os.path.exists(V7), "store_model_v7_int8.npz not built")
class V7CandidateTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from store_direction.model import (StoreModel, accuracy_X, build_X,
                                           evaluate, load_dev_main)
        cls.model = StoreModel(V7)
        cls.held = cases.heldout_rows()
        cls.held_eval = evaluate(cls.model, cls.held)
        dev, unseen = load_dev_main(), cases.unseen_rows()
        cls.dev_acc = accuracy_X(cls.model, build_X(dev, cls.model.dim), dev)
        cls.unseen_acc = accuracy_X(
            cls.model, build_X(unseen, cls.model.dim), unseen)

    def test_validation_floors(self):
        # v7 measured: dev .8360 held .8713 unseen .6944 (results_v7.json);
        # floors ~1.5-2.5pt below measured, above v6 (.7829/.7588/.6875).
        self.assertGreaterEqual(self.dev_acc["combined_acc"], 0.82)
        self.assertGreaterEqual(self.held_eval["combined_acc"], 0.85)
        self.assertGreaterEqual(self.unseen_acc["combined_acc"], 0.67)

    def test_due_and_return_not_collapsed(self):
        per = self.held_eval["per_intent"]
        self.assertGreaterEqual(per["due"]["combined_acc"], 0.55)  # meas .602
        self.assertGreaterEqual(per["return"]["combined_acc"], 0.95)  # meas 1.0


if __name__ == "__main__":
    unittest.main()
