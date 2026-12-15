"""Store v8 guards: template disjointness, unseen-token absence,
exact pool balance, and (if built) v8 candidate selection floor.
Dev/held-out/unseen are validation sets for v8, not blind tests;
the candidate is saved only if its selection beats v7-B (80.06%)."""
import collections, os, unittest

from store_direction import cases
from store_direction.augment_v8 import (PAIRS_V8, TEMPLATES_V8,
                                        balanced_v8_rows, negation_only_rows)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V8 = os.path.join(ROOT, "store_model_v8_int8.npz")


def _v8_templates():
    t = {x for *_, x in TEMPLATES_V8}
    t |= {x for _, variants in PAIRS_V8 for _, x in variants}
    return t


class V8DisjointnessTest(unittest.TestCase):
    def test_v8_templates_disjoint_from_heldout_unseen_dev_test(self):
        from experiments import train_store as S
        from exp_devset.devset import STORE_T
        v8 = _v8_templates()
        self.assertFalse(v8 & {t for *_, t in cases.HELDOUT_TEMPLATES})
        self.assertFalse(v8 & {t for *_, t in cases.UNSEEN_TEMPLATES})
        self.assertFalse(v8 & {t for v in STORE_T.values() for t, _ in v})
        self.assertFalse(v8 & {t for v in S.TEST_T.values() for t in v})

    def test_unseen_synonyms_absent_from_v8(self):
        text = " ".join(_v8_templates()).lower()
        for token in ("udhar", "উধার", "khata saf", "খাতা সাফ", "on tick",
                      "ghureye", "ঘুরিয়ে", "pocha", "পচা", "jhuliye",
                      "ঝুলিয়ে", "wholesale", "paikari", "পাইকারি"):
            self.assertNotIn(token, text)

    def test_balanced_pool_exactly_balanced_and_labelled(self):
        rows = balanced_v8_rows(12000)
        counts = collections.Counter(r["intent"] for r in rows)
        self.assertEqual(set(counts), {"due", "payment_received", "return",
                                       "stock_out", "sell", "purchase"})
        self.assertTrue(all(n == 2000 for n in counts.values()), counts)
        for r in rows:
            if r["intent"] == "due":
                self.assertEqual(r["category"], "due_account")
            if r["intent"] == "payment_received":
                self.assertEqual(r["category"], "payment_account")

    def test_negation_only_pool_is_stock_return_only(self):
        counts = collections.Counter(
            r["intent"] for r in negation_only_rows(12000))
        self.assertEqual(counts, {"stock_out": 6000, "return": 6000})


@unittest.skipUnless(os.path.exists(V8), "store_model_v8_int8.npz not built")
class V8CandidateTest(unittest.TestCase):
    def test_selection_beats_v7(self):
        from store_direction.model import (StoreModel, accuracy_X, build_X,
                                           load_dev_main)
        model = StoreModel(V8)
        accs = []
        for rows in (load_dev_main(), cases.heldout_rows(),
                     cases.unseen_rows()):
            accs.append(accuracy_X(model, build_X(rows, model.dim),
                                   rows)["combined_acc"])
        # v7-B selection 0.8006 (docs/STORE-V7.md); candidate saved only
        # if it beat that on the same validation score.
        self.assertGreater(sum(accs) / 3, 0.8006)


if __name__ == "__main__":
    unittest.main()
