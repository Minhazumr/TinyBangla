"""Taxonomy consultant behaviour, verified against the real
taxonomy/taxonomy.py + taxonomy/taxonomy.json that the Kotlin
TaxonomyConsultant mirrors. Run: python3 -m unittest discover -s tests
"""
import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "taxonomy"))
from taxonomy import (BlockedNearDuplicate, ConfirmationRequired,  # noqa: E402
                      Taxonomy, UnknownCategory, edit_ratio, ngram_cosine)


class TaxonomyConsultantTest(unittest.TestCase):
    def setUp(self):
        self.tax = Taxonomy.load()
        self.tax.data = copy.deepcopy(self.tax.data)
        self.tax.categories = {c["id"]: c for c in self.tax.data["categories"]}
        self.tax._rebuild_index()

    def test_alias_exact_soft_drink_family_one_id(self):
        for label in ["soft drink", "drink", "beverage", "কোমল পানীয়",
                      "পানীয়", "komol paniyo", "cat.beverage", "soft_drink"]:
            self.assertEqual(self.tax.model_output(label, "personal"),
                             "cat.beverage", label)

    def test_alias_exact_bazar_and_osudh_families(self):
        for label in ["bazar", "bajar", "বাজার", "groceries"]:
            self.assertEqual(self.tax.resolve(label, "store"), "cat.groceries")
        for label in ["osudh", "ঔষধ", "medicine", "health"]:
            self.assertEqual(self.tax.resolve(label, "personal"), "cat.health")

    def test_unknown_never_invents_id(self):
        with self.assertRaises(UnknownCategory):
            self.tax.model_output("pet care", "personal")

    def test_similarity_edit_distance_and_ngram(self):
        self.assertGreater(edit_ratio("transprot", "transport"), 0.82)
        self.assertGreater(ngram_cosine("beverge", "beverage"), 0.62)
        top = self.tax.similar("beverge", "personal")[0]
        self.assertEqual(top.canonical_id, "cat.beverage")
        self.assertIn(top.method, ("edit_distance", "ngram_cosine"))

    def test_proposal_only_creates_nothing(self):
        before = len(self.tax.categories)
        p = self.tax.propose("pet care", "personal")
        self.assertEqual(p.status, "awaiting_confirmation")
        self.assertEqual(len(self.tax.categories), before)
        self.assertIsNone(self.tax.resolve("pet care", "personal"))

    def test_confirm_requires_user_confirmation(self):
        p = self.tax.propose("pet care", "personal")
        with self.assertRaises(ConfirmationRequired):
            self.tax.confirm(p, user_confirmed=False)
        self.tax.confirm(p, user_confirmed=True)
        self.assertEqual(p.status, "created")
        self.assertEqual(self.tax.resolve("pet care", "personal"),
                         "cat.pet_care")

    def test_near_duplicate_blocked_then_merged(self):
        p = self.tax.propose("fizzy drink", "personal")
        self.assertEqual(p.status, "needs_merge_decision")
        self.assertEqual(p.candidates[0].canonical_id, "cat.beverage")
        with self.assertRaises(BlockedNearDuplicate):
            self.tax.confirm(p, user_confirmed=True, decision="create")
        self.tax.confirm(p, user_confirmed=True, decision="merge")
        self.assertEqual(p.canonical_id, "cat.beverage")
        self.assertEqual(self.tax.resolve("fizzy drink", "personal"),
                         "cat.beverage")

    def test_existing_label_refused_as_new(self):
        p = self.tax.propose("beverage", "personal")
        self.assertEqual(p.status, "existing")
        with self.assertRaises(BlockedNearDuplicate):
            self.tax.confirm(p, user_confirmed=True)

    def test_merge_tombstone_keeps_resolving(self):
        self.tax.merge_categories("cat.dining", "cat.groceries",
                                  user_confirmed=True)
        tomb = self.tax.categories["cat.dining"]
        self.assertEqual(tomb["status"], "merged")
        self.assertEqual(tomb["merged_into"], "cat.groceries")
        self.assertEqual(self.tax.resolve("cat.dining"), "cat.groceries")
        self.assertEqual(self.tax.resolve("restaurant", "personal"),
                         "cat.groceries")

    def test_merge_requires_confirmation(self):
        with self.assertRaises(ConfirmationRequired):
            self.tax.merge_categories("cat.dining", "cat.groceries",
                                      user_confirmed=False)


if __name__ == "__main__":
    unittest.main()
