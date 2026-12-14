"""Tests: alias collapse, near-duplicate block/merge, new-category path,
user-confirmation gate. Run: python3 -m unittest test_taxonomy -v"""
import copy
import unittest

from taxonomy import (BlockedNearDuplicate, ConfirmationRequired, Taxonomy,
                      UnknownCategory, edit_ratio, ngram_cosine, normalize)


class TaxonomyTest(unittest.TestCase):
    def setUp(self):
        self.tax = Taxonomy.load()  # fresh copy; mutations stay in-memory

    # -- alias collapse: one canonical ID ------------------------------------
    def test_soft_drink_variants_collapse_to_one_id(self):
        variants = ["soft drink", "Soft Drinks", "soft_drink", "drink",
                    "drinks", "beverage", "Beverages", "cold drink",
                    "কোমল পানীয়", "পানীয়", "komol paniyo", "paniyo",
                    "cat.beverage", "beverage "]
        ids = {self.tax.model_output(v, "personal") for v in variants}
        self.assertEqual(ids, {"cat.beverage"})

    def test_bazar_and_osudh_alias_families_collapse(self):
        for v in ["bazar", "bajar", "bazaar", "বাজার", "groceries",
                  "grocery", "mudi bazar", "কাঁচা বাজার"]:
            self.assertEqual(self.tax.resolve(v, "personal"),
                             "cat.groceries", v)
        for v in ["osudh", "oshudh", "ঔষধ", "ওষুধ", "medicine", "health",
                  "স্বাস্থ্য", "pharmacy"]:
            self.assertEqual(self.tax.resolve(v, "personal"),
                             "cat.health", v)
        # Same canonical concept, different legacy head label per mode.
        self.assertEqual(self.tax.legacy_label("cat.health", "personal"),
                         "health")
        self.assertEqual(self.tax.legacy_label("cat.health", "store"),
                         "medicine")
        self.assertEqual(self.tax.legacy_label("cat.groceries", "store"),
                         "grocery_goods")
        self.assertEqual(self.tax.legacy_label("cat.beverage", "personal"),
                         "dining")  # interim lossy mapping until retrain

    def test_legacy_head_labels_resolve_to_canonical(self):
        self.assertEqual(self.tax.resolve("grocery_goods", "store"),
                         "cat.groceries")
        self.assertEqual(self.tax.resolve("utility_bill", "store"),
                         "cat.utilities")
        self.assertEqual(self.tax.resolve("bills", "personal"),
                         "cat.utilities")
        self.assertEqual(self.tax.resolve("shop_rent", "store"), "cat.rent")
        self.assertEqual(self.tax.resolve("other_store", "store"), "cat.other")

    def test_bangla_normalization_keeps_vowel_signs(self):
        # Regression: \w-based normalization collapsed বিল/বালু, স্কুল/স্কেল.
        self.assertNotEqual(normalize("বিল"), normalize("বালু"))
        self.assertEqual(self.tax.resolve("বিল"), "cat.utilities")
        self.assertEqual(self.tax.resolve("বালু"), "cat.hardware")
        self.assertEqual(self.tax.resolve("স্কুল"), "cat.education")
        self.assertEqual(self.tax.resolve("স্কেল"), "cat.stationery")

    def test_taxonomy_json_is_valid_and_aliases_unique(self):
        self.assertEqual(self.tax.validate(), [])
        self.assertGreaterEqual(len(self.tax.categories), 26)
        for cat in self.tax.data["categories"]:
            self.assertTrue(cat["aliases"], cat["id"])
            self.assertTrue(cat["applies_to"], cat["id"])

    def test_model_output_never_invents_an_id(self):
        with self.assertRaises(UnknownCategory):
            self.tax.model_output("pet care", "personal")

    # -- similarity primitives -------------------------------------------------
    def test_similarity_primitives(self):
        self.assertEqual(edit_ratio("beverage", "beverage"), 1.0)
        self.assertGreater(edit_ratio("transprot", "transport"), 0.82)
        self.assertGreater(ngram_cosine("rentt", "rent"), 0.82)
        self.assertLess(edit_ratio("pet care", "health"), 0.62)

    # -- near-duplicate: blocked, then merged ---------------------------------
    def test_existing_alias_proposal_cannot_create_duplicate(self):
        p = self.tax.propose("Beverage", "personal")
        self.assertEqual((p.status, p.canonical_id),
                         ("existing", "cat.beverage"))
        with self.assertRaises(BlockedNearDuplicate):
            self.tax.confirm(p, user_confirmed=True, decision="create")

    def test_near_duplicate_blocked_then_merged_as_alias(self):
        for label, target in [("fizzy drink", "cat.beverage"),
                              ("beverge", "cat.beverage"),
                              ("medicin", "cat.health"),
                              ("transprot", "cat.transport")]:
            tax = Taxonomy.load()
            p = tax.propose(label, "personal")
            self.assertEqual(p.status, "needs_merge_decision", label)
            self.assertEqual(p.candidates[0].canonical_id, target, label)
            self.assertGreaterEqual(p.candidates[0].score, 0.82, label)
            # Creation blocked even with confirmation, absent override.
            with self.assertRaises(BlockedNearDuplicate):
                tax.confirm(p, user_confirmed=True, decision="create")
            # Normal path: merge -> label becomes alias of existing ID.
            done = tax.confirm(p, user_confirmed=True, decision="merge")
            self.assertEqual((done.status, done.canonical_id),
                             ("merged", target))
            self.assertEqual(tax.model_output(label, "personal"), target)

    def test_near_duplicate_distinct_only_with_explicit_override(self):
        # 'wealth' is 1 edit from 'health' but genuinely distinct: the user
        # may create it only after seeing the candidate + explicit override.
        p = self.tax.propose("wealth", "personal")
        self.assertEqual(p.status, "needs_merge_decision")
        self.assertEqual(p.candidates[0].canonical_id, "cat.health")
        with self.assertRaises(BlockedNearDuplicate):
            self.tax.confirm(p, user_confirmed=True, decision="create")
        done = self.tax.confirm(p, user_confirmed=True, decision="create",
                                distinct_override=True)
        self.assertEqual((done.status, done.canonical_id),
                         ("created", "cat.wealth"))

    # -- truly new category + confirmation gate --------------------------------
    def test_truly_new_category_proposal_path(self):
        p = self.tax.propose("pet care", "personal")
        self.assertEqual(p.status, "awaiting_confirmation")
        self.assertTrue(all(c.score < 0.82 for c in p.candidates))
        # Proposing created nothing.
        self.assertIsNone(self.tax.resolve("pet care", "personal"))
        done = self.tax.confirm(p, user_confirmed=True, decision="create")
        self.assertEqual((done.status, done.canonical_id),
                         ("created", "cat.pet_care"))
        self.assertEqual(self.tax.model_output("pet care", "personal"),
                         "cat.pet_care")
        # The new ID now blocks its own duplicates.
        again = self.tax.propose("Pet Care", "personal")
        self.assertEqual((again.status, again.canonical_id),
                         ("existing", "cat.pet_care"))

    def test_user_confirmation_gate(self):
        p = self.tax.propose("pet care", "personal")
        with self.assertRaises(ConfirmationRequired):
            self.tax.confirm(p, user_confirmed=False, decision="create")
        self.assertIsNone(self.tax.resolve("pet care", "personal"))
        q = self.tax.propose("fizzy drink", "personal")
        with self.assertRaises(ConfirmationRequired):
            self.tax.confirm(q, user_confirmed=False, decision="merge")
        self.assertIsNone(self.tax.resolve("fizzy drink", "personal"))

    def test_reject_and_double_confirm(self):
        p = self.tax.propose("pet care", "personal")
        self.assertEqual(self.tax.confirm(
            p, user_confirmed=True, decision="reject").status, "rejected")
        with self.assertRaises(Exception):
            self.tax.confirm(p, user_confirmed=True, decision="create")

    # -- merge-duplicates workflow (category level) ----------------------------
    def test_merge_categories_tombstones_and_redirects(self):
        data = copy.deepcopy(self.tax.data)
        data["categories"].append({
            "id": "cat.soft_drink", "name": "Soft drink",
            "applies_to": ["personal"], "status": "active",
            "legacy_labels": {}, "aliases": ["soda pop", "ঠান্ডা পানীয়"]})
        tax = Taxonomy(data)
        with self.assertRaises(ConfirmationRequired):
            tax.merge_categories("cat.soft_drink", "cat.beverage",
                                 user_confirmed=False)
        tax.merge_categories("cat.soft_drink", "cat.beverage",
                             user_confirmed=True)
        # Old ID and its aliases keep resolving, to the canonical target.
        self.assertEqual(tax.resolve("cat.soft_drink"), "cat.beverage")
        self.assertEqual(tax.resolve("soda pop"), "cat.beverage")
        self.assertEqual(tax.resolve("ঠান্ডা পানীয়"), "cat.beverage")
        self.assertEqual(tax.categories["cat.soft_drink"]["status"], "merged")
        self.assertEqual(tax.validate(), [])


if __name__ == "__main__":
    unittest.main()
