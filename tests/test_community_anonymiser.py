"""Community anonymiser + queue stub mirror tests."""
import json
import re
import unittest

from tests.reference.anonymiser import (DISCLOSURE_BN, DISCLOSURE_EN,
                                        TERMS_VERSION, CommunityQueue,
                                        Consent, Correction, anonymise)

FULL = Correction(
    "Send 200 taka to Arif in bkash on 14/12/2026, ref TXN123456, "
    "phone 01712345678, mail arif@example.com",
    "personal", "transfer", "cat.transfer",
    predicted_intent="expense", predicted_category_id="cat.other",
    person="Arif", account="bkash", known_names=["Arif"])


def consented():
    return Consent(donation_opt_in=True, community_terms_accepted=True,
                   terms_version=TERMS_VERSION, preview_acknowledged=True,
                   adult_confirmed=True)


class AnonymiserTest(unittest.TestCase):
    def test_strips_names_amounts_accounts_dates_ids(self):
        out = anonymise(FULL)
        pattern = out["payload"]["pattern"]
        for leaked in ["Arif", "200", "bkash", "14/12/2026", "TXN123456",
                       "01712345678", "arif@example.com"]:
            self.assertNotIn(leaked, pattern)
        for ph in ["<PERSON>", "<AMOUNT>", "<ACCOUNT>", "<DATE>", "<ID>"]:
            self.assertIn(ph, pattern)
        self.assertFalse(re.search(r"\d", pattern))
        self.assertEqual(out["payload"]["correction_kind"], "both")

    def test_bangla_digits_name_suffix_and_rail_suffix(self):
        out = anonymise(Correction("রহিমের বাকি ১২০০ টাকা বিকাশে", "store",
                                   "due", "cat.other", person="রহিম"))
        self.assertEqual(out["payload"]["pattern"],
                         "<PERSON> বাকি <AMOUNT> <ACCOUNT>")

    def test_amount_in_words_stripped(self):
        out = anonymise(Correction(
            "paid five hundred taka for medicine to Nusrat", "personal",
            "expense", "cat.health", person="Nusrat"))
        self.assertNotIn("five", out["payload"]["pattern"])
        self.assertIn("<AMOUNT>", out["payload"]["pattern"])

    def test_unknown_capitalised_name_stripped(self):
        out = anonymise(Correction("spent 300 taka with Tanvir at bazar",
                                   "personal", "expense", "cat.groceries"))
        self.assertNotIn("Tanvir", out["payload"]["pattern"])

    def test_payload_has_no_identifiers_or_timestamp(self):
        payload = anonymise(FULL)["payload"]
        self.assertEqual(set(payload), {
            "schema_version", "mode", "pattern", "predicted_intent",
            "predicted_category_id", "corrected_intent",
            "corrected_category_id", "correction_kind", "terms_version"})
        json.dumps(payload)  # preview is exact, serialisable JSON

    def test_non_canonical_category_rejected(self):
        with self.assertRaises(ValueError):
            anonymise(Correction("spent 300 on lunch", "personal",
                                 "expense", "dining"))

    def test_nothing_reusable_rejected(self):
        with self.assertRaises(ValueError):
            anonymise(Correction("500 taka", "personal", "expense",
                                 "cat.other"))


class QueueStubTest(unittest.TestCase):
    def test_preview_shows_disclosure_and_no_network(self):
        q = CommunityQueue(Consent())
        preview = q.preview(FULL)
        self.assertEqual(preview["disclosure_en"], DISCLOSURE_EN)
        self.assertEqual(preview["disclosure_bn"], DISCLOSURE_BN)
        self.assertEqual(preview["network"], "none_stub")
        self.assertIn("Nothing is sent by this build", DISCLOSURE_EN)

    def test_enqueue_requires_opt_in_terms_preview_adult(self):
        for mutate in [
                lambda c: setattr(c, "donation_opt_in", False),
                lambda c: setattr(c, "community_terms_accepted", False),
                lambda c: setattr(c, "terms_version", "old"),
                lambda c: setattr(c, "preview_acknowledged", False),
                lambda c: setattr(c, "adult_confirmed", False)]:
            consent = consented()
            mutate(consent)
            with self.assertRaises(PermissionError):
                CommunityQueue(consent).enqueue(FULL)

    def test_enqueue_flush_stub_delete_withdraw(self):
        q = CommunityQueue(consented())
        item = q.enqueue(FULL)
        self.assertEqual(len(q), 1)
        self.assertEqual(q.flush(),
                         {"sent": 0, "queued": 1, "network": "none_stub"})
        self.assertEqual(len(q), 1)          # stub retains, sends nothing
        self.assertTrue(q.delete(item))
        self.assertFalse(q.delete(item))
        q.enqueue(FULL)
        self.assertEqual(q.withdraw_all(), 1)
        self.assertEqual(len(q), 0)
        self.assertFalse(q.consent.donation_opt_in)
        self.assertFalse(q.consent.community_terms_accepted)
        with self.assertRaises(PermissionError):
            q.enqueue(FULL)


if __name__ == "__main__":
    unittest.main()
