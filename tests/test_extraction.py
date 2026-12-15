"""Regression tests for the deterministic extraction layer.

Authored cases (construction checks, not a real-world accuracy claim).
Reference date fixed: 2026-12-14 is a Monday.
"""
import unittest
from datetime import date

from extraction import extract

REF = date(2026, 12, 14)


def run(text, ref=REF):
    return extract(text, reference_date=ref)


class AmountTest(unittest.TestCase):
    def assertAmount(self, text, value, status="resolved"):
        r = run(text)
        self.assertEqual((r["amount"]["value"], r["amount"]["status"]),
                         (value, status), text)
        return r

    def test_bangla_digits_and_mixed(self):
        self.assertAmount("বাজারে ৫০০ টাকা খরচ", 500)
        self.assertAmount("১2৩ টাকা", 123)
        self.assertAmount("৫০০টাকা", 500)
        self.assertAmount("500taka bazar", 500)
        self.assertAmount("৳500 bazar", 500)
        self.assertAmount("taka 500 bazar", 500)

    def test_grouping_indian_and_western(self):
        self.assertAmount("1,00,000 taka", 100000)
        self.assertAmount("100,000 taka", 100000)
        self.assertAmount("১,০০,০০০ টাকা", 100000)

    def test_malformed_grouping_is_unresolved_not_guessed(self):
        r = run("1,0,000 taka")
        self.assertIsNone(r["amount"]["value"])
        self.assertIn("malformed_number", r["needs_confirmation"])

    def test_decimals_and_poisha(self):
        self.assertAmount("500.50 taka", 500.5)
        self.assertAmount("৪৫০.৫০ টাকা", 450.5)
        self.assertAmount("450 taka 50 poisha", 450.5)

    def test_lakh_crore_digit_forms(self):
        self.assertAmount("2 lakh taka", 200000)
        self.assertAmount("2.5 lakh taka", 250000)
        self.assertAmount("১.৫ কোটি টাকা", 15000000)
        self.assertAmount("5k taka salary", 5000)
        self.assertAmount("3 hajar taka", 3000)

    def test_number_words_banglish(self):
        self.assertAmount("dui lakh ponchash hajar taka", 250000)
        self.assertAmount("ek lakh bish hajar taka", 120000)
        self.assertAmount("der lakh taka", 150000)
        self.assertAmount("arai hajar taka", 2500)
        self.assertAmount("sare tin hajar taka", 3500)
        self.assertAmount("eksho taka", 100)
        self.assertAmount("charsho taka", 400)
        self.assertAmount("shat taka bazar", 60)

    def test_number_words_bangla_and_english(self):
        self.assertAmount("পাঁচ হাজার টাকা", 5000)
        self.assertAmount("দুই লাখ টাকা বেতন", 200000)
        self.assertAmount("সাড়ে তিন হাজার টাকা", 3500)
        self.assertAmount("five hundred taka", 500)
        self.assertAmount("two lakh taka", 200000)

    def test_bare_number_is_amount_but_year_is_ambiguous(self):
        self.assertAmount("rickshaw 80", 80)
        r = run("2026")
        self.assertEqual(r["numbers"][0]["reason"], "year_or_amount")
        self.assertIsNone(r["amount"]["value"])

    def test_phone_and_time_are_not_money(self):
        r = self.assertAmount("01712345678 e 500 taka pathao", 500)
        self.assertEqual(len(r["amounts"]), 1)
        r = self.assertAmount("5 tay bazar 500 taka", 500)
        self.assertIsNone(r["quantity"])
        self.assertAmount("5:30 e bazar 500 taka", 500)

    def test_percent_is_not_amount(self):
        r = self.assertAmount("10% discount diye 450 taka dilam", 450)
        self.assertEqual([n["kind"] for n in r["numbers"]],
                         ["percent", "amount"])


class MultipleNumbersTest(unittest.TestCase):
    def test_two_amounts_never_summed_or_picked(self):
        r = run("bazar 500, osudh 300 taka")
        self.assertIsNone(r["amount"]["value"])
        self.assertEqual(r["amount"]["status"], "ambiguous")
        self.assertEqual(r["amount"]["candidates"], [500, 300])
        self.assertIn("multiple_amounts", r["needs_confirmation"])

    def test_price_discount_paid_all_listed(self):
        r = run("dam 500 taka discount 50 taka dilam 450 taka")
        self.assertEqual(r["amount"]["candidates"], [500, 50, 450])
        self.assertEqual(r["amount"]["status"], "ambiguous")

    def test_unit_price_only_derives_but_asks(self):
        r = run("proti ta 500 taka, 10 ta nilam")
        self.assertIsNone(r["amount"]["value"])
        self.assertEqual(r["amount"]["derived_total"], 5000)
        self.assertIn("unit_price_only", r["needs_confirmation"])

    def test_kore_is_unit_price(self):
        r = run("500 kore 10 ta shirt nilam")
        self.assertEqual(r["amount"]["derived_total"], 5000)
        self.assertEqual(r["amount"]["status"], "ambiguous")

    def test_total_consistent_with_unit_price_resolves(self):
        r = run("mot 5000 taka proti ta 500 taka 10 ta shirt")
        self.assertEqual((r["amount"]["value"], r["amount"]["status"]),
                         (5000, "resolved"))

    def test_total_inconsistent_with_unit_price_asks(self):
        r = run("mot 4500 taka proti ta 500 taka 10 ta shirt")
        self.assertEqual(r["amount"]["status"], "ambiguous")
        self.assertEqual(r["amount"]["reason"], "unit_total_mismatch")
        self.assertEqual(r["amount"]["candidates"], [4500, 5000])


class QuantityTest(unittest.TestCase):
    def assertQty(self, text, value, unit, status="resolved"):
        q = run(text)["quantity"]
        self.assertEqual((q["value"], q["unit"], q["status"]),
                         (value, unit, status), text)

    def test_quantity_vs_amount(self):
        r = run("Dokane 10 ta shirt bikri 5000 taka")
        self.assertEqual(r["quantity"]["value"], 10)
        self.assertEqual(r["amount"]["value"], 5000)
        self.assertQty("2 kg chal 160 taka", 2, "kg")
        self.assertQty("500 gram mach 300 taka", 500, "g")
        self.assertQty("tin ta shirt 900 taka", 3, "piece")
        self.assertQty("sat ta dim 70 taka", 7, "piece")

    def test_dozen_and_fraction_units(self):
        self.assertQty("3 dozen dim 360 taka", 36, "piece")
        self.assertQty("ordhek kg chal 80 taka", 0.5, "kg")
        self.assertQty("der kg mach 600 taka", 1.5, "kg")

    def test_unmarked_quantity_is_inferred_and_asked(self):
        self.assertQty("10 shirt 5000 taka", 10, "piece", "ambiguous")
        self.assertQty("shirt 10 5000 taka", 10, "piece", "ambiguous")

    def test_quantity_only_has_no_amount(self):
        r = run("10 ta shirt")
        self.assertIsNone(r["amount"]["value"])
        self.assertEqual(r["amount"]["status"], "none")


class RefundSignTest(unittest.TestCase):
    def test_explicit_negative_is_ambiguous_magnitude(self):
        r = run("-500 taka")
        self.assertEqual(r["amount"]["value"], 500)
        self.assertEqual(r["amount"]["status"], "ambiguous")
        self.assertEqual(r["amount"]["sign"], "negative")
        self.assertIn("explicit_negative", r["needs_confirmation"])

    def test_parenthesised_is_ambiguous(self):
        r = run("(500) taka")
        self.assertEqual(r["amount"]["reason"], "parenthesised_amount")

    def test_refund_direction_from_cues(self):
        r = run("500 taka ferot pelam")
        self.assertEqual((r["amount"]["direction"], r["amount"]["status"]),
                         ("in", "resolved"))
        r = run("customer ke 500 taka ferot dilam")
        self.assertEqual(r["amount"]["direction"], "out")

    def test_bare_refund_direction_unknown(self):
        r = run("refund 500 taka")
        self.assertEqual(r["amount"]["direction"], "unknown")
        self.assertEqual(r["amount"]["status"], "ambiguous")
        self.assertIn("refund_direction", r["needs_confirmation"])

    def test_negative_refund_double_ambiguous(self):
        r = run("refund -500 taka")
        self.assertEqual(r["amount"]["status"], "ambiguous")
        self.assertEqual(r["amount"]["reason"], "negative_refund")
        self.assertEqual(r["amount"]["value"], 500)


class DateTest(unittest.TestCase):
    def assertDate(self, text, iso, status="resolved"):
        d = run(text)["date"]
        self.assertEqual((d["iso"], d["status"]), (iso, status), text)
        return d

    def test_relative_days(self):
        self.assertDate("ajke bazar 500 taka", "2026-12-14")
        self.assertDate("gotokal bazar 500 taka", "2026-12-13")
        self.assertDate("agamikal bazar 500 taka", "2026-12-15")
        self.assertDate("আজকে বাজার ৫০০ টাকা", "2026-12-14")
        self.assertDate("গতকাল বাজার ৫০০ টাকা", "2026-12-13")

    def test_n_days_ago_later_digit_and_word(self):
        self.assertDate("3 din age osudh 450 taka", "2026-12-11")
        self.assertDate("tin din age bazar 500", "2026-12-11")
        self.assertDate("2 din pore rent 15000", "2026-12-16")
        self.assertDate("৩ দিন আগে বাজার ৫০০", "2026-12-11")

    def test_porshu_and_kal_ambiguous_alone(self):
        d = self.assertDate("porshu bazar 500 taka", None, "ambiguous")
        self.assertEqual(d["candidates"], ["2026-12-12", "2026-12-16"])
        self.assertDate("goto porshu bazar 500 taka", "2026-12-12")
        self.assertDate("agami porshu bazar 500 taka", "2026-12-16")
        self.assertDate("kal bazar 500 taka", None, "ambiguous")

    def test_weekday_needs_direction(self):
        self.assertDate("agami shukrobar rent 15000 taka", "2026-12-18")
        self.assertDate("goto shukrobar rent 15000 taka", "2026-12-11")
        self.assertDate("shukrobar rent 15000 taka", None, "ambiguous")

    def test_absolute_dates(self):
        self.assertDate("2026-12-12 bazar 500", "2026-12-12")
        self.assertDate("25/12/2026 bazar 500", "2026-12-25")
        self.assertDate("12 December 2026 bazar 500", "2026-12-12")
        self.assertDate("১২ ডিসেম্বর ২০২৬ বাজার ৫০০", "2026-12-12")

    def test_day_month_order_ambiguous(self):
        d = self.assertDate("05/06/2026 bazar 500", None, "ambiguous")
        self.assertEqual(d["candidates"], ["2026-06-05", "2026-05-06"])

    def test_invalid_and_yearless_dates_unresolved(self):
        d = self.assertDate("31/02/2026 bazar 500", None, "unresolved")
        self.assertEqual(d["reason"], "invalid_date")
        d = self.assertDate("12/12 bazar 500 taka", None, "unresolved")
        self.assertEqual(d["reason"], "year_missing")

    def test_approximate_period_has_no_exact_date(self):
        d = self.assertDate("goto soptahe bazar 500 taka", None, "unresolved")
        self.assertEqual(d["offset_days"], -7)
        self.assertEqual(d["reason"], "approximate_period")

    def test_relative_without_reference_stays_unresolved(self):
        d = run("gotokal bazar 500 taka", ref=None)["date"]
        self.assertEqual((d["iso"], d["status"], d["offset_days"]),
                         (None, "unresolved", -1))
        self.assertEqual(d["reason"], "reference_date_missing")

    def test_multiple_dates_ambiguous(self):
        d = run("ajke gotokal bazar 500 taka")["date"]
        self.assertEqual(d["status"], "ambiguous")
        self.assertEqual(d["reason"], "multiple_dates")

    def test_date_numbers_are_not_amounts(self):
        r = run("12/12/2026 bazar 500")
        self.assertEqual([a["value"] for a in r["amounts"]], [500])


class EntityTest(unittest.TestCase):
    def test_known_person_and_account(self):
        r = run("Arif ke bkash e 200 pathailam")
        self.assertEqual((r["person"]["value"], r["person"]["status"]),
                         ("Arif", "known"))
        self.assertEqual((r["account"]["value"], r["account"]["status"]),
                         ("bKash", "known"))
        r = run("আম্মুর ওষুধ ৪৫০ টাকা")
        self.assertEqual(r["person"]["value"], "mom")
        r = run("Ammur osudh 450 taka")
        self.assertEqual((r["person"]["value"], r["amount"]["value"]),
                         ("mom", 450))

    def test_unseen_person_captured_not_canonicalised(self):
        r = run("imran ke 300 pathao")
        self.assertEqual((r["person"]["value"], r["person"]["status"]),
                         ("Imran", "unseen"))
        self.assertIn("unseen_person", r["needs_confirmation"])
        r = run("paid to imran 500 taka")
        self.assertEqual(r["person"]["status"], "unseen")
        r = run("ইমরানকে ৭৫০ টাকা পাঠালাম")
        self.assertEqual((r["person"]["value"], r["person"]["status"]),
                         ("ইমরান", "unseen"))

    def test_generic_customer_supplier_unresolved(self):
        r = run("customer baki 1200 taka")
        self.assertEqual(r["person"]["status"], "unresolved")
        self.assertIn("customer_name", r["needs_confirmation"])
        r = run("supplier ke 20000 taka dilam")
        self.assertIn("supplier_name", r["needs_confirmation"])

    def test_multiple_persons_accounts_ambiguous(self):
        r = run("Arif ar Rahim ke 500 dilam")
        self.assertEqual(r["person"]["status"], "ambiguous")
        self.assertEqual(r["person"]["candidates"], ["Arif", "Rahim"])
        r = run("bkash ar nagad e 500 dilam")
        self.assertEqual(r["account"]["status"], "ambiguous")
        self.assertEqual(r["account"]["candidates"], ["bKash", "Nagad"])

    def test_nagad_cash_ambiguity(self):
        r = run("নগদ ৫০০ টাকা দিলাম")
        self.assertEqual(r["account"]["status"], "ambiguous")
        self.assertEqual(r["account"]["candidates"], ["Nagad", "cash"])
        self.assertEqual(run("নগদে ৫০০ টাকা পাঠালাম")["account"]["value"],
                         "Nagad")
        self.assertEqual(run("নগদ টাকা ৫০০ হাতে দিলাম")["account"]["value"],
                         "cash")
        self.assertEqual(run("nogod e 300 pathao")["account"]["value"],
                         "Nagad")

    def test_known_and_ambiguous_brand(self):
        r = run("coca cola 60 taka")
        self.assertEqual((r["brand"]["status"], r["brand"]["category"]),
                         ("known", "soft_drink"))
        r = run("Pran 60 taka")
        self.assertEqual(r["brand"]["status"], "ambiguous")
        self.assertIsNone(r["brand"]["category"])
        self.assertTrue(r["brand"]["candidates"])

    def test_unseen_brand_surface_only_no_category_guess(self):
        # Frooto became a known brand in the 2026-12-15 lexicon expansion
        for text in ("Zqxcola 60 taka", "zqxcola 60 taka"):
            r = run(text)
            self.assertEqual(r["brand"]["status"], "unseen", text)
            self.assertIsNone(r["brand"]["category"], text)
            self.assertIn("unseen_brand_or_item", r["needs_confirmation"])

    def test_no_entity_is_none_not_unresolved(self):
        r = run("bazar 500 taka")
        self.assertEqual(r["person"]["status"], "none")
        self.assertEqual(r["account"]["status"], "none")
        self.assertEqual(r["needs_confirmation"], [])


if __name__ == "__main__":
    unittest.main()
