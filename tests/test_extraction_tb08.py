"""TB-08: Bangla amount extraction NFC + fractional compounds.

Repro (pre-fix): precomposed দেড় (U+09DC) হাজার extracted no amount;
আড়াইশো / আড়াইশ / আড়াই শ টাকা and সাড়ে তিনশ extracted no amount;
সাড়ে ৫০০ silently extracted 500. Kotlin parity cases live in
kotlin/src/test/kotlin/tinymodel/ContractTest.kt.
"""
import unicodedata
import unittest
from datetime import date

from extraction import extract

REF = date(2026, 12, 14)

# Explicit escapes: literal Bangla in an editor may be re-normalised.
DER_PRE = "\u09a6\u09c7\u09dc"  #  দ + ে + U+09DC (precomposed ড়)
ARAI_PRE = "\u0986\u09dc\u09be\u0987"  #  আ + U+09DC + া + ই
SARE_PRE = "\u09b8\u09be\u09dc\u09c7"  #  স + া + U+09DC + ে
SHO_DECOMP = "\u09b6\u09c7\u09be"  #  শ + ে + া (NFC composes to শো)


def run(text):
    return extract(text, reference_date=REF)


class NfcTest(unittest.TestCase):
    def assertAmount(self, text, value):
        r = run(text)
        self.assertEqual((r["amount"]["value"], r["amount"]["status"]),
                         (value, "resolved"), text)

    def test_precomposed_rra_matches_decomposed_table(self):
        self.assertAmount(f"{DER_PRE} হাজার টাকা", 1500)
        self.assertAmount(f"{ARAI_PRE} হাজার টাকা", 2500)
        self.assertAmount(f"{SARE_PRE} তিন হাজার টাকা", 3500)
        self.assertAmount(f"{ARAI_PRE}শো টাকা", 250)
        self.assertAmount(f"{SARE_PRE} তিনশ টাকা", 350)

    def test_decomposed_vowel_sign_composes(self):
        self.assertAmount(f"আড়াই {SHO_DECOMP} টাকা", 250)

    def test_returned_text_spans_surfaces_are_nfc_consistent(self):
        r = run(f"{DER_PRE} হাজার টাকা")
        self.assertTrue(unicodedata.is_normalized("NFC", r["text"]))
        n = r["numbers"][0]
        self.assertEqual(r["text"][n["span"][0]:n["span"][1]], n["surface"])
        self.assertEqual(n["surface"], "দেড় হাজার")


class FractionalCompoundTest(unittest.TestCase):
    def assertAmount(self, text, value):
        r = run(text)
        self.assertEqual((r["amount"]["value"], r["amount"]["status"]),
                         (value, "resolved"), text)

    def test_arai_der_attached_and_separated_sho(self):
        for text, value in [
                ("আড়াইশো টাকা", 250), ("আড়াইশ টাকা", 250),
                ("আড়াই শ টাকা", 250), ("আড়াই শো টাকা", 250),
                ("দেড়শো টাকা", 150), ("দেড়শ টাকা", 150),
                ("দেড় শ টাকা", 150), ("আড়াইহাজার টাকা", 2500),
                ("দেড়হাজার টাকা", 1500), ("araisho taka", 250),
                ("dersho taka", 150), ("araihajar taka", 2500)]:
            self.assertAmount(text, value)

    def test_sh_hundred_compounds(self):
        self.assertAmount("তিনশ টাকা", 300)
        self.assertAmount("সাড়ে তিনশ টাকা", 350)
        self.assertAmount("sare tinsho taka", 350)  # Banglish unchanged
        self.assertAmount("তিন শ টাকা", 300)
        self.assertAmount("এক শ টাকা", 100)
        self.assertAmount("পৌনে তিনশ টাকা", 275)

    def test_bare_sh_still_needs_anchor(self):
        # Like bare শো: a lone multiplier is never money.
        self.assertIsNone(run("শ টাকা")["amount"]["value"])


class FractionalPrefixDigitTest(unittest.TestCase):
    """সাড়ে ৫০০: half of the digit's unit, never silently 500."""

    def assertAmount(self, text, value):
        r = run(text)
        self.assertEqual((r["amount"]["value"], r["amount"]["status"]),
                         (value, "resolved"), text)

    def test_unambiguous_grouping_unit_resolves(self):
        # Mirrors সাড়ে পাঁচশো=550 / sare tin hajar=3500 word logic.
        self.assertAmount("সাড়ে ৫০০ টাকা", 550)
        self.assertAmount("sare 500 taka", 550)
        self.assertAmount("সাড়ে পাঁচশো টাকা", 550)  # word form agrees
        self.assertAmount("paune 500 taka", 475)
        self.assertAmount("পৌনে ৫০০ টাকা", 475)
        self.assertAmount("sare 5 taka", 5.5)
        self.assertAmount("sare 5 hajar taka", 5500)
        self.assertAmount("sare 5k taka", 5500)
        self.assertAmount("sare 5000 taka", 5500)
        self.assertAmount("sare 100 taka", 150)
        self.assertAmount("sare 2 lakh taka", 250000)  # digit + multiplier

    def test_surface_includes_prefix(self):
        n = run("সাড়ে ৫০০ টাকা")["numbers"][0]
        self.assertEqual(n["surface"], "সাড়ে ৫০০")

    def test_ambiguous_unit_flags_never_silent(self):
        # 50: 50.5 or 55; 550/10000: unit not named by the digit form.
        for text in ("sare 50 taka", "সাড়ে ৫০ টাকা", "sare 550 taka",
                     "sare 10000 taka", "paune 50 taka", "sare 2.5 taka"):
            r = run(text)
            self.assertEqual(r["amount"]["status"], "ambiguous", text)
            self.assertEqual(r["amount"]["reason"],
                             "fractional_prefix_digit", text)
            self.assertIn("fractional_prefix_digit",
                          r["needs_confirmation"], text)

    def test_plain_digit_unchanged(self):
        self.assertAmount("500 taka", 500)
        self.assertAmount("৫০০ টাকা", 500)
        self.assertAmount("sare tin taka", 3.5)  # word form unchanged

    def test_range_still_asks(self):
        r = run("sare 500-600 taka")
        self.assertIsNone(r["amount"]["value"])
        self.assertEqual(r["amount"]["status"], "ambiguous")
        self.assertIn("amount_range", r["needs_confirmation"])


if __name__ == "__main__":
    unittest.main()
