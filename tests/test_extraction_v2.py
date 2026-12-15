"""Extraction v2 + calibration hardening regressions (audit 2026-12-14).

Each test pins a failure found by probing the pre-audit code; the
pre-audit behaviour is noted where it was wrong. Authored cases only --
construction checks, not a real-world accuracy claim. Also pins the
Python-side Kotlin parity reference (explicit-map tier vs v2) so the
gap documented in docs/KOTLIN-PARITY.md cannot silently drift.
"""
import math
import re
import unittest
from datetime import date, datetime
from pathlib import Path

import calibration as CAL
import normalisation as N2
from extraction import extract
from normalisation_tables import EXPLICIT

REF = date(2026, 12, 14)  # Monday


def run(text, ref=REF):
    return extract(text, reference_date=ref)


class RangeTest(unittest.TestCase):
    """Was: 500-600 taka -> amount 600 resolved + 500 inferred quantity."""

    def test_dash_range_asks_never_picks(self):
        for text in ("500-600 taka", "500 - 600 taka", "500–600 taka"):
            r = run(text)
            self.assertIsNone(r["amount"]["value"], text)
            self.assertEqual(r["amount"]["status"], "ambiguous", text)
            self.assertEqual(r["amount"]["candidates"], [500, 600], text)
            self.assertIn("amount_range", r["needs_confirmation"], text)
            self.assertIsNone(r["quantity"], text)

    def test_range_does_not_break_dates_or_currency_slash(self):
        r = run("2026-12-14 bazar 500 taka")
        self.assertEqual((r["amount"]["value"], r["amount"]["status"]),
                         (500, "resolved"))
        self.assertEqual(run("500/- bazar")["amount"]["value"], 500)
        r = run("-500 taka")
        self.assertEqual(r["amount"]["reason"], "explicit_negative")


class AmountWordGapTest(unittest.TestCase):
    """Was: duihajar / পাঁচশো extracted no amount; sare charsho = 400.5;
    paune tinsho = 300 (paune ignored)."""

    def assertAmount(self, text, value):
        r = run(text)
        self.assertEqual((r["amount"]["value"], r["amount"]["status"]),
                         (value, "resolved"), text)

    def test_attached_compounds(self):
        self.assertAmount("duihajar taka", 2000)
        self.assertAmount("পাঁচশো টাকা", 500)
        self.assertAmount("দুইহাজার টাকা", 2000)
        self.assertAmount("satsho taka", 700)
        self.assertAmount("tinlakh taka", 300000)

    def test_sare_paune_of_attached_unit(self):
        self.assertAmount("sare charsho taka", 450)
        self.assertAmount("সাড়ে চারশো টাকা", 450)
        self.assertAmount("paune tinsho taka", 275)
        self.assertAmount("পৌনে তিনশো টাকা", 275)
        self.assertAmount("paune tin hajar taka", 2750)
        self.assertAmount("sare tin hajar taka", 3500)  # unchanged
        self.assertAmount("sare tin taka", 3.5)          # bare half


class PoishaAndDecimalTest(unittest.TestCase):
    """Was: 50 poisha -> 50 taka; .5 kg -> quantity 5 kg."""

    def test_lone_poisha_is_fraction_of_taka(self):
        self.assertEqual(run("50 poisha")["amount"]["value"], 0.5)
        self.assertEqual(run("50poisha")["amount"]["value"], 0.5)
        self.assertEqual(run("ponchash poisha")["amount"]["value"], 0.5)
        self.assertEqual(run("450 taka 50 poisha")["amount"]["value"], 450.5)
        # >=100 poisha beside a taka amount still asks, never merges
        r = run("500 taka 150 poisha")
        self.assertEqual(r["amount"]["status"], "ambiguous")

    def test_leading_decimal_quantity(self):
        q = run(".5 kg chal 40 taka")["quantity"]
        self.assertEqual((q["value"], q["unit"]), (0.5, "kg"))


class AttachedSuffixEntityTest(unittest.TestCase):
    """Was: Rahimke/bkashe -> no person/account, flagged unseen brand."""

    def test_attached_person(self):
        r = run("Rahimke 500 dilam")
        self.assertEqual((r["person"]["value"], r["person"]["status"]),
                         ("Rahim", "known"))
        self.assertEqual(r["brand"]["status"], "none")
        r = run("Imranke 300 pathao")
        self.assertEqual((r["person"]["value"], r["person"]["status"]),
                         ("Imran", "unseen"))
        self.assertEqual(run("ammuke 500 dilam")["person"]["value"], "mom")

    def test_attached_account(self):
        for text, want in [("bkashe 500 pathalam", "bKash"),
                           ("bkash-e 500 pathalam", "bKash"),
                           ("nagade 500 pathalam", "Nagad"),
                           ("banke 500 joma", "bank")]:
            r = run(text)
            self.assertEqual(r["account"]["value"], want, text)
            self.assertEqual(r["brand"]["status"], "none", text)


class RobustnessTest(unittest.TestCase):
    def test_huge_digit_run_does_not_crash(self):
        # Was: ValueError from int() 4300-digit limit in dates.py.
        r = run("9" * 10000 + " taka")
        self.assertIsNone(r["amount"]["value"])
        self.assertIn("malformed_number", r["needs_confirmation"])

    def test_length_changing_lowercase_keeps_spans(self):
        # Was: İ lowercases to 2 code points, shifting spans: surface
        # for the 500 candidate came back as "00 ".
        text = "İ 500 taka bazar"
        r = run(text)
        n = r["numbers"][0]
        self.assertEqual(text[n["span"][0]:n["span"][1]], "500")
        self.assertEqual(n["surface"], "500")

    def test_input_validation(self):
        with self.assertRaises(TypeError):
            extract(None)
        with self.assertRaises(ValueError):
            extract("bazar 500", reference_date=REF, mode="bogus")
        with self.assertRaises(TypeError):
            extract("bazar 500", reference_date=20261214)
        # datetime reference is accepted as its date
        r = extract("ajke bazar 500",
                    reference_date=datetime(2026, 12, 14, 5, 0))
        self.assertEqual(r["date"]["iso"], "2026-12-14")

    def test_weekday_spelling_variants(self):
        self.assertEqual(run("agami sombar rent 500 taka")["date"]["iso"],
                         "2026-12-21")
        self.assertEqual(run("goto sonibar rent 500")["date"]["iso"],
                         "2026-12-12")


class CalibrationHardeningTest(unittest.TestCase):
    """Was: NaN confidence / typo'd gate -> "understood"; negative
    confidence wrapped into the last ECE bin; length mismatch silently
    zip-truncated; empty inputs raised ZeroDivisionError."""

    def test_nan_and_out_of_range_never_understood(self):
        for kw in ({"confidence": math.nan}, {"confidence": 1.5},
                   {"confidence": -0.1},
                   {"confidence": 0.99, "margin": math.nan},
                   {"confidence": 0.99, "unknown_ratio": math.nan},
                   {"confidence": 0.99, "gate_decision": "auto-recrd"},
                   {"confidence": 0.99, "flags": None}):
            kw.setdefault("amount_present", True)
            with self.assertRaises(ValueError, msg=str(kw)):
                CAL.classify_state(CAL.StateInput(**kw))

    def test_inverted_thresholds_rejected(self):
        with self.assertRaises(ValueError):
            CAL.classify_state(
                CAL.StateInput(confidence=0.99, amount_present=True),
                CAL.Thresholds(auto=0.5, confirm=0.9))

    def test_metric_input_validation(self):
        for fn in (lambda: CAL.ece([-0.5], [0]),
                   lambda: CAL.ece([0.5, 0.6], [1]),
                   lambda: CAL.ece([0.5], [2]),
                   lambda: CAL.ece([0.5], [1], bins=0),
                   lambda: CAL.reliability([1.5], [1]),
                   lambda: CAL.brier([], []),
                   lambda: CAL.nll([], []),
                   lambda: CAL.precision_coverage([], [], [0.5]),
                   lambda: CAL.softmax_conf([], 0.35),
                   lambda: CAL.softmax_conf([-math.inf] * 3, 0.35),
                   lambda: CAL.softmax_conf([0.0, -1.0], 0),
                   lambda: CAL.softmax_conf([0.0, -1.0], -1),
                   lambda: CAL.fit_temperature([[0.0, -1.0]], [1, 0]),
                   lambda: CAL.fit_temperature([], [])):
            with self.assertRaises(ValueError):
                fn()

    def test_empty_search_metrics_stay_graceful(self):
        self.assertTrue(math.isnan(CAL.ece([], [])))
        self.assertEqual(CAL.coverage_at_precision([], [], 0.9), 0.0)
        self.assertEqual(CAL.threshold_for_precision([], [], 0.9),
                         (None, 0.0, None))


class KotlinParityReferenceTest(unittest.TestCase):
    """Python reference for the Kotlin gap (docs/KOTLIN-PARITY.md).

    The Kotlin core ships Spelling.kt = explicit map only. The
    normalisation "explicit" tier mirrors that behaviour; these tests
    pin exactly what it does NOT do vs v2 full/safe, and that the
    Kotlin table still equals the Python EXPLICIT dict."""

    def test_spelling_kt_table_equals_python_explicit(self):
        kt = (Path(__file__).resolve().parents[1]
              / "kotlin/src/main/kotlin/tinymodel/Spelling.kt")
        pairs = dict(re.findall(r'"([^"]+)" to "([^"]+)"',
                                kt.read_text(encoding="utf-8")))
        self.assertEqual(pairs, EXPLICIT)
        self.assertEqual(len(pairs), 560)

    def test_explicit_tier_gaps_vs_v2(self):
        # (input, explicit/Kotlin today, v2) -- v2 behaviour is the port
        # target; explicit leaving the input untouched is the gap.
        cases = [
            ("bajare pachsho taka", "bajare pachsho taka",
             "bazar e 500 taka"),
            ("500taka bazar", "500taka bazar", "500 taka bazar"),
            ("bkashe 500 pathalam", "bkashe 500 pathalam",
             "bkash e 500 pathalam"),
            # bksh joined EXPLICIT in the 2026-12-15 misspelling
            # expansion, so explicit now matches v2 here.
            ("bal kto ase bksh e", "balance koto ache bkash e",
             "balance koto ache bkash e"),
        ]
        for text, explicit, v2 in cases:
            self.assertEqual(N2.normalize(text, "explicit"), explicit, text)
            self.assertEqual(N2.normalize(text, "full"), v2, text)


if __name__ == "__main__":
    unittest.main()
