"""Normalisation v2 + calibration/abstention tests (specialist D)."""
import math
import unittest

import calibration as CAL
import normalisation as N2


class AmountWordsTest(unittest.TestCase):
    def amounts(self, text, tier="full"):
        return [a.value for a in N2.analyse(text, tier).amounts
                if "quantity" not in a.flags]

    def test_banglish_amount_words(self):
        for text, want in [("bazar pachsho taka", 500),
                           ("bazar 5sho taka", 500),
                           ("panch sho taka bazar", 500),
                           ("duihajar taka beton", 2000),
                           ("2hajar tk salary", 2000),
                           ("arai hajar taka vara", 2500),
                           ("dedh hajar taka", 1500),
                           ("sare tin hajar taka", 3500),
                           ("charsho ponchash taka", 450),
                           ("tin hajar pachsho taka", 3500),
                           ("pach taka cha", 5),
                           ("five hundred taka bazar", 500),
                           ("bikri 5k taka", 5000),
                           ("bikri 1.5k taka", 1500)]:
            self.assertIn(want, self.amounts(text), text)

    def test_bangla_amount_words(self):
        for text, want in [("পাঁচশো টাকা বাজার", 500),
                           ("বাজার ৫শো টাকা", 500),
                           ("দুই হাজার টাকা বেতন", 2000),
                           ("আড়াই হাজার টাকা ভাড়া", 2500),
                           ("সাড়ে তিন হাজার টাকা", 3500)]:
            self.assertIn(want, self.amounts(text), text)

    def test_quantity_is_not_money(self):
        # bare number word without multiplier/currency: no amount invented
        self.assertEqual(self.amounts("tin ta shirt kinlam"), [])
        self.assertEqual(self.amounts("5kg chal kinlam 500 taka"), [500.0])

    def test_currency_and_digit_forms(self):
        for text in ["500taka bazar", "৳500 bazar", "bazar 500/-",
                     "５００ taka bazar", "৫00 taka bazar",
                     "৫০০টাকা বাজার"]:
            self.assertIn(500.0, self.amounts(text), text)

    def test_flags_not_guesses(self):
        r = N2.analyse("bazar 500-600 taka")
        self.assertIn("range", r.flags)
        r = N2.analyse("phone 01712345678 recharge 100 taka")
        self.assertIn("phone_like", r.flags)
        self.assertIn("multi_amount",
                      N2.analyse("bazar 500, rickshaw 80").flags)


class ProtectedWordsTest(unittest.TestCase):
    """v1 edit-distance-1 harms must not recur."""

    def test_negation_future_survive(self):
        self.assertEqual(N2.normalize("taka paini"), "taka paini")
        self.assertIn("negation", N2.analyse("taka paini").flags)
        self.assertEqual(N2.normalize("kalke bazar kinbo 500 taka"),
                         "kalke bazar kinbo 500 taka")
        self.assertIn("future",
                      N2.analyse("kalke bazar kinbo 500").flags)

    def test_no_edit1_miscorrections(self):
        self.assertEqual(N2.normalize("new shirt kinlam 800"),
                         "new shirt kinlam 800")
        self.assertNotIn("water", N2.normalize("ajke weather kemon"))
        self.assertNotIn("বাজার", N2.normalize("সাড়ে তিন হাজার টাকা"))

    def test_guarded_long_fuzzy_only(self):
        # long-token typo recovery fires; protected/amount/negation intact
        self.assertEqual(N2.normalize("frelance payment 500 taka"),
                         "freelance payment 500 taka")
        self.assertEqual(N2.normalize("taka paini dedh hajar"),
                         "taka paini 1500")
        self.assertNotIn("water", N2.normalize("ajke weather kemon"))

    def test_phonetic_and_abbrev_still_work(self):
        self.assertEqual(N2.normalize("bajar e khoroc 500 tk"),
                         "bazar e khoroch 500 taka")
        self.assertEqual(N2.normalize("bal kto ase bksh e"),
                         "balance koto ache bkash e")
        self.assertEqual(N2.normalize("cust baki 1200 taka"),
                         "customer baki 1200 taka")

    def test_attached_suffix_and_compound(self):
        self.assertEqual(N2.normalize("bajare 500 taka"), "bazar e 500 taka")
        self.assertEqual(N2.normalize("bkashe 500 pathalam"),
                         "bkash e 500 pathalam")
        self.assertEqual(N2.normalize("Rahimke 500 dilam"),
                         "Rahim ke 500 dilam")
        self.assertEqual(N2.normalize("rickshawvara 80"), "rickshaw vara 80")
        self.assertEqual(N2.normalize("আমার বিকাশে কত টাকা আছে"),
                         "আমার বিকাশ এ কত টাকা আছে")

    def test_bn_short_token_and_common_vocab_fold(self):
        # Bangla 2-codepoint words recover via unique bn fold/strip;
        # vowel-dropped totals expand via ABBREV (2026-12-17).
        for text, want in [("হল", "হলো"), ("টক", "টাকা"), ("আছ", "আছে"),
                           ("liklam", "likhlam"), ("raklam", "rakhlam"),
                           ("utlo", "uthlo"), ("wallt", "wallet"),
                           ("এখণ", "এখন"), ("mt", "mot"), ("pr", "por"), ("jg", "jog")]:
            self.assertEqual(N2.normalize(text), want, text)

    def test_transposition_skeleton_vowel_length_folds(self):
        # 2026-12-17 heavy-typo folds; harms stay blocked
        for text, want in [("wllt", "wallet"), ("hte", "hate"),
                           ("hoolo", "holo"), ("kooto", "koto"),
                           ("liklam:", "likhlam:"), ("taak", "taka"),
                           ("weather", "weather"), ("paini", "paini"),
                           ("kinbo", "kinbo"), ("new", "new")]:
            self.assertEqual(N2.normalize(text), want, text)
        # adjacent swap of a vocab word recovers uniquely
        self.assertEqual(N2.normalize("bazra"), "bazar")

    def test_safe_tier_does_not_rewrite_words(self):
        # store head trained with no normalisation: safe = unicode/amount
        self.assertEqual(N2.normalize("bajar pachsho tk", "safe"),
                         "bajar 500 tk")
        self.assertEqual(N2.normalize("[MODE=STORE] shirt bikri 5k", "safe"),
                         "[MODE=STORE] shirt bikri 5000")


class CalibrationMetricsTest(unittest.TestCase):
    def test_ece_perfect_and_bad(self):
        self.assertAlmostEqual(CAL.ece([1.0, 0.0], [1, 0]), 0.0)
        self.assertAlmostEqual(CAL.ece([0.9] * 10, [1] * 9 + [0]), 0.0)
        self.assertGreater(CAL.ece([0.99] * 10, [0] * 10), 0.9)

    def test_precision_coverage_and_threshold(self):
        conf = [0.99, 0.98, 0.6, 0.55]
        correct = [1, 1, 0, 1]
        self.assertEqual(CAL.coverage_at_precision(conf, correct, 0.99), 0.5)
        thr, cov, prec = CAL.threshold_for_precision(conf, correct, 0.99)
        self.assertIsNotNone(thr)
        self.assertGreaterEqual(prec, 0.99)

    def test_fit_temperature_sharpens_underconfident(self):
        rows = [[0.0, -1.0]] * 100
        correct = [1] * 90 + [0] * 10
        t, _, _ = CAL.fit_temperature(rows, correct)
        self.assertLess(t, 1.0)
        self.assertTrue(math.isfinite(CAL.brier([0.9], [1])))


class StateMachineTest(unittest.TestCase):
    def state(self, **kw):
        kw.setdefault("confidence", 0.99)
        kw.setdefault("margin", 0.9)
        kw.setdefault("amount_present", True)
        return CAL.classify_state(CAL.StateInput(**kw)).state

    def test_understood(self):
        self.assertEqual(self.state(gate_decision="auto_record"),
                         "understood")

    def test_ambiguous_overrides_confidence(self):
        self.assertEqual(self.state(gate_decision="ask",
                                    gate_question="baki_direction"),
                         "ambiguous")
        self.assertEqual(self.state(flags={"negation"}), "ambiguous")
        self.assertEqual(self.state(flags={"future"}), "ambiguous")
        self.assertEqual(self.state(flags={"multi_amount"}), "ambiguous")

    def test_partial_missing_slot(self):
        self.assertEqual(self.state(gate_decision="ask",
                                    gate_question="amount",
                                    amount_present=False), "partial")
        self.assertEqual(self.state(intent="expense",
                                    amount_present=False), "partial")

    def test_ood_overrides_confidence(self):
        # forced-choice model is confident on greetings/questions (0.95-1.0)
        for text in ("hello kemon acho", "what is the capital of France",
                     "https://example.com/offer 500"):
            a = N2.analyse(text)
            st = CAL.classify_state(CAL.StateInput(
                confidence=0.99, margin=0.9, gate_decision="auto_record",
                flags=a.flags, amount_present=a.amount_present,
                unknown_ratio=a.unknown_ratio, intent="query"))
            self.assertEqual(st.state, "unknown", text)

    def test_tb10_ood_guard_exact_cases(self):
        # Measured personal confidences; none may reach understood.
        for text, conf in (("hello kemon acho", 0.946),
                           ("what is the capital of France", 0.9995),
                           ("https://example.com/offer 500", 0.983)):
            a = N2.analyse(text)
            st = CAL.classify_state(CAL.StateInput(
                confidence=conf, margin=0.9, gate_decision="auto_record",
                flags=a.flags, amount_present=a.amount_present,
                unknown_ratio=a.unknown_ratio, intent="query"))
            self.assertEqual(st.state, "unknown", text)

    def test_tb10_url_and_unknown_high_never_understood(self):
        # url blocks even with amount + cue; unknown_high with
        # amount+cue (novel-word transaction) demotes to clarify.
        self.assertEqual(self.state(flags={"url", "has_cue"}), "unknown")
        self.assertEqual(
            self.state(flags={"unknown_high", "has_cue"}), "clarify")
        self.assertEqual(
            self.state(flags={"unknown_high"}, amount_present=False),
            "unknown")
        a = N2.analyse("xyzzy plugh qwxyz kinlam 500")
        self.assertIn("unknown_high", a.flags)
        self.assertEqual(CAL.classify_state(CAL.StateInput(
            confidence=0.99, margin=0.9, gate_decision="auto_record",
            flags=a.flags, amount_present=a.amount_present,
            unknown_ratio=a.unknown_ratio, intent="expense")).state,
            "clarify")

    def test_tb10_no_domain_cue_never_understood(self):
        # Bare defaults (no flags/amount/cue) fail closed.
        self.assertEqual(self.state(amount_present=False), "unknown")
        # Amount but half the vocabulary unknown and no cue: confirm.
        self.assertEqual(self.state(unknown_ratio=0.5), "clarify")
        # No-amount query with mostly-unknown words: unknown.
        self.assertEqual(self.state(amount_present=False, intent="query",
                                    unknown_ratio=0.33), "unknown")

    def test_tb10_real_transactions_still_understood(self):
        # BASE guardrail: item+amount / transfer forms have no cue
        # flag and must not lose auto-record.
        for text, intent in (("bazar 500 taka", "expense"),
                             ("rickshaw vara 80 taka", "expense"),
                             ("fuchka 150", "expense"),
                             ("15000 taka gone for uber", "expense"),
                             ("beton pelam 20000 taka", "income"),
                             ("bkash e 500 pathalam", "transfer"),
                             ("ma 5000", "transfer"),
                             ("monthly spending total", "query"),
                             ("amar bkash balance koto", "query")):
            a = N2.analyse(text)
            st = CAL.classify_state(CAL.StateInput(
                confidence=0.99, margin=0.9, gate_decision="auto_record",
                flags=a.flags, amount_present=a.amount_present,
                unknown_ratio=a.unknown_ratio, intent=intent))
            self.assertEqual(st.state, "understood", text)

    def test_unknown_and_clarify(self):
        self.assertEqual(self.state(confidence=0.1,
                                    gate_decision="ask"), "unknown")
        self.assertEqual(self.state(flags={"empty"}, confidence=0.99),
                         "unknown")
        self.assertEqual(self.state(confidence=0.7,
                                    gate_decision="confirm"), "clarify")
        self.assertEqual(self.state(margin=0.1,
                                    gate_decision="confirm"), "clarify")


if __name__ == "__main__":
    unittest.main()
