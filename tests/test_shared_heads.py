"""Tests for the shared-heads prototype (docs/SHARED-HEADS.md).

Authored cases + the synthetic eval probe; neither is a real-world
accuracy claim. Reference date fixed: 2026-12-14 is a Monday.
"""
import copy
import os
import unittest
from datetime import date

from shared_heads import analyze, classify_intent, extract_temporal, \
    resolve_context
from shared_heads.eval_probe import (CONTEXT_CASES, INTENT_CASES,
                                     TEMPORAL_CASES, run_eval)

REF = date(2026, 12, 14)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class IntentTest(unittest.TestCase):
    def test_each_label(self):
        cases = {
            "question": "dokanta kothay?",
            "command": "hisab ta pathao",
            "request": "please ektu dekho",
            "correction": "actually dam ta kom",
            "confirmation": "ha thik ache",
            "rejection": "na lagbe na",
            "comparison": "konta bhalo hobe?",
            "followup": "tarpor ki holo",
        }
        for label, text in cases.items():
            got = classify_intent(text)
            self.assertEqual((got["label"], got["status"]),
                             (label, "resolved"), text)

    def test_abstain_on_no_evidence(self):
        for text in ("chal", "", "hmm"):
            got = classify_intent(text)
            self.assertEqual(got["status"], "abstain", text)
            self.assertIsNone(got["label"])

    def test_ambiguous_confirmation_question(self):
        got = classify_intent("thik ache?")
        self.assertEqual(got["status"], "ambiguous")
        self.assertEqual(set(got["candidates"]),
                         {"confirmation", "question"})

    def test_bangla_script(self):
        self.assertEqual(classify_intent("টাকাটা পাঠাও")["label"], "command")
        self.assertEqual(classify_intent("কবে আসবে")["label"], "question")
        self.assertEqual(classify_intent("আমি এটা চাই না")["label"],
                         "rejection")


class TemporalTest(unittest.TestCase):
    def first(self, text, kind="date", ref=REF):
        entries = [e for e in extract_temporal(text, ref)
                   if e["kind"] == kind]
        self.assertTrue(entries, text)
        return entries[0]

    def test_relative_offsets(self):
        self.assertEqual(self.first("ajke bazar")["iso"], "2026-12-14")
        self.assertEqual(self.first("gotokal diyechi")["iso"], "2026-12-13")
        self.assertEqual(self.first("agamikal asbo")["iso"], "2026-12-15")
        self.assertEqual(self.first("tin din pore dibo")["iso"],
                         "2026-12-17")
        self.assertEqual(self.first("আগামী সোমবার অফিস")["iso"],
                         "2026-12-21")

    def test_ambiguous_direction_not_guessed(self):
        for text in ("porshu asbo", "kal taka dibo", "shukrobar dibo"):
            entry = self.first(text)
            self.assertEqual(entry["status"], "ambiguous", text)
            self.assertIsNone(entry["iso"])
            self.assertTrue(entry["candidates"])

    def test_deadlines(self):
        entry = self.first("3 diner moddhe joma dao", "deadline")
        self.assertEqual((entry["iso"], entry["relation"]),
                         ("2026-12-17", "by"))
        entry = self.first("by tomorrow send it", "deadline")
        self.assertEqual(entry["iso"], "2026-12-15")
        entry = self.first("deadline kobe", "deadline")
        self.assertEqual(entry["status"], "unresolved")
        self.assertEqual(entry["reason"], "deadline_date_missing")

    def test_times_and_daypart(self):
        self.assertEqual(self.first("bikal 5tay bondho", "time")["time"],
                         "17:00")
        entry = self.first("5tay asbo", "time")
        self.assertEqual(entry["status"], "ambiguous")
        self.assertEqual(entry["candidates"], ["05:00", "17:00"])
        entry = self.first("agamikal sokal 9tay meeting")
        self.assertEqual(entry["datetime"], "2026-12-15T09:00")

    def test_no_reference_date_no_invented_iso(self):
        entry = self.first("agamikal asbo", ref=None)
        self.assertEqual(entry["offset_days"], 1)
        self.assertIsNone(entry["iso"])
        self.assertEqual(entry["status"], "unresolved")


class ContextTest(unittest.TestCase):
    def test_replace_add_negate(self):
        got = resolve_context("actually 450", {"amount": 500}, REF)
        self.assertEqual(got["proposed_state"], {"amount": 450})
        got = resolve_context(
            "and 2kg", {"quantity": 3, "unit": "kg", "item": "chal"}, REF)
        self.assertEqual(got["proposed_state"]["quantity"], 5)
        got = resolve_context("eta na", {"amount": 500}, REF)
        self.assertEqual(got["operations"][0]["op"], "remove")
        self.assertEqual(got["proposed_state"], {})

    def test_missing_state_abstains(self):
        got = resolve_context("actually 450", None, REF)
        self.assertEqual(got["status"], "unresolved")
        self.assertEqual(got["reason"], "missing_state")
        self.assertIsNone(got["proposed_state"])

    def test_ambiguous_never_proposes_state(self):
        got = resolve_context("450 na 500", {"amount": 700}, REF)
        self.assertEqual(got["status"], "ambiguous")
        self.assertIsNone(got["proposed_state"])
        got = resolve_context("and 2 litre",
                              {"quantity": 3, "unit": "kg"}, REF)
        self.assertEqual(got["status"], "ambiguous")
        self.assertIsNone(got["proposed_state"])

    def test_input_state_not_mutated(self):
        state = {"quantity": 3, "unit": "kg", "item": "chal"}
        snapshot = copy.deepcopy(state)
        resolve_context("and 2kg", state, REF)
        self.assertEqual(state, snapshot)

    def test_bare_number_is_not_a_correction(self):
        got = resolve_context("500 taka", {"amount": 300}, REF)
        self.assertEqual(got["status"], "none")


class AnalyzeTest(unittest.TestCase):
    def test_structured_output(self):
        got = analyze("actually 450", REF, {"amount": 500})
        self.assertEqual(got["status"], "resolved")
        self.assertEqual(got["intent"]["label"], "correction")
        self.assertEqual(got["context"]["proposed_state"], {"amount": 450})
        self.assertEqual(got["needs_confirmation"], [])

    def test_overall_abstain(self):
        self.assertEqual(analyze("chal", REF)["status"], "abstain")

    def test_overall_ambiguous(self):
        got = analyze("porshu taka dibo", REF, {"amount": 500})
        self.assertEqual(got["status"], "ambiguous")
        self.assertIn("direction_ambiguous", got["needs_confirmation"])


class ProbeAndIsolationTest(unittest.TestCase):
    def test_synthetic_probe_regression_floor(self):
        # Construction probe only (see eval_probe docstring); the floor
        # guards regressions, it is not an accuracy claim.
        report = run_eval()
        for head in ("intent", "temporal", "context"):
            self.assertGreaterEqual(report[head]["accuracy"], 0.95, head)

    def test_probe_templates_disjoint_from_runtime_source(self):
        runtime = ""
        for name in ("__init__.py", "lexicon.py", "intent.py",
                     "temporal.py", "context.py"):
            with open(os.path.join(ROOT, "shared_heads", name),
                      encoding="utf-8") as fh:
                runtime += fh.read().lower()
        texts = [t for t, _ in INTENT_CASES] + \
                [t for t, _, _ in TEMPORAL_CASES] + \
                [t for t, _, _, _ in CONTEXT_CASES]
        for text in texts:
            self.assertNotIn(text.lower(), runtime, text)

    def test_no_transaction_weights_touched(self):
        # The package must not import/read model weights or labels, so
        # the transaction accuracy gate cannot regress through it.
        for name in os.listdir(os.path.join(ROOT, "shared_heads")):
            if name.endswith(".py") and name != "eval_probe.py":
                with open(os.path.join(ROOT, "shared_heads", name),
                          encoding="utf-8") as fh:
                    source = fh.read()
                for banned in ("npz", "numpy", "model_int8", "labels.json",
                               "personal_model", "store_model"):
                    self.assertNotIn(banned, source, f"{name}:{banned}")


if __name__ == "__main__":
    unittest.main()
