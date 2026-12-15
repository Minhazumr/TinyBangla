"""Tests for the agentic heads (docs/AGENTIC-HEADS.md).

Authored cases + the synthetic eval probe; neither is a real-world
accuracy claim. Reference date fixed: 2026-12-14 is a Monday.
"""
import os
import unittest
from datetime import date

from agentic_heads import analyze_agentic, classify_clause, split_clauses
from agentic_heads import model
from agentic_heads.eval_probe import (COMPOUND_CASES, DIRECTION_CASES,
                                      SINGLE_CASES, run_eval)

REF = date(2026, 12, 14)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class SingleHeadTest(unittest.TestCase):
    def test_each_label(self):
        cases = {
            "reminder": "agamikal sokale mone koriye dio",
            "task": "report ta pathate hobe",
            "commitment": "ami kalke taka diye dibo",
            "order": "2kg chal pathao bashay",
            "query": "ei boi tar dam koto?",
        }
        for label, text in cases.items():
            got = classify_clause(text, REF)
            self.assertEqual((got["label"], got["status"]),
                             (label, "resolved"), text)

    def test_bangla_script(self):
        self.assertEqual(
            classify_clause("আমি কালকে টাকা দিব", REF)["label"],
            "commitment")
        self.assertEqual(
            classify_clause("তিন কেজি চাল পাঠাও", REF)["label"], "order")
        self.assertEqual(
            classify_clause("কবে আসবে তুমি", REF)["label"], "query")

    def test_abstain_on_no_evidence(self):
        for text in ("chal", "", "hmm"):
            got = classify_clause(text, REF)
            self.assertEqual(got["status"], "abstain", text)
            self.assertIsNone(got["label"])

    def test_negation_and_conditional_flagged_not_hidden(self):
        got = classify_clause("ami taka dibo na", REF)
        self.assertEqual(got["label"], "commitment")
        self.assertEqual(got["polarity"], "negative")
        self.assertIn("negated_action", got["needs_confirmation"])
        got = classify_clause("jodi taka pai diye dibo", REF)
        self.assertTrue(got["conditional"])
        self.assertIn("conditional_action", got["needs_confirmation"])

    def test_slots_deterministic(self):
        got = classify_clause("ami Arif ke 500 taka dibo agamikal", REF)
        self.assertEqual(got["slots"]["amount"], 500.0)
        self.assertEqual(got["direction"]["recipient"], "arif")
        self.assertEqual(got["slots"]["temporal"][0]["iso"], "2026-12-15")
        got = classify_clause("3 kg dal lagbe", REF)
        self.assertEqual(got["slots"]["quantity"],
                         {"value": 3.0, "unit": "kg"})

    def test_no_reference_date_no_invented_iso(self):
        got = classify_clause("agamikal mone koriye dio", None)
        entry = got["slots"]["temporal"][0]
        self.assertIsNone(entry["iso"])
        self.assertEqual(entry["status"], "unresolved")

    def test_reminder_without_time_asks(self):
        got = classify_clause("osudh khete mone koriye dio", REF)
        self.assertIn("reminder_time_missing", got["needs_confirmation"])


class DirectionTest(unittest.TestCase):
    def test_flow_both_ways(self):
        got = classify_clause("ami Rahim ke taka pathabo", REF)
        self.assertEqual((got["direction"]["actor"],
                          got["direction"]["flow"]),
                         ("self", "self_to_other"))
        got = classify_clause("2kg chal pathao", REF)
        self.assertEqual((got["direction"]["actor"],
                          got["direction"]["flow"]),
                         ("other", "other_to_self"))

    def test_possessive_is_not_actor(self):
        got = classify_clause("ami tomar taka ferot dibo", REF)
        self.assertEqual(got["direction"]["actor"], "self")


class CompoundTest(unittest.TestCase):
    def test_split_and_labels(self):
        got = analyze_agentic(
            "ami kalke Arif ke 500 taka dibo ar 2kg chal pathao", REF)
        self.assertEqual(got["labels"], ["commitment", "order"])
        self.assertEqual(got["clauses"][1]["relation"], "addition")
        self.assertEqual(got["status"], "resolved")

    def test_noun_coordination_not_split(self):
        self.assertEqual(len(split_clauses("chal ar dal kinbo")), 1)
        self.assertEqual(len(split_clauses("ma ar baba asbe")), 1)

    def test_contrast_and_alternative_relations(self):
        parts = split_clauses("ami asbo kintu deri hobe")
        self.assertEqual(parts[1]["relation"], "contrast")
        parts = split_clauses("tumi asbe othoba ami jabo")
        self.assertEqual(parts[1]["relation"], "alternative")

    def test_sentence_and_comma_boundaries(self):
        got = analyze_agentic("ekta pizza order dao, dam koto?", REF)
        self.assertEqual(got["labels"], ["order", "query"])

    def test_inheritance_needs_positive_evidence(self):
        got = analyze_agentic(
            "taka pathiye dibo ebong phone kore janabo", REF)
        self.assertEqual(got["labels"], ["commitment", "commitment"])
        self.assertEqual(got["clauses"][1]["source"], "hybrid+inherited")

    def test_spans_index_original(self):
        text = "ami dibo ar tumi mone koriye dio"
        for part in split_clauses(text):
            self.assertEqual(text[part["span"][0]:part["span"][1]],
                             part["text"])


class ModelTest(unittest.TestCase):
    def test_proba_distribution(self):
        proba = model.predict_proba("ami kalke taka dibo")
        self.assertEqual(set(proba), set(model.LABELS))
        self.assertAlmostEqual(sum(proba.values()), 1.0, places=2)

    def test_weights_int8_size(self):
        from agentic_heads import weights
        self.assertEqual(len(weights.LABELS) * weights.DIM, 5120)


class ProbeAndIsolationTest(unittest.TestCase):
    def test_synthetic_probe_regression_floor(self):
        # Construction probe only (see eval_probe docstring); the floor
        # guards regressions, it is not an accuracy claim.
        report = run_eval()
        for head in ("single", "compound", "direction"):
            self.assertGreaterEqual(report[head]["accuracy"], 0.90, head)

    def test_probe_templates_disjoint_from_runtime_and_train(self):
        source = ""
        for name in os.listdir(os.path.join(ROOT, "agentic_heads")):
            if name.endswith(".py") and name != "eval_probe.py":
                with open(os.path.join(ROOT, "agentic_heads", name),
                          encoding="utf-8") as fh:
                    source += fh.read().lower()
        texts = [t for t, _ in SINGLE_CASES] + \
            [t for t, _ in COMPOUND_CASES] + \
            [t for t, _, _ in DIRECTION_CASES]
        for text in texts:
            self.assertNotIn(text.lower(), source, text)

    def test_no_transaction_weights_touched(self):
        for name in os.listdir(os.path.join(ROOT, "agentic_heads")):
            if name.endswith(".py") and name != "eval_probe.py":
                with open(os.path.join(ROOT, "agentic_heads", name),
                          encoding="utf-8") as fh:
                    src = fh.read()
                for banned in ("npz", "model_int8", "labels.json",
                               "personal_model", "store_model"):
                    self.assertNotIn(banned, src, f"{name}:{banned}")


if __name__ == "__main__":
    unittest.main()
