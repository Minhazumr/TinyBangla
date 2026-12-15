"""Agentic head prototype tests: split hygiene, size gate, abstention,
and isolation from shipped transaction weights/labels."""
import os
import unittest

from agentic_head.data import LABELS, TEMPLATES, generate
from agentic_head.model import WEIGHTS_PATH, AgenticHead

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEIGHTS_PRESENT = os.path.exists(WEIGHTS_PATH)
SKIP_REASON = "agentic_head/weights_int8.npz not present (not a git-tree file)"


class TestAgenticHead(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = generate()
        cls.head = AgenticHead() if WEIGHTS_PRESENT else None

    def test_template_families_disjoint(self):
        seen = {}
        for label, splits in TEMPLATES.items():
            for split, tpls in splits.items():
                for _lang, tpl in tpls:
                    self.assertNotIn(tpl, seen)
                    seen[tpl] = (label, split)

    def test_surface_texts_disjoint_and_balanced(self):
        texts = {}
        for split, rows in self.data.items():
            for r in rows:
                self.assertNotIn(r["text"], texts)
                texts[r["text"]] = split
            per_label = {lab: sum(1 for r in rows if r["label"] == lab)
                         for lab in LABELS}
            self.assertEqual(len(set(per_label.values())), 1, per_label)

    @unittest.skipUnless(WEIGHTS_PRESENT, SKIP_REASON)
    def test_size_gate(self):
        self.assertLess(os.path.getsize(WEIGHTS_PATH), 500_000)

    @unittest.skipUnless(WEIGHTS_PRESENT, SKIP_REASON)
    def test_predicts_each_label_and_abstains_ood(self):
        cases = {
            "agamikal bikal 5tay amake report joma deya mone koriye dio": "reminder",
            "report joma deya korte hobe agamikal": "task",
            "ami agamikal report joma deya kore dibo": "commitment",
            "2 kg chal order koro amar jonno": "order",
            "chal er dam koto?": "query",
        }
        for text, label in cases.items():
            out = self.head.predict(text)
            self.assertEqual(out["label"], label, (text, out))
        for text in ("assalamu alaikum arif, kemon acho",
                     "gotokal bajar e 500 taka khoroch hoise",
                     "আজকে অনেক গরম পড়েছে"):
            out = self.head.predict(text)
            self.assertEqual(out["status"], "abstain", (text, out))
            self.assertIsNone(out["label"])

    def test_no_shipped_weight_references(self):
        pkg = os.path.join(ROOT, "agentic_head")
        for name in os.listdir(pkg):
            if name.endswith(".py"):
                with open(os.path.join(pkg, name)) as f:
                    src = f.read()
                for banned in ("model_int8", "personal_model", "store_model",
                               "labels.json", "kotlin/assets"):
                    self.assertNotIn(banned, src, (name, banned))


if __name__ == "__main__":
    unittest.main()
