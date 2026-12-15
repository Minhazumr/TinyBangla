"""Pin Kotlin agentic port data to Python source of truth.

AgenticLexicon.kt is generated verbatim from agentic_heads
lexicon/weights; this test fails if either side drifts without
regeneration. Behavioural parity is AgenticContractTest.kt
(168 differential goldens + ood decide branch), run by
kotlin/run_tests.sh / gradle agenticContractTest.
"""
import json
import pathlib
import re
import unittest

from agentic_heads import lexicon as L
from agentic_heads import weights as W

KT = (pathlib.Path(__file__).parent.parent / "kotlin" / "src" /
      "main" / "kotlin" / "tinymodel" / "AgenticLexicon.kt")


def _strings(text):
    return [json.loads('"' + m.replace('\\$', '$') + '"')
            for m in re.findall(r'"((?:[^"\\]|\\.)*)"', text)]


class KotlinAgenticParityTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kt = KT.read_text(encoding="utf-8")

    def test_all_cues_present(self):
        strings = _strings(self.kt)
        for label, cues in L.CUES.items():
            for phrase, _w in cues:
                self.assertIn(phrase, strings, f"{label}: {phrase}")

    def test_weights_verbatim(self):
        chunks = re.findall(r'^\s+"((?:[^"\\]|\\.)*)"\s*\+?$',
                            self.kt, re.M)
        joined = "".join(c.replace('\\$', '$') for c in chunks)
        self.assertTrue(joined.endswith(W.WEIGHTS_B85[-50:]))
        self.assertIn(W.WEIGHTS_B85[:50], joined)
        for scale in W.SCALES:
            self.assertIn(repr(scale), self.kt)
        for bias in W.BIASES:
            self.assertIn(repr(bias), self.kt)

    def test_labels(self):
        for label in L.LABELS:
            self.assertIn(f'"{label}"', self.kt)


if __name__ == "__main__":
    unittest.main()
