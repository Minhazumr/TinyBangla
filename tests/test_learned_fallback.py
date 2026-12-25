"""Learned two-head fallback: fallback-only contract + Kotlin parity."""
import pathlib
import re
import unittest

from agentic_heads import analyze_agentic, fallback
from agentic_heads import fallback_weights as FW

KT = (pathlib.Path(__file__).parent.parent / "kotlin" / "src" /
      "main" / "kotlin" / "tinymodel" / "AgenticFallbackWeights.kt")


class LearnedFallbackTest(unittest.TestCase):
    def test_weights_shape(self):
        import base64
        raw = base64.b85decode(FW.WEIGHTS_B85)
        self.assertEqual(len(raw), 9 * (FW.DIM + FW.STRUCT_DIMS))
        self.assertEqual(len(FW.SCALES), 9)
        self.assertEqual(len(FW.BIASES), 9)

    def test_kotlin_weights_verbatim(self):
        kt = KT.read_text(encoding="utf-8")
        chunks = re.findall(r'^\s+"((?:[^"\\]|\\.)*)"\s*[,+]?$', kt, re.M)
        joined = "".join(c.replace("\\$", "$").replace('\\"', '"').replace("\\\\", "\\") for c in chunks)
        self.assertEqual(joined, FW.WEIGHTS_B85)
        for scale in FW.SCALES:
            self.assertIn(repr(scale), kt)

    def test_never_vetoes_resolved(self):
        # Strong rule/hybrid resolutions keep their source.
        for text in ("kalke file ta pathate parbe?", "ami kalke asbo"):
            a = analyze_agentic(text)
            self.assertEqual(a["status"], "resolved")
            self.assertNotEqual(a["clauses"][0]["source"],
                                "learned-fallback")

    def test_vague_still_asks(self):
        for text in ("oita kore dio", "hmm oita niye pore kotha hobe"):
            self.assertNotEqual(analyze_agentic(text)["status"],
                                "resolved")

    def test_gate_thresholds(self):
        self.assertEqual((fallback.TAU, fallback.MARGIN, fallback.TB),
                         (0.55, 0.10, 0.60))
        self.assertEqual((fallback.TAU_ZERO, fallback.MARGIN_ZERO,
                          fallback.TB_ZERO), (0.55, 0.15, 0.65))


if __name__ == "__main__":
    unittest.main()
