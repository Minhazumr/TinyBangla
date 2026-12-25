"""Adam dual8k txn heads: shape, Kotlin verbatim, compat, examples."""
import base64
import pathlib
import re
import unittest

import txn_heads
import txn_weights as TW

KT = (pathlib.Path(__file__).parent.parent / "kotlin" / "src" /
      "main" / "kotlin" / "tinymodel" / "TxnWeights.kt")


class TxnHeadsTest(unittest.TestCase):
    def test_weights_shape(self):
        raw = base64.b85decode(TW.WEIGHTS_B85)
        self.assertEqual(len(raw), 43 * TW.DIM)
        self.assertEqual(len(TW.SCALES), 43)
        self.assertEqual(len(TW.BIASES), 43)

    def test_kotlin_weights_verbatim(self):
        kt = KT.read_text(encoding="utf-8")
        chunks = re.findall(r'^\s+"((?:[^"\\]|\\.)*)"\s*[,+]?$', kt, re.M)
        joined = "".join(c.replace("\\$", "$").replace('\\"', '"')
                         .replace("\\\\", "\\") for c in chunks)
        self.assertEqual(joined, TW.WEIGHTS_B85)
        for scale in TW.SCALES:
            self.assertIn(repr(scale), kt)

    def test_personal_examples(self):
        cases = [
            ("bajar theke 500 takar mach kinlam", "expense"),
            ("salary 30000 taka account e dhuklo", "income"),
            ("bkash theke bank e 5000 pathalam", "transfer"),
            ("amar balance koto ache", "query"),
        ]
        for text, intent in cases:
            got, cat, prob = txn_heads.predict_personal(text)
            self.assertEqual(got, intent, text)
            self.assertIn(cat, TW.PERSONAL_COMPAT[intent])
            self.assertGreater(prob, 0.0)

    def test_store_examples(self):
        cases = [
            ("customer 200 takar chal kinlo", "sell"),
            ("supplier theke 5000 takar mal kinlam", "purchase"),
            ("rahim 1000 taka baki rekheche", "due"),
            ("baki taka shodh kore dilo", "payment_received"),
        ]
        for text, intent in cases:
            got, cat, prob = txn_heads.predict_store(text)
            self.assertEqual(got, intent, text)
            self.assertIn(cat, TW.STORE_COMPAT[intent])
            self.assertGreater(prob, 0.0)


if __name__ == "__main__":
    unittest.main()
