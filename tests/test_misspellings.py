"""Banglish misspelling lexicon guards (2026-12-15 expansion).

Lexicon: spelling/noise.py BANGLISH_VARIANTS (augmentation source),
mirrored into normalisation_tables.EXPLICIT and Kotlin Spelling.kt.
"""
import collections
import os
import re
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "spelling"))
from noise import BANGLISH_VARIANTS  # noqa: E402
from normalize import EXPLICIT as V1_EXPLICIT, normalize as v1_normalize  # noqa: E402
from augment import augment_rows  # noqa: E402
import normalisation as N2  # noqa: E402
from normalisation_tables import EXPLICIT as TABLE_EXPLICIT, LATIN_VOCAB, PROTECTED  # noqa: E402

# Pre-expansion exceptions: variant is also a vocab word (abbreviations /
# nasta snack-vs-nosto). New variants must not add to this set.
VOCAB_VARIANT_EXCEPTIONS = {"tk", "bal", "nasta"}


class LexiconGuardTest(unittest.TestCase):
    def test_size(self):
        self.assertGreaterEqual(len(BANGLISH_VARIANTS), 150)
        self.assertGreaterEqual(
            sum(len(v) for v in BANGLISH_VARIANTS.values()), 400)

    def test_no_duplicate_or_ambiguous_variants(self):
        counts = collections.Counter(
            v for vs in BANGLISH_VARIANTS.values() for v in vs)
        self.assertEqual([v for v, c in counts.items() if c > 1], [])

    def test_variant_is_not_canonical_or_protected(self):
        for canon, variants in BANGLISH_VARIANTS.items():
            for v in variants:
                self.assertNotIn(v, BANGLISH_VARIANTS, v)
                self.assertNotIn(v, PROTECTED, v)
                self.assertNotEqual(v, canon)

    def test_variant_not_existing_vocab_word(self):
        bad = [(v, c) for c, vs in BANGLISH_VARIANTS.items() for v in vs
               if v in LATIN_VOCAB and v not in VOCAB_VARIANT_EXCEPTIONS]
        self.assertEqual(bad, [])

    def test_tables_in_sync(self):
        self.assertEqual(V1_EXPLICIT, TABLE_EXPLICIT)
        kt = open(os.path.join(
            ROOT, "kotlin/src/main/kotlin/tinymodel/Spelling.kt"),
            encoding="utf-8").read()
        pairs = dict(re.findall(r'"([^"]+)" to "([^"]+)"', kt))
        self.assertEqual(pairs, TABLE_EXPLICIT)


class NormalizeMisspellingsTest(unittest.TestCase):
    def test_common_forms(self):
        cases = {
            "bikash e balnce kto": "bkash e balance koto",
            "nogod e selary pelaam": "nagad e salary pelam",
            "rikshaw vara dilaam": "rickshaw vara dilam",
            "haspatal e khorosh holo": "hospital e khoroch holo",
            "shobjee aalu piyaj kinlaam": "sobji alu peyaj kinlam",
            "[MODE=STORE] dukane bakii aadai": "[MODE=STORE] dokane baki aday",
        }
        for text, want in cases.items():
            self.assertEqual(v1_normalize(text), want, text)
            self.assertEqual(N2.normalize(text, "explicit"), want, text)

    def test_protected_words_untouched(self):
        for text in ("kalke kinbo na", "taka paini ekhon",
                     "agamikal pathabo hobena"):
            self.assertEqual(N2.normalize(text, "explicit"), text)


class AugmentationTest(unittest.TestCase):
    def test_augment_emits_new_forms(self):
        rows = [{"text": f"{c} 500 taka", "lang": "bl",
                 "intent": "expense", "category": "groceries"}
                for c in ("bkash", "salary", "rickshaw", "hospital")
                for _ in range(50)]
        aug = augment_rows(rows, mode="personal", seed=7)
        forms = {"bikash", "bksh", "selary", "salari",
                 "rikshaw", "riksha", "haspatal", "hospitl"}
        hits = [r for r in aug if forms & set(r["text"].split())]
        self.assertTrue(hits, "augmentation never emitted new misspellings")
        self.assertGreater(len(aug), len(rows))


if __name__ == "__main__":
    unittest.main()
