"""Kotlin v2 port parity: tables in NormalisationTables.kt must equal
normalisation_tables.py, new core files stay under the 400-line cap and
network-free, and TinyModel's joint decode is untouched by the port
(additive APIs only -- transaction regression gate).

Behavioural parity (normalisation/extraction/calibration goldens) runs
in Kotlin via ContractTest.kt / kotlin/run_tests.sh; this file is the
drift guard that runs without a Kotlin toolchain.
"""
import re
import unittest
from pathlib import Path

import normalisation_tables as T

ROOT = Path(__file__).resolve().parents[1]
CORE = ROOT / "kotlin/src/main/kotlin/tinymodel"
NEW_FILES = ["NormalisationTables.kt", "Normalisation.kt",
             "AmountParser.kt", "Calibration.kt", "Extraction.kt",
             "ExtractionCandidates.kt", "ExtractionNumbers.kt",
             "ExtractionDates.kt", "ExtractionEntities.kt"]


def read(name):
    return (CORE / name).read_text(encoding="utf-8")


def parse_map(src, name):
    m = re.search(rf"val {name}: Map<String, (?:String|Double)> = mapOf\((.*?)\)",
                  src, re.S)
    assert m, name
    pairs = re.findall(r'"([^"]*)" to (?:"([^"]*)"|([0-9.]+))', m.group(1))
    return {k: (v if v else float(num)) for k, v, num in pairs}


def parse_set(src, name):
    m = re.search(rf"val {name}: Set<String> = setOf\((.*?)\)", src, re.S)
    assert m, name
    return set(re.findall(r'"([^"]*)"', m.group(1)))


def parse_vocab(src, name):
    m = re.search(rf"val {name}: Set<String> = \((.*?)\)\.split", src, re.S)
    assert m, name
    return set("".join(re.findall(r'"([^"]*)"', m.group(1))).split())


class TablesParityTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.src = read("NormalisationTables.kt")

    def test_vocab(self):
        self.assertEqual(parse_vocab(self.src, "LATIN_VOCAB"), T.LATIN_VOCAB)
        self.assertEqual(parse_vocab(self.src, "BN_VOCAB"), T.BN_VOCAB)
        self.assertEqual(len(T.LATIN_VOCAB), 475)
        self.assertEqual(len(T.BN_VOCAB), 312)

    def test_string_maps(self):
        self.assertEqual(parse_map(self.src, "BN_TO_BL"), T.BN_TO_BL)
        self.assertEqual(parse_map(self.src, "BL_TO_BN"), T.BL_TO_BN)
        self.assertEqual(parse_map(self.src, "ABBREV"), T.ABBREV)

    def test_numeric_maps(self):
        for name in ("UNITS", "MULTIPLIERS", "FRACTION_PREFIX"):
            got = parse_map(self.src, name)
            want = {k: float(v) for k, v in getattr(T, name).items()}
            self.assertEqual(got, want, name)

    def test_sets(self):
        for name in ("PROTECTED", "NEGATION", "FUTURE", "HALF_PREFIX",
                     "QUARTER_LESS", "CURRENCY_WORDS"):
            self.assertEqual(parse_set(self.src, name),
                             getattr(T, name), name)


class PortShapeTest(unittest.TestCase):
    def test_new_files_exist_under_400_lines_no_network(self):
        banned = ["java.net", "HttpURLConnection", "OkHttp", "Retrofit",
                  "Socket", "URL("]
        for name in NEW_FILES:
            src = read(name)
            self.assertLessEqual(src.count("\n") + 1, 400, name)
            for token in banned:
                self.assertNotIn(token, src, f"{name}: {token}")

    def test_tinymodel_joint_decode_untouched_by_port(self):
        # Transaction gate: predict() still routes through Spelling only; the v2
        # normaliser/extraction/calibration are opt-in host APIs.
        src = read("TinyModel.kt")
        self.assertIn("Spelling.normalize", src)
        for token in ("Normalisation", "Extraction", "Calibration"):
            self.assertNotIn(token, src)

    def test_no_edit_distance_1_in_port(self):
        src = read("Normalisation.kt")
        self.assertIn("no broad edit-distance", src)
        self.assertIn("guardedLongFuzzy", src)
        self.assertIn("PROTECTED", src)


if __name__ == "__main__":
    unittest.main()
