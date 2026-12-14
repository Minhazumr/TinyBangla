"""Kotlin <-> Python mirror parity: same constants/disclosure, no
network APIs, per-file line cap. (No kotlinc on this VM, so Kotlin is
checked textually; behaviour is verified via the Python mirror.)"""
import re
import unittest
from pathlib import Path

from tests.reference import anonymiser, gate

ROOT = Path(__file__).resolve().parents[1]
KT = ROOT / "kotlin-extras/src/main/kotlin/dev/tinymodel/extras"


def read(name):
    return (KT / name).read_text(encoding="utf-8")


class KotlinParityTest(unittest.TestCase):
    def test_files_exist_and_under_400_lines(self):
        for name in ["TaxonomyConsultant.kt", "ConfidenceGate.kt",
                     "CommunityAnonymiser.kt", "MiniJson.kt"]:
            lines = read(name).count("\n") + 1
            self.assertLessEqual(lines, 400, f"{name}: {lines} lines")

    def test_no_network_apis(self):
        banned = ["java.net", "HttpURLConnection", "OkHttp", "Retrofit",
                  "Socket", "URL("]
        for path in KT.glob("*.kt"):
            src = path.read_text(encoding="utf-8")
            for token in banned:
                self.assertNotIn(token, src, f"{path.name}: {token}")

    def test_gate_thresholds_match(self):
        src = read("ConfidenceGate.kt")
        for const, value in [("AUTO_THRESHOLD", gate.AUTO_THRESHOLD),
                             ("CONFIRM_THRESHOLD", gate.CONFIRM_THRESHOLD),
                             ("AUTO_MARGIN", gate.AUTO_MARGIN)]:
            m = re.search(rf"{const} = ([0-9.]+)", src)
            self.assertIsNotNone(m, const)
            self.assertEqual(float(m.group(1)), value, const)
        for key in ["baki_direction", "person_direction", "item_direction"]:
            self.assertIn(key, src)

    def test_taxonomy_thresholds_and_api_match(self):
        src = read("TaxonomyConsultant.kt")
        self.assertIn("BLOCK_THRESHOLD = 0.82", src)
        self.assertIn("WARN_THRESHOLD = 0.62", src)
        for api in ["fun fromJson", "fun resolve", "fun modelOutput",
                    "fun similar", "fun propose", "fun confirm",
                    "fun mergeCategories", "mergedInto"]:
            self.assertIn(api, src)

    def test_anonymiser_terms_and_disclosure_match(self):
        src = read("CommunityAnonymiser.kt")
        self.assertIn(f'TERMS_VERSION = "{anonymiser.TERMS_VERSION}"', src)
        # Disclosure is concatenated in Kotlin; check key sentences.
        for phrase in ["anonymised", "names, amounts, accounts, dates and "
                       "IDs are removed", "Nothing is sent by this build",
                       "cannot be perfectly unlearned",
                       "bring-your-own-key"]:
            self.assertIn(phrase, src)
            self.assertIn(phrase, anonymiser.DISCLOSURE_EN)
        for ph in ["<PERSON>", "<AMOUNT>", "<ACCOUNT>", "<DATE>", "<ID>"]:
            self.assertIn(ph, src)


if __name__ == "__main__":
    unittest.main()
