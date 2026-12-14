import json, os, sys, unittest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import size_manifest

class TestSizeManifest(unittest.TestCase):
    def test_complete_assets_under_5mb_decimal(self):
        m = size_manifest.manifest()
        self.assertLessEqual(m["complete_assets_bytes"], 5_000_000)
        self.assertGreater(m["headroom_bytes"], 0)
    def test_json_assets_minified_and_valid(self):
        root = size_manifest.ROOT
        for rel in ("kotlin/assets/model/labels.json",
                    "lexicon/lexicon.json", "taxonomy/taxonomy.json"):
            raw = open(os.path.join(root, rel), encoding="utf-8").read()
            json.loads(raw)  # valid
            self.assertLessEqual(raw.count("\n"), 1, rel + " not minified")
    def test_manifest_covers_all_assets(self):
        m = size_manifest.manifest()
        self.assertEqual(len(m["assets"]), 5)
        self.assertEqual(sum(a["bytes"] for a in m["assets"]),
                         m["complete_assets_bytes"])

if __name__ == "__main__":
    unittest.main()
