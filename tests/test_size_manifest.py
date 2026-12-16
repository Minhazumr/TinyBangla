import json, os, sys, unittest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import size_manifest

MISSING = size_manifest.missing_assets()
SKIP_REASON = ("shipped weights absent (release assets, not git-tree "
               "files); run ./fetch_weights.sh -- missing: "
               + ", ".join(MISSING))

class TestSizeManifest(unittest.TestCase):
    @unittest.skipIf(MISSING, SKIP_REASON)
    def test_complete_assets_under_5mb_decimal(self):
        m = size_manifest.manifest()
        self.assertLessEqual(m["complete_assets_bytes"], 2_000_000)
        self.assertGreater(m["headroom_bytes"], 0)
    def test_json_assets_minified_and_valid(self):
        root = size_manifest.ROOT
        for rel in ("kotlin/assets/model/labels.json",
                    "lexicon/lexicon.json", "taxonomy/taxonomy.json",
                    "spelling/misspell_map.json"):
            path = os.path.join(root, rel)
            if not os.path.isfile(path):
                continue  # covered by the missing-assets skip above
            with open(path, encoding="utf-8") as f:
                raw = f.read()
            json.loads(raw)  # valid
            self.assertLessEqual(raw.count("\n"), 1, rel + " not minified")
    def test_manifest_covers_all_assets(self):
        m = size_manifest.manifest()
        self.assertEqual(len(m["assets"]), len(size_manifest.ASSETS))
        if MISSING:
            # No crash and no fake total when weights are absent.
            self.assertEqual(m["missing_assets"], MISSING)
            self.assertIsNone(m["complete_assets_bytes"])
            self.assertIsNone(m["under_budget"])
            self.assertEqual(m["status"], "skipped_missing_assets")
        else:
            self.assertEqual(sum(a["bytes"] for a in m["assets"]),
                             m["complete_assets_bytes"])

if __name__ == "__main__":
    unittest.main()
