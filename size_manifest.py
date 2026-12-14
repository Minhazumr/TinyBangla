#!/usr/bin/env python3
"""Complete-artifact size manifest. Budget: 5,000,000 bytes decimal.

Counts every shipped intelligence asset, not just weights. Code/tables
not yet ported to Kotlin are reported separately, never hidden.
Run: python3 size_manifest.py [--json]
"""
import hashlib, json, os, sys
ROOT = os.path.dirname(os.path.abspath(__file__))
ASSETS = ["kotlin/assets/model/personal_v5.bin",
          "kotlin/assets/model/store_v3.bin",
          "kotlin/assets/model/labels.json",
          "lexicon/lexicon.json", "taxonomy/taxonomy.json"]
# Python-reference-only today; must enter budget when ported to Kotlin.
REFERENCE_ONLY = ["normalisation.py", "normalisation_tables.py",
                  "amount_parser.py", "calibration.py",
                  "extraction/__init__.py", "extraction/numbers.py",
                  "extraction/dates.py", "extraction/entities.py"]
BUDGET = 5_000_000

def entry(rel):
    p = os.path.join(ROOT, rel)
    return {"path": rel, "bytes": os.path.getsize(p),
            "sha256": hashlib.sha256(open(p, "rb").read()).hexdigest()}

def manifest():
    assets = [entry(r) for r in ASSETS]
    ref = [entry(r) for r in REFERENCE_ONLY if os.path.exists(os.path.join(ROOT, r))]
    total = sum(a["bytes"] for a in assets)
    return {"budget_bytes": BUDGET, "assets": assets,
            "complete_assets_bytes": total,
            "headroom_bytes": BUDGET - total,
            "under_budget": total <= BUDGET,
            "reference_only_not_in_budget": ref,
            "reference_only_bytes": sum(a["bytes"] for a in ref),
            "note": "Compiled Kotlin/DEX unknown (no JDK); shared-heads "
                    "module, if shipped, must fit headroom or displace assets."}

if __name__ == "__main__":
    m = manifest()
    if "--json" in sys.argv:
        print(json.dumps(m, indent=1))
    else:
        for a in m["assets"]:
            print(f"{a['bytes']:>10,}  {a['path']}")
        print(f"{m['complete_assets_bytes']:>10,}  COMPLETE ASSETS "
              f"(headroom {m['headroom_bytes']:,} B, under={m['under_budget']})")
        print(f"{m['reference_only_bytes']:>10,}  reference-only Python "
              f"(not in budget, port cost pending)")
    sys.exit(0 if m["under_budget"] else 1)
