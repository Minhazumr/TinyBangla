#!/usr/bin/env python3
"""Complete-artifact size manifest. Budget: 2,000,000 bytes decimal (hard cap).

Counts every shipped intelligence asset, not just weights. Code/tables
not yet ported to Kotlin are reported separately, never hidden.

Binary weights are release assets, not git-tree files, so a fresh clone
will not have them. In that case this reports SKIPPED (budget NOT
verified) instead of crashing; fetch them with ./fetch_weights.sh.
Use --strict in release gating to fail (exit 2) when assets are missing.

Run: python3 size_manifest.py [--json] [--strict]
"""
import hashlib, json, os, sys
ROOT = os.path.dirname(os.path.abspath(__file__))
ASSETS = ["txn_heads.py", "txn_weights.py",  # Adam dual8k txn (2026-12-18 21:00, replaces personal_v5/store_v3 .tmdl2)
          "kotlin/assets/model/labels.json",
          "lexicon/lexicon.json", "taxonomy/taxonomy.json",
          "spelling/misspell_map.json",
          "shared_heads/__init__.py", "shared_heads/intent.py",
          "shared_heads/temporal.py", "shared_heads/context.py",
          "shared_heads/lexicon.py",
          "agentic_heads/__init__.py", "agentic_heads/clauses.py",
          "agentic_heads/heads.py", "agentic_heads/lexicon.py",
          "agentic_heads/model.py", "agentic_heads/weights.py",
          "agentic_heads/fallback.py",
          "agentic_heads/fallback_weights.py"]
# Python-reference-only today; must enter budget when ported to Kotlin.
REFERENCE_ONLY = ["lexicon/matcher.py", "store_direction/frames.py",
                  "normalisation.py", "normalisation_tables.py",
                  "amount_parser.py", "calibration.py",
                  "extraction/__init__.py", "extraction/numbers.py",
                  "extraction/dates.py", "extraction/entities.py"]
BUDGET = 2_000_000
FETCH_HINT = ("weights are release assets, not git-tree files; "
              "run ./fetch_weights.sh to download and verify them")

def entry(rel):
    p = os.path.join(ROOT, rel)
    if not os.path.isfile(p):
        return {"path": rel, "bytes": None, "sha256": None, "missing": True}
    with open(p, "rb") as f:
        data = f.read()
    return {"path": rel, "bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest(), "missing": False}

def missing_assets():
    return [r for r in ASSETS if not os.path.isfile(os.path.join(ROOT, r))]

def manifest():
    assets = [entry(r) for r in ASSETS]
    missing = [a["path"] for a in assets if a["missing"]]
    ref = [entry(r) for r in REFERENCE_ONLY
           if os.path.isfile(os.path.join(ROOT, r))]
    if missing:
        total = headroom = under = None
        status = "skipped_missing_assets"
    else:
        total = sum(a["bytes"] for a in assets)
        headroom = BUDGET - total
        under = total <= BUDGET
        status = "ok" if under else "over_budget"
    return {"budget_bytes": BUDGET, "assets": assets,
            "missing_assets": missing, "status": status,
            "complete_assets_bytes": total,
            "headroom_bytes": headroom,
            "under_budget": under,
            "reference_only_not_in_budget": ref,
            "reference_only_bytes": sum(a["bytes"] for a in ref),
            "note": "Compiled Kotlin/DEX not counted; dual8k txn weights + "
                    "shared_heads source + lexicon counted."}

if __name__ == "__main__":
    m = manifest()
    if "--json" in sys.argv:
        print(json.dumps(m, indent=1))
    elif m["missing_assets"]:
        print("SKIPPED: shipped-asset size budget NOT verified; "
              "missing asset(s):")
        for rel in m["missing_assets"]:
            print(f"  missing  {rel}")
        print(FETCH_HINT + ".")
        print(f"{m['reference_only_bytes']:>10,}  reference-only Python "
              f"(not in budget, port cost pending)")
    else:
        for a in m["assets"]:
            print(f"{a['bytes']:>10,}  {a['path']}")
        print(f"{m['complete_assets_bytes']:>10,}  COMPLETE ASSETS "
              f"(headroom {m['headroom_bytes']:,} B, under={m['under_budget']})")
        print(f"{m['reference_only_bytes']:>10,}  reference-only Python "
              f"(not in budget, port cost pending)")
    if m["missing_assets"]:
        sys.exit(2 if "--strict" in sys.argv else 0)
    sys.exit(0 if m["under_budget"] else 1)
