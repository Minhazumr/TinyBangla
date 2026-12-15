#!/usr/bin/env python3
"""Phase 1 lexicon merge CANDIDATE (not shipped).

Merges, in priority order:
  1. lexicon/lexicon.json               (shipped, 177 entries)
  2. lexicon/base_teacher_lexicon.json  (BASE teacher candidate, 148 entries)
  3. lexicon/misspellings.json          (generated misspellings, 313 entries;
                                         variants attached to the shipped/BASE
                                         entry they were generated from)

Rules (repo policy: existing wins on collision, ambiguity-filtered):
  - Entry identity = (normalized canonical, category_current,
    category_proposed, subcategory); duplicate-key entries merged
    (BASE 'cinema' appears twice).
  - Variant claims resolved in priority order (shipped entries first, in
    shipped order; then BASE-only entries). A normalized variant already
    claimed by an earlier entry is dropped from later entries, whether the
    later claim is same-category (dedupe) or cross-category (ambiguity).
    Shipped variants are therefore never displaced.
  - Entries left with zero variants are dropped.
  - Shipped ambiguous entries (category_current=None, abstain) kept as-is.
  - Output schema matches shipped lexicon.json (per-entry 'source' /
    'generated_variants' fields dropped), minified JSON.

Writes lexicon/lexicon_phase1_candidate.json ONLY. Shipped lexicon.json is
hash-checked before/after and never written. Prints merge stats, sizes and
eval results as JSON.

Eval: personal v5 model (experiments/base_teacher.Model), selective lexicon
override only when model confidence < 0.85, model intent unchanged,
hybrid_category current schema (ambiguous hit abstains). Same evaluator for
shipped and candidate arms.
"""
import gzip, hashlib, json, os, sys, zlib
from collections import Counter, defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "experiments"))
sys.path.insert(0, os.path.join(ROOT, "spelling"))
from lexicon.matcher import Lexicon, normalize, hybrid_category  # noqa: E402
from base_teacher import Model  # noqa: E402
from noise import apply_noise  # noqa: E402

SHIPPED = os.path.join(ROOT, "lexicon/lexicon.json")
OUT = os.path.join(ROOT, "lexicon/lexicon_phase1_candidate.json")


def load_entries(rel):
    with open(os.path.join(ROOT, rel), encoding="utf-8") as f:
        return json.load(f)


def key(e):
    return (normalize(e["canonical"]), e["category_current"],
            e["category_proposed"], e.get("subcategory"))


def build():
    shipped_doc = load_entries("lexicon/lexicon.json")
    shipped = shipped_doc["entries"]
    base = load_entries("lexicon/base_teacher_lexicon.json")["entries"]
    misspell = load_entries("lexicon/misspellings.json")["entries"]

    # Entry table in priority order; duplicate keys merged.
    entries, by_key, dup_key_merged = [], {}, 0
    for origin, src in (("shipped", shipped), ("base", base)):
        for e in src:
            k = key(e)
            if k in by_key:
                dup_key_merged += 1
                by_key[k]["_variants"].extend(e["variants"])
                continue
            ent = {"canonical": e["canonical"],
                   "category_proposed": e["category_proposed"],
                   "category_current": e["category_current"],
                   "subcategory": e.get("subcategory"),
                   "_origin": origin, "_variants": list(e["variants"])}
            for extra in ("candidates", "action"):  # ambiguous entries
                if extra in e:
                    ent[extra] = e[extra]
            by_key[k] = ent
            entries.append(ent)

    # Attach misspelling variants to their source entry.
    orphan = 0
    for e in misspell:
        ent = by_key.get(key(e))
        if ent is None:
            orphan += 1
            continue
        ent["_variants"].extend(sorted(e["variants"]))

    original_forms = {normalize(v) for e in shipped + base
                      for v in e["variants"]}

    # Variant claim resolution in priority order.
    claim = {}  # normalized variant -> (entry index, category_current)
    stats = Counter()
    cross_cat_forms = []
    kept_origin = Counter()
    for idx, ent in enumerate(entries):
        kept = []
        for v in ent["_variants"]:
            nv = normalize(v)
            if not nv:
                stats["dropped_empty"] += 1
                continue
            if nv in claim:
                owner_idx, owner_cat = claim[nv]
                if owner_idx == idx:
                    stats["dropped_within_entry"] += 1
                elif owner_cat == ent["category_current"]:
                    stats["dropped_same_category_duplicate"] += 1
                else:
                    stats["dropped_cross_category_ambiguous"] += 1
                    cross_cat_forms.append(
                        {"variant": nv, "kept_category": owner_cat,
                         "dropped_category": ent["category_current"],
                         "dropped_canonical": ent["canonical"]})
                continue
            claim[nv] = (idx, ent["category_current"])
            kept.append(v)
            kept_origin["original" if nv in original_forms
                        else "generated_misspelling"] += 1
        ent["variants"] = kept

    dropped_entries = [e["canonical"] for e in entries if not e["variants"]]
    entries = [e for e in entries if e["variants"]]
    for e in entries:
        e.pop("_variants")
    origin_counts = Counter(e.pop("_origin") for e in entries)

    doc = {"version": "phase1-candidate", "date": "2026-12-15",
           "mode": shipped_doc["mode"],
           "schema_current": shipped_doc["schema_current"],
           "schema_proposed_additions":
               shipped_doc["schema_proposed_additions"],
           "mapping_current": shipped_doc["mapping_current"],
           "owner_entries": shipped_doc["owner_entries"],
           "provenance": ("candidate merge of lexicon.json (shipped) + "
                          "base_teacher_lexicon.json + misspellings.json; "
                          "shipped wins variant collisions; NOT shipped"),
           "entries": entries}
    merge_stats = {
        "shipped_entries": len(shipped), "base_entries": len(base),
        "misspellings_entries": len(misspell),
        "duplicate_key_entries_merged": dup_key_merged,
        "misspellings_orphan_entries": orphan,
        "candidate_entries": len(entries),
        "candidate_entries_by_origin": dict(origin_counts),
        "entries_dropped_empty": dropped_entries,
        "variant_claims_before_dedupe":
            sum(len(e["variants"]) for e in shipped + base + misspell),
        "candidate_variants_kept": sum(len(e["variants"]) for e in entries),
        "kept_variants_by_origin": dict(kept_origin),
        "dropped": {k: stats[k] for k in sorted(stats)},
        "cross_category_dropped_forms": cross_cat_forms,
        "candidate_categories": dict(Counter(
            str(e["category_current"]) for e in entries)),
    }
    return doc, merge_stats, shipped, base, misspell


def sizes(path):
    data = open(path, "rb").read()
    return {"raw_bytes": len(data),
            "gzip9_bytes": len(gzip.compress(data, 9, mtime=0)),
            "zlib9_bytes": len(zlib.compress(data, 9)),
            "deflate9_raw_bytes": len(_deflate(data)),
            "sha256": hashlib.sha256(data).hexdigest()}


def _deflate(data):
    c = zlib.compressobj(9, zlib.DEFLATED, -15)
    return c.compress(data) + c.flush()


def evaluate(rows, lex, model, thresh=0.85):
    s = Counter()
    for r in rows:
        pi, pc, conf = model.predict(r["text"])
        m = lex.match(r["text"])
        hc, _src = hybrid_category(m, pc, "current")
        if m:
            s["lexicon_hits"] += 1
            if m["entry"]["category_current"] is None:
                s["lexicon_hits_ambiguous_abstain"] += 1
            elif m["entry"]["category_current"] == r["category"]:
                s["lexicon_hit_category_correct"] += 1
        if not (m and conf < thresh):
            hc = pc
        elif hc != pc:
            s["overrides"] += 1
            if hc == r["category"] and pc != r["category"]:
                s["fix"] += 1
            if hc != r["category"] and pc == r["category"]:
                s["break"] += 1
        s["n"] += 1
        s["model"] += (pi == r["intent"] and pc == r["category"])
        s["hybrid"] += (pi == r["intent"] and hc == r["category"])
    n = s["n"]
    return {**{k: s[k] for k in ("n", "model", "hybrid", "overrides",
                                 "fix", "break", "lexicon_hits",
                                 "lexicon_hit_category_correct",
                                 "lexicon_hits_ambiguous_abstain")},
            "model_acc": round(s["model"] / n, 4),
            "hybrid_acc": round(s["hybrid"] / n, 4)}


def main():
    shipped_hash_before = hashlib.sha256(open(SHIPPED, "rb").read()).hexdigest()
    doc, merge_stats, shipped, base, misspell = build()
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(doc, f, ensure_ascii=False, separators=(",", ":"))

    model = Model()
    cache = {}
    orig = model.predict
    model.predict = lambda t: cache.setdefault(t, orig(t))
    lex_shipped = Lexicon(shipped)
    lex_candidate = Lexicon(doc["entries"])
    lex_plus_base = Lexicon(shipped + base)
    arms = {"shipped": lex_shipped, "candidate": lex_candidate}

    def both(rows):
        return {name: evaluate(rows, lex, model)
                for name, lex in arms.items()}

    dev = [json.loads(l) for l in gzip.open(
        os.path.join(ROOT, "exp_devset/dev.jsonl.gz"), "rt",
        encoding="utf-8")]
    personal = [r for r in dev if r["mode"] == "personal"
                and r.get("slice") == "main"]

    results = {"merge": merge_stats,
               "sizes": {"shipped_lexicon": sizes(SHIPPED),
                         "candidate_lexicon": sizes(OUT),
                         "base_teacher": sizes(os.path.join(
                             ROOT, "lexicon/base_teacher_lexicon.json")),
                         "misspellings": sizes(os.path.join(
                             ROOT, "lexicon/misspellings.json"))},
               "dev_personal": {**both(personal),
                                "shipped_plus_base":
                                    evaluate(personal, lex_plus_base, model)},
               "noisy_dev_bl_bn": {}}
    noisy_src = [r for r in personal if r["lang"] in ("bl", "bn")]
    for lvl in ("light", "medium", "heavy"):
        rows = [{**r, "text": apply_noise(r["text"], r["lang"], lvl,
                                          mode="misspell-eval", index=i)}
                for i, r in enumerate(noisy_src)]
        results["noisy_dev_bl_bn"][lvl] = both(rows)

    for name, rel in (("seen_lexicon", "lexicon/seen_lexicon_test.jsonl"),
                      ("unseen_brand", "lexicon/unseen_brand_test.jsonl"),
                      ("variant_robustness",
                       "lexicon/variant_robustness_test.jsonl")):
        rows = [{"text": r["text"], "intent": r["intent"],
                 "category": r["category_current"], "slice": r["slice"]}
                for r in (json.loads(l) for l in open(
                    os.path.join(ROOT, rel), encoding="utf-8"))]
        results[name] = {"all": both(rows)}
        for slice_ in sorted({r["slice"] for r in rows}):
            results[name][slice_] = both(
                [r for r in rows if r["slice"] == slice_])

    # Novel-vocab probe (BASE teacher) + coverage probe (generated forms),
    # constructions copied from experiments/base_teacher.py and
    # experiments/misspell_expand.py.
    exv = {normalize(v) for e in shipped for v in e["variants"]}
    novel = [{"text": f"{v} 500 taka", "intent": "expense",
              "category": e["category_current"]}
             for e in base for v in e["variants"]
             if normalize(v) not in exv]
    results["novel_probe"] = both(novel)
    cov = [{"text": f"{v} 500 taka", "intent": "expense",
            "category": e["category_current"]}
           for e in misspell for v in e["variants"]
           if " " not in normalize(v) and len(normalize(v)) >= 4]
    results["coverage_probe"] = {**both(cov),
                                 "shipped_plus_base":
                                     evaluate(cov, lex_plus_base, model)}

    # Size gate: candidate replaces shipped lexicon in the manifest total.
    manifest_total = 730781
    cand_raw = results["sizes"]["candidate_lexicon"]["raw_bytes"]
    ship_raw = results["sizes"]["shipped_lexicon"]["raw_bytes"]
    results["size_gate"] = {
        "manifest_total_shipped_bytes": manifest_total,
        "total_if_candidate_replaces_shipped":
            manifest_total - ship_raw + cand_raw,
        "total_if_candidate_added_alongside": manifest_total + cand_raw,
        "budget_bytes": 5000000}
    results["size_gate"]["headroom_if_replaces"] = (
        5000000 - results["size_gate"]["total_if_candidate_replaces_shipped"])

    shipped_hash_after = hashlib.sha256(open(SHIPPED, "rb").read()).hexdigest()
    results["shipped_lexicon_untouched"] = (
        shipped_hash_before == shipped_hash_after)
    print(json.dumps(results, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
