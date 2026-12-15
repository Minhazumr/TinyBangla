#!/usr/bin/env python3
"""Build shipped lexicon + typo table (Phase lexicon+typo, 2026-12-15).

Shipped lexicon = authored entries (lexicon_data.py, incl. BD brand
expansion) + BASE-teacher entries (base_teacher_lexicon.json) + generated
misspelling variants (misspellings.json candidate; same transforms
generated here for authored entries added after that candidate).
Authored entries win variant collisions; BASE entries whose variants are
all already claimed by an authored entry of another category are dropped
(doi/pauruti/mineral water/cha -- existing shipped behaviour preserved).
Ambiguous conglomerate entries are kept and must abstain.

Typo table = spelling/misspell_map.json candidate, filtered: variant must
not be a known word (train vocab, explicit/abbrev/protected, lexicon
variant/canonical, taxonomy alias, person/account/stop words), not a
morphological suffix form of its canonical (abbu->abbur class), not
another canonical, len>=4 Latin / >=3 Bangla.

Usage: python3 lexicon/build_shipped.py [--eval] [--write]
Default is --eval only (no files written). --write writes
lexicon/lexicon.json (minified) + spelling/misspell_map.json (minified)
and docs/LEXICON-TYPO-PHASE.md with the measured metrics.
"""
import gzip, json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "lexicon"))
sys.path.insert(0, os.path.join(ROOT, "experiments"))
sys.path.insert(0, os.path.join(ROOT, "spelling"))
from lexicon_data import ENTRIES, AMBIGUOUS_CANDIDATES  # noqa: E402
from matcher import Lexicon, normalize  # noqa: E402

CURRENT = lambda c: "dining" if c == "soft_drink" else c  # noqa: E731
# Authored canonicals present before 2026-12-15 expansion: candidate
# misspellings were generated for these + BASE teacher only.
NEW_SINCE_CANDIDATE = 112  # trailing ENTRIES added 2026-12-15


def authored_entries():
    out = []
    for canonical, cat, sub, variants in ENTRIES:
        vs = list(dict.fromkeys(variants.split("|")))
        e = {"canonical": canonical, "category_proposed": cat,
             "category_current": None if cat == "ambiguous" else CURRENT(cat),
             "subcategory": sub, "variants": vs}
        if cat == "ambiguous":
            e["candidates"] = AMBIGUOUS_CANDIDATES.get(canonical, [])
            e["action"] = "abstain_ask_user"
        out.append(e)
    return out


def known_words(authored, base):
    import normalisation_tables as T
    import spelling.normalize as SN
    from noise import BANGLISH_VARIANTS, BN_TO_BL, BL_TO_BN
    from extraction.entities import PERSON_DICT, ACCOUNT_DICT, STOP, BN_STOP
    known = (set(T.LATIN_VOCAB) | set(T.BN_VOCAB) | set(T.EXPLICIT)
             | set(T.EXPLICIT.values()) | set(T.ABBREV) | set(T.ABBREV.values())
             | set(T.PROTECTED) | set(T.UNITS) | set(T.MULTIPLIERS)
             | set(BN_TO_BL) | set(BN_TO_BL.values()) | set(BL_TO_BN)
             | set(PERSON_DICT) | set(ACCOUNT_DICT) | set(STOP) | set(BN_STOP)
             | set(BANGLISH_VARIANTS)
             | {v for vs in BANGLISH_VARIANTS.values() for v in vs}
             | set(SN.LATIN_VOCAB) | set(SN.BN_VOCAB))
    known |= {normalize(v) for e in authored + base for v in e["variants"]}
    known |= {normalize(e["canonical"]) for e in authored + base}
    tax = json.load(open(os.path.join(ROOT, "taxonomy/taxonomy.json"),
                         encoding="utf-8"))
    for c in tax["categories"]:
        for a in c.get("aliases", []):
            known.add(normalize(a if isinstance(a, str)
                                else a.get("alias", "")))
    return known


def build_lexicon():
    authored = authored_entries()
    base = json.load(open(os.path.join(
        ROOT, "lexicon/base_teacher_lexicon.json"), encoding="utf-8"))["entries"]
    cand = json.load(open(os.path.join(
        ROOT, "lexicon/misspellings.json"), encoding="utf-8"))["entries"]
    cand_by = {(e["canonical"].lower(), e["category_current"]): e["variants"]
               for e in cand}
    # authored variant claims (collision guard, authored wins)
    claimed = {}
    for e in authored:
        for v in e["variants"]:
            claimed.setdefault(normalize(v), e["category_current"])
    entries, dropped = [], []
    for e in authored:
        extra = cand_by.get((e["canonical"].lower(), e["category_current"]), [])
        e = {**e, "variants": list(dict.fromkeys(e["variants"] + sorted(extra)))}
        entries.append(e)
    # Generic BASE words that span categories must abstain, not override:
    # gas (bills/transport), ticket(s) (transport/entertainment),
    # room (rent/lodging), hotel (dining/lodging). Longer authored phrases
    # (gas bill, movie/train ticket, hotel khabar) still win by length.
    generic_amb = {"gas": ["bills", "transport"],
                   "ticket": ["transport", "entertainment"],
                   "tickets": ["transport", "entertainment"],
                   "room": ["rent", "entertainment"],
                   "hotel": ["dining", "entertainment"]}
    for e in base:
        extra = cand_by.get((e["canonical"].lower(), e["category_current"]), [])
        vs = [v for v in dict.fromkeys(e["variants"] + sorted(extra))
              if claimed.get(normalize(v), e["category_current"])
              == e["category_current"]]
        e = {**e, "variants": vs}
        if e["canonical"].lower() in generic_amb:
            e = {**e, "category_proposed": "ambiguous",
                 "category_current": None,
                 "candidates": generic_amb[e["canonical"].lower()],
                 "action": "abstain_ask_user"}
        entries.append(e)
    # No non-ambiguous entry may claim an ambiguous entry's exact variant
    # (matcher is first-wins; abstention must not be shadowed).
    amb_vars = {normalize(v) for e in entries if not e["category_current"]
                for v in e["variants"]}
    for e in entries:
        if e["category_current"]:
            e["variants"] = [v for v in e["variants"]
                             if normalize(v) not in amb_vars]
    # generated misspellings for entries added after the candidate
    from misspell_expand import phrase_variants, STOP as GEN_STOP
    known = known_words(authored, base)
    var_cats = {}
    for e in entries:
        for v in e["variants"]:
            var_cats.setdefault(normalize(v), set()).add(e["category_current"])
    new_entries = entries[len(authored) - NEW_SINCE_CANDIDATE:len(authored)]
    gen = []
    for e in new_entries:
        if not e["category_current"]:
            continue
        cand_v = set()
        for v in e["variants"]:
            cand_v |= phrase_variants(v)
        cand_v = {c for c in cand_v if c not in GEN_STOP
                  and normalize(c) not in var_cats and normalize(c) not in known}
        for c in sorted(cand_v)[:60]:
            gen.append((c, e))
    claim = {}
    for c, e in gen:
        claim.setdefault(c, set()).add(e["category_current"])
    added = 0
    for c, e in gen:
        if len(claim[c]) == 1 and c not in e["variants"]:
            e["variants"].append(c); added += 1
    for e in entries:
        e["variants"] = list(dict.fromkeys(e["variants"]))
    return entries, {"authored": len(authored), "base_teacher": len(base),
                     "base_generic_made_ambiguous": 5,
                     "new_brand_generated_variants": added}


def build_typo(authored, base):
    import normalisation_tables as T
    cmap = json.load(open(os.path.join(
        ROOT, "spelling/misspell_map.json"), encoding="utf-8"))["map"]
    known = known_words(authored, base)
    canons = set(cmap.values())
    suf = ("er", "r", "e", "te", "ke", "ta", "ti", "der", "gulo",
           "এর", "ে", "তে", "র", "কে", "টা", "টি", "গুলো", "য়")
    out = {}
    for v, c in cmap.items():
        if v in known or v in canons or c in T.PROTECTED or " " in v:
            continue
        if any(c == v + s or v == c + s for s in suf):
            continue  # morphology, not typo (abbu->abbur class)
        # suffixed form of a known/canonical stem (bajare = bajar+e):
        # suffix splitting owns these, typo table must not eat the suffix
        if any(v.endswith(s) and len(v) > len(s) + 2 and
               (v[:-len(s)] in known or v[:-len(s)] == c)
               for s in suf):
            continue
        bn = any("\u0980" <= ch <= "\u09ff" for ch in v)
        if len(c) < 3 or (len(v) < 3 if bn else len(v) < 4):
            continue
        out[v] = c
    return dict(sorted(out.items())), len(cmap)


def evaluate(rows, lex, model, thresh=0.85):
    """Hybrid: selective lexicon override conf<thresh; ambiguous abstains."""
    s = dict(n=0, model=0, hybrid=0, overrides=0, fix=0, break_=0)
    for r in rows:
        pi, pc, conf = model.predict(r["text"])
        hc = pc
        m = lex.match(r["text"]) if lex else None
        if m and m["entry"]["category_proposed"] != "ambiguous" \
                and conf < thresh:
            hc = m["entry"]["category_current"]
            if hc != pc:
                s["overrides"] += 1
                s["fix"] += hc == r["category"] and pc != r["category"]
                s["break_"] += hc != r["category"] and pc == r["category"]
        s["n"] += 1
        s["model"] += pi == r["intent"] and pc == r["category"]
        s["hybrid"] += pi == r["intent"] and hc == r["category"]
    s["model_acc"] = round(s["model"] / s["n"], 4)
    s["hybrid_acc"] = round(s["hybrid"] / s["n"], 4)
    return s


def run_eval(entries, typo):
    from base_teacher import Model
    from noise import apply_noise
    old_path = os.path.join(ROOT, "lexicon/lexicon.json")
    old_doc = json.load(open(old_path, encoding="utf-8"))
    if old_doc.get("version") == "0.1":
        old = Lexicon(old_doc["entries"])
    else:  # reconstruct pre-merge shipped lexicon: original 177 authored
        auth = authored_entries()
        orig_amb = {"Pran", "Fresh", "ACI", "Square", "Star", "Meena",
                    "Danish", "CP"}
        old_entries = ([e for e in auth if e["category_current"]][:169]
                       + [e for e in auth
                          if e["canonical"] in orig_amb])
        assert len(old_entries) == 177
        assert sum(len(e["variants"]) for e in old_entries) == 904
        old = Lexicon(old_entries)
    new = Lexicon(entries)
    dev = [json.loads(l) for l in gzip.open(
        os.path.join(ROOT, "exp_devset/dev.jsonl.gz"), "rt", encoding="utf-8")]
    personal = [r for r in dev if r["mode"] == "personal"
                and r.get("slice") == "main"]
    sets = {"dev_main": personal}
    noisy_src = [r for r in personal if r["lang"] in ("bl", "bn")]
    for lvl in ("light", "medium", "heavy"):
        sets[f"noisy_{lvl}"] = [
            {**r, "text": apply_noise(r["text"], r["lang"], lvl,
                                      mode="misspell-eval", index=i)}
            for i, r in enumerate(noisy_src)]
    for name, fn in (("unseen_brand", "unseen_brand_test.jsonl"),
                     ("variant_robustness", "variant_robustness_test.jsonl"),
                     ("seen_lexicon", "seen_lexicon_test.jsonl")):
        sets[name] = [{"text": r["text"], "intent": r["intent"],
                       "category": r["category_current"]}
                      for r in map(json.loads, open(
                          os.path.join(ROOT, "lexicon", fn), encoding="utf-8"))]
    # authored-variant probe for the 2026-12-15 brand expansion
    probe = []
    authored = authored_entries()
    for e in authored[len(authored) - NEW_SINCE_CANDIDATE:]:
        if e["category_current"]:
            for v in e["variants"]:
                probe.append({"text": f"{v} 500 taka", "intent": "expense",
                              "category": e["category_current"]})
    sets["new_brand_probe"] = probe
    res = {}
    model = Model(); cache = {}
    orig = model.predict
    model.predict = lambda t: cache.setdefault(t, orig(t))
    for name, rows in sets.items():
        res[name] = {"shipped_old": evaluate(rows, old, model) if old else None,
                     "merged": evaluate(rows, new, model)}
    # typo arm: spelling.normalize EXPLICIT += typo table (model input)
    import spelling.normalize as SN
    added = {k: v for k, v in typo.items() if k not in SN.EXPLICIT}
    SN.EXPLICIT.update(added); SN.normalize_word.cache_clear()
    cache.clear()
    for name, rows in sets.items():
        res[name]["merged_plus_typo_model_input_rejected"] = evaluate(rows, new, model)
    for k in added:
        del SN.EXPLICIT[k]
    SN.normalize_word.cache_clear()
    # typo table as shipped: normalisation explicit-tier token recovery
    # on noisy dev vs clean tokens (multiset intersection / clean tokens)
    import normalisation as N2
    from collections import Counter
    rec = {}
    for lvl in ("light", "medium", "heavy"):
        rows = [{**r, "text": apply_noise(r["text"], r["lang"], lvl,
                                          mode="misspell-eval", index=i)}
                for i, r in enumerate(noisy_src)]
        for label, tmap in (("explicit_only", {}), ("explicit_plus_typo", typo)):
            old_map = N2.TYPO_MAP; N2.TYPO_MAP = tmap
            hit = tot = 0
            for clean, noisy in zip(noisy_src, rows):
                ct = Counter(clean["text"].lower().split())
                ot = Counter(N2.normalize(noisy["text"], "explicit").lower().split())
                hit += sum((ct & ot).values()); tot += sum(ct.values())
            N2.TYPO_MAP = old_map
            rec.setdefault(lvl, {})[label] = round(hit / tot, 4)
    res["typo_explicit_token_recovery"] = rec
    return res


def main():
    entries, info = build_lexicon()
    authored = authored_entries()
    base = json.load(open(os.path.join(
        ROOT, "lexicon/base_teacher_lexicon.json"), encoding="utf-8"))["entries"]
    typo, typo_cand_n = build_typo(authored, base)
    info.update({"entries_shipped": len(entries),
                 "variants_shipped": sum(len(e["variants"]) for e in entries),
                 "ambiguous_entries": sum(
                     1 for e in entries if not e["category_current"]),
                 "typo_source_entries": typo_cand_n, "typo_shipped": len(typo)})
    res = run_eval(entries, typo)
    out = {"info": info, "eval": res}
    print(json.dumps(out, ensure_ascii=False, indent=1))
    if "--write" in sys.argv:
        doc = {"version": "0.2", "date": "2026-12-15", "mode": "personal",
               "schema_current": ["groceries", "dining", "transport", "bills",
                                  "rent", "health", "education", "shopping",
                                  "entertainment", "salary", "business_income",
                                  "remittance", "gift", "refund", "transfer",
                                  "balance_query", "spending_query"],
               "schema_proposed_additions": ["soft_drink"],
               "mapping_current": {"soft_drink": "dining"},
               "owner_entries": {"bazar/bajar": "groceries (market context)",
                                 "Coca-Cola/MaxCola/Akher rosh": "soft_drink"},
               "sources": ["lexicon_data.py authored (incl. 2026-12-15 BD "
                           "brand expansion)", "BASE LocalNlpDictionary "
                           "teacher", "generated misspelling variants "
                           "(ambiguity/collision-filtered)"],
               "entries": entries}
        with open(os.path.join(ROOT, "lexicon/lexicon.json"), "w",
                  encoding="utf-8") as f:
            json.dump(doc, f, ensure_ascii=False, separators=(",", ":"))
        with open(os.path.join(ROOT, "spelling/misspell_map.json"), "w",
                  encoding="utf-8") as f:
            json.dump({"version": "1", "source": "generated common-word "
                       "misspellings, known-word/morphology-filtered "
                       "(lexicon/build_shipped.py)", "map": typo},
                      f, ensure_ascii=False, separators=(",", ":"),
                      sort_keys=True)
        with open(os.path.join(ROOT, "docs/LEXICON-TYPO-PHASE.md"), "w",
                  encoding="utf-8") as f:
            f.write("# Phase lexicon+typo merge (2026-12-15)\n\n"
                    "BASE teacher + misspellings candidate merged into "
                    "shipped `lexicon/lexicon.json`; BD entity/brand "
                    "expansion in `lexicon/lexicon_data.py`; typo table "
                    "shipped as `spelling/misspell_map.json` (counted in "
                    "size manifest, Python-wired, Kotlin host-injectable). "
                    "Rebuild/eval: `python3 lexicon/build_shipped.py "
                    "[--write]`. Selective override conf<0.85; ambiguous "
                    "conglomerates abstain. Dev/noisy/probe sets are "
                    "synthetic/self-authored, not blind.\n\n```json\n"
                    + json.dumps(out, ensure_ascii=False, indent=1)
                    + "\n```\n")
        print("WROTE lexicon/lexicon.json spelling/misspell_map.json "
              "docs/LEXICON-TYPO-PHASE.md", file=sys.stderr)


if __name__ == "__main__":
    main()
