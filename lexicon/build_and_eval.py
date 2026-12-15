#!/usr/bin/env python3
"""Build authored lexicon + test sets, evaluate v2 personal model + hybrid.
Writes only inside lexicon/. Does not modify EVAL.md / train*.py / main test.
WARNING (2026-12-15): shipped lexicon/lexicon.json is built by
lexicon/build_shipped.py (authored + BASE teacher + misspellings); this
script's authored-only output must not overwrite it."""
import gzip, json, os, re, sys
from collections import Counter, defaultdict
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
from lexicon_data import ENTRIES, AMBIGUOUS_CANDIDATES
from matcher import Lexicon, normalize, hybrid_category
from experiments import train as P  # feature function + train LEX (read-only import)

CURRENT = lambda c: "dining" if c == "soft_drink" else c

def build_lexicon():
    entries = []
    for canonical, cat, sub, variants in ENTRIES:
        vs = []
        for v in variants.split("|"):
            if v not in vs: vs.append(v)
        e = {"canonical": canonical, "category_proposed": cat,
             "category_current": None if cat == "ambiguous" else CURRENT(cat),
             "subcategory": sub, "variants": vs}
        if cat == "ambiguous":
            e["candidates"] = AMBIGUOUS_CANDIDATES.get(canonical, [])
            e["action"] = "abstain_ask_user"
        entries.append(e)
    doc = {"version": "0.1", "date": "2026-12-14", "mode": "personal",
           "schema_current": P.CATS,
           "schema_proposed_additions": ["soft_drink"],
           "mapping_current": {"soft_drink": "dining"},
           "owner_entries": {"bazar/bajar": "groceries (market context)",
                             "Coca-Cola/MaxCola/Akher rosh": "soft_drink"},
           "entries": entries}
    with open(os.path.join(HERE, "lexicon_authored.json"), "w",
              encoding="utf-8") as f:
        json.dump(doc, f, ensure_ascii=False, indent=1)
    return entries

AMT = {"soft_drink": 60, "dining": 250, "groceries": 500, "health": 300,
       "transport": 120, "bills": 800, "shopping": 1200, "education": 2000,
       "entertainment": 400, "rent": 15000, "ambiguous": 200}
TEMPLATES = ["{v} {amt} taka", "{v} babod {amt} taka gelo",
             "spent {amt} on {v}", "{v} {amt} টাকা খরচ"]

def row(text, cat, slice_, item, cue=""):
    return {"text": text, "intent": "expense", "category_proposed": cat,
            "category_current": CURRENT(cat), "slice": slice_,
            "item": item, "cue": cue}

def seen_tests(entries):
    rows, i = [], 0
    for e in entries:
        vs = e["variants"]
        picks = [vs[0], vs[len(vs)//2], vs[-1]] if len(vs) >= 3 else vs[:]
        for v in dict.fromkeys(picks):
            amt = AMT[e["category_proposed"]] + (i % 5) * 10
            rows.append(row(TEMPLATES[i % 4].format(v=v, amt=amt),
                            e["category_proposed"],
                            "ambiguous" if e["category_proposed"] == "ambiguous" else "seen",
                            e["canonical"]))
            i += 1
    return rows

# Held-out brands/items: NOT in lexicon, NOT in train LEX (brand part).
# cue slice: generic category word present; bare slice: brand only + amount.
UNSEEN = [
 ("groceries","cue","Kazi Farms egg","egg"),("groceries","cue","Ifad atta","atta"),
 ("groceries","cue","Noorjahan chal","chal"),("groceries","cue","Diamond lobon","lobon"),
 ("groceries","cue","Milkman dudh","dudh"),("groceries","cue","Golden Harvest paratha","paratha"),
 ("groceries","bare","Kazi Farms",""),("groceries","bare","Ifad",""),
 ("groceries","bare","Noorjahan",""),("groceries","bare","Milkman",""),
 ("groceries","bare","Golden Harvest",""),("groceries","bare","Sena Kalyan",""),
 ("soft_drink","cue","Uro cola","cola"),("soft_drink","cue","Shezan juice","juice"),
 ("soft_drink","cue","Frooto mango juice","juice"),("soft_drink","cue","Red Bull energy drink","energy drink"),
 ("soft_drink","cue","Burn energy drink","energy drink"),("soft_drink","cue","Kinley mineral water","mineral water"),
 ("soft_drink","bare","Uro",""),("soft_drink","bare","Shezan",""),
 ("soft_drink","bare","Frooto",""),("soft_drink","bare","Red Bull",""),
 ("soft_drink","bare","Burn",""),("soft_drink","bare","Kinley",""),
 ("dining","cue","Burger Lab burger","burger"),("dining","cue","PizzaBurg pizza","pizza"),
 ("dining","cue","All Time bun","bun"),("dining","cue","Fu-Wang biscuit","biscuit"),
 ("dining","cue","Bisk Club biscuit","biscuit"),("dining","cue","Haji biryani","biryani"),
 ("dining","bare","All Time",""),("dining","bare","Fu-Wang",""),
 ("dining","bare","Dekko",""),("dining","bare","Bisk Club",""),
 ("dining","bare","Nanna",""),("dining","bare","Burger Lab",""),
 ("health","cue","Maxpro medicine","medicine"),("health","cue","Losectil oshudh","oshudh"),
 ("health","cue","Sergel tablet","tablet"),("health","cue","Monas oshudh","oshudh"),
 ("health","cue","Zimax medicine","medicine"),("health","cue","Esonix tablet","tablet"),
 ("health","bare","Maxpro",""),("health","bare","Losectil",""),
 ("health","bare","Sergel",""),("health","bare","Monas",""),
 ("health","bare","Zimax",""),("health","bare","Esonix",""),
 ("transport","cue","Shohoz bus ticket","bus ticket"),("transport","cue","Jatri bus fare","bus fare"),
 ("transport","cue","Tungipara Express bus ticket","bus ticket"),
 ("transport","cue","Saintmartin Paribahan ticket","paribahan"),
 ("transport","cue","Sakura Paribahan ticket","paribahan"),
 ("transport","cue","Desh Travels bus ticket","bus ticket"),
 ("transport","bare","Shohoz",""),("transport","bare","Jatri",""),
 ("transport","bare","Tungipara Express",""),("transport","bare","Desh Travels",""),
 ("transport","bare","Unique",""),("transport","bare","Relax",""),
 ("bills","cue","Link3 internet bill","internet bill"),("bills","cue","Dot Internet wifi bill","wifi bill"),
 ("bills","cue","SamOnline internet bill","internet bill"),("bills","cue","Akash DTH bill","bill"),
 ("bills","cue","Mazeda internet bill","internet bill"),("bills","cue","KS Network wifi bill","wifi bill"),
 ("bills","bare","Link3",""),("bills","bare","SamOnline",""),
 ("bills","bare","Akash DTH",""),("bills","bare","Mazeda",""),
 ("bills","bare","KS Network",""),("bills","bare","Triangle",""),
 ("shopping","cue","Richman shirt","shirt"),("shopping","cue","Lubnan panjabi","panjabi"),
 ("shopping","cue","Texmart dress","dress"),("shopping","cue","Anjans shirt","shirt"),
 ("shopping","cue","Dorjibari panjabi","panjabi"),("shopping","cue","Vibrant shoes","shoes"),
 ("shopping","bare","Richman",""),("shopping","bare","Lubnan",""),
 ("shopping","bare","Texmart",""),("shopping","bare","Anjans",""),
 ("shopping","bare","Dorjibari",""),("shopping","bare","Vibrant",""),
 ("education","cue","Udvash coaching fee","fee"),("education","cue","Retina coaching fee","fee"),
 ("education","cue","Pathshala course fee","course fee"),
 ("entertainment","cue","Chorki subscription","subscription"),
 ("entertainment","cue","Binge subscription","subscription"),
 ("entertainment","cue","Bioscope subscription","subscription"),
 ("education","bare","Udvash",""),("education","bare","Retina",""),
 ("education","bare","Pathshala",""),("entertainment","bare","Chorki",""),
 ("entertainment","bare","Binge",""),("entertainment","bare","Bioscope",""),
]

def unseen_tests():
    rows = []
    for i, (cat, slice_, item, cue) in enumerate(UNSEEN):
        amt = AMT[cat] + (i % 5) * 10
        rows.append(row(TEMPLATES[i % 4].format(v=item, amt=amt), cat,
                        f"unseen_{slice_}", item, cue))
    return rows

def variant_tests(entries):
    """Perturb seen variants: case/hyphen/spacing (normalisation should absorb)
    and Banglish vowel-drop (matcher expected to miss; model fallback measured)."""
    rows = []
    for e in entries:
        if e["category_proposed"] == "ambiguous": continue
        for v in e["variants"]:
            amt = AMT[e["category_proposed"]]
            if " " in v and re.fullmatch(r"[A-Za-z ]+", v):
                rows.append(row(f"{v.replace(' ','')} {amt} taka", e["category_proposed"], "variant_nospace", e["canonical"]))
                rows.append(row(f"{v.replace(' ','-').upper()} {amt} taka", e["category_proposed"], "variant_hyphen_upper", e["canonical"]))
                break
        for v in e["variants"]:
            if re.fullmatch(r"[a-z]{5,}", v) and re.search(r"[aeiou]", v[1:-1]):
                dropped = re.sub(r"(?<=[a-z])[aeiou](?=[a-z]{2,})", "", v, count=1)
                if dropped != v:
                    rows.append(row(f"{dropped} {AMT[e['category_proposed']]} taka",
                                    e["category_proposed"], "variant_voweldrop", e["canonical"]))
                break
    return rows

def check_disjoint(entries, unseen):
    lex_vars = {normalize(v) for e in entries for v in e["variants"]}
    train_items = {normalize(it) for cat in P.LEX.values() for items in cat.values() for it in items}
    problems = []
    for r in unseen:
        brand = normalize(r["item"].replace(r["cue"], "")).strip() if r["cue"] else normalize(r["item"])
        # brand tokens must not be a lexicon variant or train item (cue excluded)
        if brand and (brand in lex_vars or brand in train_items):
            problems.append({"item": r["item"], "brand": brand, "why": "brand in lexicon/train"})
        for tok in brand.split():
            if len(tok) >= 4 and (tok in lex_vars or tok in train_items):
                problems.append({"item": r["item"], "brand_token": tok,
                                 "why": "brand-internal generic cue word (full brand still held out)"})
    return {"lexicon_variants": len(lex_vars), "train_items": len(train_items),
            "unseen_brand_token_exceptions": problems,
            "lexicon_variants_also_in_train": len(lex_vars & train_items)}

class V2Model:
    def __init__(self):
        d = np.load(os.path.join(ROOT, "personal_model_v2_int8.npz"))
        self.dim = int(d["dim"]); self.intents = list(d["intents"]); self.cats = list(d["categories"])
        self.Wi = d["intent_Q"].astype(np.float32) * d["intent_scale"]; self.bi = d["intent_b"]
        self.Wc = d["cat_Q"].astype(np.float32) * d["cat_scale"]; self.bc = d["cat_b"]
        compat = np.full((len(self.intents), len(self.cats)), -1e9, np.float32)
        for ci, c in enumerate(self.cats):
            ii = 0 if c in P.EXP_CATS else 1 if c in P.INC_CATS else 2 if c == "transfer" else 3
            compat[ii, ci] = 0
        self.compat = compat
    def predict(self, text):
        ids, vals = P.features(text, self.dim)
        def logp(W, b):
            sc = W[:, ids] @ vals + b; sc = sc - sc.max()
            return sc - np.log(np.exp(sc).sum())
        joint = logp(self.Wi, self.bi)[:, None] + logp(self.Wc, self.bc)[None, :] + self.compat
        flat = joint.ravel(); mx = flat.max()
        pr = np.exp(flat - mx); pr /= pr.sum()
        k = int(np.argmax(flat))
        return self.intents[k // len(self.cats)], self.cats[k % len(self.cats)], float(pr[k])

def evaluate(rows, lex, model):
    out = []
    for r in rows:
        pi, pc, conf = model.predict(r["text"])
        m = lex.match(r["text"])
        amb = bool(m and m["entry"]["category_proposed"] == "ambiguous")
        hit = bool(m and not amb)
        hyb_cur, src = hybrid_category(m, pc, "current")
        hyb_new, _ = hybrid_category(m, pc, "new")
        out.append({**r, "pred_intent": pi, "pred_category_model": pc, "conf": round(conf, 4),
                    "lexicon_hit": hit, "lexicon_ambiguous": amb,
                    "matched_variant": m["matched_variant"] if m else None,
                    "matched_canonical": m["entry"]["canonical"] if m else None,
                    "match_how": m["how"] if m else None,
                    "hybrid_current": hyb_cur, "hybrid_new": hyb_new, "hybrid_source": src,
                    # lexicon expense-category hit implies expense intent unless
                    # explicit income/transfer/query cue (none in these tests)
                    "hybrid_intent": "expense" if hit else pi})
    return out

def metrics(rows):
    if not rows: return {"n": 0}
    n = len(rows)
    def acc(key, truth): return round(sum(r[key] == r[truth] for r in rows) / n, 4)
    conf = np.array([r["conf"] for r in rows])
    correct_cur = np.array([r["pred_category_model"] == r["category_current"] for r in rows])
    hi = conf >= 0.5
    return {"n": n,
            "model_intent_acc": round(sum(r["pred_intent"] == r["intent"] for r in rows) / n, 4),
            "model_cat_acc_current_schema": acc("pred_category_model", "category_current"),
            "model_cat_acc_proposed_schema": acc("pred_category_model", "category_proposed"),
            "lexicon_hit_rate": round(sum(r["lexicon_hit"] for r in rows) / n, 4),
            "lexicon_ambiguous_rate": round(sum(r["lexicon_ambiguous"] for r in rows) / n, 4),
            "hybrid_cat_acc_current_schema": acc("hybrid_current", "category_current"),
            "hybrid_cat_acc_new_schema": acc("hybrid_new", "category_proposed"),
            "model_combined_current": round(sum(r["pred_intent"]==r["intent"] and r["pred_category_model"]==r["category_current"] for r in rows)/n,4),
            "hybrid_combined_current": round(sum(r["hybrid_intent"]==r["intent"] and r["hybrid_current"]==r["category_current"] for r in rows)/n,4),
            "mean_model_conf": round(float(conf.mean()), 4),
            "model_conf_ge_0.5_coverage": round(float(hi.mean()), 4),
            "model_precision_at_conf_ge_0.5_current": round(float(correct_cur[hi].mean()), 4) if hi.sum() else None}

def main():
    entries = build_lexicon()
    lex = Lexicon(entries); model = V2Model()
    seen = seen_tests(entries); unseen = unseen_tests(); variant = variant_tests(entries)
    disjoint = check_disjoint(entries, unseen)
    sets = {"seen": evaluate(seen, lex, model), "unseen": evaluate(unseen, lex, model),
            "variant": evaluate(variant, lex, model)}
    for name, rows in [("seen_lexicon_test", seen), ("unseen_brand_test", unseen),
                       ("variant_robustness_test", variant)]:
        with open(os.path.join(HERE, f"{name}.jsonl"), "w", encoding="utf-8") as f:
            for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")

    results = {"disjoint_check": disjoint, "slices": {}, "per_category_unseen": {},
               "failures": {}}
    for name, rows in sets.items():
        results["slices"][name + "_all"] = metrics(rows)
        for slice_ in sorted({r["slice"] for r in rows}):
            results["slices"][slice_] = metrics([r for r in rows if r["slice"] == slice_])
    for cat in sorted({r["category_proposed"] for r in sets["unseen"]}):
        for slice_ in ("unseen_cue", "unseen_bare"):
            sub = [r for r in sets["unseen"] if r["category_proposed"] == cat and r["slice"] == slice_]
            if sub: results["per_category_unseen"][f"{cat}/{slice_}"] = metrics(sub)
    # soft-drink schema comparison on dining+soft subset, seen+unseen (no ambiguous)
    subset = [r for r in sets["seen"] + sets["unseen"]
              if r["category_proposed"] in ("dining", "soft_drink")]
    soft = [r for r in subset if r["category_proposed"] == "soft_drink"]
    dining = [r for r in subset if r["category_proposed"] == "dining"]
    def frac(rows, fn): return round(sum(fn(r) for r in rows) / len(rows), 4) if rows else None
    results["soft_drink_schema"] = {
        "subset_n": len(subset), "soft_n": len(soft), "dining_n": len(dining),
        "A_current_dining_model_only": frac(subset, lambda r: r["pred_category_model"] == r["category_current"]),
        "A_current_dining_hybrid": frac(subset, lambda r: r["hybrid_current"] == r["category_current"]),
        "B_new_category_model_only": frac(subset, lambda r: r["pred_category_model"] == r["category_proposed"]),
        "B_new_category_hybrid": frac(subset, lambda r: r["hybrid_new"] == r["category_proposed"]),
        "B_soft_recall_hybrid": frac(soft, lambda r: r["hybrid_new"] == "soft_drink"),
        "B_soft_recall_seen": frac([r for r in soft if r["slice"] == "seen"], lambda r: r["hybrid_new"] == "soft_drink"),
        "B_soft_recall_unseen_cue": frac([r for r in soft if r["slice"] == "unseen_cue"], lambda r: r["hybrid_new"] == "soft_drink"),
        "B_soft_recall_unseen_bare": frac([r for r in soft if r["slice"] == "unseen_bare"], lambda r: r["hybrid_new"] == "soft_drink"),
        "C_subcategory_top_level_hybrid": frac(subset, lambda r: r["hybrid_current"] == r["category_current"]),
        "C_subcategory_soft_coverage": frac(soft, lambda r: r["lexicon_hit"] and r["hybrid_new"] == "soft_drink"),
        "C_subcategory_soft_precision_when_tagged": None,
        "cost_new_category_row_bytes_int8": model.dim + 8,
        "personal_model_v2_bytes_reported": 2236584}
    tagged = [r for r in subset if r["hybrid_new"] == "soft_drink"]
    results["soft_drink_schema"]["C_subcategory_soft_precision_when_tagged"] = \
        frac(tagged, lambda r: r["category_proposed"] == "soft_drink")
    # failures: hybrid wrong under current schema, capped examples per slice
    for name, rows in sets.items():
        bad = [r for r in rows if r["hybrid_current"] != r["category_current"]
               and r["category_proposed"] != "ambiguous"]
        results["failures"][name] = {"count": len(bad), "examples": [
            {k: r[k] for k in ("text", "slice", "category_proposed", "pred_category_model",
                               "conf", "matched_canonical", "hybrid_current")} for r in bad[:15]]}
    raw = open(os.path.join(HERE, "lexicon.json"), "rb").read()
    results["lexicon_size"] = {"entries": len(entries),
        "variants": sum(len(e["variants"]) for e in entries),
        "by_category": dict(Counter(e["category_proposed"] for e in entries)),
        "json_bytes": len(raw), "gzip_bytes": len(gzip.compress(raw)),
        "avg_entry_json_bytes": round(len(raw) / len(entries), 1)}
    # fuzzy fallback experiment: edit-distance<=1, single-token variants len>=5,
    # unique category only. Vowel-drop rows are single deletions by construction.
    def lev1(a, b):
        if abs(len(a)-len(b)) > 1: return False
        if a == b: return True
        if len(a) == len(b):
            return sum(x != y for x, y in zip(a, b)) <= 1
        if len(a) > len(b): a, b = b, a
        i = j = diff = 0
        while i < len(a) and j < len(b):
            if a[i] == b[j]: i += 1; j += 1
            else: diff += 1; j += 1
            if diff > 1: return False
        return True
    single = [(normalize(v), e) for e in entries if e["category_proposed"] != "ambiguous"
              for v in e["variants"] if " " not in normalize(v) and len(normalize(v)) >= 5]
    def fuzzy(rows):
        hit = correct = 0
        for r in rows:
            cats = {e["category_current"] for t in normalize(r["text"]).split()
                    if t.isalpha() and len(t) >= 4 for v, e in single if lev1(t, v)}
            if len(cats) == 1:
                hit += 1; correct += list(cats)[0] == r["category_current"]
        return {"n": len(rows), "unique_hit": hit, "correct": correct}
    results["fuzzy_ed1_experiment"] = {
        "variant_voweldrop": fuzzy([r for r in sets["variant"] if r["slice"] == "variant_voweldrop"]),
        "unseen_bare_false_hit_check": fuzzy([r for r in sets["unseen"] if r["slice"] == "unseen_bare"])}
    # personal-learning size estimate: compact per-entry record, measured
    sample = {"k": "maxpro", "c": "health", "s": "", "n": 3, "src": "user", "v": 1}
    per = len(json.dumps(sample, separators=(",", ":")).encode())
    results["personal_learning_size"] = {
        "sample_record": sample, "bytes_per_entry_compact_json": per,
        "entries_100_bytes": per*100, "entries_500_bytes": per*500,
        "entries_1000_bytes": per*1000,
        "note": "key length varies; Bangla keys ~3 bytes/char UTF-8. Excludes DB overhead."}
    with open(os.path.join(HERE, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=1)
    print(json.dumps(results["slices"], indent=1))
    print(json.dumps(results["soft_drink_schema"], indent=1))
    print(json.dumps(disjoint, indent=1, ensure_ascii=False))
    print(json.dumps(results["lexicon_size"], indent=1))

if __name__ == "__main__":
    main()
