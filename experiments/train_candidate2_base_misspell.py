#!/usr/bin/env python3
"""Candidate personal head: v5 recipe + BASE-teacher rows + misspelling rows
+ misspell-map substitution copies. Candidate only; shipped weights untouched.
Eval vs shipped v5 (same P.features path): dev main, noisy bl/bn, unseen_item
dev slice, unseen_brand, variant_robustness, held-out double-edit probe.
Hybrid = selective lexicon override conf<0.85 with expanded misspellings lexicon.
"""
import gzip, json, os, random, re, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, 'experiments'))
sys.path.insert(0, os.path.join(ROOT, 'spelling'))
import numpy as np
from experiments import train as P, train_v2 as V, train_v3 as V3, train_v4 as V4, train_v5 as V5
from spelling.augment import augment_rows
from noise import apply_noise
from lexicon.matcher import Lexicon, normalize

DIM = 106496; ALPHA = 0.8
TMPL = ["{v} {amt} taka", "{v} babod {amt} taka gelo", "spent {amt} on {v}",
        "{v} kinlam {amt} taka", "{v} {amt}", "ajke {v} {amt} taka khoroch",
        "{v} er jonno {amt} taka dilam", "{amt} taka {v}"]
BN_TMPL = ["{v} {amt} টাকা", "{v} কিনলাম {amt} টাকা", "আজকে {v} {amt} টাকা খরচ", "{v} {amt}"]

def lang_of(v):
    return 'bn' if re.search(r'[\u0980-\u09ff]', v) else 'bl'

def entry_rows(entries, per_variant=2, cap_variants=None, seed=99, tag=''):
    rng = random.Random(seed); rows = []
    for e in entries:
        cat = e['category_current']
        if cat not in P.CATS: continue
        intent = 'income' if cat in P.INC_CATS else 'expense'
        vs = list(e['variants'])
        if cap_variants and len(vs) > cap_variants:
            vs = rng.sample(vs, cap_variants)
        for v in vs:
            lang = lang_of(v)
            tmpls = BN_TMPL if lang == 'bn' else TMPL
            for t in rng.sample(tmpls, min(per_variant, len(tmpls))):
                rows.append({"text": t.format(v=v, amt=rng.choice([40,60,100,250,500,800])),
                             "lang": lang, "intent": intent, "category": cat, "src": tag})
    rng.shuffle(rows); return rows

def map_aug_rows(rows, cmap, seed=123, p=0.15):
    """Inverse misspell_map: canonical token -> misspelled variant copy."""
    inv = {}
    for var, can in cmap.items(): inv.setdefault(can, []).append(var)
    rng = random.Random(seed); out = []
    for r in rows:
        if rng.random() > p: continue
        toks = r['text'].split(); changed = False
        for i, t in enumerate(toks):
            key = normalize(t)
            if key in inv and rng.random() < 0.7:
                toks[i] = rng.choice(inv[key]); changed = True
        if changed: out.append({**r, "text": ' '.join(toks), "src": "misspell_map"})
    return out

def compat():
    c = np.full((len(P.INTENTS), len(P.CATS)), -1e9, np.float32)
    for ci, cat in enumerate(P.CATS):
        c[0 if cat in P.EXP_CATS else 1 if cat in P.INC_CATS else 2 if cat == 'transfer' else 3, ci] = 0
    return c

def shipped_models():
    d = np.load(os.path.join(ROOT, 'personal_model_v5_int8.npz'))
    return {"intent": (d['intent_Q'].astype(np.float32)*d['intent_scale'], d['intent_b'], d['intent_Q'], d['intent_scale']),
            "category": (d['cat_Q'].astype(np.float32)*d['cat_scale'], d['cat_b'], d['cat_Q'], d['cat_scale'])}

def eval_all(models, sets, lex):
    out = {}
    for name, rows in sets.items():
        rows = [r for r in rows if r['category'] in P.CATS and r['intent'] in P.INTENTS]
        res, pi, pc, conf, correct = V4.evaluate(models, rows, P.INTENTS, P.CATS, DIM, compat(), alpha=ALPHA, temp=0.35)
        # hybrid selective override
        hyb = 0; overrides = fix = brk = 0
        for i, r in enumerate(rows):
            hc = P.CATS[pc[i]]
            m = lex.match(r['text']) if lex else None
            if m and m['entry']['category_current'] != 'ambiguous' and conf[i] < 0.85:
                if m['entry']['category_current'] != hc:
                    overrides += 1
                    if m['entry']['category_current'] == r['category'] and hc != r['category']: fix += 1
                    if m['entry']['category_current'] != r['category'] and hc == r['category']: brk += 1
                hc = m['entry']['category_current']
            hyb += (P.INTENTS[pi[i]] == r['intent'] and hc == r['category'])
        out[name] = {"n": len(rows), "model_acc": round(res['combined_acc'], 4),
                     "intent_acc": round(res['intent_acc'], 4), "category_acc": round(res['category_acc'], 4),
                     "hybrid_acc": round(hyb/len(rows), 4), "overrides": overrides, "fix": fix, "break": brk,
                     "per_lang": {k: round(v['combined'], 4) for k, v in res['per_lang'].items()}}
        print(name, out[name], flush=True)
    return out

def main():
    # --- v5 personal recipe (identical seeds) ---
    ptr = P.gen(4600, V3.merge_extra(P.TRAIN_T, V.EXTRA_P, V3.EXTRA3_P), 42)
    ptr = V.augment(ptr, 7) + V3.hard_case_train_rows(1200) + V4.compositional_personal(38000) \
        + V4.lexicon_rows() + V4.hard_rows_capped()
    base_n = len(ptr)
    # --- new augmentation ---
    base_entries = json.load(open(os.path.join(ROOT,'lexicon/base_teacher_lexicon.json'), encoding='utf-8'))['entries']
    mis_entries = json.load(open(os.path.join(ROOT,'lexicon/misspellings.json'), encoding='utf-8'))['entries']
    cmap = json.load(open(os.path.join(ROOT,'spelling/misspell_map.json'), encoding='utf-8'))['map']
    base_rows = entry_rows(base_entries, per_variant=2, seed=101, tag='base_teacher')
    # misspellings: cap 24 variants/entry, 1 template each (coverage w/o swamping)
    mis_rows = entry_rows(mis_entries, per_variant=1, cap_variants=12, seed=102, tag='misspell')
    map_rows = map_aug_rows(ptr, cmap)
    ptr = ptr + base_rows + mis_rows + map_rows
    ptr = augment_rows(ptr, mode="personal", seed=21)
    ptr += [r for r in ptr if r["lang"] == "bn"]
    random.Random(5).shuffle(ptr)
    print(f"rows base_recipe={base_n} base_teacher={len(base_rows)} misspell={len(mis_rows)} "
          f"map_aug={len(map_rows)} total_after_augment_upweight={len(ptr)}", flush=True)

    models = V5.train_heads_cached(ptr, P.INTENTS, P.CATS, DIM)

    # --- eval sets ---
    dev = [json.loads(l) for l in gzip.open(os.path.join(ROOT,'exp_devset/dev.jsonl.gz'),'rt',encoding='utf-8')]
    personal = [r for r in dev if r['mode']=='personal' and r.get('slice')=='main']
    unseen_item = [r for r in dev if r['mode']=='personal' and r.get('slice')=='unseen_item']
    sets = {"dev_main": personal, "dev_unseen_item": unseen_item}
    noisy_src = [r for r in personal if r['lang'] in ('bl','bn')]
    for lvl in ('light','medium','heavy'):
        sets[f"noisy_{lvl}"] = [{**r, 'text': apply_noise(r['text'], r['lang'], lvl, mode='misspell-eval', index=i)}
                                for i, r in enumerate(noisy_src)]
    for name, fn in [("unseen_brand","lexicon/unseen_brand_test.jsonl"),
                     ("variant_robustness","lexicon/variant_robustness_test.jsonl"),
                     ("seen_lexicon","lexicon/seen_lexicon_test.jsonl")]:
        sets[name] = [{'text': r['text'], 'intent': r['intent'], 'category': r['category_current'],
                       'lang': lang_of(r['text'])}
                      for r in map(json.loads, open(os.path.join(ROOT,fn), encoding='utf-8'))]
    # held-out double-edit probe (transforms excluded from expansion; note:
    # swap/deletion WERE in latin_variants, so this is near-held-out, disclosed)
    from misspell_expand import heldout_variants
    existing = json.load(open(os.path.join(ROOT,'lexicon/lexicon.json'),encoding='utf-8'))['entries']
    seen = {normalize(v) for e in mis_entries for v in e['variants']}
    held = []
    for e in existing + base_entries:
        if not e['category_current']: continue
        for v in e['variants']:
            nv = normalize(v)
            if ' ' in nv or len(nv) < 5 or lang_of(nv) == 'bn': continue
            for hv in sorted(heldout_variants(nv))[:2]:
                if hv not in seen:
                    held.append({'text': f"{hv} 500 taka", 'intent':'expense',
                                 'category': e['category_current'], 'lang':'bl'})
    sets["heldout_double_edit"] = held
    test = P.gen(600, P.TEST_T, 777); sets["synthetic_test"] = test

    lex = Lexicon(mis_entries)
    print("== shipped v5 ==", flush=True); ship = eval_all(shipped_models(), sets, lex)
    print("== candidate ==", flush=True); cand = eval_all(models, sets, lex)

    size = sum(models[t][2].nbytes + models[t][3].nbytes + models[t][1].nbytes for t in models)
    out_path = os.path.join(ROOT, 'experiments/outputs/personal_candidate2_base_misspell_int8.npz')
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    np.savez_compressed(out_path,
        intent_Q=models["intent"][2], intent_scale=models["intent"][3], intent_b=models["intent"][1],
        cat_Q=models["category"][2], cat_scale=models["category"][3], cat_b=models["category"][1],
        intents=np.array(P.INTENTS), categories=np.array(P.CATS), dim=np.array(DIM), alpha=np.array(ALPHA))
    res = {"candidate_only": True, "shipped_untouched": "personal_model_v5_int8.npz",
           "rows": {"base_recipe": base_n, "base_teacher": len(base_rows), "misspell": len(mis_rows),
                    "map_aug": len(map_rows), "total": len(ptr)},
           "bytes_raw_int8": int(size), "alpha": ALPHA,
           "shipped_v5": ship, "candidate": cand,
           "delta_model": {k: round(cand[k]['model_acc']-ship[k]['model_acc'],4) for k in sets},
           "delta_hybrid": {k: round(cand[k]['hybrid_acc']-ship[k]['hybrid_acc'],4) for k in sets}}
    with open(os.path.join(ROOT,'docs/TRAIN-CANDIDATE2-BASE-MISSPELL.md'),'w',encoding='utf-8') as f:
        f.write("# Candidate train: BASE teacher + misspellings augmentation\n\n"
                "Personal head only, candidate in `experiments/outputs/personal_candidate2_base_misspell_int8.npz`; "
                "shipped v5/store untouched, no release. v5 recipe/seeds + BASE-teacher rows + sampled "
                "misspelling-variant rows (cap 24/entry) + misspell-map substitution copies, then standard "
                "spelling augment + Bangla upweight. Hybrid = selective override conf<0.85, expanded "
                "misspellings lexicon, both models. Held-out probe: double-edit transforms (near-held-out; "
                "single swap/deletion were in expansion transforms, disclosed).\n\n```json\n"
                + json.dumps(res, ensure_ascii=False, indent=1) + "\n```\n")
    print(json.dumps({"delta_model": res["delta_model"], "delta_hybrid": res["delta_hybrid"],
                      "bytes": size}, indent=1))

if __name__ == '__main__': main()
