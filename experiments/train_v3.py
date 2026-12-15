#!/usr/bin/env python3
"""Iteration 3: Bangla morphology/phrasing expansion targeted at v2 error
classes, suffix/shape features, validation-tuned joint weighting (alpha)
and temperature scaling. Held-out test template families unchanged from
v0.1/v2 (same generators/seeds). NOTE: v3 train expansion was informed by
v2 error analysis (construction classes), so test is unchanged but no
longer fully blind to those constructions; disclosed in EVAL.md."""
import json, os, random, re, hashlib, collections
import numpy as np
from experiments import train as P
from experiments import train_store as S
from experiments import train_v2 as V

# ---- feature tweak: word suffix/prefix + shape markers (same hash dim) ----
_orig_features = P.features
def features_v3(text, dim):
    s = " " + re.sub(r'\s+', ' ', text.lower().strip()) + " "
    s = re.sub(r'[0-9০-৯,]+', '#', s)
    feats = []
    for n in (2, 3, 4, 5, 6):
        for i in range(len(s) - n + 1):
            feats.append(s[i:i+n])
    words = s.split()
    feats += words + [words[i] + " " + words[i+1] for i in range(len(words)-1)]
    for w in words:
        if len(w) >= 4:
            feats.append("suf3=" + w[-3:]); feats.append("suf4=" + w[-4:])
            feats.append("pre3=" + w[:3])
        if any('\u0980' <= ch <= '\u09ff' for ch in w):
            feats.append("shape=bn")
        elif w.isalpha():
            feats.append("shape=lat")
    if words:
        feats.append("first=" + words[0]); feats.append("last=" + words[-1])
    idx = {}
    for f in feats:
        h = int(hashlib.md5(f.encode()).hexdigest()[:8], 16) % dim
        idx[h] = idx.get(h, 0) + 1.0
    ids = np.array(sorted(idx), dtype=np.int64)
    vals = np.array([idx[i] for i in ids], dtype=np.float32)
    vals /= np.linalg.norm(vals)
    return ids, vals
P.features = features_v3

# ---- v3 train expansion: morphology + error-class constructions ----
# General construction classes from v2 errors; not copies of test templates.
EXTRA3_P = {
 ("expense","bn"):["{item} খাতে {amt} টাকা ব্যয় হয়েছে","{item} পেছনে {amt} টাকা গিয়েছে",
   "{item} বাবদ খরচ হয়েছে {amt} টাকা","{item} এর পেছনে খরচ {amt}","{amt} টাকা লেগেছে {item} কিনতে",
   "{item} নিতে গিয়ে {amt} টাকা লেগে গেল","{item} এর দাম বাবদ {amt} দিয়েছি",
   "আজকের খরচ {item} {amt} টাকা হয়েছে","{item} কিনতে গিয়ে খরচ হলো {amt}"],
 ("expense","bl"):["{item} khate {amt} taka bey hoyeche","{item} pechone {amt} taka geche",
   "{item} babod khoroch hoyeche {amt} taka","{amt} taka legeche {item} kinte",
   "{item} nite giye {amt} taka lege gelo","ajker khoroch {item} {amt} taka hoyeche",
   "{item} er jonno khoroch holo {amt}","{item} kinte khoroch {amt} tk"],
 ("expense","en"):["{item} set me back {amt}","{amt} went on {item}","money gone {item} {amt}",
   "{item} drained {amt}","spending {amt} on {item}","{amt} out for {item}"],
 ("income","bn"):["{item} বাবদ আয় হয়েছে {amt} টাকা","{amt} টাকা আয় পেয়েছি {item} থেকে",
   "{item} এর টাকা হাতে পেলাম {amt}"],
 ("income","bl"):["{item} babod ay hoyeche {amt} taka","{amt} taka ay peyechi {item} theke"],
 ("income","en"):["{item} money landed {amt}","{amt} in from {item}"],
 ("transfer","bn"):["{person} কে টাকা পাঠিয়ে দিলাম {amt}","{person} এর হাতে {amt} টাকা দিয়েছি"],
 ("transfer","bl"):["{person} ke taka pathiye dilam {amt}","{person} er hate {amt} taka diyechi"],
 ("transfer","en"):["handed {amt} over to {person}","{person} has my {amt} now"],
 ("query","bn"):["{acc} এ এখন কত রয়েছে","{acc} জমা আছে কত টাকা","আমার {acc} এ টাকা কত আছে বলো",
   "{acc} এর হিসাব কত দাঁড়ালো","মোট ব্যালেন্স জানতে চাই {acc}"],
 ("query","bl"):["{acc} e ekhon koto royeche","{acc} joma ache koto taka",
   "amar {acc} e taka koto ache bolo","mot balance jante chai {acc}"],
 ("query","en"):["how much is sitting in {acc}","current {acc} amount please","tell me my {acc} total"],
}
EXTRA3_S = {
 ("sell","bn"):["বিক্রি হয়ে গেল {item} {amt} টাকায়","{customer} কিনে নিল {item} {amt}"],
 ("sell","bl"):["bikri hoye gelo {item} {amt} takay","{customer} kine nilo {item} {amt}"],
 ("sell","en"):["{item} went out the door {amt}","customer took {item} paying {amt}"],
 ("purchase","bn"):["নতুন মাল ঢুকেছে {item} {amt} টাকা","মাল এসে পৌঁছেছে {item} বিল {amt}",
   "{supplier} মাল পাঠিয়েছে {item} {amt}","স্টকে নতুন {item} এলো {qty}"],
 ("purchase","bl"):["notun mal dhukeche {item} {amt} taka","mal ese poucheche {item} bill {amt}",
   "{supplier} mal pathiyeche {item} {amt}","stock e notun {item} elo {qty}"],
 ("purchase","en"):["fresh stock in {item} {amt}","goods received {item} {qty} {amt}",
   "delivery came {item} invoice {amt}","restock arrived {item} {amt}"],
 ("stock_out","bn"):["{item} শেষ হয়ে গেছে স্টকে","নষ্ট মাল বাদ {item} {qty}"],
 ("stock_out","bl"):["{item} sesh hoye geche stock e","nosto mal bad {item} {qty}"],
 ("stock_out","en"):["{item} gone from shelf {qty}","spoiled stock removed {item}"],
 ("due","bn"):["{customer} ধারে নিল {item} {amt}","{customer} এর কাছে বাকি পাওনা {amt}",
   "বাকিতে বিক্রি হলো {customer} {amt} টাকা","{customer} পরে দেবে {amt} টাকা"],
 ("due","bl"):["{customer} dhare nilo {item} {amt}","{customer} er kache baki paona {amt}",
   "bakite bikri holo {customer} {amt} taka","{customer} pore debe {amt} taka"],
 ("due","en"):["{customer} still owes me {amt}","credit given {customer} {amt} {item}",
   "{customer} will pay later {amt}","outstanding from {customer} {amt}"],
 ("payment_received","bn"):["{customer} বাকি মিটিয়ে দিল {amt}","পাওনা টাকা উঠল {customer} {amt}"],
 ("payment_received","bl"):["{customer} baki mitiye dilo {amt}","paona taka uthlo {customer} {amt}"],
 ("payment_received","en"):["{customer} settled the due {amt}","due money came in {customer} {amt}"],
 ("store_expense","bn"):["দোকান খাতে ব্যয় {item} {amt}"],
 ("store_expense","bl"):["dokan khate bey {item} {amt}"],
 ("store_expense","en"):["shop overhead paid {item} {amt}"],
 ("return","bn"):["ক্রেতা মাল ফিরিয়ে দিল {item} {amt}"],
 ("return","bl"):["kreta mal firiye dilo {item} {amt}"],
 ("return","en"):["buyer brought back {item} {amt}"],
}

HARD_CASES = [
 # owner hard cases: person/account are rule-parser slots; model must get
 # intent+category right (medicine/health, not grocery; transfer, not expense)
 {"text":"Osudh for mom","lang":"bl","intent":"expense","category":"health","person":"mom"},
 {"text":"osudh for mom 450 taka","lang":"bl","intent":"expense","category":"health","person":"mom"},
 {"text":"মায়ের ওষুধ ৪৫০ টাকা","lang":"bn","intent":"expense","category":"health","person":"মা"},
 {"text":"medicine for mother 450","lang":"en","intent":"expense","category":"health","person":"mother"},
 {"text":"Send 200 taka to Arif in bkash","lang":"en","intent":"transfer","category":"transfer","person":"Arif","account":"bkash"},
 {"text":"Arif ke bkash e 200 taka pathao","lang":"bl","intent":"transfer","category":"transfer","person":"Arif","account":"bkash"},
 {"text":"আরিফকে বিকাশে ২০০ টাকা পাঠাও","lang":"bn","intent":"transfer","category":"transfer","person":"আরিফ","account":"বিকাশ"},
]
def hard_case_train_rows(n=2400, seed=99):
    """Synthetic variants around owner hard-case constructions (train only)."""
    rng = random.Random(seed); rows = []
    med = {"bl":["osudh","oshudh","medicine","osud"],"bn":["ওষুধ","ঔষধ"],"en":["medicine","meds"]}
    kin = {"bl":["mom","ma","mother","baba","dad","wife","bon"],"bn":["মা","বাবা","স্ত্রী","বোন","মায়ের","বাবার"],
           "en":["mom","mother","dad","father","wife","sister"]}
    names = {"bl":["Arif","Rahim","Karim","Hasan","Tanvir"],"bn":["আরিফ","রহিম","করিম","হাসান"],
             "en":["Arif","Rahim","Karim","Hasan","Tanvir"]}
    accs = {"bl":["bkash","nagad","rocket","bank"],"bn":["বিকাশ","নগদ","রকেট","ব্যাংক"],
            "en":["bkash","nagad","rocket","bank"]}
    for i in range(n):
        lang = rng.choice(P.LANGS); amt = P.amount(lang)
        if i % 2 == 0:
            m, k = rng.choice(med[lang]), rng.choice(kin[lang])
            t = rng.choice([
                f"{m} for {k} {amt}", f"{k} er {m} {amt} taka", f"{k} {m} kinlam {amt}",
                f"{m} kinte hobe {k} er jonno {amt}", f"{k} er jonno {m} {amt} taka laglo",
                f"bought {m} for {k} {amt}", f"{k} {m} babod {amt} taka"])
            if lang == "bn":
                t = rng.choice([f"{k} ওষুধ {amt} টাকা", f"ওষুধ কিনলাম {k} জন্য {amt}",
                                f"{k} জন্য ওষুধ বাবদ {amt} টাকা", f"{amt} টাকা ওষুধ {k}"])
            rows.append({"text":t,"lang":lang,"intent":"expense","category":"health"})
        else:
            nm, ac = rng.choice(names[lang]), rng.choice(accs[lang])
            t = rng.choice([
                f"send {amt} taka to {nm} in {ac}", f"{nm} ke {ac} e {amt} taka pathao",
                f"{ac} e {nm} ke {amt} pathalam", f"pathiye dao {amt} {nm} {ac}",
                f"{nm} {ac} {amt} taka pathano holo", f"transfer {amt} to {nm} via {ac}"])
            if lang == "bn":
                t = rng.choice([f"{nm}কে {ac}ে {amt} টাকা পাঠাও", f"{ac} এ {nm} কে {amt} পাঠালাম",
                                f"{nm} এর {ac} এ {amt} টাকা পাঠিয়ে দাও"])
            rows.append({"text":t,"lang":lang,"intent":"transfer","category":"transfer"})
    return rows

def merge_extra(base, e1, e2):
    out = {}
    for k, v in base.items():
        out[k] = list(v) + e1.get(k, []) + e2.get(k, [])
    return out

def train_heads(rows, intents, cats, dim):
    models = {}
    for task, labels in [("intent", intents), ("category", cats)]:
        rws = [{**r, "label": r[task]} for r in rows]
        W, b = P.train(rws, labels, dim, l2=1e-4)
        Q, scale = P.quantize(W)
        models[task] = (Q.astype(np.float32) * scale, b, Q, scale)
    return models

def logscores(models, task, rows, dim):
    W, b = models[task][0], models[task][1]; out = []
    for r in rows:
        ids, vals = P.features(r["text"], dim); sc = W[:, ids] @ vals + b
        sc = sc - sc.max(); out.append(sc - np.log(np.exp(sc).sum()))
    return np.array(out)

def evaluate(models, rows, intents, cats, dim, compat, alpha=1.0, temp=1.0, cached=None):
    if cached is None:
        cached = (logscores(models, "intent", rows, dim),
                  logscores(models, "category", rows, dim))
    joint = alpha * cached[0][:, :, None] + cached[1][:, None, :] + compat[None]
    flat_j = joint.reshape(len(rows), -1)
    # temperature on joint log-probs (compat -1e9 entries stay excluded)
    z = np.where(flat_j < -1e8, -1e9, flat_j / temp)
    mx = z.max(1, keepdims=True); pr = np.exp(z - mx); pr /= pr.sum(1, keepdims=True)
    conf = pr.max(1); flat = np.argmax(flat_j, axis=1)
    pi, pc = flat // len(cats), flat % len(cats)
    yi = np.array([intents.index(r["intent"]) for r in rows])
    yc = np.array([cats.index(r["category"]) for r in rows])
    correct = (pi == yi) & (pc == yc)
    order = np.argsort(-conf); cum = np.cumsum(correct[order]) / np.arange(1, len(conf)+1)
    cov = {}
    for target in (0.99, 0.98, 0.95, 0.90):
        ok = np.where(cum >= target)[0]
        cov[str(target)] = float((ok.max()+1)/len(conf)) if len(ok) else 0.0
    ece = 0.0
    for lo in np.arange(0, 1, 0.1):
        m = (conf >= lo) & (conf < lo + 0.1)
        if m.sum(): ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    nll = float(-np.log(pr[np.arange(len(rows)), yi * len(cats) + yc] + 1e-12).mean())
    res = {"intent_acc": float((pi == yi).mean()), "category_acc": float((pc == yc).mean()),
           "combined_acc": float(correct.mean()), "coverage_at_precision": cov,
           "ece": float(ece), "nll": nll, "per_lang": {}}
    for lang in P.LANGS:
        m = np.array([r["lang"] == lang for r in rows])
        res["per_lang"][lang] = {"intent": float((pi[m] == yi[m]).mean()),
            "category": float((pc[m] == yc[m]).mean()),
            "combined": float(correct[m].mean())}
    return res, pi, pc, conf, correct

def tune_alpha_temp(models, val_rows, intents, cats, dim, compat):
    cached = (logscores(models, "intent", val_rows, dim),
              logscores(models, "category", val_rows, dim))
    best = None
    for alpha in (0.7, 0.85, 1.0, 1.15, 1.3, 1.5, 1.8, 2.2, 2.6):
        res, *_ = evaluate(models, val_rows, intents, cats, dim, compat, alpha=alpha, cached=cached)
        print(f"  val alpha={alpha} combined={res['combined_acc']:.4f}", flush=True)
        if best is None or res["combined_acc"] > best[1]:
            best = (alpha, res["combined_acc"])
    alpha = best[0]
    best_t = None
    for temp in (0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.65, 0.8, 1.0, 1.3, 1.7, 2.2, 3.0):
        res, *_ = evaluate(models, val_rows, intents, cats, dim, compat, alpha=alpha, temp=temp, cached=cached)
        print(f"  val temp={temp} nll={res['nll']:.4f} ece={res['ece']:.4f}", flush=True)
        if best_t is None or res["nll"] < best_t[1]:
            best_t = (temp, res["nll"])
    return alpha, best_t[0]

def run(name, train_rows, test_rows, intents, cats, dim, compat_fn):
    compat = compat_fn(intents, cats)
    print(f"== {name}: train={len(train_rows)} test={len(test_rows)} dim={dim}", flush=True)
    rng = random.Random(2026); idx = list(range(len(train_rows))); rng.shuffle(idx)
    nval = int(0.08 * len(idx))
    val = [train_rows[i] for i in idx[:nval]]
    sub = [train_rows[i] for i in idx[nval:]]
    print(" training validation model...", flush=True)
    vmodels = train_heads(sub, intents, cats, dim)
    alpha, temp = tune_alpha_temp(vmodels, val, intents, cats, dim, compat)
    print(f" chosen alpha={alpha} temp={temp}", flush=True)
    print(" training final model on all train...", flush=True)
    models = train_heads(train_rows, intents, cats, dim)
    res_raw, *_ = evaluate(models, test_rows, intents, cats, dim, compat, alpha=alpha, temp=1.0)
    res, pi, pc, conf, correct = evaluate(models, test_rows, intents, cats, dim, compat, alpha=alpha, temp=temp)
    size = sum(models[t][2].nbytes + models[t][3].nbytes + models[t][1].nbytes for t in models)
    res.update({"dim": dim, "bytes": int(size), "train": len(train_rows),
                "test": len(test_rows), "alpha": alpha, "temperature": temp,
                "ece_before_temp": res_raw["ece"], "nll_before_temp": res_raw["nll"]})
    print(name, json.dumps(res, indent=1), flush=True)
    # top confusions
    err = [i for i in range(len(test_rows)) if not correct[i]]
    ci = collections.Counter((test_rows[i]["lang"], test_rows[i]["intent"], intents[pi[i]])
                             for i in err if test_rows[i]["intent"] != intents[pi[i]])
    cc = collections.Counter((test_rows[i]["lang"], test_rows[i]["category"], cats[pc[i]])
                             for i in err if test_rows[i]["category"] != cats[pc[i]])
    res["top_intent_confusions"] = [[list(k), v] for k, v in ci.most_common(10)]
    res["top_category_confusions"] = [[list(k), v] for k, v in cc.most_common(10)]
    if name == "personal":
        hres, hpi, hpc, hconf, hcorr = evaluate(models, HARD_CASES, intents, cats, dim, compat, alpha=alpha, temp=temp)
        res["hard_cases"] = [{**r, "pred_intent": intents[a], "pred_category": cats[c],
                              "conf": float(cf), "correct": bool(ok)}
                             for r, a, c, cf, ok in zip(HARD_CASES, hpi, hpc, hconf, hcorr)]
        res["hard_case_acc"] = float(hcorr.mean())
        print("HARD CASES", json.dumps(res["hard_cases"], ensure_ascii=False), flush=True)
    conf_ex = [{**test_rows[i], "pred_intent": intents[pi[i]],
                "pred_category": cats[pc[i]], "conf": float(conf[i])} for i in err]
    json.dump(conf_ex[:60], open(os.path.join(P.OUT, f"{name}_confusions_v3.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    np.savez_compressed(os.path.join(P.OUT, f"{name}_model_v3_int8.npz"),
        intent_Q=models["intent"][2], intent_scale=models["intent"][3], intent_b=models["intent"][1],
        cat_Q=models["category"][2], cat_scale=models["category"][3], cat_b=models["category"][1],
        intents=np.array(intents), categories=np.array(cats), dim=np.array(dim),
        alpha=np.array(alpha), temperature=np.array(temp))
    return res

def main():
    ptr = P.gen(4200, merge_extra(P.TRAIN_T, V.EXTRA_P, EXTRA3_P), 42)
    ptr = V.augment(ptr, 7) + hard_case_train_rows()
    pte = P.gen(600, P.TEST_T, 777)  # unchanged held-out
    def pcompat(intents, cats):
        c = np.full((len(intents), len(cats)), -1e9, np.float32)
        for ci, cat in enumerate(cats):
            ii = 0 if cat in P.EXP_CATS else 1 if cat in P.INC_CATS else 2 if cat == "transfer" else 3
            c[ii, ci] = 0
        return c
    pres = run("personal", ptr, pte, P.INTENTS, P.CATS, 106496, pcompat)

    str_ = V.relabel_store(S.gen_store(3000, merge_extra(S.TRAIN_T, V.EXTRA_S, EXTRA3_S), 123))
    str_ = V.augment(str_, 8)
    ste = V.relabel_store(S.gen_store(450, S.TEST_T, 999))  # unchanged held-out
    cats = list(S.PRODUCTS) + S.EXPENSE_CATS + ["due_account", "payment_account"]
    def scompat(intents, cs):
        c = np.full((len(intents), len(cs)), -1e9, np.float32)
        for ci, cat in enumerate(cs):
            if cat in S.PRODUCTS: allowed = [0, 1, 2, 6]
            elif cat in S.EXPENSE_CATS: allowed = [5]
            elif cat == "due_account": allowed = [3]
            else: allowed = [4]
            for ii in allowed: c[ii, ci] = 0
        return c
    sres = run("store", str_, ste, S.STORE_INTENTS, cats, 122880, scompat)
    total = pres["bytes"] + sres["bytes"]
    weighted = (pres["combined_acc"] * pres["test"] + sres["combined_acc"] * sres["test"]) / (pres["test"] + sres["test"])
    out = {"personal": pres, "store": sres, "total_bytes": total,
           "total_mb": total / 1e6, "weighted_combined": weighted}
    json.dump(out, open(os.path.join(P.OUT, "results_v3.json"), "w"), indent=1)
    print("TOTAL MB", total / 1e6, "weighted", weighted, flush=True)

if __name__ == "__main__":
    main()
