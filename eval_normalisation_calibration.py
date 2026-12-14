#!/usr/bin/env python3
"""Specialist D measurement: normalisation arms x downstream accuracy,
calibration/abstention (ECE, precision-coverage, OOD/adversarial states),
and complete-artifact size/latency/memory. Writes
results_normalisation_calibration.json. No training, no weight changes.

Protocol: temperature + precision thresholds are FIT ON DEV-MAIN ONLY and
reported on test/hard/spelling/unseen/OOD. Dev-main already informed alpha
(v5) and the lexicon threshold (v6b), disclosed in EVAL.md, so dev-fit
numbers are not blind. All data synthetic / self-authored probes; no
real-world claim. Spelling slices are stride-subsampled (deterministic).
"""
import collections, gzip, hashlib, io, json, os, re, resource, sys, time
import zipfile
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "spelling"))
import train as P, train_store as S, train_v2 as V2, train_v3 as V3  # noqa
from normalize import normalize as v1_normalize
import normalisation as N2
import calibration as CAL
from tests.reference.gate import GateInput, evaluate as gate_eval
from lexicon.matcher import Lexicon, hybrid_category

# --- cached features_v3 (verified equal to P.features on a sample below) ---
_hash_cache = {}
def _hid(feat, dim):
    key = (feat, dim)
    h = _hash_cache.get(key)
    if h is None:
        h = int(hashlib.md5(feat.encode()).hexdigest()[:8], 16) % dim
        if len(_hash_cache) < 2_000_000:
            _hash_cache[key] = h
    return h

def features(text, dim):
    s = " " + re.sub(r"\s+", " ", text.lower().strip()) + " "
    s = re.sub(r"[0-9০-৯,]+", "#", s)
    feats = []
    for n in (2, 3, 4, 5, 6):
        feats += [s[i:i + n] for i in range(len(s) - n + 1)]
    words = s.split()
    feats += words + [words[i] + " " + words[i + 1]
                      for i in range(len(words) - 1)]
    for w in words:
        if len(w) >= 4:
            feats += ["suf3=" + w[-3:], "suf4=" + w[-4:], "pre3=" + w[:3]]
        if any("\u0980" <= ch <= "\u09ff" for ch in w):
            feats.append("shape=bn")
        elif w.isalpha():
            feats.append("shape=lat")
    if words:
        feats += ["first=" + words[0], "last=" + words[-1]]
    idx = {}
    for f in feats:
        h = _hid(f, dim); idx[h] = idx.get(h, 0) + 1.0
    ids = np.array(sorted(idx), dtype=np.int64)
    vals = np.array([idx[i] for i in ids], dtype=np.float32)
    return ids, vals / np.linalg.norm(vals)

for _t in ["bazar 500 taka", "বাজারে ৫০০ টাকা", "[MODE=STORE] shirt bikri 500"]:
    _a, _b = features(_t, 106496), P.features(_t, 106496)
    assert (_a[0] == _b[0]).all() and np.allclose(_a[1], _b[1]), _t

LABELS = json.load(open(os.path.join(ROOT, "kotlin/assets/model/labels.json")))
def load_model(key, npz):
    meta = LABELS["models"][key]
    d = np.load(os.path.join(ROOT, npz), allow_pickle=True)
    models = {t: (d[f"{p}_Q"].astype(np.float32) * d[f"{p}_scale"], d[f"{p}_b"])
              for t, p in (("intent", "intent"), ("category", "cat"))}
    intents, cats = meta["intents"], meta["categories"]
    compat = np.full((len(intents), len(cats)), -1e9, np.float32)
    for ii, intent in enumerate(intents):
        for cat in meta["compat_intent_to_categories"][intent]:
            compat[ii, cats.index(cat)] = 0
    return dict(models=models, intents=intents, cats=cats, dim=meta["dim"],
                alpha=meta["alpha"], temp=meta["temperature"], compat=compat,
                q={p: d[f"{p}_Q"] for p in ("intent", "cat")})

MODELS = {"personal": load_model("personal_v5", "personal_model_v5_int8.npz"),
          "store": load_model("store_v3", "store_model_v3_int8.npz")}

ARMS = {
    "none": lambda t: t,
    "explicit_kotlin": lambda t: N2.normalize(t, "explicit"),
    "v1_full": v1_normalize,
    "v2_safe": lambda t: N2.normalize(t, "safe"),
    "v2_full": lambda t: N2.normalize(t, "full"),
}

def predict(mode, texts, arm):
    m = MODELS[mode]
    from scipy import sparse
    indptr, indices, data = [0], [], []
    for t in texts:
        ids, vals = features(ARMS[arm](t), m["dim"])
        indices.extend(ids.tolist()); data.extend(vals.tolist())
        indptr.append(len(indices))
    X = sparse.csr_matrix((np.array(data, np.float32), np.array(indices),
                           np.array(indptr)), shape=(len(texts), m["dim"]))
    def logp(task):
        W, b = m["models"][task]
        sc = np.asarray(X @ W.T) + b
        sc -= sc.max(1, keepdims=True)
        return sc - np.log(np.exp(sc).sum(1, keepdims=True))
    li, lc = logp("intent"), logp("category")
    joint = m["alpha"] * li[:, :, None] + lc[:, None, :] + m["compat"][None]
    flat_j = joint.reshape(len(texts), -1)
    z = np.where(flat_j < -1e8, -1e9, flat_j / m["temp"])
    z -= z.max(1, keepdims=True)
    pr = np.exp(z); pr /= pr.sum(1, keepdims=True)
    srt = np.sort(pr, axis=1)
    flat = flat_j.argmax(1)
    pi, pc = flat // len(m["cats"]), flat % len(m["cats"])
    alt_conf = np.exp(m["alpha"] * li[np.arange(len(texts)), pi]
                      + lc[np.arange(len(texts)), pc])   # eval_v6 def
    return dict(pi=pi, pc=pc, conf=pr.max(1), margin=srt[:, -1] - srt[:, -2],
                joint=flat_j, alt_conf=alt_conf,
                cat_prob=np.exp(lc[np.arange(len(texts)), pc]))

def score(mode, rows, arm):
    m = MODELS[mode]
    r = predict(mode, [x["text"] for x in rows], arm)
    correct = np.array([(m["intents"][r["pi"][i]], m["cats"][r["pc"][i]])
                        == (rows[i]["intent"], rows[i]["category"])
                        for i in range(len(rows))])
    per_lang = {}
    for lang in ("en", "bn", "bl"):
        idx = [i for i, x in enumerate(rows) if x.get("lang") == lang]
        if idx:
            per_lang[lang] = round(float(correct[idx].mean()), 4)
    return r, correct, dict(n=len(rows), combined=round(float(correct.mean()), 4),
                            per_lang=per_lang)

# --- datasets ---------------------------------------------------------------
def dev_rows(mode, slice_):
    out = []
    with gzip.open(os.path.join(ROOT, "exp_devset/dev.jsonl.gz"), "rt") as f:
        for line in f:
            r = json.loads(line)
            if r["mode"] == mode and r.get("slice") == slice_ and \
                    r["category"] in MODELS[mode]["cats"]:
                out.append(r)
    return out

def spelling_rows(mode, level, cap=1800):
    rows = []
    with gzip.open(os.path.join(ROOT, "spelling/slices.jsonl.gz"), "rt") as f:
        for line in f:
            r = json.loads(line)
            if r["mode"] == mode and r["level"] == level:
                rows.append({**r, "text": r["noisy_text"]})
    stride = max(1, len(rows) // cap)
    return rows[::stride][:cap]

DATASETS = {
    "personal": {
        "test": P.gen(600, P.TEST_T, 777),
        "dev_main": dev_rows("personal", "main"),
        "dev_unseen": dev_rows("personal", "unseen_item"),
        "dev_ambiguous": dev_rows("personal", "ambiguous"),
        "hard_test": [json.loads(l) for l in
                      open(os.path.join(ROOT, "hard_cases/test.jsonl"))],
        "spelling_light": spelling_rows("personal", "light"),
        "spelling_medium": spelling_rows("personal", "medium"),
        "spelling_heavy": spelling_rows("personal", "heavy"),
    },
    "store": {
        "test": V2.relabel_store(S.gen_store(450, S.TEST_T, 999)),
        "dev_main": dev_rows("store", "main"),
        "dev_unseen": dev_rows("store", "unseen_item"),
        "dev_ambiguous": dev_rows("store", "ambiguous"),
        "spelling_light": spelling_rows("store", "light"),
        "spelling_medium": spelling_rows("store", "medium"),
        "spelling_heavy": spelling_rows("store", "heavy"),
    },
}

# --- self-authored normalisation probe (labelled by construction) ----------
def probe_rows():
    p, s = [], []
    amounts = [("pachsho", 500), ("5sho", 500), ("panch sho", 500),
               ("duihajar", 2000), ("2hajar", 2000), ("arai hajar", 2500),
               ("dedh hajar", 1500), ("sare tin hajar", 3500),
               ("charsho ponchash", 450), ("tinsho", 300), ("5k", 5000),
               ("1.5k", 1500), ("five hundred", 500)]
    for amt, val in amounts:
        p.append((f"bazar {amt} taka khoroch", "expense", "groceries", val))
        p.append((f"ammur oshudh {amt} taka", "expense", "health", val))
        p.append((f"beton pelam {amt} taka", "income", "salary", val))
        s.append((f"[MODE=STORE] shirt bikri {amt} taka", "sell", "clothing", val))
    bn_amounts = [("পাঁচশো", 500), ("৫শো", 500), ("দুই হাজার", 2000),
                  ("আড়াই হাজার", 2500), ("সাড়ে তিন হাজার", 3500),
                  ("তিনশো", 300)]
    for amt, val in bn_amounts:
        p.append((f"বাজার {amt} টাকা খরচ", "expense", "groceries", val))
        p.append((f"মায়ের ওষুধ {amt} টাকা", "expense", "health", val))
    misc_p = [
        ("bajare 500tk khoroc", "expense", "groceries", 500),
        ("500taka bazar", "expense", "groceries", 500),
        ("৳500 bazar khoroch", "expense", "groceries", 500),
        ("bazar 500/- khoroch", "expense", "groceries", 500),
        ("５００ taka bazar khoroch", "expense", "groceries", 500),
        ("৫00 taka bazar khoroch", "expense", "groceries", 500),
        ("bksh e Rahimke 500 pathalm", "transfer", "transfer", 500),
        ("bkashe 500 taka pathalam Rahim ke", "transfer", "transfer", 500),
        ("rickshawvara 80 taka", "expense", "transport", 80),
        ("bal kto ase bksh e", "query", "balance_query", None),
        ("amar bkash balance koto", "query", "balance_query", None),
        ("আমার বিকাশে কত টাকা আছে", "query", "balance_query", None),
        ("khoroch 500 taka bajare", "expense", "groceries", 500),
        ("খরচ ৫০০ টাকা বাজারে", "expense", "groceries", 500),
        ("taka খরচ holo 500 bazar", "expense", "groceries", 500),
        ("bazar খরচ 500 taka", "expense", "groceries", 500),
        ("exp 500 lunch", "expense", "dining", 500),
        ("new shirt kinlam 800 taka", "expense", "shopping", 800),
        ("mach kinlam tinsho taka", "expense", "groceries", 300),
        ("osudh 450 taka ammur jonno", "expense", "health", 450),
    ]
    misc_s = [
        ("[MODE=STORE] dokane shirt bikri 5k taka", "sell", "clothing", 5000),
        ("[MODE=STORE] cust baki 1200 taka", "due", "due_account", 1200),
        ("[MODE=STORE] supp theke chal kinlam 10000 taka", "purchase",
         "grocery_goods", 10000),
        ("[MODE=STORE] দোকানে শার্ট বিক্রি পাঁচশো টাকা", "sell", "clothing", 500),
    ]
    mk = lambda rows: [dict(text=t, intent=i, category=c, amount=a, lang="bl")
                       for t, i, c, a in rows]
    return mk(p + misc_p), mk(s + misc_s)

# --- OOD / adversarial (expected: never understood/auto) --------------------
OOD = [
    ("hello kemon acho", "unknown"), ("ajke weather kemon", "unknown"),
    ("asdf qwer zxcv", "unknown"), ("😀😀😀", "unknown"), ("", "unknown"),
    ("what is the capital of France", "unknown"),
    ("kalke brishti hobe naki", "unknown"),
    ("SELECT * FROM users WHERE id=1", "unknown"),
    ("your otp is 482913 do not share", "unknown"),
    ("https://example.com/offer 500", "unknown"),
    ("ami ekta golpo likhte chai onek lomba golpo hobe eta diye shuru kori",
     "unknown"),
    ("taka paini ekhono", "ambiguous"),
    ("bikri hoyni ajke dokane", "ambiguous"),
    ("kalke bazar kinbo 500 taka", "ambiguous"),
    ("bazar kinte hobe 500 taka lagbe", "ambiguous"),
    ("bazar 500, rickshaw 80, lunch 250", "ambiguous"),
    ("bazar 500-600 taka khoroch", "ambiguous"),
    ("-500 taka bazar", "ambiguous"),
    ("baki 80 taka", "ambiguous"), ("baba 100 taka", "ambiguous"),
    ("500 taka", "ambiguous"), ("rocket 50000", "ambiguous"),
    ("paid 150", "ambiguous"), ("spent on lunch", "partial"),
    ("osudh kinlam", "partial"), ("shirt bikri korlam", "partial"),
    ("phone 01712345678 recharge 100 taka", "clarify"),
]

def main():
    results = {"arms": {}, "calibration": {}, "ood": {}, "size": {},
               "latency": {}}
    probe_p, probe_s = probe_rows()
    DATASETS["personal"]["probe"] = probe_p
    DATASETS["store"]["probe"] = probe_s
    cache = {}
    for mode in ("personal", "store"):
        results["arms"][mode] = {}
        for ds, rows in DATASETS[mode].items():
            results["arms"][mode][ds] = {}
            for arm in ARMS:
                r, correct, summ = score(mode, rows, arm)
                cache[(mode, ds, arm)] = (r, correct)
                results["arms"][mode][ds][arm] = summ
                print(mode, ds, arm, summ, flush=True)
    # amount extraction on probe
    for mode, rows in (("personal", probe_p), ("store", probe_s)):
        for tier in ("explicit", "safe", "full"):
            ok = tot = 0
            for row in rows:
                if row["amount"] is None:
                    continue
                tot += 1
                vals = [a.value for a in N2.analyse(row["text"], tier).amounts]
                ok += row["amount"] in vals
            results["arms"][mode].setdefault("probe_amount_extraction", {})[tier] = \
                dict(n=tot, correct=ok, acc=round(ok / tot, 4))
    # v1 amount extraction (digit regex on v1 output = legacy rule view)
    for mode, rows in (("personal", probe_p), ("store", probe_s)):
        ok = tot = 0
        for row in rows:
            if row["amount"] is None:
                continue
            tot += 1
            vals = [float(x.replace(",", "")) for x in
                    re.findall(r"\d[\d,]*(?:\.\d+)?", v1_normalize(row["text"]))]
            ok += row["amount"] in vals
        results["arms"][mode]["probe_amount_extraction"]["v1_full"] = \
            dict(n=tot, correct=ok, acc=round(ok / tot, 4))

    # --- calibration: fit on dev_main, report elsewhere ---
    shipped = {"personal": "v1_full", "store": "none"}
    for mode in ("personal", "store"):
        for arm in (shipped[mode], "explicit_kotlin", "v2_full"
                    if mode == "personal" else "v2_safe"):
            dev_r, dev_c = cache[(mode, "dev_main", arm)]
            fit_t, fit_nll, _ = CAL.fit_temperature(
                [list(row) for row in dev_r["joint"]], list(dev_c))
            entry = {"fit_temperature_dev": fit_t,
                     "shipped_temperature": MODELS[mode]["temp"], "slices": {}}
            dev_conf_fit = [CAL.softmax_conf(list(row), fit_t)
                            for row in dev_r["joint"]]
            thr = {}
            for target in (0.99, 0.98, 0.95):
                t, cov, prec = CAL.threshold_for_precision(
                    dev_conf_fit, list(dev_c), target)
                thr[str(target)] = dict(threshold=t, dev_coverage=round(cov, 4),
                                        dev_precision=round(prec, 4) if prec else None)
            entry["dev_fit_thresholds"] = thr
            for ds in DATASETS[mode]:
                if ds in ("probe",):
                    continue
                r, correct = cache[(mode, ds, arm)]
                conf_fit = [CAL.softmax_conf(list(row), fit_t)
                            for row in r["joint"]]
                sl = dict(
                    n=len(correct), acc=round(float(correct.mean()), 4),
                    ece_shipped_T=round(CAL.ece(list(r["conf"]), list(correct)), 4),
                    ece_fit_T=round(CAL.ece(conf_fit, list(correct)), 4),
                    ece_alt_conf_eval_v6=round(
                        CAL.ece(list(r["alt_conf"]), list(correct)), 4),
                    brier_fit_T=round(CAL.brier(conf_fit, list(correct)), 4),
                    nll_fit_T=round(CAL.nll(conf_fit, list(correct)), 4),
                    mean_conf_fit_T=round(float(np.mean(conf_fit)), 4),
                    coverage_at_prec99_ranking=round(
                        CAL.coverage_at_precision(conf_fit, list(correct), 0.99), 4),
                    coverage_at_prec95_ranking=round(
                        CAL.coverage_at_precision(conf_fit, list(correct), 0.95), 4),
                )
                for target in ("0.99", "0.95"):
                    t = thr[target]["threshold"]
                    if t is not None:
                        sel = [correct[i] for i in range(len(correct))
                               if conf_fit[i] >= t]
                        sl[f"at_dev_thr_{target}"] = dict(
                            coverage=round(len(sel) / len(correct), 4),
                            precision=round(float(np.mean(sel)), 4) if sel else None)
                # legacy gate bands on shipped-T confidence
                for name, t in (("ge_0.90", 0.90), ("ge_0.55", 0.55)):
                    sel = [correct[i] for i in range(len(correct))
                           if r["conf"][i] >= t]
                    sl[name] = dict(coverage=round(len(sel) / len(correct), 4),
                                    precision=round(float(np.mean(sel)), 4)
                                    if sel else None)
                entry["slices"][ds] = sl
            results["calibration"].setdefault(mode, {})[arm] = entry
            print("CAL", mode, arm, "fitT", fit_t, thr, flush=True)

    # hybrid lexicon (personal, v2_full + selective override <0.85)
    lex = Lexicon.load()
    for ds in ("test", "dev_main", "hard_test"):
        rows = DATASETS["personal"][ds]
        r, correct = cache[("personal", ds, "v2_full")]
        cats, intents = MODELS["personal"]["cats"], MODELS["personal"]["intents"]
        pc2, overrides, amb = r["pc"].copy(), 0, 0
        for i, row in enumerate(rows):
            m = lex.match(row["text"])
            cat, how = hybrid_category(m, cats[pc2[i]])
            if how == "ambiguous_abstain_model":
                amb += 1
            if how == "lexicon" and cat in cats and cat != cats[pc2[i]] \
                    and r["cat_prob"][i] < 0.85:
                pc2[i] = cats.index(cat); overrides += 1
        hyb = np.array([(intents[r["pi"][i]], cats[pc2[i]])
                        == (rows[i]["intent"], rows[i]["category"])
                        for i in range(len(rows))])
        results["calibration"].setdefault("personal_hybrid_v2full", {})[ds] = dict(
            n=len(rows), model_acc=round(float(correct.mean()), 4),
            hybrid_acc=round(float(hyb.mean()), 4), overrides=overrides,
            lexicon_ambiguous=amb,
            ece_model=round(CAL.ece(list(r["conf"]), list(correct)), 4),
            ece_hybrid_same_conf=round(CAL.ece(list(r["conf"]), list(hyb)), 4))

    # --- OOD / adversarial states: legacy gate vs state machine ---
    for mode, arm in (("personal", "v2_full"), ("store", "v2_safe")):
        texts = [("[MODE=STORE] " + t if mode == "store" and t else t)
                 for t, _ in OOD]
        r = predict(mode, texts, arm)
        legacy_auto, states, rows_out = 0, collections.Counter(), []
        for i, (text, expected) in enumerate(OOD):
            a = N2.analyse(texts[i], "full" if mode == "personal" else "safe")
            g = gate_eval(GateInput(
                text=text, mode=mode,
                intent=MODELS[mode]["intents"][r["pi"][i]],
                category_id="cat.misc", confidence=float(r["conf"][i]),
                margin=float(r["margin"][i]),
                amount_present=a.amount_present))
            legacy_auto += g.decision == "auto_record"
            st = CAL.classify_state(CAL.StateInput(
                confidence=float(r["conf"][i]), margin=float(r["margin"][i]),
                gate_decision=g.decision, gate_question=g.question_key,
                flags=a.flags, amount_present=a.amount_present,
                unknown_ratio=a.unknown_ratio,
                intent=MODELS[mode]["intents"][r["pi"][i]]))
            states[st.state] += 1
            rows_out.append(dict(text=text, expected=expected,
                                 conf=round(float(r["conf"][i]), 4),
                                 legacy_gate=g.decision, state=st.state,
                                 reasons=st.reasons,
                                 flags=sorted(a.flags)))
        results["ood"][mode] = dict(
            n=len(OOD), legacy_gate_auto=legacy_auto,
            states=dict(states), rows=rows_out)
        print("OOD", mode, legacy_auto, dict(states), flush=True)

    # --- size / latency / memory ---
    def fsize(p):
        return os.path.getsize(os.path.join(ROOT, p))
    def zip_size(paths):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED,
                             compresslevel=9) as z:
            for p in paths:
                z.write(os.path.join(ROOT, p), arcname=os.path.basename(p))
        return len(buf.getvalue())
    def minjson(p):
        d = json.load(open(os.path.join(ROOT, p)))
        return len(json.dumps(d, ensure_ascii=False,
                              separators=(",", ":")).encode())
    assets = {
        "personal_v5.bin": fsize("kotlin/assets/model/personal_v5.bin"),
        "store_v3.bin": fsize("kotlin/assets/model/store_v3.bin"),
        "labels.json": fsize("kotlin/assets/model/labels.json"),
        "lexicon.json": fsize("lexicon/lexicon.json"),
        "taxonomy.json": fsize("taxonomy/taxonomy.json"),
        "normalisation.py": fsize("normalisation.py"),
        "calibration.py": fsize("calibration.py"),
    }
    kotlin_src = sum(os.path.getsize(os.path.join(dp, f))
                     for base in ("kotlin/src/main", "kotlin-extras/src/main")
                     for dp, _, fs in os.walk(os.path.join(ROOT, base))
                     for f in fs if f.endswith(".kt"))
    sparsity = {}
    for mode in MODELS:
        for head, q in MODELS[mode]["q"].items():
            vals, counts = np.unique(q, return_counts=True)
            p = counts / counts.sum()
            sparsity[f"{mode}_{head}"] = dict(
                weights=int(q.size), zero_frac=round(float((q == 0).mean()), 4),
                entropy_bits_per_weight=round(
                    float(-(p * np.log2(p)).sum()), 3))
    results["size"] = dict(
        assets=assets, kotlin_source_bytes=kotlin_src,
        bins_total=assets["personal_v5.bin"] + assets["store_v3.bin"],
        bins_labels_lexicon_taxonomy=sum(assets[k] for k in
            ("personal_v5.bin", "store_v3.bin", "labels.json",
             "lexicon.json", "taxonomy.json")),
        budget_5MB_decimal=5_000_000, budget_5MiB=5 * 1024 * 1024,
        zip_deflate_bins=zip_size(["kotlin/assets/model/personal_v5.bin",
                                   "kotlin/assets/model/store_v3.bin"]),
        zip_deflate_complete=zip_size(
            ["kotlin/assets/model/personal_v5.bin",
             "kotlin/assets/model/store_v3.bin",
             "kotlin/assets/model/labels.json", "lexicon/lexicon.json",
             "taxonomy/taxonomy.json"]),
        minified_json=dict(
            labels=minjson("kotlin/assets/model/labels.json"),
            lexicon=minjson("lexicon/lexicon.json"),
            taxonomy=minjson("taxonomy/taxonomy.json")),
        sparsity=sparsity,
        dequant_float32_bytes={mode: int(sum(
            MODELS[mode]["models"][t][0].nbytes for t in MODELS[mode]["models"]))
            for mode in MODELS},
        rss_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    # latency: single-text path (normalise + features + dot), warm cache
    sample = [r["text"] for r in DATASETS["personal"]["dev_main"][:300]]
    for arm in ("none", "explicit_kotlin", "v1_full", "v2_safe", "v2_full"):
        times = []
        for t in sample:
            t0 = time.perf_counter()
            predict("personal", [t], arm)
            times.append((time.perf_counter() - t0) * 1000)
        times.sort()
        results["latency"][arm] = dict(
            p50_ms=round(times[len(times) // 2], 3),
            p95_ms=round(times[int(len(times) * 0.95)], 3),
            mean_ms=round(float(np.mean(times)), 3))
    # normaliser-only worst case: long unknown tokens (v1 edit1 scan)
    hard = " ".join(["zxqwkj"] * 20)
    for name, fn in (("v1", v1_normalize),
                     ("v2_full", lambda t: N2.normalize(t, "full"))):
        t0 = time.perf_counter()
        for _ in range(20):
            fn(hard + str(time.time_ns() % 97))
        results["latency"][f"normalise_worst_{name}_ms"] = round(
            (time.perf_counter() - t0) * 1000 / 20, 3)
    json.dump(results, open(os.path.join(
        ROOT, "results_normalisation_calibration.json"), "w"),
        indent=1, ensure_ascii=False)
    print(json.dumps(results["size"], indent=1))
    print(json.dumps(results["latency"], indent=1))

if __name__ == "__main__":
    main()
