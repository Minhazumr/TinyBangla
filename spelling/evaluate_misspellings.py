#!/usr/bin/env python3
"""Probe eval for common Banglish misspellings (2026-12-15 expansion).

Self-authored probe sentences built from NEW misspelled forms (not in the
pre-expansion BANGLISH_VARIANTS), labelled by the training taxonomy.
Shipped weights only (personal v5 / store v3), no retraining. Arms:
raw vs spelling.normalize (v1) vs normalisation v2 (full personal /
safe store). Also: clean-test regression subsample and augmentation
coverage (does augment_rows emit the new forms from canonical rows?).

Honest scope: probe forms are the lexicon being added, so the
before/after delta measures normalizer coverage of these spellings,
not real-world accuracy. Clean regression guards against harm.
"""
import argparse, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT); sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "experiments"))
from eval_normalisation_calibration import MODELS, features  # noqa: E402
import normalisation as N2  # noqa: E402
from normalize import normalize as v1_normalize  # noqa: E402
from noise import BANGLISH_VARIANTS  # noqa: E402
from augment import augment_rows  # noqa: E402
import numpy as np  # noqa: E402
from scipy import sparse  # noqa: E402

# (text, intent, category) -- personal; misspellings are the new forms
PERSONAL = [
    ("Arif ke bikash e 500 taka pathalaam", "transfer", "transfer"),
    ("nogod e beton pelaam 25000 taka", "income", "salary"),
    ("selary pelam benk e 30000 taka", "income", "salary"),
    ("kofi kinlaam 200 taka", "expense", "dining"),
    ("biriyani khaabar kinlam 450 taka", "expense", "dining"),
    ("rikshaw vara dilaam 80 taka", "expense", "transport"),
    ("mobail ricarge korlaam 100 taka", "expense", "bills"),
    ("doktor dekhiye medisin kinlam 800 taka", "expense", "health"),
    ("haspatal e 2000 taka khorosh holo", "expense", "health"),
    ("shart kinlam 1200 taka", "expense", "shopping"),
    ("boi kinlaam 600 taka", "expense", "education"),
    ("kesh diye bazer korlam 900 taka", "expense", "groceries"),
    ("aalu ar piyaj kinlam 250 taka", "expense", "groceries"),
    ("deem kinlam 150 taka", "expense", "groceries"),
    ("atta kinlam 400 taka", "expense", "groceries"),
    ("fuska khaabar 120 taka", "expense", "dining"),
    ("tren er ticket kinlam 550 taka", "expense", "transport"),
    ("waifai bil dilaam 800 taka", "expense", "bills"),
    ("biddhut bil 1500 taka dilaam", "expense", "bills"),
    ("baasa vara 12000 taka dilaam", "expense", "rent"),
    ("balnce kto ase bikash e", "query", "balance_query"),
    ("ei mashe khorosh kto", "query", "spending_query"),
    ("rifand pelaam 700 taka", "income", "refund"),
    ("bhai ke 1000 taka dhar dilaam", "transfer", "transfer"),
    ("ammur osud kinlam 450 taka", "expense", "health"),
    ("shobjee kinlam bazer thekee 600 taka", "expense", "groceries"),
    ("machh kinlam 800 taka", "expense", "groceries"),
    ("caal kinlam 3000 taka", "expense", "groceries"),
    ("inkam holo 5000 taka bebshar", "income", "business_income"),
    ("peid 500 taka kofi babod", "expense", "dining"),
    ("expens holo 300 taka cha babod", "expense", "dining"),
    ("pement korlam 1500 taka bil babod", "expense", "bills"),
    ("bidesh thekee taka pelaam 20000", "income", "remittance"),
    ("eid salami pelaam 1000 taka", "income", "gift"),
    ("pent kinlam 1500 taka", "expense", "shopping"),
    ("baag kinlam 900 taka", "expense", "shopping"),
    ("farmacy thekee paracitamol kinlam 120 taka", "expense", "health"),
    ("intarnet bil 600 taka dilaam", "expense", "bills"),
    ("charjer kinlam 700 taka", "expense", "shopping"),
    ("iyarphone kinlam 1100 taka", "expense", "shopping"),
    ("aajkee bazer korlam 750 taka", "expense", "groceries"),
    ("aamar bikash balnce kto", "query", "balance_query"),
    ("diposit korlam benk e 20000 taka", "transfer", "transfer"),
    ("transfar korlam 3000 taka Rahim ke", "transfer", "transfer"),
    ("selary thekee 5000 taka jomaa korlam", "income", "salary"),
    ("hishab dekhao ei masher khorosh", "query", "spending_query"),
    ("notun jutta kinlam 1800 taka", "expense", "shopping"),
    ("ghorree kinlam 2500 taka", "expense", "shopping"),
]
STORE = [
    ("[MODE=STORE] 10 ta shart bikrii 5000 taka", "sell", "clothing"),
    ("[MODE=STORE] caal er bostaa bikri 3000 taka", "sell", "grocery_goods"),
    ("[MODE=STORE] paikaar thekee mal kinlaam 20000 taka", "purchase", "general_goods"),
    ("[MODE=STORE] Karim er bakii 1200 taka", "due", "due_account"),
    ("[MODE=STORE] Karim bakyr 1200 taka diloo", "payment_received", "payment_account"),
    ("[MODE=STORE] dukane vara dilaam 15000 taka", "store_expense", "shop_rent"),
    ("[MODE=STORE] kormochari selary dilaam 12000 taka", "store_expense", "staff_salary"),
    ("[MODE=STORE] biddhut bil dukane 2500 taka", "store_expense", "utility_bill"),
    ("[MODE=STORE] nasto mal 500 taka khotee", "stock_out", "general_goods"),
    ("[MODE=STORE] meyat sesh paracitamol 800 taka", "stock_out", "medicine"),
    ("[MODE=STORE] kastomar mal pherot diloo 600 taka", "return", "general_goods"),
    ("[MODE=STORE] saplier thekee charjer kinlam 9000 taka", "purchase", "electronics"),
    ("[MODE=STORE] notbook bandil bikri 2400 taka", "sell", "stationery"),
    ("[MODE=STORE] sabaan er karton bikri 1800 taka", "sell", "cosmetics"),
    ("[MODE=STORE] siment er bostaa kinlam 5000 taka", "purchase", "hardware"),
    ("[MODE=STORE] dhare bikrii Hasan ke 3500 taka", "due", "due_account"),
    ("[MODE=STORE] pauna shoodh korlo Karim 2000 taka", "payment_received", "payment_account"),
    ("[MODE=STORE] ishtok sesh deem 300 taka", "stock_out", "grocery_goods"),
    ("[MODE=STORE] paikaari dame mal kinlam 30000 taka", "purchase", "general_goods"),
    ("[MODE=STORE] dukane khorosh holo 1000 taka", "store_expense", "other_store"),
    ("[MODE=STORE] sharee bandil bikri 8000 taka", "sell", "clothing"),
    ("[MODE=STORE] bendej pakit bikri 450 taka", "sell", "medicine"),
    ("[MODE=STORE] kretta bakitee mal niloo 2200 taka", "due", "due_account"),
    ("[MODE=STORE] aadai holo 4000 taka Karim thekee", "payment_received", "payment_account"),
]


def predict(mode, texts):
    m = MODELS[mode]
    indptr, indices, data = [0], [], []
    for t in texts:
        ids, vals = features(t, m["dim"])
        indices.extend(ids.tolist()); data.extend(vals.tolist())
        indptr.append(len(indices))
    X = sparse.csr_matrix((np.array(data, np.float32), np.array(indices),
                           np.array(indptr)), shape=(len(texts), m["dim"]))

    def logp(task):
        W, b = m["models"][task]
        sc = np.asarray(X @ W.T) + b
        sc -= sc.max(1, keepdims=True)
        return sc - np.log(np.exp(sc).sum(1, keepdims=True))

    joint = m["alpha"] * logp("intent")[:, :, None] \
        + logp("category")[:, None, :] + m["compat"][None]
    flat = joint.reshape(len(texts), -1).argmax(1)
    return [(m["intents"][f // len(m["cats"])], m["cats"][f % len(m["cats"])])
            for f in flat]


def score(mode, rows, fn):
    pred = predict(mode, [fn(t) for t, _, _ in rows])
    ok = [p == (i, c) for p, (_, i, c) in zip(pred, rows)]
    return {"n": len(rows), "combined": round(float(np.mean(ok)), 4),
            "correct": int(sum(ok)),
            "misses": [{"text": rows[i][0], "want": rows[i][1:],
                        "got": list(pred[i])}
                       for i in range(len(rows)) if not ok[i]]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "results_misspellings.json"))
    args = ap.parse_args()
    arms = {
        "personal": {"raw": lambda t: t, "v1": v1_normalize,
                     "explicit": lambda t: N2.normalize(t, "explicit"),
                     "v2_full": lambda t: N2.normalize(t, "full")},
        "store": {"raw": lambda t: t, "v1": v1_normalize,
                  "explicit": lambda t: N2.normalize(t, "explicit"),
                  "v2_safe": lambda t: N2.normalize(t, "safe")},
    }
    out = {"lexicon": {"canonical": len(BANGLISH_VARIANTS),
                       "variants": sum(len(v) for v in BANGLISH_VARIANTS.values())},
           "probe": {}, "clean_regression": {}, "augmentation": {}}
    for mode, rows in (("personal", PERSONAL), ("store", STORE)):
        out["probe"][mode] = {name: score(mode, rows, fn)
                              for name, fn in arms[mode].items()}
        print(mode, {k: v["combined"] for k, v in out["probe"][mode].items()})

    # clean regression: deterministic subsample of held-out test rows
    from experiments import train as P, train_store as S, train_v2 as V2
    clean = {"personal": [(r["text"], r["intent"], r["category"])
                          for r in P.gen(600, P.TEST_T, 777)[::6]],
             "store": [(r["text"], r["intent"], r["category"])
                       for r in V2.relabel_store(S.gen_store(450, S.TEST_T, 999))[::8]]}
    for mode, rows in clean.items():
        out["clean_regression"][mode] = {
            name: {k: v for k, v in score(mode, rows, fn).items() if k != "misses"}
            for name, fn in arms[mode].items()}
        print("clean", mode,
              {k: v["combined"] for k, v in out["clean_regression"][mode].items()})

    # augmentation coverage: canonical sentences -> do new forms appear?
    canon_rows = [{"text": f"{c} 500 taka", "lang": "bl",
                   "intent": "expense", "category": "groceries"}
                  for c in BANGLISH_VARIANTS for _ in range(20)]
    aug = augment_rows(canon_rows, mode="personal", seed=99)
    variant_set = {v for vs in BANGLISH_VARIANTS.values() for v in vs}
    hits = sum(1 for r in aug
               if any(w in variant_set for w in r["text"].split()))
    out["augmentation"] = {"in_rows": len(canon_rows), "out_rows": len(aug),
                           "expansion": round(len(aug) / len(canon_rows), 3),
                           "rows_with_variant_form": hits}
    print("augment", out["augmentation"], "lexicon", out["lexicon"])
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
