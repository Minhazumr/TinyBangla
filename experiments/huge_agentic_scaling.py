#!/usr/bin/env python3
"""Huge synthetic scaling for agentic/multi-clause heads (candidate only).

Stages of nested train subsets are selected on DEV (held-out template
families); TEST (held-out families) is evaluated once for the selected
candidate. Writes only experiments/outputs/huge_agentic_*; never touches
shipped or existing agentic weights (SHA-256 asserted before/after).
Synthetic only: see docs/HUGE-AGENTIC-SCALING.md for honest limits.
Run: python3 -m experiments.huge_agentic_scaling [--max-per-label N]
"""
import argparse, gzip, hashlib, json, os, re, time, zlib
import numpy as np

from experiments.huge_agentic_data import (
    LABELS, DIR_LABELS, T, D, generate, generate_direction,
    compose_compound, template_counts)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "experiments", "outputs")
CKPT = os.path.join(OUT, "huge_agentic_checkpoint.json")
RESULTS = os.path.join(OUT, "huge_agentic_results.json")
WEIGHTS = os.path.join(OUT, "huge_agentic_candidate_int8.npz")
PROTECTED = [os.path.join(ROOT, f) for f in os.listdir(ROOT) if f.endswith(".npz")] + [
    os.path.join(ROOT, "agentic_head/weights_int8.npz"),
    os.path.join(ROOT, "agentic_heads/weights.py"),
    os.path.join(ROOT, "kotlin/assets/model/labels.json"),
    os.path.join(ROOT, "kotlin/assets/model/personal_v5.tmdl2"),
    os.path.join(ROOT, "kotlin/assets/model/store_v3.tmdl2")]
_BN = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
_TOK = re.compile(r"[^\s,.!:;।()\"']+")
_tok_cache, _bi_cache = {}, {}


def hashes():
    out = {}
    for p in sorted(PROTECTED):
        with open(p, "rb") as f:
            out[os.path.relpath(p, ROOT)] = hashlib.sha256(f.read()).hexdigest()
    return out


def _tok_feats(tok):
    got = _tok_cache.get(tok)
    if got is None:
        hs, vs = [zlib.crc32(("w:" + tok).encode())], [1.0]
        padded = "^" + tok + "$"
        for n in (3, 4, 5):
            for i in range(len(padded) - n + 1):
                hs.append(zlib.crc32(f"c{n}:{padded[i:i+n]}".encode()))
                vs.append(0.4)
        got = (hs, vs)
        _tok_cache[tok] = got
    return got


def featurize(texts):
    """CSR (hash uint32, val float32, ptr) hashed n-gram features."""
    chunks_h, chunks_v, ptr = [], [], [0]
    all_h, all_v = [], []
    for ri, text in enumerate(texts):
        low = re.sub(r"\d", "#", (text or "").translate(_BN).lower())
        toks = _TOK.findall(low)
        feats = {}
        for t in toks:
            hs, vs = _tok_feats(t)
            for h, v in zip(hs, vs):
                feats[h] = feats.get(h, 0.0) + v
        for a, b in zip(toks, toks[1:]):
            h = _bi_cache.get((a, b))
            if h is None:
                h = zlib.crc32(f"b:{a} {b}".encode())
                _bi_cache[(a, b)] = h
            feats[h] = feats.get(h, 0.0) + 1.0
        if "?" in low:
            h = zlib.crc32(b"mark:?")
            feats[h] = feats.get(h, 0.0) + 1.0
        items = sorted(feats.items())
        norm = np.sqrt(sum(v * v for _, v in items)) or 1.0
        all_h.extend(h for h, _ in items)
        all_v.extend(v / norm for _, v in items)
        ptr.append(ptr[-1] + len(items))
        if ri % 10000 == 9999:
            chunks_h.append(np.array(all_h, np.uint32))
            chunks_v.append(np.array(all_v, np.float32))
            all_h, all_v = [], []
    chunks_h.append(np.array(all_h, np.uint32))
    chunks_v.append(np.array(all_v, np.float32))
    return (np.concatenate(chunks_h), np.concatenate(chunks_v),
            np.array(ptr, np.int64))


def subset_csr(csr, rows_idx):
    h, v, ptr = csr
    counts = np.diff(ptr)[rows_idx]
    starts = ptr[:-1][rows_idx]
    total = int(counts.sum())
    if total == 0:
        return h[:0], v[:0], np.zeros(len(rows_idx) + 1, np.int64)
    pos = (np.arange(total, dtype=np.int64)
           - np.repeat(np.cumsum(counts) - counts, counts)
           + np.repeat(starts, counts))
    new_ptr = np.concatenate(([0], np.cumsum(counts)))
    return h[pos], v[pos], new_ptr


def logits(W, b, csr, dim):
    h, v, ptr = csr
    idx = (h % dim).astype(np.int64)
    n = len(ptr) - 1
    out = np.zeros((n, W.shape[1]))
    if len(idx):
        contrib = W[idx] * v[:, None]
        row_of = np.repeat(np.arange(n), np.diff(ptr))
        for c in range(W.shape[1]):
            out[:, c] = np.bincount(row_of, weights=contrib[:, c], minlength=n)
    return out + b


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def train(csr, y, n_classes, dim, epochs, seed=7, lr=0.04, batch=4096):
    rng = np.random.default_rng(seed)
    n = len(y)
    batch = min(batch, max(256, n // 8))
    W = rng.normal(0, 0.01, (dim, n_classes))
    b = np.zeros(n_classes)
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    step = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        csr_e = subset_csr(csr, order)
        y_e = y[order]
        for s in range(0, n, batch):
            rows = np.arange(s, min(s + batch, n))
            lo, hi = csr_e[2][s], csr_e[2][rows[-1] + 1]
            sub = (csr_e[0][lo:hi], csr_e[1][lo:hi],
                   csr_e[2][s:rows[-1] + 2] - lo)
            h, v, ptr = sub
            idx = (h % dim).astype(np.int64)
            p = softmax(logits(W, b, sub, dim))
            p[np.arange(len(rows)), y_e[rows]] -= 1.0
            p /= len(rows)
            gW = np.zeros_like(W)
            if len(idx):
                grow = p[np.repeat(np.arange(len(rows)), np.diff(ptr))] * v[:, None]
                for c in range(n_classes):
                    gW[:, c] = np.bincount(idx, weights=grow[:, c], minlength=dim)
            gW += (1e-4 * len(rows) / n) * W
            gb = p.sum(axis=0)
            step += 1
            for param, g, m, vv in ((W, gW, mW, vW), (b, gb, mb, vb)):
                m[:] = 0.9 * m + 0.1 * g
                vv[:] = 0.999 * vv + 0.001 * g * g
                param -= lr * (m / (1 - 0.9 ** step)) / (
                    np.sqrt(vv / (1 - 0.999 ** step)) + 1e-8)
    return W, b


def metrics(probs, y, labels, langs, threshold, abstain_idx):
    pred = probs.argmax(axis=1)
    conf = probs.max(axis=1)
    abstain = (pred == abstain_idx) | (conf < threshold)
    correct_ab = np.where(abstain, y == abstain_idx, pred == y)
    in_dom = y != abstain_idx
    per_label = {}
    f1s = []
    for i, lab in enumerate(labels):
        tp = int(((pred == i) & (y == i)).sum())
        fp = int(((pred == i) & (y != i)).sum())
        fn = int(((pred != i) & (y == i)).sum())
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        f1s.append(f1)
        per_label[lab] = {"precision": round(prec, 4), "recall": round(rec, 4),
                          "f1": round(f1, 4), "support": int((y == i).sum())}
    # calibration of argmax confidence
    ece = 0.0
    for lo in np.linspace(0, 0.9, 10):
        m = (conf >= lo) & (conf < lo + 0.1 if lo < 0.9 else conf <= 1.0)
        if m.sum():
            ece += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    onehot = np.eye(len(labels))[y]
    return {
        "n": int(len(y)), "accuracy_argmax": round(float((pred == y).mean()), 4),
        "macro_f1_argmax": round(float(np.mean(f1s)), 4),
        "accuracy_with_abstain": round(float(correct_ab.mean()), 4),
        "in_domain_coverage": round(float((~abstain[in_dom]).mean()), 4),
        "in_domain_selective_accuracy": round(
            float((pred[in_dom & ~abstain] == y[in_dom & ~abstain]).mean()), 4)
            if (in_dom & ~abstain).any() else None,
        "ood_abstention_rate": round(float(abstain[~in_dom].mean()), 4)
            if (~in_dom).any() else None,
        "ece": round(float(ece), 4),
        "brier": round(float(((probs - onehot) ** 2).sum(axis=1).mean()), 4),
        "nll": round(float(-np.log(np.maximum(
            probs[np.arange(len(y)), y], 1e-12)).mean()), 4),
        "per_label": per_label,
        "per_language_accuracy_with_abstain": {
            lang: round(float(correct_ab[np.array(langs) == lang].mean()), 4)
            for lang in sorted(set(langs))},
        "confusion_argmax": {labels[i]: {labels[j]: int(
            ((y == i) & (pred == j)).sum()) for j in range(len(labels))
            if ((y == i) & (pred == j)).any()} for i in range(len(labels))},
    }


def fit_temperature(dev_logits, y):
    best = (1e18, 1.0)
    for temp in np.exp(np.linspace(np.log(0.2), np.log(5.0), 81)):
        p = softmax(dev_logits / temp)
        nll = -np.log(np.maximum(p[np.arange(len(y)), y], 1e-12)).mean()
        if nll < best[0]:
            best = (float(nll), float(temp))
    return best[1]


def choose_threshold(probs, y, abstain_idx):
    best = None
    for tau in np.linspace(0.05, 0.9, 86):
        pred, conf = probs.argmax(1), probs.max(1)
        abstain = (pred == abstain_idx) | (conf < tau)
        acc = np.where(abstain, y == abstain_idx, pred == y).mean()
        ood_ab = abstain[y == abstain_idx].mean()
        key = (ood_ab >= 0.95, acc)
        if best is None or key > best[0]:
            best = (key, float(tau), float(acc), float(ood_ab))
    return best[1]


def quantize(W):
    scales = np.maximum(np.abs(W).max(axis=0) / 127.0, 1e-12)
    q = np.clip(np.round(W / scales), -127, 127).astype(np.int8)
    return q, scales.astype(np.float32)


def stratified(rows, labels, per_label, rng):
    idx = []
    for lab in labels:
        pool = [i for i, r in enumerate(rows) if r["label"] == lab]
        rng.shuffle(pool)
        idx.extend(pool[:per_label])
    rng.shuffle(idx)
    return np.array(idx)


def save_json(path, obj):
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False)


def run_task(name, data, labels, stages, epochs_list, dim, abstain_label,
             ckpt, family_ablation=False):
    """Train nested stages, select on dev. Returns (best info, W, b, csr...)."""
    import random as _random
    ytr = np.array([labels.index(r["label"]) for r in data["train"]])
    ydev = np.array([labels.index(r["label"]) for r in data["dev"]])
    langs_dev = [r["lang"] for r in data["dev"]]
    t0 = time.time()
    csr_tr = featurize([r["text"] for r in data["train"]])
    csr_dev = featurize([r["text"] for r in data["dev"]])
    print(f"[{name}] featurized train {len(ytr)} dev {len(ydev)} "
          f"feats/row {len(csr_tr[0])/len(ytr):.1f} in {time.time()-t0:.1f}s", flush=True)
    rng = _random.Random(99)
    # one nested ordering per label: stage subsets are prefixes
    order_by_label = {}
    for lab in labels:
        pool = [i for i, r in enumerate(data["train"]) if r["label"] == lab]
        rng.shuffle(pool)
        order_by_label[lab] = pool
    results, weights = [], {}
    for per_label, epochs in zip(stages, epochs_list):
        idx = np.array([i for lab in labels
                        for i in order_by_label[lab][:per_label]])
        t0 = time.time()
        W, b = train(subset_csr(csr_tr, idx), ytr[idx], len(labels), dim, epochs)
        dev_logits = logits(W, b, csr_dev, dim)
        temp = fit_temperature(dev_logits, ydev)
        probs = softmax(dev_logits / temp)
        tau = choose_threshold(probs, ydev, labels.index(abstain_label))
        m = metrics(probs, ydev, labels, langs_dev, tau, labels.index(abstain_label))
        raw = metrics(softmax(dev_logits), ydev, labels, langs_dev, tau,
                      labels.index(abstain_label))
        entry = {"per_label": per_label, "train_rows": int(len(idx)),
                 "epochs": epochs, "dim": dim, "temperature_dev": round(temp, 4),
                 "threshold_dev": round(tau, 4), "dev": m,
                 "dev_ece_before_temperature": raw["ece"],
                 "dev_nll_before_temperature": raw["nll"],
                 "train_seconds": round(time.time() - t0, 1)}
        results.append(entry)
        weights[per_label] = (W, b, temp, tau)
        ckpt.setdefault(name, {})["stages"] = results
        save_json(CKPT, ckpt)
        print(f"[{name}] per_label={per_label} dev acc={m['accuracy_argmax']} "
              f"macroF1={m['macro_f1_argmax']} accAb={m['accuracy_with_abstain']} "
              f"oodAb={m['ood_abstention_rate']} cov={m['in_domain_coverage']} "
              f"ece={m['ece']} ({entry['train_seconds']}s)", flush=True)
    best_f1 = max(r["dev"]["macro_f1_argmax"] for r in results)
    chosen = next(r for r in results
                  if r["dev"]["macro_f1_argmax"] >= best_f1 - 0.002)
    gains = [round(results[i + 1]["dev"]["macro_f1_argmax"]
                   - results[i]["dev"]["macro_f1_argmax"], 4)
             for i in range(len(results) - 1)]
    plateau = len(gains) >= 2 and all(abs(g) < 0.003 for g in gains[-2:])
    info = {"stages": results, "dev_macro_f1_gains": gains,
            "plateau_last_two_gains_lt_0.3pp": plateau,
            "chosen_per_label": chosen["per_label"],
            "selection_rule": "smallest stage within 0.2pp dev macroF1 of best"}
    if family_ablation:
        info["family_ablation_at_8000_per_label"] = family_ablation_run(
            data, labels, csr_tr, csr_dev, ytr, ydev, langs_dev, dim, abstain_label)
        ckpt[name]["family_ablation"] = info["family_ablation_at_8000_per_label"]
        save_json(CKPT, ckpt)
    W, b, temp, tau = weights[chosen["per_label"]]
    return info, (W, b, temp, tau), (csr_tr, csr_dev, ytr, ydev, order_by_label)


def family_ablation_run(data, labels, csr_tr, csr_dev, ytr, ydev, langs_dev,
                        dim, abstain_label):
    import random as _random
    out = []
    for frac, mod in ((0.25, 4), (0.5, 2), (1.0, 1)):
        rng = _random.Random(1234)
        idx = []
        for lab in labels:
            pool = [i for i, r in enumerate(data["train"]) if r["label"] == lab
                    and zlib.crc32(r["template_id"].encode()) % mod == 0]
            rng.shuffle(pool)
            idx.extend(pool[:8000])
        idx = np.array(idx)
        W, b = train(subset_csr(csr_tr, idx), ytr[idx], len(labels), dim, 24)
        lg = logits(W, b, csr_dev, dim)
        temp = fit_temperature(lg, ydev)
        probs = softmax(lg / temp)
        tau = choose_threshold(probs, ydev, labels.index(abstain_label))
        m = metrics(probs, ydev, labels, langs_dev, tau, labels.index(abstain_label))
        n_fam = len({data["train"][i]["template_id"] for i in idx})
        out.append({"family_fraction": frac, "families_used": n_fam,
                    "train_rows": int(len(idx)), "dev_macro_f1": m["macro_f1_argmax"],
                    "dev_accuracy_argmax": m["accuracy_argmax"],
                    "dev_ood_abstention": m["ood_abstention_rate"]})
        print(f"[family] frac={frac} families={n_fam} devF1={m['macro_f1_argmax']}",
              flush=True)
    return out


def compound_eval(compounds, predict_labels):
    """predict_labels(texts)->list[label|None]; oracle + splitter end-to-end."""
    from agentic_heads.clauses import split_clauses
    # oracle-split: classify gold clause parts directly (upper bound for
    # the clause head); end-to-end below uses the deterministic splitter.
    oracle = None
    if compounds and "parts" in compounds[0]:
        gold_parts = [t for comp in compounds for t in comp["parts"]]
        gold_labels = [lab for comp in compounds for lab in comp["labels"]]
        got = predict_labels(gold_parts)
        oracle = round(sum(g == t for g, t in zip(got, gold_labels))
                       / len(gold_labels), 4)
    clause_texts, spans = [], []
    for comp in compounds:
        parts = split_clauses(comp["text"])
        spans.append(len(parts))
        clause_texts.extend(p["text"] for p in parts)
    preds = predict_labels(clause_texts)
    exact = split_ok = clause_correct = clause_total = 0
    pos = 0
    per_lang = {}
    for comp, k in zip(compounds, spans):
        got = preds[pos:pos + k]
        pos += k
        ok = got == comp["labels"]
        exact += ok
        split_ok += k == len(comp["labels"])
        if k == len(comp["labels"]):
            clause_correct += sum(g == t for g, t in zip(got, comp["labels"]))
            clause_total += k
        d = per_lang.setdefault(comp["lang"], [0, 0])
        d[0] += ok
        d[1] += 1
    return {"n": len(compounds), "oracle_split_clause_accuracy": oracle,
            "exact_sequence_accuracy": round(exact / len(compounds), 4),
            "split_count_accuracy": round(split_ok / len(compounds), 4),
            "clause_accuracy_when_split_count_matches": round(
                clause_correct / clause_total, 4) if clause_total else None,
            "clauses_scored": clause_total,
            "per_language_exact": {k: round(v[0] / v[1], 4)
                                   for k, v in sorted(per_lang.items())}}


def compound_only():
    """Patch compound dev/test in results from the saved candidate weights
    (candidate unchanged; compound composition strips discourse prefixes
    and internal commas so gold segmentation is recoverable)."""
    d = np.load(WEIGHTS, allow_pickle=False)
    Wq = d["q"].astype(np.float64) * d["scales"].astype(np.float64)
    b, dim = d["bias"].astype(np.float64), int(d["dim"])
    temp, tau = float(d["temperature"]), float(d["threshold"])
    labels = [str(x) for x in d["labels"]]

    def predict(texts):
        probs = softmax(logits(Wq, b, featurize(texts), dim) / temp)
        return [None if labels[int(p.argmax())] == "ood" or p.max() < tau
                else labels[int(p.argmax())] for p in probs]

    data = generate({"train": 10, "dev": 1500, "test": 3000})
    with open(RESULTS) as f:
        results = json.load(f)
    results["compound_dev_naive_join"] = results.pop("compound_dev")
    results["compound_test_naive_join"] = results.pop("compound_test")
    results["compound_dev"] = compound_eval(
        compose_compound(data["dev"], 3000, seed=777), predict)
    results["compound_test"] = compound_eval(
        compose_compound(data["test"], 6000, seed=778), predict)
    save_json(RESULTS, results)
    print(json.dumps({"compound_dev": results["compound_dev"],
                      "compound_test": results["compound_test"]}, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-per-label", type=int, default=64000)
    ap.add_argument("--compound-only", action="store_true",
                    help="recompute compound sections from saved candidate")
    args = ap.parse_args()
    if args.compound_only:
        compound_only()
        return
    os.makedirs(OUT, exist_ok=True)
    before = hashes()
    ckpt = {"protocol": "synthetic only; dev/test template families held out of "
                        "train; stages/dim/temperature/threshold selected on dev; "
                        "test evaluated once for selected candidate",
            "protected_hashes_before": before, "started_unix": int(time.time())}
    save_json(CKPT, ckpt)
    stages = [s for s in (500, 2000, 8000, 32000, 64000, 128000)
              if s <= args.max_per_label]
    epochs = {500: 48, 2000: 32, 8000: 24, 32000: 10, 64000: 6, 128000: 4}
    t0 = time.time()
    data = generate({"train": args.max_per_label, "dev": 1500, "test": 3000})
    print(f"generated main { {k: len(v) for k, v in data.items()} } "
          f"in {time.time()-t0:.1f}s", flush=True)
    info, (W, b, temp, tau), ctx = run_task(
        "agentic", data, LABELS, stages, [epochs[s] for s in stages], 8192,
        "ood", ckpt, family_ablation=True)
    csr_tr, csr_dev, ytr, ydev, order_by_label = ctx
    # dim sweep at chosen stage (dev only)
    chosen = info["chosen_per_label"]
    idx = np.array([i for lab in LABELS for i in order_by_label[lab][:chosen]])
    dim_results = []
    dim_weights = {8192: (W, b, temp, tau)}
    for dim in (2048, 4096, 8192, 16384):
        if dim == 8192:
            m = next(r["dev"] for r in info["stages"]
                     if r["per_label"] == chosen)
            dim_results.append({"dim": dim, "dev_macro_f1": m["macro_f1_argmax"],
                                "dev_accuracy_argmax": m["accuracy_argmax"],
                                "raw_int8_bytes": dim * len(LABELS)})
            continue
        Wd, bd = train(subset_csr(csr_tr, idx), ytr[idx], len(LABELS), dim,
                       epochs[chosen])
        lg = logits(Wd, bd, csr_dev, dim)
        td = fit_temperature(lg, ydev)
        probs = softmax(lg / td)
        taud = choose_threshold(probs, ydev, LABELS.index("ood"))
        m = metrics(probs, ydev, LABELS, [r["lang"] for r in data["dev"]],
                    taud, LABELS.index("ood"))
        dim_weights[dim] = (Wd, bd, td, taud)
        dim_results.append({"dim": dim, "dev_macro_f1": m["macro_f1_argmax"],
                            "dev_accuracy_argmax": m["accuracy_argmax"],
                            "raw_int8_bytes": dim * len(LABELS)})
        print(f"[dim] {dim} devF1={m['macro_f1_argmax']}", flush=True)
    best_dim_f1 = max(d["dev_macro_f1"] for d in dim_results)
    chosen_dim = next(d["dim"] for d in dim_results
                      if d["dev_macro_f1"] >= best_dim_f1 - 0.002)
    info["dim_sweep_at_chosen_stage"] = dim_results
    info["chosen_dim"] = chosen_dim
    W, b, temp, tau = dim_weights[chosen_dim]
    ckpt["agentic"]["dim_sweep"] = dim_results
    ckpt["agentic"]["chosen"] = {"per_label": chosen, "dim": chosen_dim}
    save_json(CKPT, ckpt)
    del csr_tr, ctx
    # direction task
    dir_data = generate_direction({"train": 16000, "dev": 1000, "test": 2000})
    dir_info, (Wd_, bd_, tempd, taud), _ = run_task(
        "direction", dir_data, DIR_LABELS, [500, 2000, 8000, 16000],
        [48, 32, 20, 12], 4096, "unknown", ckpt)
    # ---- final test evaluation (once, selected candidate, int8) ----
    q, scales = quantize(W)
    Wq = q.astype(np.float64) * scales.astype(np.float64)
    qd, scalesd = quantize(Wd_)
    Wdq = qd.astype(np.float64) * scalesd.astype(np.float64)
    np.savez_compressed(
        WEIGHTS, q=q, scales=scales, bias=b.astype(np.float32),
        temperature=np.float32(temp), threshold=np.float32(tau),
        labels=np.array(LABELS), dim=np.int32(chosen_dim),
        dir_q=qd, dir_scales=scalesd, dir_bias=bd_.astype(np.float32),
        dir_temperature=np.float32(tempd), dir_threshold=np.float32(taud),
        dir_labels=np.array(DIR_LABELS), dir_dim=np.int32(4096))
    size = os.path.getsize(WEIGHTS)
    with open(WEIGHTS, "rb") as f:
        gz = len(gzip.compress(f.read(), 9))

    def predict(texts, Wm=Wq, bm=b, dim=chosen_dim, tp=temp, th=tau,
                labels=LABELS, abstain="ood"):
        probs = softmax(logits(Wm, bm, featurize(texts), dim) / tp)
        out = []
        for p in probs:
            top = labels[int(p.argmax())]
            out.append(None if top == abstain or p.max() < th else top)
        return out

    test = data["test"]
    ytest = np.array([LABELS.index(r["label"]) for r in test])
    csr_test = featurize([r["text"] for r in test])
    probs_q = softmax(logits(Wq, b, csr_test, chosen_dim) / temp)
    probs_f = softmax(logits(W, b, csr_test, chosen_dim) / temp)
    test_m = metrics(probs_q, ytest, LABELS, [r["lang"] for r in test], tau,
                     LABELS.index("ood"))
    test_float = metrics(probs_f, ytest, LABELS, [r["lang"] for r in test],
                         tau, LABELS.index("ood"))
    # noisy test slice: one typo per utterance (seeded, same recipe family)
    from experiments.huge_agentic_data import _typo
    import random as _random
    rng = _random.Random(4242)
    noisy = [_typo(r["text"], rng) for r in test]
    noisy_m = metrics(softmax(logits(Wq, b, featurize(noisy), chosen_dim) / temp),
                      ytest, LABELS, [r["lang"] for r in test], tau,
                      LABELS.index("ood"))
    # compound dev (design check) + test (final)
    comp_dev = compose_compound(data["dev"], 3000, seed=777)
    comp_test = compose_compound(test, 6000, seed=778)
    comp_dev_m = compound_eval(comp_dev, predict)
    comp_test_m = compound_eval(comp_test, predict)
    # direction test
    dtest = dir_data["test"]
    yd = np.array([DIR_LABELS.index(r["label"]) for r in dtest])
    dir_test_m = metrics(
        softmax(logits(Wdq, bd_, featurize([r["text"] for r in dtest]), 4096)
                / tempd),
        yd, DIR_LABELS, [r["lang"] for r in dtest], taud,
        DIR_LABELS.index("unknown"))
    # transfer: original agentic_head held-out test (candidate never trained
    # on those rows/templates; cue lexemes overlap) + agentic_heads probe
    from agentic_head.data import generate as orig_generate
    orig = orig_generate()["test"]
    yo = np.array([LABELS.index(r["label"]) for r in orig])
    orig_m = metrics(
        softmax(logits(Wq, b, featurize([r["text"] for r in orig]), chosen_dim)
                / temp),
        yo, LABELS, [r["lang"] for r in orig], tau, LABELS.index("ood"))
    from agentic_heads.eval_probe import SINGLE_CASES, COMPOUND_CASES
    single_pred = predict([t for t, _ in SINGLE_CASES])
    probe_single = sum(p == t for p, (_, t) in zip(single_pred, SINGLE_CASES))
    probe_comp = compound_eval(
        [{"text": t, "labels": list(labs), "lang": "mixed"}
         for t, labs in COMPOUND_CASES], predict)
    after = hashes()
    assert after == before, "protected weights changed!"
    results = {
        "protocol": ckpt["protocol"],
        "template_counts_main": template_counts(),
        "template_counts_direction": template_counts(D, DIR_LABELS),
        "split_rows_main": {k: len(v) for k, v in data.items()},
        "split_rows_direction": {k: len(v) for k, v in dir_data.items()},
        "agentic_scaling": info,
        "direction_scaling": dir_info,
        "candidate": {"per_label_train": chosen, "dim": chosen_dim,
                      "temperature": round(temp, 4), "threshold": round(tau, 4),
                      "weights_file": "experiments/outputs/huge_agentic_candidate_int8.npz",
                      "weights_file_bytes": size, "weights_gzip9_bytes": gz,
                      "raw_int8_bytes_main": int(chosen_dim * len(LABELS)),
                      "raw_int8_bytes_direction": int(4096 * len(DIR_LABELS)),
                      "direction_per_label_train": dir_info["chosen_per_label"],
                      "direction_temperature": round(tempd, 4),
                      "direction_threshold": round(taud, 4)},
        "test_int8": test_m,
        "test_float_accuracy_argmax": test_float["accuracy_argmax"],
        "test_noisy_one_typo": {k: noisy_m[k] for k in
                                ("accuracy_argmax", "macro_f1_argmax",
                                 "accuracy_with_abstain", "in_domain_coverage",
                                 "ood_abstention_rate")},
        "compound_dev": comp_dev_m, "compound_test": comp_test_m,
        "direction_test_int8": dir_test_m,
        "transfer_original_agentic_head_test": {
            k: orig_m[k] for k in ("n", "accuracy_argmax", "macro_f1_argmax",
                                   "accuracy_with_abstain", "in_domain_coverage",
                                   "ood_abstention_rate",
                                   "per_language_accuracy_with_abstain")},
        "transfer_agentic_heads_probe_candidate_only": {
            "single_correct": int(probe_single), "single_n": len(SINGLE_CASES),
            "compound": probe_comp},
        "protected_hashes_unchanged": after == before,
        "assets_bytes_context": 1156923,
        "candidate_plus_assets_bytes": 1156923 + size,
    }
    save_json(RESULTS, results)
    ckpt["finished_unix"] = int(time.time())
    ckpt["results_file"] = "experiments/outputs/huge_agentic_results.json"
    save_json(CKPT, ckpt)
    print(json.dumps({"chosen_per_label": chosen, "chosen_dim": chosen_dim,
                      "plateau": info["plateau_last_two_gains_lt_0.3pp"],
                      "test_acc": test_m["accuracy_argmax"],
                      "test_macro_f1": test_m["macro_f1_argmax"],
                      "test_ood_abstain": test_m["ood_abstention_rate"],
                      "compound_test_exact": comp_test_m["exact_sequence_accuracy"],
                      "direction_test_acc": dir_test_m["accuracy_argmax"],
                      "weights_bytes": size}, indent=1))


if __name__ == "__main__":
    main()
