"""Train + evaluate the agentic head. Run: python3 -m agentic_head.train_eval

Protocol: template-family split (train/dev/test templates disjoint,
surface texts disjoint -- asserted in data.generate). Threshold chosen
on DEV only. Test is touched once, after threshold selection.
Comparison vs shared_heads rule intent uses a label mapping (the rule
head has a different label space and was not built for these labels):
query->question; reminder/task/order->{command,request};
commitment->{confirmation}; ood->abstain/ambiguous.
"""
import collections
import json
import os
import random
import time

import numpy as np

from .data import LABELS, generate, template_counts
from .model import DIM, WEIGHTS_PATH, AgenticHead, _design, _logits, _softmax
from .model import quantize, save_weights, train

HERE = os.path.dirname(os.path.abspath(__file__))
RULE_MAP = {"query": {"question"},
            "reminder": {"command", "request"},
            "task": {"command", "request"},
            "order": {"command", "request"},
            "commitment": {"confirmation"},
            "ood": set()}


def decide(probs, threshold):
    """Predicted label or None (abstain) per row."""
    top = probs.argmax(axis=1)
    conf = probs.max(axis=1)
    return [None if (LABELS[t] == "ood" or c < threshold) else LABELS[t]
            for t, c in zip(top, conf)]


def correct(pred, true):
    return (pred is None and true == "ood") or pred == true


def metrics(rows, preds):
    n = len(rows)
    acc = sum(correct(p, r["label"]) for p, r in zip(preds, rows)) / n
    in_dom = [(p, r) for p, r in zip(preds, rows) if r["label"] != "ood"]
    ood = [(p, r) for p, r in zip(preds, rows) if r["label"] == "ood"]
    covered = [(p, r) for p, r in in_dom if p is not None]
    per_label = {}
    for lab in LABELS:
        tp = sum(1 for p, r in zip(preds, rows)
                 if r["label"] == lab and correct(p, lab))
        support = sum(1 for r in rows if r["label"] == lab)
        pred_n = sum(1 for p in preds
                     if (p is None and lab == "ood") or p == lab)
        prec = tp / pred_n if pred_n else 0.0
        rec = tp / support if support else 0.0
        per_label[lab] = {"precision": round(prec, 4), "recall": round(rec, 4),
                          "f1": round(2 * prec * rec / (prec + rec), 4) if prec + rec else 0.0,
                          "support": support}
    per_lang = {}
    for lang in ("en", "bl", "bn"):
        sub = [(p, r) for p, r in zip(preds, rows) if r["lang"] == lang]
        per_lang[lang] = {"n": len(sub),
                          "accuracy": round(sum(correct(p, r["label"]) for p, r in sub) / len(sub), 4)}
    confusion = {lab: dict(collections.Counter(
        (p or "abstain") for p, r in zip(preds, rows) if r["label"] == lab))
        for lab in LABELS}
    return {
        "n": n, "accuracy": round(acc, 4),
        "macro_f1": round(float(np.mean([v["f1"] for v in per_label.values()])), 4),
        "in_domain_coverage": round(len(covered) / len(in_dom), 4),
        "in_domain_selective_accuracy": round(
            sum(p == r["label"] for p, r in covered) / len(covered), 4) if covered else 0.0,
        "in_domain_accuracy_abstain_wrong": round(
            sum(p == r["label"] for p, r in in_dom) / len(in_dom), 4),
        "ood_abstention_rate": round(sum(p is None for p, _ in ood) / len(ood), 4),
        "per_label": per_label, "per_language": per_lang, "confusion": confusion,
    }


def noisy(text, rng):
    """One deterministic typo: drop a vowel / swap neighbours (roman) or
    drop one character (Bangla script)."""
    words = text.split()
    cand = [i for i, w in enumerate(words) if len(w) > 4]
    if not cand:
        return text
    i = rng.choice(cand)
    w = words[i]
    vowels = [j for j, ch in enumerate(w) if ch in "aeiou"]
    if vowels and rng.random() < 0.6:
        j = rng.choice(vowels)
        w = w[:j] + w[j + 1:]
    else:
        j = rng.randrange(len(w) - 1)
        w = w[:j] + w[j + 1] + w[j] + w[j + 2:]
    words[i] = w
    return " ".join(words)


def main():
    data = generate()
    counts = {s: {"n": len(r), "per_label": dict(collections.Counter(x["label"] for x in r)),
                  "per_language": dict(collections.Counter(x["lang"] for x in r))}
              for s, r in data.items()}
    W, b = train(data["train"])
    q, scales = quantize(W)
    Wq = q.astype(np.float64) * scales.astype(np.float64)

    def probs(split, weights):
        idx, val, ptr = _design(data[split])
        return _softmax(_logits(weights, b, idx, val, ptr))

    # threshold on dev only (int8 weights, as shipped); abstain counts
    # correct only for true ood, so this trades coverage vs ood capture.
    dev_p = probs("dev", Wq)
    grid = []
    for tau in np.arange(0.30, 0.96, 0.05):
        m = metrics(data["dev"], decide(dev_p, float(tau)))
        grid.append((round(float(tau), 2), m["accuracy"], m["in_domain_coverage"],
                     m["ood_abstention_rate"]))
    threshold = max(grid, key=lambda g: (g[1], -g[0]))[0]
    save_weights(WEIGHTS_PATH, q, scales, b, threshold)

    head = AgenticHead()
    test_p = head.predict_proba([r["text"] for r in data["test"]])
    test_preds = decide(test_p, threshold)
    float_preds = decide(probs("test", W), threshold)
    dev_m = metrics(data["dev"], decide(dev_p, threshold))
    test_m = metrics(data["test"], test_preds)
    train_m = metrics(data["train"], decide(probs("train", Wq), threshold))

    rng = random.Random(99)
    noisy_texts = [noisy(r["text"], rng) for r in data["test"]]
    noisy_m = metrics(data["test"], decide(head.predict_proba(noisy_texts), threshold))

    # shared_heads rule intent on the same test rows (mapped labels)
    from shared_heads import classify_intent
    rule_rows = [classify_intent(r["text"]) for r in data["test"]]
    rule_by_label = {}
    for lab in LABELS:
        sub = [rr for rr, r in zip(rule_rows, data["test"]) if r["label"] == lab]
        dist = collections.Counter(rr["label"] or rr["status"] for rr in sub)
        if lab == "ood":
            ok = sum(1 for rr in sub if rr["status"] in ("abstain", "ambiguous"))
        else:
            ok = sum(1 for rr in sub if rr["label"] in RULE_MAP[lab])
        rule_by_label[lab] = {"n": len(sub), "mapped_accuracy": round(ok / len(sub), 4),
                              "rule_label_distribution": dict(dist.most_common())}
    rule_overall = round(float(np.mean([v["mapped_accuracy"] for v in rule_by_label.values()])), 4)

    size_file = os.path.getsize(WEIGHTS_PATH)
    size_raw = DIM * len(LABELS) + len(LABELS) * 4 * 2  # int8 W + scales + bias
    texts = [r["text"] for r in data["test"][:200]]
    t0 = time.perf_counter()
    for _ in range(10):
        for t in texts:
            head.predict(t)
    latency_ms = (time.perf_counter() - t0) / (10 * len(texts)) * 1000

    results = {
        "protocol": "synthetic only; template-family split (train/dev/test templates "
                    "and surface texts disjoint); slot vocab + cue lexemes shared; "
                    "threshold chosen on dev; no real user data",
        "labels": list(LABELS), "dim": DIM, "template_counts": template_counts(),
        "split_counts": counts, "threshold": threshold, "dev_threshold_grid": grid,
        "size": {"weights_file_bytes": size_file, "raw_int8_bytes": size_raw,
                 "budget_bytes": 500_000},
        "train_int8": train_m, "dev_int8": dev_m, "test_int8": test_m,
        "test_float_accuracy": metrics(data["test"], float_preds)["accuracy"],
        "test_noisy_int8": {k: noisy_m[k] for k in
                            ("n", "accuracy", "in_domain_coverage", "ood_abstention_rate")},
        "shared_heads_rule_comparison": {
            "mapping": {k: sorted(v) for k, v in RULE_MAP.items()},
            "note": "rule head label space differs; mapped accuracy is a coarse "
                    "overlap check, not a like-for-like benchmark",
            "macro_mapped_accuracy": rule_overall, "per_label": rule_by_label},
        "latency_ms_per_predict_python_this_vm": round(latency_ms, 3),
    }
    with open(os.path.join(HERE, "results.json"), "w") as f:
        json.dump(results, f, indent=1, ensure_ascii=False)
    print(json.dumps({k: results[k] for k in
                      ("split_counts", "threshold", "size", "latency_ms_per_predict_python_this_vm")},
                     indent=1))
    for name in ("train_int8", "dev_int8", "test_int8"):
        m = results[name]
        print(name, "acc", m["accuracy"], "macroF1", m["macro_f1"],
              "coverage", m["in_domain_coverage"], "sel-acc",
              m["in_domain_selective_accuracy"], "ood-abstain", m["ood_abstention_rate"],
              "per-lang", {k: v["accuracy"] for k, v in m["per_language"].items()})
    print("test float acc", results["test_float_accuracy"],
          "| noisy", results["test_noisy_int8"])
    print("per-label test", json.dumps(test_m["per_label"]))
    print("confusion test", json.dumps(test_m["confusion"]))
    print("rule macro mapped", rule_overall,
          {k: v["mapped_accuracy"] for k, v in rule_by_label.items()})
    return results


if __name__ == "__main__":
    main()
