#!/usr/bin/env python3
"""Evaluate v2 personal model + slot extractor on the hard-case test slice.

v2 = ../personal_model_v2_int8.npz, joint intent+category decoding with the
same compatibility mask as train_v2.py; features imported from ../train.py
(read-only) so they are identical to training. The v2 model has no
person/account output: exact hard-case pass = v2 intent+category correct
AND slot-extractor person+account correct.
Writes results.json and REPORT.md in this directory.
"""
import json, os, sys
from collections import Counter, defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PARENT = os.path.dirname(HERE)
sys.path.insert(0, PARENT)
sys.path.insert(0, HERE)
from experiments import train as P  # noqa: E402  (features / category groups, read-only)
from slot_extractor import extract_slots  # noqa: E402


def load(split):
    with open(os.path.join(HERE, f"{split}.jsonl"), encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def v2_predict(rows):
    z = np.load(os.path.join(PARENT, "personal_model_v2_int8.npz"))
    dim = int(z["dim"])
    intents, cats = list(z["intents"]), list(z["categories"])
    Wi = z["intent_Q"].astype(np.float32) * z["intent_scale"]
    Wc = z["cat_Q"].astype(np.float32) * z["cat_scale"]
    compat = np.full((len(intents), len(cats)), -1e9, np.float32)
    for ci, cat in enumerate(cats):
        ii = (0 if cat in P.EXP_CATS else 1 if cat in P.INC_CATS
              else 2 if cat == "transfer" else 3)
        compat[ii, ci] = 0

    def logscores(W, b, ids, vals):
        sc = W[:, ids] @ vals + b
        sc = sc - sc.max()
        return sc - np.log(np.exp(sc).sum())

    out = []
    for r in rows:
        ids, vals = P.features(r["text"], dim)
        joint = (logscores(Wi, z["intent_b"], ids, vals)[:, None]
                 + logscores(Wc, z["cat_b"], ids, vals)[None, :] + compat)
        flat = int(np.argmax(joint))
        mx = joint.max()
        conf = float(np.exp(mx) / np.exp(joint - mx).sum()) if False else \
            float(1.0 / np.exp(joint - mx).sum())
        out.append((intents[flat // len(cats)], cats[flat % len(cats)], conf))
    return out


def acc(rows, key):
    return float(np.mean([r[key] for r in rows])) if rows else None


def summarise(rows):
    """rows: enriched dicts with boolean correctness fields."""
    def block(sub):
        return {
            "n": len(sub),
            "v2_intent_acc": acc(sub, "intent_ok"),
            "v2_category_acc": acc(sub, "category_ok"),
            "v2_combined_acc": acc(sub, "combined_ok"),
            "person_acc": acc(sub, "person_ok"),
            "account_acc": acc(sub, "account_ok"),
            "exact_pass_rate": acc(sub, "exact_ok"),
        }
    out = {"overall": block(rows)}
    for field in ("lang", "slice", "category"):
        groups = defaultdict(list)
        for r in rows:
            groups[r[field]].append(r)
        out[f"by_{field}"] = {k: block(v) for k, v in sorted(groups.items())}
    # slot accuracy split by gold null / non-null (nulls inflate the headline)
    for slot in ("person", "account"):
        for gold in ("nonnull", "null"):
            sub = [r for r in rows
                   if (r[slot] is not None) == (gold == "nonnull")]
            out[f"{slot}_gold_{gold}"] = {
                "n": len(sub), "acc": acc(sub, f"{slot}_ok")}
    held = [r for r in rows if r.get("heldout_name")]
    out["heldout_names"] = {"n": len(held),
                            "person_acc": acc(held, "person_ok"),
                            "exact_pass_rate": acc(held, "exact_ok")}
    return out


def enrich(rows, preds):
    out = []
    for r, (pi, pc, conf) in zip(rows, preds):
        slots = extract_slots(r["text"])
        e = dict(r)
        e.update(pred_intent=pi, pred_category=pc, conf=round(conf, 4),
                 pred_person=slots["person"], pred_account=slots["account"])
        e["intent_ok"] = pi == r["intent"]
        e["category_ok"] = pc == r["category"]
        e["combined_ok"] = e["intent_ok"] and e["category_ok"]
        e["person_ok"] = slots["person"] == r["person"]
        e["account_ok"] = slots["account"] == r["account"]
        e["exact_ok"] = e["combined_ok"] and e["person_ok"] and e["account_ok"]
        out.append(e)
    return out


def pct(x):
    return "—" if x is None else f"{100 * x:.1f}%"


def main():
    splits = {s: load(s) for s in ("train", "dev", "test")}
    enriched = {s: enrich(rows, v2_predict(rows)) for s, rows in splits.items()}
    test = enriched["test"]
    summary = {s: summarise(enriched[s]) for s in splits}

    confusions = Counter(
        (r["intent"] + "/" + r["category"],
         r["pred_intent"] + "/" + r["pred_category"])
        for r in test if not r["combined_ok"])
    slot_errors = Counter(
        (slot, str(r[slot]), str(r[f"pred_{slot}"]))
        for r in test for slot in ("person", "account")
        if not r[f"{slot}_ok"])
    failures = [r for r in test if not r["exact_ok"]]
    # diverse failure examples: round-robin by (gold, pred) pair
    by_pair = defaultdict(list)
    for r in failures:
        by_pair[(r["intent"] + "/" + r["category"],
                 r["pred_intent"] + "/" + r["pred_category"],
                 r["person_ok"], r["account_ok"])].append(r)
    examples, keys = [], sorted(by_pair, key=lambda k: -len(by_pair[k]))
    while len(examples) < 15 and any(by_pair[k] for k in keys):
        for k in keys:
            if by_pair[k] and len(examples) < 15:
                examples.append(by_pair[k].pop(0))
    owner = [r for r in test if r["family"].startswith("owner_verbatim")]
    assert len(owner) == 2

    results = {
        "dataset": {s: {"n": len(splits[s]),
                        "families": len({r["family"] for r in splits[s]}),
                        "by_lang": dict(Counter(r["lang"] for r in splits[s])),
                        "by_slice": dict(Counter(r["slice"] for r in splits[s]))}
                    for s in splits},
        "model": "personal_model_v2_int8.npz (joint decoding, compat mask)",
        "slot_extractor": "slot_extractor.py rules/dictionary baseline",
        "summary": summary,
        "test_confusions_top": [
            {"gold": g, "pred": p, "n": n}
            for (g, p), n in confusions.most_common(12)],
        "test_slot_errors": [
            {"slot": s, "gold": g, "pred": p, "n": n}
            for (s, g, p), n in slot_errors.most_common()],
        "owner_examples": [
            {k: r[k] for k in ("text", "intent", "category", "person",
                               "account", "pred_intent", "pred_category",
                               "pred_person", "pred_account", "exact_ok")}
            for r in owner],
        "failure_examples": [
            {k: r[k] for k in ("text", "lang", "slice", "family", "intent",
                               "category", "person", "account", "pred_intent",
                               "pred_category", "pred_person", "pred_account",
                               "conf")}
            for r in examples],
        "test_failure_count": len(failures),
    }
    with open(os.path.join(HERE, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=1)

    t = summary["test"]["overall"]
    lines = []
    lines.append("# Hard cases — evaluation report (2026-12-14)\n")
    lines.append(
        "Synthetic data only, generated by `generate.py` in this directory. "
        "Splits are by phrasing family: no template string and no exact text "
        "appears in more than one split (asserted in the generator). Slot "
        "vocabulary (family terms, common names, rails, items) overlaps "
        "across splits by design; the held-out axis is phrasing structure. "
        "Exception: Imran/Sharmin/Farid (+ Bangla forms) occur only in test, "
        "to probe generic name extraction. The slot extractor is a "
        "rules/dictionary baseline whose dictionary covers the shared "
        "vocabulary, so its slot numbers are an upper bound on synthetic "
        "phrasing, not a real-world claim.\n")
    lines.append("## Dataset\n")
    lines.append("| Split | Rows | Families | EN | বাংলা | Banglish | "
                 "medicine_vs_grocery | transfer_vs_expense |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for s in ("train", "dev", "test"):
        d = results["dataset"][s]
        lines.append(
            f"| {s} | {d['n']} | {d['families']} | {d['by_lang'].get('en',0)} "
            f"| {d['by_lang'].get('bn',0)} | {d['by_lang'].get('bl',0)} "
            f"| {d['by_slice'].get('medicine_vs_grocery',0)} "
            f"| {d['by_slice'].get('transfer_vs_expense',0)} |")
    lines.append(
        "\nLabel conventions: medicine/pharmacy item -> expense/health and "
        "bazar/grocery item -> expense/groceries, even with a family "
        "beneficiary or paid via bKash/Nagad/Rocket/bank/cash; "
        "send/pathao/dilam + person (+ rail) with no item -> "
        "transfer/transfer; `pathao ride` -> expense/transport; "
        "নগদ as an account cue = Nagad rail, নগদ টাকা / ক্যাশ / cash = cash. "
        "Person/account are null when not mentioned.\n")
    lines.append("## Owner examples (verbatim, in test)\n")
    lines.append("| Text | Gold | v2 pred | Slots pred | Exact |")
    lines.append("|---|---|---|---|---|")
    for r in owner:
        lines.append(
            f"| `{r['text']}` | {r['intent']}/{r['category']}, "
            f"person={r['person']}, account={r['account']} "
            f"| {r['pred_intent']}/{r['pred_category']} "
            f"| person={r['pred_person']}, account={r['pred_account']} "
            f"| {'PASS' if r['exact_ok'] else 'FAIL'} |")
    lines.append("\n## Test results (hard slice, unseen phrasing families)\n")
    lines.append(
        "Exact pass = v2 intent+category correct AND extractor "
        "person+account correct (v2 itself outputs no slots).\n")
    lines.append("| Metric | Value |")
    lines.append("|---|---:|")
    lines.append(f"| Test rows | {t['n']} |")
    lines.append(f"| v2 intent accuracy | {pct(t['v2_intent_acc'])} |")
    lines.append(f"| v2 category accuracy | {pct(t['v2_category_acc'])} |")
    lines.append(f"| v2 combined (intent+category) | {pct(t['v2_combined_acc'])} |")
    lines.append(f"| Person accuracy (extractor) | {pct(t['person_acc'])} |")
    lines.append(f"| Account accuracy (extractor) | {pct(t['account_acc'])} |")
    lines.append(f"| **Exact hard-case pass rate** | **{pct(t['exact_pass_rate'])}** |")
    st = summary["test"]
    lines.append(
        f"| Person acc, gold non-null (n={st['person_gold_nonnull']['n']}) "
        f"| {pct(st['person_gold_nonnull']['acc'])} |")
    lines.append(
        f"| Person acc, gold null (n={st['person_gold_null']['n']}) "
        f"| {pct(st['person_gold_null']['acc'])} |")
    lines.append(
        f"| Account acc, gold non-null (n={st['account_gold_nonnull']['n']}) "
        f"| {pct(st['account_gold_nonnull']['acc'])} |")
    lines.append(
        f"| Account acc, gold null (n={st['account_gold_null']['n']}) "
        f"| {pct(st['account_gold_null']['acc'])} |")
    lines.append(
        f"| Held-out names only (n={st['heldout_names']['n']}): person acc / "
        f"exact | {pct(st['heldout_names']['person_acc'])} / "
        f"{pct(st['heldout_names']['exact_pass_rate'])} |")
    for title, field in (("By language", "by_lang"), ("By slice", "by_slice"),
                         ("By gold category", "by_category")):
        lines.append(f"\n### {title}\n")
        lines.append("| Group | n | v2 intent | v2 category | v2 combined "
                     "| person | account | exact |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for k, b in st[field].items():
            lines.append(
                f"| {k} | {b['n']} | {pct(b['v2_intent_acc'])} "
                f"| {pct(b['v2_category_acc'])} | {pct(b['v2_combined_acc'])} "
                f"| {pct(b['person_acc'])} | {pct(b['account_acc'])} "
                f"| {pct(b['exact_pass_rate'])} |")
    lines.append("\n## Top v2 confusions on test\n")
    if results["test_confusions_top"]:
        lines.append("| Gold | Pred | n |")
        lines.append("|---|---|---:|")
        for c in results["test_confusions_top"]:
            lines.append(f"| {c['gold']} | {c['pred']} | {c['n']} |")
    else:
        lines.append("None.")
    lines.append("\n## Slot errors on test\n")
    if results["test_slot_errors"]:
        lines.append("| Slot | Gold | Pred | n |")
        lines.append("|---|---|---|---:|")
        for c in results["test_slot_errors"]:
            lines.append(f"| {c['slot']} | {c['gold']} | {c['pred']} | {c['n']} |")
    else:
        lines.append("None.")
    lines.append(f"\n## Failure examples ({len(failures)} exact failures "
                 f"of {t['n']} test rows; diverse sample)\n")
    lines.append("| Text | Gold | Pred | Slots gold -> pred |")
    lines.append("|---|---|---|---|")
    for r in examples:
        lines.append(
            f"| `{r['text']}` ({r['lang']}) | {r['intent']}/{r['category']} "
            f"| {r['pred_intent']}/{r['pred_category']} "
            f"| {r['person']}/{r['account']} -> "
            f"{r['pred_person']}/{r['pred_account']} |")
    dv = summary["dev"]["overall"]
    lines.append(
        f"\n## Dev slice (for reference, same protocol)\n\n"
        f"n={dv['n']}, v2 combined {pct(dv['v2_combined_acc'])}, "
        f"person {pct(dv['person_acc'])}, account {pct(dv['account_acc'])}, "
        f"exact {pct(dv['exact_pass_rate'])}. "
        "Train slice numbers are in results.json and are not a "
        "generalisation claim.\n")
    lines.append(
        "## Caveats\n\n"
        "- Synthetic templates authored for this slice; real typing will "
        "contain spellings, names and constructions absent here.\n"
        "- Extractor dictionary overlaps test slot vocabulary except the "
        "held-out names; treat slot accuracy as a baseline ceiling on this "
        "synthetic distribution, and the held-out-name row as the "
        "generalisation probe.\n"
        "- নগদ (Nagad rail vs cash) is genuinely ambiguous; the extractor "
        "uses the নগদ টাকা phrase rule for cash and otherwise reads নগদ "
        "as the rail.\n"
        "- Amount extraction is out of scope here (rule-based elsewhere, "
        "not measured).\n")
    lines.append("Reproduce: `python3 generate.py && python3 evaluate.py` "
                 "in this directory.\n")
    with open(os.path.join(HERE, "REPORT.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    print(json.dumps({"test": t, "owner": results["owner_examples"],
                      "confusions": results["test_confusions_top"],
                      "slot_errors": results["test_slot_errors"]},
                     ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
