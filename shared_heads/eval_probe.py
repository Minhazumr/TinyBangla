"""Self-authored synthetic eval probe for the shared heads.

Honesty note: these sentences were authored for this probe and their
surface templates do not appear in the runtime modules (a test checks
that), but the cue lexemes necessarily overlap with lexicon.py -- a
rule system can only fire on words it knows. Accuracy here is a
construction/sanity probe, NOT a real-world accuracy claim. No real
user utterances were used. Reference date: 2026-12-14 (Monday).

Run: python3 -m shared_heads.eval_probe
"""
import gzip
import json
import os
import statistics
import time
from datetime import date

from . import analyze, classify_intent, extract_temporal, resolve_context

REF = date(2026, 12, 14)

INTENT_CASES = [
    # question
    ("dokanta kothay khuleche?", "question"),
    ("bazarer dam koto ajke", "question"),
    ("when does the shop open", "question"),
    ("tumi keno deri korle", "question"),
    ("এই কাজটা কীভাবে করব", "question"),
    ("ke taka ta diyeche", "question"),
    ("what is the total bill", "question"),
    ("কবে টাকা ফেরত পাব", "question"),
    ("delivery charge koto porbe?", "question"),
    ("how much time will it take", "question"),
    # command
    ("report ta ekhoni pathao", "command"),
    ("talika ta kholo", "command"),
    ("send the invoice to the customer", "command"),
    ("notun entry add koro", "command"),
    ("দরজাটা বন্ধ করো", "command"),
    ("hisab ta dekhao", "command"),
    ("delete the old record", "command"),
    ("bazarer list banao", "command"),
    ("টাকাটা পাঠাও", "command"),
    ("file ta soriye rakho", "command"),
    # request
    ("please ektu somoy din", "request"),
    ("can you check the balance", "request"),
    ("doya kore receipt ta pathan", "request"),
    ("could you share the address", "request"),
    ("আপনি কি একটু সাহায্য করবেন", "request"),
    ("kindly confirm the booking", "request"),
    ("parben ki kalke aste", "request"),
    ("ektu opekkha korun please", "request"),
    ("অনুগ্রহ করে ফর্মটা পূরণ করুন", "request"),
    ("jodi paren ajke janaben", "request"),
    # correction
    ("sorry, amount ta bhul likhechi", "correction"),
    ("actually dam ta kom chilo", "correction"),
    ("eta na, onnota hobe", "correction"),
    ("আসলে ওজনটা বেশি ছিল", "correction"),
    ("wrong number e pathiyechi", "correction"),
    ("i meant the other shop", "correction"),
    ("dam ta bodle dao", "correction"),
    ("ভুল করে দুইবার লিখেছি", "correction"),
    ("not that one, the red one", "correction"),
    ("hisab ta thik kore likho", "correction"),
    # confirmation
    ("ha, thik ache sob", "confirmation"),
    ("yes, go ahead with it", "confirmation"),
    ("ok ami raji achi", "confirmation"),
    ("হ্যাঁ, চলবে এটা", "confirmation"),
    ("sure, book kore felo", "confirmation"),
    ("accha thik ase", "confirmation"),
    ("obosshoi parbo", "confirmation"),
    ("ঠিক আছে, পাঠিয়ে দাও", "confirmation"),
    ("confirmed, kalke dekha hobe", "confirmation"),
    ("hya, ami aschi", "confirmation"),
    # rejection
    ("na, eta lagbe na", "rejection"),
    ("no thanks, already ache", "rejection"),
    ("cancel kore dao booking ta", "rejection"),
    ("আমি এটা চাই না", "rejection"),
    ("batil kore din order ta", "rejection"),
    ("never mind, pore dekhbo", "rejection"),
    ("na thak, dorkar nai", "rejection"),
    ("বাদ দাও এই আইটেমটা", "rejection"),
    ("don't send it now", "rejection"),
    ("hobe na ajke, somoy nai", "rejection"),
    # comparison
    ("duitar moddhe konta bhalo", "comparison"),
    ("which is better for the shop", "comparison"),
    ("eta oitar cheye sosta", "comparison"),
    ("কোনটা ভালো হবে দোকানের জন্য", "comparison"),
    ("compare kore bolo konta nibo", "comparison"),
    ("brand dutor parthokko ki", "comparison"),
    ("is the second one cheaper", "comparison"),
    ("tulona kore dekho konta sosta", "comparison"),
    ("vs likhe duita pasapasi rakho", "comparison"),
    ("কোনটা নিব বুঝতে পারছি না", "comparison"),
    # followup
    ("tarpor ki holo", "followup"),
    ("ar ki ki lagbe", "followup"),
    ("what about the delivery charge", "followup"),
    ("এরপর কী করব", "followup"),
    ("aro ekta copy dao", "followup"),
    ("then what happened next", "followup"),
    ("porer ta dekhao", "followup"),
    ("oitar dam koto chilo", "followup"),
    ("আরও কিছু আছে নাকি", "followup"),
    ("and the other invoice", "followup"),
]

# (text, kind, iso or status or time/datetime expected on first match)
TEMPORAL_CASES = [
    ("ajke bazar korbo", "date", "2026-12-14"),
    ("gotokal taka diyechi", "date", "2026-12-13"),
    ("agamikal dokan khulbe", "date", "2026-12-15"),
    ("tomorrow morning delivery", "date", "2026-12-15"),
    ("yesterday's payment ta dekho", "date", "2026-12-13"),
    ("আজকে হিসাব মিলাব", "date", "2026-12-14"),
    ("আগামীকাল বেতন পাব", "date", "2026-12-15"),
    ("গতকাল বাজার করেছি", "date", "2026-12-13"),
    ("tin din pore ferot dibo", "date", "2026-12-17"),
    ("5 din age kinechi", "date", "2026-12-09"),
    ("two weeks later payment", "date", "2026-12-28"),
    ("3 days ago order korechi", "date", "2026-12-11"),
    ("agami shukrobar meeting ache", "date", "2026-12-18"),
    ("goto robibar chuti chilo", "date", "2026-12-13"),
    ("next monday report jabe", "date", "2026-12-21"),
    ("last friday payment esheche", "date", "2026-12-11"),
    ("আগামী সোমবার অফিস খুলবে", "date", "2026-12-21"),
    ("agami porshu asbo", "date", "2026-12-16"),
    ("goto porshu eshechilo", "date", "2026-12-12"),
    ("porshu dekha hobe", "date", "ambiguous"),
    ("kal taka dibo", "date", "ambiguous"),
    ("shukrobar taka dibo", "date", "ambiguous"),
    ("agami soptahe delivery hobe", "approx_period", "unresolved"),
    ("ei mase beton hobe", "approx_period", "unresolved"),
    ("3 diner moddhe joma dao", "deadline", "2026-12-17"),
    ("agamikal er moddhe pathao", "deadline", "2026-12-15"),
    ("by tomorrow send it", "deadline", "2026-12-15"),
    ("deadline agami shukrobar", "deadline", "2026-12-18"),
    ("শুক্রবারের মধ্যে দিতে হবে", "deadline", "ambiguous"),
    ("bikal 5tay dokan bondho", "time", "17:00"),
    ("sokal 9tay khulbe", "time", "09:00"),
    ("meeting at 5pm", "time", "17:00"),
    ("17:30 e train charbe", "time", "17:30"),
    ("5tay asbo", "time", "ambiguous"),
    ("agamikal bikal 5tay meeting", "date", "2026-12-15T17:00"),
    ("দুই দিন পরে আসব", "date", "2026-12-16"),
    ("ek soptaho pore report", "date", "2026-12-21"),
    ("2026-12-20 tarikhe delivery", "date", "2026-12-20"),
    ("20 dec 2026 payment date", "date", "2026-12-20"),
    ("deadline kobe janina", "deadline", "unresolved"),
]

# (text, state, expected status, expected proposed_state or None)
CONTEXT_CASES = [
    ("actually 450", {"amount": 500}, "resolved", {"amount": 450}),
    ("na, 600 hobe", {"amount": 500}, "resolved", {"amount": 600}),
    ("450 na 500", {"amount": 450}, "resolved", {"amount": 500}),
    ("450 na 500", {"amount": 700}, "ambiguous", None),
    ("and 2kg", {"quantity": 3, "unit": "kg", "item": "chal"},
     "resolved", {"quantity": 5, "unit": "kg", "item": "chal"}),
    ("aro 500 taka dao", {"amount": 1000}, "resolved", {"amount": 1500}),
    ("আরও ২ কেজি", {"quantity": 3, "unit": "kg"},
     "resolved", {"quantity": 5, "unit": "kg"}),
    ("and 500g", {"quantity": 3, "unit": "kg"},
     "resolved", {"quantity": 3.5, "unit": "kg"}),
    ("and 2 litre", {"quantity": 3, "unit": "kg"}, "ambiguous", None),
    ("and 2kg dal", {"quantity": 3, "unit": "kg", "item": "chal"},
     "resolved", None),
    ("eta na, lagbe na", {"amount": 500, "item": "chal"}, "resolved", {}),
    ("lagbe na eta", {"amount": 500}, "resolved", {}),
    ("cancel koro", {"amount": 500}, "resolved", {}),
    ("450 na", {"amount": 450}, "unresolved", None),
    ("actually 450", None, "unresolved", None),
    ("and 2kg", None, "unresolved", None),
    ("dam 700 koro", {"amount": 500}, "resolved", {"amount": 700}),
    ("poriman 5kg koro", {"quantity": 3, "unit": "kg"},
     "resolved", {"quantity": 5, "unit": "kg"}),
    ("2kg na 3kg", {"quantity": 2, "unit": "kg"},
     "resolved", {"quantity": 3, "unit": "kg"}),
    ("chal na dal", {"item": "chal", "quantity": 2},
     "resolved", {"item": "dal", "quantity": 2}),
    ("actually agamikal", {"date": "2026-12-14", "amount": 500},
     "resolved", {"date": "2026-12-15", "amount": 500}),
    ("আসলে ৬০০ টাকা", {"amount": 500}, "resolved", {"amount": 600}),
    ("bhul hoise, 250 hobe", {"amount": 300}, "resolved", {"amount": 250}),
    ("500 taka", {"amount": 300}, "none", None),
    ("450 500 duitai", {"amount": 300}, "ambiguous", None),
    ("quantity 4 koro", {"quantity": 2, "unit": "piece"},
     "resolved", {"quantity": 4, "unit": "piece"}),
    ("na na, 800", {"amount": 500}, "resolved", {"amount": 800}),
    ("aro 1kg chal", {"quantity": 3, "unit": "kg", "item": "chal"},
     "resolved", {"quantity": 4, "unit": "kg", "item": "chal"}),
    ("bad dao eta", {"item": "chal"}, "resolved", {}),
    ("wrong, 2kg hobe", {"quantity": 5, "unit": "kg"},
     "resolved", {"quantity": 2, "unit": "kg"}),
]


def _temporal_ok(entry, expected):
    return expected in (entry["iso"], entry["status"], entry["time"],
                        entry["datetime"])


def run_eval():
    failures = []
    intent_ok = 0
    for text, label in INTENT_CASES:
        got = classify_intent(text)
        if got["label"] == label and got["status"] == "resolved":
            intent_ok += 1
        else:
            failures.append({"head": "intent", "text": text,
                             "expected": label, "got": got})
    temporal_ok = 0
    for text, kind, expected in TEMPORAL_CASES:
        entries = [e for e in extract_temporal(text, REF)
                   if e["kind"] == kind]
        if entries and _temporal_ok(entries[0], expected):
            temporal_ok += 1
        else:
            failures.append({"head": "temporal", "text": text,
                             "expected": [kind, expected],
                             "got": extract_temporal(text, REF)})
    context_ok = 0
    for text, state, status, proposed in CONTEXT_CASES:
        got = resolve_context(text, state, REF)
        if got["status"] == status and got["proposed_state"] == proposed:
            context_ok += 1
        else:
            failures.append({"head": "context", "text": text,
                             "expected": [status, proposed], "got": got})
    return {
        "probe": "synthetic self-authored, disjoint surface templates, "
                 "cue lexemes overlap by necessity; not a real-world "
                 "accuracy claim",
        "reference_date": REF.isoformat(),
        "intent": {"correct": intent_ok, "total": len(INTENT_CASES),
                   "accuracy": round(intent_ok / len(INTENT_CASES), 4)},
        "temporal": {"correct": temporal_ok, "total": len(TEMPORAL_CASES),
                     "accuracy": round(temporal_ok / len(TEMPORAL_CASES), 4)},
        "context": {"correct": context_ok, "total": len(CONTEXT_CASES),
                    "accuracy": round(context_ok / len(CONTEXT_CASES), 4)},
        "failures": failures,
    }


def latency_and_size(repeats=20):
    texts = [t for t, _ in INTENT_CASES] + \
            [t for t, _, _ in TEMPORAL_CASES] + \
            [t for t, _, _, _ in CONTEXT_CASES]
    samples = []
    for _ in range(repeats):
        for text in texts:
            start = time.perf_counter()
            analyze(text, REF, {"amount": 500, "quantity": 3, "unit": "kg"})
            samples.append((time.perf_counter() - start) * 1000)
    samples.sort()
    here = os.path.dirname(os.path.abspath(__file__))
    runtime = ["__init__.py", "lexicon.py", "intent.py", "temporal.py",
               "context.py"]
    sizes = {name: os.path.getsize(os.path.join(here, name))
             for name in runtime + ["eval_probe.py"]}
    blob = b"".join(open(os.path.join(here, n), "rb").read()
                    for n in runtime)
    return {
        "latency_ms_per_analyze": {
            "n": len(samples),
            "p50": round(statistics.median(samples), 4),
            "p95": round(samples[int(len(samples) * 0.95)], 4),
            "mean": round(statistics.mean(samples), 4),
            "note": "Python reference on this VM, not a phone"},
        "size_bytes": {
            "per_file": sizes,
            "runtime_total": sum(sizes[n] for n in runtime),
            "lexicon_data": sizes["lexicon.py"],
            "eval_probe_not_shipped": sizes["eval_probe.py"],
            "runtime_gzip": len(gzip.compress(blob, 9))},
    }


if __name__ == "__main__":
    report = run_eval()
    report.update(latency_and_size())
    print(json.dumps(report, ensure_ascii=False, indent=2))
