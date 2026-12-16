<div align="center">

# 🪶 TinyBangla

### A tiny offline engine that understands how Bangladesh actually types.
**Bangla · Banglish · English — structured understanding in ≤2 MB, no cloud, no giant LLM.**

[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Size](https://img.shields.io/badge/shipped%20assets-1.164%20MB-green.svg)](#measured-results--and-their-limits)
[![Offline](https://img.shields.io/badge/offline-100%25-brightgreen.svg)](#why-tinybangla)
[![Languages](https://img.shields.io/badge/languages-বাংলা%20·%20Banglish%20·%20EN-orange.svg)](#demo)
[![Status](https://img.shields.io/badge/status-prototype-yellow.svg)](#status-by-capability)

[![Agentic heads](https://img.shields.io/badge/agentic%20heads-reminder%20%C2%B7%20task%20%C2%B7%20commitment%20%C2%B7%20order%20%C2%B7%20query-blue.svg)](#new-capability-agentic-understanding--reminders-tasks-commitments-orders--queries)
[![Kotlin parity](https://img.shields.io/badge/Kotlin%20parity-178%20PASS-brightgreen.svg)](#new-capability-agentic-understanding--reminders-tasks-commitments-orders--queries)
[![Size cap](https://img.shields.io/badge/size-%E2%89%A42%20MB-green.svg)](#measured-results--and-their-limits)
[![Probe](https://img.shields.io/badge/probe-100%2F24%2F20-brightgreen.svg)](#measured-results--and-their-limits)
[![Tests](https://img.shields.io/badge/tests-253%20OK-brightgreen.svg)](#measured-results--and-their-limits)

</div>

TinyBangla turns short, informal Bangla, Banglish, and English text into
**structured data an app can act on**: what the user wants, what it refers
to, which values are present, what is missing, and whether the app should
ask instead of guessing.

**Transaction understanding is the flagship capability** — personal and
small-shop money records are the first, most heavily tested head. Around
that core, TinyBangla is growing shared normalisation, deterministic extraction,
intent, temporal, and context-resolution components so the same engine can
serve reminders, orders, service requests, support messages, form filling,
and commitments — offline, on inexpensive phones.

> ⚠️ **Read the numbers honestly.** Every accuracy figure in this repo is
> on **synthetic or self-authored data only**. The flagship transaction
> heads score 99.0% (personal) / 99.6% (store) on a held-out synthetic
> test whose error *classes* informed later training data, so those are
> upper-bound-style signals, not blind or real-world claims. On
> independently phrased dev sets the shipped combination scores
> **91.7% (personal) / 73.0% (store)**, and unseen brands are weak.
> Real-world accuracy is **not** claimed anywhere here.
> See [Measured results](#measured-results--and-their-limits) and
> [EVAL.md](EVAL.md).

## New capability: agentic understanding — reminders, tasks, commitments, orders & queries

TinyBangla now understands more than transactions. The agentic heads read
short Bangla / Banglish / English messages and classify them as a
**reminder, task, commitment, order, or query** — including compound
clauses and directionality (who owes / who acts) — in both Python and
Kotlin, parity-verified, with the complete engine still **under 2 MB**
(1,163,517 B). Low-confidence or out-of-domain text abstains and asks
instead of guessing.

Latest measured results (synthetic selection/template split, **not blind,
not real-world accuracy**):

| Head | Shipped accuracy |
|---|---:|
| Reminder | **100%** (1,500/1,500) |
| Task | **100%** (1,500/1,500) |
| Commitment | **100%** (1,500/1,500) |
| Order | **100%** (1,500/1,500) |
| Query | **100%** (1,500/1,500) |
| Overall shipped hybrid | **99.0%** (8,913/9,000) |
| Candidate hybrid (weights held, not shipped) | **99.9%** (8,987/9,000) |
| Out-of-domain abstention | **94.2%** shipped / **99.1%** candidate |

Near-ceiling figures on a template/selection split show construction
coverage, not real-world accuracy; blind evaluation on real phrasing is
still pending, and candidate trained weights remain held pending owner
go-ahead + blind eval.

| Capability | Status |
|---|---|
| Reminder / task / commitment / order / query heads | **Python + Kotlin**, parity-verified (178 differential goldens PASS); CI executes `agenticContractTest` |
| Compound clauses + directionality (who owes / who acts) | Implemented in both languages; probe compound 24/24, direction 20/20 |
| Polite delivery orders (`5 kg chal pathano jabe ki?`) | Quantity-gated structural rule in Python + Kotlin; money/non-quantity forms stay query |
| Latest measured (synthetic selection split, **not blind**) | Shipped hybrid dev **8,913/9,000 (99.0%)** — reminder/task/commitment/order/query each **1,500/1,500 (100%)**, OOD abstention 1,413/1,500 (94.2%); candidate hybrid **8,987/9,000 (99.9%)**, OOD 1,487/1,500 (99.1%); probe 100/24/20; Python suite 253 OK. Template/selection split — near-ceiling here is construction coverage, not real-world accuracy |
| Candidate trained weights | **Not shipped / not embedded** — held pending owner go-ahead + blind eval; transaction shipped weights unchanged |
| Complete assets | **1,163,517 B (~1.164 MB)**, under 2 MB (≤2 MB hard cap); no quality compromise, especially for BASE use cases |

Independently verified: Gemini verified `ccce96db` —
CI run 49762022748 GREEN including Kotlin `agenticContractTest`,
253 Python tests OK, taxonomy 14/14, probe 100/24/20. Her precision
watch flags (bare “heads up” FYI notices; passive “consider … be/been
done”) are open follow-ups, not yet fixed.

## Demo

### Flagship: transactions

| You type | Mode | Structured output |
|---|---|---|
| `Ammur osudh 450 taka` | Personal | `{intent: expense, category: health, person: Ammu, amount: 450}` |
| `Arif ke bkash e 200 pathailam` | Personal | `{intent: transfer, category: transfer, person: Arif, account: bKash, amount: 200}` |
| `Bajar theke mach 800 taka` | Personal | `{intent: expense, category: groceries, item: mach, amount: 800}` |
| `Dokane 10 ta shirt bikri 5000 taka` | Store | `{intent: sell, category: clothing, item: shirt, quantity: 10, amount: 5000}` |
| `Customer baki 1200 taka` | Store | `{intent: due, amount: 1200, needs_confirmation: customer_name}` |

Personal and Store are separate heads selected by explicit app context;
records never mix. Amounts, quantities, dates, and entities come from
deterministic extraction — **the model never invents money**. Anything
low-confidence or ambiguous asks for confirmation instead of silently
recording. In particular, **Store mode must not auto-record** at the
legacy confidence threshold: no threshold reaches 95% precision on
independently phrased store dev data
([docs/NORMALISATION-CALIBRATION.md](docs/NORMALISATION-CALIBRATION.md)).

### Beyond transactions (prototype heads)

| You type | Component | Structured output |
|---|---|---|
| `agamikal bikal 5tay` | Temporal | `{date: 2026-12-15, time: 17:00}` (app supplies the reference date) |
| `na, 450 hobe` | Context | `{op: replace, slot: amount, old: 500, new: 450}` against app-supplied state |
| `ei mashe bajar e koto gelo?` | Intent + temporal | `{intent: question, period: this_month (approximate — ask, don't fabricate a date)}` |

Shared intent/context heads remain a Python reference prototype with a
self-authored regression probe ([docs/SHARED-HEADS.md](docs/SHARED-HEADS.md));
the shared temporal component is ported to Kotlin as part of the agentic
heads below. Agentic heads (reminder / task / commitment / order / query,
compound clauses, directionality) are implemented in **both Python and
Kotlin** with parity tests executed in CI
([docs/AGENTIC-HEADS.md](docs/AGENTIC-HEADS.md)).

## Status by capability

| Capability | Status |
|---|---|
| Transaction intent + category (Personal v5 + selective lexicon, Store v3) | **Shipped weights** (release assets), Kotlin inference verified |
| Deterministic extraction: amount, quantity, date, person, account, brand, unknown/ambiguous states | Implemented + tested in Python and Kotlin (parity-verified, opt-in APIs; brand lexicon host-injected) |
| Bangla/Banglish normalisation v2 + calibration/abstention states | Implemented + tested in Python and Kotlin (parity-verified, opt-in APIs; brand lexicon host-injected) |
| Canonical category taxonomy (`cat.*`, 26 categories, 733 aliases) | Implemented; heads do not emit canonical IDs yet |
| Intent / temporal / context shared heads | Python reference + size-counted; temporal component ported to Kotlin (`AgenticTemporal.kt`), intent/context Kotlin port pending |
| Agentic heads: reminder / task / commitment / order / query, compound clauses + directionality | **Python + Kotlin parity ported** (178 goldens PASS, CI `agenticContractTest`); candidate trained weights not shipped/embedded, held pending owner go-ahead + blind eval ([docs/AGENTIC-HEADS.md](docs/AGENTIC-HEADS.md)) |
| Store v7 head (dev 83.6%, held-out 87.1%) | Candidate only — not shipped, owner decision pending |
| On-device personal learning from explicit corrections | Kotlin core implemented + contract-tested |
| Community correction-improvement pipeline | Proposed only — not launched, no server, no telemetry in this repo |

## Why TinyBangla?

- 📱 **Runs on any phone** — hashed character n-grams + linear classifiers,
  int8 weights, no GPU/NPU, no native ML runtime. Complete shipped assets
  are **1,163,517 B** (TMDL v2 lossless weights + shared/agentic heads +
  lexicon + typo table), well under 2 MB.
- 🔒 **Private by design** — inference is fully on-device; user text never
  leaves the phone. This repo contains no server, upload code, or telemetry.
- 🌐 **Built for how Bangladesh types** — Bangla script, Banglish spelling
  variants, and English in one engine, including mixed-language input,
  Bangla numerals, lakh/crore amounts, and attached forms like `500taka`.
- 🧩 **Shared core, small heads** — normalisation, features, extraction,
  taxonomy, and abstention are reusable; each capability adds a lightweight
  head instead of a new model.
- 🙋 **Abstains instead of hallucinating** — understood / partially
  understood / ambiguous / unknown / needs-clarification are first-class
  outputs. An incorrect financial record is worse than a question.

## How it works

```mermaid
flowchart LR
    A["User text<br/>বাংলা · Banglish · EN"] --> B["Normalisation<br/>digits · spelling · amounts"]
    B --> C["Shared features<br/>hashed char n-grams"]
    C --> D["Transaction heads<br/>Personal / Store"]
    C --> E["Prototype heads<br/>intent · temporal · context"]
    B --> F["Deterministic extraction<br/>amount · date · entity"]
    B --> L["Lexicon + taxonomy<br/>canonical categories"]
    D --> G["Confidence + abstention"]
    E --> G
    F --> G
    L --> G
    G -->|understood| H["Structured output"]
    G -->|ambiguous / unknown| I["Ask the user"]
```

Character n-grams plus word unigrams/bigrams are hashed into a fixed
space; per-mode logistic-regression heads predict intent and category,
decoded jointly with an intent↔category compatibility mask. Weights are
int8-quantized. A curated brand/item lexicon (437 entries, 17,795 variants incl.
misspellings, ~354 KB) may override the
personal category **only when model category probability is below 0.85**;
ambiguous names abstain. Categories resolve to stable canonical IDs
(`cat.*`) — *soft drink / drink / beverage / কোমল পানীয়* are one category,
and no new category is created without similarity checking plus explicit
user confirmation. See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and
[MODEL-CARD.md](MODEL-CARD.md).

## Measured results — and their limits

Flagship transaction heads, held-out synthetic test split by **template
family** (test phrasings disjoint from train phrasings). Full history and
methods: [EVAL.md](EVAL.md), [docs/BASELINE.md](docs/BASELINE.md).

| Mode (shipped combination) | Combined intent+category | EN | বাংলা | Banglish |
|---|---:|---:|---:|---:|
| Personal — v5 + selective lexicon | **99.0%** (n=7,200) | 99.6%¹ | 97.5%¹ | 98.8%¹ |
| Store — v3 | **99.6%** (n=9,450) | 98.9% | 99.9% | 100.0% |

¹ Personal per-language figures are the v5 model alone; the combined
figure is the hybrid (model + selective lexicon override).

- **Size: complete candidate assets 1,163,517 B** — under 2 MB
  (`python3 size_manifest.py`), via lossless TMDL v2 weights
  (636,723 B) + shared/agentic heads + lexicon (353,802 B) + typo table
  (72,035 B) + taxonomy/labels. Store v7 remains
  candidate-only behind the blind-eval gate (docs/BLIND-EVAL-DESIGN.md).
- **Independent dev phrasing families: Personal 91.7%, Store 73.0%**
  combined. Note the store dev figure is from the v5 head; the shipped
  store test head is v3 (dev 71.0%). Same-head reporting is mandatory for
  every future comparison.
- **Store v7 candidate** (not shipped): dev **83.6%**, held-out direction
  **87.1%**, final synthetic test 99.05%. Unseen-synonym accuracy is flat
  at ~69% across v6/v7/v8 — synthetic templates teach constructions, not
  vocabulary. That is the current plateau
  ([docs/PLATEAU.md](docs/PLATEAU.md)).
- **Unseen brands/items are weak:** 12.5% for a bare unseen brand with no
  generic cue word (earlier v2 slice, shown as a generalisation warning).
  Unknown brands must trigger confirmation, never a confident guess.
- **Shared-heads probe:** intent 80/80, temporal 40/40, context 30/30 on
  a self-authored regression set — construction checks, not held-out or
  real-world evidence.
- **Agentic heads (2026-12-16):** probe single 100/100, compound 24/24,
  direction 20/20 (self-authored regression set). On the synthetic
  **selection** dev split (not blind): shipped hybrid **8,913/9,000 (99.0%)** with all five labels
  (reminder/task/commitment/order/query) at **1,500/1,500 (100%)**,
  candidate hybrid **8,987/9,000 (99.9%)**, OOD abstention 1,413/1,500
  (94.2%) shipped / 1,487/1,500 (99.1%) candidate. Python suite 253 OK;
  Kotlin parity 178 PASS,
  executed in CI as `agenticContractTest`. Candidate trained weights are
  **not shipped or embedded** — held pending owner go-ahead + blind eval;
  transaction shipped weights are unchanged
  ([docs/AGENTIC-HEADS.md](docs/AGENTIC-HEADS.md)).
- **Synthetic ceiling:** all training/evaluation data is generated
  templates × lexicon; no user data. Training expansion from iteration 3
  was informed by earlier test *error classes* (not copied rows), and
  some thresholds were tuned on dev. A fresh blind set and a consented,
  anonymised real-world set are required before any real-world claim.

**Bottom line:** maximum practical Bangla understanding per megabyte,
with the limits stated at the same prominence as the headline.

## Kotlin module

Pure-Kotlin, zero-ML-runtime inference in [`kotlin/`](kotlin/README.md):
TMDL v1 int8 weights (Personal v5, Store v3 — distributed as release
assets, checksums in [CHECKSUMS.sha256](CHECKSUMS.sha256)), exact feature
hashing, joint decode, confidence/margin, and on-device personal learning
from explicit corrections only. Taxonomy consultant, confidence gate, and
community-anonymiser stub live in
[`kotlin-extras/`](kotlin-extras/README.md); Android wiring notes in
[`kotlin/ANDROID_ADAPTER.md`](kotlin/ANDROID_ADAPTER.md).

Normalisation v2, deterministic extraction, the calibration/abstention
state machine, and the **agentic heads** (`AgenticHeads.kt`,
`AgenticLexicon.kt`, `AgenticModel.kt`, `AgenticClauses.kt`,
`AgenticTemporal.kt`) are ported to the Kotlin core as additive, opt-in
APIs — `TinyModel.predict` itself is unchanged, and the brand lexicon
data is host-injected rather than embedded. Verified by execution:
Kotlin core + extras compile, agentic differential parity **178 PASS**
(probe 100/24/20 + edge cases), and CI executes `agenticContractTest`
([docs/KOTLIN-PARITY.md](docs/KOTLIN-PARITY.md),
[docs/AGENTIC-HEADS.md](docs/AGENTIC-HEADS.md)). Shared intent/context
heads are not yet ported to Kotlin. No physical-device claim is made.

## Quickstart

```bash
pip install -r requirements.txt               # numpy + scipy; rest is stdlib
./fetch_weights.sh                            # download v0.1.0 release weights,
                                              # verified vs CHECKSUMS.sha256
python3 -m unittest discover -s tests -v      # Python test suite
python3 -m unittest discover -s taxonomy -v   # taxonomy tests (14)
python3 size_manifest.py                      # shipped-asset size check
python3 -m experiments.train_v5               # retrain personal v5 (+ store v5)
python3 -m experiments.train_v3               # retrain store v3 (shipped store head)
python3 -m experiments.eval_v6b               # selective-lexicon hybrid evaluation
cd kotlin && ./gradlew compileKotlin compileTestKotlin  # Kotlin core + extras
```

Binary weights are release assets, not git-tree files; without them,
weight-dependent tests skip cleanly and `size_manifest.py` reports
SKIPPED (budget not verified; `--strict` fails instead). Historical
training/eval scripts live in [`experiments/`](experiments/README.md).
Dataset generation:
[docs/DATASET.md](docs/DATASET.md). Evaluation protocol: [EVAL.md](EVAL.md).

## Transaction regression gate

Expansion beyond transactions is additive only. Every model,
normalisation, lexicon, taxonomy, or shared-core change must report the
protected transaction metrics against the recorded baseline before merge
or release: personal synthetic **99.0%** / dev **91.7%**, store synthetic
**99.6%** / dev **73.0%** (same-head), direction-adversarial and
hard-case slices, spelling slices, calibration, abstention behaviour,
and shipped size **≤2 MB complete artifact**. A regression in any
protected metric blocks the change unless the owner explicitly approves
a documented trade-off. New capabilities use separate lightweight heads
where practical and never silently alter the transaction heads.

## Community model — disclosure

TinyBangla is intended to improve from the corrections of the people who use
it. That intention is disclosed plainly, before any of it ships:

- **This repo is Apache-2.0** ([LICENSE](LICENSE)), including release
  weights. Anyone may use, fork, and modify it, including removing any
  improvement pipeline.
- **Official builds** are *proposed* as a community model: using them
  would require permission for anonymised correction patterns (pattern +
  corrected label only; names, amounts, accounts, dates, and locations
  stripped on-device) to be uploaded to improve the model for everyone.
  This is a product-terms proposal, **not launched and not yet legally
  reviewed**; counsel and app-store policy review are required first.
- **Real alternatives must exist**: bring-your-own-key and manual entry,
  with declining as prominent as accepting and changeable anytime.
- **Nothing is collected today**: no server, no upload code, no telemetry
  in this repository.


## Contributing

Issues and PRs welcome — especially **real phrasing examples** in Bangla
and Banglish (remove personal/financial details first), spelling
variants, lexicon entries, and failure cases. Read
[CONTRIBUTING.md](CONTRIBUTING.md): no personal data, no tuning on the
test set, disclose any dev-set tuning, report numbers honestly.

## Licence

[Apache-2.0](LICENSE) — free for personal, open-source, and commercial
use. The community-model disclosure above concerns proposed
official-build terms only; it does not restrict Apache-2.0 rights.

---

<div align="center">

If a few-megabyte engine that understands how Bangladesh actually types
is useful to you, a ⭐ helps others find it.

</div>
