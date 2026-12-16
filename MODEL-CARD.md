---
language:
  - bn
  - en
license: apache-2.0
tags:
  - bangla
  - banglish
  - structured-understanding
  - text-classification
  - information-extraction
  - on-device
  - offline
  - int8
  - transaction-parsing
model-index:
  - name: TinyBangla flagship transaction heads (prototype)
    results:
      - task:
          type: text-classification
          name: Intent + category (combined), personal mode, hybrid
        dataset:
          type: synthetic-held-out-test
          name: Synthetic template-family held-out test (personal, n=7200)
        metrics:
          - type: accuracy
            value: 0.990
            name: Combined intent+category accuracy (synthetic test)
      - task:
          type: text-classification
          name: Intent + category (combined), store mode
        dataset:
          type: synthetic-held-out-test
          name: Synthetic template-family held-out test (store, n=9450)
        metrics:
          - type: accuracy
            value: 0.996
            name: Combined intent+category accuracy (synthetic test)
---

# Model Card — TinyBangla (prototype)

> ⚠️ **Synthetic / self-authored data only.** All metrics below are
> measured on generated data. They are not a real-world accuracy claim.
> On independently phrased dev sets the shipped transaction combination
> scores 91.7% (personal) / 71.0% (store, shipped v3 head; v5 head 73.0%) combined, and unseen brands
> are weak. Agentic heads score 63.3% on agent-authored pseudo-blind
> held-out phrasing (round 2 final; not real-user blind). Read
> [Limitations](#limitations) before use.

## What TinyBangla is

TinyBangla is a **lightweight offline structured-understanding engine for
Bangla, Banglish (Roman-script Bangla), and English**: it converts short
informal text into structured fields — intent, category, entities,
amounts, dates, missing information, and an explicit
understood/ambiguous/unknown decision — within a **≤2 MB shipped
artifact**, with no cloud dependency and no large language model.

**Transaction understanding is the flagship capability** and the only
capability with shipped weights. The surrounding components are at
different maturity levels and must not be conflated:

| Component | Status |
|---|---|
| Transaction heads: Personal v5 + selective lexicon; Store v3 | Shipped weights (release assets); Kotlin inference compile- and parity-verified |
| Deterministic extraction (amount/quantity/date/person/account/brand, unknown states) | Python + Kotlin implemented, parity-tested (opt-in; brand lexicon host-injected) |
| Normalisation v2; calibration/abstention state machine | Python + Kotlin implemented, parity-tested (opt-in; brand lexicon host-injected) |
| Canonical taxonomy (`cat.*`, 26 categories, 733 aliases) | Implemented; heads do not emit canonical IDs yet |
| Intent / temporal / context shared heads | Python prototype; self-authored regression probe; temporal component ported to Kotlin (`AgenticTemporal.kt`), intent/context Kotlin port pending |
| Agentic heads: reminder / task / commitment / order / query, compound clauses + directionality | **Python + Kotlin parity ported** (192 goldens PASS, CI executes `agenticContractTest`); candidate trained weights not shipped/embedded, held pending owner go-ahead + blind eval |
| Store v7 head | Candidate only (dev 83.6%, held-out 87.1%); not shipped |
| On-device personal learning (explicit corrections only) | Kotlin core implemented + contract-tested |
| Community correction-improvement pipeline | Proposed only; not launched; no server/telemetry in repo |

## Model details (flagship heads)

- **Architecture:** Hashed character n-grams + word unigrams/bigrams →
  logistic regression, one intent head and one category head per mode
  (Personal / Store), joint decoding with an intent↔category
  compatibility mask, int8-quantized weights. Personal mode adds a
  curated brand/item lexicon (~50 KB) with a *selective* override: it may
  replace the category only when model category probability is below
  0.85; ambiguous names abstain.
- **Slots are not predicted.** Amounts, quantities, dates, accounts, and
  person names are extracted by deterministic rules with
  resolved/ambiguous/unresolved/unseen/none statuses. The model never
  invents money.
- **Mode is explicit context.** The host app passes Personal or Store;
  the model never guesses the mode, and records never mix between modes.
- **Size:** complete assets **1,170,012 B** (TMDL v2 weights +
  shared/agentic heads + minified labels/lexicon/taxonomy + typo table),
  under the 2 MB hard cap by 829,988 B; no quality compromise, especially for BASE use cases (`size_manifest.py`). Unported Python
  layers are reported separately in the manifest. No GPU/NPU or ML
  runtime is required.
- **Confidence gate required.** Low-confidence or ambiguous output must
  be confirmed by the user. **Store mode must not auto-record** at the
  legacy 0.90 threshold — no threshold reaches 95% precision on
  independently phrased store dev data.
- **Kotlin module:** pure Kotlin, zero ML runtime; core + extras compile,
  Python parity verified (`docs/KOTLIN-PARITY.md`). Normalisation v2,
  extraction, calibration states, and the agentic heads are ported as
  additive opt-in APIs; agentic differential parity is **192 PASS** and
  CI executes `agenticContractTest`. Shared intent/context heads are not
  yet ported to Kotlin. No physical-device claim.
- **Licence:** Apache-2.0 (see `LICENSE`), including release weights.

## Intended use

- On-device structured understanding of short Bangla/Banglish/English
  text, flagship use: personal-finance and small-shop transaction
  recording with a confirmation step for low-confidence predictions.
- Building blocks for reminders, orders, service requests, support
  triage, form filling, and commitment capture — as those heads mature
  past prototype status.
- Research/prototyping on low-resource-language, tiny-model,
  offline-first language understanding.

## Out of scope

- Silent auto-recording of financial transactions without a confidence
  gate and user confirmation; any Store-mode auto-record at current
  calibration.
- Use as a general Bangla/Banglish language model, translator, or
  chatbot. TinyBangla classifies and extracts; it does not generate text.
- Credit scoring, lending decisions, tax filing, or any regulated
  financial decision.
- Children: any future correction-donation feature must be adult-only.

## Training data

- **Synthetic only; no user data.** Templates × lexicon × amounts /
  accounts / people, with spelling noise and mixed-language items,
  balanced across English / Bangla / Banglish. See `docs/DATASET.md`.
- Personal v5 train: 233,979 rows. Store v3 train: 87,729 rows.
- Split by template family: held-out test phrasings are disjoint from
  train phrasings (personal test n=7,200; store test n=9,450).
- **Honesty notes:** from iteration 3 onward, training-data expansion was
  informed by earlier test *error classes* (constructions, not copied
  rows), so test scores are not a fully blind estimate. Joint-decoding
  alpha and the lexicon-override threshold were tuned on dev sets,
  disclosed in `EVAL.md`. Dev/held-out/unseen slices used for candidate
  selection are validation data, not blind data.

## Evaluation

Flagship heads, held-out synthetic test (template-family split),
combined intent+category accuracy:

| Mode | Combined | EN | বাংলা | Banglish |
|---|---:|---:|---:|---:|
| Personal v5 + selective lexicon | **99.0%** | 99.6%¹ | 97.5%¹ | 98.8%¹ |
| Store v3 | **99.6%** | 98.9% | 99.9% | 100.0% |

¹ Model-only per-language figures; combined is the hybrid.

- Independent dev phrasing families: **Personal 91.7%, Store 73.0%**
  combined (store dev from v5 head; shipped store v3 dev is 71.0% —
  same-head reporting is mandatory).
- Store v7 candidate (not shipped): dev 83.6%, held-out direction
  87.1%, final synthetic test 99.05%; unseen synonyms flat ~69% across
  v6/v7/v8. See `docs/PLATEAU.md`.
- Shared-heads probe: intent 80/80, temporal 40/40, context 30/30 —
  self-authored regression set, not held-out evidence.
- Agentic heads (2026-12-16): probe 100/24/20; synthetic **selection**
  dev split (not blind) shipped hybrid **8,913/9,000 (99.0%)**, all five
  labels (reminder/task/commitment/order/query) **1,500/1,500 (100%)**,
  OOD abstention 1,413/1,500 (94.2%); candidate hybrid
  **8,987/9,000 (99.9%)**, OOD 1,487/1,500 (99.1%); Python suite 260 OK;
  Kotlin parity 192 PASS. Template/selection split — near-ceiling is
  construction coverage, not real-world accuracy.
- Agentic pseudo-blind held-out (2026-12-16, agent-authored unseen
  phrasing, frozen + hashed before eval, n=180/round; **not real-user
  blind**): round 1 agentic 40.8% → 86.7% after morphology fixes,
  false-accepts 5/120 → 0/120, OOD/ambiguous correctly asked 21/24;
  fresh round 2 55.8% untouched (4 false-accepts) → 63.3% after a
  small general batch (final no longer untouched), per-label reminder
  75.0% / task 45.8% / commitment 62.5% / order 45.8% / query 87.5%,
  OOD asked 9/24. See `docs/PSEUDO-BLIND-EVAL.md`. Candidate trained
  weights are not shipped/embedded; transaction shipped weights
  unchanged.
- Full history, confusions, calibration, and methods: `EVAL.md`,
  `docs/BASELINE.md`. Extraction accuracy is measured separately in
  `docs/EXTRACTION.md` and is not included in the figures above.

## Limitations

- **Dev generalisation gap** is the honest frontier, especially store
  direction semantics (sell / due / payment_received) on new phrasings.
  Confidence does not reliably transfer to new store phrasings.
- **Unseen brands/items are weak** (12.5% bare unseen brand on an
  earlier v2 slice). Unknown entities must trigger confirmation.
- **Synthetic ceiling:** templates understate real diversity (dialects,
  abbreviations, code-switching, voice-to-text errors). Pseudo-blind
  agent-authored held-out agentic accuracy is 63.3% (round 2 final);
  real-world accuracy is unknown until a consented, anonymised
  real-world set exists. Bag-of-ngrams + synthetic templates has plateaued; further
  gains need real phrasing, feature/model changes for
  negation/future/roles, or taxonomy splits.
- **Candidate weights are not shipped.** Agentic-head code is in Python
  and Kotlin, but the candidate trained weights are held pending owner
  go-ahead + blind eval, and shared intent/context heads remain Python
  prototype. Cue-lexicon coverage is a ceiling and abstention is the
  designed failure mode.
- **Category granularity:** canonical taxonomy exists, but heads still
  emit legacy labels until retrained on canonical IDs.
- **Size:** complete assets 1,170,012 B, headroom 829,988 B under the
  2 MB hard cap.

## Privacy and community-model disclosure

- Inference is fully on-device; this repo contains no server, upload
  code, or telemetry, and collects nothing.
- Official builds are *proposed* as a community model: using them would
  require permission to upload anonymised correction patterns (pattern +
  corrected label only; names/amounts/accounts/dates stripped on-device)
  to improve the model for everyone, with bring-your-own-key/manual
  alternatives and decline given equal prominence. This is **not
  launched and not yet legally reviewed**; counsel review is required
  first. The Apache-2.0 code and release weights may be forked and any
  pipeline removed. Summary: `README.md`.

## Versioning

Prototype, pre-1.0. Weights, lexicon, taxonomy, and head interfaces will
change. Pin exact release assets and record their checksums
(`CHECKSUMS.sha256`) if you build on this; do not assume label stability
until a tagged release declares it.
