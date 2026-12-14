<div align="center">

# 🪶 TinyB

### Record money by typing how you actually talk.
**English · বাংলা · Banglish — offline, on any phone, in a few megabytes.**

[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Model size](https://img.shields.io/badge/model-4.94%20MB%20%2B%2050%20KB%20lexicon-green.svg)](#measured-results--and-their-limits)
[![Offline](https://img.shields.io/badge/offline-100%25-brightgreen.svg)](#why-tiny)
[![Languages](https://img.shields.io/badge/languages-EN%20·%20বাংলা%20·%20Banglish-orange.svg)](#demo)
[![Status](https://img.shields.io/badge/status-prototype-yellow.svg)](#roadmap)

</div>

> Type `rickshaw 80 taka`, `বাজারে ৫০০ টাকা খরচ`, or `spent 250 on lunch` —
> get a structured transaction. No cloud. No account. No giant LLM.

> ⚠️ **Read the numbers honestly.** Every accuracy figure below is on
> **synthetic data only**. The headline test scores (99.0% / 99.6%) come from
> a held-out synthetic test whose error *classes* informed later training
> data, so they are an upper-bound-style signal, not a blind or real-world
> claim. On independently phrased dev sets the same system scores
> **91.7% (personal) / 73.0% (store)**, and unseen brands are weak.
> Real-world accuracy is **not** claimed anywhere in this repo.
> See [Measured results — and their limits](#measured-results--and-their-limits)
> and [EVAL.md](EVAL.md).

## Demo

| You type | Mode | Structured output |
|---|---|---|
| `Ammur osudh 450 taka` | Personal | `{intent: expense, category: health, person: Ammu, amount: 450}` |
| `Arif ke bkash e 200 pathailam` | Personal | `{intent: transfer, category: transfer, person: Arif, account: bKash, amount: 200}` |
| `Bajar theke mach 800 taka` | Personal | `{intent: expense, category: groceries, item: mach, amount: 800}` |
| `Dokane 10 ta shirt bikri 5000 taka` | Store | `{intent: sell, category: clothing, item: shirt, quantity: 10, amount: 5000}` |
| `Customer baki 1200 taka` | Store | `{intent: due, amount: 1200, needs_confirmation: customer_name}` |

Amounts and dates are extracted by deterministic rules — **the model never
invents money**. Low-confidence predictions ask for confirmation instead of
silently recording.

## Why tiny?

- 📱 **Runs on any phone** — hashed character n-grams + linear classifier,
  int8 weights, no GPU/NPU, no native ML runtime required.
- 🔒 **Private by design** — inference is fully on-device; financial text
  never leaves the phone. (The proposed community-improvement pipeline is
  separate, disclosed below, and not shipped yet.)
- 🌐 **Built for how Bangladesh types** — Bangla script, Banglish spelling
  variants, and English in one model, including mixed-language input.
- 🏪 **Two modes, never mixed** — Personal and Store are separate heads.
  The app passes the mode as context; a shop sale can never land in
  personal records, and vice versa.
- 🌱 **Learns from corrections** (roadmap) — on-device personalisation from
  explicit user fixes only, never from its own predictions.

## How it works

```mermaid
flowchart LR
    A["User text<br/>EN · বাংলা · Banglish"] --> B["Normalize<br/>digits · case · spelling · noise"]
    B --> C{"Mode context"}
    C -->|Personal| D["Personal head v5<br/>intent + category"]
    C -->|Store| E["Store head v3<br/>intent + category"]
    B --> L["Brand/item lexicon<br/>selective override"]
    B --> F["Rule parser<br/>amount · date · account"]
    D --> G["Confidence gate"]
    E --> G
    L --> G
    F --> G
    G -->|confident| H["Structured transaction"]
    G -->|unsure / ambiguous| I["Ask user to confirm"]
```

Character n-grams plus word unigrams/bigrams are hashed into a fixed space;
two logistic-regression heads per mode predict intent and category, decoded
jointly with an intent↔category compatibility mask. Weights are
int8-quantized for shipping. On the personal side, a curated brand/item
lexicon (~50 KB) may override the category **only when the model's category
probability is below 0.85** (threshold tuned on dev data, not the test set);
ambiguous names (e.g. a conglomerate with no product word) abstain and ask
the user. See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and
[MODEL-CARD.md](MODEL-CARD.md).

## Measured results — and their limits

Best current combination, held-out synthetic test split by **template
family** (test phrasings disjoint from train phrasings). Full iteration
history, confusions, and methods: [EVAL.md](EVAL.md).

| Mode (best combo) | Intent | Category | Combined (intent+category) | EN | বাংলা | Banglish |
|---|---|---|---|---|---|---|
| Personal — v5 + selective lexicon (hybrid) | 99.0%¹ | 98.6%¹ | **99.0%** | 99.6%¹ | 97.5%¹ | 98.8%¹ |
| Store — v3 | 99.6% | 99.9% | **99.6%** | 98.9% | 99.9% | 100.0% |

¹ Personal per-field and per-language figures are the v5 model alone;
the 99.0% combined is the hybrid (model + selective lexicon override,
91 overrides on the test set).

- **Weighted combined across both modes: 99.3%** (personal test n=7,200;
  store test n=9,450).
- **Size: 4.94 MB int8 raw weights** (personal head 2.24 MB + store head
  2.70 MB) **+ ~50 KB lexicon** ≈ 4.99 MB total deployment budget.
  Compressed `.npz` files are smaller; raw is the honest number.
- Coverage at ≥99% precision on this test: personal 99.0%, store 100% —
  i.e. almost everything could auto-record *on this synthetic test*.
  That coverage does **not** transfer to new phrasing families (below),
  so the confidence gate and confirmation card stay mandatory.

### The limits (same prominence as the headline)

| Check | Result | What it means |
|---|---|---|
| Independent dev phrasing families | Personal **91.7%**, Store **73.0%** combined | New ways of saying things are the real frontier — store intent especially (sell / due / payment overlap). Dev store figure is from v5; the best store *test* head is v3. |
| Hard-case slice (adversarial contexts) | 91.3% model-only; 89.4% with selective lexicon | The lexicon helps overall but still hurts some bazar/medicine-bill contexts. Ship selective, keep monitoring. |
| Unseen brands/items | Weak: 50.0% hybrid overall (n=96), **12.5% bare brand** with no generic cue word, 87.5% with a cue word² | A brand the model and lexicon have never seen, typed alone, will usually be wrong. It must ask, not guess. |
| Spelling noise (personal v5) | Light 98.5% · medium 98.0% · heavy 97.4% | Robust to typos within known phrasing families. |
| Synthetic caveat | All data is generated templates × lexicon; no user data | Training expansion from iteration 3 onward was informed by earlier test *error classes* (not copied rows), and one hyperparameter was tuned on dev. These numbers are **not** a blind estimate and **not** a real-world accuracy claim. A fresh blind set and a consented, anonymised real-world set are required before claiming 99% in the wild. |

² Unseen-brand slice measured against the earlier v2 personal model +
lexicon ([lexicon/REPORT.md](lexicon/REPORT.md)); it is shown as a
generalisation warning, not as a v5 score.

**Bottom line:** 99% raw combined is reached on the held-out synthetic
test by the hybrid system. 99% on unseen real phrasing is not — dev
personal 91.7% and dev store 73.0% are the honest current frontier.

## Canonical taxonomy

Categories resolve to stable canonical IDs (`cat.*`), never free-text
labels the model invents. `taxonomy/` ships 26 canonical categories with
733 English/Bangla/Banglish aliases, a similarity check, and a
proposal/merge workflow that **requires explicit user confirmation**
before any new category is created or merged — so *soft drink / drink /
beverage / কোমল পানীয়* are one category (`cat.beverage`), and
*bazar/bajar/বাজার* and *osudh/ঔষধ/medicine* each collapse to one ID.
14/14 taxonomy tests pass. Honest limit: the model heads do not emit
canonical IDs yet — an interim legacy-label mapping is provided, and
retraining heads on canonical IDs is on the roadmap.
See [taxonomy/REPORT.md](taxonomy/REPORT.md).

## Kotlin module

Pure-Kotlin, zero-ML-runtime inference in [`kotlin/`](kotlin/README.md):
TMDL v1 int8 weights (`personal_v5.bin`, `store_v3.bin`, byte-identical to
the Python npz), exact feature hashing, joint intent+category decode,
confidence/margin, on-device personal learning from explicit corrections
only, personal lexicon, reset/export state. Taxonomy consultant,
confidence/ambiguity gate, and community anonymiser+queue stub in
[`kotlin-extras/`](kotlin-extras/README.md). Android wiring notes:
[`kotlin/ANDROID_ADAPTER.md`](kotlin/ANDROID_ADAPTER.md).

Honest status: Python parity tests pass (weights, features, predictions,
confidences identical); Kotlin contract tests are written but **not yet
compiled/run** — no JDK/Kotlin compiler on the build VM. First Gradle/JDK
build must confirm before release claims.

## Community model — disclosure

This project is intended to improve from the corrections of the people
who use it. That intention is disclosed here, plainly, before any of it
ships:

- **Code in this repo is Apache-2.0; binary weights are pending release-asset upload and, when published, are Apache-2.0** (see [LICENSE](LICENSE)).
  Anyone may use, fork, and modify them, including removing any
  improvement pipeline. The licence grants that right; nothing below
  takes it away.
- **Official builds** (the maintainer's app distribution) are *proposed*
  to be offered as a **community model**: using the official build would
  require permission for anonymised correction patterns to be queued
  on-device and uploaded to improve the model for everyone. This is a
  product-terms proposal, **not yet launched and not yet legally
  reviewed** — counsel review is required before launch, including
  consent validity and app-store policy.
- **Real alternatives must exist**: bring-your-own-key (BYOK) and manual
  entry are intended as genuine choices, and declining must be as
  prominent as accepting, changeable anytime in Settings. Separate
  toggles are planned for (a) enabling the on-device model and
  (b) donating anonymised corrections.
- **What would be donated** (design target): correction *patterns* plus
  the corrected intent/category only — names, amounts, account numbers,
  phone numbers, dates, and locations stripped on-device before upload,
  with payloads containing digits/names rejected. See
  [PRIVACY-COMPLIANCE.md](PRIVACY-COMPLIANCE.md) for the full design and
  its open legal questions. Nothing is collected by this repo today:
  there is no server, no upload code, and no telemetry here.

If the community terms are ever adopted, they will be stated in the app
before first use — not buried in this README.

## Quickstart (Python reference)

Retrain / re-evaluate the current best combination:

```bash
python3 train_v5.py    # personal v5 (+ store v5) heads, int8 export
python3 train_v3.py    # store v3 head (best store test score)
python3 eval_v6b.py    # selective-lexicon hybrid evaluation
python3 -m unittest discover -s taxonomy -v   # taxonomy tests (14)
```

Dataset generation and splitting: [docs/DATASET.md](docs/DATASET.md).
Evaluation protocol and every iteration's numbers: [EVAL.md](EVAL.md).
Model details, intended use, and limitations: [MODEL-CARD.md](MODEL-CARD.md).

## Roadmap

- [x] Synthetic trilingual dataset, template-family held-out split
- [x] Personal + Store heads, int8 export, honest evaluation ([EVAL.md](EVAL.md))
- [x] Brand/item lexicon with selective override + ambiguous-name abstention
- [x] Spelling-noise augmentation and robustness slices
- [x] Hard-case slice (adversarial contexts) with monitoring
- [x] Canonical category taxonomy (`cat.*` IDs, confirmation-gated proposals)
- [x] Tiny-encoder comparison pilot at equal size budget (`exp_transformer/`)
- [x] Privacy/compliance design for correction donation ([PRIVACY-COMPLIANCE.md](PRIVACY-COMPLIANCE.md))
- [x] Model card, contributing guide, publish checklist
- [x] Kotlin inference module (pure Kotlin, zero ML runtime) + Python parity tests (Kotlin compile pending JDK)
- [ ] Retrain heads to emit canonical taxonomy IDs directly
- [ ] Store-mode generalisation: close the 73.0% dev gap
- [x] On-device learning from explicit corrections (Kotlin, compile pending)
- [ ] Community-improvement pipeline in official builds (counsel review first)
- [ ] Fresh blind template family + real-world (consented, anonymised) evaluation set
- [ ] Hugging Face model card + release weights

## Transaction regression gate

TinyB may expand beyond transactions only if transaction reliability does
not regress. Every model, normalisation, lexicon, taxonomy, or shared-core
change must be compared with the recorded baseline before merge or release:

- Personal synthetic combined accuracy: **99.0%**; independent dev:
  **91.7%**.
- Store synthetic combined accuracy: **99.6%**; independent dev:
  **73.0%**.
- Transaction-direction adversarial cases, hard-case slice, spelling
  slices, calibration, abstention behaviour, and shipped size
  (**≤5 MB complete artifact**) must also be reported.
- A drop in any protected transaction metric, a new direction-reversal
  failure, weaker abstention, or size overrun blocks the change unless the
  owner explicitly approves a documented trade-off.
- New capabilities use separate lightweight heads where practical and may
  share normalisation/features, but they do not replace or silently alter
  the transaction heads.

Expansion is therefore additive: broader Bangla understanding must not make
BASE transaction recording less accurate or less safe.

## Contributing

Issues and PRs welcome — especially **real phrasing examples** in Bangla
and Banglish (please remove personal/financial details first),
spelling-variant lists, lexicon entries, and category suggestions for
shop types. Read [CONTRIBUTING.md](CONTRIBUTING.md) before contributing
data: no personal data, no tuning on the test set, disclose any
dev-set tuning.

## Licence

[Apache-2.0](LICENSE) — free for personal, open-source, and commercial
use. The community-model disclosure above concerns proposed official-build
terms only; it does not restrict the Apache-2.0 rights granted here.

---

<div align="center">

If a few-megabyte model that understands how Bangladesh actually types is
useful to you, a ⭐ helps others find it.

</div>
