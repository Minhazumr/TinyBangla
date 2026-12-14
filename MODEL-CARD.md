---
language:
  - en
  - bn
license: apache-2.0
tags:
  - text-classification
  - bangla
  - banglish
  - on-device
  - int8
  - transaction-parsing
  - personal-finance
  - small-business
model-index:
  - name: tiny-transaction-model (best combo, prototype)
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

# Model Card — Tiny Transaction Model (prototype)

> ⚠️ **Synthetic data only.** All metrics below are measured on generated
> data. They are not a real-world accuracy claim. On independently phrased
> dev sets the system scores 91.7% (personal) / 73.0% (store) combined,
> and unseen brands are weak. Read [Limitations](#limitations) before use.

## Model details

- **What it is:** Two small text classifiers (Personal head, Store head)
  that map a short transaction phrase in English, Bangla (বাংলা), or
  Banglish (Roman-script Bangla) to an **intent** and a **category**.
  Amounts, dates, accounts, and person names are *not* predicted by the
  model; they are extracted by deterministic rules in the host app.
- **Architecture:** Hashed character n-grams + word unigrams/bigrams →
  logistic regression, one intent head and one category head per mode,
  joint decoding with an intent↔category compatibility mask. Personal
  mode adds a curated brand/item lexicon (~50 KB) with a *selective*
  override: it may replace the category only when the model's category
  probability is below 0.85; ambiguous names abstain.
- **Best current combination:** Personal v5 + selective lexicon;
  Store v3. (Store v5 generalises better on dev phrasing but scores
  lower on the held-out test; both are reported in `EVAL.md`.)
- **Size:** 4.94 MB int8 raw weights (personal 2.24 MB + store 2.70 MB)
  + ~50 KB lexicon ≈ 4.99 MB deployment budget. No GPU/NPU or ML runtime
  required; inference is hash + sparse dot product + argmax.
- **Mode is explicit context.** The host app passes Personal or Store;
  the model never guesses the mode, and records never mix between modes.
- **Confidence gate required.** Low-confidence or ambiguous predictions
  must be confirmed by the user, not silently recorded.
- **Taxonomy:** Categories map to stable canonical IDs (`cat.*`, 26
  categories, 733 aliases) via `taxonomy/`. The heads do not emit
  canonical IDs yet; an interim legacy-label mapping is provided.
- **Kotlin module:** Planned (pure Kotlin, zero ML runtime). **Not yet
  shipped** — this repo contains the Python reference implementation only.
- **Licence:** Apache-2.0 (see `LICENSE`).

## Intended use

- On-device parsing of short, user-typed money phrases for personal
  finance and small-shop record keeping, with a confirmation step for
  low-confidence predictions.
- Research / prototyping on low-resource-language, tiny-model,
  offline-first classification.

## Out of scope

- Silent auto-recording of financial transactions without a confidence
  gate and user confirmation.
- Any use as a general Bangla/Banglish language model, translator, or
  chatbot. It classifies short transaction phrases only.
- Credit scoring, lending decisions, tax filing, or any regulated
  financial decision.
- Children: correction donation (proposed, not shipped) must be
  adult-only; see `PRIVACY-COMPLIANCE.md`.

## Training data

- **Synthetic only; no user data.** Templates × lexicon × amounts /
  accounts / people, with spelling noise (Banglish variants, vowel
  drops) and ~15% mixed-language items. Languages balanced
  EN / Bangla / Banglish. See `docs/DATASET.md`.
- Personal v5 train: 233,979 rows. Store v3 train: 87,729 rows.
- Split by template family: held-out test phrasings are disjoint from
  train phrasings (personal test n=7,200; store test n=9,450).
- **Honesty notes:** from iteration 3 onward, training-data expansion was
  informed by earlier test *error classes* (constructions, not copied
  test rows), so test scores are not a fully blind estimate. One
  hyperparameter (joint-decoding alpha) and the lexicon-override
  threshold were tuned on dev sets, disclosed in `EVAL.md`.

## Evaluation

Held-out synthetic test (template-family split), combined
intent+category accuracy:

| Mode | Intent | Category | Combined | EN | বাংলা | Banglish |
|---|---|---|---|---|---|---|
| Personal v5 + selective lexicon | 99.0%¹ | 98.6%¹ | **99.0%** | 99.6%¹ | 97.5%¹ | 98.8%¹ |
| Store v3 | 99.6% | 99.9% | **99.6%** | 98.9% | 99.9% | 100.0% |

¹ Model-only per-field/per-language figures; combined is the hybrid.

- **Weighted combined: 99.3%.** Coverage at ≥99% precision on this test:
  personal 99.0%, store 100%.
- Full iteration history, confusions, calibration, and methods:
  `EVAL.md`. Amount/date extraction is rule-based and is not measured
  by these figures.

## Limitations

- **Dev generalisation gap:** independently phrased dev families score
  **91.7% personal / 73.0% store** combined. Store intent
  (sell / due / payment_received) on new phrasings is the weakest point,
  and confidence does not reliably transfer to new store phrasings.
- **Unseen brands/items are weak:** on a held-out brand slice (measured
  against the earlier v2 model + lexicon), hybrid accuracy was 50.0%
  overall, **12.5% for a bare unseen brand** with no generic cue word,
  87.5% with a cue word. Unknown brands must trigger confirmation.
- **Hard cases:** adversarial contexts score 91.3% model-only and
  89.4% with the selective lexicon; the lexicon can over-fire in
  bazar/medicine-bill contexts.
- **Synthetic ceiling:** templates understate real-world diversity
  (dialects, abbreviations, code-switching, voice-to-text errors).
  Real-world accuracy will differ and is unknown until a consented,
  anonymised real-world evaluation set exists.
- **Category granularity:** canonical taxonomy exists, but heads still
  emit legacy labels; e.g. `cat.beverage` maps back to `dining`
  (personal) until heads are retrained on canonical IDs.

## Privacy and community-model disclosure

- Inference is fully on-device; this repo contains no server, upload
  code, or telemetry, and collects nothing.
- Official builds are *proposed* as a community model: using them would
  require permission to upload anonymised correction patterns
  (pattern + corrected intent/category only; names/amounts/accounts/
  dates stripped on-device) to improve the model for everyone, with
  BYOK/manual alternatives and decline given equal prominence. This is
  **not launched and not yet legally reviewed**; counsel review is
  required first. The Apache-2.0 code/weights here may be forked and
  the pipeline removed. Design and open questions:
  `PRIVACY-COMPLIANCE.md`; summary in `README.md`.

## Versioning

Prototype, pre-1.0. Weights, lexicon, and taxonomy will change.
Pin exact files (and record their checksums) if you build on this;
do not assume label stability until a tagged release declares it.
