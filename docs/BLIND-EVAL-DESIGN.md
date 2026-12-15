# Blind real-world evaluation design (no data collected yet)

Status: **design only**. No real messages have been collected, no
real-world accuracy is claimed, and no synthetic or self-authored
example may be relabelled as "real" to fill this set. This document
exists so that when consented data arrives, the Store v3-vs-v7 and
auto-record decisions are made on evidence that was frozen before
anyone looked at model outputs.

## Why

Synthetic templates have plateaued: unseen-synonym accuracy is flat
at ~69% across Store v6/v7/v8 (docs/PLATEAU.md). More templates
rotate errors between due/payment/sell instead of fixing vocabulary
coverage. The only measurement that can distinguish shipped Store
v3 from candidate v7 — and the only basis on which Store
auto-record could ever be enabled — is independently phrased,
real, consented Bangla/Banglish/English messages the model builders
have never seen.

## Target set

- **Size:** 200–300 messages minimum for a first read; 500+ before
  any auto-record decision. Report Wilson score intervals with every
  proportion; at n=250 a 90% point estimate is roughly ±4 points,
  so small v3/v7 gaps will be inconclusive and must be reported as
  such, not rounded into a winner.
- **Mix (stratified, recorded per item):**
  - Mode: ~50% personal, ~50% store.
  - Language: Bangla script, Banglish (Roman), English, and mixed —
    recorded as observed, not forced to quota by rewriting messages.
  - Store intents must include the known confusion triangle
    (due created / due settled / payment received / sell) plus
    purchase, stock in/out, return, expense; personal intents
    expense, income, transfer, due.
  - Hard slices deliberately present but not dominant: negation,
    future tense, missing amount, missing person, ambiguous
    direction ("Rahim er 500 taka"), misspellings as typed.
- **One message = one item.** Multi-transaction messages are kept
  whole and labelled `multi` rather than split or discarded; the
  correct behaviour (abstain/clarify) is part of the label.

## Consent and anonymisation (hard requirements)

1. Explicit, informed opt-in per contributor, in Bangla and
   English, stating: what is collected (message text + mode),
   purpose (evaluation only, not training, unless separately
   consented), retention, and withdrawal/deletion route.
2. Community-model terms (mandatory improvement permission for
   official-model users, BYOK/manual alternatives) do **not**
   substitute for eval-set consent, and eval consent must not be
   bundled into app terms. Counsel/store-policy review before
   collection (see owner decisions in docs/PLATEAU.md).
3. Anonymise before the set leaves the collection device/channel:
   names → role tokens (`[PERSON_1]`), phone/account numbers
   removed, shop names → `[SHOP]`, exact amounts may stay (they are
   the extraction target) but account identifiers never do.
   Anonymisation is checked by a second person; the raw text is
   not stored alongside the eval set.
4. No minors' messages. No messages copied from other people's
   chats without their consent. Contributors type or paste their
   own real entries; researchers must not "helpfully" rephrase them
   into cleaner Banglish — that recreates the synthetic bias.
5. Provenance per item: contributor cohort (e.g. shopkeeper /
   personal user), collection date, language tag, consent record
   ID. No provenance, no inclusion.

## Blindness protocol

- The set is **frozen and hashed** (SHA-256 of the JSONL) before
  any model is run on it. The hash and freeze date are recorded
  here / in the eval report.
- Annotators label without seeing model predictions. Model
  developers do not read individual items before the first scored
  run; error analysis happens only after scores are recorded, and
  any item whose error class then informs training data is
  **retired from the blind set** and disclosed (it becomes dev
  data). A refreshed blind set is required for the next decision.
- Candidate selection (v3 vs v7, thresholds) is pre-registered
  below before the run. No threshold shopping on blind results:
  thresholds come from dev data; blind data only accepts/rejects.

## Annotation schema

One JSON object per line:

```json
{"id": "blind-0001", "text": "...", "mode": "store",
 "language": "banglish", "cohort": "shopkeeper",
 "gold": {"intent": "due_created", "category": "cat.due",
          "amount": 1200, "person": "[PERSON_1]",
          "quantity": null, "date": null},
 "expected_behaviour": "record|clarify|abstain",
 "ambiguity_note": "direction unstated"}
```

- `expected_behaviour` is labelled independently of intent: an
  item can have a most-likely intent and still be `clarify`
  (ambiguous direction, missing customer). Correct abstention on
  such items counts as correct behaviour, not as an error.
- Two annotators per item, disagreements adjudicated by a third;
  report inter-annotator agreement (Cohen's κ on intent). Items
  annotators cannot agree on after adjudication are labelled
  `clarify` or dropped with the drop counted and disclosed.
- Category gold uses canonical `cat.*` IDs (taxonomy/) even though
  current heads do not emit them yet; mapping head labels →
  canonical IDs is part of the scorer, fixed before the run.

## Metrics (all reported per mode and per language)

1. Intent accuracy; intent+category joint accuracy.
2. Transaction-level exact match (intent, category, amount,
   person, quantity all correct) — the headline number.
3. Amount extraction exact-match; quantity/date where present.
4. Behaviour accuracy: record/clarify/abstain vs
   `expected_behaviour`; false-accept rate (auto-recorded when
   gold says clarify/abstain) reported separately and prominently.
5. Precision at the pre-registered auto-record threshold, with
   coverage (fraction auto-recorded). Store auto-record stays
   **off** unless blind precision ≥95% with the Wilson lower bound
   also ≥90% at the frozen threshold.
6. Calibration: ECE on accepted predictions.
7. Confusion matrix for the due/payment/sell triangle.

## Pre-registered decisions this set will settle

- **Store v3 (shipped) vs v7 (candidate):** ship v7 only if its
  transaction-level exact match on blind store items beats v3 by
  ≥3 points **and** its false-accept rate is no worse. Otherwise
  stay on v3; an inconclusive gap is a stay.
- **Store auto-record:** remains off unless the precision rule
  above is met. Personal auto-record threshold re-checked the
  same way.
- **Normalisation v2 / extraction / calibration pipeline:**
  scored end-to-end (Python reference and Kotlin port separately)
  so the parity claim is measured, not asserted.

## What this set must never become

- Training data by the back door (see retirement rule above).
- A marketing number: results are reported with n, intervals,
  cohort, and the synthetic-vs-real distinction intact.
- A substitute for ongoing consented correction learning in the
  product; it is a measurement instrument, not a data pipeline.
