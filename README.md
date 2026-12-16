<div align="center">

# 🪶 TinyBangla

Built for informal Bangla, Banglish, and English typing — structured understanding in ≤2 MB of model assets, fully offline inference.

[![License Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE) [![CI passing](https://github.com/Minhazumr/TinyBangla/actions/workflows/ci.yml/badge.svg)](https://github.com/Minhazumr/TinyBangla/actions/workflows/ci.yml) [![GitHub stars](https://img.shields.io/github/stars/Minhazumr/TinyBangla)](https://github.com/Minhazumr/TinyBangla/stargazers) [![Assets 1.165 MB, under 2 MB](https://img.shields.io/badge/assets-1.165%20MB%20%C2%B7%20%E2%89%A42%20MB-green.svg)](#results) [![Python Kotlin parity 182 PASS](https://img.shields.io/badge/Python%20%2B%20Kotlin%20parity-182%20PASS-brightgreen.svg)](#how-it-works)

</div>

TinyBangla turns short, informal text into **structured data an app can
act on**: what the user wants, which values are present, what is missing,
and whether the app should ask instead of guessing. Complete assets are
1,164,521 B (~1.16 MB); inference runs on-device with no server, upload
code, or telemetry in this repo.

<a id="new-capability-agentic-understanding"></a>

## New capability: agentic understanding

Beyond transactions, TinyBangla classifies short messages as a
**reminder, task, commitment, order, or query** — including compound
clauses and directionality (who owes / who acts) — in both Python and
Kotlin, with differential parity goldens executed in CI. Low-confidence
or out-of-domain text abstains and asks instead of guessing.

> ⚠️ All accuracy figures below are **synthetic or self-authored only**
> — not blind, not real-world. There is no independently phrased dev
> result for the agentic heads yet.

Latest agentic results (synthetic selection/template split):

| Head | Shipped | Candidate (not shipped) |
|---|---:|---:|
| Reminder | 100% (1,500/1,500) | — |
| Task | 100% (1,500/1,500) | — |
| Commitment | 100% (1,500/1,500) | — |
| Order | 100% (1,500/1,500) | — |
| Query | 100% (1,500/1,500) | — |
| Overall (5 heads + 1,500 OOD cases) | 99.0% (8,913/9,000) | 99.9% (8,987/9,000) |
| OOD abstention | 94.2% (1,413/1,500) | 99.1% (1,487/1,500) |

Near-ceiling figures on a template/selection split show construction
coverage, not real-world accuracy. Probe: single 100/100, compound
24/24, direction 20/20 (self-authored regression set). Candidate trained
weights are not shipped or embedded — held pending blind eval.
Details: [docs/AGENTIC-HEADS.md](docs/AGENTIC-HEADS.md).

## Capabilities

| Capability | Status |
|---|---|
| Transaction intent + category (Personal / Store) | Shipped weights (release assets); Kotlin inference verified |
| Agentic heads + compound clauses + directionality | Python + Kotlin, parity-verified; candidate weights held |
| Deterministic extraction (amount, quantity, date, person, account, brand) | Python + Kotlin, opt-in APIs; brand lexicon host-injected |
| Normalisation + calibration/abstention | Python + Kotlin, opt-in APIs |
| Canonical taxonomy (`cat.*`, 26 categories, 733 aliases) | Implemented; heads do not emit canonical IDs yet |
| Shared intent / temporal / context | Python prototype; temporal ported to Kotlin, intent/context pending |
| Personal learning from explicit corrections | Kotlin core, opt-in, contract-tested |

Personal and Store are separate heads chosen by explicit app context;
records never mix. Amounts, quantities, dates, and entities are extracted
deterministically, not generated.

| You type | Mode | Illustrative output |
|---|---|---|
| `Ammur osudh 450 taka` | Personal | `{"intent": "expense", "category": "health", "person": "Ammu", "amount": 450}` |
| `Arif ke bkash e 200 pathailam` | Personal | `{"intent": "transfer", "person": "Arif", "account": "bKash", "amount": 200}` |
| `Dokane 10 ta shirt bikri 5000 taka` | Store | `{"intent": "sell", "item": "shirt", "quantity": 10, "amount": 5000}` |
| `Customer baki 1200 taka` | Store | `{"intent": "due", "amount": 1200, "needs_confirmation": "customer_name"}` |
| `kal sokale mone koriye dio` | Agentic | `{"label": "reminder", "status": "resolved"}` |
| `5 kg chal pathano jabe ki?` | Agentic | `{"label": "order", "quantity": {"value": 5, "unit": "kg"}}` |

## Use it

```bash
git clone https://github.com/Minhazumr/TinyBangla && cd TinyBangla
pip install -r requirements.txt   # numpy + scipy; rest is stdlib
./fetch_weights.sh                # release weights, checksum-verified
```

```python
from agentic_heads import analyze_agentic

result = analyze_agentic("kal sokale mone koriye dio")
result["labels"]   # ['reminder']
result["status"]   # 'resolved' | 'ambiguous' | 'unknown' — ask on non-resolved
```

```kotlin
// package tinymodel — see kotlin/README.md for wiring
val result = AgenticHeads.analyzeAgentic("5 kg chal pathano jabe ki?")
result.labels      // [order]
```

Verify (weights fetched; without them weight-dependent tests skip):

```bash
python3 -m unittest discover -s tests -v   # Python suite
python3 size_manifest.py --strict          # asset size check
cd kotlin && ./gradlew compileKotlin compileTestKotlin contractTest agenticContractTest
```

Kotlin/Android wiring: [`kotlin/README.md`](kotlin/README.md),
[`kotlin/ANDROID_ADAPTER.md`](kotlin/ANDROID_ADAPTER.md). Training/eval:
[`experiments/`](experiments/README.md), [EVAL.md](EVAL.md).

## Results

Transaction heads (full history: [EVAL.md](EVAL.md),
[docs/BASELINE.md](docs/BASELINE.md)):

| Mode | Synthetic test | Independently phrased dev |
|---|---:|---:|
| Personal | 99.0% (n=7,200) | 91.7% |
| Store (shipped head) | 99.6% (n=9,450) | 71.0% |

- **Size:** 1,164,521 B complete assets — under the ≤2 MB cap
  (`python3 size_manifest.py` for the breakdown). Runtime dependencies
  and host-app size are excluded.
- **Tests:** Python suite 254 OK, taxonomy 14/14, Kotlin differential
  parity 182 PASS (agentic goldens + edge cases; shared intent/context
  remain Python-only).
- **Weak spots:** unseen brands/items and unseen synonyms are weak;
  Store confidence does not transfer to new phrasings, so Store mode
  must not auto-record without confirmation. Unknowns trigger a
  question, never a confident guess.
- **Gate:** expansion is additive only — any shared-core change must
  report protected transaction metrics, abstention, and asset size
  before merge ([CONTRIBUTING.md](CONTRIBUTING.md)).

## How it works

```mermaid
flowchart LR
    A["Text: বাংলা · Banglish · EN"] --> B["Normalisation + extraction"]
    B --> C["Heads: transaction · agentic"]
    C --> D["Confidence + abstention"]
    D -->|resolved| E["Structured output"]
    D -->|ambiguous / unknown| F["Ask the user"]
```

- **Shared core, small heads.** Normalisation (Bangla numerals,
  lakh/crore, attached forms like `500taka`, spelling variants), hashed
  character n-grams, deterministic extraction, lexicon/taxonomy, and
  abstention are reused; each capability is a lightweight head. No
  GPU/NPU or ML runtime.
- **Transaction heads** are per-mode logistic regression (intent +
  category, joint decode), int8-quantized and TMDL v2 lossless-packed.
  A curated lexicon may override the personal category only at low
  model confidence; ambiguous names abstain.
- **Agentic heads** combine a cue lexicon and structural rules (e.g.
  quantity-gated polite-delivery orders; money forms stay query) with a
  trained component. Compound clauses split; directionality resolves
  per clause. The stronger trained candidate is held, not embedded.
- **Abstention is a feature.** Resolved / ambiguous / unknown /
  needs-confirmation are first-class outputs.
- **Parity, scoped.** Normalisation, extraction, calibration, and
  agentic heads are pure-Kotlin opt-in APIs (`TinyModel.predict`
  unchanged); differential goldens run in CI. No physical-device claim.

Architecture: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) ·
[MODEL-CARD.md](MODEL-CARD.md) · [docs/KOTLIN-PARITY.md](docs/KOTLIN-PARITY.md)

## Status & limits

Prototype, pre-1.0. Candidate agentic weights and the Store v7 head are
held pending blind eval on real phrasing; shared intent/context Kotlin
port and canonical-ID emission are pending. Nothing is collected today.
A community improvement pipeline for official builds is proposed only —
not launched, not legally reviewed; see [MODEL-CARD.md](MODEL-CARD.md).

## Contributing

Real Bangla/Banglish phrasing examples (personal details removed),
spelling variants, lexicon entries, and failure cases help most. Read
[CONTRIBUTING.md](CONTRIBUTING.md): no personal data, no test-set tuning,
disclose dev-set tuning, report numbers honestly.

## License

[Apache-2.0](LICENSE) — free for personal, open-source, and commercial use.
