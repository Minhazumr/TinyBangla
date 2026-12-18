<div align="center">

# 🪶 TinyBangla

Structured understanding for informal Bangla, Banglish, and English — on-device, offline, in ≤2 MB of assets.

**Reminder · Task · Commitment · Order · Query · Transactions (Personal + Store)**

[Capabilities](#capabilities) · [Use it](#use-it) · [Results](#results) · [How it works](#how-it-works) · [Status & limits](#status--limits)

[![License Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE) [![CI passing](https://github.com/Minhazumr/TinyBangla/actions/workflows/ci.yml/badge.svg)](https://github.com/Minhazumr/TinyBangla/actions/workflows/ci.yml) [![GitHub stars](https://img.shields.io/github/stars/Minhazumr/TinyBangla)](https://github.com/Minhazumr/TinyBangla/stargazers) [![Assets 1.387 MB, under 2 MB](https://img.shields.io/badge/assets-1.387%20MB%20%C2%B7%20%E2%89%A42%20MB-green.svg)](#results) [![Languages Bangla Banglish English](https://img.shields.io/badge/languages-%E0%A6%AC%E0%A6%BE%E0%A6%82%E0%A6%B2%E0%A6%BE%20%C2%B7%20Banglish%20%C2%B7%20EN-orange.svg)](#capabilities) [![Offline on-device](https://img.shields.io/badge/offline-on--device-brightgreen.svg)](#how-it-works) [![Agentic heads](https://img.shields.io/badge/agentic-5%20heads-blue.svg)](#capabilities) [![Transactions Personal and Store](https://img.shields.io/badge/transactions-Personal%20%2B%20Store-blue.svg)](#capabilities) [![Python Kotlin parity 309 PASS](https://img.shields.io/badge/Python%20%2B%20Kotlin%2FAndroid%20parity-309%20PASS-brightgreen.svg)](#how-it-works) [![Structured output, abstains when unsure](https://img.shields.io/badge/output-structured%20%C2%B7%20abstains-purple.svg)](#how-it-works)

</div>

TinyBangla turns short, informal text into **structured data an app can
act on**: the label, the values present, who acts / who is owed, what is
missing, and whether the app should ask instead of guessing. Complete
assets are 1,387,028 B (~1.39 MB); inference runs on-device with no
server, upload code, or telemetry in this repo. Fetching release weights
uses the network once; inference does not.

## Capabilities

### Agentic understanding — reminder · task · commitment · order · query

Each message (or each clause of a compound message) is classified in
Python and Kotlin with the same output. Two result kinds are shown and
must not be conflated: **synthetic selection** (template split, near
ceiling) and **pseudo-blind held-out** (agent-authored unseen phrasing,
frozen before eval — not real-user blind).

| Capability | Example input | Output (paraphrased; exact schema in docs) | Synthetic* | Fresh untouched R7† |
|---|---|---|---:|---:|
| **Reminder** — nudge me later | `kal sokale mone koriye dio` · `কাল সকালে মনে করিয়ে দিও` · `remind me tomorrow morning` | `labels: [reminder], status: resolved` | 100% (1,500/1,500) | 93.8% (45/48) |
| **Task** — something to do / owed | `Arif ke 500 taka dite hobe` | `labels: [task], amount: 500, direction: self → Arif` | 100% (1,500/1,500) | 58.3% (28/48) |
| **Commitment** — I will do it | `ami kal report ta pathiye dibo` | `labels: [commitment], direction: self → other` | 100% (1,500/1,500) | 95.8% (46/48) |
| **Order** — quantified supply request | `5 kg chal pathano jabe ki?` | `labels: [order], quantity: 5 kg` | 100% (1,500/1,500) | 50.0% (24/48) |
| **Query** — unquantified question | `dam koto hobe?` · `eta ki pathano jabe?` | `labels: [query], status: resolved` | 100% (1,500/1,500) | 72.9% (35/48) |
| **Compound clauses** | `ami taka pathiye dibo, tumi mone koriye dio` | `labels: [commitment, reminder]` | probe 24/24 | — |
| **Directionality** — who owes / who acts | `Arif ke 500 taka dite hobe` | `actor: self, recipient: Arif` | probe 20/20 | — |
| **Abstention** — ask, don't guess | `customer baki 1200 taka` | `labels: [None], status: ambiguous, needs_confirmation: [rule_model_disagree]` | OOD abstain 94.2% | asked 75/120† |

\* Synthetic selection/template split: overall shipped 99.0%
(8,913/9,000 incl. 1,500 OOD); held candidate 99.9% (8,987/9,000).
Near-ceiling template figures show construction coverage, not
real-world accuracy. Probe (self-authored): 100/100, 24/24, 20/20.

† Pseudo-blind held-out (agent-authored, frozen + hashed before eval;
**not real-user blind**). Latest fresh untouched rounds (n=240 agentic
+ 120 OOD-hard each): Round 5 agentic 86.2% (207/240, FA 13), OOD ask
80.8%; Round 6 80.0% (192/240, FA 22), OOD ask 90.8%; Round 7 74.2%
(178/240, FA 21), OOD ask 62.5%. Per-label column is Round 7 untouched.
After general-class fixes those same rounds score 236–239/240 — but
they are then burned/informed, not untouched evidence. **Hard target
(≥95% on a fresh untouched round, FA ≤1%, OOD ask ≥95%) is NOT met
yet**; Round 8 is frozen and held pending a learned-head gate. Older
blind1 114/120 FA0, blind2 115/120 FA2 (corrected-label 116/120 FA1).
Details: [docs/HARD-TARGET.md](docs/HARD-TARGET.md) ·
[docs/PSEUDO-BLIND-EVAL.md](docs/PSEUDO-BLIND-EVAL.md).

Shipped agentic behaviour = cue lexicon + structural rules + a small
embedded trained component, plus a learned two-head **fallback** wired
2026-12-18 (fires only when rules are unsure; Python + Kotlin parity).
Candidate transaction weights remain **held** until the hard target is
met and verified; no new release before then.

### Transactions and shared core

| Capability | What you get | Status |
|---|---|---|
| **Personal transactions** | intent + category, person, account, amount — `Ammur osudh 450 taka` → expense · health · Ammu · 450 | Personal v5 shipped; 97.8% dev (3,519/3,600) — confirm before recording |
| **Store transactions** | sell / due / purchase, item, quantity, amount — `Dokane 10 ta shirt bikri 5000 taka` → sell · shirt ×10 · 5,000 | Store v3 shipped; 71.0% dev — **confirm before recording** |
| **Extraction** | `Arif ke bkash e 200 pathailam` → person Arif · account bKash · amount 200; also quantity/date/brand, deterministic | Python + Kotlin, opt-in, parity-tested |
| **Normalisation** | Bangla numerals, lakh/crore, `500taka`, spelling variants, বাংলা/Banglish/EN | Python + Kotlin, opt-in |
| **Abstention** | `resolved / ambiguous / abstain` status plus a `needs_confirmation` list | Python + Kotlin |
| **Taxonomy** | canonical `cat.*` categories, 26 categories, 733 aliases | Implemented; heads don't emit canonical IDs yet |
| **Shared intent / temporal / context** | intent, time expressions, context slots | Python prototype; temporal in Kotlin |
| **Personal learning** | learn from explicit user corrections on-device | Kotlin core, opt-in |

Personal and Store are separate heads chosen by explicit app context;
their records never mix.

## Use it

```bash
git clone https://github.com/Minhazumr/TinyBangla && cd TinyBangla
pip install -r requirements.txt   # numpy + scipy; rest is stdlib
./fetch_weights.sh                # transaction release weights, checksum-verified
```

Agentic analysis needs no fetched weights; transaction heads do.

```python
from agentic_heads import analyze_agentic

result = analyze_agentic("ami taka pathiye dibo, tumi mone koriye dio")
result["labels"]   # ['commitment', 'reminder']
result["status"]   # 'resolved' | 'ambiguous' | 'abstain'
# Ask whenever needs_confirmation is non-empty, even if status is resolved.
```

```kotlin
// package tinymodel — see kotlin/README.md for wiring
val result = AgenticHeads.analyzeAgentic("ami taka pathiye dibo, tumi mone koriye dio")
result.labels      // [commitment, reminder] — same input/output as Python
```

Verify (expect Python suite 303 OK, Kotlin parity 309 PASS; without
fetched weights, weight-dependent tests skip):

```bash
python3 -m unittest discover -s tests -v
python3 size_manifest.py --strict
cd kotlin && ./gradlew compileKotlin compileTestKotlin contractTest agenticContractTest
```

Kotlin/Android: [`kotlin/README.md`](kotlin/README.md) ·
[`kotlin/ANDROID_ADAPTER.md`](kotlin/ANDROID_ADAPTER.md) ·
Training/eval: [`experiments/`](experiments/README.md) · [EVAL.md](EVAL.md)

## Results

| Head | Synthetic test | Independently phrased dev |
|---|---:|---:|
| Personal transactions | 99.0% (n=7,200) | 97.8% dev; 91.3% learned-head LORO |
| Store transactions (shipped head) | 99.6% (n=9,450) | 71.0% dev; 91.0% learned-head LORO |
| Agentic, 5 heads (each) | 100% synthetic selection | 50.0–95.8% fresh untouched Round 7 |
| Agentic overall | 99.0% synthetic selection | fresh untouched R5 86.2% · R6 80.0% · R7 74.2% (target ≥95%, not met) |
| Agentic false-accepts | — | R5 13/240 · R6 22/240 · R7 21/240 untouched (target ≤1%) |
| OOD abstention | 94.2% shipped synthetic | asked R5 97/120 · R6 109/120 · R7 75/120 untouched |

- **Size:** 1,387,028 B complete assets, under the ≤2 MB cap
  (`python3 size_manifest.py` for the breakdown; runtime/host-app size
  excluded).
- **Tests:** Python suite 303 OK, taxonomy 14/14, Kotlin differential
  parity 309 PASS.
- **Weak spots:** unseen brands/items and unseen synonyms; Store
  confidence does not transfer to new phrasings — Store must not
  auto-record without confirmation. Unknowns trigger a question, never
  a confident guess.
- **Gate:** expansion is additive only; shared-core changes must report
  protected transaction metrics, abstention, and size before merge
  ([CONTRIBUTING.md](CONTRIBUTING.md)).

Pseudo-blind held-out: [docs/PSEUDO-BLIND-EVAL.md](docs/PSEUDO-BLIND-EVAL.md) · Full history: [EVAL.md](EVAL.md) · [docs/BASELINE.md](docs/BASELINE.md)

## How it works

```mermaid
flowchart TD
    A["Text: বাংলা · Banglish · EN"] --> B["Normalisation + extraction"]
    B --> C["Heads: agentic · transaction"]
    C --> D["Confidence + abstention"]
    D -->|resolved| E["Structured output"]
    D -->|ambiguous / unknown| F["Ask the user"]
```

- **Shared core, small heads.** Normalisation, hashed character
  n-grams, deterministic extraction, lexicon/taxonomy, and abstention
  are reused; each capability is a lightweight head. No GPU/NPU or ML
  runtime.
- **Agentic heads** combine a cue lexicon and structural rules (e.g.
  quantity-gated polite-delivery orders; money forms stay query) with a
  small trained component. Compound clauses split and resolve per
  clause, including direction (who owes / who acts).
- **Transaction heads** are per-mode logistic regression (intent +
  category, joint decode), int8-quantized, TMDL v2 lossless-packed. A
  curated lexicon may override the personal category only at low model
  confidence.
- **Parity, scoped.** Normalisation, extraction, calibration, and
  agentic heads are pure-Kotlin opt-in APIs (`TinyModel.predict`
  unchanged); differential goldens run in CI. No physical-device claim.

Architecture: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) ·
[MODEL-CARD.md](MODEL-CARD.md) · [docs/KOTLIN-PARITY.md](docs/KOTLIN-PARITY.md)

## Status & limits

Prototype, pre-1.0. Hard target not met (see Results); candidate
transaction weights and the Store v7 head held, no new release yet. Pending: shared intent/context Kotlin port,
canonical-ID emission. Nothing is collected today; a community
improvement pipeline is proposed only — not launched, not legally
reviewed ([MODEL-CARD.md](MODEL-CARD.md)).

## Contributing

Real Bangla/Banglish phrasing examples (personal details removed),
spelling variants, lexicon entries, and failure cases help most. Read
[CONTRIBUTING.md](CONTRIBUTING.md): no personal data, no test-set tuning,
disclose dev-set tuning, report numbers honestly.

## License

[Apache-2.0](LICENSE) — free for personal, open-source, and commercial use.
