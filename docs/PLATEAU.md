# TinyBangla plateau report (2026-12-14, max-out run)

Synthetic data only; no real-world accuracy claim. No push.
Transaction gate held: shipped transaction weights unchanged; candidates
not wired into Kotlin/README without owner decision.

## Size — fixed
JSON assets minified: complete assets **4,997,795 B**, under 5 MB
decimal by **2,205 B** (`size_manifest.py`, tests/test_size_manifest.py).
Headroom is 2,205 B: shared-heads (36,468 B Python source, gzip
10,643 B), normalisation v2, extraction and calibration ports do NOT
fit without displacing/compressing weights (entropy bound ~0.79 MB,
deflate ~1.03 MB — TMDL v2 is the unlock, docs/SIZE-BUDGET.md).

## Store — v7 is the peak candidate, v8 proves plateau
| Head | Dev | Held-out | Unseen | Final test* |
|---|---:|---:|---:|---:|
| v5 | 73.0% | 56.1% | 66.7% | 98.59% |
| v6 | 78.3% | 75.9% | 68.8% | 98.0% |
| **v7-B** | **83.60%** | **87.13%** | **69.44%** | **99.05%** |
| v8-B | 85.51% | 88.16% | 69.44% | 97.70% |

*Final test never used for selection; one post-selection look per
winner (5 looks total, disclosed in docs/STORE-V8.md). Dev/held-out/
unseen are validation, not blind.

v7 fixed return (47→100% held-out), due 44→60.2%. v8 fixed
stock_out negation (66.7→77.8%) and dev payment→due (320→207) but
due regressed 60.2→51.9%, store_expense 100→86.1%, final family
−1.35pt. **Do not ship v8 over v7.** Unseen synonyms flat across
v6/v7/v8 (68.8/69.4/69.4%): templates teach constructions, not
vocabulary. Single-axis pools, double dose, and patching all rotate
the due/payment/sell triangle (docs/STORE-V7.md, STORE-V8.md).

Plateau verdict: bag-of-ngrams + synthetic templates is maxed.
Next gains need (a) consented real phrasing, (b) feature/model change
for negation/future/roles, or (c) taxonomy split (return direction,
purchase-on-credit). More templates will rotate errors.

## Personal — unchanged shipped
v5+lexicon test 99.00%, dev 91.72% model-only / 92.69% v2-full
normalisation (docs/BASELINE.md, NORMALISATION-CALIBRATION.md).
No personal retrain this run; alpha already dev-tuned (disclosed).

## Shared heads — prototype, reference-only
Intent/temporal/context module (`shared_heads/`): probe intent 80/80,
temporal 40/40, context 30/30 — self-authored regression set, not
held-out evidence. p50 0.25 ms Python VM. Weights untouched
(SHA-256 verified). Cannot ship within 2,205 B headroom.

## Extraction / calibration — hardened
18 new regression tests; range/poisha/paune/attached-compound/
attached-suffix/malformed-number/span bugs fixed; calibration now
rejects NaN/out-of-range instead of falling through to `understood`.
Store still must not auto-record (no threshold ≥95% dev precision).

## Kotlin — compiled and verified
Workspace JDK 17 + Gradle embedded kotlinc 2.2.21 found.
Core+extras+ContractTest compile together; **36 PASS, FAILURES: 0**;
parity_test.py all PASS. Extras compile blocker fixed (`open class`).
Gaps remain: normalisation v2, extraction, calibration state machine
not ported; Kotlin still ships store v3 weights (v7 re-export is an
owner shipping decision). docs/KOTLIN-PARITY.md.

## Tests
159 Python tests OK (discover, 17.6 s) + Kotlin contract 36 PASS.

## Owner decisions needed
1. Ship store v7 (re-export Kotlin bin, update README) or stay v3?
2. TMDL v2 sparse/entropy weights to fund shared-heads/normalisation
   ports within 5 MB?
3. Consented real-data collection design (community model terms)
   — the only route past the synthetic plateau.
