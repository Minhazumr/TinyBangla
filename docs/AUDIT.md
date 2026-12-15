# Repo audit — TinyBangla specialist A

Date: 2026-12-14 (Asia/Dhaka). Snapshot at audit start: ~16 MB, 130+ files,
**not a git repository** (no `.git`; history/versioning is filename-based:
`train_v2..v5.py`, `results_v2..v6.json`, `*_model_v*_int8.npz`).
Concurrent specialist directories appearing during the audit
(`store_direction/`, `extraction/`) were not audited. Baseline numbers,
method, footprint and latency: [BASELINE.md](BASELINE.md). No training, no
tuning on final eval, no push was performed.

## What the system actually is

Two hashed-ngram logistic-regression classifiers (Personal: 4 intents × 17
categories, dim 106,496; Store: 7 × 15, dim 122,880), int8 per-row-scaled,
joint intent+category decoding under a compatibility mask, plus a curated
brand/item lexicon with selective override (personal only), a canonical
taxonomy (26 `cat.*` IDs, 733 aliases — heads do **not** emit these yet),
spelling normalisation/augmentation, hard-case and dev slices, and a
pure-Kotlin inference core + extras (taxonomy consultant, confidence gate,
community anonymiser stub). Amounts/dates/accounts/people are **not**
model outputs; README demo outputs imply slot extraction that lives only
in `hard_cases/slot_extractor.py` (unintegrated) — whole-record accuracy
is unmeasured everywhere.

## Structure

| Area | Contents | State |
|---|---|---|
| Root trainers | `train.py`, `train_store.py`, `train_v2..v5.py`, `eval_v6.py`, `eval_v6b.py` | Working, monolithic, import-coupled (below) |
| Root artifacts | 11 `.npz` heads (v1–v5 both modes), `results*.json`, confusions, v1 `*.jsonl.gz` | Best combo = personal v5 + store v3; rest is history kept in-tree |
| `exp_devset/` | Independent dev generator (836 lines) + `dev.jsonl.gz` (10,764) | The generalisation signal; partially tuned-on since v5 |
| `lexicon/` | 177 entries / 904 variants, matcher, seen/unseen/variant slices | Selective override in production path; unseen-brand weak (12.5% bare, v2-measured) |
| `spelling/` | Normaliser (explicit map + phonetic/skeleton/edit-1), noise, augment, slices | Full normaliser Python-only; Kotlin has explicit-map subset |
| `taxonomy/` | Canonical IDs, similarity/proposal/merge, 14 tests | Solid, stdlib-only; not wired into heads |
| `hard_cases/` | Adversarial expense/transfer slice, slot extractor | Monitored; lexicon hurts it (91.3→89.4 selective) |
| `exp_transformer/` | Tiny-encoder pilot | Comparison only; not the shipped path |
| `kotlin/` | TMDL v1 core (6 files, 1,015 lines), exported bins, parity tool, contract test | Python parity passes; **never compiled** (no JDK) |
| `kotlin-extras/` | Taxonomy/gate/anonymiser (849 lines) | Mirrored by Python reference in `tests/reference/` |
| `tests/` | 38 unittests (gate, anonymiser, taxonomy consultant, Kotlin parity-by-string-match) | All pass (measured) |
| Docs | README, MODEL-CARD, EVAL, PRIVACY-COMPLIANCE, CONTRIBUTING, PUBLISH-*, DECISION, `docs/` | README/EVAL honest and detailed; several stale spots (below) |

## Verified in this audit (measured, not read)

- Headline baseline reproduces exactly from shipped weights — with the
  mixed-head caveat (personal v5+lexicon / store v3 test; store v5 dev).
  See BASELINE.md.
- `python3 -m unittest discover -s tests`: **38/38 pass**.
  `python3 -m unittest discover -s taxonomy`: **14/14 pass**.
  `python3 kotlin/tools/parity_test.py`: **pass, 0 failures** (weights
  byte-identical npz→bin, feature ids == `features_v3`, spelling map ==
  derived EXPLICIT 168 entries, 12+9 sample predictions match).
- `sha256sum -c CHECKSUMS.sha256`: all 4 OK (personal/store npz + bins).
- Exact-text train∩test and dev∩test overlap: 0. Personal shipped test ==
  regenerated test; store shipped test is pre-relabel (see BASELINE.md).
- Footprint 4.94 MB raw + 50 KB lexicon + 3.5 KB labels ≈ 4.99 MB;
  Python single-row latency p50 0.53–0.76 ms on this VM (not a phone).

## Findings, by severity

### P0 — correctness / honesty risks

1. **Mixed-head headline.** "99.0 / 99.6 test, 91.7 / 73.0 dev" mixes
   personal-v5-hybrid, store-v3, and store-v5. README discloses this in
   footnotes; MODEL-CARD headline table does not flag the dev source.
   Regression gates must pin (head, variant, set) tuples — BASELINE.md
   table is the pin.
2. **Test set is not blind** (v3+ training informed by test error classes;
   alpha + lexicon threshold tuned on dev). Disclosed in README/EVAL, but
   any new work that iterates against test will overfit it further. Freeze
   test as regression-only; build the fresh blind set before claiming gains.
3. **Per-head preprocessing divergence is fragile.** Store v3 must *not*
   get spelling normalisation (99.59→98.72 if applied); personal v5 must.
   This lives in trainer import order + a Kotlin flag, not in the npz.
   Personal v5 temperature (0.35) is likewise absent from its npz.
   A single `model.json` manifest per head (features version, normalise
   flag, alpha, temperature, labels, checksum) should be the contract.
4. **Monkey-patched features.** `train_v3.py` replaces `train.features`
   at import; `train_v4.py` inserts `spelling/` into `sys.path` and
   imports bare `normalize`/`augment`. Importing modules in the wrong
   order silently changes every score. Extract one `features.py` with a
   version constant; trainers import it explicitly.
5. **Kotlin never compiled.** No JDK/Kotlin on the VM; `ContractTest.kt`
   and all of `kotlin/` + `kotlin-extras/` are unexecuted. Python parity
   covers weights/features/samples, not Kotlin code paths (personal
   learning, state import/export, CRC, MD5). First Gradle/JDK build is a
   release blocker, already noted in README — keep it that way.
6. **Slot extraction unintegrated and unmeasured.** README demo shows
   amount/person/account/item/quantity; no shipped pipeline produces them
   end-to-end, and no whole-record metric exists. Do not let intent+
   category numbers be read as record accuracy.

### P1 — reproducibility / maintainability

7. **No dependency manifest** (`requirements.txt`/`pyproject.toml` absent;
   NumPy+SciPy assumed), **no git repo**, no CI (`.github/` has only issue
   templates). Retraining overwrites weights/results in place and
   evaluates on final test — there is no safe "reproduce" command.
   `eval_v6b.py` re-tunes the lexicon threshold on dev before touching
   test; README quickstart presents it as plain evaluation.
8. **Training data for v3–v5 not persisted.** Rows are generated in code
   with augmentations/upweights; only v1 jsonl.gz ships. Score-exact
   retrain is unverified and depends on global `random` seeding order
   across five coupled modules.
9. **Stale docs.** MODEL-CARD says Kotlin "planned / not yet shipped /
   Python reference only" (it ships, parity-tested). `docs/ARCHITECTURE.md`
   says char 3–5 grams (actual: 2–6 + suffix/shape/first/last).
   `docs/DATASET.md` omits dev/hard/lexicon/spelling slices and the
   relabel. DECISION.md size goal (1–3 MB) superseded by 4–5 MB in-line.
   EVAL.md is append-only history — accurate, but the current best-system
   summary is at the very end.
10. **Dead weight in tree:** 9 superseded `.npz` heads, `__pycache__/`
    directories, train logs, confusion dumps. Fine for a prototype;
    publish package must exclude them deliberately (PUBLISH-CHECKLIST
    exists; verify it lists them).
11. **Tests are mirror tests.** `tests/` validates Python references and
    string-level Kotlin parity (thresholds, no-network, line caps), not
    model behaviour. There is no regression test pinning baseline scores,
    feature vectors beyond parity samples, or lexicon override behaviour
    on the dev set. Add a frozen-score regression test using BASELINE.md
    numbers (inference-only, fixed threshold).

### P2 — model / data limits (known, quantified in BASELINE.md)

12. Store dev intent is the frontier: due↔payment_received↔sell direction
    semantics (payment_received dev recall 51.6% v5). Category is far
    ahead of intent; item work won't fix this.
13. Personal dev query category flip (`spending↔balance`, whole template
    family, 150 errors) and bn expense→transfer dominate personal errors.
14. Unseen bare brands 12.5% (v2-measured, not re-measured on v5);
    lexicon override still hurts hard cases. Confidence/coverage does
    not transfer across phrasing families (dev store coverage at ≥99%
    precision ≈ 0) — gate thresholds tuned on test are unsafe.
15. Duplicate texts shrink effective n (personal test 7,200 rows / 5,104
    unique); category distribution is intent-driven and imbalanced by
    design. Report unique-text counts alongside n in future evals.

## What is genuinely good

- Honesty posture: synthetic-only caveats at headline prominence, dev gap
  and unseen-brand weakness disclosed, error-class contamination admitted.
- Compatibility-masked joint decoding; amounts masked, never invented.
- Lexicon abstention for ambiguous conglomerates; selective (not full)
  override chosen from hard-case evidence.
- Taxonomy confirmation gate (model never invents a category ID),
  tombstoned merges, Bangla vowel-sign regression test.
- Int8 export with checksums, byte-identical Kotlin bins, CRC'd format,
  personal learning restricted to explicit corrections.
- Community-model disclosure + anonymiser design with no network code.

## Recommended P0 order

1. Pin regression tuples from BASELINE.md as an automated inference-only
   test; freeze test set (regression only, no iteration against it).
2. Per-head manifest (features version, normalise flag, alpha, temperature,
   labels, sha256) consumed by Python eval and Kotlin export alike.
3. Extract `features.py` (kill monkey-patch + sys.path hacks); add
   `requirements.txt`; initialise git before further specialist work lands.
4. Store direction-semantics data/eval work against dev (same-head test+dev
   reporting); fresh blind template family before any gain claim.
5. JDK/Kotlin compile + contract tests; then on-device latency/size proof
   against the ~10 KB headroom under 5 MB.
