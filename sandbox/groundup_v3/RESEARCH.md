# TinyBangla V3 — DDEP-13 research (architecture + language/runtime)

Owner orders 2026-12-25: DDEP research V3 architecture + language;
"super smart like llms"; Android + iOS primary, Windows optional;
much better than R10, all new heads + agentic heads; size cap up to
**4MB** (supersedes <3MB for V3), parameter count Mizu decides;
target fresh 95%/head, FA≤1%. No main/README/release change.

## Brutal limits first
- 4MB cannot hold an LLM (TinyBERT-4 14.5M params, smallest static
  embedding models ~8MB). "LLM-smart" = measurable behaviours on a
  narrow task: paraphrase consistency, unseen synonyms/brands,
  negation/direction flips, compound clauses, ask-when-unsure,
  code-switch/spelling slices, slot invariance, temporal/entity.
  Fresh-test each: sealed human-authored, double-labelled,
  n≥300/behaviour pooled, ≥100/language (en/bn/bl).
- No architecture reaches fresh 95%/head FA≤1% on current
  synthetic-only data. Store joint capped ~93–94% by due/payment
  random-category label defect until schema fix. Agentic capped by
  rubric/task-order ambiguity + zero human rows. Need ~25k consented
  human train rows + ~2.2k sealed fresh (DDEP-12 estimate).
- R10 incumbent fresh: agentic 94.2 FA2.92, OOD ask 97.5, txn 97.5.
  V3 must beat it on fresh, not template-heldout, to ship.
- BASE: confirmation-first assist only; parser owns amount/date/
  account; no auto-record until fresh ≥95/head, FA≤1%, n≥600/head.

## Architecture ranking (LLM-like behaviour per byte)
1. **(b) Specialist encoders + shared features only**, evolved with
   (c) rule veto, (e-lite) prototype/kNN abstention, offline
   LLM-teacher distillation as training method. Specialist personal
   96.8% template-heldout beat v2 trunk (personal 93.7–94.0, store
   58.6–63.8, agentic 65.0–70.6, OOD ask 69–77; interference real).
   Shared = normaliser, transliteration dual-view, hash spec,
   structured features — no shared learned trunk. Per-domain
   calibration/thresholds; BASE explicit Personal/Store mode, no
   router cross-ledger risk. New head = adapter on relevant
   specialist ~10–35KB; new domain = new specialist ~0.5MB.
2. **(a) Shared trunk + FiLM adapters** — best pluggability (~35KB/
   head, frozen trunk), only if EXP1 overturns interference evidence.
3. **(c) R10 hybrid evolved** — proven FA/OOD today, safety fallback,
   linear/rule ceiling on paraphrase/unseen synonyms.
4. (e) Retrieval/kNN+linear — best OOD/abstention per byte as layer
   (2k prototypes×128d int8 = 256KB), not sole classifier.
5. (d) Tiny transformer/SSM — vocab embedding eats budget, one shared
   encoder re-imports interference, no ≤4MB Bangla pretrained weights,
   ~70k synthetic rows cannot pretrain; SSM advantage is long
   context, utterances short. Kernel parity hardest.
6. (f) Frozen distilled LM embeddings — infeasible <4MB shipped;
   as offline teacher into (b): highest value. Teacher paraphrases =
   synthetic, never human/fresh; licence/ToS + Banglish error check.

LLM-like levers ranked: distilled specialist student (soft labels,
hard negatives, paraphrase consistency) > semantic heads
(negation/direction/temporal/entity/clause-count, ~8–35KB each) >
structured decoding (compat mask, joint argmax, ask state, ~0
params) > retrieval prototypes + on-device user corrections >
tiny transformer. Optional heavier tier: downloadable ~15MB+ pack
or BYOK reranker, opt-in non-core, never BASE auto-record authority.

## 4MB budget allocation (picked: 4MB cap, ~3.6MB used)
Int8 weights (1B/param), int4 only for char tables if EXP1 shows
<0.3pt loss (saves ~0.5MB, kernel complexity — not default).

| Component | Params | Bytes |
|---|---:|---:|
| Personal specialist (char 16384×48 dual-view + word 6144×32 CNN + MLP) | ~1.05M | ~1.05MB |
| Store specialist (char 12288×48 + word 4096×32 CNN + MLP) | ~0.80M | ~0.80MB |
| Agentic specialist (char 12288×48 + word 4096×32 CNN + MLP) | ~0.80M | ~0.80MB |
| Semantic/new heads ×10 (language, router, money_direction, amount, channel, temporal, entity, negation, category-consult, confirmation-risk) adapters+linear | ~0.25M | ~0.25MB |
| Agentic 5 heads + personal/store intent/cat heads (in specialists above, adapters) | incl. | incl. |
| Retrieval prototypes 3,000×128 int8 | — | 0.38MB |
| Lexicon/taxonomy/spelling/normalisation tables | — | ~0.25MB |
| Manifest/calibration/thresholds | — | ~0.05MB |
| **Total artifact** | **~2.9M params** | **~3.58MB** |
| Reserve future heads (~12 adapters) | | ~0.42MB |

Runtime code counted separately per platform: Rust core ~0.3–0.7MB
.so/static per ABI (UniFFI anchor 626KB stripped arm64); KMP ~0
native. Model cap 4MB excludes runtime; total app delta ~4.3–4.7MB.

Size-vs-accuracy tradeoff (estimates, EXP1 verifies):
- 2MB: shrink char tables/specialists ~40%, drop prototypes to 1k;
  est. −2–4pt agentic/store, FA worse. R10-class, not "much better".
- 3MB: specialists ~0.65M each, prototypes 2k; est. −1–2pt vs 4MB.
- **4MB picked**: full specialists + 10 new heads + prototypes +
  reserve. Owner wants much better than R10 with all heads; 2–3MB
  forces dropping heads or capacity that buys the gain. Entry
  Android still fine: one specialist runs per utterance, ~0.5M MACs,
  est. p50 1–5ms, mmap RAM ~3.6MB.

## Language/runtime ranking (Android+iOS decide, Windows bonus)
1. **Rust core, custom int8 runtime, UniFFI Kotlin+Swift (+Python
   reference/tests), C ABI under.** ~0.3–0.7MB/ABI, NEON int8,
   mmap, single deterministic implementation kills parity
   triplication, best head-swap/retrieval, FAIR Rust reuse, Windows
   free. Costs: native CI, 16KB page alignment (Play targetSdk35+),
   crash debugging, owner opacity.
2. **KMP pure-Kotlin custom int8** — simplest maintainer story, zero
   native size, Play 16KB exempt; kernel speed + Kotlin/Native mmap
   risk; Windows Tier-3. Same file format = runtime swap fallback.
3. ONNX Runtime Mobile custom minimal — prebuilt 3.2MB+ arm64 to
   24.4MB AAR dwarfs model; self-build burden. Reserve for optional
   heavier pack (single .onnx Android/iOS/Windows).
4. ExecuTorch selective — AAR ~6.8MiB/2 ABIs prebuilt, PyTorch
   lock-in, experimental Kotlin API.
5. LiteRT/TFLite bundled ~8.9MB arm64 native; Play-services variant
   GMS-dependent, rejected core. NNAPI deprecated Android 15.
6. Python reference + generated Kotlin/Swift — codegen drift ×3.
7. Kotlin-only Android — fails iOS-primary.
CoreML: zero size iOS, second format/parity; optional pack only.
Format-first: own `.tb` container (mmap int8 + manifest hashes) is
the real lock-in decision; pack = data only, no downloaded code
(Play/App Store policy).

## Deciding experiments (pre-registered, existing data only)
**EXP1 architecture** (no fresh claims, no new synthetic authoring;
teacher soft-labels existing rows in B-Distill only): arms A trunk+
FiLM, B specialists+veto+prototypes (+ablation), B-Distill, C R10
evolved, D tiny transformer 2L d128, E linear+kNN; equal ≤3.6MB
int8, equal rows. Splits template/author-disjoint frozen+hashed,
near-dup decontamination, language-stratified; LORO A/B/C;
thresholds dev/OOF only, test once; seeds A/B/B-Distill ×3, D ×2.
Metrics per-head joint (store raw + defect-masked), FA/cross-FA/OOD
ask, coverage at FA≤1%, resolved-ok/FA/coverage, per-language worst
slice, ECE, negation/direction slices, exact params/bytes/MACs,
simulated pluggable-head holdout. Decision: B wins if macro ≥A+2pt,
no head >1pt worse, FA at matched coverage ≤A. A wins only within
1pt macro + better FA/pluggable. Neither beats C by ≥2pt macro at
FA≤C+0.5 → stop ground-up, evolve C. D/E need ≥B+3pt. B-Distill
adopted if agentic/worst-language +≥1.5pt, FA not worse. ~3–4h VM
CPU. Winner earns human-data collection + sealed fresh; ships nothing.
**Spike runtime** (≤1 day): same kernel Rust+UniFFI vs KMP Kotlin;
APK/IPA delta per ABI, p50/p95/p99 entry Android + older iPhone,
RAM, cold load, golden exact-match, 16KB check. KMP wins if p95
<6ms both + exact goldens + size delta <300KB; Rust wins if KMP p95
>10ms or >2× Rust or platform workarounds >200 lines. Tie → Rust.

## Prerequisites before any 95 claim
Store schema fix (due→due_account, payment→payment_account, or
category scored only when item present; mask defect rows in
training), rubric lock (double-label 600 agentic, task/order
agreement), ~25k consented human rows (counsel/consent first),
~2.2k sealed fresh n≥600/head, entry-device latency measurement.

## Dissent preserved
- Trunk supporters: 25k human rows + harmonised labels may end
  interference; pluggability wins long-term. EXP1 + human rerun decides.
- R10 supporters: fresh-proven beats template-heldout specialists;
  hence C fallback rule.
- ONNX-first: architecture churn → custom runtime becomes compiler
  project. Counter: op set stable ~12 ops; revisit if it grows.
- KMP-first: Rust native CI/crashes least agent-debuggable, Hanz
  single point of failure. Counter: spike lets KMP win on adequacy.
- Distillation: teacher teaches fluent Banglish errors; FA gate +
  human fresh only promotion evidence.

Sources: v2 PROPOSAL/PREREG/results_v21; TinyBERT/MobileBERT sizes
aclanthology.org/2020.findings-emnlp.372; Model2Vec pypi.org;
fastText ar5iv.labs.arxiv.org/html/1607.01759; MTL adapters
ar5iv.labs.arxiv.org/html/2106.04489; ORT sizes
onnxruntime.ai/docs/build/custom.html, maanavd.github.io mobile
tutorial; LiteRT developers.google.com/edge/litert/migration;
ExecuTorch pytorch.org/blog/introducing-executorch-1-0,
docs.pytorch.org executorch runtime-overview; UniFFI
mozilla.github.io/uniffi-rs; KMP targets kotlinlang.org native
target support; llama2.c github.com/IanSeyler/llama2.c.

## Acceptance gate: "beat R10 by miles" (owner 2026-12-25)
Paired comparison, same sealed fresh set, R10 scored alongside V3,
n≥600/head, ≥120/label, double-labelled human-authored:
- Every head ≥95.0% fresh; weakest head ≥93.0% (R10 order 87.5)
- FA ≤1.0% (R10 2.92), cross-FA reported, OOD ask ≥97.5 (no regress)
- Agentic ≥96.0 (R10 94.2, +1.8 margin), txn ≥98.0 (R10 97.5)
- No head/slice regresses vs R10: per-language worst slice within
  2pt of best; store/personal joint each ≥95 (schema fix prerequisite)
- LLM-behaviour suites ≥90% each: paraphrase pair-consistency,
  negation/direction minimal-pair flips, compound-clause split-or-ask,
  unseen synonym/brand correct-or-ask (confident-wrong ≤1%),
  ask-when-unsure FA≤1 at stated coverage
- Coverage reported with every accuracy; resolved-ok/FA/coverage
  triple, no accuracy bought by silent coverage collapse
Plain truth: architecture+4MB alone cannot deliver this margin.
Same-data expected gain +2–5pt agentic, +1–3pt txn, FA halved at
coverage cost — order head and FA gate still fail without data.
Gap closes with: store schema fix + rubric lock + ~25k consented
human train rows (agentic 2k/label + OOD 2k, personal 1.5k/intent,
store 1k/intent, ≥100 contributors, counsel/consent) + ~2.2k sealed
fresh eval. Parameters buy capacity; human data buys the miles.

## Tiny-LLM evidence update (2026-12-25, DDEP-13 G106)
Owner saw a few-KB LLM that chats. Verified examples: Tiny LM 64KB
program, rules + 11,232-param chat model, 4MB tier = 3.9M-param int8
transformer; LLamaTritLLM ternary 106k params, 28.9KB file; USTM-1
155k params ~98KB MXFP4, chats on Casio calculator 1.1 tok/s;
stories260K 260k params ~1MB fp32 coherent narrow-domain stories.
Implication: size-infeasibility against (d) tiny transformer is dead
at 4MB cap (int8 ~3.9M params, int4/ternary 2–8x more). Ranking
re-examined: (d) #5 -> #3 challenger as per-domain tiny transformer
specialists, tiny char/byte vocab (Bangla/Banglish/EN), LLM-teacher
distilled, classification/abstain heads primary. Specialists+veto+
prototypes stay #1 (only template-heldout evidence), trunk #2, R10
evolved #4 fallback, kNN layer #5, frozen LM #6 teacher-only.
Caveats unchanged: chat coherence != FA≤1% structured classification;
English tiny-vocab examples, Bangla tokenisation unproven; synthetic
data gate stands (~25k human + 2.2k sealed fresh); shared transformer
re-imports interference. EXP1 arm D upgraded: equal-budget tiny
transformer specialists ≤3.6MB int8 (+int4 arm D2), same decision
rule (≥B+3pt macro). No EXP1/build until Minhaz authority
confirmation + Gemini judgment.
