# TinyBangla ground-up v2 — architecture proposal (DDEP-12)

Owner order 2026-12-25: smarter from ground, easily advance with new
proposed heads to 95%+ per head, >1M params, <3MB, dev only, Council,
no main/README/release until verified fresh.

## Why ground-up
Current system = separate hashed n-gram logistic heads + rule hybrid.
Fresh R13: agentic 81.67/FA5.83, OOD 88.89, store 92.50, personal 92.50.
Linear heads plateau; MLP-on-burned-pool failed FA/OOD gates (R16/R17);
synthetic authoring exhausted. The one proven nonlinear win:
exp_transformer encoder (char emb-bag + word CNN) personal combined
96.8% template-heldout vs 89.8% linear, 1.37M params, 1.48MB int8.

## Trunk (shared, frozen per major version)
- Hashed char 3–6gram embedding bag, dual-view (original +
  Bangla→Latin transliteration, shared table, view embedding)
- Word embeddings + CNN k1/2/3(/4) max-pool (phrase/order signal)
- Structured features: amount/person/account/negation/future/question/
  script-ratio/position (symbolic, ~0 params)
- Trunk MLP with mode-embedding FiLM conditioning (personal/store/
  agentic semantics conflict; condition, don't interfere)
- Rule/lexicon hybrid retained as veto layer (proven pooled win);
  neural resolves the rest; OOD/abstain head vetoes weak hits.

Prototype trained this run (pre-registered, PREREG.md): char 32768×48
+ word 8192×32 CNN 64/64/64 → hidden 256, 10 linear heads,
1,925,375 params. Council critique (architecture specialist) says this
over-funds char table; production allocation should be char 20480×48
dual-view + word 8192×40 + CNN k1–4 + structured 48d + trunk
368→320→256 + per-head adapters 256→128 ≈ 1.675M neural params,
≈2.11MB artifact with lexicon/tables/calibration, reserve ~600–900KB
for Kotlin increment + ~8 future heads. Total ≈2.7–3.0MB.
Adopt revised allocation if prototype confirms trunk direction;
gate char widening on >1pt LORO sweep.

## Pluggable head interface
Artifact: trunk.tb (immutable, content-addressed) + head-<name>.tbh
per head + manifest.json pinning trunk SHA, feature-spec version
(normaliser, transliteration hash, hash fn+seed, n-gram range),
label list+hash, compat mask, temperature, abstain thresholds,
training-data snapshot hash, eval report hash. Runtime refuses
trunk/feature mismatch. Head = adapter 256→128 + linear (~35KB);
low-data bootstrap = prototype head (~1KB/label). New head: freeze
trunk, cache embeddings, head-only training, nested-LORO thresholds,
promotion gate = beat incumbent on author-heldout fresh-style set
AND FA ≤1% AND no golden-set regression (frozen trunk ⇒ other heads
cannot regress). Trunk upgrade = major version, retrain all heads.

## Heads: current + new
Current: personal_intent(4), personal_cat(17), store_intent(7),
store_cat(13), agentic(6 incl ood/abstain).
New, prototyped this run (derived labels, existing data):
- language en/bn/bl — script routing/normalisation choice
- domain_router personal/store/agentic — mode-free single entry
- money_direction in/out/neutral — BASE sign guardrail
- amount_present yes/no — extraction trigger
- channel bkash/nagad/rocket/bank/none — account slot prior
New, design-only (need labelled data): temporal/when, person/entity
presence, negation scope, category-consult (new-category check),
confirmation-risk calibration. Each: own data source, eval gate,
~35KB adapter cost, no trunk retrain.

## Honest path to 95% per head
Architecture alone: no. Expected fresh gain same-data ≈ +2–5pt
agentic, +1–3pt txn, FA halved with calibration/abstention at
coverage cost. Closing levers, in order: (1) rubric lock — double-
label 600 agentic rows, measure task/order agreement; if <95%,
sharpen rubric or merge/ask-state boundary; (2) human data —
agentic 2–3k/label incl task/order minimal pairs + 3k OOD hard
negatives, txn 1–1.5k/intent/head with item diversity, consented
real messages preferred; (3) hybrid veto retained; (4) report
resolved-ok/FA/coverage triple per head; (5) fresh claims need
n≥600/head, ≥120/label (n=240 observed-95% CI ≈91.5–97.1%).

## Inference (entry Android, estimate, verify on device)
~0.4M MACs/utterance; warm p50 1–4ms (text pipeline dominates),
p95 <10ms, cold 20–60ms mmap page-in, RAM ~2.2MB weights mmap +
<200KB workspace. Requires integer rolling hash (not MD5/ngram),
dequantise-on-lookup, precompiled lexicon.

## BASE-use gate (owner question 2026-12-25)
Current TB verdict: confirmation-first assist only. R13 personal/store
joint 92.50, pooled txn FA 0.57%, personal FA 0%, store FA 1.18% /
auto_ok 70% — NOT silent auto-record. Agentic 81.67 not autonomous.
New architecture BASE mode, hard rules:
- Deterministic parser guardrail owns amount/date/account extraction;
  model never invents money, never writes records directly.
- Model output = proposal card (intent/category/direction/channel +
  confidence) -> user confirmation -> record; undo + audit trail on
  every accepted proposal; low confidence / OOD -> ask, never guess.
- Personal/Business isolation: domain_router + mode FiLM conditioning;
  heads never mix records across modes; store proposals never enter
  Personal ledger and vice versa.
- money_direction + amount_present + channel heads are BASE guardrail
  signals, not authority: parser + user confirm override them.
- Promotion gate for any auto-record: fresh per-head >=95% AND
  FA <=1% AND coverage reported, n>=600/head. Until then assist-only.
BASE-relevant metrics reported separately from general agentic:
personal intent/cat/combined, store intent/cat/combined, direction,
amount_present, channel, domain_router, per-language slices.
