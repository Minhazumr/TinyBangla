# Learned two-head fallback (wired 2026-12-18)

Gemini decision 2026-12-18 03:18 (tracker Chats): wire the
`relabel+subtype` two-head as a strictly fallback-only layer and
measure on untouched Round 5 instead of more burned-set CV.

## What shipped

- `agentic_heads/fallback.py` + `fallback_weights.py` (Python) and
  `kotlin/.../AgenticFallback.kt` + `AgenticFallbackWeights.kt`
  (Kotlin parity, weights verbatim, pinned by
  `tests/test_learned_fallback.py`).
- Head A: 5-class intent (reminder/task/commitment/order/query),
  trained in-domain only. Head B: binary in/ood gate, so OOD mass
  never competes inside the intent softmax. DIM=8192 hashed
  char 3-5 + word uni/bigram features, amounts masked, int8
  per-row scales. Raw weights 57,344 B; complete assets
  1,352,430 B (headroom 647,570 B under the 2 MB cap).
- Training data: burned rounds 1-4 with training-only relabels
  (weight 3) + paraphrase/subtype pool (weight 1; narrow imperative
  contrast pairs dropped — confirmed harmful 2026-12-18 03:00).
  Frozen eval files untouched.
- Fusion: invoked ONLY when the rule+model hybrid leaves a clause
  unresolved for `insufficient_evidence` / `rule_model_disagree` /
  `close_evidence`. Never vetoes rule agreement or a resolved
  label; vague-referent and all deterministic safety guards run
  after it on its label. Source reported as `learned-fallback`.

## Operating point

Held-out 20% paraphrase proxy sweep (2026-12-18 04:00):
tau=0.35 / margin=0.05 / tb=0.65 gave 20 rescues / 1 rescue-FA /
0 OOD-FA, better than tau=0.38 (14/1/0) and safer than tb=0.60
(23/2/0). Gate: p_top >= 0.35, margin >= 0.05, p_in >= 0.65.

## Regression check at wire time

- blind1/blind2: identical with fallback on vs off (inert there).
- Burned round4 agentic 237/240, round4 OOD ask 100/100,
  fresh3 agentic 230/240, fresh3 OOD ask 100/100 (informed sets,
  disclosed — not untouched evidence).
- Python suite green; Kotlin agentic parity 306/306 after golden
  regeneration (1 golden changed: fallback now resolves it).

Untouched evidence is Round 5 (240 agentic + 240 txn + 120 OOD),
frozen and hashed before eval. Candidate transaction weights and
the Kotlin txn-frame port stay held until Round 5 passes and
Minhaz gives the ship go-ahead. No release before the hard target
(docs/HARD-TARGET.md) is met and Gemini verifies.

## Adam dual16k upgrade (2026-12-18 17:00, Gemini 16:39 approve)

- Sweep on clean R1-R7 LORO (zero new data, Round 8 held):
  baseline dual16k 91.67% HeadA+TO / HeadB recall@OOD95 87.8%;
  l2=1e-4 92.71%/90.6%; l2=3e-5 92.78%/90.8%; epochs450 no gain;
  struct_w=0.1 + l2=1e-4 **93.12% / 90.5%** (task 251/288,
  order 253/288, reminder 274, commitment 283, query 280) — kept
  per Gemini rule (strictly beats baseline, struct_w<=0.1).
- Txn bonus: Adam+dual16k LORO personal 562/600=93.67% and store
  562/600=93.67% (GD dim8192 was 91.33%/91.00%; Adam dim8192
  control 93.50%/92.50%). Txn heads not rewired this loop.
- Wired: Head A + Head B + TO head, DIM=16384 dual-view
  Bangla->Latin grams + 28 structural features (w=0.1), int8,
  trained burned R1-R7 (w3) + learned pool (w1), Python+Kotlin
  parity, AgenticGoldens.kt regenerated (308 cases).
- Operating point tau=0.55 / margin=0.10 / tb=0.50; weak-cue
  HeadB veto pin<0.15 (0.30 vetoed concrete weak cues
  "chal lagbe" pin=0.182, conditional commitment pin=0.183);
  fallback requires >=1 rule evidence (zero-evidence literal
  "put the rice on the plate" must ask); negated-imperative
  correction guard ("rickshaw dako na") added Py+Kotlin.
- Informed pooled burned R1-R7 hybrid: ok 1396->1400/1440,
  FA 42->38/2048, OOD-ask 585->589/608, fallback rescues 16/16.
  Learned-only LORO strict policy (pin>=0.6/top>=0.5/margin>=0.25
  on l2=1e-4 OOF): resolved-ok 1103/1440, FA 1.90%, OOD-ask
  599/608 — hard target (95% resolved) NOT met, Round 8 held
  for Gemini GO after CI GREEN.
- Suite 303 OK, complete assets 1,516,497 B (headroom 483,503 B
  under 2 MB cap).
