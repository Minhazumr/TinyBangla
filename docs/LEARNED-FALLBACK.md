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
