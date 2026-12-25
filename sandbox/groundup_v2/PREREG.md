# Ground-up v2 — pre-registration (written BEFORE training, 2026-12-25)

Owner order: smarter from ground, pluggable new head, 95%+ per head,
>1M params, <3MB artifact, dev only, no main/README/release.

## Architecture (frozen for this run)
Shared trunk: hashed char 3-6gram embedding bag 32768x48 +
word embeddings 8192x32 + CNN k1/2/3 filters 64/64/64 max-pool,
concat 240 -> hidden 256 ReLU dropout 0.15.
Pluggable linear heads on hidden: personal_intent(4), personal_cat(17),
store_intent(7), store_cat(13), agentic(6 incl ood).
New head = new linear layer on frozen trunk (head-only training),
versioned in artifact manifest; trunk unchanged.

## Data (existing legitimate only, no new synthetic authoring)
- personal: train.jsonl.gz 26400 train / test.jsonl.gz 7200 held-out
- store: store_train.jsonl.gz 33600 / store_test.jsonl.gz 9450 held-out
- agentic: agentic_head.data.generate() train 2880 / dev 1440 / test 2880
  (template-disjoint splits; synthetic, construction generalisation only)
Test sets are template-heldout, NOT fresh human data. No fresh-95 claim
can be made from this run; fresh protocol = consented human set,
>=200/head/language slice, sealed before scoring (future gate).

## Training (frozen)
Multi-task masked CE, label smoothing 0.02, Adam lr 3e-3 cosine,
batch 512, 6 epochs, seed 0, agentic rows oversampled x4,
wd 1e-4 dense only. Epoch count fixed a priori (exp_transformer pilot:
peak ~epoch 3-5, then overfit). No test-set tuning; single final eval.
Int8 per-row quantization after training; report float + int8.

## Metrics per head
intent acc, category acc, combined (joint argmax w/ compat mask for
personal; plain joint for store), agentic acc, OOD ask (true ood ->
pred ood), FA (true ood -> pred non-ood), cross-FA (true non-ood ->
pred ood), per-language slices, params exact, artifact bytes exact.
Baselines: R13 fresh (agentic 81.67 FA5.83 OOD88.89 store92.50
personal92.50) — different distribution, comparison indicative only.

## Addendum (owner clarification, before training): NEW proposed heads
Current heads: personal_intent, personal_cat, store_intent, store_cat,
agentic (incl ood/abstain).
New heads prototyped this run (derived labels from existing data):
- language (en/bn/bl): script routing, normalisation choice. Labels in data.
- domain_router (personal/store/agentic): one entry point, mode-free UX.
  Labels = dataset source.
- money_direction (in/out/neutral): BASE sign guardrail, never invent money.
  Labels mapped from intent.
- amount_present (yes/no): extraction trigger. Labels from digit presence.
- channel (bkash/nagad/rocket/bank/none): account slot prior.
  Labels lexicon-derived from text (weak; reported as derived-label acc).
Future heads (design only, need labelled data): temporal (when),
person/entity presence, negation scope, category-consult (new-category
check), confirmation-risk calibration. Each plugs into frozen trunk:
head-only training, own version + eval gate, no trunk retrain.

## v2.1 amendment (pre-registered after v2.0 result, before v2.1 run)
v2.0 finding: naive shared trunk + linear heads = interference
(personal combined 94.01, store 58.60, agentic 70.56, OOD ask 76.88
template-heldout). v2.1 changes ONLY: (1) mode FiLM conditioning
(domain embedding scale/shift on hidden for personal/store/agentic
adapters; new-head group unconditioned to avoid router leakage),
(2) per-group adapters 256->128 ReLU, heads linear on adapter,
(3) head loss weights agentic x2, store heads x1.5.
Same data/epochs/seed/batch. Single eval, no test tuning.
