# Huge synthetic scaling — agentic / multi-clause heads (candidate only)

Owner directive: train huge synthetic data until plateau, measured gates,
no regression. Candidate artifacts only; **nothing shipped, pushed, or
overwritten**: shipped/agentic weights SHA-256 verified identical
before/after (asserted in the run), `size_manifest.py` still reports
complete assets **1,156,923 B**, and
`tests.test_agentic_head + tests.test_agentic_heads +
tests.test_size_manifest` pass (28 tests).

## Protocol (synthetic only — read the caveat)

New generator `experiments/huge_agentic_data.py`, trainer
`experiments/huge_agentic_scaling.py`. Labels
reminder/task/commitment/order/query/ood; Bangla script / Banglish /
English. Per label: **36 train / 12 dev / 18 test template families**
(12/4/6 per language), template strings and clean surface texts disjoint
across splits (asserted). Slots expanded combinatorially (acts
verb×object, items×modifiers, named persons, places×areas, times,
quantities, amounts, neutral discourse prefix + scene adjunct on
low-slot families); train-only typo/punctuation noise. Hashed n-gram
logistic regression (word uni/bigrams + char 3–5-grams, CRC32), Adam,
int8 per-class quantization. **Stages, dim, temperature and threshold
were selected on dev only; test was evaluated once for the selected
candidate** (compound composition was later cleaned of discourse
prefixes/internal commas and recomputed from the saved candidate with
`--compound-only`; candidate unchanged, naive-join numbers kept in the
results JSON).

Honest limits: one author wrote all templates; slot vocabulary and cue
lexemes recur across splits by necessity; some act slot combinations are
semantically odd ("water the passport") — label-neutral filler, not
realistic utterances. This measures **construction generalisation on
synthetic data**, not real-world accuracy. No user utterances were used.
Dev and test family difficulty differs (test is easier here), so dev is
the selection number and test must not be cherry-picked.

## Row scaling: plateau at the smallest stage (dev, n=9,000)

Nested train subsets, dim 8,192, temperature + threshold fitted on dev:

| Rows/label | Train rows | Dev acc | Dev macro-F1 | Acc w/ abstain | OOD abstain | Coverage | ECE raw→temp |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 500 | 3,000 | **0.8009** | **0.7970** | 0.8010 | 0.9693 | 0.9765 | 0.0975→0.0252 |
| 2,000 | 12,000 | 0.7963 | 0.7904 | 0.7966 | 0.9787 | 0.9777 | 0.0904→0.0474 |
| 8,000 | 48,000 | 0.7987 | 0.7918 | 0.7987 | 0.9727 | 0.9832 | 0.0740→0.0554 |
| 32,000 | 192,000 | 0.7938 | 0.7870 | 0.7939 | 0.9753 | 0.9769 | 0.0517→0.0506 |
| 64,000 | 384,000 | 0.7931 | 0.7861 | 0.7931 | 0.9700 | 0.9835 | 0.0470→0.0513 |

128× more rows bought **−1.09 pp** dev macro-F1 (gains per step:
−0.66, +0.14, −0.48, −0.09 pp; the strict "last two gains <0.3 pp"
plateau flag is therefore false only because of the −0.48 pp step —
practically this is a flat/declining plateau from 500 rows/label).
Per-language dev accuracy-with-abstain at 500/label: Banglish 0.7873,
Bangla 0.8190, English 0.7967. More rows only improved raw calibration
(ECE 0.0975→0.0470 before temperature scaling).

## Template-family scaling: diversity is the driver

Fixed 48,000 train rows (8,000/label), varying train families used:

| Families | Dev acc | Dev macro-F1 | OOD abstain |
|---:|---:|---:|---:|
| 52 (25%) | 0.6560 | 0.6492 | 0.9500 |
| 104 (50%) | 0.7608 | 0.7642 | 0.9520 |
| 216 (100%) | 0.7926 | 0.7867 | 0.9727 |

**+13.75 pp macro-F1 from family diversity at fixed rows, vs −1.09 pp
from 128× rows at fixed families.** Future synthetic effort belongs in
new constructions (ideally independently authored), not row volume.
This also explains the earlier heads: 15 train families/label →
71.63% held-out; 36 families/label here → ~80% dev.

## Selected candidate and held-out test (once, int8)

Selection rule (predeclared): smallest stage within 0.2 pp dev macro-F1
of best → 500/label; dim sweep at that stage on dev: 2,048→F1 0.7815,
4,096→0.7863, 8,192→0.7970, **16,384→0.8011** (chosen; raw int8
98,304 B). Temperature 0.5927, threshold 0.05 (grid low edge — the
`ood` class does the abstention work, as before).

Test (n=18,000, held-out families, int8): **accuracy 0.8879,
macro-F1 0.8875**, accuracy-with-abstain 0.8879, in-domain coverage
0.9791, selective accuracy 0.8908, **OOD abstention 0.9663**,
ECE 0.0356, Brier 0.1757, NLL 0.3587. Per language (with abstain):
Banglish 0.9060, Bangla 0.9118, English 0.8460. Per-label F1:
reminder 0.8501, task 0.8411, commitment 0.8057, order 0.9734,
query 0.9213, ood 0.9332. Float accuracy 0.8875 — quantization cost
nil. One-typo noisy test: accuracy 0.8790, macro-F1 0.8786, OOD
abstention 0.9560. Remember test families are easier than dev
(0.8879 vs ~0.80); the dev number is the honest selection estimate.

Size: candidate file **68,331 B** (`huge_agentic_candidate_int8.npz`,
main + direction heads; gzip-9 66,704 B). Assets + candidate would be
1,225,254 B, still far under the 5,000,000 B budget — size is not the
blocker; quality gates below are.

## Multi-clause: clause head fine, existing splitter is the bottleneck

Compounds composed from held-out single clauses (2–3 clauses,
ar/tarpor/kintu/and/then/but/`;` connectors):

| Split | n | Oracle-split clause acc | Split-count acc | Exact sequence | Clause acc (split ok) |
|---|---:|---:|---:|---:|---:|
| dev | 3,000 | 0.7886 | 0.4703 | 0.3167 | 0.8292 |
| test | 6,000 | 0.8802 | 0.4560 | 0.3517 | 0.8849 |

The deterministic `agentic_heads` splitter under-splits held-out
phrasings (its verb-ish/cue lists don't cover them): 3,264/6,000 test
compounds got the wrong clause count, almost all under-split. End-to-end
multi-clause therefore **fails its gate today** even though the clause
classifier is at single-clause level under oracle splits. Fix belongs
in splitter cue coverage / a learned splitter, regression-checked
against the probe (probe compound split-count is 24/24) — a separate
task; the shipped splitter was not modified here.

## Direction head: measured, weak, do not ship

Direction task (self_to_other / other_to_self / self_only /
other_to_other / unknown; 18/9/12 families per class), dim 4,096.
Dev macro-F1 by rows/class: 500→0.6961, 2,000→**0.6984** (chosen),
8,000→0.6863, 16,000→0.6801 — same row plateau. Test (n=10,000):
accuracy **0.5967**, macro-F1 0.5813, unknown abstention 0.8885;
self_to_other recall only 0.1600 on held-out paraphrases. The existing
rule directionality (probe 20/20) remains better; this learned
direction head is **not** a replacement.

## Transfer checks (candidate only, no rules)

- Original `agentic_head` held-out test (n=2,880; candidate never
  trained on those rows/templates, cue lexemes overlap): accuracy
  **0.8243**, macro-F1 0.8217 vs the original head's 0.7163/0.7171 —
  but OOD abstention **0.8063** vs original 0.9917, coverage 0.9475.
  Per language: Banglish 0.8962, Bangla 0.8961, English 0.6835.
- `agentic_heads` probe, candidate alone: single **78/100**, compound
  exact 20/24 (split-count 24/24, clause acc 0.9167) vs hybrid
  100/100 and 24/24. The candidate alone does **not** replace the
  hybrid; whether it improves the hybrid as its trained component is
  untested and is the right next experiment.

## Gates / verdict

- Plateau: **reached** — 128× rows, no dev gain; family diversity is
  the lever (+13.75 pp at fixed rows).
- No regression: protected hashes unchanged, assets 1,156,923 B,
  28 relevant tests pass, nothing pushed/overwritten.
- Size: pass (68,331 B candidate).
- OOD abstention: 0.9663 on own test, but 0.8063 on transfer — not
  yet trustworthy as a standalone abstainer.
- Multi-clause end-to-end: **fail** (splitter under-splits held-out
  phrasings; exact sequence 0.3517 test).
- Direction learned head: **fail** (0.5967 test); keep rules.
- Ship decision: **do not ship as-is.** Next steps in order: (1) test
  candidate as the hybrid's trained component against probe + dev;
  (2) splitter cue expansion with probe regression; (3) more
  independently authored template families at modest rows/label;
  (4) consented real utterances before any real-world claim.

## Files

- `experiments/huge_agentic_data.py` — generator (main + direction +
  compound composition)
- `experiments/huge_agentic_scaling.py` — staged trainer/evaluator
  (`--max-per-label`, `--compound-only`)
- `experiments/outputs/huge_agentic_checkpoint.json` — per-stage
  checkpoint (written after every stage)
- `experiments/outputs/huge_agentic_results.json` — full exact results
- `experiments/outputs/huge_agentic_candidate_int8.npz` — candidate
  weights (68,331 B), not in `size_manifest.py`, not shipped

Reproduce: `python3 -m experiments.huge_agentic_scaling
--max-per-label 64000` (generates 384,000 train rows; ~15 min on this
VM under concurrent load).
