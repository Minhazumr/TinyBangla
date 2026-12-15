# Agentic intent head prototype — reminder / task / commitment / order / query

Trained lightweight head in `agentic_head/` (numpy only, offline,
Bangla script / Banglish / English). Prototype only: not shipped, not in
`size_manifest.py`, no Kotlin port, and it does not import, read, or
modify shipped transaction weights or labels (source-scan test +
SHA-256 of all 13 root `*.npz` and `kotlin/assets/model/labels.json`
verified identical before/after). No push, no release.

## Labels and boundary definitions

| Label | Meaning |
|---|---|
| `reminder` | ask the system to notify me later ("agamikal 5tay mone koriye dio") |
| `task` | a todo / work item to be done, no purchase, no notification ("report joma deya korte hobe") |
| `commitment` | the speaker promises to do/pay/deliver ("ami shukrobar taka diye dibo") |
| `order` | place a purchase / delivery order for goods ("2 kg chal order koro") |
| `query` | ask for information: price, status, time, place, person ("chal er dam koto?") |
| `ood` → abstain | greetings, opinions, past statements, transaction logs, weather small talk |

Abstain = predicted `ood` class **or** max probability below the
dev-chosen threshold. Output:
`{label|None, status: resolved|abstain, confidence, candidates, reason}`.

## Model

Hashed n-gram logistic regression, same family as the transaction heads:
word unigrams + bigrams, character 3–5-grams inside boundary-padded
words, a `?` marker; blake2b hashing into 8,192 buckets; digits folded
to `#`, Bangla digits to ASCII first. Softmax regression, full-batch
Adam (400 epochs, lr 0.08, L2 1e-4), per-class int8 quantization;
all reported numbers use the dequantized int8 weights unless stated.

**Size (measured): weights file 19,428 B** (`agentic_head/weights_int8.npz`,
compressed); raw int8 payload 49,200 B (8,192×6 weights + scales/bias).
Gate <500 KB: **pass**, with ~25× headroom even uncompressed. Note the
shipped-asset budget warning in SHARED-HEADS.md still applies: this is
not in the ≤5 MB manifest and shipping it needs a budget decision.
Latency: 2.6 ms/predict, Python reference on this VM (hashing-bound);
not a phone number.

## Data — synthetic only, template-family split

Programmatic templates × slot vocabularies (acts, items, persons, times,
days, places, quantities, amounts), plus a neutral discourse prefix
("", "accha, ", "hey, ", …) shared across labels/splits. Per in-domain
label: 15 train / 6 dev / 9 test template families (5/2/3 per language);
`ood`: 24/12/18. **Template strings are disjoint across splits and
surface texts are disjoint** (both asserted in `data.generate()` and in
tests). Balanced classes: train 2,880 (480/label), dev 1,440 (240/label),
test 2,880 (480/label); languages roughly equal per split.

Honest limits of this protocol: slot vocabulary and cue lexemes
("reminder", "order", "mone koriye", "korte hobe") recur across splits
by necessity, and one author wrote all templates. This measures
**construction generalisation on synthetic data**, not real-world
accuracy. No user utterances were used. Threshold was chosen on dev
only; test was evaluated once, after that choice.

## Results (exact, from `agentic_head/results.json`)

| Split | n | Accuracy¹ | Macro-F1 | In-domain coverage | Selective acc.² | OOD abstention |
|---|---:|---:|---:|---:|---:|---:|
| train (int8) | 2,880 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| dev (int8) | 1,440 | 0.7972 | 0.7934 | 0.9258 | 0.8425 | 0.8833 |
| **test held-out templates (int8)** | 2,880 | **0.7163** | **0.7171** | 0.8263 | 0.8003 | **0.9917** |

¹ Abstain counts correct only for true `ood`. ² Accuracy on covered
(non-abstained) in-domain rows.

- Test per language: Banglish 0.7893, Bangla 0.6967, English 0.6639.
- Test float (pre-quantization) accuracy 0.7142 vs int8 0.7163 —
  quantization cost is nil at this size (difference is noise-level).
- Test with one typo per utterance (vowel drop / adjacent swap /
  character drop, seeded): accuracy 0.6920, coverage 0.7842,
  OOD abstention 0.9917.
- Threshold: 0.30, the low edge of the dev grid — dev accuracy fell
  monotonically as τ rose (0.7972 @0.30 → 0.7326 @0.35 → 0.6222 @0.40),
  i.e. probabilities are poorly calibrated and the `ood` class does
  almost all abstention work. Temperature scaling on dev is the known
  next step; it was not applied post-hoc to the held-out run.

Test per-label (support 480 each):

| Label | Precision | Recall | F1 | Main confusions (of 480) |
|---|---:|---:|---:|---|
| reminder | 0.7942 | 0.5146 | 0.6245 | → commitment 104, → task 97, abstain 32 |
| task | 0.6647 | 0.6896 | 0.6769 | abstain 76, → commitment 57 |
| commitment | 0.6128 | 0.5375 | 0.5727 | abstain 111, → task 70, → reminder 41 |
| order | 0.9866 | 0.9229 | 0.9537 | abstain 36 |
| query | 1.0000 | 0.6417 | 0.7817 | abstain 162 |
| ood | 0.5330 | 0.9917 | 0.6934 | → order 4 |

Reading: `order` is nearly solved synthetically; the
reminder/task/commitment triangle is the hard boundary (all three share
act+time slots and differ only in speech-act framing), and held-out
`query` phrasings without "?" mostly abstain rather than mislabel —
the designed failure mode, at a real coverage cost (in-domain coverage
0.8263). Train accuracy 1.0000 vs test 0.7163 is plain template
memorisation headroom: more template families, not more rows per
template, is what this head needs.

## Comparison vs `shared_heads` rule intent (overlap only)

The rule head has a different label space
(question/command/request/correction/confirmation/rejection/comparison/
followup) and was not built for these labels, so this is a coarse
overlap check with an explicit mapping, on the same 2,880 test rows:
query→question; reminder/task/order→{command,request};
commitment→{confirmation}; ood→abstain/ambiguous.

| True label | Rule mapped accuracy | Rule distribution (top) | This head (recall) |
|---|---:|---|---:|
| reminder | 0.0083 | abstain 291, question 117, rejection 54 | 0.5146 |
| task | 0.0250 | abstain 381, question 70 | 0.6896 |
| commitment | 0.0000 | abstain 343, command 107 | 0.5375 |
| order | 0.4125 | abstain 160, command 144, request 54 | 0.9229 |
| query | 0.7667 | question 368, abstain 56 | 0.6417 |
| ood | 0.9500 | abstain 456, question 24 | 0.9917 (abstain) |

Macro mapped accuracy 0.3604 (rule) vs 0.7163 accuracy (this head) —
not like-for-like. The useful signal: the rule head abstains on most
agentic phrasings (its cues don't cover "mone koriye dio" / "korte
hobe" / "kore dibo"), while it remains better at bare `query` recall
because "?" and question words are exact cues. A hybrid (rule question
cue + trained head) is plausible future work, untested here.

## Gates

- Held-out template accuracy reported honestly, synthetic only: **0.7163**
  (n=2,880), with the lexeme/slot-overlap caveat above. No real-world claim.
- Size <500 KB: **19,428 B** file / 49,200 B raw. Pass.
- Abstain on OOD: **0.9917** on held-out OOD templates (476/480);
  dev OOD abstention 0.8833 — the dev/test gap says OOD coverage is
  template-dependent, so treat 0.99 as an upper-bound-style signal.
- Shipped weights/labels untouched; nothing pushed or released.

## Reproduce

```bash
python3 -m agentic_head.train_eval   # retrains, rewrites weights + results.json (~3.5 min on this VM)
python3 -m unittest tests.test_agentic_head -v   # 5 tests
```

## Known limits / next steps

- Synthetic ceiling as above; needs consented, independently authored
  Bangla/Banglish utterances (misspellings, code-switching) before any
  real claim — same blind-eval requirement as the transaction heads.
- Poor probability calibration; add dev-fitted temperature scaling
  before trusting `confidence` or a higher abstain threshold.
- Reminder/task/commitment boundary needs either many more template
  families or slot-aware features (actor, notify-verb, deadline) from
  the shared temporal/context heads.
- Single-label only; mixed utterances ("order koro, ar mone koriye dio")
  will pick one or abstain.
