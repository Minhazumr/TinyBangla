# Agentic heads — reminders / tasks / commitments / orders / queries

Rule+trained hybrid package in `agentic_heads/` (stdlib-only runtime,
offline, Bangla script / Banglish / English) over compound,
multi-clause utterances. It does **not** import, read, or modify the
transaction model weights, labels, or lexicon assets — a test scans
the runtime sources for those references — so the transaction
accuracy gate cannot regress through this package. Whether to act on
a clause (set the reminder, place the order) stays the app's
decision. Kotlin port landed 2026-12-16 (see below); Python remains the
reference implementation.

## API

```python
from agentic_heads import analyze_agentic, classify_clause, split_clauses

analyze_agentic(text, reference_date=None)
# -> {"text", "status": resolved|ambiguous|abstain,
#     "labels": [...per clause...], "clauses": [...],
#     "needs_confirmation": [...]}
```

`reference_date` is the app-supplied "today" (`date` or ISO string);
without it temporal slots keep their offset and no ISO date is
invented (same contract as `shared_heads`).

Example: `ami kalke Arif ke 500 taka dibo ar 2kg chal pathao` →
labels `["commitment", "order"]`; clause 1 direction
`{actor: self, recipient: arif, flow: self_to_other}`, amount 500;
clause 2 `{actor: other, flow: other_to_self}`, quantity 2 kg.

## Clause splitter (`clauses.py`)

Deterministic. Boundaries: sentence punctuation (`. ; । ! ?`,
terminator kept on the clause because `?` is query evidence),
commas, and conjunctions — addition (`ar/ebong/and/আর/এবং`),
sequence (`tarpor/erpor/then/তারপর/এরপর`), contrast
(`kintu/but/কিন্তু`), alternative (`othoba/or/অথবা`). A conjunction
or comma only splits when **both** sides look clausal (verb-ish
ending, clause cue, English verb, or `?`), so noun coordination
does not split: `chal ar dal kinbo` stays one clause. Each clause
carries `span` (into the original text), `connector`, and
`relation` (`start|addition|sequence|contrast|alternative`).

Inheritance is explicit and narrow: an ambiguous later clause with
positive rule evidence for the previous resolved label continues
that act (`source: "hybrid+inherited"`, actor inherits if unknown).
Nothing is inherited from zero evidence.

## Heads (`heads.py` + `lexicon.py` + `model.py`)

Five labels: `reminder` (surface later: *mone koriye dio, alarm
dao, bhule jeyo na*), `task` (action to do: *pathate hobe, need
to*), `commitment` (speaker promises: *ami dibo, kotha dilam, I
will*), `order` (goods/services delivered to the speaker: *2kg
chal pathao, order dao, lagbe* + quantity), `query` (*koto/kobe/
ki…?, jante chai*).

Hybrid decision per clause:

- **Rules**: weighted whole-phrase cues plus structural patterns
  (sentence-initial interrogative, `ki` question particle,
  `<verb>te hobe / <verb>তে হবে` obligation for any verb,
  1st-person future `-bo/-ব` pattern, imperative+quantity,
  English imperative-initial, `koto taka/din lagbe` = price/duration
  question, not an order).
- **Trained head**: hashed char 3–5 grams + word uni/bigrams,
  amounts masked, CRC32 into 1,024 dims, L2-normalised, logistic
  regression, int8 per-row weights (`weights.py`, 5,120 raw bytes).
  Same recipe family as the transaction heads; stdlib inference.
- Agreement → `source: "hybrid"`; strong rules alone → `"rule"`;
  decisive model with weak rules → `"model"`; disagreement with
  neither decisive → `ambiguous` with ranked `candidates`; both
  weak (including a bare noun like `chal`) → `abstain`, label
  `None`. The app asks instead of guessing.

**Directionality** per clause: `{actor: self|other|both|unknown,
recipient, flow: self_to_other|other_to_self|self|unknown,
evidence}`. Subjects and verb forms decide the actor — possessives
do not (`ami tomar taka ferot dibo` is self-acted). Give-verbs with
a self actor flow `self_to_other`; imperatives (`pathao/dao`) and
orders flow `other_to_self`; buy/bring/receive flow
`other_to_self`. Recipient comes from the `X ke / X কে` pattern.

**Slots** are deterministic extraction only: amount (`500 taka`),
quantity (`2kg`), temporal (via `shared_heads.extract_temporal`,
including ambiguous-direction states), recipient, and a residual
`action_text` candidate (cue/stopword-stripped; not a parsed item).
Negation (`ami taka dibo na`) keeps the label but sets
`polarity: "negative"` + `negated_action` in `needs_confirmation`;
conditionals (`jodi … diye dibo`) likewise flag
`conditional_action`. A reminder with no temporal slot flags
`reminder_time_missing`. The model never invents a value.

## Training (`train.py`, not shipped)

Synthetic templates × slot fillers authored for this head
(Bangla/Banglish/English), 1,773 train rows. Template families
marked dev are **held out of training entirely** (654 rows) and
never folded back in:

| Split | Trained head alone |
|---|---:|
| Train families | 99.94% |
| Held-out template families (dev) | 71.56% |
| Dev after int8 quantisation | 71.56% (unchanged) |

Read that honestly: the trained head memorises constructions and
generalises weakly to unseen phrasings — the same plateau as the
transaction heads (~69% unseen-synonym). That is why it is a
hybrid: rules carry known constructions precisely, the model
covers phrasing variation, and disagreement abstains/asks. No real
user utterances were used anywhere. Reproduce:
`python3 -m agentic_heads.train` (needs numpy; runtime does not).

## Evaluation — synthetic probe, honestly labelled

`agentic_heads/eval_probe.py`: 100 single-clause cases (20/label),
24 compound cases (exact clause-label sequence), 20 directionality
cases (actor + flow), reference date 2026-12-14. Surface forms are
disjoint from runtime and training sources (a test checks that),
**but** cue lexemes overlap by necessity and the probe author is
the system author. The first run scored single 91/100, compound
19/24, direction 15/20; general fixes followed (obligation
construction for any verb, sentence-initial interrogative, `ki`
particle, English-verb clause detection, subject-vs-possessive
actor, `-bo` future pattern, narrow inheritance, two probe cases
whose expected label was itself wrong — a statement clause is not
a task). The probe is therefore a **regression set, not held-out
evidence**. Current result:

| Slice | Correct |
|---|---:|
| single | 100/100 |
| compound (labels + split count) | 24/24 |
| direction | 20/20 |

"Construction does what it was built to do", not real-world
accuracy. Reproduce: `python3 -m agentic_heads.eval_probe`.

## Size and latency (measured, this VM)

| Component | Bytes |
|---|---:|
| `__init__.py` | 3,304 |
| `clauses.py` | 5,772 |
| `heads.py` | 12,667 |
| `lexicon.py` (cue data) | 7,829 |
| `model.py` | 2,519 |
| `weights.py` (int8, base85) | 7,418 |
| **Runtime total (Python source)** | **39,509** |
| Runtime gzip-9 | 16,938 |
| `train.py` / `eval_probe.py` (not shipped) | 7,512 / 11,944 |

Counted in `size_manifest.py`: complete assets **770,290 B**
(headroom 4,229,710 B under the 5,000,000 B budget). Latency per
`analyze_agentic()` over the 124 probe texts ×20 (n=2,480), Python
reference on this VM: **p50 ≈0.49 ms, p95 ≈1.22 ms**. Not a phone
number; no on-device measurement exists. A Kotlin port would ship
compiled code + the 5,120 B int8 weights, not this Python source.

## Transaction regression check

Weights untouched by construction (no imports/reads; source-scan
test) and by hash: SHA-256 of all `*.npz` and
`kotlin/assets/model/*` files identical before and after this
task. `tests.test_shared_heads` still passes (temporal head is
reused read-only).

## Known limits

- Cue/template coverage is the ceiling: unseen synonyms,
  misspellings, and heavy code-switching will abstain, tie as
  ambiguous, or miss. Abstain is the designed failure mode, but
  abstain rate on real text is unmeasured.
- Clause splitting is heuristic: verbless fragments, shared-verb
  coordination (`ami chal ar dal kinbo` is one clause — correct —
  but `ami kinbo ar bikri korbo` relies on both sides looking
  clausal), and comma lists can mis-split or not split.
- Directionality is per clause plus narrow inheritance; no
  multi-turn memory, no coreference beyond `X ke`.
- `action_text` is a residual candidate, not a parsed item/entity;
  brand/item resolution belongs to the lexicon/taxonomy layer.
- Reminder/task boundary: `osudh khete hobe` is a task,
  `mone koriye dio` a reminder; utterances mixing both resolve to
  the stronger evidence or tie as ambiguous.

## Kotlin parity port (2026-12-16)

Additive/opt-in in the Kotlin core, `TinyModel.predict` untouched:
`AgenticLexicon.kt` (generated verbatim from `lexicon.py` +
`weights.py`, pinned by `tests/test_kotlin_agentic_parity.py`),
`AgenticModel.kt` (features/CRC32/int8 proba, base85 decode),
`AgenticClauses.kt`, `AgenticTemporal.kt` (shared_heads temporal,
hand-rolled civil dates, ISO reference-date string),
`AgenticHeads.kt` (rules/`_decide` incl. ood mass/direction/
slots/analyze with inheritance).

Verified by execution on this VM: `AgenticContractTest.kt`
**169 PASS, FAILURES: 0** — 168 differential goldens generated
from Python `analyze_agentic` (probe 100 single + 24 compound +
20 direction + 24 edge cases incl. kokhon/kemon/naki, ৯টায়,
9টা বাজে, negation, conditional, bare-noun abstain) compared
exact per clause: label/status/source/confidence/candidates/
reason/rule scores/model proba/direction/amount/quantity/
action_text/temporal/polarity/conditional/needs/connector/
relation, plus the `_decide` ood-mass branch. Wired into
`kotlin/run_tests.sh` and Gradle `agenticContractTest`.

Parity traps found and fixed: Java Unicode `\w` includes
combining marks, Python's excludes them (cue আসব must match
inside আসবে; clock টায় must not end on a word boundary) — the
port translates `\w`/`\b`/`\d` to Python semantics. Python
`round()` is half-even on the exact binary double; Kotlin
`round()` diverged on confidence 0.8705.

Honest limits: JVM only, no Android/on-device run; spans are
UTF-16 indices (identical for BMP); shipped agentic weights
only — candidate/huge weights are NOT embedded or shipped,
held pending Minhaz go-ahead + held-out/blind eval. This port
removes the Kotlin-parity blocker; it does not ship weights.
