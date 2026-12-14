# Shared heads prototype — intent / temporal / context (Task B)

Separate lightweight rule/feature module in `shared_heads/`
(stdlib only, offline, Bangla script / Banglish / English). It does
**not** import, read, or modify the transaction model weights, labels,
or lexicon assets — a test scans the runtime sources for those
references — so the transaction accuracy gate cannot regress through
this package. Whether to call it, and whether to apply a proposed
context state, stays the app's decision. Python reference only; no
Kotlin port yet.

## API

```python
from shared_heads import analyze, classify_intent, extract_temporal, resolve_context

analyze(text, reference_date=None, state=None)
# -> {"text", "status": resolved|ambiguous|abstain, "intent": {...},
#     "temporal": [...], "context": {...}, "needs_confirmation": [...]}
```

- `reference_date`: app-supplied "today" (`date` or ISO string).
  Without it, relative dates keep `offset_days` but no ISO date is
  invented (`status: unresolved`, `reason: reference_date_missing`).
- `state`: app-supplied current draft entry for context resolution,
  e.g. `{"amount": 500, "quantity": 3, "unit": "kg", "item": "chal",
  "date": "2026-12-15"}` (or the same under `"slots"`). The module
  never mutates it and never invents a slot the state does not have.

## Heads

**Intent** (`intent.py` + cue data in `lexicon.py`): `question`,
`command`, `request`, `correction`, `confirmation`, `rejection`,
`comparison`, `followup`. Weighted whole-phrase cues plus structural
patterns (bare yes/no, `na <number>`, leading conjunction, `?`,
sentence-initial question/command word). A specific intent beats a
generic form (question/command) with comparable evidence; two specific
intents within 1 point tie as `ambiguous` with ranked `candidates`;
evidence below threshold is `abstain` with `label: None`.
`confidence` is an uncalibrated evidence share, not a probability.
A confirmation followed by `?` is `ambiguous`
(confirmation-or-question), not guessed.

**Temporal** (`temporal.py`): relative dates (`ajke/gotokal/agamikal`,
আজকে/গতকাল/আগামীকাল, today/yesterday/tomorrow), `agami/goto porshu`,
`N din/soptaho age|pore` and number words (tin din pore, দুই দিন পরে),
next/last weekday in all three scripts, absolute ISO and
`20 dec 2026`, clock times with daypart (`bikal 5tay` → 17:00,
`sokal 9tay` → 09:00, `5pm`, `17:30`), and deadlines
(`3 diner moddhe`, `agamikal er moddhe`, `by tomorrow`,
`deadline agami shukrobar`, শুক্রবারের মধ্যে) with `relation: by|before`.
Entries: `{kind: date|deadline|time|approx_period, iso, time,
datetime, offset_days, status, surface, span, candidates, reason,
relation}`. Bare `kal`/`porshu`/weekday stay `ambiguous` with
candidate dates; `agami soptahe`/`ei mase` stay `unresolved`
approximate periods; a clock time without daypart (`5tay`) is
`ambiguous` with both candidates; `deadline` with no date is
`unresolved` (`deadline_date_missing`).

**Context** (`context.py`): resolves a follow-up against `state`.
Replace (`actually 450`, `na, 600 hobe`, `450 na 500`, `2kg na 3kg`,
আসলে ৬০০ টাকা, `chal na dal`, date replacement), add (`and 2kg`,
`aro 500 taka dao`, আরও ২ কেজি, g↔kg conversion), negate/remove
(`eta na`, `lagbe na`, `cancel koro`, `bad dao`). Output:
`{status: resolved|ambiguous|unresolved|none, operations: [{op, slot,
old, new, ...}], proposed_state, reason, needs_confirmation}`.
`proposed_state` is `None` whenever status is not `resolved` — the
app is never handed a guessed state. Missing state, slot not in
state, old-value mismatch, unit mismatch, multiple numbers, and
negation without replacement all abstain with a named reason.
A bare number with no correction cue is `none`, not a correction.
Bare-number convention: targets `amount` when present, else
`quantity` when that is the only numeric slot. `and 2kg dal` against
a `chal` entry resolves as `add_item` with `new_line_or_merge` in
`needs_confirmation` and no proposed state, since merge-vs-new-line
is the app's call.

## Evaluation — synthetic probe, honestly labelled

`shared_heads/eval_probe.py`: 150 self-authored cases (intent 80 =
10/label, temporal 40, context 30), reference date 2026-12-14.
Surface templates are disjoint from the runtime modules (a test
checks no eval sentence appears in runtime source), **but** cue
lexemes overlap with `lexicon.py` by necessity — a rule system only
fires on words it knows — and the probe author is the rule author.
Three general fixes were made after the first run exposed failures
(sentence-initial question/command, comparative-marker weight, unit
inside a replacement pair), so the set is now a **regression set, not
held-out evidence**. Result after those fixes:

| Head | Correct | Accuracy |
|---|---:|---:|
| intent | 80/80 | 1.000 |
| temporal | 40/40 | 1.000 |
| context | 30/30 | 1.000 |

Read this as "the construction does what it was built to do", not as
real-world accuracy. No real user utterances were used. Real accuracy
needs consented, independently authored Bangla/Banglish utterances,
including misspellings and code-switching this probe does not cover.
Reproduce: `python3 -m shared_heads.eval_probe`.

## Size and latency (measured, this VM)

| Component | Bytes |
|---|---:|
| `__init__.py` | 2,164 |
| `lexicon.py` (cue data) | 4,736 |
| `intent.py` | 5,202 |
| `temporal.py` | 14,270 |
| `context.py` | 10,096 |
| **Runtime total (Python source)** | **36,468** |
| Runtime gzip-9 | 10,643 |
| `eval_probe.py` (not shipped) | 13,450 |
| `tests/test_shared_heads.py` (not shipped) | 8,428 |

Latency per `analyze()` over the 150 probe texts ×20 (n=3,000),
Python reference on this VM: **p50 ≈0.25 ms, p95 ≈0.41 ms** (run-to-run
VM noise ±0.04 ms). Not a phone
number; no on-device measurement exists.

**Budget warning:** complete shipped assets are 4,997,795 B with
2,205 B headroom under 5 MB decimal (`size_manifest.py`). This
prototype is reference-only Python like `normalisation.py` and is
not in that manifest. Shipping it (Kotlin port, compiled size
unknown) cannot fit in the current headroom raw or gzipped; it needs
an offset from the SIZE-BUDGET fixes (e.g. entropy/sparse weights)
or an explicit budget decision. Do not claim it fits ≤5 MB as-is.

## Transaction regression check

Weights untouched by construction (no imports/reads; source-scan
test) and by hash: SHA-256 of all 11 `*.npz` files identical before
and after this task. `tests.test_extraction` (the adjacent
deterministic layer) still passes; see task report for counts.

## Known limits

- Cue-lexicon coverage is the ceiling: unseen synonyms, misspellings
  (e.g. `agmikal`), and heavy code-switching will abstain or miss.
  Abstain is the designed failure mode, not a wrong label — but
  abstain rate on real text is unmeasured.
- No negation-scope handling beyond the patterns above
  (`chal lagbe na, dal dao` removes the entry, it does not parse the
  replacement item). No multi-turn memory: one state, one utterance.
- Month offsets are approximate by design; `ek mash pore` never
  resolves to an exact date.
- Intent is single-label; mixed utterances (`ha, kintu dam koto?`)
  resolve to the strongest specific intent or tie as ambiguous.
