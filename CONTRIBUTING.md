# Contributing

Thanks for helping a few-megabyte Bangla/Banglish structured-
understanding engine learn how Bangladesh actually types. The most valuable contributions are **real phrasings**,
**spelling variants**, and **honest failure cases** — in that order.

## Ground rules

1. **No personal data, ever.** Before sharing any example, remove names,
   phone numbers, account numbers, exact amounts tied to a real person,
   addresses, and anything that identifies someone. Replace amounts with
   round numbers (`500 taka`), names with placeholders (`Rahim` → `X`
   or a clearly fictional name). If in doubt, don't post it.
2. **Only contribute text you have the right to share**, and that you
   consent to being used under this repo's Apache-2.0 licence,
   including for training and evaluation data.
3. **Never tune on the test set.** The held-out test template families
   are the measuring stick. Do not add training data copied or adapted
   from test rows, and do not select hyperparameters by test score.
   Tuning on the dev sets is allowed but must be **disclosed** in your
   PR and in `EVAL.md` (dev then stops being blind for that choice).
4. **Report numbers honestly.** Any accuracy claim in a PR must state:
   which split (test / dev / hard-case / your own), n, mode, and
   whether the lexicon override was active. Synthetic results must be
   labelled synthetic. See `EVAL.md` for the house style.
5. **The model never invents money.** Amount/date/account extraction
   stays deterministic rules. PRs that make the model guess amounts
   will not be merged.
6. **Modes never mix.** Personal and Store are separate heads selected
   by explicit app context. Don't add features that guess the mode.
7. **Low confidence asks.** Changes must preserve the confidence gate:
   unsure or ambiguous predictions go to user confirmation.

## Ways to contribute

### Phrasing examples (most wanted)
Use the *Phrasing example* issue template. Include: the text, mode
(personal/store), language (EN / বাংলা / Banglish / mixed), and the
expected intent + category. Everyday shop and household phrasings,
dialect forms, abbreviations, and voice-to-text style errors are all
useful — after anonymisation (rule 1).

### Wrong predictions
Use the *Bug / wrong prediction* template: text, mode, predicted,
expected. A failing example we can reproduce is worth more than a
proposed fix without one.

### Lexicon entries (brands / items)
Edit `lexicon/lexicon_data.py` (the authored source), then regenerate
with `python3 lexicon/build_shipped.py --write` (shipped lexicon +
typo table; `build_and_eval.py` is authored-only eval) and include the updated
results. Cover Bangla script, common Banglish spellings, and English.
Conglomerate/ambiguous names (no category without a product word) must
be marked ambiguous so the matcher abstains and asks the user.

### Categories / taxonomy
Categories are canonical IDs (`cat.*`) in `taxonomy/`. **Never invent a
new category in a PR without checking similar existing ones** — soft
drink / drink / beverage are one category (`cat.beverage`). New
categories go through the proposal workflow in `taxonomy/REPORT.md`
(similarity check → explicit confirmation), and aliases need
EN/Bangla/Banglish coverage where they exist. Run the tests:

```bash
python3 -m unittest discover -s taxonomy -v
```

### Code
- Small, single-purpose files; match the existing style; stdlib-first
  for anything meant to port to Kotlin.
- The Kotlin module must stay pure Kotlin with zero ML runtime, and
  needs parity tests against the Python reference before merge.
- Training changes: state the data recipe change, train size, and
  before/after test **and** dev numbers (rule 4). Expect to update
  `EVAL.md` in the same PR.
- Don't commit `__pycache__/`, logs, or intermediate weights; see
  `.gitignore`. Release weights are added deliberately, with checksums
  recorded in the release notes.

## Community-model note

Official builds are proposed as a community model (anonymised
correction patterns improve the model for everyone; see the disclosure
in `README.md` and `MODEL-CARD.md`). That pipeline is **not
launched** and needs counsel review first. Contributing to this repo
does not enrol you in anything, and the Apache-2.0 licence lets anyone
fork the code/weights and remove the pipeline.

## Licence of contributions

By submitting a contribution you agree it is licensed under
Apache-2.0, the licence of this project (see `LICENSE`).
