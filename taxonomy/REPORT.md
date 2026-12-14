# Canonical Taxonomy — Report

Date: 2026-12-14. Scope: `taxonomy/` only. `EVAL.md` / `train_v*.py` untouched.

## Owner rule implemented

The model must not create a new category without checking similar existing
categories. **Soft drink / drink / beverage are one canonical category**
(`cat.beverage`, incl. কোমল পানীয় / পানীয় / komol paniyo). The model/resolver
emits a **canonical ID only** (`cat.<slug>`), never a free-text label; an
unknown label raises `UnknownCategory` instead of inventing an ID.

## Deliverables

| File | What |
|---|---|
| `taxonomy.json` | 26 canonical categories, 733 EN/Bangla/Banglish aliases, `applies_to` modes, per-mode legacy head labels |
| `taxonomy.py` (350 lines, stdlib only) | Resolver, similarity check, proposal/merge workflow, confirmation gate |
| `test_taxonomy.py` | 14 unittest tests, all passing (below) |

## Canonical IDs (26)

Unified concepts across modes; mode + intent still disambiguate the
transaction, so personal `health` and store `medicine` are one concept
(`cat.health`) with different legacy labels, likewise `groceries`/
`grocery_goods` → `cat.groceries`, `bills`/`utility_bill` → `cat.utilities`,
`rent`/`shop_rent` → `cat.rent`, `transport`/`transport_cost` →
`cat.transport`, `other_store` → `cat.other`.

`cat.groceries, cat.dining, cat.beverage, cat.transport, cat.utilities,
cat.rent, cat.health, cat.education, cat.shopping, cat.entertainment,
cat.salary_income, cat.business_income, cat.remittance, cat.gift,
cat.refund, cat.transfer, cat.balance_query, cat.spending_query,
cat.clothing, cat.electronics, cat.hardware, cat.cosmetics, cat.stationery,
cat.general_goods, cat.staff_salary, cat.other`

Coverage: all 17 personal + 13 store legacy labels map in; `cat.beverage`
is the one new canonical (previously only proposed in `lexicon/`, mapped to
`dining`). Personal applies to 25, store to 18. Deliberately **not** merged:
`cat.salary_income` (money in) vs `cat.staff_salary` (store money out) —
same word, opposite direction. Alias families required by the task all
collapse: soft drink/drink/beverage/কোমল পানীয়/পানীয় → `cat.beverage`;
bazar/bajar/bazaar/বাজার/groceries → `cat.groceries`;
osudh/oshudh/ঔষধ/ওষুধ/medicine/health → `cat.health`.

IDs are stable forever, never reused. Merged IDs stay as tombstones
(`status: "merged"`, `merged_into`) and keep resolving to the target.

## New-category workflow (proposal only)

1. `propose(label, mode)` — creates nothing. Similarity check in order:
   exact alias/canonical/legacy match → normalized edit distance (Damerau,
   so `transprot` is 1 edit) → character 2–3-gram TF cosine (same feature
   family as the model), plus token containment (`fizzy drink` ⊃ `drink`)
   and generic-token stripping (`medicine expense` → `medicine`).
   Candidates are filtered to categories applying to the mode.
2. Result: `existing` (exact hit — use that ID, creation refused),
   `needs_merge_decision` (best score ≥ 0.82 — near-duplicate), or
   `awaiting_confirmation` (no near-duplicate; candidates ≥ 0.62 still shown).
3. `confirm(proposal, user_confirmed=..., decision=...)` — the only path
   that creates or merges, and it raises `ConfirmationRequired` without
   explicit user confirmation. Near-duplicates merge (label becomes an alias
   of the existing ID); creating one as distinct additionally requires
   `distinct_override=True` after the user has seen the candidate (e.g.
   `wealth` vs `health`, score 0.833). Truly new (e.g. `pet care`, no
   candidate ≥ 0.62) creates `cat.pet_care` on confirmation, and thereafter
   blocks its own duplicates.
4. `merge_categories(source, target, user_confirmed=True)` — duplicate-
   category cleanup: aliases move, source tombstoned, old ID/aliases keep
   resolving to the target.

Calibration spot-checks (personal mode): `fizzy drink` → beverage 0.88
(containment), `beverge` → beverage 0.875, `medicin` → health 0.875,
`transprot` → transport 0.889, `rentt` → rent 0.836 (n-gram cosine);
`pet care`, `livestock feed`, `childcare`, `insurance`, `loan` → no
blocking candidate; `tax` → taxi 0.75 (warn only, not blocked).

## Bug found by validation, fixed

First normalization used `\w`, which strips Bangla vowel signs: বিল (bill)
and বালু (sand) collided, as did স্কুল (school) / স্কেল (scale). The alias-
uniqueness validator caught it. Normalization now keeps Unicode
letters/marks/numbers and turns only punctuation into space; regression
test included.

## Tests

```
$ python3 -m unittest test_taxonomy -v
Ran 14 tests in 2.8s — OK
```

Covering: soft-drink variant collapse to one ID (14 variants incl.
Bangla/Banglish/`soft_drink`/`cat.beverage`), bazar + osudh families,
legacy-label resolution, Bangla normalization regression, alias uniqueness,
model never invents an ID, near-duplicate blocked then merged (4 cases),
distinct-override path, truly-new proposal path, confirmation gate
(create + merge), reject/double-confirm, category merge tombstone redirect.
Note: no pytest on this VM; stdlib unittest used. Tests mutate in-memory
copies only; `taxonomy.json` on disk is unchanged by the test run.

## Honest limits / next steps (not done here)

- **String similarity cannot catch semantic synonyms** with no shared
  spelling (e.g. a future label `automobile` vs transport — pre-empted by
  adding it as an alias, but the general gap remains). Mitigations in place:
  broad curated aliases (733) + the human confirmation gate sees top
  candidates. A small on-device embedding check could be added later; not
  claimed now.
- **Heads do not emit canonical IDs yet.** `legacy_label()` gives the interim
  mapping, which is lossy (`cat.beverage` → personal `dining`, store
  `general_goods`; clothing/electronics/etc. → personal `shopping`).
  Retraining heads on canonical IDs (and adding beverage examples) is a
  separate task; `train_v*.py` was out of scope here.
- Ambiguous words were assigned once, by judgment, and are worth owner
  review: ভাড়া/bhara → `cat.rent` (rickshaw fare is `rickshaw bhara` /
  রিকশা ভাড়া under transport), চা/tea/coffee → `cat.beverage` (চা পাতা tea
  leaves → groceries), তেল/oil → groceries, `food` deliberately unassigned
  (dining vs groceries — goes through proposal + user decision).
- Persistence: `confirm()`/`merge_categories()` mutate in memory;
  `Taxonomy.save()` writes back to `taxonomy.json`. The app must call save
  (or its DB equivalent) after a confirmed change.
