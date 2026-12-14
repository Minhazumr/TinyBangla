# Lexicon — brand/item → category (personal mode)

Date: 2026-12-14. Scope: `lexicon/` only. `EVAL.md`, `train_v*.py` and the main
test set were not modified. All numbers below are measured by
`build_and_eval.py` against the existing v2 personal model
(`personal_model_v2_int8.npz`, joint intent+category decoding, same
compatibility mask as `train_v2.py`); full machine-readable results in
`results.json`. Sanity check of the evaluation harness: on a deterministic
every-7th-row sample of the main test set (n=1,029) it reproduces 89.2%
combined, consistent with the reported v2 personal 89.8%.

## Deliverables

| File | What |
|---|---|
| `lexicon.json` | 177 entries, 904 variants (897 unique after normalisation), 50,231 bytes JSON / 8,131 bytes gzip |
| `lexicon_data.py` | Authored source data (edit here, regenerate) |
| `matcher.py` | Normalise + longest-match + squashed fallback; ambiguous abstains. Pure stdlib, Kotlin-portable |
| `seen_lexicon_test.jsonl` | 511 rows (495 seen + 16 ambiguous) |
| `unseen_brand_test.jsonl` | 96 rows (48 with generic cue word, 48 bare brand) |
| `variant_robustness_test.jsonl` | 392 rows (no-space / hyphen+upper / vowel-drop) |
| `results.json` | All metrics, per-category unseen breakdown, failure examples |
| `build_and_eval.py` | Regenerates lexicon + tests + results: `python3 build_and_eval.py` |

## Lexicon contents

Entries by proposed category: groceries 33, soft_drink 27, dining 28
(incl. snack subcategory), health 20, transport 20, shopping 19, bills 15,
education 3, entertainment 3, rent 1, ambiguous 8.

Coverage: Bangladeshi brands and items (Rupchanda, Teer, Pusti, ACI Pure,
Milk Vita, Shwapno, Meena Bazar, Chaldal; Mojo, Clemon, MaxCola, Frutika,
Speed, Tiger; Olympic/Danish/Haque/Nabisco biscuit, Mr Noodles, Maggi,
Cocola, Bombay Sweets chanachur; Napa, Ace, Seclo, Fexo, Alatrol, Orsaline,
Square/Beximco/Incepta/Renata pharma; Pathao, Uber, inDrive, Obhai, Hanif/
Shyamoli/Green Line/Shohagh/ENA paribahan, metro rail; DESCO, DPDC, NESCO,
WASA, Titas Gas, GP/Banglalink/Robi/Teletalk recharge; Aarong, Yellow,
Ecstasy, Sailor, Gentle Park, Cats Eye, Bata, Apex, Daraz, Pickaboo,
Star Tech, Ryans), plus generic items and context words.

Owner entries, as specified:

- **Bazar / Bajar** (বাজার, bazaar, bajare, বাজারে) → `groceries`,
  subcategory `market_context`. Longest-match protects compounds:
  `Meena Bazar` → groceries supermarket entry, not the bare context word.
- **Coca-Cola** (coca cola, cocacola, কোকা-কোলা, coke), **MaxCola**
  (max cola, max-cola, ম্যাক্সকোলা), **Akher rosh** (আখের রস, akher ros,
  sugarcane juice) → `soft_drink`.

Variants cover Bangla script, Banglish spellings (bajar/bazar, oshudh/osud,
riksha/rickshaw, vara/bhara forms where common), English, and — via
normalisation rather than enumeration — case, hyphen/underscore/punctuation
and spacing (`Coca-Cola` = `coca cola` = `COCA COLA`; squashed fallback
handles `cocacola`, `starkabab`). Squashed matching is whole-window equality,
never substring, to avoid false hits inside unseen words.

Ambiguous entries (Pran, Fresh, ACI, Square, Star, Meena, Danish, CP) carry
candidate categories and `action: abstain_ask_user`: conglomerate names alone
do not determine a category (`Pran` + a product word resolves via the longer
entry, e.g. `pran milk`, `pran up`, `pran chanachur`). In the ambiguous
slice the matcher abstained on 16/16 rows.

159 of the 897 normalised variants also occur in the v2 training lexicon
(generic items like chal, rickshaw, bazar); the brand entries are new to the
model. That is the point: see model-only numbers below.

## Soft-drink schema: three options evaluated

Current schema has no `soft_drink`; dining is the nearest category.
Evaluated on the dining+soft_drink subset of seen+unseen tests
(n=184; soft 90, dining 94), category accuracy:

| Option | Model only | Lexicon hybrid | Soft-drink recall (hybrid) |
|---|---|---|---|
| A. Map soft_drink → dining (current) | 16.3% | 94.0% | n/a (merged) |
| B. New top-level `soft_drink` | 11.4% | 94.0% | 93.3% overall; seen 100%, unseen-cue 100%, unseen-bare 0% |
| C. Subcategory `dining/soft_drink` | 16.3% top-level | 94.0% top-level | tagged on 93.3% of soft rows, 100% precision when tagged (this subset) |

Reading: A, B and C have identical hybrid accuracy here — the choice is
reporting granularity, not accuracy. B without retraining is lexicon-only:
the model cannot emit a label it was never trained on (model-only drops to
11.4% because every soft row is wrong by construction), and unseen bare
soft brands (`Frooto 60 taka`) still fall back to a wrong model category
under every option until personal learning or a retrain covers them.
Retraining with a real `soft_drink` class costs one extra category row:
106,496 int8 weights + scale/bias = **106,504 bytes** on the 2,236,584-byte
personal head (+4.8%), plus training data for the new class and a schema
migration for stored records. C costs no model change and no migration:
top-level stays `dining`, the lexicon supplies the subcategory when it hits,
and untagged dining rows are honestly "dining, subcategory unknown".

**Recommendation: C now** (dining top-level + `soft_drink` subcategory from
lexicon/personal entries; same pattern already used for `dining/snack`).
Promote to B only if the product wants soft drinks as a separate budget
line in reports *and* a retrain with soft-drink training phrases is
scheduled; the lexicon's `category_proposed` field already carries the B
label, so promotion is a mapping change, not a data change.

## Test design

Four templates rotated across rows (`{item} {amt} taka`,
`{item} babod {amt} taka gelo`, `spent {amt} on {item}`,
`{item} {amt} টাকা খরচ`), category-plausible amounts. All rows are expense
intent; hybrid rule evaluated: lexicon hit on an expense-category entry sets
intent=expense (explicit income/transfer/query cue verbs should override
this in production — not present in these tests).

- **Seen** (n=495): up to 3 variants per non-ambiguous entry. This measures
  matcher correctness, not generalisation — 100% is expected by construction
  and is reported as a construction check, not a quality claim.
- **Unseen brand** (n=96): brands/items absent from the lexicon and from the
  training lexicon (verified programmatically; full-brand check passes).
  Half carry a generic cue word (`Uro cola`, `Maxpro medicine`,
  `Link3 internet bill`), half are bare brand + amount (`Uro`, `Maxpro`,
  `Link3`). Four brands contain a generic cue word inside the brand name
  itself (Burger Lab, Saintmartin/Sakura Paribahan) — listed in
  `results.json` as token exceptions; the full brands are held out.
  Brands were held out by design (e.g. Uro, Shezan, Frooto, Sergel, Maxpro,
  Shohoz, Link3, Richman, Udvash, Chorki), so this slice will shrink as the
  lexicon grows — regenerate held-out brands when adding entries.
- **Variant robustness** (n=392): no-space and hyphen+uppercase perturbations
  of multiword variants, and single vowel-drop on Banglish variants.

## Results (v2 personal model, category accuracy, current schema)

| Slice | n | Model only | Lexicon hit | Hybrid | Model mean conf | Conf ≥0.5 coverage / precision |
|---|---|---|---|---|---|---|
| Seen lexicon | 495 | 34.6% | 100% | **100%** | 0.23 | 4.8% / 95.8% |
| Unseen, with cue word | 48 | 64.6% | 81.2% | **87.5%** | 0.29 | 12.5% / 100% |
| Unseen, bare brand | 48 | 12.5% | 2.1%* | **12.5%** | 0.20 | 0% / — |
| Variant: no-space | 148 | 48.6% | 100% | **100%** | 0.21 | 2.0% / 100% |
| Variant: hyphen+upper | 148 | 48.0% | 100% | **100%** | 0.20 | 1.4% / 100% |
| Variant: vowel-drop | 96 | 38.5% | 0% | **38.5%** | 0.18 | 0% / — |

\* The single bare-brand hit is `Burger Lab` matching the generic `burger`
entry — a brand-internal cue word, not brand knowledge.

Combined intent+category (current schema) equals the hybrid category numbers
above under the lexicon-implies-expense rule; model-only combined is
34.6% / 64.6% / 12.5% on seen / unseen-cue / unseen-bare.

Key findings, bluntly:

1. **The v2 model does not know brands.** On seen-lexicon phrases it gets
   34.6% category accuracy at mean confidence 0.23 — e.g. `akher rosh 50
   taka` → groceries (0.14), `maxcola 40 taka` → groceries (0.14),
   `napa 30 taka` → dining (0.14); `coca cola 60 taka` → dining (0.16) and
   `bazar 500 taka` → groceries (0.32) are right but unconfident. The
   confidence gate would (correctly) ask for confirmation on ~95% of brand
   phrases. The lexicon is not an optimisation; without it, brand entries
   are mostly confirmation prompts.
2. **Generic cue words carry unseen brands.** With a cue (`cola`, `juice`,
   `biscuit`, `internet bill`, `shirt`, `bus ticket`) hybrid reaches 87.5%;
   the lexicon hit there is the generic entry, not the brand. Cue misses
   expose real lexicon gaps: `tablet` (health), `coaching fee` (education),
   `subscription` (entertainment), `paratha`, generic `bill` — recommended
   additions, deliberately not added after seeing the test (that would
   contaminate the slice; add them and re-hold-out new brands).
3. **Bare unseen brands are unknowable and the system should say so.**
   12.5% accuracy, 0% of rows at confidence ≥0.5. Correct behaviour is
   ask-and-learn (personal learning below), not a better guess. Per-category
   bare results: groceries 4/6 (model defaults to groceries), everything
   else 0–1/6. Entertainment cue rows were 0/3 (`subscription` unknown).
4. **Spelling robustness:** case/hyphen/spacing are fully absorbed by
   normalisation (100% hybrid, by construction). Vowel-drop defeats exact
   matching (0% hit, hybrid = model 38.5%). An edit-distance-≤1 fallback
   over single-token variants (length ≥5, unique category only) recovered
   96/96 vowel-drop rows — tautological in part, since the perturbation is a
   single deletion — with 1/48 unique hits on unseen bare brands (that hit
   was correct). Worth adding as a *confirm-tier* fallback, not silent
   auto-record, and re-measuring on natural typos.

## Personal learning design (per-user entries)

Goal: the first time a user confirms `Frooto → soft_drink`, every later
`frooto 60 taka` resolves silently. On-device only; never learned from model
predictions or auto-records — only explicit user confirmation/correction.

Record (compact JSON sample measured at **59 bytes/entry**):
`{"k":"maxpro","c":"health","s":"","n":3,"src":"user","v":1}` —
normalised key, category, subcategory, confirm count, source, version.
Optional fields when needed: context token (`ctx`), mode (`personal`/`store`
— entries never cross modes), last-confirmed timestamp. Size: 100 entries
≈5.9 KB, 500 ≈29.5 KB, 1,000 ≈59 KB as compact JSON (Bangla keys cost
~3 bytes/char UTF-8; SQLite/index overhead extra, still well under 200 KB
at 1,000 entries — estimate). Lookup is the same longest-match map as the
global lexicon; no model change, no retrain.

Precedence (highest first):

1. **User-confirmed entry** (exact normalised key, matching mode/context)
2. Global lexicon entry
3. Fuzzy edit-distance-≤1 match (confirm tier, never silent)
4. Model prediction under the existing confidence gate

Conflict rules:

- Same key, user confirms a different category: latest explicit confirmation
  wins for the bare key; the older mapping is kept as an alternate only if a
  distinguishing context token exists (e.g. `pran` + `milk` vs `pran` +
  `up` — in practice the longer key wins first, so most conflicts dissolve
  into longer keys). If no context distinguishes them, ask once, then store
  the answer; do not oscillate silently.
- User entry vs global lexicon: user wins (their `star` is their tea stall),
  but the global entry remains for other keys; surface the override in
  settings with undo.
- Ambiguous global entry + user confirmation: confirmation resolves it for
  that user only; global entry stays ambiguous.
- One explicit confirmation is enough to create an entry (the user just told
  us); entries inferred from a correction of a *different* field (amount
  fix) are not created. Count increments on each silent reuse confirmed by
  no edit; a later correction demotes/replaces per above.
- No decay for explicit entries; provide list/edit/delete/export in
  settings. Cap (e.g. 2,000 entries) with least-recently-used eviction only
  for entries never reused after creation.
- Privacy: personal entries are user data — on-device, excluded from any
  shared/global lexicon sync unless the user explicitly opts in to
  contributing anonymised brand→category pairs.

Expected effect, from the measured slices: unseen-bare accuracy is bounded
by first-encounter confirmation; from the second encounter on, a learned
brand behaves like the seen slice (100% matcher hit). No number is claimed
for real-world first-encounter rates — that needs consented usage data.

## Limitations

- Authored lexicon and authored tests; spelling variants are plausible, not
  corpus-validated. Seen-slice 100% is a construction check.
- Unseen slice is small (n=96, 6 rows per category per sub-slice);
  per-category numbers are directional only.
- Four templates, expense intent only, personal mode only. Store-mode
  product categories (grocery_goods etc.) need their own lexicon mapping;
  several entries here (bazar, brands) will map differently there.
- Brand list is a starter set, not exhaustive; regional/local brands and
  medicine names especially will need growth via personal learning and
  contributed entries.
- Hybrid intent rule (lexicon hit ⇒ expense) needs the cue-verb guard
  before production (`coca cola bikri korlam` is not personal expense).

## Next steps

1. Add generic cue entries found missing (`tablet`, `coaching`, `paratha`,
   generic `bill`, `subscription` as ambiguous bills/entertainment), then
   re-hold-out fresh unseen brands and re-run.
2. Implement subcategory `dining/soft_drink` + `dining/snack` in the record
   schema (option C); keep `category_proposed` for a future option-B retrain.
3. Add fuzzy ED≤1 as confirm-tier fallback; measure on natural typos.
4. Implement personal entries per the design above; log first-encounter
   confirmation rate (consented) as the real generalisation metric.
