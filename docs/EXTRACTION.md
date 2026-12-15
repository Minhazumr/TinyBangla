# Extraction — amounts, quantities, dates, entities

Deterministic rule layer (`extraction/`, pure stdlib, offline). The
classifier predicts intent/category and never invents money; this layer
extracts the slots and, crucially, says when it does not know.

```python
from extraction import extract
extract("Dokane 10 ta shirt bikri 5000 taka", reference_date="2026-12-14")
# amount 5000 resolved · quantity 10 piece · brand shirt known
extract("refund 500 taka", reference_date="2026-12-14")
# amount 500 ambiguous (refund_direction) · needs_confirmation [...]
```

## Audit findings (2026-12-14, before this change)

Measured by probing the existing code, not by reading claims:

1. **Amount/date/quantity extraction did not exist.** The only extractor
   was `hard_cases/slot_extractor.py` (person + account). README and
   ARCHITECTURE described a rule parser for amount/date/account; no such
   code was in the repo, and amount/date extraction was not evaluated. Feature hashing masks digits to `#`, so the
   model cannot recover amounts either.
2. **Silent first-pick on multiples.** `Arif ar Rahim ke 500 dilam` →
   person `Arif`; `bkash ar nagad e 500 dilam` → account `bKash`. No
   ambiguity signal.
3. **Bare নগদ misread.** `নগদ ৫০০ টাকা দিলাম` → account `Nagad`, although
   bare নগদ can mean cash in hand (the নগদ টাকা phrase rule only fired
   when the words were adjacent).
4. **No unknown states.** `customer baki 1200 taka` → person `None`
   (indistinguishable from "no person mentioned"); unseen brand
   `Frooto 60 taka` → no entity output at all; ambiguous brand `Pran`
   was returned by the lexicon matcher but the hybrid fell back to the
   model category.
5. **Possessives missed.** `Ammur osudh 450 taka` (a README example) →
   no person.

## Contract

Every slot carries a status; callers must not auto-record unless the
relevant slots are `resolved`/`known` and `needs_confirmation` is empty.

| Status | Meaning |
|---|---|
| `resolved` / `known` | one defensible reading |
| `ambiguous` | ≥2 defensible readings; `candidates` listed, ask |
| `unresolved` | mentioned but not identifiable (bare `customer`, yearless date, relative date without a reference date) |
| `unseen` | surface captured, identity/category unknown — confirm, then learn |
| `none` | not mentioned (absence is not an error) |

Output: `amount` (+ `amounts` candidates), `quantity` (+ `quantities`),
`numbers` (every numeric candidate incl. percent/identifier/malformed),
`date` (+ `dates`), `person`, `account`, `brand`, and a flat
`needs_confirmation` list of reason codes.

### Amounts

- Bangla digits, mixed scripts (`১2৩`), attached currency (`৫০০টাকা`,
  `500taka`, `৳500`), Indian grouping (`1,00,000`) and western grouping
  (`100,000`); malformed grouping (`1,0,000`) is `malformed_number`,
  never guessed.
- Decimals and poisha: `450.50 taka`, `450 taka 50 poisha` → `450.5`.
- Lakh/crore/hajar: digit forms (`2.5 lakh`, `১.৫ কোটি`, `5k`) and word
  forms in Banglish/Bangla/English (`dui lakh ponchash hajar` → 250000,
  `দুই লাখ`, `two lakh`), including `der`/`দেড়` (1.5), `arai`/`আড়াই`
  (2.5), `sare tin hajar`/`সাড়ে তিন হাজার` (3500), attached hundreds
  (`charsho`). Word numbers need an anchor (multiplier, currency or
  unit) so a bare `ek` is never money.
- Input is NFC-normalised before extraction (TB-08), so precomposed
  ড় (U+09DC, e.g. দেড় হাজার) matches the decomposed table spelling;
  returned `text`/spans/surfaces refer to the normalised form.
  Fractional compounds `আড়াইশো`/`আড়াইশ`/`আড়াই শ` (250), `দেড়শো`
  (150), `তিনশ` (300) and `সাড়ে তিনশ` (350) resolve. `সাড়ে`/`পৌনে`
  before a digit number add/subtract half/quarter of its unit when
  the digit form names it unambiguously (1–9 of শো/হাজার/লাখ/কোটি:
  `সাড়ে ৫০০` → 550, `paune 500` → 475); otherwise (`sare 50`,
  `sare 550`, `sare 10000`) the candidate is `ambiguous` with reason
  `fractional_prefix_digit`, never silently the bare digit value.
- Phone numbers, clock times (`5 tay`, `5:30`), percents and date
  numbers are excluded from amounts. A bare 4-digit year-range number
  is `year_or_amount` ambiguous.
- **Multiple amounts are never summed or picked.** `bazar 500, osudh
  300 taka` → ambiguous, candidates `[500, 300]`. Price/discount/paid
  triples list all three. The one resolved multi-amount shape is an
  explicit total (`mot …`) consistent with unit price × quantity;
  inconsistency is `unit_total_mismatch`.
- Unit price (`proti ta 500`, `500 kore`) with quantity but no total:
  amount stays `None`, `derived_total` is offered, confirmation asked.
  The system does not silently invent the total.

### Quantity vs amount

Units: `ta/ti/টা/টি/pcs`, `kg/কেজি`, `gram/গ্রাম`, `litre/লিটার`,
`dozen/ডজন` (→ pieces), `packet`, `jora/জোড়া` (→ pieces), `hali`
(→ 4), word quantities (`tin ta`, `sat ta` = 7), fractions (`ordhek
kg`, `der kg`). An unmarked number beside a marked amount (`10 shirt
5000 taka`, `shirt 10 5000 taka`) is inferred quantity but stays
`ambiguous` (`quantity_inferred`) — the user confirms.

### Refunds, negatives, direction

Amounts are magnitudes. Sign and direction are separate fields:

- `-500 taka` → value 500, `ambiguous`, `explicit_negative`.
  `(500) taka` → `parenthesised_amount`. Never auto-recorded negative.
- `500 taka ferot pelam` → direction `in`, resolved.
  `customer ke 500 taka ferot dilam` → direction `out`.
- Bare `refund 500 taka` → direction `unknown`, ambiguous.
- `refund -500 taka` → `negative_refund` (double marking), ambiguous.

### Dates

`reference_date` (date or ISO string) is required to resolve relative
dates; without it they stay `unresolved` with `offset_days` still given.
The extractor never uses "today" implicitly — the caller owns the clock.

- Relative: `ajke/আজকে`, `gotokal/গতকাল`, `agamikal/আগামীকাল`,
  `N din age/pore` (digit or word, `৩ দিন আগে`), qualified weekdays
  (`agami shukrobar`, `goto shukrobar`).
- Ambiguous alone: bare `porshu/পরশু` (±2 days, candidates listed;
  `goto/agami porshu` resolves), bare `kal/কাল`, bare weekday,
  `05/06/2026` day/month order (both readings listed; BD `dd/mm` is
  candidates[0]).
- Approximate: `goto soptahe`, `agami mase` → `unresolved`,
  `approximate_period`, offset given, **no fabricated exact date**.
- Absolute: ISO, `dd/mm/yyyy`, `12 December 2026`, `১২ ডিসেম্বর ২০২৬`.
  Invalid (`31/02/2026`) and yearless (`12/12`) dates are `unresolved`;
  the year is never assumed.
- Multiple dates in one utterance → `multiple_dates` ambiguous.

### Entities: unknown / unresolved / unseen

- Person: dictionary (family + common names, EN/Banglish/Bangla,
  possessives `ammur`, `আম্মুর`) → `known`, canonicalised (`Ammu` →
  `mom`, matching the slot-extractor convention). Generic-pattern names
  (`imran ke`, `paid to imran`, `ইমরানকে`) → `unseen` with the surface
  form; Bangla unseen names are **not** transliterated. Bare
  `customer`/`supplier` → `unresolved` (`customer_name` /
  `supplier_name`). Two named persons → `ambiguous` with candidates.
- Account: bKash/Nagad/Rocket/bank/cash spellings → `known`. Bare নগদ →
  `ambiguous` candidates `[Nagad, cash]`; `নগদে/নগদ দিয়ে` → Nagad rail,
  `নগদ টাকা/হাতে` → cash. Two rails → `ambiguous`.
- Brand/item: lexicon longest-match → `known` with category; ambiguous
  conglomerates (`Pran`, `Fresh`, …) → `ambiguous`, category `None`,
  candidates from the lexicon. No lexicon hit but an unknown
  capitalised/amount-adjacent word (`Frooto 60 taka`, `frooto 60 taka`)
  → `unseen`, surface only, **category never guessed** — this is the
  ask-and-learn entry point (personal learning, see README).

## Measured results

Authored regression suite `tests/test_extraction.py` — construction
checks on cases written for this audit, **not** a real-world accuracy
claim:

- 44 tests pass (`python3 -m unittest tests.test_extraction`), covering
  every behaviour above.
- Full repo suite still green: 82 tests in `tests/` + 14 taxonomy.
- `examples/examples.json`: all 5 examples extract the gold amount
  (and quantity/person/account where present); `Customer baki 1200
  taka` correctly asks for `customer_name`.
- Latency on this VM, warm lexicon: **0.166 ms/utterance** over 12,000
  calls (6-case mix). Python reference only; no on-device claim.

## Limits (honest)

- Authored cases only. Real typing will contain number words, units,
  date forms and name shapes absent here; the status system is designed
  so those degrade to `unseen`/`unresolved`/ask, but that degradation
  rate is unmeasured until a consented real set exists.
- Banglish number-word spelling is assumed canonical where variants
  collide (`sat` = 7 vs `shat` = 60). Sloppy spelling can flip these;
  no ambiguity flag is raised for them yet.
- Word-number coverage is tens + common compounds, not the full
  irregular 21–99 Bangla/Banglish series (`ekush`, `baish`, …).
- Unseen-brand detection is a surface heuristic (capitalised or
  amount-adjacent unknown word). It can flag a generic word the lexicon
  lacks, and can miss a lowercase brand not adjacent to the amount.
- `mode` is accepted but currently does not change rules; store-mode
  product lexicon mapping is still open.
- **Kotlin port pending.** This is the Python reference; the Kotlin
  module does not extract amounts/dates yet. Port + parity tests are
  required before any on-device extraction claim.
- The classifier, confidence gate and this layer are not yet wired into
  one pipeline function; integration must enforce: auto-record only
  when gate says auto **and** `needs_confirmation` is empty.

## Files

| File | What |
|---|---|
| `extraction/__init__.py` | `extract()` — numeric candidates, amount/quantity selection, refund direction, confirmation reasons |
| `extraction/numbers.py` | number-word tables (EN/Banglish/Bangla), grouping validation |
| `extraction/dates.py` | absolute/relative/ambiguous dates |
| `extraction/entities.py` | person/account/brand with unknown states |
| `tests/test_extraction.py` | 44 regression tests |
