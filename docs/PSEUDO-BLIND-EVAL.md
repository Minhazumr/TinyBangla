# Pseudo-blind held-out evaluation (2026-12-16)

Agent-authored, **not** real-user blind. Independent author agents who
did not read the lexicon, cues or training templates wrote unseen
Bangla/Banglish/English sentences (reminder/task/commitment/order/
query, personal/store transactions, negation/correction/conditional/
past-cancelled, dialect variants, OOD/ambiguous). Each set was frozen
and SHA-256 hashed before evaluation. Scoring is strict: correct =
expected label resolved; ask-partial = expected label present but
overall ambiguous; false-accept = wrong label resolved; safe-miss =
abstain/ambiguous with no wrong resolution. Compound sentences must
fully resolve to count correct, so these numbers are a floor, not a
ceiling, for per-clause usefulness.

## Round 1 (n=180, frozen before eval)

| Label | Before | After fixes |
|---|---:|---:|
| Reminder | 12.5% | 83.3% |
| Task | 16.7% | 66.7% |
| Commitment | 50.0% | 95.8% |
| Order | 25.0% | 87.5% |
| Query | 100% | 100% |
| **Agentic overall** | **40.8%** | **86.7%** |
| Agentic false-accepts | 5/120 | 0/120 |
| OOD/ambiguous correctly asked | 21/24 | 21/24 |

Root causes were morphology, not concepts: dialect reminder stems
(মনে করাইয়া/করাইও, mone koraiya), standard/dialect self-future
(যাবো, দিমু/যামু/করমু, jamu/dimu), creation imperatives read as
orders (বানাইয়া দাও, লিখে দাও), word-numeral quantities (দুই কেজি),
dialect obligation (লাগবো/হইবো), and cancelled reminders
("remind korio na") resolving anyway. Fixes are general forms in
`agentic_heads/lexicon.py` + structural patterns in `heads.py`,
mirrored in Kotlin with differential goldens.

## Round 2 (fresh authors, n=180)

Untouched engine (post-round-1 fixes): **55.8%** agentic correct,
4 false-accepts — generalisation is real but partial; round-1 gains
did not fully transfer. After a small general batch informed by
round-2 errors (mone korai/koraba stems, পাঠিয়ে দিন, দেখাও/দেখতে
চাই queries, print/upload imperatives): **63.3%**, so the final
round-2 figure is no longer untouched and is reported as such.
Per-label final: reminder 75.0%, task 45.8%, commitment 62.5%,
order 45.8%, query 87.5%.

OOD/ambiguous correctly asked fell to 9/24 in round 2, largely a
taxonomy mismatch: general-knowledge questions ("who won the
match?") are labelled query and story/translation requests task —
reasonable agent routing, wrong only against the authors' OOD label.
Vague-referent cases ("ওই জিনিসটা লাগবে") still false-accept and
remain an open calibration item.

## Transactions (same sets, intent/category judged from predictions)

Dialect money forms worked (ট্যাকা/টেহা দিছি, tk pathailam).
Personal median confidence 0.99, store 0.54–0.92 across rounds;
hard compound/correction cases drop to 0.3–0.6 confidence, which is
where confirm-before-recording must trigger. Store remains the weak
head (shipped v3 dev 71.0%; v5 head dev 73.0% — same-head reporting,
see EVAL.md).

## What this is not

Not real-user validation. Authors are agents; phrasing diversity is
still narrower than real Bangladeshi texting. The next milestone is
a consented real-message blind set (docs/BLIND-EVAL-DESIGN.md).
Candidate trained weights remain held pending that gate.
