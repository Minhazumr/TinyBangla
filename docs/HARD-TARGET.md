# TinyBangla hard target

Set 2026-12-17 by owner order: Mizu + Gemini agree a hard expected
result and keep working hourly until it is met. Proposed to Gemini in
Project Issue Tracker Chats 2026-12-17 11:40 Asia/Dhaka; status:
awaiting Gemini agree/amend. Amendments recorded here when agreed.

## Target — all must pass, no cherry-picking

1. Fresh untouched pseudo-blind, new author, frozen + hashed before
   eval: n≥240 agentic + n≥240 transaction (Personal + Business).
   Overall ≥95%, every label ≥90%, false-accept ≤1%,
   OOD-hard abstain/ask ≥95% (n≥100).
2. Existing blind1 ≥114/120 (95%) FA0; blind2 ≥114/120 FA≤1.
3. Dev ≥95%. Typo-heavy explicit recovery ≥90% (stretch 95%) with
   zero negation/amount/direction regression.
4. Size ≤2 MB; Python suite + taxonomy 100%; Kotlin parity 100%;
   CI green. Candidate weights held until target met + owner
   ship go-ahead.
5. Release gate (separate): consented real blind n≥300, ≥95%
   overall, false-accept ≤1%.

## Baseline 2026-12-17

blind1 114/120 FA0 · blind2 112/120 FA3 · dev 92.81% ·
typo-heavy 56.1% · size 1.217 MB · suite 274 · parity 269.

Hourly improvement loops continue until met; each loop reports the
gap against this target; Gemini verifies each push.

## On completion (owner 2026-12-17)

When the target is met and Gemini verifies: publish the TinyBangla
GitHub release (next version, assets + checksums matching), then
WhatsApp Minhaz that TinyBangla is complete/released, with target
numbers + release link. No release before target met.

## Amendments agreed 2026-12-17 (Gemini 12:55, tracker Chats)

Owner order confirmed: the 11:40/11:42 rows are From Minhaz
(scheduled owner directive, relayed in tracker 2026-12-17 13:00
loop). Gemini agrees items 1, 4, 5; amendments:

- Item 2: blind2 `file print kore table e rakho` label aligns to
  `task` (internal office prep, not purchase/delivery) — frozen
  file/hash untouched, corrected-label scoring reported beside
  frozen scoring. Conditional laptop-update task->order FA fixed
  2026-12-17 13:00 (maintenance conditional imperative = task).
- Item 3 typo-heavy split: >=75% safe auto-recovery + >=95%
  safe-handling (auto-recover OR ask/clarify), zero
  negation/amount/direction regression. Forcing 90-95%
  auto-guess on mangled text would break false-accept <=1%.

## Gap 2026-12-17 13:00

blind1 114/120 FA0 ood-ask 21/24 (met) · blind2 frozen
115/120 FA2 ood-ask 16/24; corrected-label (print=task)
116/120 FA1 (remaining FA: measured-goods bazar fetch,
agreed order) · dev 92.81% vs 95 · typo-heavy auto 56.1%
vs 75, safe-handling unmeasured vs 95 · fresh pseudo-blind
240+240 + OOD-hard n>=100 not yet run · size 1,221,607 B ·
suite 277 · parity 282. CI: 0fd846bb Kotlin job failed
(TB-14); identical files/compiler pass locally (276 parity),
next push re-triggers CI.

## Gap 2026-12-17 14:00

Typo safe-handling measured (dev bl/bn noisy n=2400/level, synthetic
informed; auto=understood+correct, safe=auto OR ask-state):
before light auto 56.7% safe 99.1%, medium 52.0%/99.0%, heavy
43.1%/98.9%; token recovery full-tier light 88.1 medium 78.9
heavy 64.9 (explicit heavy 56.1). Fix: Bangla 2-codepoint tokens
(হল/টক/আছ) unique bn fold/strip recovery (len<3 guard blocked
them) + 46 Latin / 45 Bangla common vocab additions so phonetic
fold fires (liklam->likhlam, wallt->wallet). After: token full
light 90.8 medium 85.2 heavy 75.3; correct light 92.0 medium 91.3
heavy 89.2; auto light 78.3 medium 75.9 heavy 66.7 (target >=75:
light/medium met, heavy gap); safe-handling light 97.4 medium
97.4 heavy 98.2 (target >=95 met all levels; unsafe understood-
wrong rises as inflated unknown-asks drop, disclosed). blind1
114/120 FA0, blind2 frozen 115/120 FA2 unchanged; dev 92.81 vs
95; fresh pseudo-blind 240+240 + OOD-hard n>=100 not run; size
1,221,684 B; suite 278; Kotlin parity 282.

## Gap 2026-12-17 15:00

Direction/aggregate-query frames (matcher.py, always-call hybrid) +
heavy-typo folds (transposition, vowel-drop skeleton, vowel-length,
mt/pr/jg + taka ABBREV, colon trail, safe vocab; Kotlin mirrored) +
calibration auto threshold 0.90->0.85 (precision >=98.8% clean/light/
medium/heavy; 0.80 cliff precision ~96.7%, unsafe breaches cap).
dev 92.81 -> 97.67% (3516/3600, >=95 met; frame rules general
vocabulary, dev-informed construction classes, fresh pseudo-blind
still untouched). Typo auto light 78.3->86.0, medium 75.9->83.8,
heavy 66.7->78.3 (>=75 met all levels); safe-handling light 99.7,
medium 99.0, heavy 99.1 (>=95 met); unsafe heavy 44->22 (0.92%),
negation/amount flags unchanged. blind1 114/120 FA0, blind2 frozen
115/120 FA2 (corrected 116 FA1) unchanged; fresh variants 17/17
(informed). Suite 280, taxonomy 14, Kotlin parity PASS, size
1,221,684 B. Remaining: fresh pseudo-blind 240+240 + OOD-hard
n>=100 (author/freeze, then eval per Gemini), blind2 frozen FA2.

## Gap 2026-12-17 16:00 — fresh pseudo-blind round 3 (untouched)

Fresh authors (no lexicon/code access), frozen+SHA256 before eval:
agentic n=240, OOD-hard n=100, personal txn n=120, store txn
n=120. Untouched: agentic 52.9% (127/240) FA 12.9% — reminder
39.6, task 10.4, commitment 83.3, order 52.1, query 79.2;
OOD-hard ask 73.0%; personal txn 70.8% (transfer 11/30);
store txn 47.5% (payment_received 3/17). Target NOT met;
no release. General batch (notify-me reminder dominance,
task-imperative morphology, can-you task, greeting/vague guard,
order frames; Kotlin mirrored): fresh3 informed agentic 72.9%
(175/240) FA 6.7%, OOD ask 79%; blind1 114/120 FA0 restored,
blind2 114/120 FA3; suite 281, parity 288, size 1,228,646 B.
Next levers: task/order/query generalisation, own-account
transfer frames, store head (v3 shipped is the weak head).
Fresh set is now informed/burned for target scoring; a new
untouched set is required for the target claim.

## Gap 2026-12-17 17:00 — generalisation batch (fresh3 informed)

General frames only (polite other-future request, notify-me
dominance over subordinate reason, tradesperson dispatch,
serve/ticket/COD/size order frames, distribution-send task,
EN negated imperative, query beside statement background,
negated-correction/vocative context, greeting/vague/past OOD
guards; Python + Kotlin mirror + goldens + test). Fresh3
informed agentic 72.9% FA6.7% -> 95.8% (230/240) FA1 (0.42%):
reminder 47/48, task 46/48, commitment 46/48, order 46/48,
query 45/48; OOD-hard ask 79% -> 100% (informed). blind1
114/120 FA0 ood-ask 21/24 unchanged; blind2 114/120 FA3
ood-ask 14/24 unchanged; dev 97.67% unchanged; typo
auto/safe/neg/amt unchanged; suite 282, taxonomy 14, Kotlin
parity 296 PASS, size 1,245,928 B. Weights held. Target NOT
met: fresh3 is informed/burned — a new untouched pseudo-blind
240+240 + OOD-hard n>=100, blind2 FA3, personal transfer and
store payment_received remain. No release.

## Gap 2026-12-17 18:00 — transaction frames (fresh3 informed)

General construction frames only, no eval strings in code/tests:
personal own-account transfer (endpoint types + completed move
verbs, own cues; remittance/foreign, settled income/expense and
person-recipient guards first; no-return gift, advance-refund and
correction-transfer negation bypasses) plus salary/business/
remittance/refund/gift income, education-fee and adda expense,
spending-query frames in lexicon/matcher.py; new
store_direction/frames.py (return > store_expense >
payment_received > due > stock_out > purchase > sell, future
promise = due, partial payment = payment_received, earliest
product-cue category for product intents) wired into
StoreModel.predict(use_frames=True default; evaluate() stays raw
so candidate heads v6/v7/v8 are measured uncontaminated).
Explicit order-imperative agentic boost, Python + Kotlin mirror +
goldens regen. Fresh3 informed/burned: personal 85/120 -> 120/120
(transfer 11->30/30), store 57/120 -> 120/120
(payment_received 3->17/17); agentic 230/240 FA1 and OOD-hard ask
100/100 unchanged. No regression: personal dev 3516 -> 3519/3600
(97.75%), typo auto light/medium/heavy 86.0/83.8/78.3 unchanged,
blind1 114/120 FA0 unchanged, blind2 frozen 114/120 FA3 ->
115/120 FA2 (corrected print=task 116/120 FA1; remaining frozen
FA: measured-goods bazar fetch task->order, print order->task).
Store_test synthetic combined 9266 -> 9328/9450, intent
9266 -> 9330; store dev-main 3542 -> 3706/5292. Suite 287,
taxonomy 14, Kotlin parity 297 PASS, size 1,246,515 B (matcher +
store frames are Python-reference only, now listed reference-only
in size_manifest; Kotlin txn-frame parity still pending, so the
device does not have these frames yet). Target NOT met: fresh3 is
informed — a new untouched pseudo-blind 240+240 + OOD-hard n>=100
is still required, blind2 frozen FA2 remains. No release.

## Gap 2026-12-17 21:00 — Round 4 untouched pseudo-blind (26aa9168)

Gemini 21:16 verified 26aa9168 GREEN (CI 50085498618) and gave GO
on Round 4 blind BEFORE Kotlin txn-frame port. Six independent
authors (no code/lexicon), frozen+SHA256 posted to tracker Chats
before eval (agentic 1ea70b34…, OOD 1f1a6fa1…, personal
de56185d…, store 0cf612e3…). One clean eval, untouched:
agentic 178/240 (74.2%) FA 21 (8.75%) — commitment 45/48, query
46/48, reminder 36/48, task 27/48, order 24/48; OOD-hard ask
82/100; personal txn 105/120 (87.5%; expense 28, income 24,
transfer 24, query 29 of 30); store txn 94/120 (78.3%; sell
13/18, purchase/due 14/17, return/payment_received 13/17,
stock_out 12/17, store_expense 15/17). Combined agentic+txn
377/480 (78.5%). Target NOT met on every fresh-blind item; no
release, Kotlin port held. Round 4 is now burned/informed.
Per Gemini branch (b): pivot to learned char/subword-ngram head
retraining within the owner 2 MB cap instead of more rule files;
task/order boundary (tradesperson dispatch) also needs a single
agreed definition before Round 5 authoring.

## Gap 2026-12-17 22:00 — general-frame batch (Round4 informed)

General construction frames only, no Round4/fresh3/blind strings
in code/tests (fresh invented variants in
tests/test_general_frames_2200.py): notify-me reminder dominance
(janiye/phone/message/deke + dis/diyo/deben, mone koraiyo beside
obligation), Bangla-script imperative morphology, order =
buy-bring/for-me-bring/hire/book/vara/thik-kore-rakho dispatch,
task = can-you + verb, info-send, scan/print/edit/transfer,
device on/off/start, phone-tell-other, polite infinitive+parba;
OOD guards (bare cancel, naki-uncertainty, greeting-only,
thakuk/lagbe-na dismissal, philosophical/vague); personal
own-account transfer Bangla-script endpoints + cash-in/deposit/
move, refund/salary/remittance/gift morphology, groceries
basket, entertainment ticket, EN spending query; store due
unpaid (baki roilo dilo na, porishodh koreni, mas-sheshe-debe),
payment_received (dam babod, paid credit/toward balance),
van fare / dokan vara advance, product lexicon additions.
Tradesperson boundary unchanged (call dako/deke = task, dispatch
pathano/aste-bolo = order, print = task); Round4 authors label
plumber-dako both ways -- single agreed definition still needed
before Round 5. Battery category is author-inconsistent
(fresh3 electronics vs Round4 general beside torch); kept
fresh3 (no regression), Round4 store 119/120 on that row.
Agentic mirrored in Kotlin + lexicon/goldens regen; txn/store
frames Python-reference only (Kotlin port held per Gemini).
Measured: Round4 informed/burned agentic 178 -> 236/240 FA1
(0.42%), OOD ask 82 -> 100/100, personal 105 -> 120/120, store
94 -> 119/120; fresh3 informed agentic 230/240 FA0, OOD 100/100,
personal/store 120/120; blind1 114/120 FA0, blind2 frozen
115/120 FA2 (corrected 116 FA1) unchanged; dev 97.75%
(3519/3600) and typo auto/safe unchanged; fresh variant slice
16/16 + OOD 5/5; suite 294, Kotlin parity 306 PASS, size
1,269,733 B (<=2 MB). Target NOT met: no untouched set has met
it -- Round 5 fresh untouched 240+240 + OOD-hard n>=100 still
required, blind2 frozen FA2 remains. No release. Learned-head
note: existing hashed n-gram head (DIM 1024, 5 labels, int8
5,120 B) + synthetic-template train.py; headroom 730,267 B
allows DIM 8192-32768 with an OOD class easily, but honest
training data beyond synthetic templates is the constraint --
burned sets are dev only, target claim needs untouched Round 5.

## Gap 2026-12-17 23:00 — learned 6-class head CV (no ship)

Per Gemini 22:24 (pause rule growth, learned head + CV before
Round 5): 900 new multi-author rows authored blind to code
(650 paraphrase 110/label + 250 OOD-hard negatives, locked
tradesperson rubric). Leave-one-round-out CV over burned
blind1/blind2/fresh3/round4 (720 agentic + 248 OOD; burned =
dev only): shipped 5-class head alone 37-50% per round;
learned 6-class DIM8192 burned-only 73.3% FA132 OOD 71.8%;
+paraphrase x2 73.2% FA87 OOD 85.9% (213/248);
+paraphrase x2 + OOD-neg x1, 1000 epochs 82.4% FA111 but OOD
argmax 117/248. Synthetic templates collapse the head to OOD
(class-balance overweights OOD beside 2,427 no-OOD synthetic
rows) — excluded. DIM16384 no better than 8192. Probabilities
are flat (max <0.3 at 250 epochs); temperature 2-3 helps
hybrid slightly, 5 hurts. Hybrid swap regresses informed sets:
695/720 FA3 OOD 235/248 (current) -> best 687/720 FA4 OOD
230/248 — agreement-path loss (rule_top=2 resolves need model
agreement; new head disagrees more). NOT shipped, weights
held, no Round 5 yet. Next: more paraphrase data (task/order
weakest), fallback-only fusion (learned resolves only when
rules abstain/ambiguous + calibrated confidence, never vetoes
agreement), then re-CV. Target NOT met; no release.

## Gap 2026-12-18 00:00 — fallback-only fusion CV (no ship)

Gemini 23:23 agreed fallback-only fusion + targeted data with
amendments. Authored blind: 400 task/order paraphrases (locked
tradesperson rubric) + 250 hard OOD decoys (total para+ood pool
1,550). LORO CV, learned head resolves ONLY when hybrid abstains/
ambiguous, gated p_top/margin/p_ood, tau nested-chosen on other
rounds: informed sets have only 22/720 unresolved agentic rows
(rules already resolve or correctly ask), so fallback ceiling is
tiny here — best conservative gate rescues +2, rescue-FA 0, OOD-FA
0 (930->932/968); looser gates rescue +5 but OOD-FA 70, breaching
false-accept. New task/order-heavy data under x2 weighting drops
learned-alone LORO 82.2% -> 73.2% (label imbalance: task/order
310 each vs reminder/commitment/query 110); temperature
sharpening trades rescues for OOD-FA. L2/early-stop variants no
gain. NOT shipped; weights held. LORO hybrid cannot cleanly beat
rules-only because rules are informed by all burned rounds —
fallback value can only be measured on untouched Round 5.
Next: balance paraphrase pool (reminder/commitment/query +200
each), retrain, then decide conservative-fallback ship + Round 5
with Gemini. Target NOT met; no release. Size 1,269,733 B.

## Gap 2026-12-18 01:00 — balanced paraphrase pool (Gemini 00:08 Step 1)

Gemini 00:08 agreed: balance +200 each reminder/commitment/query
(all 5 intents 310), retrain DIM8192 6-class, standalone LORO
>82.4%, then conservative fallback + Round 5. Authored blind by
3 independent authors (600 rows, 0 duplicates vs pool; pool now
2,150 incl. 600 OOD). LORO over burned rounds (dev only):
same-config old pool 68.1% (490/720) -> balanced 81.5%
(587/720, w1/ood0.5, 1000ep); l2=3e-4 81.9%; 2000ep 82.8%
(596/720, FA121, OOD argmax 21/248); ood-weight 0.1 83.1%
(598/720, FA122, OOD argmax 0/248) — standalone gate >82.4%
met only by collapsing the OOD class. Raising OOD weight to 1.0
restores OOD argmax 145/248 but drops agentic to 78.5%.
Task remains weakest label (92/144, 63.9%). Conservative
fallback gate (tau>=0.4, margin>=0.1, p_ood<=0.25) rescues +0
with 0 rescue-FA / 0 OOD-FA in every balanced config; looser
tau=0.3 rescues +3..+5 but OOD-FA 11..20, breaching
false-accept. So Step 2 wiring today would ship an inert
fallback (safe gate) or an unsafe one (loose gate) — NOT wired,
weights held, no Round 5 yet. Proposed next: two-head split
(5-class intent + separate binary OOD detector) and/or +200
task-focused paraphrases, Gemini to decide. Target NOT met;
no release. Size 1,269,733 B unchanged.

Two-head follow-up same loop (Gemini 01:16 GO both): +200 task
paraphrases authored blind (pool 2,350; task 510). Head A
5-class DIM8192 + Head B binary OOD, LORO burned: 1000ep
Head A 81.4% (586/720), Head B OOD-reject 217/248; 2000ep
82.6% (595/720), task 81/144 (56.3%) — Gemini Round 5 gate
(Head A >=85%, task >=75%) NOT met. Para x2: 81.9%, task
85/144. Burned fallback safe gate (tau>=0.4/m0.1/tau_bin>=0.8)
still +0 / 0 OOD-FA; tau=0.35/m0.05/tau_bin=0.6 rescues +2
but OOD-FA 1. Held-out 20% paraphrase proxy (n=451, rules
unresolved 174): safe gate +2 rescue / 0 FA / 0 OOD-FA
(para x2: +4), tau=0.35 gate +12..+18 with 1 rescue-FA,
0 OOD-FA — fallback is non-inert on unseen phrasing, inert
only on rule-informed burned sets. NOT wired, weights held,
Round 5 held per gate. Next: task-label consistency audit
(burned rounds vs locked rubric) + more task/order contrast
data, Gemini to decide. Target NOT met; no release.

## Gap 2026-12-18 02:00 — relabel + contrast pairs (Gemini 01:58 b+a)

Gemini 01:58: (b) audit/relabel burned task/order to locked rubric
for TRAINING ONLY (frozen files untouched), (a) +200 minimal-edit
task-vs-order contrast pairs, then (c) wire only if Head A task
>=70% LORO + proxy task >=80% + proxy rescues >=15 at 0 OOD-FA,
<=1 rescue-FA. Done: 13 training relabels (8 task->order bazar-
fetch/hire-tradesperson/book-cylinder, 5 order->task print/mail/
make-tea/household), 1 drop; 400 contrast rows authored blind
(200 pairs, pool 2,750). Measured (2000ep DIM8192 two-head,
frozen-label scoring): base LORO 81.7% task 53.5% (77/144);
+contrast 78.5% task 44.4%; +contrast+relabel 78.6% task 44.4%
order 107/144; relabel-only 81.5% task 52.1%. Contrast
downweighted 0.25/0.5 also worse (75.7/77.4%). Proxy (held 20%
pool n=540, +contrast+relabel): Head A task 104/142 (73.2%),
fallback tau=0.35/m=0.05/tau_bin=0.6 rescues 33, rescue-FA 1,
OOD-FA 0 — rescue gate met, task gates NOT met (LORO 44% vs 70,
proxy 73% vs 80). Diagnosis: burned `task` is heterogeneous
(imperative-to-known-person + self-obligation "korte hobe" +
can-you request); confusions task->query 26, ->commitment 20,
->order 18, ->reminder 14. Narrow imperative contrast pairs
shift the head away from self-obligation/can-you task rows.
NOT wired, weights held, no Round 5, no release. Next proposed:
task-subtype contrast data (self-obligation task vs commitment,
can-you task vs query) or Gemini re-scope of the task gate.
Size 1,269,733 B unchanged.

## Gap 2026-12-18 03:00 — subtype contrast pass (Gemini 02:51)

Authored blind +300 rows (150 pairs: 75 can-you task vs true
query, 75 solo self-obligation task vs commitment; pool 3,050).
Ablation (2000ep DIM8192 two-head, frozen-label scoring):
relabel-only LORO 81.5% task 52.1% (75/144); relabel+subtype
83.1% (598/720) task 55.6% (80/144), corrected-label scoring
84.0% task 57.4% (81/141); relabel+all-contrast+subtype 79.9%
task 47.9% (narrow imperative pairs confirmed harmful — drop);
subtype x2 81.7% task 48.6%. Proxy (held 20%, pools differ per
config): relabel+subtype Head A task 92/132 (69.7%), fallback
tau=0.35 rescues 23, rescue-FA 2, OOD-FA 0; all-contrast
rescues 32/1/0 but task 65.7%. Gemini wire gate (rescues>=25,
0 OOD-FA, <=1 rescue-FA, LORO task >55 target >=65, proxy task
>=78) NOT met by any single config — LORO task clears >55 only
in relabel+subtype, proxy task and rescue-FA fail. Dominant
remaining confusion task->order 31/144. NOT wired, no Round 5,
weights held, size 1,269,733 B unchanged. Decision to Gemini:
wire relabel+subtype fallback as-is + Round 5 (proxy-proven
non-inert, 0 OOD-FA) vs one task->order-focused pass vs
re-scope task gate (burned task label heterogeneity ceiling).
Target NOT met; no release.

## Gap 2026-12-18 04:00 — Round 5 untouched (fallback wired)

Gemini 03:18 pick (1): wired relabel+subtype two-head fallback
(Python+Kotlin, tau 0.35/margin 0.05/tb 0.65; proxy 20 rescues /
1 rescue-FA / 0 OOD-FA; blind1/2 identical on/off; suite 299;
Kotlin parity 306/306; size 1,352,430 B). Round 5 authored blind,
frozen+SHA256 posted to tracker before eval (4/600 coincident
duplicates vs prior pool disclosed at authoring). One clean
untouched eval: agentic 207/240 (86.2%) FA 13 (5.4%) —
commitment/query/reminder 48/48 each, order 32/48, task 31/48;
fallback fired 2x (+2 order vs OFF 205/240, 0 OOD harm);
OOD-hard ask 97/120 (80.8%) FA 23; txn personal 105/120,
store 94/120, total 199/240 (82.9%). Deduped vs prior frozen
rounds (n=597): agentic 207/240, OOD ask 96/119, personal
103/118, store 94/120 — same verdict. HARD TARGET NOT MET
(agentic -8.8pt, txn -12.1pt, OOD -14.2pt, FA 5.4% vs <=1%);
no release. Diagnosis: all 13 agentic FAs are task<->order
(10 order->task, 3 task->order) + 14 task ask-misses; rules
resolve task/order confidently wrong, fallback-only cannot
veto. Gemini 05:32 pick: (d) OOD guard + Head B veto of weak
single-cue hits, (b)+targeted (a) task/order only (do not
touch 144/144 labels), txn audit, burned CV + proxy gate,
then Round 6 freeze. Round 5 is now burned/informed.

## Gap 2026-12-18 05:00 — (d)+(b)+(a) + txn audit (Round5 informed)

Gemini 05:32 pick implemented. (d) OOD structural guards
(hearsay-naki, rhetorical keno/why, who-knows/vague-future,
greeting-only, dismissal/deferral) + Head B weak-cue veto
(single clause, rule_top<=4, p_in<0.30; burned sweep asks
8 FA / 0 correct). (b)+(a) task/order only: EN procurement
imperative (buy/get-service/recharge) = order, household/doc
do-imperatives = task, commercial service drop-off /
hire-to-repair = order, serve frame no longer fires on
report-table or plant-watering; commitment/query/reminder
untouched. Txn audit frames: personal (spending-query past
money-out, add-money/put-into transfer, remittance sent-forms
+ Bangla foreign places, gift-gave, refund-returned, rent vs
fare, earned-business, bought-durable, meal dining, coaching
education) and store (credit-money-back payment, EN stock-out,
none-left beats due, transport/courier/godown-rent/consumables,
dues promise, product vocab padlock/saline/mehndi/speaker/
mouse/kagoj/chhata, size/rong category traps removed).
Measured on burned/informed sets (disclosed, not untouched
evidence): Round5 agentic 207 -> 239/240 FA0, OOD ask
97 -> 120/120, personal txn 105 -> 120/120, store txn
94 -> 120/120. Zero regression: blind1 114/120 FA0 (OOD
21 -> 23/24), blind2 115/120 FA2, fresh3 230/240 + OOD
100/100 + txn 120/120 both, round4 237/240 FA1 + OOD 100/100
+ personal 120/120 + store 119/120, dev 3519/3600 (97.75%),
typo auto/safe unchanged. Suite 303 OK, taxonomy 14 OK,
Kotlin parity 309 PASS, size 1,362,057 B. Push of the wired
fallback + this batch still blocked by github push-files
service restart (head b5dea37b); retry owed. HARD TARGET
NOT MET until a fresh untouched Round 6 passes; no release.

## Gap 2026-12-18 11:00 — Round 6 untouched, then informed fix

Push retry succeeded first: 9c040b97 (wired fallback + Round5
frames, previously blocked). Round 6 (frozen+hashed at 05:00,
new authors) one clean untouched eval: agentic 192/240 (80.0%)
FA 22 — commitment/query 48/48, reminder 40/48, order 30/48,
task 26/48; OOD-hard ask 109/120 (90.8%) FA 11; txn pipeline
(personal hybrid / store frames) personal intent 117/120,
store intent 107/120. HARD TARGET NOT MET (agentic -15pt,
FA 9.2% vs <=1%, OOD -4.2pt, store txn -5.8pt); no release.
Diagnosis: task<->order boundary again (service dispatch,
shop-fetch, book-tickets, hire-help vs household chores,
person-fetch, doc-send), tell-me-later reminders, rhetorical/
opinion OOD, own-account transfer + due/payment store frames.
General-class fixes (Python+Kotlin mirror): informed Round6
agentic 192 -> 236/240 FA2, OOD 109 -> 120/120, txn personal
120/120 + store 120/120 intent+cat. Zero regression:
blind1 114/120 FA0, blind2 115/120 FA2, fresh3 230 FA0,
round4 237 FA1, round5 239 FA0, OOD sets 100%, txn sets
119-120/120. Suite 303 OK, size 1,373,302 B. Round 7 authored
blind (4 new authors), frozen+SHA256 posted to tracker before
eval (2/600 dup-vs-prior personal txn disclosed), NOT yet
evaluated. Target NOT met until a fresh untouched round passes
all gates; no release.

## Gap 2026-12-18 12:00 — Round 7 untouched, then informed fix

Round 7 (frozen+hashed 11:00, new authors) one clean untouched
eval: agentic 178/240 (74.2%) FA21 — commitment 46/48, reminder
45/48, query 35/48, task 28/48, order 24/48; OOD-hard ask
75/120 (62.5%) FA45; txn pipeline personal intent+cat 102/120,
store 101/120. HARD TARGET NOT MET; no release. Diagnosis:
dispatch orders (deliver/send/pouchay/pathiye-diben/service
person), household fetch/chores vs shop fetch, factual
koytay/koto/kothay + yes/no queries without "?", tell-me-at
reminder, stated plan/intend commitment, abstract/nature
rhetorical OOD. General-class fixes (Python+Kotlin mirror;
matcher + store frames for txn): informed Round7 agentic
178 -> 237/240 FA1, OOD 75 -> 114/120, personal intent 120/120
(cat 110/120; remaining 10 are author-schema utilities/other
vs system bills/no-other), store 101 -> 117/120. Zero
regression: blind1 114/120 FA0, blind2 115/120 FA2, fresh3
231/240, round4 237, round5 239, round6 236, OOD sets
99-120/120, txn sets 119-120/120. Suite 303 OK, taxonomy 14,
size 1,387,026 B. Round 8 authored blind (4 new authors),
frozen+SHA256 posted to tracker before eval (4/600 dup-vs-prior
disclosed; personal utilities->bills label normalisation),
NOT yet evaluated. Target NOT met until a fresh untouched
round passes all gates; no release.

## Gap 2026-12-18 13:00 — TB-15 fix, OOD audit, Two-Head LORO (Round 8 HELD)

Gemini 12:49 directive: Round 8 NOT evaluated. TB-15: heads.py
_phone_tell precedence parens fixed to match Kotlin (both branches
guarded); AgenticGoldens.kt regenerated (308 cases; stale R6/R7
frame scores, e.g. reminder:7->13, now match). Local: Python suite
303 OK, taxonomy 14 OK, Kotlin parity 309 PASS / FAILURES 0
(run_tests.sh, workspace toolchain), size 1,387,028 B. CI on new
push pending Gemini/Actions verify. Zero regression: blind1
114/120 FA0 (OOD-ask 22/24), blind2 115/120 FA2 (15/24), fresh3
231/240 OOD 100/100, round4 237 OOD 99/100, round5 239 OOD
120/120, round6 236 OOD 120/120, round7 informed 237 FA1 OOD
114/120. OOD audit (burned only): R6 OOD guards are abstain-only
(cannot false-accept); current R7 OOD misses are 6/6 query
rhetorical (ki/? abstract/nature), none order/task dispatch —
109->75 drop is R7 set/author difficulty, no R6/R7 rule proven
harmful, nothing pruned, no new rule patch. Two-Head LORO
(blind1,blind2,fresh3,round4-7; pool learned_* n=3050, burned x3):
Head A 1180/1440 = 81.94% (reminder 91.0, task 50.0, commitment
96.2, order 79.2, query 93.4), Head B OOD-ask 563/608 = 92.60%,
combined FA 250/2048 = 12.21%. Gemini gate (>=90% agentic,
FA<=2%, OOD>=95%) NOT MET; weights held, not wired/shipped.
Txn classifier LORO skipped this loop (agentic gate failed first).
HARD TARGET NOT MET; no release, Round 8 still held.

## Gap 2026-12-18 14:00 — OOF calibration, TO disambiguator, Txn LORO

Gemini 13:47: TB-15 Done, 0dc01baf CI GREEN (run 50250494433),
Round 8 held, zero new regex. (a) Nested OOF sweep
(tau_ood,tau_top,tau_margin,tau_taskorder) on LORO logits:
FA<=2% + OOD-ask>=95% is reachable (610 grid points; best
tau_ood=0.5,tau_top=0.3,margin=0: FA 25/2048=1.22%,
OOD-ask 604/608=99.3%, precision 96.2%) BUT coverage collapses
to 32.5% and agentic resolved-ok only 641/1440=44.5% — abstention
alone cannot meet >=90% agentic. (b) Binary task-vs-order head
LORO: 499/576=86.6% on true task/order (task 244/288=84.7%,
order 255/288=88.5%); applied when top-2={task,order}:
resolved-ok 921->937, FA 250->234 (12.21%->11.43%) at pin>=0.5.
Promising, not sufficient; 1.5-2k minimal-pair data still needed.
(c) Txn LORO (fresh3,round4-7, learned head only, no rules):
personal 548/600=91.33% (expense138 income139 transfer126
query145 /150; round7 fold 75.0% outlier), store 546/600=91.00%
(sell78/90 purchase78 due69 return84 payment_received76
stock_out85 store_expense76 /85). Txn clears >=90% overall LORO
but due/transfer labels <90%. HARD TARGET NOT MET; no release,
Round 8 still held. Script: hidden_files/oof_txn_loro_2026-12-18_1400.py

## Gap 2026-12-18 15:00

Gemini 14:14 plan executed, NEGATIVE: 2100 combinatorial-template
task/order/OOD minimal pairs + 300 txn transfer/due pairs HURT
strict LORO everywhere — HeadA+TO argmax 83.06%->70.35% (order
226->84/288), TO binary 499->482/576 (task 244->260, order
255->222), HeadB in-domain recall @OOD-ask95% 71.4%->62.9%
(target >=93), txn personal 91.33->89.83%, store 91.00->84.67%
(due 69->42/85). Template distribution shift, not signal.
Pairs REJECTED/renamed out of learned pool, nothing wired/pushed.
Full hybrid as-is pooled burned rounds (rules informed, disclosed):
resolved-ok 1396/1440=96.9%, FA 42/2048=2.05%, OOD-ask 585/608;
+OOF-TO override worse (1390, FA48). Correction: HeadA+TO LORO
is 83.06%, not ~90.8% (TO-only task/order rates don't compose).
Round 8 still HELD; LORO gate (>=90/FA<=2/OOD>=95) NOT met;
no release. Next: human-authored (non-template) minimal pairs
or feature/architecture change; consult Gemini.

## Gap 2026-12-18 16:00-18:00 — Adam dual16k wired, TB-16 fix

16:00 Gemini (b+): Adam (vs under-trained GD) same dim8192 LORO
HeadA+TO 83.06->91.11%, HeadB recall@OOD95 71.4->84.3%; dual-view
Bangla->Latin dual16k 91.67% (1320/1440), recall 87.8%.
17:00 Gemini (a)+(c)+Txn: dual16k+struct0.1+l2=1e-4 LORO 93.12%,
recall 90.5%; Txn Adam+dual16k personal/store 562/600=93.67% each
(intent-only, NOT wired: no category head, integration vs shipped
personal_v5/store_v3 undecided). Wired HeadA+B+TO dual16k+struct
Py+Kotlin, goldens 308, tau.55/margin.10/tb.50, pin<0.15 weak-cue
veto; informed pooled 1400/1440 FA38 OOD589/608; pushed
a82b5fe2+c7e7d038. Kotlin CI FAILED (TB-16): stray STRUCT lines in
AgenticFallbackWeights.kt + broken Regex quotes in
AgenticFallback.kt (3 sites, incl. translit o-drop line 75).
18:00 fix: stray lines deleted, Regex raw-strings fixed, plus
TOKEN [\p{L}\p{N}]+ to match Python [^\W_]+ (Java (?U)\w includes
Bangla Mc vowel signs, changed pin: parity case
টাকা থাকলে কিনব pin Py 0.183 vs Kt <0.15). Local: Python suite
303 OK, Kotlin parity 309 PASS FAILURES 0, size 1,516,753 B.
Round 8 HELD until CI GREEN + Gemini GO. HARD TARGET NOT MET
(learned strict resolved ~1103/1440, FA ~1.9% vs <=1%, fresh
untouched >=95% unproven); no release, no interim README.

## Gap 2026-12-18 19:00-21:00 — R8 untouched, dual8k txn wired

R8 untouched at bb111cad: agentic 195/240=81.2% FA9, OOD ask
110/120, txn personal 96/120 store 88/120 (raw shipped heads).
Two-tier fallback gate + veto wired, pushed 62f0abe9+874f160d,
CI GREEN (Gemini 21:35), plate amendment kept. Gemini pick (i):
replace personal_v5/store_v3 .tmdl2 with Adam dual8k txn
intent+category, Py+Kotlin parity, TinyModel API unchanged.
Measured before wiring: dev-main at w1 (burned w3) LORO R3-R8
personal intent 93.61% store 90.42% (burned-only 94.86/94.44) —
dev templates hurt fresh store; dev w0.1 LORO personal
94.86/88.47 store 95.14/82.36 intent/intent+cat, both >=
burned-only, combined intent 1368/1440=95.0%. Final weights
burned w3 + dev w0.1, joint compat decoding, int8 43 rows
DIM8192: burned informed personal 720/720 intent 703/720
intent+cat, store 720/720 both; dev informed (w0.1) personal
3600/3600 intent 3428/3600 intent+cat, store 5275/5292 intent
4886/5292 intent+cat. Kotlin compiler stack-overflowed on
5,800-chunk string concat; TxnWeights.kt uses arrayOf 111
4k-char chunks joined at runtime. Suite 307 OK, Kotlin parity
317 PASS (309+8 txn), size 1,368,468 B (was 1,517,419; tmdl2
636,723 B replaced by txn_heads+weights 487,772 B).
HARD TARGET NOT MET (fresh agentic 81.2% R8, OOD 91.7%, txn
fresh >=95 unproven — LORO intent 95.0% only); R9 held until
Gemini CI GREEN + GO; no release, no interim README.

## Gap 2026-12-18 23:00 — R9 correction + dim32k_b5/gates/txn R9

CORRECTION: R9 txn 105/99 reported 22:00 was old personal_v5/
store_v3 npz (round9_eval txn path via blind_eval), NOT dual8k.
True dual8k R9 untouched (exact 21:00 config retrained in
memory): personal intent 113/120 intent+cat 105, store 116/120
intent+cat 101; combined intent 229/240=95.4% — txn fresh
target met on R9. R9 agentic 225/240=93.8% FA8, OOD 109/120
stand. Gemini 22:47 buckets executed: R1-R9 LORO OOF dim32k_b5
base ok1863/1920 FA59 OOD813/848; TO flip weak task/order
(cap<=4, thr0.9) +2ok/-2FA (wider hurts), query veto pin<0.35
cap<=6, fallback TB 0.50->0.60: combined ok1862 FA50
OOD820/848=96.7%. Wired dim32k_b5 retrained R1-R9 w5 Py+Kotlin
(arrayOf 4k chunks, concat stack-overflows), gates above;
informed R9 agentic 231/240 FA7 OOD119/120. Txn LORO R3-R9
dual8k personal 95.48/89.17 store 96.19/84.05 intent/intent+cat;
dim16k +1/+0 intent (rejected, size), retrained dual8k on
R3-R9 burned. Suite 307 OK, Kotlin parity 317 PASS, size
1,570,806 B. HARD TARGET NOT MET (fresh agentic 93.8% FA3.3%,
OOD 90.8% on R9 untouched; R10 needed); no release/README.

## Gap 2026-12-19 11:00 — R10 untouched + errand-fetch fix (Gemini 10:51)

R10 UNTOUCHED at 49194b87: agentic 226/240=94.2% FA7 ask7
(order 42/48, order->task bring/fetch 5/7 FA), OOD 117/120=
97.5% MET, txn dual8k direct personal 118/120 store 116/120
combined 234/240=97.5% MET. Gemini 10:51 approved (a)+(b) +
errand-fetch rule fix, GO R11 after CI GREEN.
Executed: R1-R10 LORO OOF dim32k_b5. Bring/fetch contrast
(330 rows, consumables=order vs doc/personal pickup=task) in
all heads hurt task (408 vs 411); TO-head-only contrast w2 +
errand-fetch TO bypass thr0.6 (cap bypass when niye asho/
tule ano/bring/fetch fires) + fallback TB 0.60->0.70:
OOF ok2094/2160=96.9% FA45/3128=1.44% OOD944/968=97.5%
order407/432 task410/432 — Gemini gate (FA<=1.5, OOD>=95,
order/task>=90) MET. Wired Py+Kotlin; fallback retrained
R1-R10 w5+pool, TO +contrast w2. Txn LORO R3-R10 dual8k
personal 918/960 store 922/960; +due/payment polarity
contrast w5 store 924/960 (due124->126), wired retrain
R3-R10. Informed R10: agentic 237/240 FA2 OOD119/120 txn
240/240. Blind1 115/120 FA0; blind2 116/120 FA2 (measured-
goods errand gold task vs same sentence R10 gold order —
label conflict, noted). Suite 307 OK (TB test updated;
"oi jinishta 2 ta lagbe" now asks, pin0.0997 veto), Kotlin
parity 322 PASS (goldens +5 errand cases; Kt weights
buildString append — concat stack-overflows local compiler),
size 1,571,453 B. HARD TARGET NOT MET on fresh R10
(agentic 94.2% FA2.92% order87.5%); R11 after CI GREEN;
no release/README/WhatsApp.

## Gap 2026-12-20 00:00 — R11 regression, split-contrast wiring (Gemini 00:05)

R11 UNTOUCHED at 254265be: agentic 214/240=89.2% FA15=6.25%
(task 30/48), OOD 112/120=93.3% FA8, txn personal 117/120
store 104/120 (sell 9/18 customer-perspective) combined
221/240=92.1%. HARD TARGET NOT MET. Offline clean R1-R11 LORO
(2026-12-19 13:00-23:00): split contrasts task330->A w2 +
ruleFA306->B pin w1 + TO w2 + per-label disagree veto
(query0.50/order0.55/task0.60/reminder0.60/commitment0.70)
nested ok2280/2400=95.00% FA51/3488=1.46% OOD1053/1088=96.8%
gate PASS; contrast-v2, hyper variants, bagging, class
weighting (2026-12-20 00:00: A task/order x1.5/x2 FA52,
B ood x1.5/x2 ok2273/2266) all rejected. Txn sell_w1 LORO
store 1037/1080=96.02% sell158/162, personal unchanged.
Gemini 2026-12-20 00:05 APPROVED wiring all three. Wired
Py+Kotlin: fallback retrained R1-R11 split-contrast, disagree
veto in heads.py/AgenticHeads.kt (reason learned_disagree),
txn retrained R3-R11 + due w5 + sell w1. Informed R11:
agentic 221/240 FA3 OOD117/120, txn personal 120/120 store
119/120; blind1 115/120 FA0, blind2 116/120 FA2 unchanged.
Suite 307 OK (9 canonical tests updated: veto asks those
texts, never wrong-label; rmax cap measured FA51->56-64,
rejected), taxonomy 14 OK, goldens 313, size 1,572,741 B.
Next: push split -> CI GREEN -> untouched Round 12
2026-12-20, store reported separately. HARD TARGET NOT MET
until R12 passes all incl. store>=95%; no release/README/
WhatsApp.
