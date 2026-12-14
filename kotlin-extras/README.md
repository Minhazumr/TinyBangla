# kotlin-extras — taxonomy consultant, confidence gate, community anonymiser

Pure Kotlin, zero dependencies (no JSON library, no network), placed here
to avoid conflicting with a future `kotlin/` inference module. Each file
≤400 lines. Python reference mirror + tests in `../tests/`
(`python3 -m unittest discover -s tests -t .` from `tiny-model/`; no
pytest on this VM, stdlib unittest used).

| File | What |
|---|---|
| `src/main/kotlin/dev/tinymodel/extras/TaxonomyConsultant.kt` | Canonical taxonomy API over `taxonomy/taxonomy.json` |
| `src/main/kotlin/dev/tinymodel/extras/ConfidenceGate.kt` | Confidence + ambiguity gate |
| `src/main/kotlin/dev/tinymodel/extras/CommunityAnonymiser.kt` | Correction anonymiser, disclosure, queue stub |
| `src/main/kotlin/dev/tinymodel/extras/MiniJson.kt` | Stdlib-only JSON reader for taxonomy.json |

## Taxonomy consultant

```kotlin
val tax = TaxonomyConsultant.fromJson(assets.open("taxonomy.json")
    .bufferedReader().readText())
tax.modelOutput("soft drink", Mode.PERSONAL)   // "cat.beverage", ID only
val p = tax.propose("fizzy drink", Mode.PERSONAL) // creates nothing
// p.status == NEEDS_MERGE_DECISION, candidate cat.beverage (0.88)
tax.confirm(p, userConfirmed = true, decision = ProposalDecision.MERGE)
tax.mergeCategories("cat.dining", "cat.groceries", userConfirmed = true)
// cat.dining stays as tombstone; old ID/aliases resolve to cat.groceries
```

- `resolve`/`modelOutput`: exact canonical ID, legacy label, or alias →
  canonical `cat.*` ID; unknown throws `UnknownCategory` (never invents).
- `similar`: normalized Damerau edit distance + character 2–3-gram TF
  cosine + token containment, mode-filtered. Block ≥0.82, warn ≥0.62 —
  same constants/calibration as `taxonomy/taxonomy.py`.
- `propose` is proposal-only. `confirm` is the only create/merge path and
  throws `ConfirmationRequired` without `userConfirmed = true`;
  near-duplicates additionally need `distinctOverride = true` to create.
- Mutations are in-memory on a deep copy; the app persists (DB or
  re-serialized taxonomy) after a confirmed change.

## Confidence / ambiguity gate

```kotlin
val r = ConfidenceGate.evaluate(GateInput(
    text = "baki 80 taka", mode = Mode.STORE, intent = "due",
    confidence = 0.97, amountPresent = true))
// r.decision == ASK, questionKey == "baki_direction",
// options == [due_created, due_repaid]  -- confidence does NOT override
```

Order: (1) missing-information checks ask regardless of confidence —
baki/due with no direction cue, bare person+amount, bare item+amount
(personal: bought vs sold/received; store: sold/bought/returned/
stock-out), amount-only, account+amount, purpose-missing (`paid 150`),
amount-missing (queries exempt), non-canonical category. (2) Thresholds:
auto-record ≥0.90 with margin ≥0.20, confirm card ≥0.55, below that ask/
manual; NaN/out-of-range confidence fails closed. Thresholds are
configurable (`GateThresholds`) defaults, **not calibrated claims** —
tune per mode on real data. Note bare item+amount asks even for
`rickshaw 80 taka`: direction is genuinely missing (dev slice A2);
a one-tap answer can be remembered per user on-device.

## Community anonymiser + queue stub

```kotlin
val queue = CommunityQueue(CommunityConsent(
    donationOptIn = true, communityTermsAccepted = true,
    termsVersion = CommunityTerms.TERMS_VERSION,
    previewAcknowledged = true, adultConfirmed = true))
val preview = queue.preview(correction)  // exact payload JSON + disclosure
val id = queue.enqueue(correction)       // local handle only
queue.flush()                            // stub: sent=0, NO network
queue.delete(id); queue.withdrawAll()    // deletion / withdrawal
```

- Strips names (slots, known names, unknown capitalised mid-sentence
  words, Bangla possessive suffixes), amounts (digits EN/Bangla, commas,
  currency, number-words + taka), accounts/rails, dates, phone/email/URL,
  NID/account/txn IDs → `<PERSON> <AMOUNT> <ACCOUNT> <DATE> <ID>`.
  Fails closed if any digit/`@`/URL survives or nothing reusable remains.
- Payload: schema version, mode, anonymised pattern, predicted/corrected
  intent + canonical category, correction kind, terms version. No user/
  device ID, no timestamp, no hash of the original text.
- `enqueue` requires opt-in **and** accepted current community terms
  (`TERMS_VERSION`) **and** preview acknowledgement **and** adult
  confirmation; otherwise throws. Disclosure text EN + Bangla in
  `CommunityTerms` (optional, preview, withdraw/delete, trained-model
  unlearning limit, manual/BYOK alternative). `withdrawAll` clears the
  queue and turns opt-in/terms off.
- **No network is performed anywhere in this module.** A real uploader,
  server-side quarantine/k-anonymity threshold, retention and deletion
  endpoint are separate, counsel-reviewed work (see the disclosure in
  `../README.md` and `../MODEL-CARD.md`).

## Verification / limits

- 38 Python tests pass: taxonomy behaviour against the real
  `taxonomy.py`/`taxonomy.json`, gate + anonymiser against the mirror in
  `tests/reference/`, and Kotlin↔mirror parity (constants, disclosure,
  placeholders, no network APIs, line cap).
- **Kotlin compile status**: core + extras compile and contract tests pass
  (see `../docs/KOTLIN-PARITY.md`); extras behaviour beyond compilation is
  covered by the Python mirror tests above. First Android/Gradle build
  must still confirm on-device behaviour.
- Anonymiser is heuristic: an unknown lowercase name with no slot/known-
  name entry can survive in the pattern. Mitigations before any real
  upload: pass person/account slots + known names, preview, server
  quarantine, k-anonymity threshold.
