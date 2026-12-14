# Android adapter notes (not implemented here)

The core in `src/main/kotlin/tinymodel/` has no Android dependency. An
Android app (e.g. BASE) wires it up roughly as below. This file is guidance
only — no Android code exists in this repo yet, and none of it has been
compiled or run on a device.

## Packaging

- Copy `assets/model/personal_v5.bin`, `store_v3.bin`, `labels.json` into
  the app's `assets/model/`. Combined ~4.9 MB uncompressed; int8 weights
  compress poorly, so expect most of that in the APK/AAB. Ship only the
  mode(s) the build needs.
- Add the core sources as a plain Kotlin/JVM module or source set; no
  extra dependencies. Min SDK is unconstrained by the core (no
  `java.security`, no streams beyond arrays); `String.encodeToByteArray`
  etc. are Kotlin stdlib.

## Loading (once, off the main thread)

```kotlin
// Sketch only.
val labels = JSONObject(assets.open("model/labels.json").bufferedReader().readText())
val meta = labels.getJSONObject("models").getJSONObject("personal_v5")
val intents = meta.getJSONArray("intents").toStringList()
val categories = meta.getJSONArray("categories").toStringList()
val bytes = assets.open("model/personal_v5.bin").readBytes()
val weights = ModelFormat.parse(bytes, intents, categories) // throws on CRC mismatch
val learning = PersonalLearning(weights)
learning.restoreFrom(fileStore) // see Persistence
val model = TinyModel(weights, learning)
```

Parse cost is one pass over ~2.2 MB plus CRC; keep the `TinyModel`
instance for the process lifetime. Do not re-parse per prediction.
Prediction itself is sparse: a few hundred hashed features × 21 classes,
no allocation-heavy work; still call it off the main thread if the UI
path is latency-sensitive, and serialize predict/learn on one executor
(concurrent predict+learn is not guaranteed consistent).

## Persistence of personal state

Implement `PersonalStateStore` over app-private storage, e.g. a file in
`filesDir` written atomically (write temp + rename), or DataStore with a
Base64/bytes value. `exportState()` bytes are opaque and CRC-protected;
on `importState` failure (corrupt, or weights updated to a new build —
fingerprint mismatch throws by design) fall back to a fresh
`PersonalLearning` and log it; do not crash the entry flow. Persist after
each confirmed correction, not on every prediction. `reset()` + store
`clear()` is the user-facing "forget what the model learned about me".

## UX / product rules the adapter must enforce

- Learn **only** when the user explicitly confirms/corrects a label in UI
  (`ExplicitCorrection(userConfirmed = true)`). Never learn from a
  prediction the user merely accepted or didn't edit.
- Gate auto-fill on `confidence` (and ideally `margin`); below the gate,
  ask. The threshold is a product decision — confidence calibration on
  real text is unmeasured, so start conservative.
- Amount/date/account are **not** model outputs (amounts are masked in
  features). Extract them with rules in the adapter and show them for
  confirmation like any other field.
- Mode is explicit user/app context: personal model for personal entries,
  store model for shop entries. Never mix records or personal state across
  modes; each mode has its own `PersonalLearning` + stored state.
- Personal state stays on-device unless a separate, consented sync/donate
  flow exists. Nothing in the core does network I/O.

## Testing on Android

Run `ContractTest` on the JVM first (`run_tests.sh` with a JDK), then add
an instrumented smoke test that loads the real assets and predicts the
parity samples, so asset packaging/labels drift is caught. Re-run
`tools/export_weights.py` + `tools/parity_test.py` whenever weights change,
and bump the app-side expectation that old personal state will be rejected
(fingerprint) after a weights update.
