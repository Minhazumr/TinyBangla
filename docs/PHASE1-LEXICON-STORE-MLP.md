# Phase 1 lexicon + Store MLP feasibility (2026-12-15)

## CI fixes
- Kotlin spelling: Python EXPLICIT and Kotlin Spelling.EXPLICIT both 560 entries, exact key/value parity verified; stale 448 comment fixed.
- gradlew: local mode executable; CI now `chmod +x ./gradlew && ./gradlew ...` so a 100644 git mode cannot break CI. Proper git mode fix still preferred on push.

## Lexicon Phase 1 — feasible now
BASE teacher (+35 KB) + misspellings candidate (376 KB) fit 4.27 MB headroom.
Coverage gains measured, dev no regression. Merge after Gemini/critic review: 0.5 day.

## Store MLP — feasible, not yet proven better
Sparse embedding-bag MLP prototype (hashed 8192, hidden 64): int8 ~513 KB,
fits headroom; Kotlin inference is lookup+matvec, trivial. Random dev split
99.94% vs linear 99.82% — template leakage, NOT evidence vs v7 dev 83.6%.
Proper path: train on v7 synthetic recipe, evaluate dev/held-out/unseen +
blind set, calibration/OOD gates. Timeline: 2-3 days train/eval, +1 day
Kotlin port/parity. Ship only if beats v7 on held-out/unseen, no BASE regression.
