# Architecture
- Features: char n-grams 3-5 + word uni/bigrams, amounts masked to '#',
  hashed (MD5) into fixed dim, L2-normalized.
- Heads: per mode (Personal/Store) two logistic regressions: intent, category.
  Mode is explicit input context selecting the head; records never mix.
- Rules guard amount/date/account extraction; model never invents money.
- Confidence gate: low confidence -> user confirmation.
- Export: int8 per-row scaled weights. Pure-Kotlin inference feasible:
  hash, sparse dot product, argmax. No ML runtime.
