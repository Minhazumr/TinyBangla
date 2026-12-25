# TinyBangla ground-up v2 (dev only, DDEP-12)

Shared trunk + pluggable heads. NOT main, NOT release, no README change
to repo root. See PROPOSAL.md (architecture, heads current+new, BASE
gate) and PREREG.md (frozen protocol + v2.1 amendment).
- train_groundup.py — v2.0 naive shared trunk + 10 linear heads
- train_v21.py — v2.1 mode-FiLM + per-group adapters 256->128
- results.json / results_v21.json — template-heldout metrics (NOT fresh)
Weights .npz are local/binary; not pushed via connector (binary route
blocked) — regenerate with the train scripts, seed fixed.
