# experiments/ — historical training & evaluation scripts

These scripts used to live in the repo root. They were moved here
unchanged in behaviour (only import paths and root-relative
`OUT`/`ROOT` constants were adjusted) so the root shows the shipped
engine, not every iteration that produced it. **No weights were
retrained and no training behaviour changed in the move** — outputs
still land in the repo root exactly as before.

They are not dead code: several are import-coupled libraries
(`train.py` lexicons/features, `train_store.py` templates,
`train_v3.py:features_v3`) used by `store_direction/`, `spelling/`,
`lexicon/`, `hard_cases/`, `exp_devset/`, `exp_transformer/` and the
test suite. Canonical imports are now package imports, e.g.
`from experiments import train as P`. One root shim remains:
`../train_v3.py` aliases `experiments.train_v3` for
`kotlin/tools/parity_test.py`'s bare `import train_v3`; delete it
once that file imports the package path.

Run them as modules from the repo root (not as file paths, so package
imports resolve):

```bash
python3 -m experiments.train_v5    # retrain personal v5 (+ store v5)
python3 -m experiments.train_v3    # retrain store v3 (shipped store head)
python3 -m experiments.eval_v6b    # selective-lexicon hybrid evaluation
```

Retraining overwrites root `*_int8.npz` / `results*.json` files.
Shipped weights are Personal v5 + Store v3 (see `../CHECKSUMS.sha256`,
`../MODEL-CARD.md`); candidate heads (store v6–v8) are not shipped.
Any retrain must pass the transaction regression gate in
`../README.md` before replacing shipped weights.

| Script | What it is |
|---|---|
| `train.py` | v0.1 personal head: hashed char+word n-gram logistic regression, int8; lexicons, templates, feature function reused everywhere |
| `train_store.py` | v0.1 store head; store templates/lexicons reused by tests and `store_direction/` |
| `train_v2.py` | Iteration 2: expanded phrasing, corrected store schema (`due_account`/`payment_account`), calibration |
| `train_v3.py` | Iteration 3: Bangla morphology, suffix/shape features (`features_v3`, the shipped feature spec), alpha/temperature tuning; produced shipped Store v3 |
| `train_v4.py` | Iteration 4: compositional grammar, spelling augmentation + normalisation, hard-case oversampling |
| `train_v5.py` | Iteration 5: cached features, Bangla upweight, direction cues; produced shipped Personal v5 |
| `train_store_v6.py` | Store v6 candidate round 1: direction-aware fine-tune experiments E0–E5 |
| `train_store_v6b.py` | Store v6 round 2: retention-aware variants |
| `train_store_v6c.py` | Store v6 round 3: keyword-free due/payment frames |
| `train_store_v7.py` | Store v7 candidate: due/return/direction rotation fix (not shipped) |
| `train_store_v8.py` | Store v8 candidate: one more iteration on the v7-B frontier (not shipped) |
| `eval_v6.py` | Round 6 hybrid eval on v5: lexicon override, ambiguity gate, hard-case + spelling slices |
| `eval_v6b.py` | Round 6b: selective lexicon override, v4+v5 ensemble, gate sweep |
| `eval_normalisation_calibration.py` | Normalisation arms × downstream accuracy, calibration/abstention, size/latency (no training) |

Historical docs (`../EVAL.md`, `../docs/`) still refer to these by
their old root filenames; read `train_v5.py` there as
`experiments/train_v5.py`.
