#!/usr/bin/env python3
"""Compatibility shim -- the real script is experiments/train_v3.py.

Kept only because kotlin/tools/parity_test.py still does a bare
``import train_v3`` (that file is owned by the Kotlin-parity work).
This shim aliases itself to experiments.train_v3 in sys.modules, so
bare and package imports are the *same* module object (important:
train_v3 monkey-patches experiments.train.features at import).
Delete this file once parity_test.py imports experiments.train_v3.

Run the trainer with:  python3 -m experiments.train_v3
"""
import sys

if __name__ == "__main__":
    import runpy
    runpy.run_module("experiments.train_v3", run_name="__main__")
else:
    from experiments import train_v3 as _impl
    sys.modules[__name__] = _impl
