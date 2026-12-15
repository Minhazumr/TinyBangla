#!/usr/bin/env python3
"""Compatibility shim: the implementation moved to experiments/train_v3.py.

Kept because kotlin/tools/parity_test.py does a bare `import train_v3`
with the repo root on sys.path. Delete this file once that script
imports experiments.train_v3 instead. Do not add code here.
"""
import sys as _sys

from experiments import train_v3 as _impl

_sys.modules[__name__] = _impl

if __name__ == "__main__":
    import runpy as _runpy

    _runpy.run_module("experiments.train_v3", run_name="__main__")
