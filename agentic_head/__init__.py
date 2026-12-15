"""Agentic intent head prototype: reminder/task/commitment/order/query
+ abstain (ood class or below-threshold). Hashed n-gram logistic
regression, int8 weights. Prototype only -- not shipped, not in the
size manifest, does not touch transaction weights/labels.
Contract + measured numbers: docs/AGENTIC-HEAD.md.
"""
from .data import LABELS
from .model import AgenticHead

__all__ = ["AgenticHead", "LABELS"]
__version__ = "0.1.0-prototype"
