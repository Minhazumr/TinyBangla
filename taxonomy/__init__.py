"""Canonical category taxonomy package.

Re-exports the public API of taxonomy.taxonomy so both
``from taxonomy import Taxonomy`` (installed package / repo root) and
``from taxonomy.taxonomy import Taxonomy`` work. Running the tests from
inside this directory (``python3 -m unittest discover -s taxonomy``)
imports taxonomy.py directly and does not go through here.
"""
from .taxonomy import (
    BLOCK_THRESHOLD,
    DEFAULT_PATH,
    GENERIC_TOKENS,
    WARN_THRESHOLD,
    BlockedNearDuplicate,
    Candidate,
    ConfirmationRequired,
    Proposal,
    Taxonomy,
    TaxonomyError,
    UnknownCategory,
    edit_ratio,
    levenshtein,
    ngram_cosine,
    normalize,
)

__all__ = [
    "BLOCK_THRESHOLD",
    "DEFAULT_PATH",
    "GENERIC_TOKENS",
    "WARN_THRESHOLD",
    "BlockedNearDuplicate",
    "Candidate",
    "ConfirmationRequired",
    "Proposal",
    "Taxonomy",
    "TaxonomyError",
    "UnknownCategory",
    "edit_ratio",
    "levenshtein",
    "ngram_cosine",
    "normalize",
]
