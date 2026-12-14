"""Canonical category taxonomy for the tiny transaction model.

Owner rule: the model must not create a new category without checking similar
existing categories. ``soft drink`` / ``drink`` / ``beverage`` (and
কোমল পানীয় / পানীয়) are ONE canonical category: ``cat.beverage``.

Contract
--------
* The model/resolver emits a canonical ID only (``cat.<slug>``), never a
  free-text label. ``Taxonomy.model_output(label, mode)`` enforces this and
  raises ``UnknownCategory`` instead of inventing an ID.
* A new category is only ever a *proposal*. ``propose()`` runs the similarity
  check (exact alias -> normalized edit distance -> character n-gram cosine)
  and never creates anything. Creation/merging happens in ``confirm()`` and
  requires ``user_confirmed=True``.
* Near-duplicates (score >= BLOCK_THRESHOLD) cannot be created as distinct
  categories unless the user both confirms and explicitly overrides with
  ``distinct_override=True`` after seeing the merge candidate. The normal
  path is merge: the proposed label becomes an alias of the existing ID.
* Merged category IDs are tombstoned (``status="merged"``, ``merged_into``),
  never deleted or reused; their aliases keep resolving to the target.

Stdlib only, so the same logic ports to Kotlin unchanged.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

BLOCK_THRESHOLD = 0.82   # >= : near-duplicate, creation blocked / merge first
WARN_THRESHOLD = 0.62    # >= : shown to the user as a candidate
GENERIC_TOKENS = {       # stripped before similarity ("medicine expense")
    "expense", "cost", "khoroch", "খরচ", "spending", "charge", "charges",
    "fee", "fees", "payment", "payments", "item", "items", "goods",
    "product", "products", "service", "services", "shop", "store",
    "related", "category", "kina", "kena", "কেনা",
}
DEFAULT_PATH = Path(__file__).with_name("taxonomy.json")


class TaxonomyError(Exception):
    pass


class UnknownCategory(TaxonomyError):
    """Label has no canonical ID; caller must propose(), not invent one."""


class ConfirmationRequired(TaxonomyError):
    """Creation/merge attempted without explicit user confirmation."""


class BlockedNearDuplicate(TaxonomyError):
    """Near-duplicate creation attempted without merge or explicit override."""


def normalize(text: str) -> str:
    """NFKC + casefold; punctuation/underscore/hyphen -> space; drop ZWJ/ZWNJ."""
    text = unicodedata.normalize("NFKC", str(text)).casefold()
    text = text.replace("\u200c", "").replace("\u200d", "")
    # Keep letters/marks/numbers: \w would strip Bangla vowel signs
    # (বিল "bill" and বালু "sand" would collide). Punctuation -> space.
    text = "".join(c if unicodedata.category(c)[0] in "LMN" else " "
                   for c in text)
    return re.sub(r"\s+", " ", text).strip()


def _strip_generic(norm: str) -> str:
    toks = [t for t in norm.split() if t not in GENERIC_TOKENS]
    return " ".join(toks) if toks else norm


def levenshtein(a: str, b: str) -> int:
    """Damerau (optimal string alignment): adjacent transposition costs 1,
    so 'transprot' is 1 edit from 'transport', not 2."""
    if a == b:
        return 0
    rows = [list(range(len(b) + 1))]
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            best = min(rows[-1][j] + 1, cur[j - 1] + 1,
                       rows[-1][j - 1] + (ca != cb))
            if i > 1 and j > 1 and ca == b[j - 2] and a[i - 2] == cb:
                best = min(best, rows[-2][j - 2] + 1)
            cur.append(best)
        rows.append(cur)
    return rows[-1][-1]


def edit_ratio(a: str, b: str) -> float:
    """Normalized edit similarity in [0, 1]."""
    if not a and not b:
        return 1.0
    return 1.0 - levenshtein(a, b) / max(len(a), len(b))


def _ngrams(text: str) -> Counter:
    padded = f"  {text} "
    grams = Counter()
    for n in (2, 3):
        for i in range(len(padded) - n + 1):
            grams[padded[i:i + n]] += 1
    return grams


def ngram_cosine(a: str, b: str) -> float:
    """Character 2-3 gram TF cosine in [0, 1] (same family as model features)."""
    va, vb = _ngrams(a), _ngrams(b)
    dot = sum(va[g] * vb[g] for g in va.keys() & vb.keys())
    denom = math.sqrt(sum(v * v for v in va.values())
                      * sum(v * v for v in vb.values()))
    return dot / denom if denom else 0.0


@dataclass
class Candidate:
    canonical_id: str
    matched_alias: str
    score: float
    edit_ratio: float
    ngram_cosine: float
    method: str  # exact_alias | edit_distance | ngram_cosine | token_containment


@dataclass
class Proposal:
    proposal_id: str
    label: str
    mode: str | None
    status: str  # existing | needs_merge_decision | awaiting_confirmation
    #              | created | merged | rejected
    candidates: list[Candidate] = field(default_factory=list)
    canonical_id: str | None = None  # set for existing/created/merged


class Taxonomy:
    def __init__(self, data: dict):
        self.data = data
        self.categories = {c["id"]: c for c in data["categories"]}
        self._rebuild_index()
        problems = self.validate()
        if problems:
            raise TaxonomyError("invalid taxonomy: " + "; ".join(problems))

    @classmethod
    def load(cls, path: str | Path = DEFAULT_PATH) -> "Taxonomy":
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    def save(self, path: str | Path = DEFAULT_PATH) -> None:
        Path(path).write_text(
            json.dumps(self.data, ensure_ascii=False, indent=1) + "\n",
            encoding="utf-8")

    # -- index / validation -------------------------------------------------
    def _target(self, cat_id: str) -> str:
        seen = set()
        while self.categories[cat_id].get("status") == "merged":
            if cat_id in seen:
                raise TaxonomyError(f"merge cycle at {cat_id}")
            seen.add(cat_id)
            cat_id = self.categories[cat_id]["merged_into"]
        return cat_id

    def _rebuild_index(self) -> None:
        self._alias_index: dict[str, str] = {}
        self._legacy_index: dict[tuple[str, str], str] = {}
        for cat in self.data["categories"]:
            target = self._target(cat["id"])
            names = [cat["id"].removeprefix("cat."), cat.get("name", "")]
            for alias in names + list(cat.get("aliases", [])):
                self._alias_index.setdefault(normalize(alias), target)
            for mode, legacy in cat.get("legacy_labels", {}).items():
                self._legacy_index[(mode, normalize(legacy))] = target

    def validate(self) -> list[str]:
        problems, seen_alias = [], {}
        if len(self.categories) != len(self.data["categories"]):
            problems.append("duplicate category id")
        for cat in self.data["categories"]:
            if not re.fullmatch(r"cat\.[a-z][a-z0-9_]*", cat["id"]):
                problems.append(f"bad id {cat['id']}")
            if cat.get("status") == "merged" and \
                    cat.get("merged_into") not in self.categories:
                problems.append(f"{cat['id']} merged_into missing")
            for alias in cat.get("aliases", []):
                key = normalize(alias)
                owner = seen_alias.setdefault(key, cat["id"])
                if owner != cat["id"]:
                    problems.append(
                        f"alias {alias!r} claimed by {owner} and {cat['id']}")
        return problems

    # -- resolution: canonical ID only --------------------------------------
    def resolve(self, label: str, mode: str | None = None) -> str | None:
        """Exact canonical ID / legacy label / alias -> canonical ID or None."""
        raw = str(label).strip()
        if raw in self.categories:
            return self._target(raw)
        norm = normalize(raw)
        if f"cat.{norm.replace(' ', '_')}" in self.categories:
            return self._target(f"cat.{norm.replace(' ', '_')}")
        if mode and (mode, norm) in self._legacy_index:
            return self._legacy_index[(mode, norm)]
        if norm in self._alias_index:
            return self._alias_index[norm]
        stripped = _strip_generic(norm)
        return self._alias_index.get(stripped) if stripped != norm else None

    def model_output(self, label: str, mode: str | None = None) -> str:
        """The only thing a model may emit: a canonical ID. Never invents."""
        resolved = self.resolve(label, mode)
        if resolved is None:
            raise UnknownCategory(
                f"{label!r} has no canonical ID; run propose() and ask "
                "the user instead of creating a category")
        return resolved

    def legacy_label(self, canonical_id: str, mode: str) -> str | None:
        """Current head label for interim use until heads emit canonical IDs.
        Lossy by design (e.g. cat.beverage -> personal 'dining')."""
        cat = self.categories[self._target(canonical_id)]
        return cat.get("legacy_labels", {}).get(mode)

    # -- similarity check -----------------------------------------------------
    def similar(self, label: str, mode: str | None = None,
                limit: int = 5) -> list[Candidate]:
        norm = _strip_generic(normalize(label))
        best: dict[str, Candidate] = {}
        for cat in self.data["categories"]:
            if cat.get("status") == "merged":
                continue
            if mode and mode not in cat.get("applies_to", []):
                continue
            for alias in [cat["id"].removeprefix("cat.")] + \
                    list(cat.get("aliases", [])):
                other = normalize(alias)
                er, cos = edit_ratio(norm, other), ngram_cosine(norm, other)
                score, method = (er, "edit_distance") if er >= cos \
                    else (cos, "ngram_cosine")
                toks, otoks = set(norm.split()), set(other.split())
                if toks and otoks and (toks <= otoks or otoks <= toks) \
                        and norm != other:
                    if 0.88 > score:
                        score, method = 0.88, "token_containment"
                if score >= WARN_THRESHOLD and (
                        cat["id"] not in best or score > best[cat["id"]].score):
                    best[cat["id"]] = Candidate(
                        cat["id"], alias, round(score, 4),
                        round(er, 4), round(cos, 4), method)
        return sorted(best.values(), key=lambda c: -c.score)[:limit]

    # -- proposal workflow ----------------------------------------------------
    def propose(self, label: str, mode: str | None = None) -> Proposal:
        """Similarity-check a would-be new category. Creates nothing."""
        pid = "prop." + hashlib.sha1(
            f"{mode}:{normalize(label)}".encode()).hexdigest()[:12]
        existing = self.resolve(label, mode)
        if existing is not None:
            return Proposal(pid, label, mode, "existing",
                            [Candidate(existing, label, 1.0, 1.0, 1.0,
                                       "exact_alias")], existing)
        candidates = self.similar(label, mode)
        status = ("needs_merge_decision"
                  if candidates and candidates[0].score >= BLOCK_THRESHOLD
                  else "awaiting_confirmation")
        return Proposal(pid, label, mode, status, candidates)

    def confirm(self, proposal: Proposal, *, user_confirmed: bool,
                decision: str = "create", merge_into: str | None = None,
                distinct_override: bool = False) -> Proposal:
        """User-confirmation gate. The only path that creates/merges."""
        if proposal.status in ("created", "merged", "rejected"):
            raise TaxonomyError(f"proposal already {proposal.status}")
        if proposal.status == "existing":
            raise BlockedNearDuplicate(
                f"{proposal.label!r} already is {proposal.canonical_id}; "
                "use that canonical ID, do not create a duplicate")
        if not user_confirmed:
            raise ConfirmationRequired(
                "new/merged category requires explicit user confirmation; "
                f"proposal {proposal.proposal_id} stays {proposal.status}")
        if decision == "reject":
            proposal.status = "rejected"
            return proposal
        if decision == "merge":
            target = merge_into or (proposal.candidates[0].canonical_id
                                    if proposal.candidates else None)
            if target not in self.categories:
                raise TaxonomyError("merge target must be an existing ID")
            target = self._target(target)
            aliases = self.categories[target].setdefault("aliases", [])
            if normalize(proposal.label) not in {normalize(a)
                                                 for a in aliases}:
                aliases.append(proposal.label)
            self._rebuild_index()
            proposal.status, proposal.canonical_id = "merged", target
            return proposal
        if decision != "create":
            raise TaxonomyError(f"unknown decision {decision!r}")
        if proposal.status == "needs_merge_decision" and not distinct_override:
            top = proposal.candidates[0]
            raise BlockedNearDuplicate(
                f"{proposal.label!r} is a near-duplicate of "
                f"{top.canonical_id} (alias {top.matched_alias!r}, "
                f"score {top.score}); merge into it, or re-confirm with "
                "distinct_override=True after showing the user the candidate")
        slug = re.sub(r"[^a-z0-9]+", "_", normalize(proposal.label)).strip("_")
        if not slug or not slug[0].isalpha():
            raise TaxonomyError(
                "canonical slug needs an ASCII name; ask the user for one "
                f"(label {proposal.label!r} cannot form cat.<slug>)")
        new_id = f"cat.{slug}"
        if new_id in self.categories:
            raise BlockedNearDuplicate(f"{new_id} already exists")
        self.data["categories"].append({
            "id": new_id, "name": proposal.label,
            "applies_to": [proposal.mode] if proposal.mode
            else ["personal", "store"],
            "status": "active", "legacy_labels": {},
            "aliases": [proposal.label]})
        self.categories[new_id] = self.data["categories"][-1]
        self._rebuild_index()
        proposal.status, proposal.canonical_id = "created", new_id
        return proposal

    def merge_categories(self, source_id: str, target_id: str, *,
                         user_confirmed: bool) -> str:
        """Merge a duplicate category into the canonical one (tombstone kept)."""
        if not user_confirmed:
            raise ConfirmationRequired("merge requires user confirmation")
        if source_id not in self.categories or \
                target_id not in self.categories or source_id == target_id:
            raise TaxonomyError("merge needs two distinct existing IDs")
        target_id = self._target(target_id)
        source, target = self.categories[source_id], self.categories[target_id]
        known = {normalize(a) for a in target.get("aliases", [])}
        for alias in source.get("aliases", []):
            if normalize(alias) not in known:
                target.setdefault("aliases", []).append(alias)
        source["status"], source["merged_into"] = "merged", target_id
        source["aliases"] = []
        self._rebuild_index()
        return target_id
