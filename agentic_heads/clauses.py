"""Compound clause splitter for multi-clause agentic utterances.

Splits "agamikal Arif ke taka dibo ar ma ke phone korte mone koriye
dio" into its two clauses so each gets its own head, slots and
directionality. Deterministic rules only; when a conjunction joins
noun phrases rather than clauses ("chal ar dal kinbo") it does NOT
split -- a wrong split invents an action that was never stated.

Split triggers, in order:
1. Sentence punctuation: . ; । ! ? and newlines (always a boundary).
2. Sequence/addition conjunctions: ar, ebong, and, tarpor, erpor,
   then, afterwards, আর, এবং, তারপর, এরপর -- only when both sides
   look clausal (see _clausal).
3. Contrast/alternative: kintu, but, othoba, or, কিন্তু, অথবা --
   same clausal requirement; the relation is kept on the clause so
   the app knows the second clause qualifies/alternates the first.

Each clause: {text, span, connector, relation} where connector is
the surface word that introduced it (None for the first) and
relation is start|sequence|addition|contrast|alternative|sentence.
Spans index into the original text.
"""
import re

from shared_heads.intent import normalise

_CONNECTORS = {
    "ar": "addition", "ebong": "addition", "and": "addition",
    "আর": "addition", "এবং": "addition",
    "tarpor": "sequence", "erpor": "sequence", "then": "sequence",
    "afterwards": "sequence", "তারপর": "sequence", "এরপর": "sequence",
    "kintu": "contrast", "but": "contrast", "কিন্তু": "contrast",
    "othoba": "alternative", "or": "alternative", "অথবা": "alternative",
    "na hole": "alternative", "nahole": "alternative",
}
# Verb-ish endings/cues that make a fragment look like a clause rather
# than a noun phrase. Deliberately broad: the cost of not splitting a
# real clause (one blended head) is lower than inventing one.
_VERBISH = re.compile(
    r"(bo|be|ben|chi|cho|che|lam|len|te hobe|koro|dao|pathao|ano|"
    r"dio|din|korun|lagbe|chai|hobe|ache|na|nai|nei|নাই|করব|দিব|পাঠাব|আসব|যাব|"
    r"করো|দাও|পাঠাও|দিও|লাগবে|চাই|হবে|আছে|করতে|দিতে|যেতে)$")
_EN_VERBS = frozenset("will must need call send buy pay remind bring "
                      "finish submit check book order deliver".split())
_CLAUSE_CUES = ("mone koriye", "remind", "order", "korte hobe",
                "pathate hobe", "jete hobe", "kotha dilam", "promise",
                "koto", "kobe", "jante chai", "মনে করিয়ে", "অর্ডার",
                "করতে হবে", "কথা দিলাম", "জানতে চাই")
_TOKEN = re.compile(r"[^\s,.;।!?]+")


def _tokens(text):
    return _TOKEN.findall(text)


def _clausal(fragment):
    """True when a fragment plausibly carries its own action/question."""
    low = normalise(fragment)
    toks = _tokens(low)
    if len(toks) < 2:
        return False
    if any(cue in low for cue in _CLAUSE_CUES):
        return True
    if any(t in _EN_VERBS for t in toks):
        return True
    if "?" in fragment:
        return True
    return any(_VERBISH.search(t) for t in toks)


def _sentence_parts(text):
    """Split on sentence punctuation, keeping spans and terminators."""
    parts, start = [], 0
    for m in re.finditer(r"[.;।!?\n]+", text):
        # Keep the terminator on the segment: "?" is query evidence
        # the head must still see after splitting.
        seg = text[start:m.end()]
        if seg.strip(" .;।!?\n"):
            parts.append((seg, start, m.group(0)))
        start = m.end()
    seg = text[start:]
    if seg.strip():
        parts.append((seg, start, ""))
    return parts


def _split_conjunctions(seg, base):
    """Split one sentence segment on clausal conjunctions."""
    low = normalise(seg)
    # Candidate connector positions (whole word, not at the edges).
    cands = []
    for conn, relation in _CONNECTORS.items():
        for m in re.finditer(r"(?<!\w)" + re.escape(conn) + r"(?!\w)", low):
            if m.start() > 0:
                cands.append((m.start(), m.end(), conn, relation))
    for m in re.finditer(r",", seg):
        if m.start() > 0:
            cands.append((m.start(), m.end(), ",", "sequence"))
    cands.sort()
    clauses, pos, pending = [], 0, (None, "start")
    for cstart, cend, conn, relation in cands:
        if cstart < pos:
            continue
        left, right = seg[pos:cstart], seg[cend:]
        # Right side up to the next candidate is what must be clausal;
        # approximating with the whole remainder is safe because a
        # later split re-checks its own left fragment.
        if not (_clausal(left) and _clausal(right)):
            continue
        clauses.append((left, base + pos, pending))
        pos, pending = cend, (conn, relation)
    clauses.append((seg[pos:], base + pos, pending))
    return clauses


def split_clauses(text):
    """Return [{text, span, connector, relation}] in order.

    A single-clause utterance returns one entry with relation
    "start". Empty/whitespace input returns [].
    """
    text = text or ""
    out = []
    for seg, base, _term in _sentence_parts(text):
        for frag, fbase, (conn, relation) in _split_conjunctions(seg, base):
            stripped = frag.strip(" \t,")
            if not stripped:
                continue
            lead = len(frag) - len(frag.lstrip(" \t,"))
            start = fbase + lead
            out.append({
                "text": stripped,
                "span": [start, start + len(stripped)],
                "connector": conn,
                "relation": relation if out else "start",
            })
    return out
