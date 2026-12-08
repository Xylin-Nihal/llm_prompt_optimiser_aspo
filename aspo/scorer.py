"""Module 3 - pilot removal scorer.

Gives every removable unit of a prompt (``Segment.removal_units()``: a word, or a
whole soft span) an importance score. The M5 loop removes the lowest-scored units
first. M3 is the non-learned pilot that proves the loop works and serves as a
baseline for the learned policy (M4).

Removal state
-------------
A unit is addressed by ``UnitRef = (segment id, index into seg.removal_units())``
on the *original* segmented prompt. The loop's state is just the set of removed
refs; ``apply_removals`` turns it into the ``{segment id: new text}`` replacements
that ``to_text()``, ``to_messages()`` and the validator take. So the text is always
rebuilt from the original, and hard spans are never touched.

Scorers (higher score = more important = removed later)
-------------------------------------------------------
* ``IDFScorer``   - formula (1a), no models: in-prompt inverse sentence frequency,
                    damped for function words.
* ``DriftScorer`` - formula (1): leave-one-out embedding drift plus relevance to
                    the query, at sentence level (default) or word level.
* ``RandomScorer``- the random-removal baseline (a fixed random order per seed).

``make_scorer(name)`` builds one by name. The default is ``"idf"`` (decided
2026-11-30): fast and model-free, so the loop and the proxy use it unless a caller
picks another. The others stay for the pilot comparison, baselines and ablations.
"""

from __future__ import annotations

import math
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import TYPE_CHECKING, Iterable, Protocol

from .lexicon import FUNCTION_WORDS
from .types import RemovalUnit, SegmentedPrompt, SegmentRole

if TYPE_CHECKING:
    from .validator import Validator

R = SegmentRole
UnitRef = tuple[int, int]          # (segment id, index into seg.removal_units())
#: Segments whose text is "the query" (what the user asks for).
QUERY_ROLES = frozenset({R.QUESTION, R.INSTRUCTION})

__all__ = [
    "UnitRef", "ScoredUnit", "Scorer", "IDFScorer", "DriftScorer", "RandomScorer",
    "removal_units", "apply_removals", "rank", "make_scorer", "DEFAULT_SCORER", "SCORERS",
    "QUERY_ROLES", "query_words", "related_facts",
]

_SENT_BREAK = re.compile(r"(?<=[.!?])\s+|\n+")
_EDGE_PUNCT = re.compile(r"^\W+|\W+$")


# =========================================================================== removal state
@dataclass(frozen=True)
class ScoredUnit:
    ref: UnitRef
    unit: RemovalUnit
    role: SegmentRole
    score: float


def removal_units(sp: SegmentedPrompt) -> dict[UnitRef, RemovalUnit]:
    """Every removable unit of the prompt, keyed by ref, in prompt order."""
    return {(seg.id, i): u for seg in sp.segments for i, u in enumerate(seg.removal_units())}


def apply_removals(sp: SegmentedPrompt, removed: Iterable[UnitRef],
                   units: dict[UnitRef, RemovalUnit] | None = None) -> dict[int, str]:
    """Replacements ``{segment id: text without the removed units}``.

    Only segments that lose at least one unit appear. Unknown refs raise ValueError."""
    units = removal_units(sp) if units is None else units
    by_seg: dict[int, list[RemovalUnit]] = defaultdict(list)
    for ref in removed:
        if ref not in units:
            raise ValueError(f"unknown removal unit {ref}")
        by_seg[ref[0]].append(units[ref])
    segs = {s.id: s for s in sp.segments}
    return {sid: segs[sid].text_without(us) for sid, us in by_seg.items()}


class Scorer(Protocol):
    name: str

    def score(self, sp: SegmentedPrompt,
              removed: frozenset[UnitRef] = frozenset()) -> dict[UnitRef, float]:
        """Scores for every unit not yet removed (higher = keep longer)."""
        ...


def rank(scorer: Scorer, sp: SegmentedPrompt,
         removed: Iterable[UnitRef] = ()) -> list[ScoredUnit]:
    """The remaining units, lowest score first (ties: earlier in the prompt first)."""
    removed = frozenset(removed)
    units = removal_units(sp)
    scores = scorer.score(sp, removed)
    order = {ref: i for i, ref in enumerate(units)}
    roles = {s.id: s.role for s in sp.segments}
    return sorted((ScoredUnit(ref, units[ref], roles[ref[0]], s) for ref, s in scores.items()),
                  key=lambda x: (x.score, order[x.ref]))


# =========================================================================== helpers
def _norm(word: str) -> str:
    return _EDGE_PUNCT.sub("", word.lower())


def _content(word: str) -> bool:
    w = _norm(word)
    return len(w) > 1 and w not in FUNCTION_WORDS and not w.isdigit()


def _stem(word: str) -> str:
    return _norm(word)[:5]


def query_words(sp: SegmentedPrompt, roles: frozenset[SegmentRole] = QUERY_ROLES) -> set[str]:
    """Stemmed content words of the query segments (original text)."""
    return {_stem(w) for s in sp.segments if s.role in roles
            for w in s.text.split() if _content(w)}


def related_facts(sp: SegmentedPrompt, roles: frozenset[SegmentRole] = QUERY_ROLES
                  ) -> dict[int, list[tuple[int, int]]]:
    """Facts the answer probably needs (decided 2026-12-08): every soft span (number,
    date, entity, URL … in a document) that sits in a sentence sharing at least one
    content word with the query. Returns {segment id: [(start, end), …]} in segment
    offsets. Lexical, like the IDF query terms: "YoY" does not match "year over year"."""
    q = query_words(sp, roles)
    out: dict[int, list[tuple[int, int]]] = {}
    if not q:
        return out
    for seg in sp.segments:
        soft = seg.soft_spans
        if not soft:
            continue
        for a, b in _sentences(seg.text):
            if {_stem(w) for w in seg.text[a:b].split() if _content(w)} & q:
                out.setdefault(seg.id, []).extend(
                    (p.start, p.end) for p in soft if a <= p.start < b)
    return out


def _sentences(text: str) -> list[tuple[int, int]]:
    """(start, end) of each sentence: breaks after . ! ? + whitespace, and at newlines."""
    bounds, cursor = [], 0
    for m in _SENT_BREAK.finditer(text):
        if m.start() > cursor:
            bounds.append((cursor, m.start()))
        cursor = m.end()
    if cursor < len(text):
        bounds.append((cursor, len(text)))
    return bounds


def _current_texts(sp: SegmentedPrompt, removed: frozenset[UnitRef],
                   units: dict[UnitRef, RemovalUnit]) -> list[str]:
    rep = apply_removals(sp, removed, units)
    return [rep.get(s.id, s.text) for s in sp.segments]


def _cos(a, b) -> float:
    if a is None or b is None:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na, nb = math.sqrt(sum(x * x for x in a)), math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


# =========================================================================== IDF scorer
class IDFScorer:
    """Formula (1a), query-aware (revised 2026-12-02):

        I_idf(u) = mean_{w ∈ u} [ idf(w)·φ(w)·(1 + β·q(w)) ] · (1 + γ·ρ(s(u)))

    * idf(w) = ln((1 + N) / (1 + df(w))) + 1 over the N sentences of the *current*
      prompt: words repeated across many sentences score low.
    * φ(w) = ``function_weight`` (0.3) for function words, else 1. Punctuation-only
      tokens ("###", "-") are not damped.
    * q(w) = 1 if w is a content word of the query (the original QUESTION and
      INSTRUCTION text), else 0; β = ``query_weight`` (1.0). Without it, in-prompt IDF
      removes exactly the words the question shares with the context, because those
      words repeat (found in the M5 loop, 2026-12-02).
    * ρ(s) = share of the query's content words that occur in the sentence s holding
      u; γ = ``sentence_weight`` (1.0). Keeps the facts next to query words (such as
      "$24.97 billion" in the "Services revenue …" sentence).
    * Soft-span units (numbers, names, dates in documents) are multiplied by
      1 + σ, σ = ``soft_weight`` (1.0), so facts go after ordinary words.
    * Words match on a crude stem (first 5 letters), so "service" ~ "services".
    β = γ = σ = 0 gives the plain formula (1a). Defaults chosen with
    eval/loop_probe.py (2026-12-03): facts kept 67% → 87.5%, prompts keeping every
    needed fact 38% → 75%, at the same or better compression. No models."""

    name = "idf"

    def __init__(self, function_weight: float = 0.3, query_weight: float = 1.0,
                 sentence_weight: float = 1.0, soft_weight: float = 1.0,
                 query_roles: frozenset[SegmentRole] = QUERY_ROLES):
        self.function_weight = function_weight
        self.query_weight = query_weight
        self.sentence_weight = sentence_weight
        self.soft_weight = soft_weight
        self.query_roles = query_roles

    def idf(self, texts: list[str]) -> tuple[dict[str, float], float]:
        """idf per normalised word over the sentences of ``texts``, and the idf of an
        unseen word."""
        df: Counter[str] = Counter()
        n = 0
        for t in texts:
            for a, b in _sentences(t):
                n += 1
                df.update({_norm(w) for w in t[a:b].split()})
        unseen = math.log((1 + n) / 1) + 1
        return {w: math.log((1 + n) / (1 + c)) + 1 for w, c in df.items()}, unseen

    def word_weight(self, word: str, idf: dict[str, float], unseen: float) -> float:
        w = _norm(word)
        phi = self.function_weight if w in FUNCTION_WORDS else 1.0
        return idf.get(w, unseen) * phi

    def query_words(self, sp: SegmentedPrompt) -> set[str]:
        """Stemmed content words of the query segments (original text)."""
        return query_words(sp, self.query_roles)

    def score(self, sp: SegmentedPrompt,
              removed: frozenset[UnitRef] = frozenset()) -> dict[UnitRef, float]:
        units = removal_units(sp)
        idf, unseen = self.idf(_current_texts(sp, removed, units))
        beta, gamma = self.query_weight, self.sentence_weight
        q = self.query_words(sp) if (beta or gamma) else set()
        rho: dict[tuple[int, int], float] = {}         # (segment id, sentence start) -> ρ
        bounds: dict[int, list[tuple[int, int]]] = {}
        if q and gamma:
            for seg in sp.segments:
                bounds[seg.id] = _sentences(seg.text)
                for a, b in bounds[seg.id]:
                    found = {_stem(w) for w in seg.text[a:b].split() if _content(w)} & q
                    rho[(seg.id, a)] = len(found) / len(q)
        out = {}
        for ref, u in units.items():
            if ref in removed:
                continue
            ws = u.text.split()
            base = sum(self.word_weight(w, idf, unseen)
                       * (1 + beta * (bool(q) and _content(w) and _stem(w) in q))
                       for w in ws) / len(ws)
            if bounds:
                a = next((a for a, b in bounds[ref[0]] if a <= u.start < b), None)
                base *= 1 + gamma * rho.get((ref[0], a), 0.0)
            if u.is_soft_span:                       # a fact (number, name, date …): later
                base *= 1 + self.soft_weight
            out[ref] = base
        return out


# =========================================================================== drift scorer
class DriftScorer:
    """Formula (1): I(u) = α·d̂(u) + (1 − α)·r̂(u), with

    d(u) = 1 − cos(e(P), e(P∖u))   leave-one-out drift of the current prompt P
    r(u) = max(0, cos(e(u), e(q))) relevance to the query q
    x̂    = x / max_u x            each term scaled to [0, 1] over the candidates

    e(·) is the validator's chunked-mean MiniLM embedding (same model and cache, so
    S and the scorer agree). q is the original text of the QUESTION and INSTRUCTION
    segments (the whole prompt if there are none).

    ``granularity="sentence"`` (default, plan §5 M3): u is a sentence, i.e. all of its
    remaining removable units, and each unit w in it scores I(s)·Î_idf(w) (formula
    (1b)), with Î_idf the IDF score scaled to [0, 1], so words are ordered inside the
    sentence. Cost: one embedding pass per sentence. ``granularity="word"``: u is one
    removal unit, exact formula (1), one pass per unit (slow on long prompts)."""

    name = "drift"

    def __init__(self, validator: "Validator | None" = None, alpha: float = 0.5,
                 granularity: str = "sentence", idf: IDFScorer | None = None,
                 query_roles: frozenset[SegmentRole] = frozenset({R.QUESTION, R.INSTRUCTION})):
        if granularity not in ("sentence", "word"):
            raise ValueError("granularity must be 'sentence' or 'word'")
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha must be in [0, 1]")
        if validator is None:
            from .validator import Validator
            validator = Validator()
        self.validator = validator
        self.alpha = alpha
        self.granularity = granularity
        self.idf = idf or IDFScorer(query_weight=0.0, sentence_weight=0.0)   # (1b) uses plain (1a)
        self.query_roles = query_roles
        self.name = f"drift-{granularity}"

    def _groups(self, sp: SegmentedPrompt, remaining: dict[UnitRef, RemovalUnit]
                ) -> list[tuple[list[UnitRef], str]]:
        """Candidate units u as (refs removed together, text of u)."""
        if self.granularity == "word":
            return [([ref], u.text) for ref, u in remaining.items()]
        groups = []
        for seg in sp.segments:
            refs = [r for r in remaining if r[0] == seg.id]
            if not refs:
                continue
            for a, b in _sentences(seg.text):
                inside = [r for r in refs if a <= remaining[r].start < b]
                if inside:
                    groups.append((inside, seg.text[a:b]))
        return groups

    def score(self, sp: SegmentedPrompt,
              removed: frozenset[UnitRef] = frozenset()) -> dict[UnitRef, float]:
        units = removal_units(sp)
        remaining = {r: u for r, u in units.items() if r not in removed}
        if not remaining:
            return {}
        current = _current_texts(sp, removed, units)
        index = {s.id: i for i, s in enumerate(sp.segments)}
        groups = self._groups(sp, remaining)

        candidates = []
        for refs, _ in groups:
            texts = list(current)
            seg_id = refs[0][0]
            gone = [r for r in removed if r[0] == seg_id] + refs
            texts[index[seg_id]] = apply_removals(sp, gone, units)[seg_id]
            candidates.append(texts)
        query = " ".join(s.text for s in sp.segments if s.role in self.query_roles).strip()
        query_texts = [query] if query else [s.text for s in sp.segments]

        # one batched embedding pass: P, every P∖u, q, every u
        vecs = self.validator.vectors([current] + candidates + [query_texts]
                                      + [[text] for _, text in groups])
        n = len(groups)
        base, cand, qv, uv = vecs[0], vecs[1:1 + n], vecs[1 + n], vecs[2 + n:]
        drift = [max(0.0, 1.0 - _cos(base, c)) for c in cand]
        rel = [max(0.0, _cos(u, qv)) for u in uv]
        dmax, rmax = max(drift) or 1.0, max(rel) or 1.0
        imp = [self.alpha * d / dmax + (1 - self.alpha) * r / rmax for d, r in zip(drift, rel)]

        if self.granularity == "word":
            return {refs[0]: i for (refs, _), i in zip(groups, imp)}
        idf = self.idf.score(sp, removed)
        imax = max(idf.values()) or 1.0
        return {r: i * idf[r] / imax for (refs, _), i in zip(groups, imp) for r in refs}


# =========================================================================== random baseline
class RandomScorer:
    """Random-removal baseline: a fixed random score per unit for a given seed, so
    the removal order is one random permutation that does not change between steps."""

    name = "random"

    def __init__(self, seed: int = 0):
        self.seed = seed

    def score(self, sp: SegmentedPrompt,
              removed: frozenset[UnitRef] = frozenset()) -> dict[UnitRef, float]:
        return {ref: random.Random(f"{self.seed}:{ref[0]}:{ref[1]}").random()
                for ref in removal_units(sp) if ref not in removed}


# =========================================================================== by name
DEFAULT_SCORER = "idf"
SCORERS = ("idf", "drift", "drift-word", "random")


def make_scorer(name: str | None = None, *, validator: "Validator | None" = None,
                seed: int = 0, **kwargs) -> Scorer:
    """Build a scorer by name; ``None`` gives the default (``DEFAULT_SCORER``).

    ``validator`` is shared with the drift scorers (same model and embedding cache);
    ``seed`` is for ``random``; other keyword arguments go to the scorer itself."""
    name = DEFAULT_SCORER if name is None else name
    if name == "idf":
        return IDFScorer(**kwargs)
    if name in ("drift", "drift-sentence"):
        return DriftScorer(validator, granularity="sentence", **kwargs)
    if name == "drift-word":
        return DriftScorer(validator, granularity="word", **kwargs)
    if name == "random":
        return RandomScorer(seed)
    raise ValueError(f"unknown scorer {name!r}; choose from {', '.join(SCORERS)}")
