import math
import zlib

import pytest

from aspo import SegmentRole as R, segment
from aspo.scorer import (DriftScorer, IDFScorer, RandomScorer, apply_removals, rank,
                         removal_units)
from aspo.segmenter import SegmenterConfig
from aspo.types import RemovalUnit, Segment
from aspo.validator import Validator, ValidatorConfig

NO_SPACY = SegmenterConfig(use_spacy=False)

PROMPT = (
    "You are a helpful analyst. Do not use bullet points.\n\n"
    "Could you please summarize the report below for the board and keep the key figures.\n\n"
    "Context:\n"
    "Apple reported revenue of $94.9 billion on 2024-10-31, up 6% from last year. "
    "Tim Cook said the company did not expect weaker iPhone demand. "
    "Services grew strongly across every region, and wearables were flat compared with the "
    "previous quarter. See https://apple.com/newsroom for the full details.\n\n"
    "Question: What was Apple's revenue in Q4 2024? Answer in under 50 words."
)


class BowEmbedder:
    """Deterministic bag-of-words embedding; one word = one 'word piece'."""

    def __init__(self, max_tokens=256, dim=128):
        self.max_tokens, self.dim, self.calls = max_tokens, dim, []

    def count(self, text):
        return len(text.split())

    def encode(self, texts):
        self.calls.append(list(texts))
        out = []
        for t in texts:
            v = [0.0] * self.dim
            for w in t.lower().split():
                v[zlib.crc32(w.strip(".,:;?!").encode()) % self.dim] += 1.0
            n = math.sqrt(sum(x * x for x in v)) or 1.0
            out.append([x / n for x in v])
        return out


@pytest.fixture(scope="module")
def sp():
    return segment(PROMPT, NO_SPACY)


def fake_validator():
    return Validator(ValidatorConfig(), embedder=BowEmbedder())


def seg_of(text):
    return Segment(id=0, role=R.CONTEXT, text=text, start=0, end=len(text))


def unit(text, word, nth=0):
    i = -1
    for _ in range(nth + 1):
        i = text.index(word, i + 1)
    return RemovalUnit(i, i + len(word), word)


# ---------------------------------------------------------------- Segment.text_without
def test_text_without_nothing_is_identity():
    t = "  Hello   there\n\n  world  "
    assert seg_of(t).text_without([]) == t


@pytest.mark.parametrize("text, words, expected", [
    ("Please summarize the article.", ["Please"], "summarize the article."),
    ("Summarize the article now.", ["now."], "Summarize the article"),
    ("a b c d", ["b", "c"], "a d"),
    ("Context:\nApple reported revenue.", ["Apple"], "Context:\nreported revenue."),
    ("first para end.\n\nNoise starts here.", ["Noise"], "first para end.\n\nstarts here."),
    ("item one\n  - two words", ["two"], "item one\n  - words"),
    ("word gone\n  next line", ["gone"], "word\n  next line"),
    ("x\n  A B y", ["A", "B"], "x\n  y"),
    ("  lead and trail  ", ["and"], "  lead trail  "),
    ("only words", ["only", "words"], ""),
])
def test_text_without_merges_whitespace(text, words, expected):
    assert seg_of(text).text_without([unit(text, w) for w in words]) == expected


def test_text_without_removes_multiword_unit_whole():
    t = "Revenue was $94.9 billion this year."
    u = RemovalUnit(t.index("$"), t.index("billion") + 7, "$94.9 billion")
    assert seg_of(t).text_without([u]) == "Revenue was this year."


# ---------------------------------------------------------------- removal state
def test_units_are_keyed_by_segment_and_index(sp):
    units = removal_units(sp)
    assert units and all(sp.segments[[s.id for s in sp.segments].index(sid)]
                         .removal_units()[i] == u for (sid, i), u in units.items())


def test_apply_removals_changes_only_touched_segments(sp):
    units = removal_units(sp)
    ref = next(iter(units))
    rep = apply_removals(sp, [ref])
    assert set(rep) == {ref[0]}
    assert len(rep[ref[0]]) < len(next(s.text for s in sp.segments if s.id == ref[0]))


def test_apply_removals_unknown_ref_raises(sp):
    with pytest.raises(ValueError):
        apply_removals(sp, [(999, 0)])


def test_removing_every_unit_keeps_every_hard_span(sp):
    v = Validator(ValidatorConfig(check_similarity=False, check_nli=False))
    rep = apply_removals(sp, removal_units(sp))
    r = v.validate(sp, rep, 0)
    assert r.checks["hard"].passed, r.checks["hard"].details
    assert "$94.9" not in sp.to_text(rep)                     # soft span went, as one unit
    assert "Do not use bullet points" in sp.to_text(rep)      # negation is hard


def test_soft_span_is_one_unit(sp):
    texts = [u.text for u in removal_units(sp).values()]
    assert "$94.9 billion" in texts
    assert "$94.9" not in texts and "billion" not in texts


# ---------------------------------------------------------------- rank
def test_rank_is_ascending_and_skips_removed(sp):
    r = rank(IDFScorer(), sp)
    assert [x.score for x in r] == sorted(x.score for x in r)
    assert len(r) == len(removal_units(sp))
    gone = {r[0].ref, r[1].ref}
    r2 = rank(IDFScorer(), sp, gone)
    assert len(r2) == len(r) - 2 and not gone & {x.ref for x in r2}


def test_rank_breaks_ties_by_position(sp):
    class Flat:
        name = "flat"

        def score(self, sp, removed=frozenset()):
            return {ref: 1.0 for ref in removal_units(sp) if ref not in removed}

    assert [x.ref for x in rank(Flat(), sp)] == list(removal_units(sp))


def test_rank_reports_role(sp):
    roles = {x.role for x in rank(IDFScorer(), sp)}
    assert R.CONTEXT in roles


# ---------------------------------------------------------------- IDF scorer
def test_idf_function_words_go_first(sp):
    r = rank(IDFScorer(), sp)
    low = {x.unit.text.lower().strip(".,") for x in r[:10]}
    assert low <= {"the", "you", "for", "and", "a", "of", "on", "in", "are", "with", "was", "from"}
    assert r[-1].unit.text.lower() not in {"the", "and", "a"}


def test_idf_repeated_word_scores_lower_than_unique():
    sp2 = segment("Context:\nCats sleep a lot. Cats eat fish. Cats purr loudly at night.", NO_SPACY)
    s = IDFScorer(soft_weight=0).score(sp2)          # pure (1a): no fact boost
    units = removal_units(sp2)
    by_text = {}
    for ref, u in units.items():
        by_text.setdefault(u.text.strip("."), []).append(s[ref])
    assert max(by_text["Cats"]) < min(by_text["purr"] + by_text["fish"])


def test_idf_function_weight_is_an_ablation_hook(sp):
    damped = IDFScorer(function_weight=0.3).score(sp)
    plain = IDFScorer(function_weight=1.0).score(sp)
    the = next(ref for ref, u in removal_units(sp).items() if u.text == "the")
    assert damped[the] == pytest.approx(0.3 * plain[the])


def test_idf_uses_current_text(sp):
    units = removal_units(sp)
    s0 = IDFScorer().score(sp)
    gone = frozenset(ref for ref, u in units.items() if u.text == "the")
    s1 = IDFScorer().score(sp, gone)
    assert set(s1) == set(s0) - gone


# ---------------------------------------------------------------- drift scorer
def test_drift_sentence_scores_every_remaining_unit(sp):
    s = DriftScorer(fake_validator()).score(sp)
    assert set(s) == set(removal_units(sp))
    assert all(v >= 0 for v in s.values())


def test_drift_word_granularity(sp):
    sc = DriftScorer(fake_validator(), granularity="word")
    assert sc.name == "drift-word"
    assert set(sc.score(sp)) == set(removal_units(sp))


def test_drift_relevance_term_prefers_query_words(sp):
    sc = DriftScorer(fake_validator(), alpha=0.0, granularity="word")
    s = sc.score(sp)
    units = removal_units(sp)
    rev = [s[r] for r, u in units.items() if u.text == "revenue"]
    wear = [s[r] for r, u in units.items() if u.text == "wearables"]
    assert max(rev) > max(wear)          # "revenue" is in the question, "wearables" is not


def test_drift_uses_one_embedding_batch_per_call(sp):
    v = fake_validator()
    DriftScorer(v).score(sp)
    assert len(v.embedder.calls) == 1


def test_drift_nothing_left_returns_empty(sp):
    assert DriftScorer(fake_validator()).score(sp, frozenset(removal_units(sp))) == {}


def test_drift_rejects_bad_config():
    with pytest.raises(ValueError):
        DriftScorer(fake_validator(), granularity="token")
    with pytest.raises(ValueError):
        DriftScorer(fake_validator(), alpha=1.5)


def test_drift_after_removals_scores_the_rest(sp):
    sc = DriftScorer(fake_validator())
    first = rank(sc, sp)[:5]
    gone = frozenset(x.ref for x in first)
    s = sc.score(sp, gone)
    assert set(s) == set(removal_units(sp)) - gone


# ---------------------------------------------------------------- random baseline
def test_random_is_seeded_and_stable_across_steps(sp):
    a, b, c = RandomScorer(1).score(sp), RandomScorer(1).score(sp), RandomScorer(2).score(sp)
    assert a == b and a != c
    gone = frozenset(list(a)[:3])
    later = RandomScorer(1).score(sp, gone)
    assert all(later[r] == a[r] for r in later)


# ---------------------------------------------------------------- with the validator
def test_lowest_idf_batch_passes_hard_and_question(sp):
    v = Validator(ValidatorConfig(check_similarity=False, check_nli=False))
    r = rank(IDFScorer(), sp)
    k = max(1, math.ceil(0.05 * len(r)))
    rep = apply_removals(sp, [x.ref for x in r[:k]])
    assert v.validate(sp, rep, 0).passed


# ---------------------------------------------------------------- real models
@pytest.mark.slow
def test_real_drift_sentence_keeps_facts_drops_filler(sp):
    pytest.importorskip("sentence_transformers")
    r = rank(DriftScorer(Validator()), sp)
    pos = {x.unit.text: i for i, x in reversed(list(enumerate(r)))}
    assert pos["please"] < pos["$94.9 billion"]
    assert pos["the"] < pos["revenue"]


# ---------------------------------------------------------------- default scorer
def test_default_scorer_is_idf():
    from aspo.scorer import DEFAULT_SCORER, make_scorer
    assert DEFAULT_SCORER == "idf" and isinstance(make_scorer(), IDFScorer)


def test_make_scorer_by_name():
    from aspo.scorer import make_scorer
    v = fake_validator()
    assert make_scorer("drift", validator=v).name == "drift-sentence"
    assert make_scorer("drift-word", validator=v).name == "drift-word"
    assert make_scorer("random", seed=3).seed == 3
    assert make_scorer("idf", function_weight=0.5).function_weight == 0.5
    with pytest.raises(ValueError):
        make_scorer("bm25")


def test_markdown_markers_are_never_ranked():
    sp2 = segment("### Context\nApple sells phones.\n\n### Question\n- What does Apple sell?", NO_SPACY)
    texts = [x.unit.text for x in rank(IDFScorer(), sp2)]
    assert "###" not in texts and "-" not in texts


# ---------------------------------------------------------------- query-aware IDF (2026-12-03)
QA = ("Context:\nServices revenue reached $24.97 billion. Wearables were flat. "
      "Services also grew in Europe. The board met on Tuesday.\n\n"
      "Question: How much did Services earn?")


def _scores_by_text(sc, prompt):
    sp2 = segment(prompt, NO_SPACY)
    s = sc.score(sp2)
    out = {}
    for ref, u in removal_units(sp2).items():
        out.setdefault(u.text.strip(".?"), []).append(s[ref])
    return out


def test_query_words_are_kept_longer():
    plain = _scores_by_text(IDFScorer(query_weight=0, sentence_weight=0, soft_weight=0), QA)
    aware = _scores_by_text(IDFScorer(sentence_weight=0, soft_weight=0), QA)
    # "Services" repeats, so plain IDF ranks it below the one-off "Wearables" ...
    assert min(plain["Services"]) < min(plain["Wearables"])
    # ... the query boost (β) reverses that
    assert min(aware["Services"]) > min(aware["Wearables"])


def test_sentences_sharing_query_words_are_kept_longer():
    sc = IDFScorer(query_weight=0, soft_weight=0)
    s = _scores_by_text(sc, QA)
    assert min(s["reached"]) > max(s["met"])          # ρ: the "Services" sentence vs the board one


def test_soft_spans_get_the_fact_weight():
    sp2 = segment(QA, NO_SPACY)
    units = removal_units(sp2)
    soft = next(r for r, u in units.items() if u.is_soft_span)
    a = IDFScorer(soft_weight=0).score(sp2)[soft]
    b = IDFScorer(soft_weight=1).score(sp2)[soft]
    assert b == pytest.approx(2 * a)


def test_no_query_means_no_boost():
    p = "Context:\nCats sleep a lot. Cats eat fish."
    assert IDFScorer(soft_weight=0).score(segment(p, NO_SPACY)) == \
        IDFScorer(query_weight=0, sentence_weight=0, soft_weight=0).score(segment(p, NO_SPACY))


def test_drift_orders_words_with_plain_idf():
    sc = DriftScorer(fake_validator())
    assert sc.idf.query_weight == 0 and sc.idf.sentence_weight == 0
