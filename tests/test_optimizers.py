import json
import math
import zlib

import pytest

from aspo import EmptyPromptError, SegmentRole as R, segment
from aspo.optimizers import OptimizerConfig, normalize, optimize_prompt
from aspo.scorer import RandomScorer
from aspo.segmenter import SegmenterConfig
from aspo.types import Segment, SegmentedPrompt, Source
from aspo.validator import CheckResult, ValidationResult, Validator, ValidatorConfig

NO_SPACY = SegmenterConfig(use_spacy=False)
MODEL = "gpt-4o-mini"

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


# ---------------------------------------------------------------- fakes
class BowEmbedder:
    def __init__(self, max_tokens=256, dim=128):
        self.max_tokens, self.dim = max_tokens, dim

    def count(self, text):
        return len(text.split())

    def encode(self, texts):
        out = []
        for t in texts:
            v = [0.0] * self.dim
            for w in t.lower().split():
                v[zlib.crc32(w.strip(".,:;?!").encode()) % self.dim] += 1.0
            n = math.sqrt(sum(x * x for x in v)) or 1.0
            out.append([x / n for x in v])
        return out


class OverlapNLI:
    def entailment(self, pairs):
        return [sum(w in set(p.lower().split()) for w in h.lower().split()) / max(1, len(h.split()))
                for p, h in pairs]


def fake(**cfg):
    cfg.setdefault("check_nli", False)
    return Validator(ValidatorConfig(**cfg), embedder=BowEmbedder(), nli=OverlapNLI())


class BudgetValidator(Validator):
    """H and Q for real; then passes only if at most ``budget`` words are gone."""

    def __init__(self, budget, fail_final=False):
        super().__init__(ValidatorConfig(check_similarity=False, check_nli=False),
                         embedder=BowEmbedder(), nli=OverlapNLI())
        self.budget, self.fail_final, self.calls = budget, fail_final, 0

    def validate(self, sp, replacements, complexity=0.0):
        self.calls += 1
        res = super().validate(sp, replacements, complexity)
        before = sum(len(t.split()) for t in sp.reconstruct_sources())
        after = sum(len(t.split()) for t in sp.reconstruct_sources(replacements))
        if res.passed and before - after > self.budget:
            res = ValidationResult(False, "similarity", {**res.checks, "similarity": CheckResult(
                "similarity", False, value=0.5, threshold=0.9)})
        return res

    def final_check(self, sp, replacements, output):
        res = super().final_check(sp, replacements, output)
        return ValidationResult(False, "hard_final", res.checks) if self.fail_final else res


def cfg(**kw):
    kw.setdefault("min_tokens", 0)
    kw.setdefault("segmenter", NO_SPACY)
    return OptimizerConfig(**kw)


def words(text):
    return len(text.split())


def spans_intact(sp):
    return all(s.text[p.start:p.end] == p.text for s in sp.segments for p in s.protected)


# ---------------------------------------------------------------- M5.1 normalize
@pytest.mark.parametrize("text, expected", [
    ("Could you please summarize the report below?", "Summarize the report below?"),
    ("I would like you to write a short poem about the ocean.", "Write a short poem about the ocean."),
    ("I was wondering if you could explain how photosynthesis works?", "Explain how photosynthesis works?"),
    ("Kindly translate the sentence into French.", "Translate the sentence into French."),
    ("Summarize the article, please.", "Summarize the article."),
    ("Summarize and please list the risks.", "Summarize and list the risks."),
    ("Write a poem about rain. Thanks in advance!", "Write a poem about rain."),
    ("Please note that the answer must be short.", None),       # "must" clause is hard
])
def test_filler_phrases_removed_from_instructions(text, expected):
    sp = segment(text, NO_SPACY)
    sp0, counts = normalize(sp)
    if expected is None:
        assert spans_intact(sp0)
        assert all(p.text in sp0.to_text() for s in sp.segments for p in s.hard_spans)
    else:
        assert sp0.to_text() == expected and counts["filler"] >= 1


def test_filler_not_removed_from_context():
    p = ("Summarize the email below.\n\nContext:\n"
         "Dear team, could you please send the quarterly figures by Friday? "
         "Kindly include the regional split. Thanks in advance!")
    sp0, _ = normalize(segment(p, NO_SPACY))
    assert "could you please send" in sp0.to_text() and "Thanks in advance!" in sp0.to_text()


def test_whitespace_collapsed_but_layout_kept():
    p = ("Summarize   the notes  below.   \n\n\n\n\nContext:\n"
         "### Notes\n- first   point here\n  - nested   point\n1. numbered    item")
    sp = segment(p, NO_SPACY)
    sp0, counts = normalize(sp)
    out = sp0.to_text()
    assert "Summarize the notes below." in out
    assert "\n\n\n" not in out and "below.\n\nContext:" in out
    assert "\n  - nested point" in out and "### Notes" in out and "1. numbered item" in out
    assert counts["whitespace"] >= 3 and spans_intact(sp0)


def test_normalize_never_touches_protected_spans():
    p = 'Do  not  use "bullet   points"  here.\n\nContext:\nVisit  https://a.com/x   now.'
    sp = segment(p, NO_SPACY)
    sp0, _ = normalize(sp)
    assert spans_intact(sp0)
    for s in sp.segments:
        for h in s.hard_spans:
            assert h.text in sp0.to_text()
    assert '"bullet   points"' in sp0.to_text()


def _data_prompt(body):
    text = "Data:\n" + body
    seg = Segment(id=0, role=R.DATA, text=text, start=0, end=len(text), body_start=6)
    return SegmentedPrompt(sources=[Source(text)], segments=[seg])


def test_json_minify_keeps_strings():
    sp = _data_prompt('{\n  "name": "Ann  Lee",\n  "tags": [ "a b", 2 ]\n}')
    sp0, counts = normalize(sp)
    assert sp0.to_text() == 'Data:\n{"name":"Ann  Lee","tags":["a b",2]}'
    assert counts["json"] > 0


def test_json_minify_skips_non_json_and_escapes():
    assert normalize(_data_prompt("a: 1\nb:  2"))[0].to_text() == "Data:\na: 1\nb:  2"
    sp0, _ = normalize(_data_prompt('{ "q": "say \\"hi  there\\"" }'))
    assert sp0.to_text() == 'Data:\n{"q":"say \\"hi  there\\""}'


def test_code_is_never_normalized():
    p = "Fix this function.\n\n```python\ndef f(x):\n    return  x   +  1\n\n\n\n```"
    sp0, _ = normalize(segment(p, NO_SPACY))
    assert "return  x   +  1\n\n\n\n```" in sp0.to_text()


def test_normalize_keeps_ids_and_roles_and_chat():
    msgs = [{"role": "system", "content": "You are  helpful."},
            {"role": "user", "content": "Could you please summarize   this?"}]
    sp = segment(msgs, NO_SPACY)
    sp0, _ = normalize(sp)
    assert [(s.id, s.role) for s in sp0.segments] == [(s.id, s.role) for s in sp.segments]
    out = sp0.to_messages()
    assert out[0]["content"] == "You are helpful." and out[1]["content"] == "Summarize this?"


def test_normalize_frozen_roles():
    msgs = [{"role": "system", "content": "You are  helpful."},
            {"role": "user", "content": "Summarize   this."}]
    sp0, _ = normalize(segment(msgs, NO_SPACY), frozen_roles=frozenset({R.SYSTEM}))
    assert sp0.to_messages()[0]["content"] == "You are  helpful."


def test_normalize_nothing_to_do_returns_same_object():
    sp = segment("Summarize the report.", NO_SPACY)
    assert normalize(sp)[0] is sp


# ---------------------------------------------------------------- gates
def test_empty_prompt_raises():
    with pytest.raises(EmptyPromptError):
        optimize_prompt("   ", MODEL, validator=fake())


def test_short_prompt_passes_through():
    r = optimize_prompt(PROMPT, MODEL, validator=fake(), config=OptimizerConfig(segmenter=NO_SPACY))
    assert r.stop_reason == "too_short" and r.output == PROMPT and not r.optimized
    assert r.tokens_before == r.tokens_after < 200


# ---------------------------------------------------------------- loop
def test_loop_without_semantic_checks_removes_everything_removable():
    r = optimize_prompt(PROMPT, MODEL, validator=fake(check_similarity=False, check_facts=False),
                        config=cfg(small_question_words=0))
    assert r.stop_reason == "exhausted" and r.optimized
    assert r.units_removed == r.units_total > 0
    sp = segment(PROMPT, NO_SPACY)
    for s in sp.segments:
        for h in s.hard_spans:
            assert h.text in r.output
    assert r.final_check["passed"] and r.tokens_after < r.tokens_before


def test_loop_with_backoff_reaches_the_budget_exactly():   # default: stop at one unit
    v = BudgetValidator(budget=11)
    r = optimize_prompt(PROMPT, MODEL, validator=v, config=cfg(normalize=False))
    assert r.stop_reason == "validator:similarity"
    assert words(PROMPT) - words(r.output) == 11
    assert [s.k for s in r.steps if s.passed is False][-1] == 1      # backed off to k = 1


def test_loop_without_backoff_stops_at_first_failure():
    v = BudgetValidator(budget=11)
    r = optimize_prompt(PROMPT, MODEL, validator=v, config=cfg(normalize=False, backoff=False, k=4))
    assert sum(1 for s in r.steps if s.passed is False) == 1
    assert words(PROMPT) - words(r.output) == 8                      # two batches of 4


def test_max_backoffs_limits_retries():
    v = BudgetValidator(budget=11)
    r = optimize_prompt(PROMPT, MODEL, validator=v,
                        config=cfg(normalize=False, k=8, max_backoffs=1))
    assert sum(1 for s in r.steps if s.passed is False) == 2
    assert words(PROMPT) - words(r.output) <= 11


def test_validate_every_f_steps_restores_last_validated():
    v = BudgetValidator(budget=10)
    r = optimize_prompt(PROMPT, MODEL, validator=v,
                        config=cfg(normalize=False, k=2, validate_every=3, backoff=False))
    assert words(PROMPT) - words(r.output) <= 10
    assert any(not s.validated for s in r.steps)
    assert v.calls < len(r.steps)


def test_target_reduction_stops_early():
    r = optimize_prompt(PROMPT, MODEL, validator=fake(check_similarity=False),
                        config=cfg(target_reduction=0.10))
    assert r.stop_reason == "target_reached" and r.token_reduction >= 0.10
    assert r.units_removed < r.units_total


def test_fixed_k_and_custom_scorer():
    r = optimize_prompt(PROMPT, MODEL, scorer=RandomScorer(7), validator=BudgetValidator(6),
                        config=cfg(normalize=False, k=3, backoff=False))
    assert all(s.k == 3 for s in r.steps)


def test_frozen_roles_are_untouched():
    msgs = [{"role": "system", "content": "You are a very helpful and friendly assistant."},
            {"role": "user", "content": PROMPT}]
    r = optimize_prompt(msgs, MODEL, validator=fake(check_similarity=False),
                        config=cfg(frozen_roles=frozenset({R.SYSTEM, R.HISTORY})))
    assert isinstance(r.output, list) and r.output[0] == msgs[0]
    assert r.output[1]["role"] == "user" and len(r.output[1]["content"]) < len(PROMPT)


def test_failed_normalization_falls_back_to_whitespace():
    p = "Could you please summarize   the report below for the board?\n\nContext:\n" + \
        "Apple reported revenue of $94.9 billion on 2024-10-31, up 6% from last year."
    r = optimize_prompt(p, MODEL, validator=BudgetValidator(0), config=cfg())
    assert r.normalize_level == "whitespace" and "Could you please summarize the" in r.output


def test_normalization_skipped_when_both_levels_fail():
    p = ("Could you please summarize the report below for the board?\n\nContext:\n"
         "Apple reported revenue on 2024-10-31.")

    class NoChange(BudgetValidator):
        def validate(self, sp, replacements, complexity=0.0):
            return ValidationResult(not replacements, None if not replacements else "nli", {})

    r = optimize_prompt(p, MODEL, validator=NoChange(0), config=cfg())
    assert r.normalize_level == "none" and r.output == p


def test_final_check_failure_returns_original():
    r = optimize_prompt(PROMPT, MODEL, validator=BudgetValidator(5, fail_final=True), config=cfg())
    assert r.stop_reason == "final_check_failed" and r.output == PROMPT and not r.optimized


def test_report_is_json_serialisable():
    r = optimize_prompt(PROMPT, MODEL, validator=BudgetValidator(8), config=cfg())
    d = json.loads(json.dumps(r.to_dict()))
    assert d["tokens_before"] > d["tokens_after"] and d["steps"]
    assert set(d["timings"]) >= {"segment", "analyze", "normalize", "score", "validate"}
    assert d["savings"]["tokens_saved"] == d["tokens_before"] - d["tokens_after"]


def test_cli_runs(capsys, tmp_path, monkeypatch):
    from aspo import optimizers
    f = tmp_path / "p.txt"
    f.write_text(PROMPT, encoding="utf-8")
    monkeypatch.setattr(optimizers, "Validator", lambda *a, **k: BudgetValidator(5))
    optimizers.main([str(f), "--min-tokens", "0"])
    out = capsys.readouterr().out
    assert "tokens" in out and "stop:" in out


# ---------------------------------------------------------------- real models
@pytest.mark.slow
def test_real_loop_on_example_prompt():
    pytest.importorskip("sentence_transformers")
    p = open("examples/rag_prompt.txt", encoding="utf-8").read()
    r = optimize_prompt(p, MODEL, config=OptimizerConfig(min_tokens=0))
    sp = segment(p)
    for s in sp.segments:
        for h in s.hard_spans:
            assert h.text in r.output
    assert r.final_check["passed"] and r.tokens_after <= r.tokens_before
    assert r.stop_reason in ("exhausted", "max_steps") or r.stop_reason.startswith("validator:")


@pytest.mark.parametrize("prompt", [
    "Summarize   the notes  below.   \n\n\n\n\nContext:\n### Notes\n- first   point\n\n\n\nQuestion: Why?  ",
    [{"role": "system", "content": "You are  helpful.\n\n\n\nBe brief."},
     {"role": "user", "content": "Could you please summarize   this?\n\n\n\nContext:\nSome  text here."}],
    PROMPT,
])
def test_normalized_offsets_point_at_segment_text(prompt):
    sp0, _ = normalize(segment(prompt, NO_SPACY))
    for s in sp0.segments:
        assert sp0.sources[s.source_index].text[s.start:s.end] == s.text
    assert spans_intact(sp0)


# ---------------------------------------------------------------- skip, protect_roles (2026-12-03)
def test_small_question_words_are_never_removed_by_default():
    r = optimize_prompt(PROMPT, MODEL, validator=fake(check_similarity=False), config=cfg())
    assert "Question: What was Apple's revenue in Q4 2024?" in r.output
    assert r.stop_reason == "exhausted" and r.units_removed < r.units_total


LONG_Q = (
    "Context:\nThe shop sold 40 apples on Monday and 25 pears on Tuesday.\n\n"
    "Question: Thinking carefully about all of the different sales that were described in the "
    "short report above, and also taking into account the various kinds of fruit that the small "
    "shop sold during that particular week, how much fruit did the shop sell in total?"
)


def test_big_question_shrinks_but_keeps_its_question_phrase():   # 2026-12-08
    r = optimize_prompt(LONG_Q, MODEL, validator=fake(check_similarity=False), config=cfg())
    q_before = LONG_Q.split("Question:")[1]
    q_after = r.output.split("Question:")[1]
    assert len(q_after.split()) < len(q_before.split())
    assert "how much" in q_after


MATH_Q = (
    "Solve the math word problem step by step. Calculate the result and give the final number.\n\n"
    "Question: Josh decides to try flipping a house. He buys a house for $80,000 and then puts "
    "in $50,000 in repairs. This increased the value of the house by 150%. How much profit did "
    "he make after he sold the house at the new value?"
)


def test_reasoning_questions_are_frozen_whatever_their_length():   # 2026-12-08
    from aspo import analyze
    from aspo.types import TaskType
    assert analyze(MATH_Q).task is TaskType.REASONING
    q = MATH_Q.split("Question:")[1]
    assert len(q.split()) > 30
    r = optimize_prompt(MATH_Q, MODEL, validator=fake(check_similarity=False), config=cfg())
    assert q in r.output
    r2 = optimize_prompt(MATH_Q, MODEL, validator=fake(check_similarity=False),
                         config=cfg(frozen_question_tasks=frozenset()))
    assert q not in r2.output and "How much" in r2.output


def test_related_facts_are_never_removed():                     # check F, 2026-12-08
    r = optimize_prompt(PROMPT, MODEL, validator=fake(check_similarity=False), config=cfg())
    for fact in ("$94.9 billion", "2024-10-31", "6%"):
        assert fact in r.output
    assert "https://apple.com/newsroom" not in r.output         # unrelated fact may go


class PickyValidator(BudgetValidator):
    """Rejects any candidate that removed one particular word; otherwise H and Q only."""

    def __init__(self, word):
        super().__init__(budget=10 ** 6)
        self.word = word

    def validate(self, sp, replacements, complexity=0.0):
        res = super().validate(sp, replacements, complexity)
        before = " ".join(sp.reconstruct_sources()).split().count(self.word)
        after = " ".join(sp.reconstruct_sources(replacements)).split().count(self.word)
        if res.passed and after < before:
            return ValidationResult(False, "nli", res.checks)
        return res


def test_stop_ends_at_a_single_failing_unit():
    r = optimize_prompt(PROMPT, MODEL, validator=PickyValidator("the"),
                        config=cfg(normalize=False))
    assert r.stop_reason == "validator:nli" and not r.skipped
    assert r.units_removed < r.units_total - 5


def test_skip_keeps_the_failing_unit_and_goes_on():
    r = optimize_prompt(PROMPT, MODEL, validator=PickyValidator("the"),
                        config=cfg(normalize=False, on_unit_failure="skip", max_skips=50))
    assert set(r.skipped) == {"the"}
    assert r.output.split().count("the") == PROMPT.split().count("the")
    assert r.stop_reason == "exhausted"


def test_skip_cap_stops_the_loop():
    r = optimize_prompt(PROMPT, MODEL, validator=PickyValidator("the"),
                        config=cfg(normalize=False, on_unit_failure="skip", max_skips=1))
    assert r.stop_reason == "max_skips" and len(r.skipped) == 1


def test_result_reports_tau_even_when_the_last_check_failed():
    r = optimize_prompt(PROMPT, MODEL, validator=fake(), config=cfg())
    assert r.tau is not None and 0.8 <= r.tau <= 0.95
