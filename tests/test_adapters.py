"""M7 model adapter: fake LiteLLM, no network (one `slow` test calls Ollama)."""
from types import SimpleNamespace as NS

import pytest

from aspo.adapters import (AdapterConfig, ContextWindowError, ModelAdapter, ResponseCache,
                           model_info, to_messages)
from aspo.tokenizers import count_tokens

OPENAI = "gpt-4o-mini"
OLLAMA = "ollama/qwen2.5:7b"


class FakeLLM:
    """Records every call; answers ``text`` with usage = our count + ``overhead``."""

    def __init__(self, text="Paris.", overhead=7, fail=()):
        self.text, self.overhead, self.fail, self.calls = text, overhead, list(fail), []

    def __call__(self, **kw):
        self.calls.append(kw)
        if self.fail:
            raise self.fail.pop(0)
        n = count_tokens("\n".join(m["content"] for m in kw["messages"]), "gpt-4o-mini")
        usage = NS(prompt_tokens=n + self.overhead, completion_tokens=3)
        if kw.get("stream"):
            words = self.text.split(" ")
            chunks = [NS(choices=[NS(delta=NS(content=w + (" " if i < len(words) - 1 else "")),
                                     finish_reason=None)], usage=None) for i, w in enumerate(words)]
            chunks.append(NS(choices=[NS(delta=NS(content=None), finish_reason="stop")], usage=usage))
            return iter(chunks)
        return NS(choices=[NS(message=NS(content=self.text), finish_reason="stop")], usage=usage)


class RateLimitError(Exception):        # same name as LiteLLM's, so it is retried
    pass


def adapter(model=OPENAI, fake=None, **cfg):
    fake = fake or FakeLLM()
    cfg.setdefault("backoff", 0)
    return ModelAdapter(model, AdapterConfig(**cfg), completion_fn=fake), fake


# ---------------------------------------------------------------- basics
def test_string_prompt_becomes_one_user_message():
    assert to_messages("hi") == [{"role": "user", "content": "hi"}]
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]
    assert to_messages(msgs) == msgs


def test_complete_returns_text_usage_cost_and_overhead():
    a, fake = adapter()
    c = a.complete("What is the capital of France?")
    assert c.text == "Paris." and c.finish_reason == "stop" and not c.cached
    assert c.counted_prompt_tokens == count_tokens("What is the capital of France?", OPENAI)
    assert c.token_overhead == 7 and not c.truncated
    assert c.cost > 0 and c.exact
    call = fake.calls[0]
    assert call["model"] == OPENAI and call["temperature"] == 0 and call["max_tokens"] == 512
    assert "num_ctx" not in call


def test_params_override_the_config():
    a, fake = adapter()
    a.complete("hi", max_tokens=5, temperature=0.7)
    assert fake.calls[0]["max_tokens"] == 5 and fake.calls[0]["temperature"] == 0.7


def test_model_info_comes_from_m0():
    info = model_info(OPENAI)
    assert info["tokenizer"].startswith("tiktoken:") and info["exact"]
    assert info["context_window"] and info["input_per_token"] > 0
    assert model_info(OLLAMA)["input_per_token"] == 0.0


# ---------------------------------------------------------------- ollama
def test_ollama_routes_to_chat_and_sizes_num_ctx():
    a, fake = adapter(OLLAMA)
    long = "word " * 3000
    a.complete(long, max_tokens=64)
    call = fake.calls[0]
    assert call["model"] == "ollama_chat/qwen2.5:7b"
    n = count_tokens(long, OLLAMA)
    assert call["num_ctx"] >= n + 64 and call["num_ctx"] % 1024 == 0
    assert adapter(OLLAMA, num_ctx=8192)[0]._prepare("x", {})[1]["num_ctx"] == 8192


def test_ollama_short_prompt_gets_at_least_2048():
    a, fake = adapter(OLLAMA)
    a.complete("hi", max_tokens=16)
    assert fake.calls[0]["num_ctx"] == 2048


def test_provider_count_far_below_ours_is_flagged_truncated():
    a, _ = adapter(OLLAMA, FakeLLM(overhead=-500))
    assert a.complete("word " * 2000).truncated


# ---------------------------------------------------------------- context window
def test_too_long_prompt_raises_before_calling():
    a, fake = adapter()
    with pytest.raises(ContextWindowError):
        a.complete("word " * 200_000)
    assert fake.calls == []
    a2, fake2 = adapter(check_window=False)
    a2.complete("word " * 200_000)
    assert len(fake2.calls) == 1


# ---------------------------------------------------------------- retries
def test_retryable_errors_are_retried():
    a, fake = adapter(fake=FakeLLM(fail=[RateLimitError(), RateLimitError()]), retries=3)
    assert a.complete("hi").text == "Paris." and len(fake.calls) == 3


def test_retries_give_up_after_the_limit():
    a, fake = adapter(fake=FakeLLM(fail=[RateLimitError()] * 5), retries=2)
    with pytest.raises(RateLimitError):
        a.complete("hi")
    assert len(fake.calls) == 3


def test_other_errors_are_not_retried():
    a, fake = adapter(fake=FakeLLM(fail=[ValueError("bad request")]))
    with pytest.raises(ValueError):
        a.complete("hi")
    assert len(fake.calls) == 1


# ---------------------------------------------------------------- cache
def test_no_cache_by_default():
    a, fake = adapter()
    a.complete("hi"); a.complete("hi")
    assert a.cache is None and len(fake.calls) == 2


def test_cache_hit_skips_the_call_and_keeps_latency(tmp_path):
    a, fake = adapter(cache_path=tmp_path / "c.sqlite")
    first = a.complete("hi")
    second = a.complete("hi")
    assert len(fake.calls) == 1 and second.cached and not first.cached
    assert second.text == first.text and second.latency == first.latency
    assert second.token_overhead == first.token_overhead
    # persists across adapters
    a2, fake2 = adapter(cache_path=tmp_path / "c.sqlite")
    assert a2.complete("hi").cached and fake2.calls == []


def test_cache_key_depends_on_model_messages_and_params(tmp_path):
    a, fake = adapter(cache_path=tmp_path / "c.sqlite")
    a.complete("hi"); a.complete("hi!"); a.complete("hi", max_tokens=5)
    assert len(fake.calls) == 3 and len(a.cache) == 3
    k = ResponseCache.key
    assert k("m", [{"a": 1}], {"t": 0}) == k("m", [{"a": 1}], {"t": 0})
    assert k("m", [{"a": 1}], {"t": 0}) != k("n", [{"a": 1}], {"t": 0})


def test_nonzero_temperature_is_never_cached(tmp_path):
    a, fake = adapter(cache_path=tmp_path / "c.sqlite", temperature=0.7)
    a.complete("hi"); a.complete("hi")
    assert len(fake.calls) == 2 and len(a.cache) == 0


# ---------------------------------------------------------------- streaming
def test_stream_passes_chunks_through_unchanged():
    a, fake = adapter(fake=FakeLLM(text="The capital is Paris."))
    s = a.stream("hi")
    assert s.completion is None
    chunks = list(s)
    assert len(chunks) == 5 and chunks[-1].choices[0].finish_reason == "stop"
    assert fake.calls[0]["stream"] and fake.calls[0]["stream_options"] == {"include_usage": True}
    c = s.completion
    assert c.text == "The capital is Paris." and c.finish_reason == "stop"
    assert c.token_overhead == 7 and c.completion_tokens == 3


def test_stream_is_not_cached(tmp_path):
    a, fake = adapter(cache_path=tmp_path / "c.sqlite")
    list(a.stream("hi")); list(a.stream("hi"))
    assert len(fake.calls) == 2 and len(a.cache) == 0


# ---------------------------------------------------------------- real model
@pytest.mark.slow
def test_real_ollama_call():
    import shutil
    import subprocess
    if not shutil.which("ollama") or "qwen2.5:7b" not in subprocess.run(
            ["ollama", "list"], capture_output=True, text=True).stdout:
        pytest.skip("ollama qwen2.5:7b not installed")
    c = ModelAdapter(OLLAMA).complete("What is the capital of France? Answer in one word.",
                                      max_tokens=10)
    assert "paris" in c.text.lower() and c.prompt_tokens and not c.truncated
