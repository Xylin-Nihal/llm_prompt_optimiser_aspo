"""M7 - Model adapter: one interface for sending a prompt to any target model.

Built on LiteLLM (``pip install aspo[serve]``), so the same model string drives both
the call and M0: "gpt-4o-mini", "ollama/qwen2.5:7b", "anthropic/claude-…", …
The tokenizer, price and context window used for T_M and $ come from
``aspo.tokenizers`` for that same string.

* ``ModelAdapter(model).complete(prompt)``  -> ``Completion`` (text, provider token
  counts next to our M0 count, latency, cost, cached flag).
* ``ModelAdapter(model).stream(prompt)``    -> ``Stream``: the provider's chunks,
  passed through unchanged; ``.completion`` is filled once the stream ends.

Decisions (2026-12-08):
* Synchronous only; async comes with the M8 proxy.
* Response cache (SQLite, stdlib): only when ``cache_path`` is given and only for
  temperature-0 calls. Off in the library (no prompt stored by default); the eval
  scripts always pass a path, so runs are reproducible and never paid twice.
* Ollama: "ollama/x" is sent as "ollama_chat/x" (the model's own chat template), and
  ``num_ctx`` is set per call. Ollama otherwise cuts prompts to its default window
  without an error; a provider count well below ours is reported as ``truncated``.
* Keys are read by LiteLLM from the environment (``.env`` is loaded if python-dotenv
  is installed) and never logged.
"""
from __future__ import annotations

import hashlib
import json
import math
import sqlite3
import time
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .tokenizers import context_window, count_tokens, price_per_token, tokenizer_info

__all__ = ["AdapterConfig", "Completion", "ContextWindowError", "ModelAdapter",
           "ResponseCache", "Stream", "model_info", "to_messages"]

Prompt = str | list[dict[str, Any]]

#: LiteLLM exception names worth retrying (rate limits, timeouts, provider hiccups).
RETRYABLE = frozenset({"RateLimitError", "Timeout", "APIConnectionError",
                       "ServiceUnavailableError", "InternalServerError"})


class ContextWindowError(ValueError):
    """The prompt plus the answer budget does not fit the model's context window."""


# ---------------------------------------------------------------- helpers
def to_messages(prompt: Prompt) -> list[dict[str, Any]]:
    """A plain string becomes one user message; chat messages pass through."""
    return [{"role": "user", "content": prompt}] if isinstance(prompt, str) else list(prompt)


def _text_of(messages: list[dict[str, Any]]) -> str:
    return "\n".join(m["content"] for m in messages if isinstance(m.get("content"), str))


def _get(obj: Any, *path: str | int, default: Any = None) -> Any:
    """Read ``obj.a.b[0].c`` from LiteLLM objects or plain dicts alike."""
    for p in path:
        if obj is None:
            return default
        if isinstance(p, int):
            obj = obj[p] if len(obj) > p else None
        elif isinstance(obj, dict):
            obj = obj.get(p)
        else:
            obj = getattr(obj, p, None)
    return default if obj is None else obj


def _is_claude(model: str) -> bool:
    return "claude" in model.lower()


def _is_ollama(model: str) -> bool:
    return model.lower().startswith(("ollama/", "ollama_chat/"))


def model_info(model: str) -> dict[str, Any]:
    """Tokenizer, exactness, price and context window for ``model`` (all from M0)."""
    tok, price = tokenizer_info(model), price_per_token(model)
    return {"model": model, "tokenizer": f"{tok.backend}:{tok.name}", "exact": tok.exact,
            "tokenizer_note": tok.note, "context_window": context_window(model),
            "input_per_token": None if price is None else price.input_per_token,
            "output_per_token": None if price is None else price.output_per_token,
            "price_source": None if price is None else price.source}


# ---------------------------------------------------------------- results
@dataclass
class Completion:
    model: str
    text: str
    finish_reason: str | None
    prompt_tokens: int | None              # as reported by the provider
    completion_tokens: int | None
    counted_prompt_tokens: int             # our M0 count of the message texts (T_M)
    latency: float                         # seconds of the provider call (a cache hit keeps it)
    cost: float | None                     # USD from M0 prices; None if unknown
    cached: bool = False
    exact: bool = True                     # M0 count exact for this model?
    truncated: bool = False                # provider saw clearly fewer tokens than we sent
    params: dict[str, Any] = field(default_factory=dict)

    @property
    def token_overhead(self) -> int | None:
        """Provider count − our count: chat-template tokens (or counting error)."""
        return None if self.prompt_tokens is None else self.prompt_tokens - self.counted_prompt_tokens

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["token_overhead"] = self.token_overhead
        return d


class Stream:
    """Iterate to get the provider's chunks unchanged; ``completion`` is set at the end."""

    def __init__(self, chunks: Iterator[Any], finish: Callable[[str, str | None, Any], Completion]):
        self._chunks, self._finish = chunks, finish
        self.completion: Completion | None = None

    def __iter__(self) -> Iterator[Any]:
        parts, reason, usage = [], None, None
        for ch in self._chunks:
            parts.append(_get(ch, "choices", 0, "delta", "content", default=""))
            reason = _get(ch, "choices", 0, "finish_reason", default=reason)
            usage = _get(ch, "usage", default=usage)
            yield ch
        self.completion = self._finish("".join(parts), reason, usage)


# ---------------------------------------------------------------- cache
class ResponseCache:
    """Temperature-0 responses on disk, keyed by sha256(model, messages, params)."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(self.path)
        self._db.execute("CREATE TABLE IF NOT EXISTS responses "
                         "(key TEXT PRIMARY KEY, model TEXT, payload TEXT, created REAL)")

    @staticmethod
    def key(model: str, messages: list[dict[str, Any]], params: dict[str, Any]) -> str:
        blob = json.dumps({"model": model, "messages": messages, "params": params},
                          sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def get(self, key: str) -> dict[str, Any] | None:
        row = self._db.execute("SELECT payload FROM responses WHERE key = ?", (key,)).fetchone()
        return None if row is None else json.loads(row[0])

    def put(self, key: str, model: str, payload: dict[str, Any]) -> None:
        self._db.execute("INSERT OR REPLACE INTO responses VALUES (?, ?, ?, ?)",
                         (key, model, json.dumps(payload, ensure_ascii=False), time.time()))
        self._db.commit()

    def __len__(self) -> int:
        return self._db.execute("SELECT COUNT(*) FROM responses").fetchone()[0]

    def close(self) -> None:
        self._db.close()


# ---------------------------------------------------------------- adapter
@dataclass
class AdapterConfig:
    temperature: float = 0.0
    max_tokens: int = 512                  # answer budget; also reserved in the window check
    timeout: float = 600.0                 # seconds per attempt
    retries: int = 3                       # extra attempts on RETRYABLE errors
    backoff: float = 2.0                   # seconds, doubled per retry
    cache_path: str | Path | None = None   # None -> no cache (library default)
    api_base: str | None = None            # e.g. a remote Ollama server
    num_ctx: int | None = None             # Ollama window; None -> sized per prompt
    check_window: bool = True              # raise ContextWindowError before calling
    extra: dict[str, Any] = field(default_factory=dict)   # passed to litellm.completion


class ModelAdapter:
    def __init__(self, model: str, config: AdapterConfig | None = None, *,
                 completion_fn: Callable[..., Any] | None = None):
        self.model = model
        self.config = config or AdapterConfig()
        self._completion_fn = completion_fn
        self.cache = ResponseCache(self.config.cache_path) if self.config.cache_path else None

    # -------------------------------------------------- public
    def info(self) -> dict[str, Any]:
        return model_info(self.model)

    def complete(self, prompt: Prompt, **params: Any) -> Completion:
        messages, call = self._prepare(prompt, params)
        key = None
        if self.cache is not None and call.get("temperature", 0) == 0:
            key = ResponseCache.key(self.model, messages, call)
            hit = self.cache.get(key)
            if hit is not None:
                return Completion(**{**hit, "cached": True})
        t = time.perf_counter()
        resp = self._call(messages, call, stream=False)
        latency = time.perf_counter() - t
        out = self._result(messages, call, _get(resp, "choices", 0, "message", "content", default=""),
                           _get(resp, "choices", 0, "finish_reason"), _get(resp, "usage"), latency)
        if key is not None:
            self.cache.put(key, self.model, {k: v for k, v in asdict(out).items() if k != "cached"})
        return out

    def stream(self, prompt: Prompt, **params: Any) -> Stream:
        """Provider chunks passed through unchanged (never cached)."""
        messages, call = self._prepare(prompt, params)
        t = time.perf_counter()
        chunks = self._call(messages, call, stream=True)
        return Stream(iter(chunks), lambda text, reason, usage:
                      self._result(messages, call, text, reason, usage, time.perf_counter() - t))

    # -------------------------------------------------- internals
    def _prepare(self, prompt: Prompt, params: dict[str, Any]) -> tuple[list[dict], dict[str, Any]]:
        cfg = self.config
        messages = to_messages(prompt)
        call = {"temperature": cfg.temperature, "max_tokens": cfg.max_tokens} | params
        counted = count_tokens(_text_of(messages), self.model)
        window = context_window(self.model)
        if cfg.check_window and window and counted + call["max_tokens"] > window:
            raise ContextWindowError(f"{counted} prompt + {call['max_tokens']} answer tokens "
                                     f"> {window} for {self.model}")
        if _is_claude(self.model):
            # current Claude models reject sampling parameters (400): default sampling,
            # responses cached so every answer is generated once. Haiku 5.5 accepts
            # thinking "disabled" (effort high or below), which keeps answers short like
            # the other targets.
            call.pop("temperature", None)
            if "haiku-5" in self.model.lower():
                call.setdefault("thinking", {"type": "disabled"})
        if _is_ollama(self.model) and "num_ctx" not in call:
            need = cfg.num_ctx or 1024 * math.ceil((counted * 1.1 + call["max_tokens"] + 256) / 1024)
            call["num_ctx"] = max(2048, need)
        return messages, call

    def _route(self) -> str:
        m = self.model
        return "ollama_chat/" + m.split("/", 1)[1] if m.lower().startswith("ollama/") else m

    def _call(self, messages: list[dict], call: dict[str, Any], *, stream: bool) -> Any:
        fn = self._completion_fn
        if fn is None:
            import litellm                                   # optional dependency [serve]
            _load_dotenv()
            fn = litellm.completion
        kwargs = dict(model=self._route(), messages=messages, timeout=self.config.timeout,
                      **self.config.extra, **call)
        if self.config.api_base:
            kwargs["api_base"] = self.config.api_base
        if stream:
            kwargs["stream"] = True
            kwargs["stream_options"] = {"include_usage": True}
        for attempt in range(self.config.retries + 1):
            try:
                return fn(**kwargs)
            except Exception as e:                          # noqa: BLE001 - filtered below
                if type(e).__name__ not in RETRYABLE or attempt == self.config.retries:
                    raise
                time.sleep(self.config.backoff * 2 ** attempt)

    def _result(self, messages, call, text, reason, usage, latency) -> Completion:
        counted = count_tokens(_text_of(messages), self.model)
        p_tok = _get(usage, "prompt_tokens")
        c_tok = _get(usage, "completion_tokens")
        price = price_per_token(self.model)
        cost = None
        if price is not None:
            cost = (p_tok if p_tok is not None else counted) * price.input_per_token
            if c_tok is not None and price.output_per_token is not None:
                cost += c_tok * price.output_per_token
        info = tokenizer_info(self.model)
        return Completion(
            model=self.model, text=text or "", finish_reason=reason,
            prompt_tokens=p_tok, completion_tokens=c_tok, counted_prompt_tokens=counted,
            latency=latency, cost=cost, exact=info.exact,
            truncated=p_tok is not None and p_tok < 0.9 * counted,
            params={k: v for k, v in call.items()})


_dotenv_loaded = False


def _load_dotenv() -> None:
    global _dotenv_loaded
    if not _dotenv_loaded:
        _dotenv_loaded = True
        try:
            from dotenv import load_dotenv
            load_dotenv()
        except ImportError:
            pass
