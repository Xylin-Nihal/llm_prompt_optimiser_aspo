# TokenWise / ASPO: Adaptive Semantic Prompt Optimization

TokenWise is model-agnostic middleware that cuts the number of tokens in an LLM prompt while keeping what the prompt asks for. ASPO is the framework behind it. It works in four steps:

1. Split the prompt into roles (instruction, context, question …) and mark the spans that must survive: negations, constraints, code, numbers, entities and so on.
2. Remove the least important words a small batch at a time, counting savings in the **target model's own tokens**.
3. Check every step with a validator: hard spans kept, question and format kept, meaning similar enough for the task, instructions still entailed.
4. On the first failed check, **restore the last passing version and stop**.

This is a final-year research project. [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md) is the source of truth for the design and every formula. [PROJECT_OVERVIEW.md](PROJECT_OVERVIEW.md) explains the project in plain words. [BACKLOG.md](BACKLOG.md) lists what is still open in each module. [result.md](result.md) collects every measured result so far and maps it to the paper's tables.

## Status

| Module | File | Status |
|---|---|---|
| M0 Tokenizer layer: T_M(P), prices, context window | `aspo/tokenizers.py` | ✅ |
| M1 Intake + segmenter: roles, hard/soft spans, removal units | `aspo/intake.py`, `aspo/segmenter.py`, `aspo/protected.py`, `aspo/types.py` | ✅ |
| M2 Intent & complexity analyzer: task type, complexity C | `aspo/analyzer.py` | ✅ v1 (rule-based) |
| M3 Pilot removal scorer: IDF, leave-one-out drift, random | `aspo/scorer.py` | ✅ |
| M4 Learned removal policy (REINFORCE) | `aspo/policy.py`, `training/` | ⏳ after the pilot |
| M5 Normalize + validate-and-stop removal loop | `aspo/optimizers.py` | ✅ |
| M6 Validator: H ∧ Q ∧ F ∧ cos ≥ τ(C) ∧ NLI | `aspo/validator.py` | ✅ |
| M7 Model adapter (LiteLLM): call any model, streaming, cache | `aspo/adapters.py` | ✅ |
| M8 Library call, OpenAI-compatible proxy, CLI, dashboard | `aspo/pipeline.py`, `server.py` | ⏳ **next** |

`optimize_prompt()` (M5) already runs the whole chain: intake, segmenter, analyzer, normalize, scorer, validator, final check. M7 sends the original or compressed prompt to the target model. M8 (one library call, proxy, CLI, dashboard) is still to come.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate                 # Windows (source .venv/bin/activate on Linux/macOS)
pip install -e ".[dev,tok,serve]"      # core + exact token counts + LiteLLM prices
pip install -e ".[nlp]"                # MiniLM + DeBERTa for the validator and the drift scorer
# GPU (optional): install the CUDA build of PyTorch first, e.g. for CUDA 12.8:
#   pip install torch --index-url https://download.pytorch.org/whl/cu128
pytest -m "not slow"                   # fast tests, fake models
pytest                                 # everything, including the tests that load the real models
```

After the models have been downloaded once, set `HF_HUB_OFFLINE=1`. This stops sentence-transformers from checking the Hugging Face hub on every start, which can add tens of seconds.

| Extra | Installs | Needed for |
|---|---|---|
| `tok` | tiktoken, tokenizers | exact token counts (otherwise an approximation, flagged `exact=False`) |
| `serve` | litellm | prices and context windows (bundled table, no network) |
| `nlp` | sentence-transformers (+ spaCy, optional) | validator S and N checks, drift scorer, better entity detection |
| `dev` | pytest | tests |

Llama-3.1 is a gated model on Hugging Face. To get exact Llama counts, accept its licence and set `HF_TOKEN`; until then its counts are approximated and flagged.

## Quick tour

One call runs everything:

```python
from aspo import optimize_prompt, OptimizerConfig

prompt = open("examples/rag_prompt.txt").read()
r = optimize_prompt(prompt, "gpt-4o-mini", config=OptimizerConfig(min_tokens=0))

r.output          # the optimized prompt (a messages list if the input was chat messages)
r.tokens_before, r.tokens_after, r.token_reduction, r.savings["usd_saved"]
r.stop_reason     # e.g. "validator:nli", "exhausted", "too_short", "target_reached"
r.steps           # per step: k, words removed, passed / failed check, cos and NLI values
```

The same from the command line:

```bash
python -m aspo.optimizers examples/rag_prompt.txt -m gpt-4o-mini --min-tokens 0
python -m aspo.optimizers examples/chat.json -m gpt-4o-mini -s drift --json
```

Or step by step, module by module:

```python
from aspo import (segment, analyze, check_intake, make_scorer, rank,
                  apply_removals, Validator, savings)

model = "gpt-4o-mini"
check_intake(prompt, model)           # M1: raises on an empty prompt; optimise=False if over the context window
sp = segment(prompt)                  # M1: segments, roles, hard/soft spans
a = analyze(sp)                       # M2: a.task (e.g. rag_qa), a.complexity in [0, 1]

ranked = rank(make_scorer(), sp)      # M3: removable units, least important first (IDF by default)
candidate = apply_removals(sp, [u.ref for u in ranked[:8]])   # {segment id: new text}

v = Validator()                       # M6 (loads MiniLM + DeBERTa lazily, GPU if available)
result = v.validate(sp, candidate, a) # result.passed, result.failed, per-check values
savings(prompt, sp.to_text(candidate), model)   # M0: tokens before/after, reduction, $ saved
```

### M0 Tokenizer layer

- `count_tokens(text, model)` gives T_M, the token count under the target model's tokenizer:
  - tiktoken for OpenAI models;
  - Hugging Face tokenizers for Llama-3.x and Qwen2/2.5;
  - for other models (Claude, Gemini, unknown), o200k counts times a calibration factor, flagged `exact=False`.
- Other functions:
  - `tokenizer_info(model)` says which tokenizer is used and whether the count is exact;
  - `price_per_token(model)` and `context_window(model)` come from LiteLLM's bundled table, and `ollama/*` models cost 0;
  - `savings(before, after, model)` returns the token reduction, compression ratio and $ saved.
- CLI: `python -m aspo.tokenizers examples/rag_prompt.txt -m gpt-4o-mini -m llama-3.1-8b`.

### M1 Intake and segmenter

- **Input:** a prompt string, or OpenAI-style chat `messages`.
- **Roles (11):** `system, instruction, context, example, question, format, code, data, history, tool_output, other`. They are decided by explicit structure (code fences, tags, headers, `Label:` lines), then few-shot patterns, then content rules, then position.
- **Protected span kinds (13):** `code, url, email, path, placeholder, quoted, date, number, entity, negation, constraint, format, interrogative`. `interrogative` (question phrases such as "how much", "which", "when", or the "Is" of a yes/no question) is detected in QUESTION segments only. `format` also covers brevity instructions ("Give a short answer.", "Answer briefly.", "Only give me the answer and nothing else."), added after the M7 answer probe.
- **Two tiers:**
  - **Hard** spans are never removed. They are NEGATION, CONSTRAINT, FORMAT, CODE, PLACEHOLDER and INTERROGATIVE spans anywhere, plus every span inside SYSTEM, INSTRUCTION, QUESTION, FORMAT, OTHER or CODE segments.
  - **Soft** spans are numbers, dates, entities, URLs, emails, paths and quotes inside context-like segments. Each soft span can only be removed whole, as one atomic unit.
- `Segment.removal_units()` lists what may be removed: every word that doesn't touch a hard span, with each soft span as one unit. Markdown structure at the start of a line (`###`, `-`, `*`, `1.`, `a)`, `>`, `---`, table pipes) is never removable, and neither are section labels (the segment header such as `### Context` or `Question:`, whole heading lines, and line-start labels of up to four words ending in a colon, like `Leaflet:`), so the layout survives. `Segment.text_without(units)` rebuilds the text without them.
- Rebuilding is exact: `sp.to_text()` (or `to_messages()`) returns the input byte for byte. `sp.to_text({seg_id: new_text})` swaps in new segment texts.
- **Intake:** an empty prompt raises `EmptyPromptError`. A prompt longer than the model's context window is passed through unoptimised (`optimise=False, reason="too_long"`).
- CLI: `python -m aspo examples/rag_prompt.txt` (table view), add `--json` for full JSON; `python -m aspo examples/chat.json` for chat messages.

### M2 Analyzer

- **Task types (10):** `qa, rag_qa, summarization, code, reasoning, extraction, classification, transformation, creative, chitchat`, each with a probability.
- **Complexity C ∈ [0, 1]** is a weighted sum of six factors: task, reasoning, constraints, length in T_M tokens, technical content and structure (formula 2).
- C sets the validator's similarity threshold, τ(C) = 0.80 + 0.15·C, so demanding prompts are compressed more cautiously.
- CLI: `python -m aspo.analyzer examples/rag_prompt.txt -m gpt-4o-mini`.

### M3 Pilot removal scorer

Every scorer returns one score per remaining removal unit; a higher score means the unit is kept longer. `rank()` sorts the units lowest first. **IDF is the default**: `make_scorer()` returns it, and `make_scorer("drift" | "drift-word" | "random")` builds the others for comparisons and baselines.

| Scorer | Formula | Cost (≈1,000 words, RTX 4050) |
|---|---|---|
| `IDFScorer()` (default) | (1a) in-prompt inverse sentence frequency; function words damped (φ = 0.3); words and sentences that share words with the question kept longer (β, γ); facts kept longer (σ) | ≈10 ms per step, no models |
| `DriftScorer(validator)` | (1)/(1b) α·leave-one-out drift + (1−α)·relevance to the question, at sentence level | ≈0.2–0.4 s per step |
| `DriftScorer(validator, granularity="word")` | exact (1) per unit | ≈1.5–2.8 s per step |
| `RandomScorer(seed)` | random-removal baseline | negligible |

The loop's state is just the set of removed units (`UnitRef = (segment id, index)`). `apply_removals(sp, removed)` rebuilds the texts from the original, so hard spans can never be damaged.

### M5 Normalize and removal loop

`optimize_prompt(prompt, model, scorer=None, validator=None, config=OptimizerConfig())`:

1. **Gates.**
   - An empty prompt raises an error.
   - A prompt longer than the model's context window is returned unchanged, with stop reason `too_long`.
   - A prompt shorter than `min_tokens` (default 200, formula 8) is also returned unchanged (`too_short`), because the saving isn't worth the overhead.
2. **Normalize (P → P₀, nothing meaningful removed).** None of these steps ever touch a protected span or a structure marker:
   - filler phrases are removed from instruction-type text ("Could you please summarize" → "Summarize", "I would like you to …", ", please", "Thanks in advance!");
   - runs of spaces are collapsed, line-end spaces stripped and blank lines limited to one, with indentation kept;
   - JSON in DATA segments is minified, but string values stay byte-identical;
   - CODE is never touched.

   P₀ is validated once. If it fails, only the whitespace edits are kept; if that fails too, the loop starts from the original.
3. **Removal loop (formulas 10 and 11).** Each step:
   - ranks the remaining units with the scorer (IDF by default);
   - removes the lowest k = max(1, ⌈5% of the remaining units⌉);
   - validates the result against the **original** prompt.

   On a failure it restores the last passing version and halves k (backoff). It stops when even a single unit fails, when nothing removable is left, or when `target_reduction` is reached.

   A question of up to 30 words (`small_question_words`) loses no words, because NLI can't tell "How much did Services contribute…" from "How Services contribute…". When the analyzer labels the task *reasoning* (math, logic), the question loses no words whatever its length (`frozen_question_tasks`), because in a word problem one small word can change the answer ("increased the value by 150%"). Any other longer question can shrink, but its question phrases ("how much", "which", "when") are hard spans. Facts the answer probably needs (validator check F) are never offered for removal. `on_unit_failure="skip"` makes the loop keep a failing unit and carry on instead of stopping. It compresses more but loses answer facts (see below), so it is off by default.
4. **Final check.** Hard spans and questions are checked again on the rebuilt output. If that fails, the original prompt is returned.

`OptimizerConfig` doubles as the set of ablation hooks:

| Setting | What it controls |
|---|---|
| `scorer` | which M3 scorer ranks the units |
| `batch_ratio`, `k` | batch size: a share of the remaining units, or a fixed number (the k sweep) |
| `validate_every` | f, how often the validator runs (the f sweep) |
| `backoff`, `max_backoffs`, `on_unit_failure`, `max_skips` | what happens after a failure |
| `min_tokens`, `max_steps`, `target_reduction` | gates and stopping points |
| `frozen_roles` | roles never touched, e.g. `{SYSTEM}` to keep provider prompt caching |
| `protect_roles` | roles that are normalized but never lose words (default: none) |
| `small_question_words` | QUESTION segments up to this many words lose no words (default 30) |
| `frozen_question_tasks` | analyzer tasks whose QUESTION segments lose no words at any length (default `{REASONING}`) |
| `normalize`, `fillers`, `json_minify`, `validate_normalized` | which normalize steps run, and whether P₀ is validated |

**Measured with `eval/loop_probe.py`** (8 prompts, each with the facts an answer needs; `python -m eval.loop_probe`):

| Config | TR | facts kept | prompts with all facts | validations |
|---|---|---|---|---|
| IDF plain, stop | 34.3% | 67.0% | 38% | 15.0 |
| IDF query-aware, stop | 34.0% | 85.4% | 75% | 14.9 |
| IDF query-aware, skip (cap 10), τ0 .80 / .85 / .90 | 51.9 / 44.1 / 37.6% | 45.9 / 62.6 / 72.5% | 0 / 12 / 38% | 31–38 |
| drift, stop | 36.1% | 84.4% | 62% | 17.9 |
| drift, skip (cap 10), τ0 .80 / .90 | 53.1 / 42.8% | 70.9 / 82.5% | 25 / 62% | 37–40 |
| random, skip (cap 10) | 52.1% | 51.3% | 0% | 42.1 |
| IDF query-aware + fact weight, skip (cap 3), τ0 .80 / .85 | 42.1 / 35.6% | 83.2 / 89.5% | 50 / 62% | 25–27 |
| **IDF query-aware + fact weight, stop (2026-12-03 default)** | **36.4%** | **87.5%** | **75%** | **19.1** |
| **+ check F, long questions shrink (default since 2026-12-08)** | **28.9%** | **93.8%** | **88%** | **15.4** |

**Measured on real benchmark prompts with `eval/real_probe.py`** (`python -m eval.real_probe [hotpotqa gsm8k longbench] [--n N] [--drift]`; samples cached in `data/`; no LLM is called, so "gold answer kept" means the answer string survived compression):

| Dataset (items, mean words) | Config | TR | gold answer kept | extra | fell back | s / prompt |
|---|---|---|---|---|---|---|
| HotpotQA distractor (50, ≈940) | **default 2026-12-08** | **23.4%** | **80%** | 94% supporting titles | 2% | 0.8 |
| | default 2026-12-03 | 28.9% | 76% | 93% | 0% | 0.6 |
| | plain IDF, no F | 48.7% | 56% | 73% | 0% | 0.6 |
| | random, F on | 20.3% | 84% | 89% | 4% | 0.4 |
| GSM8K 8-shot (50, ≈780) | **default 2026-12-08** (reasoning questions frozen) | **52.5%** | 100% (29) | **100% test problem kept** | 0% | 0.9 |
| | same, without the reasoning freeze | 52.8% | 100% | 10% | 0% | 0.9 |
| | default 2026-12-03 | 52.6% | 100% | 100% | 0% | 0.6 |
| | plain IDF, no F | 57.3% | 93% | 100% | 0% | 0.5 |
| | random, F on | 17.0% | 86% | 100% | 0% | 0.3 |
| LongBench MultiFieldQA-en (20, ≈4,500) | **default 2026-12-08** | **34.8%** | (2 items) | — | 5% | 12.7 |
| | default 2026-12-03 | 41.6% | (2) | — | 0% | 13.6 |
| | plain IDF, no F | 32.4% | (2) | — | 0% | 6.0 |
| | random, F on | 6.8% | (2) | — | 5% | 3.4 |

### M6 Validator

A candidate passes (formula 9) only if all five checks hold. The cheapest checks run first, and validation stops at the first failure:

- **H:** every hard span is still there, verbatim and in order.
- **Q:** no QUESTION or FORMAT segment has been removed entirely.
- **F:** every *related fact* is still there, verbatim and in order. A related fact is a soft span (number, date, entity, URL …) in a sentence that shares a content word with the question or instruction. S alone could not see a lost fact (cos stays ≈ 0.95), so this check was added on 2026-12-08.
- **S:** cos(e(P), e(P′)) ≥ τ(C). The embedding e is a chunked, length-weighted mean of all-MiniLM-L6-v2 vectors, so long prompts aren't truncated.
- **N:** every changed instruction-type segment is entailed in both directions by `cross-encoder/nli-deberta-v3-small`, with p ≥ 0.05.
  - The 0.05 threshold comes from `eval/nli_probe.py`: on 48 labelled edits it let through 88% of meaning-preserving edits and 0% of meaning-losing ones. At 0.8 it let through only 46% of the meaning-preserving edits.
  - Rewriting instructions as statements before scoring was also tested, and performed worse.

Other entry points:
- `gate()` = H ∧ Q ∧ F ∧ S, the reward gate for training M4.
- `final_check()` re-checks H and Q on the rebuilt output.
- Every check can be switched off for ablations.
- Measured speed (RTX 4050, warm): H and Q < 0.1 ms, S ≈ 40–50 ms per step, N ≈ 100 ms per changed instruction segment. Loading the models the first time takes ≈2 s (MiniLM) and ≈10 s (DeBERTa).

### M7 Model adapter

```python
from aspo.adapters import ModelAdapter, AdapterConfig
llm = ModelAdapter("ollama/qwen2.5:7b")          # or "gpt-4o-mini", "anthropic/…" (LiteLLM names)
c = llm.complete(result.output, max_tokens=64)   # a string or chat messages
c.text, c.prompt_tokens, c.counted_prompt_tokens, c.latency, c.cost
for chunk in (s := llm.stream("Hi")): ...        # provider chunks, unchanged; then s.completion
```

- The same model string drives M0, so T_M, prices and the context window always belong to the model actually called. A prompt that doesn't fit raises `ContextWindowError` before any call.
- `Completion.token_overhead` = the provider's prompt-token count − our count (chat-template tokens). `truncated` flags a provider count clearly below ours.
- Ollama models are called through `ollama_chat/` with `num_ctx` sized to the prompt; otherwise Ollama silently cuts long prompts.
- Retries with backoff on rate limits and timeouts. API keys come from the environment or `.env` and are never logged.
- **Cache:** off by default (nothing is stored). `AdapterConfig(cache_path=...)` caches temperature-0 responses in SQLite; the eval scripts always use `results/cache/responses.sqlite`.
- Synchronous only for now; async comes with the M8 proxy.

**Answer probe** (`python -m eval.answer_probe -m ollama/qwen2.5:7b [gsm8k hotpotqa longbench] [--n 10] [-v]`): sends the original and the compressed prompts of the cached samples to the model and scores GSM8K exact match and HotpotQA / LongBench F1, plus "gold contained" (the answer occurs in the reply). Results go to `results/answer_probe_<model>.json`.

First numbers (10 items per dataset, so indicative only):

| Model | Dataset | Config | TR | quality P → P′ | +/− items | gold contained P → P′ | reply words P → P′ |
|---|---|---|---|---|---|---|---|
| Qwen2.5-7B | HotpotQA (F1) | default | 22.1% | 42.4 → 11.4 | 0/8 | 90 → 80% | 12 → 26 |
| | | no check F | 26.4% | 42.4 → 10.8 | 0/8 | 90 → 80% | 12 → 26 |
| | LongBench (F1) | default | 32.4% | 44.9 → 34.7 | 4/3 | 30 → 0% | 17 → 14 |
| | | no check F | 35.4% | 44.9 → 34.6 | 1/6 | 30 → 0% | 17 → 15 |
| | GSM8K (EM) | **default** | **48.5%** | **100 → 100** | 0/0 | | |
| | | no reasoning freeze | 48.8% | 100 → **70** | 0/3 | | |
| | | exemplars kept | 0.9% | 100 → 100 | 0/0 | | |
| Llama-3.1-8B | HotpotQA (F1) | default | 23.6% | 73.3 → 26.0 | 2/7 | 80 → 100% | 2 → 17 |
| | | no check F | 28.2% | 73.3 → 23.1 | 1/7 | 80 → 90% | 2 → 18 |
| | LongBench (F1) | **default** | 32.8% | 55.8 → **46.1** | 2/4 | 30 → 10% | 11 → 11 |
| | | no check F | 35.5% | 55.8 → **33.7** | 1/6 | 30 → 0% | 11 → 10 |
| | GSM8K (EM) | default | 52.5% | 70 → 80 | 1/0 | | |
| | | no reasoning freeze | 52.8% | 70 → 80 | 3/2 | | |
| | | exemplars kept | 0.9% | 70 → 80 | 1/0 | | |

What they show: the reasoning freeze matters (Qwen GSM8K 100% vs 70% without it); compressed few-shot examples cost nothing here; check F protects LongBench answers (Llama F1 −9.7 vs −22.1 points without it). The HotpotQA F1 drop came from a defect, since fixed: "Give a short answer." was compressed to "short", so the models answered in full sentences. The right answer was still in the reply (80 → 100% contained for Llama), but F1 punishes the length. Brevity instructions are now protected FORMAT spans (see M1 above).

## Repository layout

```
aspo/
  types.py lexicon.py           shared data types, word lists
  tokenizers.py                 M0
  intake.py segmenter.py protected.py   M1
  analyzer.py                   M2
  scorer.py                     M3
  optimizers.py                 M5 (normalize + removal loop, CLI)
  validator.py                  M6
  adapters.py                   M7 (LiteLLM calls, streaming, response cache)
  __main__.py                   segmenter CLI (becomes the main CLI in M8)
eval/nli_probe.py               NLI threshold experiment (M6 decision)
eval/loop_probe.py              loop configurations vs answer-fact retention (M5 decisions)
eval/datasets.py                HotpotQA / LongBench / GSM8K samples (cached in data/)
eval/real_probe.py              the loop on real benchmark prompts (pre-M7 check)
eval/answer_probe.py            original vs compressed answers from a real model (M7)
data/                           the cached samples (raw downloads in data/raw/, git-ignored)
examples/                       rag_prompt.txt, chat.json
tests/                          one test file per module (489 tests; `slow` = real models)
IMPLEMENTATION_PLAN.md          design, formulas, progress log (source of truth)
PROJECT_OVERVIEW.md             plain-language explanation of the project
BACKLOG.md                      open work and limitations per module
result.md                       all results so far, mapped to the paper's tables
```

## Known limitations (so far)

- Role and span detection are rule-based and English-only. A constraint phrased in an unusual way can be missed, and a missed span is not protected.
- Token counts for Claude and Gemini are approximations until they are calibrated against the providers' counting endpoints.
- The validator is a proxy for answer quality, not a guarantee.
- The validator can't tell when an answer fact is removed. With the default settings, 87.5% of the needed facts survive on the loop probe; multi-word answers can still lose an inner word.
- See [BACKLOG.md](BACKLOG.md) for the full list, module by module.
