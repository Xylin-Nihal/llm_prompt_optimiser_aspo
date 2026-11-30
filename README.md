# TokenWise / ASPO: Adaptive Semantic Prompt Optimization

TokenWise is model-agnostic middleware that cuts the number of tokens in an LLM prompt while keeping what the prompt asks for. ASPO is the framework behind it. It works in four steps:

1. Split the prompt into roles (instruction, context, question …) and mark the spans that must survive: negations, constraints, code, numbers, entities and so on.
2. Remove the least important words a small batch at a time, counting savings in the **target model's own tokens**.
3. Check every step with a validator: hard spans kept, question and format kept, meaning similar enough for the task, instructions still entailed.
4. On the first failed check, **restore the last passing version and stop**.

This is a final-year research project. [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md) is the source of truth for the design and every formula. [PROJECT_OVERVIEW.md](PROJECT_OVERVIEW.md) explains the project in plain words. [BACKLOG.md](BACKLOG.md) lists what is still open in each module.

## Status

| Module | File | Status |
|---|---|---|
| M0 Tokenizer layer: T_M(P), prices, context window | `aspo/tokenizers.py` | ✅ |
| M1 Intake + segmenter: roles, hard/soft spans, removal units | `aspo/intake.py`, `aspo/segmenter.py`, `aspo/protected.py`, `aspo/types.py` | ✅ |
| M2 Intent & complexity analyzer: task type, complexity C | `aspo/analyzer.py` | ✅ v1 (rule-based) |
| M3 Pilot removal scorer: IDF, leave-one-out drift, random | `aspo/scorer.py` | ✅ |
| M4 Learned removal policy (REINFORCE) | `aspo/policy.py`, `training/` | ⏳ after the pilot |
| M5 Normalize + validate-and-stop removal loop | `aspo/optimizers.py` | ⏳ **next** |
| M6 Validator: H ∧ Q ∧ cos ≥ τ(C) ∧ NLI | `aspo/validator.py` | ✅ |
| M7 Model adapter (LiteLLM) | `aspo/adapters.py` | ⏳ |
| M8 Library call, OpenAI-compatible proxy, CLI, dashboard | `aspo/pipeline.py`, `server.py` | ⏳ |

There is no single `optimize()` call yet. The loop (M5) and the pipeline (M8) will connect the modules. Today each module can be used, and tested, on its own.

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

| Extra | Installs | Needed for |
|---|---|---|
| `tok` | tiktoken, tokenizers | exact token counts (otherwise an approximation, flagged `exact=False`) |
| `serve` | litellm | prices and context windows (bundled table, no network) |
| `nlp` | sentence-transformers (+ spaCy, optional) | validator S and N checks, drift scorer, better entity detection |
| `dev` | pytest | tests |

Llama-3.1 is a gated model on Hugging Face. To get exact Llama counts, accept its licence and set `HF_TOKEN`; until then its counts are approximated and flagged.

## Quick tour

```python
from aspo import (segment, analyze, check_intake, IDFScorer, DriftScorer, rank,
                  apply_removals, Validator, savings)

prompt = open("examples/rag_prompt.txt").read()
model = "gpt-4o-mini"

check_intake(prompt, model)           # M1: raises on an empty prompt; optimise=False if over the context window
sp = segment(prompt)                  # M1: segments, roles, hard/soft spans
a = analyze(sp)                       # M2: a.task (e.g. rag_qa), a.complexity in [0, 1]

ranked = rank(IDFScorer(), sp)        # M3: removable units, least important first
removed = [u.ref for u in ranked[:8]]
candidate = apply_removals(sp, removed)   # {segment id: new text}

v = Validator()                       # M6 (loads MiniLM + DeBERTa lazily, GPU if available)
result = v.validate(sp, candidate, a) # result.passed, result.failed, per-check values
new_prompt = sp.to_text(candidate)

savings(prompt, new_prompt, model)    # M0: tokens before/after, reduction, $ saved
```

The M5 loop will repeat the last four steps (rank, remove a batch of k units, validate) until a check fails, and then return the last version that passed.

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
- **Protected span kinds (12):** `code, url, email, path, placeholder, quoted, date, number, entity, negation, constraint, format`.
- **Two tiers:**
  - **Hard** spans are never removed. They are NEGATION, CONSTRAINT, FORMAT, CODE and PLACEHOLDER spans anywhere, plus every span inside SYSTEM, INSTRUCTION, QUESTION, FORMAT, OTHER or CODE segments.
  - **Soft** spans are numbers, dates, entities, URLs, emails, paths and quotes inside context-like segments. Each soft span can only be removed whole, as one atomic unit.
- `Segment.removal_units()` lists what may be removed: every word that doesn't touch a hard span, with each soft span as one unit. Markdown structure at the start of a line (`###`, `-`, `*`, `1.`, `a)`, `>`, `---`, table pipes) is never removable, so the layout survives. `Segment.text_without(units)` rebuilds the text without them.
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
| `IDFScorer()` | (1a) in-prompt inverse sentence frequency, with function words damped (φ = 0.3) | ≈10 ms per step, no models |
| `DriftScorer(validator)` | (1)/(1b) α·leave-one-out drift + (1−α)·relevance to the question, at sentence level | ≈0.2–0.4 s per step |
| `DriftScorer(validator, granularity="word")` | exact (1) per unit | ≈1.5–2.8 s per step |
| `RandomScorer(seed)` | random-removal baseline | negligible |

The loop's state is just the set of removed units (`UnitRef = (segment id, index)`). `apply_removals(sp, removed)` rebuilds the texts from the original, so hard spans can never be damaged.

### M6 Validator

A candidate passes (formula 9) only if all four checks hold. The cheapest checks run first, and validation stops at the first failure:

- **H:** every hard span is still there, verbatim and in order.
- **Q:** no QUESTION or FORMAT segment has been removed entirely.
- **S:** cos(e(P), e(P′)) ≥ τ(C). The embedding e is a chunked, length-weighted mean of all-MiniLM-L6-v2 vectors, so long prompts aren't truncated.
- **N:** every changed instruction-type segment is entailed in both directions by `cross-encoder/nli-deberta-v3-small`, with p ≥ 0.05.
  - The 0.05 threshold comes from `eval/nli_probe.py`: on 48 labelled edits it let through 88% of meaning-preserving edits and 0% of meaning-losing ones. At 0.8 it let through only 46% of the meaning-preserving edits.
  - Rewriting instructions as statements before scoring was also tested, and performed worse.

Other entry points:
- `gate()` = H ∧ Q ∧ S, the reward gate for training M4.
- `final_check()` re-checks H and Q on the rebuilt output.
- Every check can be switched off for ablations.
- Measured speed (RTX 4050, warm): H and Q < 0.1 ms, S ≈ 40–50 ms per step, N ≈ 100 ms per changed instruction segment. Loading the models the first time takes ≈2 s (MiniLM) and ≈10 s (DeBERTa).

## Repository layout

```
aspo/
  types.py lexicon.py           shared data types, word lists
  tokenizers.py                 M0
  intake.py segmenter.py protected.py   M1
  analyzer.py                   M2
  scorer.py                     M3
  validator.py                  M6
  __main__.py                   segmenter CLI (becomes the main CLI in M8)
eval/nli_probe.py               NLI threshold experiment (M6 decision)
examples/                       rag_prompt.txt, chat.json
tests/                          one test file per module (381 tests; `slow` = real models)
IMPLEMENTATION_PLAN.md          design, formulas, progress log (source of truth)
PROJECT_OVERVIEW.md             plain-language explanation of the project
BACKLOG.md                      open work and limitations per module
```

## Known limitations (so far)

- Role and span detection are rule-based and English-only. A constraint phrased in an unusual way can be missed, and a missed span is not protected.
- Token counts for Claude and Gemini are approximations until they are calibrated against the providers' counting endpoints.
- The validator is a proxy for answer quality, not a guarantee.
- See [BACKLOG.md](BACKLOG.md) for the full list, module by module.
