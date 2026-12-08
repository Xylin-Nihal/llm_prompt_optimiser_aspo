# ASPO Backlog: what is left in each module

This file lists the work still open in each module, and the known limitations. The plan is to build an MVP first and then come back here.

The **MVP** is the roadmap's "usable v1" (weeks 8–9 in [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md) §9). Every module M0–M8 exists in a basic working form, and an OpenAI SDK pointed at the proxy works end to end.

How to read this file:

- **[MVP]** — needed for the MVP to work correctly. Do it while building, not afterwards.
- **[post-MVP]** — finish once the MVP runs.
- **[paper]** — needed only for the evaluation or the paper text.
- **Limitation** — a known weakness. Fix it, or state it in the paper.

Tick the boxes as items are done, and add new items as modules are built.

*Last updated: 2026-12-08 · built: M0, M1 (incl. tiers + intake + question phrases + section labels), M2 v1, M3 pilot scorer, M5 normalize + loop, M6 (incl. NLI decision + check F), real-data probe · M7 adapter + answer probe · next: M8 · tests: 489 (482 fast + 7 slow)*

**MVP progress:** M0 ✅ · M1 ✅ · M2 ✅ v1 · M3 ✅ · M4 (not needed for the MVP) · M5 ✅ · M6 ✅ · M7 ✅ · M8 ⏳

---

## M0 — Tokenizer layer `aspo/tokenizers.py` ✅

**Open work**

- [ ] **[MVP]** Get exact Llama-3.1 counts. Accept the licence for `meta-llama/Llama-3.1-8B-Instruct` on Hugging Face, then set `HF_TOKEN`. Until then, Llama counts are approximated, flagged `exact=False`. Llama is one of the three target models, so this has to be fixed before any results are produced.
- [ ] **[post-MVP]** Calibrate the Claude and Gemini approximations with `calibrate()`. Steps:
  1. Collect about 100 prompts that cover English, code, JSON and non-English text.
  2. Get exact counts from Anthropic `messages.count_tokens` and Gemini `countTokens`.
  3. Fit the factor and record it, with its error, in the results.
- [ ] **[post-MVP]** Optional: a `register_tokenizer` backend that calls a provider's counting endpoint directly, for exact Claude and Gemini counts. Use it for evaluation only, never inside the loop, because it costs a network call per count.
- [ ] **[post-MVP]** `count_messages(messages, model)`: count with chat-template overhead, for absolute per-request cost. Savings do not need it, because the overhead cancels out.
- [ ] **[post-MVP]** Wire the cache-read price (`ModelPrice.cache_read_per_token`) into the `prefix_freeze` cost estimate (RQ5).
- [ ] **[paper]** Pin the LiteLLM version used for the reported prices, and state the price date in the paper.

**Limitations**

- Approximated counts (Claude, Gemini, unknown models) are o200k_base × a factor, not the real tokenizer. Calibrate the factor, or report the error.
- Counts cover raw text only, with no BOS token and no chat-template tokens.
- A GPT-like model name that tiktoken does not know is assumed to use o200k_base, and is flagged.
- The HF tokenizer is downloaded on first use (network, cached locally afterwards). The repo mapping covers only Llama-3.x and Qwen2/2.5; other open models fall back to the approximation.
- `import litellm` takes about 6 s. It happens lazily, on the first price lookup.

---

## M1 — Intake + Segmenter `aspo/segmenter.py`, `aspo/protected.py` ✅

**Open work**

- [x] **Two-tier protection mapping** (done 2026-11-26). `Tier` on every `ProtectedSpan`, `span_tier(kind, role)`, `Segment.hard_spans / soft_spans / is_hard() / removal_units()`. OTHER segments count as hard. A soft span that overlaps a hard span is promoted to hard.
- [x] **Intake checks** (done 2026-11-26, `aspo/intake.py`). Empty prompts raise `EmptyPromptError`. A prompt longer than the model's context window (or `max_tokens`) returns `optimise=False, reason="too_long"` and is sent unchanged.
- [x] **Line-start structure markers are non-removable** (done 2026-11-30). `Segment.structure_markers()` finds Markdown header marks (`#`–`######`), bullets (`-` `*` `+` `•`), list numbers and letters (`1.` `2)` `(3)` `a.` `b)` `(c)`), quote marks (`>`), rules (`---`) and table pipes (`|`, `|---|`) at the start of a line (after indentation or other markers). `removal_units()` leaves them out, and a soft span that touches one is kept whole. They are *not* hard spans, so they do not count toward the analyzer's constraint factor; they cannot be lost because the loop always rebuilds text from the original.
- [x] **Section labels are always kept** (decided 2026-12-08). `Segment.section_labels()`: the segment header (`text[:body_start]`, e.g. "### Context", "Question: "), every Markdown heading line in full, and a line-start label of at most four words ending in a colon ("Leaflet:", "Customer message:"). Left out of `removal_units()` like structure markers; not hard spans.
- [x] **Question phrases are hard spans** (decided 2026-12-08). New span kind `INTERROGATIVE`, detected in QUESTION segments only: wh-phrases ("how much/many/long/often…", "what kind of", "what", "which", "who", "when", "where", "why", "how", "whether") and the auxiliary that opens a yes/no question ("Is …?", "Did …?"). Always hard; not counted as technical content by the analyzer.
- [x] **Brevity instructions are FORMAT spans** (decided 2026-12-08, option (a); found by the M7 answer probe). "Answer … Give a short answer." (a FORMAT segment) has no protected span, so the loop cut it to "short"; NLI scored that 0.96 both ways. Both models then answered in sentences (HotpotQA F1 73 → 26 for Llama, while the answer was still in the reply). Fixed with new FORMAT cues: "short/brief/concise/succinct/terse/one-word answer|response|reply|summary|sentence|phrase|explanation", "briefly", "concisely", "succinctly", "in brief", "keep it short/brief/concise", "a few / a single word(s)", "(just|only) (give me) (the) (final) answer", "nothing else". Like every FORMAT cue they cover their sentence and are hard; they are detected in instruction-type segments only. Rejected: freezing short FORMAT segments (b).
- [ ] **[MVP]** The rest of an instruction can still lose its verb: HotpotQA's "Answer the question using the paragraphs below." became "question paragraphs below." (NLI passed it). Watch the full answer probe; if it hurts, protect the leading imperative verb of INSTRUCTION/FORMAT sentences.
- [ ] **[post-MVP]** Simple language check. Non-English prompts get the "safe" preset, which removes filler only.
- [ ] **[post-MVP]** Install spaCy plus `en_core_web_sm` in `.venv` and re-run the tests with NER on. Today, entities come from rules only.
- [ ] **[paper]** Measure segmenter role accuracy on a small hand-labelled set. Optional, but it backs the "role-aware" claim.

**Limitations**

- Role assignment and span detection are rule-based and English-only (the lexicon and regexes).
- Without spaCy, ENTITY detection is weaker: capitalised-phrase rules only.
- Constraint and format detection depends on cue words. An unusual phrasing of a constraint can be missed, and a missed hard span is not protected.
- Negation spans protect the whole clause, so entities and numbers inside a negated sentence in a document become hard. This is safe, but lowers compression on negation-heavy documents.
- The label rule (≤ 4 words + colon at a line start) also keeps short clauses such as "Tim said:" or "The plan worked well:". Harmless, slightly lowers compression.
- A line that starts with a capital letter plus a full stop ("A. Smith wrote …") is read as a lettered list marker, so that initial is kept. Harmless, but slightly lowers compression.
- Structure markers are not checked by the validator's H check (they are not hard spans); they are safe only because removal always goes through `removal_units()`. A future rewrite step (M5.3) must respect them too.
- Intake counts text only (no chat-template tokens, no images), so a prompt just under the context window can still be rejected by the provider.
- If a model's context window is not in LiteLLM's table, the length is not checked; `notes` says so.

---

## M2 — Intent & Complexity Analyzer `aspo/analyzer.py` ✅ v1

**Open work**

- [x] Length factor in T_M tokens (done 2026-11-25, `AnalyzerConfig.target_model`).
- [x] Pass the target model from the pipeline (done 2026-12-02: `optimize_prompt()` builds the analyzer with `target_model=model`; chat prompts are counted per source).
- [ ] **[post-MVP]** Prototype-embedding scorer, formula (2b):
  - 5–10 prototype prompts per task, embedded with `all-MiniLM-L6-v2`;
  - the cosine to each task centroid is added to the rule logits;
  - optional dependency, falling back to rules only.
- [ ] **[paper]** 400-prompt evaluation set from LMSYS-Chat-1M or ShareGPT, labelled independently by two people (`data/analyzer_labels.csv`). Report Cohen's κ and macro-F1, rules-only vs rules + prototypes.
- [ ] **[post-MVP]** Re-tune the complexity weights and `long_prompt_tokens` (5,000) on the validation split. They are hand-set today.

**Limitations**

- v1 uses hand-weighted cues, not learned weights. Accuracy has not been measured yet (it needs the 400-prompt set).
- English-only cue lexicon.
- The complexity score C sets the validator threshold τ(C), so analyzer errors flow into validator strictness.

---

## M3 — Pilot removal scorer `aspo/scorer.py` ✅

Built 2026-11-27: `IDFScorer` (formula 1a), `DriftScorer` (formulas 1 and 1b, sentence or word level), `RandomScorer` (baseline), plus `rank()`, `removal_units()`, `apply_removals()` and `Segment.text_without()`. Every scorer respects hard spans (they are never units) and atomic soft spans (one unit each).

**Open work**

- [x] Both variants (IDF and leave-one-out drift) implemented, plus a random baseline.
- [x] **Default scorer: IDF** (decided 2026-11-30). `make_scorer(name=None)` returns `IDFScorer()`; `make_scorer("drift" | "drift-word" | "random")` builds the others, which stay for the pilot comparison, baselines and ablations. The M5 loop will take a `scorer=` argument and fall back to the default.
- [ ] **[paper]** Compare IDF vs drift-sentence vs drift-word vs random inside the loop (compression at equal validator pass, and answer quality). This is the "pilot loop without the learned policy" baseline.
- [ ] **[post-MVP]** Tune α (0.5), φ (0.3), β, γ and σ (1.0 each) on the validation split.
- [ ] **[post-MVP]** Speed up drift: score only the sentences that changed since the last step, or move the vector maths to numpy/torch (the per-candidate mean is pure Python today).

**Limitations**

- IDF is computed inside the prompt only (no corpus statistics). On a short prompt most words occur once, so the function-word list decides the order; a topic word repeated in many sentences scores low and may be removed early (the validator has to catch it).
- The function-word list and the sentence splitter (break after `.` `!` `?` + space, and at newlines) are English-only.
- **IDF removed question-relevant facts** (found 2026-12-02): in-prompt IDF scores repeated words low, and words shared by the question and the context repeat by definition. **Fixed 2026-12-03** with the query term (β), the sentence term (γ) and the fact weight (σ). Still lexical: "YoY" does not match "year over year"; only drift's embedding relevance links them.
- Drift-word embeds single words with MiniLM, so its relevance term is weak; it is also slow (≈1.5–2.8 s per step on ~1,000 words).
- Each drift term is scaled by its maximum over the candidates (x / max x). This departs from the plain formula (1), and is stated as such in §6 of the plan.

` inside a merged gap only when it keeps one of the original runs; mixed line endings are not otherwise changed.

---

## M4 — Learned removal policy `aspo/policy.py`, `training/` ⏳

**MVP scope:** can be left out of the MVP. The loop runs with the M3 scorer. Plan order: the pilot comes first, then the go / no-go decision, then the policy.

**Open work**

- [ ] **[post-MVP]** Start from LLMLingua-2 mBERT-base. Average subword scores per word, force hard-span words to keep, and score each soft span as one unit.
- [ ] **[post-MVP]** One-shot REINFORCE training, with the reward gate H ∧ Q ∧ cos ≥ τ(C). Develop on the laptop; run full training on Kaggle.
- [ ] **[paper]** Reward-weight grid on the validation split. Comparison with the pilot scorer. Tokenizer transfer test (RQ2).
- [ ] **[post-MVP]** Optional XLM-RoBERTa-large run.

**Limitation to state:** the policy is trained one-shot but run iteratively.

---

## M5 — Normalize and removal loop `aspo/optimizers.py` ✅

Built 2026-12-02: `normalize()` (M5.1) and `optimize_prompt()` (M5.2) with backoff, P0 validation and fallback, the T_min gate, `frozen_roles`, `target_reduction`, fixed k or 5% batches, f > 1, a final check with fallback to the original, a full report and a CLI.

**Open work**

- [x] **Single-unit failure: stop (default), skip optional** (decided 2026-12-03 with `eval/loop_probe.py`). Skip was tried as asked: it always traded answer facts for compression (best: 83–90% facts kept, 50–62% of prompts complete), because the validator cannot see a lost fact. Kept as `on_unit_failure="skip"`, `max_skips=3`.
- [x] **IDF fixed: query-aware + fact weight** (2026-12-03). Facts kept 67% → 87.5%, complete prompts 38% → 75%, TR 34% → 36%. Formula (1a) revised in the plan.
- [x] **Question words are never removed** (`protect_roles={QUESTION}`, 2026-12-03): NLI cannot judge question edits. **Replaced 2026-12-08:** a QUESTION segment of ≤ 30 words (`small_question_words`) loses no words; a longer one can shrink but keeps its question phrases (INTERROGATIVE hard spans, M1). `protect_roles` now defaults to empty.
- [x] **Reasoning questions are frozen at any length** (decided 2026-12-08 after the real-data probe, option B). `frozen_question_tasks = {REASONING}`: when M2 labels the task reasoning, QUESTION segments lose no words. GSM8K problems (median 47 words) were losing small words that change the answer ("increased value house 150%"); now 100% are kept intact, for 0.3 points of TR (52.8% → 52.5%).
- [ ] **[paper]** With M7: GSM8K accuracy with and without the reasoning freeze, and with the few-shot exemplars compressed vs kept (the exemplars are still cut to keywords, ≈53% TR).
- [ ] **[post-MVP]** If M2 mislabels a math prompt (not reasoning), the 30-word rule applies and the problem can shrink. Measure M2's reasoning recall on the analyzer evaluation set.
- [x] **Stop confirmed as the default** (2026-12-08).
- [x] **Related facts are never removed** (2026-12-08): units overlapping a related fact (validator check F) are left out of the ranking, so the loop never spends a validation on them.
- [x] **Real-data check before M7** (2026-12-08): `eval/real_probe.py` on HotpotQA, LongBench MultiFieldQA-en and GSM8K 8-shot (see the progress log in the plan).
- [ ] **[paper]** Re-run the real-data probe on the validation split, with answer accuracy from the target LLM (needs M7).
- [ ] **[post-MVP]** Multi-word answers can lose an inner word ("three times a day" → "three times day"). Options: treat frequency/duration phrases as soft spans in M1, or score n-grams that occur in the query's answer sentence together.
- [ ] **[paper]** Batch-size sweep k ∈ {1, 4, 16, 64} and the 5% default. Validator-frequency sweep f ∈ {1, 2, 4, 8}.
- [ ] **[paper]** Measure how often a later step would have passed after the first failure (the stop-point assumption, formula (11)), with and without backoff.
- [ ] **[paper]** Measure how often normalize falls back (full → whitespace → none) and what the filler list alone saves.
- [ ] **[post-MVP]** Extend the filler list from real prompts (LMSYS / ShareGPT), and add a "safe" preset (normalize only) for non-English prompts (see M1).
- [ ] **[post-MVP]** Optional lexical rewrite (M5.3), as a separate ablation. It must also respect structure markers.

**Limitations**

- The stop-point assumption is not guaranteed; backoff reduces its cost but does not remove it.
- Filler removal is English-only and regex-based. Removing "Could you" leaves the question mark ("Summarize the report?"), which is harmless for LLMs.
- Whitespace is not normalized inside DATA segments (CSV/TSV and aligned tables depend on it), except by JSON minify. YAML and Python are never touched.
- Token counts in the report are text-only (no chat-template overhead), as everywhere else.
- Cold start (model loading, the Hugging Face hub check, `import litellm`) can take tens of seconds. The proxy must load once at start-up; `HF_HUB_OFFLINE=1` avoids the hub check.

---

## M6 — Validator `aspo/validator.py` ✅

**Open work**

- [x] **NLI check decision** (done 2026-11-27, `eval/nli_probe.py`). Raw text, threshold lowered from 0.8 to **0.05**. On 48 labelled deletion edits: 88% of meaning-preserving edits pass and 0% of meaning-losing ones (at 0.8: 46% / 0%). Rewriting instructions as statements was tested with three templates and was worse at every threshold, so it was rejected. Details in IMPLEMENTATION_PLAN.md progress log.
- [ ] **[paper]** Re-tune the NLI threshold on the validation split with real loop candidates; the 0.05 comes from a 48-pair set we wrote ourselves. Optionally compare `nli-deberta-v3-base`.
- [ ] **[post-MVP]** Speed up S. About 40–50 ms per step comes mostly from one MiniLM call per changed chunk; batch the candidates of several steps, or move the vector maths to numpy or torch.
- [ ] **[paper]** Validator precision and recall against human labels. Validator on vs off. Cosine-only vs cosine + NLI. Frequency sweep f ∈ {1, 2, 4, 8}.
- [ ] **[post-MVP]** Tune τ0 and τ1 on the validation split.
- [x] **Check F: related facts kept** (decided 2026-12-08). A soft span in a sentence that shares a content word (5-letter stem) with the QUESTION or INSTRUCTION text must stay verbatim and in order. Runs after Q, before S; part of `gate()` and switchable (`check_facts`). On `eval/loop_probe.py`: facts kept 87.5% → 93.8%, prompts with all facts 75% → 88%, TR 35.6% → 28.9%.

**Limitations**

- The validator is a proxy for answer quality, not a guarantee.
- F is lexical: a fact is "related" only if its sentence shares a word stem with the query ("YoY" ≠ "year over year"), and an answer that is not a soft span (a plain noun phrase like "a minor basilica", or "three times a day") is not covered.
- **Found in the M5 loop (2026-12-02):** at τ(C) = 0.86, S passed a candidate that had lost the two figures the question asks about (cos 0.95), and N (threshold 0.05) passed "How much did Services contribute …" → "How Services contribute …" (0.12). Question segments were not in the 48-pair NLI probe; extend the probe with question edits and fact deletions.
- DeBERTa-small's entailment probabilities are poorly calibrated on imperatives: a harmless deletion can score 0.01. The low threshold (0.05) works because meaning-losing deletions score near 0.000, but about 1 in 8 harmless instruction edits is still rejected (conservative).
- DeBERTa reads at most 512 tokens, so a very long instruction segment is only partly checked.
- H checks that each hard span appears verbatim and in order inside its segment. It does not check that the hard span still sits next to the same words.
- Soft-span retention is measured by substring match, so the same text appearing elsewhere in the segment can count as "kept".
- The chunked-mean embedding is a design choice (all-MiniLM-L6-v2 truncates at 256 word pieces). State it in the paper's formula for e(·).
- Cold start: MiniLM takes about 2 s and DeBERTa about 10 s to load on first use. Load them once per process (proxy start-up).

---

## M7 — Model adapter `aspo/adapters.py` ✅

Built 2026-12-08: `ModelAdapter.complete()` / `stream()` over LiteLLM, `model_info()` from M0, a context-window check before calling, retries with backoff, provider-vs-M0 token counts, an opt-in SQLite response cache (temperature 0), Ollama routed through `ollama_chat/` with `num_ctx` sized per prompt. Answer scoring in `eval/answer_probe.py`. Target models pulled: `ollama/qwen2.5:7b`, `ollama/llama3.1:8b`.

**Open work**

- [x] **Decisions (2026-12-08):** sync only (async with M8); cache on in eval, off in the library; Ollama 7–8B models; answer scoring included in M7.
- [ ] **[post-MVP]** Test with OpenAI (needs `OPENAI_API_KEY` in `.env`), Anthropic and Gemini. For Claude and Gemini, feed the provider token counts into M0's `calibrate()`.
- [ ] **[post-MVP]** Async `acomplete` / `astream` for the M8 proxy.
- [ ] **[post-MVP]** Set `HF_TOKEN` (accept the Llama licence on Hugging Face) so Llama-3.1 token counts are exact; today they are approximated and flagged.
- [ ] **[paper]** Full answer probe: all cached items (50 / 50 / 20), both Ollama models, plus the OpenAI model; then the 200-item test split with `eval/run_benchmark.py`.
- [x] Response caching at temperature 0 for reproducible evaluation runs (done in M7).

**Limitations**

- Ollama on a 6 GB GPU: a 7–8B model plus a ≈7k-token window does not fully fit, so long prompts run partly on the CPU (slow; latency numbers for formula (6) are laptop numbers, not provider numbers).
- `token_overhead` mixes chat-template tokens with counting error; it is exact only when M0's count is exact.
- `truncated` is a heuristic (provider count < 0.9 × ours).
- The cache key includes every call parameter, so changing `max_tokens` re-runs the call.
- Streaming responses are never cached.

---

## M8 — Delivery surfaces ⏳

**MVP scope:**

- `aspo.optimize()` library call;
- the OpenAI-compatible FastAPI proxy with `X-TokenWise-*` headers;
- the CLI `python -m aspo optimize`.

**Open work after the MVP version**

- [ ] **[post-MVP]** Streamlit dashboard: diff view, roles, per-step validator results, preset slider.
- [ ] **[post-MVP]** Safeguards: overhead gate, opt-in local logging, `prefix_freeze`.
- [ ] **[post-MVP]** Update `aspo/__main__.py` (it runs the segmenter today) into a CLI with subcommands.

---

## Evaluation and paper (after the MVP)

- [x] `eval/nli_probe.py`: the 48-pair NLI probe behind the M6 threshold decision.
- [ ] `eval/` harness: `datasets.py`, `baselines.py`, `metrics.py`, `run_benchmark.py`, writing `results/*.csv`.
- [ ] Baselines: random, truncation, Selective Context, LLMLingua, LongLLMLingua, LLMLingua-2, LLM-DCP, TACO-RL.
- [ ] Statistics: 3 seeds, bootstrap CIs, paired bootstrap and McNemar tests, Pareto curves.
- [ ] Replace the placeholder numbers in the paper draft with results from `results/` only. Apply the paper fixes (the plan refers to `PAPER_REVISIONS.md`, which is not in the repo right now).

**Limitations for the paper** (from the plan): stop-point assumption, proxy validator, one-shot training vs iterative use, English only (non-English prompts get filler-only removal), evaluation cost, approximate token counts for closed models.
