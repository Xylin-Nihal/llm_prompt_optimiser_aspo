# TokenWise / ASPO: results so far

*Status on 2026-12-09. Every number below comes from a script in `eval/` and a saved file in `results/`, as the plan's integrity rule requires. These are **development numbers on small samples**: 50 HotpotQA, 50 GSM8K and 20 LongBench items (fixed seed 0), not the paper's 200-item test split. Use them to steer the work, not as final paper results.*

**What is being tested:** the current system, which is the **pilot loop (M3 scorer + M5 loop + M6 validator)**. No model has been trained yet (M4, the learned policy, is not built), so every result is for the "Pilot loop (M3)" row of the paper, not for "TokenWise with a learned policy".

| Item | Value |
|---|---|
| Scorer | IDF, query-aware with fact weight (formula 1a) |
| Validator | H ∧ Q ∧ F ∧ cos ≥ τ(C) ∧ NLI, τ(C) = 0.80 + 0.15·C, NLI threshold 0.05 |
| Batch size | k = max(1, ⌈0.05·\|R\|⌉), backoff, stop on a single-unit failure |
| Protection | hard spans; questions ≤ 30 words, or any reasoning question, frozen; brevity instructions protected; section labels kept |
| Target models | Qwen2.5-7B-Instruct and Llama-3.1-8B-Instruct through Ollama, temperature 0, responses cached |
| Hardware | laptop, RTX 4050 (6 GB) |

---

## 1. Answer quality: Qwen2.5-7B, full development sample

*Source: `results/answer_probe_full_ollama_qwen2.5_7b.txt` / `.json`. Command: `python -m eval.answer_probe -m ollama/qwen2.5:7b`.*

Each item is answered twice, once from the original prompt P and once from the compressed prompt P′. The compressed prompt is built against Qwen's own tokenizer.

| Dataset (n) | Config | TR | Quality P → P′ | Δ | Better / worse items | Sign test p | Gold in reply P → P′ | Reply words P → P′ |
|---|---|---|---|---|---|---|---|---|
| HotpotQA (50), F1 | **default** | **27.8%** | 46.5 → 34.8 | **−11.7** | 10 / 21 | 0.07 | 76 → 68% | 13 → 15 |
| | no check F | 33.6% | 46.5 → 34.3 | −12.2 | 13 / 24 | 0.10 | 76 → 64% | 13 → 15 |
| LongBench MultiFieldQA-en (20), F1 | **default** | **34.1%** | 50.7 → 37.4 | **−13.2** | 3 / 9 | 0.15 | 35 → 15% | 18 → 16 |
| | no check F | 41.5% | 50.7 → 31.3 | −19.3 | 3 / 10 | 0.09 | 35 → 10% | 18 → 14 |
| GSM8K 8-shot (50), exact match | **default** | **48.5%** | 94 → **96** | **+2.0** | 1 / 0 | 1.0 | — | 125 → 118 |
| | no check F | 48.5% | 94 → 94 | 0.0 | 1 / 1 | 1.0 | — | 125 → 114 |
| | no reasoning freeze | 48.7% | 94 → **72** | **−22.0** | 0 / 11 | **0.001** | — | 125 → 126 |
| | exemplars kept (no compression of the 8 examples) | 0.9% | 94 → 94 | 0.0 | 1 / 1 | 1.0 | — | 125 → 127 |

How to read it:
- **TR** is token reduction in Qwen tokens.
- **Better / worse** counts the items whose score went up or down after compression. The **sign test** is two-sided and exact over those items; it is the McNemar test for exact match.
- **Gold in reply** is the share of replies that contain the normalised gold answer.

**Findings**
1. **Math (GSM8K): about half the tokens removed with no loss.** Accuracy goes 94% → 96% (one item; not significant). The saving comes from compressing the 8 worked examples, which costs nothing ("exemplars kept" gives the same 94%).
2. **The reasoning freeze is essential and significant.** Without it, compressing the math question costs 22 points (11 items lost, 0 gained, p = 0.001). This is the strongest result so far.
3. **Check F protects answers on long documents.** On LongBench it lowers the F1 loss from −19.3 to −13.2 points, for 7 points less compression. On HotpotQA the effect is small (−11.7 vs −12.2).
4. **Retrieval QA still loses quality:** −12 to −13 F1 points at 28–34% TR. Neither loss is significant at n = 20–50 (p = 0.07–0.15), but the direction is clear. Answers that are not numbers or names (for example "a minor basilica") are not covered by check F, and NLI lets some instruction damage through. This is the main weakness to work on.
5. **The brevity fix worked.** Before it, HotpotQA F1 fell by 31 points on 10 items, because "Give a short answer" became "short" and the replies grew from 12 to 26 words. Now compressed replies are as short as the originals (13 → 15 words).

## 2. Answer quality: Llama-3.1-8B (10 items, before the brevity fix)

*Source: `results/answer_probe_llama_n10.txt`. **Out of date:** this run used compressions made before the brevity fix, so its HotpotQA row understates quality. Llama's token counts are approximate, because the Hugging Face tokenizer is gated (needs `HF_TOKEN`). Re-run with the full sample before using any of it.*

| Dataset (n = 10) | Config | TR | Quality P → P′ | Better / worse | Gold in reply P → P′ | Reply words P → P′ |
|---|---|---|---|---|---|---|
| HotpotQA, F1 | default | 23.6% | 73.3 → 26.0 | 2 / 7 | 80 → 100% | 2 → 17 |
| | no check F | 28.2% | 73.3 → 23.1 | 1 / 7 | 80 → 90% | 2 → 18 |
| LongBench, F1 | default | 32.8% | 55.8 → 46.1 | 2 / 4 | 30 → 10% | 11 → 11 |
| | no check F | 35.5% | 55.8 → 33.7 | 1 / 6 | 30 → 0% | 11 → 10 |
| GSM8K, EM | default | 52.5% | 70 → 80 | 1 / 0 | — | 119 → 138 |
| | no reasoning freeze | 52.8% | 70 → 80 | 3 / 2 | — | 119 → 97 |
| | exemplars kept | 0.9% | 70 → 80 | 1 / 0 | — | 119 → 112 |

## 3. Compression without an LLM: what survives in the prompt

*Source: `results/real_probe_2026-12-08.txt` (`python -m eval.real_probe`). Token counts use gpt-4o-mini's tokenizer. "Answer kept" is the share of prompts whose gold answer string is still present after compression, counted only for items where the answer appears verbatim in the prompt. HotpotQA and LongBench rows predate the brevity fix (HotpotQA TR is now 28–29%; see §5).*

| Dataset (n, mean words) | Config | TR | Answer kept (n) | Extra | Fell back to original | t_ASPO (s) |
|---|---|---|---|---|---|---|
| HotpotQA (50, ≈940) | default | 23.4% | 80% (50) | 94% supporting paragraphs kept | 2% | 0.8 |
| | 2026-12-03 default (no F, all questions frozen) | 28.9% | 76% | 93% | 0% | 0.6 |
| | plain IDF, no F | 48.7% | 56% | 73% | 0% | 0.6 |
| | random scorer, F on | 20.3% | 84% | 89% | 4% | 0.4 |
| GSM8K 8-shot (50, ≈780) | default | 52.5% | 100% (29) | 100% test problem intact | 0% | 0.9 |
| | no reasoning freeze | 52.8% | 100% | **10%** | 0% | 0.9 |
| | plain IDF, no F | 57.3% | 93% | 100% | 0% | 0.5 |
| | random scorer, F on | 17.0% | 86% | 100% | 0% | 0.3 |
| LongBench (20, ≈4,500) | default | 34.8% | (2 items) | — | 5% | 12.7 |
| | 2026-12-03 default | 41.6% | (2) | — | 0% | 13.6 |
| | plain IDF, no F | 32.4% | (2) | — | 0% | 6.0 |
| | random scorer, F on | 6.8% | (2) | — | 5% | 3.4 |

The plain in-prompt IDF scorer removes the most tokens but loses almost half the answers. Query-aware IDF plus check F is the reason the default keeps 80%. A random scorer with check F keeps answers about as well at lower TR, so on HotpotQA **check F carries most of the retention, not the ranking**. This matters for the "pilot vs learned policy" comparison.

## 4. Own test set (8 hand-written prompts)

*Source: `eval/loop_probe.py`. Each prompt lists the strings an answer needs ("facts").*

| Config | TR | Facts kept | Prompts with all facts | Validations |
|---|---|---|---|---|
| plain IDF, stop | 34.3% | 67.0% | 38% | 15.0 |
| query-aware IDF, stop | 34.0% | 85.4% | 75% | 14.9 |
| query-aware IDF, skip (cap 10), τ0 = 0.80 | 51.9% | 45.9% | 0% | 31–38 |
| drift scorer, stop | 36.1% | 84.4% | 62% | 17.9 |
| random, skip (cap 10) | 52.1% | 51.3% | 0% | 42.1 |
| query-aware IDF + fact weight, stop (2026-12-03) | 35.6% | 87.5% | 75% | 18.8 |
| **+ check F (current default)** | **28.9%** | **93.8%** | **88%** | **15.4** |

## 5. Target tokenizer (RQ2) and cost

*Same compressed text (Qwen default compressions), counted with each tokenizer. "Approx." = Llama is counted with the o200k approximation until `HF_TOKEN` gives the real tokenizer, so its column is not yet a real measurement.*

| Dataset | Mean prompt tokens: gpt-4o-mini (o200k, exact) | Qwen2.5 (exact) | Llama-3.1 (approx.) | TR in gpt-4o-mini tokens | TR in Qwen tokens | Tokens saved per prompt (gpt-4o-mini) | $ saved per 1,000 prompts at gpt-4o-mini input price ($0.15 / 1M) |
|---|---|---|---|---|---|---|---|
| HotpotQA | 1,291 | 1,374 (+6.4%) | 1,291 | 29.4% | 27.8% | 383 | $0.057 |
| GSM8K | 1,050 | 1,142 (+8.8%) | 1,050 | 52.5% | 48.5% | 551 | $0.083 |
| LongBench | 6,970 | 7,270 (+4.3%) | 6,970 | 34.6% | 34.1% | 2,446 | $0.367 |

The same compressed text saves up to **4 points less TR in Qwen tokens** than in OpenAI tokens (GSM8K 48.5% vs 52.5%). That supports RQ2 (savings depend on the target tokenizer), measured here in tokens rather than by policy transfer.

## 6. Stop reasons, fallbacks and speed

*Qwen default compressions, full sample.*

| Dataset | Stop reasons | Fell back to original | t_ASPO mean / median |
|---|---|---|---|
| HotpotQA (50) | NLI 82%, check F 18% | 0% | 0.87 s / 0.67 s |
| GSM8K (50) | similarity τ(C) 100% | 0% | 0.69 s / 0.64 s |
| LongBench (20) | NLI 45%, nothing left to remove 25%, check F 20%, similarity 10% | 0% | 14.4 s / 3.6 s |

- **Formula (6)**, latency break-even t_ASPO + t_LLM(P′) < t_LLM(P), holds for 15–50% of items with local Ollama models on a laptop (see the last column of `results/answer_probe_full_*.txt`). Compression pays for itself in money and tokens, not in local latency. Provider latency (OpenAI) has not been measured yet.
- **Segmentation speed:** 200,000 characters in 1.3 s (47 segments).
- **Hard-span retention:** 100% by construction. The final check re-verifies every hard span and falls back to the original if one is missing; no fallbacks occurred on this sample.

## 7. Validator decision: NLI threshold

*Source: `eval/nli_probe.py`, 48 labelled deletion edits written by us.*

| NLI setting | Meaning-preserving edits accepted | Meaning-losing edits accepted |
|---|---|---|
| raw text, p ≥ 0.80 | 46% | 0% |
| **raw text, p ≥ 0.05 (chosen)** | **88%** | **0%** |
| instruction rewritten as a statement (3 templates) | worse at every threshold | — |

Known blind spot found later: NLI scored the damaged instruction "Answer question using paragraphs below. short" at 0.96, and accepted "How Services contribute…" for "How much did Services contribute…". That is why questions and brevity instructions are now protected by rules instead.

## 8. Implementation facts

| Item | Value |
|---|---|
| Modules built | M0 tokenizer, M1 segmenter + intake, M2 analyzer (rule-based v1), M3 pilot scorer, M5 normalize + loop, M6 validator, M7 adapter |
| Not built | M4 learned policy, M8 delivery (library call, proxy, CLI, dashboard) |
| Tests | 489 (482 fast + 7 that load real models), all passing |
| τ0, τ1 | 0.80, 0.95 (defaults, not yet tuned) |
| Reward weights w_c, w_q | not applicable yet (no policy trained) |

---

# Mapping to the paper (TokenWise_IEEE_Paper.pdf)

## A. Values that can be filled now (with the caveats shown)

| Paper location | Fill with | Caveat |
|---|---|---|
| §VII-A "Test suite (tests TBD = all passing)" | **489 tests, all passing** | — |
| §VII-A "TBD ms to segment 200K characters" | **≈1,300 ms** | laptop CPU |
| §VII-A "τ0 = TBD, τ1 = TBD" | 0.80 / 0.95 | say "defaults; tuning on the validation split is future work" until tuned |
| §VII-C stop-reason distribution | §6 above: e.g. HotpotQA 82% NLI / 18% F; GSM8K 100% similarity; LongBench 45/25/20/10; 0% fallback | dev sample, pilot scorer |
| Table III "Pilot loop (M3)" row | TR and quality Δ from §1 per dataset (e.g. GSM8K 48.5% / +2.0, HotpotQA 27.8% / −11.7 F1, LongBench 34.1% / −13.2 F1); hard-span retention 100% | Qwen only, dev sample; the table wants the mean over 5 datasets × 3 models |
| Table IV, Qwen2.5-7B row | TR 27.8–48.5% by dataset, cost saved $0 (local), quality Δ from §1 | add Llama and OpenAI after their runs |
| Table V, new ablation rows | "No check F" and "No reasoning freeze" (§1) | these are our own ablations; add them to the paper's list |
| §VII-D hard-span retention | 100% | — |
| §VII-E latency | t_ASPO 0.7–14 s by dataset; break-even holds for 15–50% of items with local models | needs provider (OpenAI) latency for a fair statement |

## B. Values that must stay TBD until more work is done

- **Table III, every baseline row** (random removal at the same ratio, truncation, Selective Context, LLMLingua, LongLLMLingua, LLMLingua-2, LLM-DCP, TACO-RL). None are run yet.
- **Table III "TokenWise" row.** This needs M4, the learned policy. Until then only the pilot row exists.
- **Arxiv-March23, ShareGPT, BBH and constraint-stress results.** These datasets are not loaded yet.
- **The OpenAI model row** in Table IV (needs an API key) and **Llama** full results (needs a re-run, plus `HF_TOKEN` for exact counts).
- **Table VI** (batch size k sweep) and the validator-frequency f sweep.
- **Validator precision/recall against human labels; analyzer κ / macro-F1 on 400 labelled prompts.**
- **Constraint-violation rate** (RQ4) at prompt and output level.
- **Bootstrap confidence intervals and McNemar tests on the 200-item test split.**

---

# What is still needed to complete the paper

**Modules**
1. **M8 delivery:** `aspo.optimize()` library call, OpenAI-compatible proxy, CLI, Streamlit dashboard. The paper claims "deployable system" as a contribution.
2. **M4 learned policy,** or reframe the paper (see C1 below). Start from LLMLingua-2, train with REINFORCE using reward gate G = H ∧ Q ∧ F ∧ cos ≥ τ(C), on Kaggle. First do the go / no-go comparison of the pilot against LLMLingua-2.

**Evaluation (`eval/run_benchmark.py`, one script for every table)**
3. **Datasets:** add Arxiv-March23, ShareGPT, BBH (6 tasks) and the 150-item constraint-stress set (IFEval-style instruction appended). Use 200 test items each, plus a 20% validation split.
4. **Third target model:** a low-cost OpenAI model (needs `OPENAI_API_KEY`). Also full Llama runs with `HF_TOKEN`.
5. **Baselines:** random (same ratio), truncation, Selective Context, LLMLingua, LongLLMLingua, LLMLingua-2 (the `llmlingua` package covers most of these), LLM-DCP and TACO-RL (check whether code is released; otherwise cite and exclude).
6. **Matched-token comparison:** run each baseline at ASPO's achieved ratio per item.
7. **Ablations:** fixed-ratio stop vs validator stop; validator on/off; cosine-only vs cosine + NLI; protection off; check F off; reasoning freeze off; k ∈ {1, 4, 16, 64, 5%}; f ∈ {1, 2, 4, 8}.
8. **Constraint-violation rate** at prompt level (deterministic) and output level (IFEval checkers).
9. **Human labels:** 400 analyzer prompts by two annotators (κ, macro-F1); validator decisions against human judgement (precision/recall).
10. **Tuning on the validation split:** τ0, τ1, NLI threshold, complexity weights, IDF weights β, γ, σ.
11. **Statistics:** 95% bootstrap CIs, McNemar (EM, violations), paired bootstrap (F1, ROUGE), cost–quality Pareto curves.

**Known weaknesses to address or report as limitations**
12. Retrieval QA loses 12–13 F1 points. Answers that are not numbers or names are unprotected, and NLI accepts some instruction damage (the leading verb of "Answer the question using…" can be dropped).
13. On HotpotQA, a random scorer with check F retains answers about as well as IDF. The scorer contributes less than the validator.

---

# What should change in the paper

**C1. The central claim does not match the system yet.**
- The abstract, contributions and Table I say tokens are removed "according to a learned policy". The working system uses a rule-based scorer.
- Either finish M4 before submission, or reframe: the validator-controlled loop is the contribution, the scorer is pluggable (pilot IDF, with a learned policy as an extension), and Table III reports "Pilot loop (M3)" as the main row.

**C2. The validator has five checks, not four, and the NLI threshold is 0.05, not 0.8.**
- The abstract, the contributions, formula (8) and Fig. 1 must say V(P′) = H ∧ Q ∧ F ∧ [cos(e(P), e(P′)) ≥ τ(C)] ∧ N.
- F is the related-fact check: soft spans in sentences that share a content word with the question or instruction must stay verbatim.
- §V-D says NLI "probability > +80%"; the measured choice is p ≥ 0.05, justified by the 48-pair probe (§7 above).
- The reward gate (11) also becomes G = H ∧ Q ∧ F ∧ cos ≥ τ(C).

**C3. The pilot-scorer formula is wrong for the default scorer.**
- §V-C gives the drift formula I(u) = α[1 − cos(e(P), e(P∖u))] + (1−α)cos(e(u), e(q)).
- The default is query-aware IDF, formula (1a) in the plan: I(u) = mean_w[idf(w)·φ(w)·(1 + β·q(w))]·(1 + γ·ρ(s(u)))·(1 + σ·soft(u)), with φ = 0.3, β = γ = σ = 1.
- Give (1a) as the default and the drift formula as the alternative.

**C4. Protection is described incorrectly or incompletely (§V-A).**
- "Sentences containing soft spans … are never modified" is wrong. Soft spans are atomic units: each is kept verbatim or removed whole, and the rest of the sentence can shrink.
- There are 13 span kinds, not 12: add *interrogative* (question phrases, in question segments only).
- Add the rules found necessary by the experiments:
  - questions of ≤ 30 words, or any question in a reasoning task, are never shortened (backed by the GSM8K result: −22 points without it, p = 0.001);
  - brevity instructions ("give a short answer") are hard format spans;
  - section labels and line-start Markdown markers are never removed;
  - OTHER-role segments count as hard.

**C5. The removal unit is the word, not the token.** §V-D and the algorithm say "tokens". The loop removes words (soft spans as single units); savings are counted in target-model tokens. Formula (7) should use R_t = removable words.

**C6. The algorithm box is missing two steps.**
- **Backoff:** on a failure, restore the last passing version, halve k and retry; stop only when a single unit fails.
- **Frozen units:** short or reasoning questions, and related facts, are never ranked.
- Also mention the validated normalize step with its fallback (full → whitespace only → none).

**C7. Unsupported numbers are written as results.**
- §VII-C says tokenizer differences "are reported to be 10%–50%" and that a transferred policy "will lose 20%–25% TR". Nothing produced these numbers.
- Remove them, or replace them with measured ones: on our data, Qwen counts 4–9% more tokens than OpenAI on the same text, and TR differs by up to 4 points (§5).
- The abstract and §VII must keep "TBD" until `run_benchmark.py` produces the numbers.

**C8. Text quality.** Large parts read as machine-paraphrased and are hard to follow. Rewrite by hand in particular:
- the abstract ("APOS", "tokens are subsequently consumed", "The tokens of the target model are the same amount");
- the "Runtime validator" and "Hard-span masking" bullets;
- the paragraph after formula (3) in §III ("Given that the value V(P′) is always equal to 1, what is its largest possible value…");
- the first sentence of §VI-B ("The two datasets are combined…");
- §VII-D;
- "this book" (§VI), "psychotic Python/YAML" (§V-C), and "suffix freezes" (§V-F), which should be prefix freeze.

**C9. Problem formulation (§III).** State the objective clearly: P* = the shortest P_t such that V(P_s) = 1 for all s ≤ t (t* = max{t : V(P_s) = 1 ∀ s ≤ t}), and P* = P when no candidate passes. Add the gate: if T_M(P) < T_min (200 tokens), return P.

**C10. Fig. 1.**
- Update the validator box to "H · Q · F · cos ≥ τ(C) · NLI ≥ 0.05" and add the backoff arrow.
- Mark "Offline Policy Training" as future work if M4 is not done.
- Note that M7 now also reports the provider's token count for the M0 check.

**C11. Datasets and references.**
- The text says "five datasets", but Table II has six rows including constraint stress; make them consistent.
- Add citations for HotpotQA, LongBench, GSM8K, BBH, ShareGPT, Arxiv-March23, all-MiniLM-L6-v2 / Sentence-BERT (already [11]), DeBERTa-v3 NLI, Qwen2.5, Llama-3.1, LiteLLM and Ollama.

**C12. Limitations (§VII-F).** Add:
- check F is lexical ("YoY" ≠ "year over year") and covers only numbers, dates, names and similar;
- NLI is poorly calibrated on imperatives and questions;
- rules are English-only;
- the latency break-even is hardware-dependent (local models on a laptop rarely break even; the gain is cost);
- results on retrieval QA show a quality loss that the validator does not fully prevent.
