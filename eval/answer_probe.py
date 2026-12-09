"""Answer probe (M7, 2026-12-08): does compression change the model's answers?

For each cached sample (eval/datasets.py) the original prompt and each compressed
version are sent to the target model at temperature 0 through ``aspo.adapters``;
every response is cached in results/cache/, so re-runs are free and identical.

Quality:  GSM8K      exact match on the final number ("The answer is N", else the last number)
          HotpotQA   token F1 against the gold answer (SQuAD normalisation)
          LongBench  token F1, max over the gold answers (as LongBench scores MultiFieldQA)
          plus "contained" for both: the gold answer occurs in the reply (long replies get
          low F1 even when right)

Per dataset and configuration: TR, quality of the original and the compressed prompt,
the paired difference, wins/losses (items the compressed prompt got right/wrong where
the original did not), t_ASPO, t_LLM, and the share of items where formula (6) holds:
t_ASPO + t_LLM(P') < t_LLM(P).

Run:  python -m eval.answer_probe -m ollama/qwen2.5:7b [gsm8k hotpotqa longbench] [--n 10]
"""
from __future__ import annotations

import argparse
import json
import re
import string
import time
from collections import Counter
from pathlib import Path

from aspo.types import SegmentRole

from .datasets import LOADERS

RESULTS = Path(__file__).resolve().parent.parent / "results"
MAX_TOKENS = {"gsm8k": 400, "hotpotqa": 48, "longbench": 64}

# (name, OptimizerConfig kwargs, ValidatorConfig kwargs, datasets or None = all)
NO_SEMANTIC = {"check_facts": False, "check_similarity": False, "check_nli": False}
GROUPS = {
    "core": [
        ("DEFAULT", {}, {}, None),
        ("no check F", {}, {"check_facts": False}, None),
        ("no reasoning freeze", {"frozen_question_tasks": frozenset()}, {}, {"gsm8k"}),
        ("exemplars kept", {"frozen_roles": frozenset({SegmentRole.EXAMPLE})}, {}, {"gsm8k"}),
    ],
    "default": [("DEFAULT", {}, {}, None)],
    # paper Table V (added 2026-12-09)
    "ablations": [
        ("cosine-only validator", {}, {"check_nli": False}, None),
        ("no validator (H, Q only)", {}, NO_SEMANTIC, None),
        # RQ1: same scorer and protection, stop at the dataset's mean DEFAULT TR instead
        ("fixed-ratio stop", {"target_reduction": "MEAN_DEFAULT"}, NO_SEMANTIC, None),
        ("plain IDF scorer", {"scorer": "idf-plain"}, {}, None),
        ("random scorer", {"scorer": "random"}, {}, None),
    ],
    # paper Table VI: batch size (DEFAULT is the 5% rule); slow on LongBench at k = 1
    "ksweep": [(f"k={k}", {"k": k}, {}, {"hotpotqa", "gsm8k"}) for k in (1, 4, 16, 64)],
    # paper Table III: compressed by eval/baselines.py at ASPO's per-item ratio
    "baselines": [(f"baseline:{m}", None, None, None) for m in ("random", "truncation", "llmlingua2")],
}
CONFIGS = GROUPS["core"]


# ---------------------------------------------------------------- scoring
def normalize_answer(s: str) -> str:
    """SQuAD normalisation: lower case, no punctuation, no articles, single spaces."""
    s = "".join(ch for ch in s.lower() if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def f1(pred: str, gold: str) -> float:
    p, g = normalize_answer(pred).split(), normalize_answer(gold).split()
    common = sum((Counter(p) & Counter(g)).values())
    if not p or not g:
        return float(p == g)
    if common == 0:
        return 0.0
    prec, rec = common / len(p), common / len(g)
    return 2 * prec * rec / (prec + rec)


_NUM = r"-?\$?\d[\d,]*(?:\.\d+)?"


def final_number(text: str) -> float | None:
    """The number after the last "answer is", else the last number in the text."""
    m = re.findall(rf"answer is[^\d\-$]*({_NUM})", text, re.IGNORECASE)
    nums = m or re.findall(_NUM, text)
    if not nums:
        return None
    try:
        return float(nums[-1].replace("$", "").replace(",", "").rstrip("."))
    except ValueError:
        return None


def contains(pred: str, answers: list[str]) -> float:
    """1 if a normalised gold answer occurs inside the normalised prediction. Separates a
    right answer given in a long sentence (low F1) from a wrong one."""
    p = f" {normalize_answer(pred)} "
    return float(any(f" {normalize_answer(a)} " in p for a in answers if normalize_answer(a)))


def score(dataset: str, pred: str, answers: list[str]) -> float:
    if dataset == "gsm8k":
        got, gold = final_number(pred), final_number(answers[0])
        return float(got is not None and gold is not None and abs(got - gold) < 1e-6)
    return max(f1(pred, a) for a in answers)


# ---------------------------------------------------------------- compression cache
_DONE: set[str] = set()      # keys recompressed in this run (--fresh)

def _baseline(model, dataset, name, items):
    path = RESULTS / "cache" / f"baselines_{dataset}.json"
    store = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    meth = name.split(":", 1)[1]
    keys = [f"{model}|{meth}|{it['id']}" for it in items]
    missing = [k for k in keys if k not in store]
    if missing:
        raise SystemExit(f"{len(missing)} {meth} compressions missing for {model} / {dataset}: "
                         f"run python -m eval.baselines -m {model} {dataset}")
    return [store[k] for k in keys]


def _compress(model, dataset, name, ocfg, vcfg, items, fresh, validator_cache):
    from aspo.optimizers import OptimizerConfig, optimize_prompt
    from aspo.scorer import IDFScorer
    from aspo.validator import Validator, ValidatorConfig

    if ocfg is None:
        return _baseline(model, dataset, name, items)
    ocfg = dict(ocfg)
    scorer = None
    if ocfg.get("scorer") == "idf-plain":            # formula (1a) without the query terms
        ocfg.pop("scorer")
        scorer = IDFScorer(query_weight=0, sentence_weight=0, soft_weight=0)
    if ocfg.get("target_reduction") == "MEAN_DEFAULT":
        default = _compress(model, dataset, "DEFAULT", {}, {}, items, False, validator_cache)
        ocfg["target_reduction"] = round(sum(c["tr"] for c in default) / len(default), 4)

    path = RESULTS / "cache" / f"compressed_{dataset}.json"
    store = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    key_cfg = repr(sorted((k, sorted(map(str, v)) if isinstance(v, frozenset) else v)
                          for k, v in {**ocfg, **{f"v.{k}": v for k, v in vcfg.items()},
                                       **({"scorer": "idf-plain"} if scorer else {})}.items()))
    vkey = repr(sorted(vcfg.items()))
    out = []
    for it in items:
        k = f"{model}|{name}|{key_cfg}|{it['id']}"
        if k not in store or (fresh and k not in _DONE):
            v = validator_cache.setdefault(vkey, Validator(ValidatorConfig(**vcfg)))
            t = time.perf_counter()
            r = optimize_prompt(it["prompt"], model, scorer=scorer,
                                validator=v, config=OptimizerConfig(**ocfg))
            _DONE.add(k)
            store[k] = {"output": r.output, "tr": r.token_reduction, "stop": r.stop_reason,
                        "t_aspo": time.perf_counter() - t, "steps": len(r.steps),
                        "optimized": r.optimized, "tokens_before": r.tokens_before,
                        "tokens_after": r.tokens_after,
                        "usd_saved": (r.savings or {}).get("usd_saved"),
                        "exact": (r.savings or {}).get("exact")}
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(store, ensure_ascii=False), encoding="utf-8")
        out.append(store[k])
    return out


# ---------------------------------------------------------------- exact Claude counts
_COUNTS_PATH = RESULTS / "cache" / "claude_counts.json"
_COUNTS: dict | None = None


def _claude_tokens(text: str, model: str) -> int:
    """Input tokens of ``text`` on a Claude model via messages.count_tokens (Claude has no
    public tokenizer), minus the fixed message-framing overhead; cached on disk."""
    global _COUNTS
    import hashlib
    import anthropic
    if _COUNTS is None:
        _COUNTS = json.loads(_COUNTS_PATH.read_text(encoding="utf-8")) if _COUNTS_PATH.exists() else {}
    mid = model.split("/")[-1]

    def raw(t: str) -> int:
        k = f"{mid}|{hashlib.sha1(t.encode('utf-8')).hexdigest()}"
        if k not in _COUNTS:
            n = anthropic.Anthropic().messages.count_tokens(
                model=mid, messages=[{"role": "user", "content": t}]).input_tokens
            _COUNTS[k] = n
            _COUNTS_PATH.write_text(json.dumps(_COUNTS), encoding="utf-8")
        return _COUNTS[k]

    overhead = raw(".") - 1
    return raw(text) - overhead


def _exact_claude(c: dict, prompt: str, model: str) -> dict:
    before = _claude_tokens(prompt, model)
    after = _claude_tokens(c["output"], model) if isinstance(c["output"], str) else before
    return {**c, "tr": 1 - after / before if before else 0.0, "tr_estimate": c["tr"],
            "tokens_before": before, "tokens_after": after}


def _saved(prompt: str, c: dict, model: str) -> int:
    """Target-model tokens saved (older cache entries store only TR)."""
    if "tokens_before" in c:
        return c["tokens_before"] - c["tokens_after"]
    from aspo.tokenizers import count_tokens
    return round(count_tokens(prompt, model) * c["tr"])


def hard_retention(prompt: str, output: str) -> float:
    """Share of the original prompt's hard spans present verbatim (whitespace collapsed)
    in ``output``: 1.0 for ASPO by construction; for baselines it counts broken constraints."""
    from aspo.segmenter import segment
    from aspo.types import Tier
    norm = lambda x: " ".join(x.split())   # noqa: E731
    spans = [norm(sp.text) for seg in segment(prompt).segments for sp in seg.protected
             if sp.tier == Tier.HARD and sp.text.strip()]
    out = norm(output)
    return sum(x in out for x in spans) / len(spans) if spans else 1.0


# ---------------------------------------------------------------- run
def run(model: str, datasets: list[str], n: int | None, fresh: bool = False,
        verbose: bool = False, configs: list | None = None, tag: str = "") -> list[dict]:
    from aspo.adapters import AdapterConfig, ModelAdapter

    configs = CONFIGS if configs is None else configs
    out = RESULTS / f"answer_probe_{re.sub(r'[^\w.-]', '_', model)}{tag}.json"

    llm = ModelAdapter(model, AdapterConfig(cache_path=RESULTS / "cache" / "responses.sqlite"))
    vcache: dict = {}
    m = lambda xs: sum(xs) / len(xs) if xs else float("nan")   # noqa: E731
    rows = []
    print(f"model {model}")
    print(f"{'dataset':10} {'config':22} {'n':>3} {'TR':>6} {'orig':>6} {'comp':>6} {'Δ':>6} "
          f"{'+/-':>7} {'cont P':>7} {'cont P′':>7} {'words P/P′':>11} {'t_aspo':>7} {'t_llm P':>8} "
          f"{'t_llm P′':>8} {'(6)':>5}")
    for ds in datasets:
        items = LOADERS[ds]()
        items = items if n is None else items[:n]
        mt = MAX_TOKENS[ds]
        orig = [llm.complete(it["prompt"], max_tokens=mt) for it in items]
        q0 = [score(ds, c.text, it["answers"]) for c, it in zip(orig, items)]
        k0 = [contains(c.text, it["answers"]) for c, it in zip(orig, items)]
        trunc = sum(c.truncated for c in orig)
        for name, ocfg, vcfg, only in configs:
            if only and ds not in only:
                continue
            comp = _compress(model, ds, name, ocfg, vcfg, items, fresh, vcache)
            if "claude" in model.lower():               # exact TR in Claude's own tokens
                comp = [_exact_claude(c, it["prompt"], model) for c, it in zip(comp, items)]
            ans = [llm.complete(c["output"], max_tokens=mt) for c in comp]
            q1 = [score(ds, a.text, it["answers"]) for a, it in zip(ans, items)]
            k1 = [contains(a.text, it["answers"]) for a, it in zip(ans, items)]
            w0, w1 = m([len(o.text.split()) for o in orig]), m([len(a.text.split()) for a in ans])
            wins = sum(b > a for a, b in zip(q0, q1))
            losses = sum(b < a for a, b in zip(q0, q1))
            ok6 = [c["t_aspo"] + a.latency < o.latency for c, a, o in zip(comp, ans, orig)]
            row = {"dataset": ds, "config": name, "n": len(items), "tr": m([c["tr"] for c in comp]),
                   "quality_original": m(q0), "quality_compressed": m(q1), "delta": m(q1) - m(q0),
                   "wins": wins, "losses": losses, "contained_original": m(k0),
                   "contained_compressed": m(k1), "reply_words_original": w0,
                   "reply_words_compressed": w1, "t_aspo": m([c["t_aspo"] for c in comp]),
                   "t_llm_original": m([o.latency for o in orig]),
                   "t_llm_compressed": m([a.latency for a in ans]), "formula6": m(ok6),
                   "token_overhead": m([o.token_overhead or 0 for o in orig]),
                   "truncated_original": trunc, "truncated_compressed": sum(a.truncated for a in ans),
                   "fallback": m([c["tr"] <= 0 for c in comp]),
                   "stop_reasons": dict(Counter(str(c.get("stop")) for c in comp)),
                   "steps": m([c.get("steps", 0) for c in comp]),
                   "usd_saved": m([c.get("usd_saved") or 0 for c in comp]),
                   "items": [{"id": it["id"], "q0": a, "q1": b, "tr": c["tr"],
                              "t_aspo": c["t_aspo"], "t_llm0": o.latency, "t_llm1": x.latency,
                              "hard": hard_retention(it["prompt"], c["output"]),
                              "tokens_saved": _saved(it["prompt"], c, model)}
                             for it, a, b, c, o, x in zip(items, q0, q1, comp, orig, ans)]}
            rows.append(row)
            out.write_text(json.dumps(rows, indent=1), encoding="utf-8")
            print(f"{ds:10} {name:22} {row['n']:3d} {row['tr']:6.1%} {row['quality_original']:6.1%} "
                  f"{row['quality_compressed']:6.1%} {row['delta']:+6.1%} {wins:>3}/{losses:<3} "
                  f"{m(k0):7.0%} {m(k1):7.0%} {w0:5.0f}/{w1:<5.0f} "
                  f"{row['t_aspo']:7.1f} {row['t_llm_original']:8.1f} {row['t_llm_compressed']:8.1f} "
                  f"{row['formula6']:5.0%}", flush=True)
            if verbose:
                for it, a, b, o, c in zip(items, q0, q1, orig, ans):
                    if b < a:
                        print(f"   lost {it['id']}: gold {it['answers'][:2]} | P: {o.text[-80:]!r} "
                              f"| P′: {c.text[-80:]!r}")
    print(f"saved {out}")
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("datasets", nargs="*", default=list(LOADERS))
    ap.add_argument("-m", "--model", default="ollama/qwen2.5:7b")
    ap.add_argument("--n", type=int, default=None, help="first n cached items per dataset")
    ap.add_argument("--fresh", action="store_true", help="recompress (ignore cached compressions)")
    ap.add_argument("-v", action="store_true", help="print every item the compression lost")
    ap.add_argument("--configs", default="core",
                    help=f"comma-separated groups: {', '.join(GROUPS)} (default core)")
    ap.add_argument("--tag", default="", help="suffix for the results file name")
    a = ap.parse_args()
    try:
        from dotenv import load_dotenv               # ANTHROPIC_API_KEY, HF_TOKEN
        load_dotenv()
        import os
        if not os.environ.get("ANTHROPIC_API_KEY") and os.environ.get("ANTHROPIC_KEY"):
            os.environ["ANTHROPIC_API_KEY"] = os.environ["ANTHROPIC_KEY"]   # name used in .env
    except ImportError:
        pass
    configs = [c for g in a.configs.split(",") for c in GROUPS[g]]
    run(a.model, a.datasets, a.n, a.fresh, a.v, configs, a.tag)


if __name__ == "__main__":
    main()
