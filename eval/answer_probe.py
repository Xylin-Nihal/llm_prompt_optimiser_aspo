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
CONFIGS = [
    ("DEFAULT", {}, {}, None),
    ("no check F", {}, {"check_facts": False}, None),
    ("no reasoning freeze", {"frozen_question_tasks": frozenset()}, {}, {"gsm8k"}),
    ("exemplars kept", {"frozen_roles": frozenset({SegmentRole.EXAMPLE})}, {}, {"gsm8k"}),
]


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

def _compress(model, dataset, name, ocfg, vcfg, items, fresh, validator_cache):
    from aspo.optimizers import OptimizerConfig, optimize_prompt
    from aspo.validator import Validator, ValidatorConfig

    path = RESULTS / "cache" / f"compressed_{dataset}.json"
    store = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    key_cfg = repr(sorted((k, sorted(map(str, v)) if isinstance(v, frozenset) else v)
                          for k, v in {**ocfg, **{f"v.{k}": v for k, v in vcfg.items()}}.items()))
    vkey = repr(sorted(vcfg.items()))
    out = []
    for it in items:
        k = f"{model}|{name}|{key_cfg}|{it['id']}"
        if k not in store or (fresh and k not in _DONE):
            v = validator_cache.setdefault(vkey, Validator(ValidatorConfig(**vcfg)))
            t = time.perf_counter()
            r = optimize_prompt(it["prompt"], model,
                                validator=v, config=OptimizerConfig(**ocfg))
            _DONE.add(k)
            store[k] = {"output": r.output, "tr": r.token_reduction, "stop": r.stop_reason,
                        "t_aspo": time.perf_counter() - t}
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(store, ensure_ascii=False), encoding="utf-8")
        out.append(store[k])
    return out


# ---------------------------------------------------------------- run
def run(model: str, datasets: list[str], n: int | None, fresh: bool = False,
        verbose: bool = False) -> list[dict]:
    from aspo.adapters import AdapterConfig, ModelAdapter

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
        for name, ocfg, vcfg, only in CONFIGS:
            if only and ds not in only:
                continue
            comp = _compress(model, ds, name, ocfg, vcfg, items, fresh, vcache)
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
                   "truncated_original": trunc, "truncated_compressed": sum(a.truncated for a in ans)}
            rows.append(row)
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
    out = RESULTS / f"answer_probe_{re.sub(r'[^\w.-]', '_', model)}.json"
    out.write_text(json.dumps(rows, indent=1), encoding="utf-8")
    print(f"saved {out}")
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("datasets", nargs="*", default=list(LOADERS))
    ap.add_argument("-m", "--model", default="ollama/qwen2.5:7b")
    ap.add_argument("--n", type=int, default=None, help="first n cached items per dataset")
    ap.add_argument("--fresh", action="store_true", help="recompress (ignore cached compressions)")
    ap.add_argument("-v", action="store_true", help="print every item the compression lost")
    a = ap.parse_args()
    run(a.model, a.datasets, a.n, a.fresh, a.v)


if __name__ == "__main__":
    main()
