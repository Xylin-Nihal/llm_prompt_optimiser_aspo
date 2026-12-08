"""Real-data probe (pre-M7, decided 2026-12-08): compress public benchmark prompts and
check, without calling an LLM, that what the answer needs survives.

Metrics per configuration and dataset:
  TR     mean token reduction (tokens of the target model, M0)
  ans    gold-answer retention: of the items whose gold answer occurs in the prompt
         (case-insensitive), the share whose output still contains it
  extra  HotpotQA: supporting-paragraph titles kept; GSM8K: test problem kept verbatim
         (whitespace ignored: normalize collapses double spaces)
  fb     share of items where the final check failed and the original was returned
  s      mean seconds per prompt

Run:  python -m eval.real_probe [hotpotqa gsm8k longbench] [--n 10] [--drift] [-v]
"""
from __future__ import annotations

import argparse
import time

from aspo.types import SegmentRole

from .datasets import LOADERS

OLD_Q = dict(protect_roles=frozenset({SegmentRole.QUESTION}), small_question_words=0)
PLAIN = dict(query_weight=0, sentence_weight=0, soft_weight=0)


def _idf(**kw):
    from aspo.scorer import IDFScorer
    return lambda v: IDFScorer(**kw)


# (name, OptimizerConfig kwargs, ValidatorConfig kwargs[, scorer factory])
CONFIGS = [
    ("DEFAULT (2026-12-08)", {}, {}),
    ("2026-12-03 default", OLD_Q, dict(check_facts=False)),
    ("plain IDF, no F", OLD_Q, dict(check_facts=False), _idf(**PLAIN)),
    ("random, F on", dict(scorer="random"), {}),
]
DRIFT = ("drift, F on", dict(scorer="drift"), {})


def _extra(name: str, item: dict, out: str) -> float | None:
    if name == "hotpotqa":
        t = item["meta"]["supporting_titles"]
        return sum(f"{x}:" in out for x in t) / len(t)
    if name == "gsm8k":
        return float(" ".join(item["meta"]["question"].split()) in " ".join(out.split()))
    return None


def run(datasets: list[str], n: int | None, configs, model: str = "gpt-4o-mini",
        verbose: bool = False) -> list[tuple]:
    from aspo.optimizers import OptimizerConfig, optimize_prompt
    from aspo.validator import Validator, ValidatorConfig

    rows = []
    print(f"{'dataset':10} {'config':24} {'TR':>6} {'ans':>6} {'(n)':>4} {'extra':>6} {'fb':>5} {'s':>6}")
    for ds in datasets:
        items = LOADERS[ds]() if n is None else LOADERS[ds]()[:n]
        for name, ocfg, vcfg, *make in configs:
            v = Validator(ValidatorConfig(**vcfg))
            scorer = make[0](v) if make else None
            tr, ans, ext, fb, secs = [], [], [], [], []
            for it in items:
                t = time.perf_counter()
                r = optimize_prompt(it["prompt"], model, validator=v, scorer=scorer,
                                    config=OptimizerConfig(**ocfg))
                secs.append(time.perf_counter() - t)
                out = r.output
                tr.append(r.token_reduction)
                fb.append(not r.optimized)
                gold = [a for a in it["answers"] if a.lower() in it["prompt"].lower()]
                if gold:
                    ans.append(any(a.lower() in out.lower() for a in gold))
                e = _extra(ds, it, out)
                if e is not None:
                    ext.append(e)
                if verbose and gold and not ans[-1]:
                    print(f"  lost answer {gold} in {it['id']} ({r.stop_reason}, -{r.token_reduction:.0%})")
            m = lambda xs: sum(xs) / len(xs) if xs else float("nan")
            row = (ds, name, m(tr), m(ans), len(ans), m(ext), m(fb), m(secs))
            rows.append(row)
            print(f"{ds:10} {name:24} {row[2]:6.1%} {row[3]:6.1%} {row[4]:4d} {row[5]:6.1%} "
                  f"{row[6]:5.0%} {row[7]:6.1f}", flush=True)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("datasets", nargs="*", default=list(LOADERS))
    ap.add_argument("--n", type=int, default=None, help="first n cached items per dataset")
    ap.add_argument("--drift", action="store_true", help="also run the (slow) drift scorer")
    ap.add_argument("-v", action="store_true", help="print every lost answer")
    a = ap.parse_args()
    run(a.datasets, a.n, CONFIGS + ([DRIFT] if a.drift else []), verbose=a.v)


if __name__ == "__main__":
    main()
