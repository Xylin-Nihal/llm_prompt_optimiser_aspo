"""Baseline compressors at matched token counts (paper Table III, added 2026-12-09).

Every baseline is run at ASPO's own reduction *per item*: for item i, the target is
T_M(P_i)·(1 − TR_i), where TR_i is ASPO's default TR on that item for the same target
model M (read from the answer probe's compression cache). Items ASPO left unchanged
(gate or fallback) stay unchanged for the baselines too. Achieved TR is re-measured in
M's tokens, so small mismatches are reported, not hidden.

* random      drop randomly chosen words (seeded per item) until T_M ≤ target
* truncation  drop words from the start (keeps the end, where the question is)
* llmlingua2  LLMLingua-2 (Pan et al., 2024), microsoft/llmlingua-2-xlm-roberta-large-meetingbank,
              rate = 1 − TR_i with one correction pass so its own-tokenizer rate lands on M's target;
              newlines and "?" forced to stay

Run first (fills results/cache/baselines_<dataset>.json), then the answer probe with
``--configs baselines`` reads the cache:

    python -m eval.baselines -m ollama/qwen2.5:7b
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

from aspo.tokenizers import count_tokens

from .datasets import LOADERS

RESULTS = Path(__file__).resolve().parent.parent / "results"
METHODS = ("random", "truncation", "llmlingua2")
LLMLINGUA2 = "microsoft/llmlingua-2-xlm-roberta-large-meetingbank"


def _path(dataset: str) -> Path:
    return RESULTS / "cache" / f"baselines_{dataset}.json"


def _aspo_tr(model: str, dataset: str) -> dict[str, float]:
    """item id -> ASPO default TR for this model (from the answer probe's cache)."""
    path = RESULTS / "cache" / f"compressed_{dataset}.json"
    store = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    out = {}
    for k, v in store.items():
        m, name, _cfg, iid = k.split("|", 3)
        if m == model and name == "DEFAULT":
            out[iid] = v["tr"]
    return out


def _fit(words: list[str], order: list[int], target: int, model: str) -> str:
    """Remove words in ``order`` (indices) until the text fits ``target`` tokens:
    binary search on how many are removed."""
    lo, hi = 0, len(order)
    def text(m: int) -> str:
        drop = set(order[:m])
        return " ".join(w for i, w in enumerate(words) if i not in drop)
    while lo < hi:
        mid = (lo + hi) // 2
        if count_tokens(text(mid), model) <= target:
            hi = mid
        else:
            lo = mid + 1
    return text(lo)


def _join_fit(prompt: str, order_fn, target: int, model: str) -> str:
    words = prompt.split(" ")                        # newlines stay inside words: layout survives
    order = order_fn(len(words))
    return _fit(words, order, target, model)


class LLMLingua2:
    def __init__(self):
        from llmlingua import PromptCompressor
        self.pc = PromptCompressor(model_name=LLMLINGUA2, use_llmlingua2=True)

    def __call__(self, prompt: str, target: int, model: str) -> str:
        before = count_tokens(prompt, model)
        rate = max(0.05, min(1.0, target / before))
        out = prompt
        for _ in range(2):                           # one correction pass
            out = self.pc.compress_prompt(prompt, rate=rate, force_tokens=["\n", "?"],
                                          drop_consecutive=True)["compressed_prompt"]
            got = count_tokens(out, model)
            if got == 0 or abs(got - target) / before < 0.02:
                break
            rate = max(0.05, min(1.0, rate * target / got))
        return out


def _exact_trs(model: str, dataset: str) -> dict[str, float]:
    """item id -> ASPO default TR measured with the model's *exact* counts (Claude: the
    token-counting endpoint), read from the answer probe's paper_core results."""
    tag = model.replace("/", "_").replace(":", "_")
    d = json.loads((RESULTS / f"answer_probe_{tag}_paper_core.json").read_text(encoding="utf-8"))
    rows = d if isinstance(d, list) else d["rows"]
    row = next(r for r in rows if r["dataset"] == dataset and r["config"] == "DEFAULT")
    return {i["id"]: i["tr"] for i in row["items"]}


def _exact_match(make, prompt: str, goal: float, model: str):
    """Claude has no local tokenizer: search in estimate space, then correct the estimate
    target until the exact (count_tokens) TR is within 1 point of ASPO's exact TR."""
    from .answer_probe import _claude_tokens
    before_x = _claude_tokens(prompt, model)
    before_e = count_tokens(prompt, model)
    g, best = goal, None
    for _ in range(5):
        out = make(round(before_e * (1 - min(max(g, 0.0), 0.95))))
        tr_x = 1 - _claude_tokens(out, model) / before_x
        if best is None or abs(tr_x - goal) < abs(best[1] - goal):
            best = (out, tr_x)
        if abs(tr_x - goal) < 0.01:
            break
        g += goal - tr_x
    return best


def run(model: str, datasets: list[str], methods: list[str]) -> None:
    ll2 = LLMLingua2() if "llmlingua2" in methods else None
    exact = "claude" in model.lower()
    for ds in datasets:
        items = LOADERS[ds]()
        trs = _exact_trs(model, ds) if exact else _aspo_tr(model, ds)
        path = _path(ds)
        store = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        for meth in methods:
            got = []
            for it in items:
                key = f"{model}|{meth}|{it['id']}"
                if key in store:
                    got.append(store[key]["tr"])
                    continue
                if it["id"] not in trs:
                    raise SystemExit(f"no ASPO DEFAULT compression for {model} / {ds} / {it['id']}: "
                                     f"run the answer probe for this model first")
                before = count_tokens(it["prompt"], model)
                target = round(before * (1 - trs[it["id"]]))
                t = time.perf_counter()
                def make(tgt, it=it, meth=meth):
                    if meth == "random":
                        rng = random.Random(f"{it['id']}")
                        return _join_fit(it["prompt"], lambda n: rng.sample(range(n), n), tgt, model)
                    if meth == "truncation":
                        return _join_fit(it["prompt"], lambda n: list(range(n)), tgt, model)
                    return ll2(it["prompt"], tgt, model)
                if trs[it["id"]] <= 0:
                    out = it["prompt"]
                elif exact:
                    out, _ = _exact_match(make, it["prompt"], trs[it["id"]], model)
                elif meth == "random":
                    rng = random.Random(f"{it['id']}")
                    out = _join_fit(it["prompt"], lambda n: rng.sample(range(n), n), target, model)
                elif meth == "truncation":
                    out = _join_fit(it["prompt"], lambda n: list(range(n)), target, model)
                else:
                    out = ll2(it["prompt"], target, model)
                if exact:
                    from .answer_probe import _claude_tokens
                    tr = 1 - _claude_tokens(out, model) / _claude_tokens(it["prompt"], model)
                else:
                    tr = 1 - count_tokens(out, model) / before
                store[key] = {"output": out, "tr": tr, "stop": f"baseline:{meth}",
                              "t_aspo": time.perf_counter() - t, "target_tr": trs[it["id"]],
                              "exact": exact}
                got.append(tr)
                path.write_text(json.dumps(store, ensure_ascii=False), encoding="utf-8")
            print(f"{ds:10} {meth:11} n={len(got):3d} TR={sum(got) / len(got):6.1%} "
                  f"(ASPO {sum(trs.values()) / len(trs):6.1%})", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("datasets", nargs="*", default=list(LOADERS))
    ap.add_argument("-m", "--model", default="ollama/qwen2.5:7b")
    ap.add_argument("--methods", default=",".join(METHODS))
    a = ap.parse_args()
    from dotenv import load_dotenv
    load_dotenv()
    import os
    if not os.environ.get("ANTHROPIC_API_KEY") and os.environ.get("ANTHROPIC_KEY"):
        os.environ["ANTHROPIC_API_KEY"] = os.environ["ANTHROPIC_KEY"]
    run(a.model, a.datasets, a.methods.split(","))


if __name__ == "__main__":
    main()
