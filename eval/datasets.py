"""Real-data samples for the pre-M7 check (decided 2026-12-08).

Three public datasets, read as plain JSON (no pandas / pyarrow):

* HotpotQA, distractor dev: 10 Wikipedia paragraphs (2 gold, 8 distractors) plus a
  question. Fetched row by row from the Hugging Face datasets-server API.
* LongBench MultiFieldQA-en: one long document plus a question, in LongBench's own
  prompt template. Read from the ``data.zip`` release (114 MB, cached in data/raw/).
* GSM8K: 8-shot chain-of-thought prompt (the first 8 train problems as exemplars)
  plus one test problem. Read from the official JSONL files on GitHub.

Each loader draws ``n`` items with a fixed seed and caches them in
``data/<name>_<n>_s<seed>.json``, so a run is reproducible without the network.
An item is ``{"id", "prompt", "answers": [gold strings], "meta": {...}}``.
"""
from __future__ import annotations

import json
import random
import time
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"
_ROWS = "https://datasets-server.huggingface.co/rows"
_HOTPOT_DEV = 7405                                   # rows in the distractor dev split


def _rows(dataset: str, config: str, split: str, offset: int, length: int = 1) -> list[dict]:
    q = urllib.parse.urlencode(dict(dataset=dataset, config=config, split=split,
                                    offset=offset, length=length))
    for attempt in range(4):
        try:
            with urllib.request.urlopen(f"{_ROWS}?{q}", timeout=60) as r:
                return [x["row"] for x in json.load(r)["rows"]]
        except Exception:                                 # rate limit / transient
            if attempt == 3:
                raise
            time.sleep(5 * 2 ** attempt)
    return []


def _cached(name: str, n: int, seed: int, build) -> list[dict]:
    path = DATA / f"{name}_{n}_s{seed}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    items = build()
    DATA.mkdir(exist_ok=True)
    path.write_text(json.dumps(items, ensure_ascii=False, indent=1), encoding="utf-8")
    return items


# ---------------------------------------------------------------- HotpotQA
def hotpotqa(n: int = 50, seed: int = 0) -> list[dict]:
    def build():
        idx = sorted(random.Random(seed).sample(range(_HOTPOT_DEV), n))
        items = []
        for i in idx:
            row = _rows("hotpotqa/hotpot_qa", "distractor", "validation", i)[0]
            ctx = row["context"]
            paras = [f"{t}: {''.join(s).strip()}" for t, s in zip(ctx["title"], ctx["sentences"])]
            prompt = ("Answer the question using the paragraphs below. Give a short answer.\n\n"
                      "### Context\n" + "\n\n".join(paras) +
                      f"\n\n### Question\n{row['question']}")
            items.append({"id": row["id"], "prompt": prompt, "answers": [row["answer"]],
                          "meta": {"type": row["type"], "level": row["level"],
                                   "supporting_titles": sorted(set(row["supporting_facts"]["title"]))}})
        return items
    return _cached("hotpotqa", n, seed, build)


# ---------------------------------------------------------------- LongBench MultiFieldQA-en
_LB_TEMPLATE = ("Read the following text and answer briefly.\n\n{context}\n\nNow, answer the "
                "following question based on the above text, only give me the answer and do "
                "not output any other words.\n\nQuestion: {input}\nAnswer:")


def longbench(n: int = 20, seed: int = 0, task: str = "multifieldqa_en") -> list[dict]:
    def build():
        from huggingface_hub import hf_hub_download
        zpath = hf_hub_download("zai-org/LongBench", "data.zip", repo_type="dataset",
                                cache_dir=DATA / "raw")
        with zipfile.ZipFile(zpath) as z:
            member = next(m for m in z.namelist() if m.endswith(f"/{task}.jsonl"))
            rows = [json.loads(line) for line in z.read(member).decode("utf-8").splitlines() if line]
        pick = sorted(random.Random(seed).sample(range(len(rows)), n))
        return [{"id": rows[i]["_id"], "prompt": _LB_TEMPLATE.format(**rows[i]),
                 "answers": rows[i]["answers"], "meta": {"length": rows[i]["length"]}}
                for i in pick]
    return _cached(f"longbench_{task}", n, seed, build)


# ---------------------------------------------------------------- GSM8K few-shot
def _final(answer: str) -> str:
    return answer.split("####")[-1].strip()


def _cot(answer: str) -> str:
    import re
    steps = re.sub(r"<<[^>]*>>", "", answer.split("####")[0]).strip()
    return f"{steps} The answer is {_final(answer)}."


_GSM = "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/{}.jsonl"


def _jsonl(url: str) -> list[dict]:
    with urllib.request.urlopen(url, timeout=120) as r:
        return [json.loads(line) for line in r.read().decode("utf-8").splitlines() if line]


def gsm8k(n: int = 50, seed: int = 0, shots: int = 8) -> list[dict]:
    def build():
        ex = _jsonl(_GSM.format("train"))[:shots]
        test = _jsonl(_GSM.format("test"))
        demo = "\n\n".join(f"Q: {r['question']}\nA: {_cot(r['answer'])}" for r in ex)
        idx = sorted(random.Random(seed).sample(range(len(test)), n))
        items = []
        for i in idx:
            row = test[i]
            prompt = ("Solve the math word problem. Think step by step, then end with "
                      "\"The answer is N.\" Follow the examples.\n\n### Examples\n" + demo +
                      f"\n\n### Problem\nQ: {row['question']}\nA:")
            items.append({"id": f"gsm8k-test-{i}", "prompt": prompt,
                          "answers": [_final(row["answer"])],
                          "meta": {"question": row["question"],
                                   "exemplar_answers": [_final(r["answer"]) for r in ex]}})
        return items
    return _cached(f"gsm8k_{shots}shot", n, seed, build)


LOADERS = {"hotpotqa": hotpotqa, "longbench": longbench, "gsm8k": gsm8k}
